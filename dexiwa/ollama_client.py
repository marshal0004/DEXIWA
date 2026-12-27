"""Minimal Ollama client — only what DEXIWA needs, nothing from memory.

Verified against https://github.com/ollama/ollama/blob/main/docs/api.md
(2026-12 probe; shapes quoted there):
- POST /api/chat {model, messages, tools, think, stream:false, keep_alive}
  -> {message: {role, content, thinking?, tool_calls?: [{function:
     {name, arguments(OBJECT, not string)}}]}, done, done_reason}
- POST /api/chat {model, messages: [], keep_alive: 0} -> done_reason "unload"
- GET /api/tags -> {models: [{name, ...}]}
- GET /api/ps  -> loaded models (for the VRAM-swap decision)

Contract (spec, checked by tests/test_ollama_client.py):
- chat() posts JSON to <url>/api/chat and returns the parsed message dict;
  connection/HTTP/JSON errors raise OllamaError with a short cause string.
- chat() never invents fields: tool_calls are passed through as-is, missing
  means no tool call.
- unload(model) posts empty messages with keep_alive 0 and returns True only
  if done_reason == "unload".
- list_models() returns [name, ...] from /api/tags.
- loaded_models() returns names from /api/ps (empty list on error, never raise).
- All requests go through the injected `request` callable (tests fake it).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable

RequestFn = Callable[[str, dict | None], dict]  # (url, body) -> parsed json


class OllamaError(Exception):
    pass


def _default_request(url: str, body: dict | None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise OllamaError(f"HTTP {e.code} from {url}: {e.read().decode()[:200]}")
    except urllib.error.URLError as e:
        raise OllamaError(f"cannot reach {url}: {e.reason}")
    except ValueError as e:
        raise OllamaError(f"bad JSON from {url}: {e}")


#: v8 watchdog budget: one brain call may take at most this long. Healthy
#: qwen3.5:4b streams on the live box finished in 6-38 s per round (the
#: 2026-12-27 log); 90 s = ~2.4x the slowest observed turn, and the two
#: failure modes it bounds (stalled socket, slow-forever generation with
#: think=False emitting deliberation) each held the busy lane FOREVER.
#: Overridable via cfg.brain_timeout_s / OllamaClient(..., timeout=...).
STREAM_TIMEOUT_S = 90.0


def _default_stream_request(url: str, body: dict):
    """POST and yield parsed NDJSON chunks (one dict per line)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=STREAM_TIMEOUT_S) as resp:
            for line in resp:
                line = line.strip()
                if line:
                    yield json.loads(line.decode())
    except TimeoutError as e:  # v8: stalled stream, not a dead server
        raise OllamaError(f"brain stream timed out after {STREAM_TIMEOUT_S:g}s: {e}")
    except urllib.error.HTTPError as e:
        raise OllamaError(f"HTTP {e.code} from {url}: {e.read().decode()[:200]}")
    except urllib.error.URLError as e:
        raise OllamaError(f"cannot reach {url}: {e.reason}")
    except ValueError as e:
        raise OllamaError(f"bad JSON from {url}: {e}")


StreamFn = Callable[[str, dict], object]  # (url, body) -> iterator of chunk dicts


def _repair_arguments(value) -> object:
    """qwen-family tool-call repair (DeskDive ollama.rs / NOCA argument_repair).

    Ollama's docs say tool_calls.function.arguments is an OBJECT, but real
    qwen runs (DeskDive's NDJSON absorb: `function["arguments"].toString()`;
    NOCA enables repair_json_arguments for the whole qwen family) sometimes
    emit the arguments as a JSON STRING. A string that parses to an object
    is unwrapped; anything unusable becomes {} so schema validation flags
    it instead of the agent crashing on a str where a dict is expected."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            import json as _json

            parsed = _json.loads(text)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def normalize_tool_calls(reply: dict) -> dict:
    """Normalize a message's tool_calls to the shape the agent loop expects:
    [{function: {name: str, arguments: dict(object)}}], ids synthesized when
    missing (DeskDive ollama.rs: "call['id'].as_str() ... unwrap_or_else
    Uuid::new_v4"). Never drops calls; never invents them."""
    calls = reply.get("tool_calls")
    if not isinstance(calls, list):
        return reply
    fixed = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        if isinstance(fn, str):
            import json as _json

            try:
                fn = _json.loads(fn)
            except ValueError:
                continue
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        fixed.append(
            {
                "id": call.get("id") or "",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": _repair_arguments(fn.get("arguments")),
                },
            }
        )
    if fixed:
        reply["tool_calls"] = fixed
    else:
        reply.pop("tool_calls", None)
    return reply


class OllamaClient:
    def __init__(self, base_url: str, request: RequestFn = _default_request,
                 stream_request: StreamFn | None = None,
                 timeout: float = STREAM_TIMEOUT_S):
        self.base = base_url.rstrip("/")
        #: v8: wall-clock budget for ONE streamed brain call; exceeded ->
        #: OllamaError -> the agent apologizes and the busy lane releases
        self.timeout = float(timeout)
        self.request = request
        # 2026-12-25 root cause (RC-4): production built the client with NO
        # stream_request, so stream_chat silently fell back to a blocking
        # `stream:false` call — the "speak first sentence while generating"
        # machinery in agent.py was DEAD CODE in the real app (the live log's
        # 1-3 minute dead-air replies). Fix: default to REAL NDJSON streaming
        # whenever no test fake was injected. A custom injected `request`
        # (test harnesses) keeps the old non-streaming fallback.
        if stream_request is None and request is _default_request:
            stream_request = _default_stream_request
        self.stream_request = stream_request

    def stream_chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[list[dict] | dict] | None = None,
        think: bool | str | None = None,
        keep_alive: str = "30m",
        on_text: Callable[[str], None] | None = None,
        options: dict | None = None,
    ):
        """Stream a chat call; return the final assembled `message` dict.

        Ollama NDJSON: each chunk {message: {role, content?}, done, done_reason};
        tool_calls typically arrive complete in the final chunk. Every content
        delta is passed to on_text(text_delta) as it arrives (the caller can
        start speaking before generation finishes). Never invents fields:
        if no tool_calls chunk appears, the message has none.

        If no stream_request was injected, the non-streaming `request` is
        used and its single response is re-emitted as one chunk + one done
        chunk: same wire contract, zero real-time streaming (test fakes and
        any non-streaming backends keep working unchanged)."""
        body: dict = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": keep_alive,
        }
        if tools:
            body["tools"] = tools
        if think is not None:
            body["think"] = think
        if options:
            # e.g. {"num_predict": 300}: hard generation cap so a CPU box can
            # never burn minutes on one runaway reply (live failure 2026-12-25)
            body["options"] = options
        if self.stream_request is None:
            data = self.request(f"{self.base}/api/chat", {**body, "stream": False})
            msg = data.get("message")
            if not isinstance(msg, dict):
                raise OllamaError(f"no message in response: {str(data)[:200]}")
            if on_text is not None and msg.get("content"):
                on_text(msg["content"])
            return normalize_tool_calls(msg)
        final: dict = {}
        content_parts: list[str] = []
        has_tool_calls = False
        # v8 watchdog: the "check my IP" turn of 2026-12-27 produced NO
        # output for 2m13s+ while holding the busy lock -- either a
        # stalled socket or a think=False generation dragging toward
        # num_predict. Bounded here regardless of cause; the agent
        # speaks an apology and the turn unwinds normally.
        import time as _time

        deadline = _time.monotonic() + self.timeout
        for chunk in self.stream_request(f"{self.base}/api/chat", body):
            if _time.monotonic() > deadline:
                raise OllamaError(
                    f"brain call exceeded {self.timeout:g}s (watchdog); "
                    "is ollama busy or the model too slow?"
                )
            if not isinstance(chunk, dict):
                continue
            msg = chunk.get("message")
            if isinstance(msg, dict):
                delta = msg.get("content")
                if delta:
                    content_parts.append(delta)
                    if on_text is not None:
                        on_text(delta)
                if msg.get("tool_calls"):
                    has_tool_calls = True
                    final["tool_calls"] = msg["tool_calls"]
                if msg.get("thinking"):
                    final["thinking"] = msg["thinking"]
            if chunk.get("done"):
                final.setdefault("role", "assistant")
                if not has_tool_calls:
                    final["content"] = "".join(content_parts)
                return normalize_tool_calls(final)
        # stream ended without a done chunk: assemble what we have
        final.setdefault("role", "assistant")
        if not has_tool_calls:
            final["content"] = "".join(content_parts)
        return normalize_tool_calls(final)

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        think: bool | str | None = None,
        keep_alive: str = "30m",
        images: list[str] | None = None,
        options: dict | None = None,
    ) -> dict:
        """Return the assistant `message` object of a non-streaming chat call.

        `images` (base64 PNGs) are attached to the LAST user message.
        `options` (e.g. {"num_predict": N}) is passed through to Ollama's
        per-request options; None omits the field entirely.
        """
        msgs = [dict(m) for m in messages]
        if images:
            if not msgs or msgs[-1].get("role") != "user":
                raise OllamaError("images need a trailing user message")
            msgs[-1] = {**msgs[-1], "images": images}
        body: dict = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "keep_alive": keep_alive,
        }
        if tools:
            body["tools"] = tools
        if think is not None:
            body["think"] = think
        if options:
            body["options"] = options
        data = self.request(f"{self.base}/api/chat", body)
        msg = data.get("message")
        if not isinstance(msg, dict):
            raise OllamaError(f"no message in response: {str(data)[:200]}")
        return normalize_tool_calls(msg)

    def unload(self, model: str) -> bool:
        data = self.request(
            f"{self.base}/api/chat",
            {"model": model, "messages": [], "keep_alive": 0},
        )
        return data.get("done_reason") == "unload"

    def list_models(self) -> list[str]:
        data = self.request(f"{self.base}/api/tags", None)
        return [m.get("name", "") for m in data.get("models", [])]

    def loaded_models(self) -> list[str]:
        try:
            data = self.request(f"{self.base}/api/ps", None)
            return [m.get("name", "") for m in data.get("models", [])]
        except OllamaError:
            return []

    def is_alive(self) -> bool:
        try:
            self.request(f"{self.base}/api/tags", None)
            return True
        except OllamaError:
            return False

    def warm(self, model: str, keep_alive: str = "30m",
             num_ctx: int | None = None) -> bool:
        """Pre-load a model so the FIRST real reply is not a cold load
        (GBs from disk, tens of seconds on a laptop). One-token chat call;
        best-effort, never raises. Pattern from localdive providers/ollama.py
        :81-101 (/api/ps check before load).

        v12.2: num_ctx rides on the LOAD request too (localdive's load
        pattern, pinned by their test_ollama_brain.py: load["options"]
        ["num_ctx"] == 4096) so the runner is born at the context the brain
        calls will ask for -- otherwise the first real call must reload the
        model mid-turn (the "stuck Ollama answers requests for the context
        it has loaded and hangs on every other one" failure localdive's
        server_loads() guards against)."""
        try:
            if model in self.loaded_models():
                return True
            options: dict = {"num_predict": 1}
            if num_ctx:
                options["num_ctx"] = int(num_ctx)
            self.chat(
                model,
                [{"role": "user", "content": "hi"}],
                keep_alive=keep_alive,
                options=options,
            )
            return True
        except OllamaError:
            return False
