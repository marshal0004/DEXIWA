"""The cloud brain: multi-provider failover for the cat's mind (v10).

The user's box: RTX 2050 4 GB VRAM, 16 GB RAM, < 7 GB free disk. No room
for qwen3.5:2b AND the Dexter VLA worker on the GPU, and no room for the
~15 GB torch stack at all. So the BRAIN moves to free cloud APIs — Groq,
Google AI Studio (Gemini), OpenRouter, GLM, MiniMax, or any
OpenAI-compatible endpoint — with automatic failover:

- a provider that errors, rate-limits (429), hangs or answers empty is
  marked down for a cooldown (default 60 s) and the NEXT provider answers
  the same call — one try/except, microseconds of switching overhead;
- the provider that last succeeded is tried FIRST next call (sticky
  ordering), so the steady state is a single fast provider;
- the local Ollama stays in the chain as the LAST resort, so the cat
  still thinks when the network dies (and can be deleted from disk to
  reclaim its ~3 GB when not needed — see SETUP.md step 3).

Why Python and not a separate Rust gateway: failover latency is the HTTP
timeout of the FAILING provider (seconds), not the router's own overhead
(microseconds in Python). A Rust switcher would add a toolchain, a second
daemon to babysit and a config surface, for zero user-visible speedup.
This router runs inside the already-running dexiwa process, uses only
urllib (stdlib — no new dependency), and degrades to the exact v9
behavior when no API key is set (build_agent then wires the plain
OllamaClient through, tests unchanged).

Contract (spec):
- providers_from_env(env, order) reads ONLY the env dict given to it.
  Built-ins, enabled by their key env var being non-empty:
    groq       GROQ_API_KEY        model llama-3.3-70b-versatile (text)
    google     GOOGLE_API_KEY or   model gemini-2.0-flash (sees images)
               GEMINI_API_KEY
    openrouter OPENROUTER_API_KEY  model deepseek/deepseek-chat-v3-0324:free
    glm        GLM_API_KEY or      model glm-4-flash
               ZHIPU_API_KEY
    minimax    MINIMAX_API_KEY     model MiniMax-M2
    custom     DEXIWA_CLOUD_URL +  model DEXIWA_CLOUD_MODEL
               DEXIWA_CLOUD_KEY
  Every model id is overridable via <NAME>_MODEL / <NAME>_VISION_MODEL
  env vars (free-tier lineups churn weekly; failover absorbs a 404).
  order="" (default) = auto: every provider that has a key, in the
  canonical order above, then local last. An explicit order —
  "groq,google,local" — fixes the priority; "local" means include the
  local Ollama as last resort (omit it to go cloud-only).
  Returns (providers, use_local).
- BrainRouter.chat/stream_chat are drop-in for OllamaClient's surface:
  same parameter names (model, messages, tools, think, keep_alive,
  images, options, on_text). The `model` argument names the LOCAL model
  only; each cloud provider answers with ITS configured model.
  think/keep_alive are ignored in the cloud; options.num_predict maps
  to OpenAI max_tokens; images attach to the last user message as
  image_url data-URL parts and route only to vision-capable providers
  (a vision_model is configured; local Ollama is assumed VLM-capable —
  qwen3.5:2b is). Errors raise OllamaError so every existing
  `except OllamaError` path (apology, escalate, vision fallback) works.
- Tool calls: OpenAI ships tool_calls.function.arguments as a JSON
  STRING; ollama_client.normalize_tool_calls + _repair_arguments already
  unwrap that into the dict the agent loop validates, and this router
  runs every reply through normalize_tool_calls before returning.
- Streaming: SSE `data: {...}` lines; content deltas go to on_text as
  they arrive (the cat starts speaking before generation finishes);
  indexed tool_call deltas are assembled the same way. A stream that
  ends with neither content nor tool calls counts as a provider failure
  (content filter / empty) and switches.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from .ollama_client import (
    OllamaClient,
    OllamaError,
    normalize_tool_calls,
)
from .prompts import strip_thinking

#: Built-in provider table. key_envs are tried in order; "" model env
#: falls back to the default. vision_model "" = provider is text-only
#: (an explicit <NAME>_VISION_MODEL makes it serve images too).
BUILTIN_PROVIDERS: dict[str, dict] = {
    "groq": {
        "base": "https://api.groq.com/openai/v1",
        "key_envs": ("GROQ_API_KEY",),
        "model_env": "GROQ_MODEL",
        "model": "llama-3.3-70b-versatile",
        "vision_model_env": "GROQ_VISION_MODEL",
        "vision_model": "",
    },
    "google": {
        "base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_envs": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        "model_env": "GOOGLE_MODEL",
        "model": "gemini-2.0-flash",
        "vision_model_env": "GOOGLE_VISION_MODEL",
        "vision_model": "gemini-2.0-flash",  # the default model sees images
    },
    "openrouter": {
        "base": "https://openrouter.ai/api/v1",
        "key_envs": ("OPENROUTER_API_KEY",),
        "model_env": "OPENROUTER_MODEL",
        "model": "deepseek/deepseek-chat-v3-0324:free",
        "vision_model_env": "OPENROUTER_VISION_MODEL",
        "vision_model": "",
    },
    "glm": {
        "base": "https://open.bigmodel.cn/api/paas/v4",
        "key_envs": ("GLM_API_KEY", "ZHIPU_API_KEY"),
        "model_env": "GLM_MODEL",
        "model": "glm-4-flash",
        "vision_model_env": "GLM_VISION_MODEL",
        "vision_model": "",
    },
    "minimax": {
        "base": "https://api.minimaxi.chat/v1",
        "key_envs": ("MINIMAX_API_KEY",),
        "model_env": "MINIMAX_MODEL",
        "model": "MiniMax-M2",
        "vision_model_env": "MINIMAX_VISION_MODEL",
        "vision_model": "",
    },
}

#: Auto order when brain_providers is empty: cloud first, local last.
AUTO_ORDER = ("groq", "google", "openrouter", "glm", "minimax", "custom")

_RETRY_AFTER_CAP_S = 15 * 60  # never trust a silly-large Retry-After


class CloudProvider:
    """One OpenAI-compatible endpoint + its key, models and health."""

    __slots__ = ("name", "base", "key", "model", "vision_model",
                 "down_until", "failures")

    def __init__(self, name: str, base: str, key: str,
                 model: str, vision_model: str):
        self.name = name
        self.base = base.rstrip("/")
        self.key = key
        self.model = model
        self.vision_model = vision_model
        self.down_until = 0.0
        self.failures = 0

    def model_for(self, images: bool) -> str:
        return self.vision_model if images else self.model

    def __repr__(self) -> str:  # pragma: no cover — debug aid
        return (f"CloudProvider({self.name}: {self.model}"
                f"{', eyes: ' + self.vision_model if self.vision_model else ''})")


def providers_from_env(env: dict, order: str = ""
                       ) -> tuple[list[CloudProvider], bool]:
    """Read providers from an env dict. Returns (providers, use_local).

    order "" (default) = auto: providers with keys in AUTO_ORDER order,
    local included. An explicit comma list ("groq,google,local") picks
    named providers only; "local" controls whether the Ollama fallback is
    kept. A named provider without a key is skipped silently."""
    raw = (order or "").strip()
    if raw:
        names = [n.strip().lower() for n in raw.split(",") if n.strip()]
        use_local = "local" in names
    else:
        names = list(AUTO_ORDER)
        use_local = True

    found: list[CloudProvider] = []
    for name in names:
        if name == "local":
            continue
        if name == "custom":
            url = (env.get("DEXIWA_CLOUD_URL") or "").strip()
            key = (env.get("DEXIWA_CLOUD_KEY") or "").strip()
            model = (env.get("DEXIWA_CLOUD_MODEL") or "").strip()
            if not (url and key and model):
                continue
            vision = (env.get("DEXIWA_CLOUD_VISION_MODEL") or "").strip()
            found.append(CloudProvider("custom", url, key, model, vision))
            continue
        spec = BUILTIN_PROVIDERS.get(name)
        if spec is None:
            continue
        key = ""
        for key_env in spec["key_envs"]:
            key = (env.get(key_env) or "").strip()
            if key:
                break
        if not key:
            continue
        model = ((env.get(spec["model_env"]) or "").strip()
                 or spec["model"])
        vision = ((env.get(spec["vision_model_env"]) or "").strip()
                  or spec["vision_model"])
        found.append(CloudProvider(name, spec["base"], key, model, vision))
    return found, use_local


class _CloudFailure(OllamaError):
    """A provider attempt failed; carries an optional cooldown hint."""

    def __init__(self, provider: str, reason: str,
                 cooldown_s: float | None = None):
        super().__init__(f"[{provider}] {reason}")
        self.cooldown_s = cooldown_s


def _retry_after_from(exc: urllib.error.HTTPError) -> float | None:
    """Parse a sane Retry-After from a 429/5xx; None = use default."""
    try:
        value = exc.headers.get("Retry-After") or ""
        value = value.strip()
        if not value:
            return None
        seconds = int(value)
        return float(seconds) if 0 < seconds <= _RETRY_AFTER_CAP_S else None
    except (ValueError, TypeError):
        return None


class BrainRouter:
    """Drop-in replacement for OllamaClient with provider failover."""

    def __init__(self, providers: list[CloudProvider],
                 local: OllamaClient | None = None,
                 timeout: float = 90.0,
                 cooldown_s: float = 60.0,
                 local_vision: bool = True):
        self.providers = list(providers)
        self.local = local
        self.timeout = float(timeout)
        self.cooldown_s = float(cooldown_s)
        self.local_vision = bool(local_vision)
        #: sticky order: the provider that last answered sits first
        self._order = list(self.providers)

    # ------------------------------------------------------------ chain --

    def _chain(self, images: bool) -> list[CloudProvider | None]:
        """Candidate list, None = the local Ollama (always last)."""
        now = time.monotonic()
        chain: list[CloudProvider | None] = [
            p for p in self._order
            if now >= p.down_until and (not images or p.vision_model)
        ]
        if self.local is not None and (not images or self.local_vision):
            chain.append(None)
        return chain

    def _fail(self, provider: CloudProvider, reason: str,
              cooldown_s: float | None = None) -> None:
        provider.failures += 1
        wait = self.cooldown_s if cooldown_s is None else cooldown_s
        provider.down_until = time.monotonic() + wait
        print(f"[brain] {provider.name} failed: {reason[:160]} "
              f"— switching provider (down {wait:.0f}s)")

    def _succeed(self, provider: CloudProvider) -> None:
        if provider in self._order:
            self._order.remove(provider)
            self._order.insert(0, provider)

    # ------------------------------------------------------------- body --

    def _build_body(self, provider: CloudProvider, messages: list[dict],
                    tools, images, options, stream: bool) -> dict:
        """Ollama-shaped request -> OpenAI chat.completions body."""
        msgs = [dict(m) for m in messages]
        if images:
            if not msgs or msgs[-1].get("role") != "user":
                raise OllamaError("images need a trailing user message")
            content = msgs[-1].get("content")
            parts: list[dict] = []
            if isinstance(content, str) and content.strip():
                parts.append({"type": "text", "text": content})
            for b64 in images:
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + b64},
                })
            msgs[-1]["content"] = parts
        body: dict = {
            "model": provider.model_for(bool(images)),
            "messages": msgs,
            "stream": bool(stream),
        }
        if tools:
            # ollama's tool schema is already the OpenAI shape
            body["tools"] = tools
        if options and options.get("num_predict"):
            body["max_tokens"] = int(options["num_predict"])
        return body

    def _request(self, provider: CloudProvider, body: dict):
        req = urllib.request.Request(
            f"{provider.base}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {provider.key}",
            },
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=self.timeout)

    # ------------------------------------------------------------- chat --

    def chat(self, model: str, messages: list[dict],
             tools: list[dict] | None = None,
             think=None, keep_alive: str = "30m",
             images: list[str] | None = None,
             options: dict | None = None) -> dict:
        for entry in self._chain(bool(images)):
            if entry is None:  # local last resort
                return self.local.chat(
                    model, messages, tools=tools, think=think,
                    keep_alive=keep_alive, images=images, options=options,
                )
            body = self._build_body(entry, messages, tools, images,
                                    options, stream=False)
            try:
                with self._request(entry, body) as resp:
                    data = json.loads(resp.read().decode())
            except urllib.error.HTTPError as e:
                retry = _retry_after_from(e)
                detail = e.read().decode(errors="replace")[:200]
                self._fail(entry, f"HTTP {e.code}: {detail}", retry)
                continue
            except urllib.error.URLError as e:
                self._fail(entry, f"unreachable: {e.reason}")
                continue
            except (TimeoutError, ValueError) as e:
                self._fail(entry, f"bad reply: {e}")
                continue
            try:
                message = data["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                self._fail(entry, f"no choices in reply: {str(data)[:160]}")
                continue
            content = message.get("content") or ""
            tool_calls = message.get("tool_calls")
            if not tool_calls and not str(content).strip():
                finish = (data.get("choices") or [{}])[0].get("finish_reason")
                self._fail(entry, f"empty reply (finish={finish})")
                continue
            self._succeed(entry)
            content = str(message.get("content") or "")
            if "<think>" in content:
                content = strip_thinking(content)
            reply = {"role": "assistant", "content": content}
            if tool_calls:
                reply["tool_calls"] = tool_calls
            return normalize_tool_calls(reply)
        raise OllamaError(
            "all brain providers are down — set another API key "
            "(GROQ/GOOGLE/OPENROUTER/GLM) or start the local ollama")

    # ---------------------------------------------------------- stream --

    def stream_chat(self, model: str, messages: list[dict],
                    tools: list[list[dict] | dict] | None = None,
                    think=None, keep_alive: str = "30m",
                    on_text=None, options: dict | None = None) -> dict:
        for entry in self._chain(False):
            if entry is None:  # local last resort
                return self.local.stream_chat(
                    model, messages, tools=tools, think=think,
                    keep_alive=keep_alive, on_text=on_text,
                    options=options,
                )
            body = self._build_body(entry, messages, tools, None,
                                    options, stream=True)
            deadline = time.monotonic() + self.timeout
            parts: list[str] = []
            tool_parts: dict[int, dict] = {}
            try:
                with self._request(entry, body) as resp:
                    for raw in resp:
                        if time.monotonic() > deadline:
                            raise TimeoutError("stream watchdog")
                        line = raw.decode(errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                        except ValueError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            parts.append(str(piece))
                            if on_text is not None:
                                on_text(str(piece))
                        for call in delta.get("tool_calls") or []:
                            self._absorb_tool_delta(tool_parts, call)
                        # some providers end with a full message chunk
                        final_msg = choices[0].get("message")
                        if isinstance(final_msg, dict) and final_msg.get("content"):
                            if not parts:
                                parts.append(str(final_msg["content"]))
                        if isinstance(final_msg, dict) and final_msg.get("tool_calls"):
                            for call in final_msg["tool_calls"]:
                                self._absorb_tool_delta(tool_parts, call)
            except urllib.error.HTTPError as e:
                retry = _retry_after_from(e)
                detail = e.read().decode(errors="replace")[:200]
                self._fail(entry, f"HTTP {e.code}: {detail}", retry)
                continue
            except (urllib.error.URLError, TimeoutError) as e:
                self._fail(entry, f"stream failed: {e}")
                continue
            content = "".join(parts)
            if not tool_parts and not content.strip():
                self._fail(entry, "streamed an empty reply")
                continue
            self._succeed(entry)
            if "<think>" in content:
                content = strip_thinking(content)
            reply = {"role": "assistant", "content": content}
            if tool_parts:
                reply["tool_calls"] = [
                    {"id": slot.get("id") or "",
                     "type": "function",
                     "function": {"name": slot.get("name") or "",
                                   "arguments": slot.get("arguments") or ""}}
                    for _, slot in sorted(tool_parts.items())
                ]
            return normalize_tool_calls(reply)
        raise OllamaError(
            "all brain providers are down — set another API key "
            "(GROQ/GOOGLE/OPENROUTER/GLM) or start the local ollama")

    @staticmethod
    def _absorb_tool_delta(tool_parts: dict[int, dict], call: dict) -> None:
        """Merge one streamed tool_call delta into its slot by index."""
        if not isinstance(call, dict):
            return
        index = call.get("index")
        if index is None:
            index = len(tool_parts)
        slot = tool_parts.setdefault(
            int(index), {"id": "", "name": "", "arguments": ""})
        if call.get("id"):
            slot["id"] = str(call["id"])
        function = call.get("function") or {}
        if function.get("name"):
            slot["name"] = str(function["name"])
        if function.get("arguments"):
            slot["arguments"] += str(function["arguments"])

    # ------------------------------------------------- ollama-compatible --

    def is_alive(self) -> bool:
        return bool(self.providers) or (
            self.local is not None and self.local.is_alive())

    def list_models(self) -> list[str]:
        names = [f"{p.name}:{p.model}" for p in self.providers]
        if self.local is not None:
            names.extend(self.local.list_models())
        return names

    def loaded_models(self) -> list[str]:
        return self.local.loaded_models() if self.local is not None else []

    def unload(self, model: str) -> bool:
        return self.local.unload(model) if self.local is not None else False

    def warm(self, model: str, keep_alive: str = "30m",
             num_ctx: int | None = None) -> bool:
        if self.local is None:
            return True  # cloud needs no warming
        # v12.2: num_ctx passthrough so a local warm loads the runner at
        # the context the brain calls will use (localdive load pattern).
        return self.local.warm(model, keep_alive, num_ctx=num_ctx)

    def describe(self) -> str:
        bits = [f"{p.name}:{p.model_for(False)}" for p in self._order]
        if self.local is not None:
            bits.append("local(ollama)")
        return " -> ".join(bits) if bits else "none"

    def vision_line(self) -> str:
        """Providers that can answer image calls, for --check."""
        bits = [f"{p.name}:{p.vision_model}"
                for p in self.providers if p.vision_model]
        if self.local is not None and self.local_vision:
            bits.append("local(ollama)")
        return " -> ".join(bits) if bits else "NONE"
