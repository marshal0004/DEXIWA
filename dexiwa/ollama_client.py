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


class OllamaClient:
    def __init__(self, base_url: str, request: RequestFn = _default_request):
        self.base = base_url.rstrip("/")
        self.request = request

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        think: bool | str | None = None,
        keep_alive: str = "30m",
        images: list[str] | None = None,
    ) -> dict:
        """Return the assistant `message` object of a non-streaming chat call.

        `images` (base64 PNGs) are attached to the LAST user message.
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
        data = self.request(f"{self.base}/api/chat", body)
        msg = data.get("message")
        if not isinstance(msg, dict):
            raise OllamaError(f"no message in response: {str(data)[:200]}")
        return msg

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
