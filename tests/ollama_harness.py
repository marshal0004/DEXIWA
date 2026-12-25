"""A wire-exact local stand-in for the Ollama HTTP API, for E2E testing.

This is a TEST HARNESS ONLY — it implements exactly the documented Ollama
wire shapes (https://github.com/ollama/ollama/blob/main/docs/api.md, the
same contract dexiwa/ollama_client.py is verified against):

- GET  /api/tags         -> {"models": [{"name": ...}, ...]}
- GET  /api/ps           -> {"models": []}
- POST /api/chat (stream:false) -> single JSON {"message": {...}, "done", "done_reason"}
- POST /api/chat (stream:true)   -> NDJSON chunks; final chunk {"done": true, ...}
- POST /api/chat (empty messages) -> {"done_reason": "unload", "done": true}
- tool_calls arrive complete in the final chunk (Ollama's real behavior).

Why: the machine running these tests has no GPU/no real Ollama, so the
agent loop is exercised against this harness, INCLUDING over real curl
requests. verify.sh on the TARGET machine runs the same flows against the
REAL Ollama (qwen3.5:4b) with real curl commands.

Scripted replies (deterministic, keyed on message content):
- chitchat prompt  -> "Meow, hello boss!"
- decision prompt  -> escalate JSON for the big brain
- vision prompt    -> a fixed screenshot description
- first tool call  -> tool_calls: list_dir {"path": "."}
- after tool result-> final text "Done, boss! Meow!"
- anything else    -> a plain short reply

Every request is recorded (model, message count, tools?, images?, stream?)
so E2E can assert ROUTING (text and vision both go to qwen3.5:4b).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = ["qwen3.5:4b", "qwen3.5:0.8b"]


def _reply_for(messages: list, has_tools: bool = False) -> dict:
    """Deterministic scripted reply for the chat request."""
    user_texts = [
        str(m.get("content", "")) for m in messages if m.get("role") == "user"
    ]
    joined = "\n".join(user_texts)

    def message(content: str, tool_calls=None) -> dict:
        msg = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
            msg.pop("content", None)
        return {"message": msg, "done": True, "done_reason": "stop"}

    if "Reply to this greeting" in joined:  # decision.py chitchat prompt
        return message("Meow, hello boss!")
    if "fast decision module" in joined:  # decision.py router prompt
        return message(
            '{"confidence": 0.1, "tool": null, "args": null, '
            '"needs": ["llm"], "reason": "e2e: escalate"}')
    if "Look at this screenshot" in joined:  # vision.py look_prompt
        return message(
            "A Linux desktop with a terminal window open and a small white "
            "cat in the bottom-center. There is a dark pill bar at the top.")
    if "Localize an element" in joined:  # grounding.py deixis prompt
        return message('{"x": 500, "y": 120}')
    if any(m.get("role") == "tool" for m in messages):
        # a tool result was appended: the brain wraps up
        return message("Done, boss! Meow!")
    if has_tools:  # first brain call with tools available: dispatch one
        return message(None, tool_calls=[{
            "function": {"name": "list_dir", "arguments": {"path": "."}},
        }])
    # plain text request (no tools attached): a prose reply to stream
    return message("Meow, I am the e2e brain. The wires are warm.")


class Recorder:
    def __init__(self):
        self.requests: list[dict] = []
        self.lock = threading.Lock()

    def add(self, entry: dict) -> None:
        with self.lock:
            self.requests.append(entry)

    def calls_to(self, model: str) -> int:
        with self.lock:
            return sum(1 for r in self.requests
                       if r["model"] == model and not r["unload"])

    def find(self, predicate):
        with self.lock:
            return [r for r in self.requests if predicate(r)]


class _Handler(BaseHTTPRequestHandler):
    server_version = "ollama-e2e-harness/1.0"
    recorder: Recorder = None  # injected by serve()

    def log_message(self, fmt, *args):  # silence request logging
        pass

    def _json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json({"models": [
                {"name": name, "model": name, "size": 2_500_000_000}
                for name in MODELS]})
        elif self.path == "/api/ps":
            self._json({"models": []})
        else:
            self._json({"error": f"unknown path {self.path}"}, 404)

    def do_POST(self):
        if self.path != "/api/chat":
            self._json({"error": "unknown path"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        messages = body.get("messages") or []
        self.recorder.add({
            "model": body.get("model"),
            "messages": len(messages),
            "tools": bool(body.get("tools")),
            "images": any(m.get("images") for m in messages),
            "stream": bool(body.get("stream")),
            "unload": not messages and body.get("keep_alive") == 0,
        })
        if not messages:  # Ollama unload call
            self._json({"model": body.get("model"), "done": True,
                        "done_reason": "unload"})
            return
        reply = _reply_for(messages, bool(body.get("tools")))
        if not body.get("stream"):
            self._json(reply)
            return
        # NDJSON streaming: content in small chunks, tool_calls + done in the
        # last chunk (the real server's observed behavior).
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        content = str(reply["message"].get("content") or "")
        calls = reply["message"].get("tool_calls")
        step = 12
        for i in range(0, len(content), step):
            chunk = {"message": {"role": "assistant",
                                 "content": content[i:i + step]}}
            self.wfile.write((json.dumps(chunk) + "\n").encode())
            self.wfile.flush()
        last = {"message": {}, "done": True, "done_reason": "stop"}
        if calls:
            last["message"] = {"role": "assistant", "tool_calls": calls}
        self.wfile.write((json.dumps(last) + "\n").encode())
        self.wfile.flush()


def serve(port: int = 11500) -> (str, Recorder, ThreadingHTTPServer):
    """Start the harness on 127.0.0.1:<port>; return (base_url, recorder, srv)."""
    recorder = Recorder()
    _Handler.recorder = recorder
    srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{port}", recorder, srv


if __name__ == "__main__":  # manual smoke: python3 tests/ollama_harness.py
    url, rec, srv = serve()
    print(f"harness listening on {url}; Ctrl+C to stop")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.shutdown()
