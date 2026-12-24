"""Z.ai-backed brain/eyes adapter for testing DEXIWA with a REAL LLM/VLM.

Drops into any slot expecting an OllamaClient: Agent(client=...) and
VisionLoop(client=...). Routes:
- chat(..., images=[b64])  -> z-ai vision CLI  (the EYES)
- chat(..., tools=[...])   -> z-ai chat CLI    (the BRAIN), with a JSON
  tool-call protocol: the model is told to reply either plain text OR
  a single JSON object {"tool": name, "args": {...}}; we parse that into
  the Ollama message shape {"tool_calls": [{"function": {...}}]} so the
  REAL Agent.handle() loop runs unchanged.

This is test harness, not shipped DEXIWA code.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import time

TOOL_PROTOCOL = (
    "TOOL CALL PROTOCOL (strict): If the user's request needs an action, "
    'reply with ONLY a JSON object like {"tool": "tool_name", "args": {...}} '
    "and nothing else. Use ONLY tools from the available tools list. "
    "If no action is needed (pure question/chat), reply with plain text only. "
    "Never wrap JSON in markdown fences. One tool call per reply."
)


def _run_zai(args: list[str], timeout: int = 180) -> str:
    """Run a z-ai CLI command, return stdout; raise RuntimeError on failure."""
    r = subprocess.run(
        ["z-ai", *args], capture_output=True, text=True, timeout=timeout
    )
    if r.returncode != 0:
        raise RuntimeError(f"z-ai exited {r.returncode}: {r.stderr[:300]}")
    return r.stdout


def _extract_content(raw: str) -> str:
    """z-ai prints a JSON blob (and progress lines); find choices[0].message.content."""
    # try to locate a JSON object with a "choices" key in the output
    for m in re.finditer(r"\{.*\}", raw, re.DOTALL):
        try:
            d = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(d, dict) and "choices" in d:
            return str(d["choices"][0]["message"]["content"])
    # fallback: last non-empty line that isn't a rocket/progress line
    for line in reversed(raw.strip().splitlines()):
        if line.strip() and not line.startswith(("🚀", "✅")):
            return line.strip()
    return ""


class ZaiClient:
    """OllamaClient-shaped adapter backed by z-ai chat (brain) / vision (eyes).

    Honest stand-in (probed 2026-12-24): the internal API ignores the
    `model` field and always serves glm-4-plus, so a true small-vs-large
    split is impossible here. Lanes are emulated instead:
    - decision lane (model name starting with "zai-fast"): thinking OFF,
      terse routing prompt -> fast single-shot answers, like a 0.4B model.
    - brain lane (anything else): thinking ON -> slower, deeper reasoning.
    Rate limit (~2 requests/60s window) is handled with pacing + retry.
    """

    def __init__(self, tool_protocol: bool = True, pace_s: float = 35.0):
        self.tool_protocol = tool_protocol
        self.calls: list[dict] = []  # audit log of every chat() invocation
        self.pace_s = pace_s
        self._last_call_ts = 0.0

    # -- OllamaClient surface used by Agent / VisionLoop / main.py --
    def is_alive(self) -> bool:
        return True  # z-ai CLI presence was verified by the caller

    def list_models(self) -> list[str]:
        return ["zai-brain", "zai-vision"]

    def unload(self, model: str) -> bool:
        return True  # no VRAM to manage in a cloud brain

    def loaded_models(self) -> list[str]:
        return []

    def _pace(self):
        """Keep us under the ~2 req/60s API window; blocking but honest."""
        wait = self.pace_s - (time.time() - self._last_call_ts)
        if wait > 0 and self._last_call_ts:
            time.sleep(wait)
        self._last_call_ts = time.time()

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        think: bool | str | None = None,
        keep_alive: str = "30m",
        images: list[str] | None = None,
    ) -> dict:
        self.calls.append(
            {"model": model, "n_msgs": len(messages), "images": bool(images)}
        )
        self._pace()
        if images:
            return self._vision_chat(images[0], messages)
        return self._brain_chat(messages, tools, lane=str(model))

    # -- EYES: screenshot -> z-ai vision --
    def _vision_chat(self, b64_png: str, messages: list[dict]) -> dict:
        question = next(
            (m["content"] for m in reversed(messages) if m.get("content")), ""
        )
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "screen.png")
            with open(path, "wb") as f:
                f.write(base64.b64decode(b64_png))
            raw = _run_zai(
                ["vision", "-p", question, "-i", path, "-o",
                 os.path.join(td, "out.json")]
            )
            out_json = os.path.join(td, "out.json")
            content = ""
            if os.path.isfile(out_json):
                try:
                    d = json.load(open(out_json))
                    content = str(d["choices"][0]["message"]["content"])
                except Exception:
                    content = _extract_content(raw)
            else:
                content = _extract_content(raw)
        if not content:
            raise RuntimeError("vision model returned empty content")
        return {"role": "assistant", "content": content}

    # -- BRAIN: messages + tools -> z-ai chat with JSON tool protocol --
    def _brain_chat(self, messages: list[dict], tools: list[dict] | None,
                    lane: str = "zai-brain") -> dict:
        system = ""
        transcript = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content", ""))
            if role == "system":
                system = content
            elif role == "tool":
                transcript.append(f"[TOOL RESULT {m.get('tool_name', '')}]: {content}")
            elif role == "assistant":
                tc = m.get("tool_calls")
                if tc:
                    fn = tc[0].get("function", {})
                    transcript.append(
                        f"[YOU CALLED TOOL]: {fn.get('name')} {fn.get('arguments')}"
                    )
                else:
                    transcript.append(f"[YOU]: {content}")
            else:
                transcript.append(f"[USER]: {content}")

        if tools and self.tool_protocol:
            names = ", ".join(
                t["function"]["name"] for t in tools if "function" in t
            )
            system = f"{system}\n\nAvailable tools: {names}\n{TOOL_PROTOCOL}"

        prompt = "\n".join(transcript) if transcript else "(empty)"
        # verified: z-ai chat -o writes {choices:[{message:{content}}]} to the file;
        # stdout only carries progress lines -> ALWAYS read the -o file.
        # lane emulation: decision lane runs thinking OFF (fast single-shot,
        # like a small router model); brain lane runs thinking ON (deep).
        with tempfile.TemporaryDirectory() as td:
            out_json = os.path.join(td, "chat.json")
            args = ["chat", "-p", prompt, "-s", system, "-o", out_json]
            if not lane.startswith("zai-fast"):
                args.append("-t")  # thinking ON for the big-brain lane
            _run_zai(args)
            d = json.load(open(out_json))
            content = str(d["choices"][0]["message"]["content"])

        # parse optional JSON tool call out of the reply
        msg: dict = {"role": "assistant", "content": content}
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m and tools and self.tool_protocol:
            try:
                d = json.loads(m.group(0))
                if (
                    isinstance(d, dict)
                    and "tool" in d
                    and isinstance(d.get("args", {}), dict)
                ):
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": str(d["tool"]),
                                    "arguments": d.get("args", {}),
                                }
                            }
                        ],
                    }
            except Exception:
                pass  # plain text reply; leave content as-is
        return msg
