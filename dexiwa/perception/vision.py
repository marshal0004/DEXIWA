"""Vision: screenshot -> moondream, with the 4GB-VRAM model swap.

The brain (qwen3.5:4b) and eyes (moondream) cannot both live in 4GB VRAM.
Verified Ollama mechanism (docs/api.md): POST /api/chat with messages:[],
keep_alive:0 unloads a model (done_reason="unload"). We unload the brain,
ask the vision model, let it expire (keep_alive 0 on its call too), and the
brain reloads on the next chat.

Contract (spec, checked by tests/test_vision.py):
- look_prompt(question) -> str asking for a compact TEXT description incl.
  visible button text and element positions (never a chat with pixels).
- VisionLoop(client, brain_model, vision_model).look(b64_png, question)
  -> {"ok": True, "description": str}: unloads brain, calls vision model
  with the image, and the description is strip_thinking-cleaned.
  Any OllamaError -> {"ok": False, "error": ...} (never raises).
- The description is the ONLY thing that later enters chat context
  (KEY MEMORY TRICK from the plan).
"""

from __future__ import annotations

import re

from ..ollama_client import OllamaClient, OllamaError
from ..prompts import strip_thinking

_THINK_OPEN = "<" + "think>"


def look_prompt(question: str) -> str:
    return (
        "Look at this screenshot of a Linux desktop. "
        "Describe briefly what you see, focusing on what the user asked: "
        f"'{question}'. "
        "Mention window titles, any buttons with their text and where they are "
        "(e.g. top-left, center, bottom-right), any error or dialog text, and "
        "overall screen layout. Max 6 sentences. Plain text only."
    )


class VisionLoop:
    def __init__(self, client: OllamaClient, brain_model: str, vision_model: str):
        self.client = client
        self.brain = brain_model
        self.eyes = vision_model

    def look(self, b64_png: str, question: str) -> dict:
        hybrid = self.brain == self.eyes  # qwen3.5:4b chat+VLM: same weights
        try:
            if not hybrid:
                self.client.unload(self.brain)  # free VRAM (ignore result: best-effort)
            msg = self.client.chat(
                self.eyes,
                [{"role": "user", "content": look_prompt(question)}],
                think=False,
                keep_alive="30m" if hybrid else 0,
                # hybrid: the ONE model stays resident — no swap, no reload.
                # distinct eyes (moondream era): expire immediately, brain
                # reloads on its next call.
                images=[b64_png],
                options=({"num_predict": 300} if hybrid else None),
            )
            desc = strip_thinking(str(msg.get("content", "")))
            desc = re.sub(r"\s+", " ", desc).strip()
            if not desc:
                return {"ok": False, "error": "vision_model_returned_empty"}
            return {"ok": True, "description": desc}
        except OllamaError as e:
            return {"ok": False, "error": str(e)}
