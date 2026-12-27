"""Vision: screenshot -> qwen3.5:4b (chat+VLM hybrid), now with grounding.

The brain and eyes are the SAME model (qwen3.5:4b has chat + VLM in one
set of weights) so there is no VRAM swap at all — vision and text route to
the same resident model, exactly as the user asked (2026-12-25).

v4 additions:
- locate(): grounding via the localdive deixis transplant (grounding.py):
  capture -> "Localize an element ... JSON {x,y} in [0,1000]" ->
  point_from() maps the 0-1000 grid back through the Shot contract
  {origin, scale} to real desktop pixels. This is the find-and-click
  capability ("search for X and click it") every reference repo has
  (localdive grounder.py, NOCA interaction.py grid_point, DeskDive
  tools.rs normalized [0,1] targets).

Contract (spec, checked by tests/test_vision.py):
- look_prompt(question) -> str asking for a compact TEXT description incl.
  visible button text and element positions (never a chat with pixels).
- VisionLoop(client, brain_model, vision_model).look(b64_png, question)
  -> {"ok": True, "description": str}: calls the vision model with the
  image, and the description is strip_thinking-cleaned.
  Any OllamaError -> {"ok": False, "error": ...} (never raises).
- locate(shot, target) -> Point: qwen3.5:4b answers {x,y} in 0-1000
  grid; Point.found=False with a note when the model refuses or gives no
  position. Never raises.
- The description is the ONLY thing that later enters chat context
  (KEY MEMORY TRICK from the plan).
"""

from __future__ import annotations

import re

from ..grounding import build_deixis_prompt, point_from
from ..ollama_client import OllamaClient, OllamaError
from ..platform.interfaces import Point, Shot
from ..prompts import strip_thinking

_THINK_OPEN = "<" + "think>"

#: Grounding answer tokens (localdive grounder.py ANSWER_TOKENS = 128).
ANSWER_TOKENS = 128
#: localdive grounder.py MAX_SIDE = 1920: "small controls get lost at
#: 1280, and Ollama sends the models no more than this" — small enough to
#: be fast on CPU, large enough to find small buttons.
GROUND_MAX_SIDE = 1920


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
    def __init__(self, client: OllamaClient, brain_model: str, vision_model: str,
                 num_ctx: int = 8192):
        self.client = client
        self.brain = brain_model
        self.eyes = vision_model
        # v12.2: image tokens count toward the SAME context as text -- a
        # 1920x1080 screenshot costs ~1-3k tokens on qwen's vision encoder.
        # num_ctx rides on every vision call so the hybrid model is never
        # asked to fit prompt + image + answer inside a stale 4096 runner
        # (localdive _payload pattern; same value as the brain lane).
        self.num_ctx = int(num_ctx)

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
                # v12.2: same options on hybrid and distinct-eyes calls --
                # image tokens eat context either way (localdive _payload).
                options={"num_predict": 300, "num_ctx": self.num_ctx},
            )
            desc = strip_thinking(str(msg.get("content", "")))
            desc = re.sub(r"\s+", " ", desc).strip()
            if not desc:
                return {"ok": False, "error": "vision_model_returned_empty"}
            return {"ok": True, "description": desc}
        except OllamaError as e:
            return {"ok": False, "error": str(e)}

    def locate(self, shot: Shot, target: str) -> Point:
        """Ask the eyes where a thing is; Point in desktop pixels (localdive transplant).

        The image is fitted to GROUND_MAX_SIDE with LANCZOS (small controls
        get lost at lower resolutions — localdive grounder.py _fit), the
        deixis prompt is asked with the image, and the model's {x,y} on a
        0-1000 grid is mapped back through the Shot contract. Never raises;
        a refusal or garbage answer is Point.found=False with a note.
        """
        from ..platform.screen import downscale

        try:
            image, _factor = downscale(shot.image, GROUND_MAX_SIDE)
        except Exception:
            image = shot.image
        model_size = image.size
        b64: str
        try:
            from ..platform.screen import png_base64

            b64 = png_base64(image)
        except Exception:
            return Point(*shot.origin, found=False, note="cannot encode the screenshot")
        prompt = build_deixis_prompt(target)
        try:
            msg = self.client.chat(
                self.eyes,
                [{"role": "user", "content": prompt}],
                think=False,
                keep_alive="30m",  # the hybrid model stays resident
                images=[b64],
                options={"num_predict": ANSWER_TOKENS, "num_ctx": self.num_ctx},
            )
        except OllamaError as e:
            return Point(*shot.origin, found=False, note=str(e))
        reply = str(msg.get("content", ""))
        return point_from(reply, shot, model_size)
