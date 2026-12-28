"""UI-TARS-2B: the isolated VLA hand (llama.cpp llama-server, GGUF).

v12.4 (2026-12-28). qwen3.5:2b stays the brain/planner; UI-TARS-2B is the
pointing hand for pixel-accurate clicks on the live screen.

ISOLATION LAW (user requirement + DeskDive src/models/motor/grounding/
mod.rs:413: "Native grounding tags describe one point. No action enters
the Brain tool protocol."): this module is an island. It has its own
error type (UITarsError), its own config block (uitars_*), its own HTTP
client, and exactly ONE brain-facing tool (tools/uitars_tools.py
uitars_click). Every failure here returns a clean one-line error or an
unregistered tool -- a dead llama-server can never break the brain, the
eyes (look_and_click), or the Dexter hands.

The four RTX 2050 real-time techniques (user spec, 2026-12-28) -- from
~3 s per grounding call down to ~300-500 ms:

T1 System-1 prompting. The grounding template below (localdive
   src/localdive/grounding/uitars.py:12-19, VERBATIM) has NO Thought
   section; sampling carries stop=["')"] (right after the closing
   parenthesis of the action) and max_tokens=18 (config
   uitars_max_tokens). Generating just click(...) is ~8-10 tokens,
   ~150 ms on an RTX 2050.

T2 Downscale + visual-token limit. Frames are resized to
   uitars_width x uitars_height (default 960x540, LANCZOS) before the
   request; UI-TARS answers in pixels of the image after ITS OWN
   smart_resize preprocessing, and parse_uitars (localdive donor,
   verbatim) divides by the smart_resize dims and maps the shares back
   through the Shot contract -- so the 2x rescale to desktop pixels is
   arithmetic inside place(), never a second model call. (Server side,
   start llama-server with --image-max-tokens 512 to cap the mmproj
   budget too.)

T3 ROI cropping (the Dexter trick). Follow-up commands ("click the
   button right next to it") crop a uitars_roi_px box (default 400)
   around the cursor; the crop's Shot.origin carries the crop offset,
   so place() adds it back for free (localdive grounder.py:77-92
   close_up donor). A failed ROI look falls back to the full screen
   (localdive's looks cascade).

T4 Hybrid loop. ONE VLA call per click produces the target (x, y)
   (~350 ms with T1+T2); the pointer then GLIDES there on a ~100 ms
   eased curve (glide() below, DeskDive src/desktop/driver.rs:978-1050
   travel() constants, Standard pacing) through the SAME input backend
   the actuator uses. The VLA is never inside the movement loop.
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
import urllib.error
import urllib.request

from ..grounding import place, read_answer
from ..platform.interfaces import Point, Shot

#: UI-TARS preprocessing constants (localdive uitars.py:22-26, verbatim --
#: the model was trained on images snapped to a 28-px grid between these
#: pixel budgets; parse_uitars MUST divide by exactly these dims).
IMAGE_FACTOR = 28
MIN_PIXELS = 100 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200


class UITarsError(RuntimeError):
    """The UI-TARS island refused or failed; never leaks to other lanes."""


def build_uitars_prompt(target: str) -> str:
    """The System-1 grounding template (localdive uitars.py:12-19, VERBATIM).

    No "Thought:" section anywhere -- the model is asked for ONE action,
    and T1's stop token + max_tokens cap the generation to the action
    itself. This is the exact template UI-TARS-2B was trained on for
    grounding; both output spellings it produces,
    ``click(start_box='(x,y)')`` and ``click(point='<point>x y</point>')``,
    are parsed by parse_uitars below.
    """
    return (
        "You are a GUI agent. You are given a task and your action history, with screenshots. "
        "You need to perform the next action to complete the task. \n\n"
        "## Output Format\n\nAction: ...\n\n\n"
        "## Action Space\nclick(point='<point>x1 y1</point>'')\n\n"
        f"## User Instruction\n{target}"
    )


def _round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def _ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """UI-TARS's own preprocessing resize (localdive uitars.py:34-52,
    VERBATIM): snap to the 28-px grid inside the pixel budgets. The model
    ANSWERS in pixels of the image after this resize, so the parser must
    use the same numbers."""
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError("Image aspect ratio exceeds the UI-TARS limit")
    resized_height = max(IMAGE_FACTOR, _round_by_factor(height, IMAGE_FACTOR))
    resized_width = max(IMAGE_FACTOR, _round_by_factor(width, IMAGE_FACTOR))
    if resized_height * resized_width > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        resized_height = _floor_by_factor(height / beta, IMAGE_FACTOR)
        resized_width = _floor_by_factor(width / beta, IMAGE_FACTOR)
    elif resized_height * resized_width < min_pixels:
        beta = math.sqrt((height * width) / min_pixels)
        resized_height = _ceil_by_factor(height / beta, IMAGE_FACTOR)
        resized_width = _ceil_by_factor(width / beta, IMAGE_FACTOR)
    return resized_height, resized_width


def parse_uitars(text: str, shot: Shot, model_size: tuple[int, int]) -> Point:
    """(localdive uitars.py:55-62, VERBATIM except the Action: backstop).

    UI-TARS answers in pixels of the image AFTER ITS OWN resizing:
    divide by the smart_resize dims, then place() maps the shares back
    through {origin, scale} to desktop pixels. A refusal, an out-of-range
    or missing position is Point.found=False with the model's text in
    the note -- never an exception.
    """
    # glue backstop: even with T1 the model can prepend one Thought line;
    # everything after the LAST "Action:" is the action (localdive
    # answer.py strips after the last blank line -- same intent, and this
    # also survives a stop-token-less server)
    if "Action:" in text:
        text = text.rsplit("Action:", 1)[1]
    values = read_answer(text)
    height, width = smart_resize(model_size[1], model_size[0])
    shares = [value / (height if index % 2 else width) for index, value in enumerate(values or [])]
    if not shares or min(shares) < 0 or max(shares) > 1:
        shown = " ".join(text.split())[:120] or "nothing"
        return Point(*shot.origin, found=False,
                     note=f"The vision model gave no position: {shown}")
    return place(shares, shot)


def close_up(shot: Shot, center: tuple[int, int], size_px: int) -> Shot | None:
    """T3 donor: localdive grounder.py:77-92 close_up -- cut a box around a
    desktop point (mouse units); the crop's origin carries the offset (in
    the Shot contract's CAPTURED-pixel units), so place() adds it back for
    free. None when the box is too small."""
    half = max(16, int(size_px)) // 2
    # desktop -> captured pixels: img = desktop * scale - origin
    cx = center[0] * shot.scale - shot.origin[0]
    cy = center[1] * shot.scale - shot.origin[1]
    left = max(0, int(cx) - half)
    top = max(0, int(cy) - half)
    right = min(shot.image.width, int(cx) + half)
    bottom = min(shot.image.height, int(cy) + half)
    if right - left < 32 or bottom - top < 32:
        return None
    origin = (shot.origin[0] + left, shot.origin[1] + top)
    return Shot(
        shot.image.crop((left, top, right, bottom)),
        shot.monitor,
        origin,
        shot.scale,
        display_scale=shot.display_scale,
    )


def glide(backend, target: tuple[int, int], check=None) -> None:
    """T4 donor: DeskDive src/desktop/driver.rs:978-1050 travel(), Standard
    pacing constants -- duration = (90 ms + 0.20 * distance) clamped to
    [90, 220] ms, 60 Hz ticks, ease-out 1-(1-t)^2, duplicate points
    skipped, samples anchored to the schedule, exact arrival at the end.
    The VLA is NEVER in this loop: it computed the target once."""
    from_pos = backend.position()
    to = (int(target[0]), int(target[1]))
    if (int(from_pos[0]), int(from_pos[1])) == to:
        return
    dx = float(to[0] - from_pos[0])
    dy = float(to[1] - from_pos[1])
    duration_ms = max(90.0, min(220.0, 90.0 + 0.20 * math.hypot(dx, dy)))
    ticks = max(1, round(duration_ms * 60 / 1000))
    began = time.monotonic()
    last = (int(from_pos[0]), int(from_pos[1]))
    for i in range(1, ticks + 1):
        if check is not None:
            check()
        t = float(i) / float(ticks)
        eased = 1.0 - (1.0 - t) ** 2  # Standard pacing (Calm would be smoothstep)
        point = (
            int(round(from_pos[0] + dx * eased)),
            int(round(from_pos[1] + dy * eased)),
        )
        if point == last or point == to:
            continue
        backend.move_to(*point)
        last = point
        # anchor every sample to the start so a slow backend never
        # accumulates delay (driver.rs "Anchor every sample")
        due = began + (duration_ms / 1000.0) * i / ticks
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
    if check is not None:
        check()
    backend.move_to(*to)  # exact arrival (driver.rs final motion(to))


def _jpeg_b64(image, quality: int = 90) -> str:
    """JPEG q90, the proven VLA encode (DeskDive fp16 path; dexiwa
    platform/dexter.py _jpeg uses q90 for the same reason)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _http_post_json(url: str, body: dict, timeout: float) -> dict:
    """One llama-server round-trip. Raises UITarsError; never returns junk."""
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:160]
        except Exception:
            pass
        raise UITarsError(f"llama-server HTTP {e.code}: {detail}") from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise UITarsError(f"llama-server unreachable: {e}") from None


def uitars_available(url: str, timeout: float = 2.5) -> bool:
    """Health probe: llama-server answers GET <url>/models (the OpenAI-
    compatible models list). Cheap, cached by the caller if needed."""
    base = str(url or "").rstrip("/")
    if not base:
        return False
    try:
        with urllib.request.urlopen(base + "/models", timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


class UITarsHand:
    """The VLA hand: locate(target) -> desktop Point; click(x, y) glides
    and presses through the actuator's backend. Everything injectable
    (frame source, hands, http) so tests never need a llama-server."""

    def __init__(
        self,
        url: str,
        model: str = "ui-tars-2b",
        width: int = 960,
        height: int = 540,
        roi_px: int = 400,
        max_tokens: int = 18,
        timeout: float = 20.0,
        frame_source=None,
        hands=None,
        http=None,
    ) -> None:
        self.url = str(url or "").rstrip("/")
        self.model = model
        self.width = int(width)
        self.height = int(height)
        self.roi_px = int(roi_px)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self._frame_source = frame_source
        self._hands = hands
        self._http = http or (lambda body: _http_post_json(
            self.url + "/chat/completions", body, self.timeout))

    # ---------- the frame (T2 happens inside _fit) ----------

    def _frames(self):
        if self._frame_source is not None:
            return self._frame_source()  # injectable (tests)
        from .. import platform as _pf

        scr = None
        try:
            scr = _pf.screen()
        except Exception:
            scr = None
        if scr is None:
            raise UITarsError(
                "no capture backend for the VLA hand (the portal/screen "
                "layer is unavailable on this machine)"
            )
        return scr.capture()

    def _fit(self, shot: Shot) -> Shot:
        """T2: resize to uitars_width x uitars_height (LANCZOS). The scale
        shrinks with the image (desktop units spanned stay the same), so
        place()'s rescale math stays exact: desktop = origin + share *
        image_size / scale."""
        w, h = self.width, self.height
        if shot.image.size == (w, h):
            return shot
        logical_w = shot.image.width / shot.scale if shot.scale else 0.0
        scale = (w / logical_w) if logical_w > 0 else shot.scale
        image = _resize_lanczos(shot.image, w, h)
        return Shot(
            image=image,
            monitor=shot.monitor,
            origin=shot.origin,
            scale=scale,
            display_scale=shot.display_scale,
        )

    # ---------- the ask (T1 lives in the request body) ----------

    def _ask(self, shot: Shot, target: str) -> Point:
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {  # image first (localdive vision_message image_first)
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                       + _jpeg_b64(shot.image)
                            },
                        },
                        {"type": "text", "text": build_uitars_prompt(target)},
                    ],
                }
            ],
            "max_tokens": self.max_tokens,  # T1: click(...) is ~10 tokens
            "temperature": 0,
            "stream": False,
            "stop": ["')"],                # T1: stop right after the action
        }
        data = self._http(body)
        try:
            text = str(
                (data.get("choices") or [{}])[0]
                .get("message", {})
                .get("content", "")
            )
        except (IndexError, AttributeError, TypeError):
            raise UITarsError("llama-server reply had no message content") from None
        if not text.strip():
            raise UITarsError("llama-server replied with an empty action")
        return parse_uitars(text, shot, shot.image.size)

    # ---------- the public surface (used by tools/uitars_tools) ----------

    def locate(self, target: str, roi_center: tuple[int, int] | None = None) -> Point:
        """T3 looks cascade: the cursor-centered ROI crop first when a
        center is given, then the full fitted screen (localdive
        grounder.py locate looks order). Never raises for a not-found;
        raises UITarsError only for transport/capture failures."""
        shot = self._frames()
        looks: list[Shot] = []
        if roi_center is not None:
            crop = close_up(shot, roi_center, self.roi_px)
            if crop is not None:
                looks.append(crop)
        looks.append(self._fit(shot))
        note = ""
        for look in looks:
            point = self._ask(look, target)
            if point.found:
                return point
            note = point.note or note
        return Point(*shot.origin, found=False, note=note or "not visible")

    def cursor(self) -> tuple[int, int] | None:
        hands = self._hands_or_none()
        if hands is None:
            return None
        backend = getattr(hands, "backend", None) or hands
        try:
            pos = backend.position()
            return int(pos[0]), int(pos[1])
        except Exception:
            return None

    def _hands_or_none(self):
        if self._hands is not None:
            return self._hands
        from .. import platform as _pf

        try:
            return _pf.actuator()
        except Exception:
            return None

    def click(self, x: int, y: int, button: str = "left", count: int = 1,
              check=None) -> None:
        """T4: ONE glide on the eased curve, then the proven actuator
        click (hold timing, stop checks) at the exact target."""
        hands = self._hands_or_none()
        if hands is None:
            raise UITarsError(
                "no input backend for the VLA click (neither the GNOME "
                "portal nor an actuator is available)"
            )
        backend = getattr(hands, "backend", None) or hands
        try:
            glide(backend, (int(x), int(y)), check=check)  # T4
        except UITarsError:
            raise
        except Exception as exc:
            raise UITarsError(f"glide failed: {exc}") from None
        try:
            for _ in range(max(1, min(3, int(count)))):
                hands.click(int(x), int(y), button=button)
        except Exception as exc:
            raise UITarsError(f"click failed: {exc}") from None


def _resize_lanczos(image, w: int, h: int):
    from PIL import Image

    return image.resize((w, h), Image.Resampling.LANCZOS)
