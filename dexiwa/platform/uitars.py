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

T2 Downscale + the no-resize window. Frames are resized (LANCZOS,
   aspect preserved) to land inside BOTH budgets: (a) the pixel
   budget uitars_width x uitars_height (default 1344x756 = 1016064 px,
   1296 image tokens) and (b) the llama-server's no-resize pixel
   window. WHY (v12.4.1, llama.cpp issue #16842): Qwen-VL models need
   >= 1024 image tokens for grounding accuracy -- llama-server warns
   about this at startup. v12.4.2 COORDINATE LAW (live-proven
   2026-12-28: the served model answered y=912 on a 756-px-tall frame
   -- impossible as a pixel, exact on the grid): UI-TARS-2B-SFT
   answers RELATIVE coordinates on a 0-1000 grid (UI-TARS paper
   2501.12326 "outputting relative coordinates normalized to the
   dimensions of the screen"; NOCA coordinate_scale=1000 for the
   qwen family; grounding.point_from runs the same cascade for the
   deixis path). Values > 1000 are UI-TARS-1.5-style absolute pixels
   of the smart-resized image (bytedance README_coordinates.md:
   model_output / resized_dim), which divide by the dims of the image
   WE SENT -- exact only when the server does not resize it: start
   llama-server with --image-min-tokens 1024 --image-max-tokens 1536,
   which pins its window to [802816, 1204224] px (one image token =
   28x28 px; see mtmd-model.h set_limit_image_tokens), and _fit()
   below keeps every frame inside it -- the rescale to desktop pixels
   stays arithmetic inside place(), never a second model call. A
   server that shrinks frames anyway is DETECTED (its reply carries
   timings.prompt_n) and reported once with the fix (v12.4.3: with
   cache_prompt=false and a repeated-frame guard -- a llama-server KV
   cache hit on a repeated image ALSO reads ~7 prompt tokens and is
   not clipping; live 2026-12-28: cached canvas 7, fresh frame 1384).

T3 ROI cropping (the Dexter trick). Follow-up commands ("click the
   button right next to it") crop a uitars_roi_px box (default 952 --
   1156 image tokens, above the 1024-token grounding floor and inside
   the no-resize window) around the cursor; the crop's Shot.origin
   carries the crop offset, so place() adds it back for free
   (localdive grounder.py:77-92 close_up donor). The box SLIDES to
   stay whole at the screen edges (an edge-clamped smaller crop would
   fall outside the no-resize window and the server would resize it,
   breaking the parser math). A failed ROI look falls back to the
   full screen (localdive's looks cascade).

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
import os
import re
import time
import urllib.error
import urllib.request

from ..grounding import place, read_answer
from ..platform.interfaces import Point, Shot

#: UI-TARS preprocessing constants (localdive uitars.py:22-26, verbatim --
#: the model was trained on images snapped to a 28-px grid between these
#: pixel budgets; parse_uitars divides by these dims only for answers
#: OVER 1000 (the absolute-pixel spelling) -- grid answers are
#: dimension-free, and decimals <= 1 are plain fractions).
IMAGE_FACTOR = 28
MIN_PIXELS = 100 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200

#: v12.4.1 (llama.cpp #16842): one llama-server image token = 28x28 px
#: (patch 14 x spatial merge 2 -- mtmd-model.h set_limit_image_tokens:
#: patch_area = patch_size^2 * n_merge^2). The recommended server flags
#: --image-min-tokens 1024 --image-max-tokens 1536 therefore pin the
#: server's no-resize pixel window to [802816, 1204224]: images inside
#: the window pass through UNTOUCHED (so the model answers in the image
#: we sent and parse_uitars stays exact); images outside it get resized
#: by the server and the parser's coordinate math would silently break.
IMAGE_TOKEN_PX = IMAGE_FACTOR * IMAGE_FACTOR
DEFAULT_MIN_IMAGE_TOKENS = 1024
DEFAULT_MAX_IMAGE_TOKENS = 1536


class UITarsError(RuntimeError):
    """The UI-TARS island refused or failed; never leaks to other lanes."""


#: v25: the ONE live hand, set when register_uitars_tools arms it. The
#: brain-facing surface stays the single uitars_click tool (the island
#: law), but look_and_click (tools/desktop.py) checks this instead of
#: grounding through the qwen vision loop — the user's model law:
#: image ACTION goes to the VLA, the planner (qwen3.5) never sees pixels.
#: None when llama-server is down (the vision-loop fallback stays).
SHARED_HAND: "UITarsHand | None" = None


#: v26 -- THE OFFICIAL TEMPLATE, VERBATIM: OSWorld mm_agents/prompts.py
#: UITARS_USR_PROMPT_NOTHOUGHT (the exact benchmark harness prompt the
#: UI-TARS-2B models answer; xlang-ai/OSWorld is the harness ByteDance
#: itself points at -- bytedance/UI-TARS README_coordinates.md: "For
#: complete action space parsing, please refer to OSWorld uitars_agent.py").
#: The v12.4 prompt spelled the action space
#: click(point='<point>x1 y1</point>') -- that is the QWEN2.5-VL format,
#: NOT the one UI-TARS-2B was SFT-trained on; the trained spelling is
#: click(start_box='<|box_start|>(x1,y1)<|box_end|>') with coordinates on
#: the 0-1000 grid. An off-distribution action space is a real
#: grounding-quality defect, and the live 2027-01-02 evidence matches:
#: both "searchbar" answers degenerated to bare start_box='(x,y)' shapes
#: (llama-server strips the <|box|> special tokens from output text) and
#: landed nowhere near the bar. The template below is byte-for-byte the
#: official one: no Thought section (System-1), the fenced Output Format,
#: the FULL action space, {instruction} last. Parsing stays cascade
#: (parse_uitars): <|box_start|>(x,y)<|box_end|>, bare (x,y), and the
#: >1000 absolute-pixel spelling all still parse -- the box tags survive
#: llama-server detokenization only sometimes, and the parser does not care.
OFFICIAL_UITARS_PROMPT = (
    "You are a GUI agent. You are given a task and your action history, "
    "with screenshots. You need to perform the next action to complete "
    "the task. \n"
    "## Output Format\n"
    "```\n"
    "Action: ...\n"
    "```\n"
    "## Action Space\n"
    "click(start_box='<|box_start|>(x1,y1)<|box_end|>')\n"
    "left_double(start_box='<|box_start|>(x1,y1)<|box_end|>')\n"
    "right_single(start_box='<|box_start|>(x1,y1)<|box_end|>')\n"
    "drag(start_box='<|box_start|>(x1,y1)<|box_end|>', "
    "end_box='<|box_start|>(x3,y3)<|box_end|>')\n"
    "hotkey(key='')\n"
    "type(content='') #If you want to submit your input, use \"\\n\" at "
    "the end of `content`.\n"
    "scroll(start_box='<|box_start|>(x1,y1)<|box_end|>', "
    "direction='down or up or right or left')\n"
    "wait() #Sleep for 5s and take a screenshot to check for any changes.\n"
    "finished()\n"
    "call_user() # Submit the task and call the user when the task is "
    "unsolvable, or when you need the user's help.\n"
    "## User Instruction\n"
    "{instruction}\n"
)


def build_uitars_prompt(target: str) -> str:
    """The OFFICIAL System-1 grounding template (OSWorld verbatim, v26).

    No "Thought:" section anywhere -- the model is asked for ONE action,
    and T1's stop token + max_tokens cap the generation to the action
    itself. ``target`` lands in {instruction} EXACTLY as given: ScreenSpot
    grounding instructions are noun phrases ("the search box in the top
    left"), OSWorld tasks are imperative sentences -- both are
    in-distribution, so no rewriting happens here.
    """
    return OFFICIAL_UITARS_PROMPT.replace("{instruction}", str(target))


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
    """The UI-TARS answer reader (localdive uitars.py:55-62 donor + the
    v12.4.2 coordinate cascade).

    UI-TARS-2B-SFT is Qwen2-VL: its answers are RELATIVE coordinates
    on a 0-1000 grid (UI-TARS paper 2501.12326; NOCA
    coordinate_scale=1000 for the qwen family; grounding.point_from
    runs the same cascade for the deixis path). LIVE 2026-12-28 proof:
    the model answered click(start_box='(316,912)') -- stop-trimmed --
    on a 756-px-tall frame: impossible as a pixel of the sent image,
    exact on the grid (the v12.4.1 pixel-only parser rejected it and
    the hand reported "no position"). Values > 1000 are
    UI-TARS-1.5-style absolute pixels of the smart-resized image
    (bytedance README_coordinates.md: model_output / resized_dim);
    decimals <= 1 are plain fractions. A refusal, an out-of-range or
    missing position is Point.found=False with the model's text in
    the note -- never an exception.
    """
    # glue backstop: even with T1 the model can prepend one Thought line;
    # everything after the LAST "Action:" is the action (localdive
    # answer.py strips after the last blank line -- same intent, and this
    # also survives a stop-token-less server)
    if "Action:" in text:
        text = text.rsplit("Action:", 1)[1]
    values = read_answer(text)
    if values is None or not values or min(values) < 0:
        shown = " ".join(text.split())[:120] or "nothing"
        return Point(*shot.origin, found=False,
                     note=f"The vision model gave no position: {shown}")
    if max(values) <= 1 and any(value % 1 for value in values):
        unit = (1.0, 1.0)          # plain fractions (defensive)
    elif max(values) <= 1000:
        unit = (1000.0, 1000.0)    # the UI-TARS-2B grid (live-proven)
    else:
        height, width = smart_resize(model_size[1], model_size[0])
        unit = (float(width), float(height))  # 1.5-style absolute px
    shares = [value / unit[index % 2] for index, value in enumerate(values)]
    if max(shares) > 1:
        shown = " ".join(text.split())[:120] or "nothing"
        return Point(*shot.origin, found=False,
                     note=f"The vision model gave no position: {shown}")
    return place(shares, shot)


def close_up(shot: Shot, center: tuple[int, int], size_px: int) -> Shot | None:
    """T3 donor: localdive grounder.py:77-92 close_up -- cut a box around a
    desktop point (mouse units); the crop's origin carries the offset (in
    the Shot contract's CAPTURED-pixel units), so place() adds it back for
    free. None when the box is too small.

    v12.4.1: the box SLIDES to stay whole instead of clamping at the
    edges. An edge-clamped crop is smaller than size_px, drops below the
    server's no-resize pixel window, and llama-server would resize it --
    which silently breaks parse_uitars's coordinate math. A whole box is
    always exactly size_px x size_px (inside the window by construction,
    for the default 952); None when the frame cannot hold the whole box
    (the caller falls back to the full screen)."""
    size = max(32, int(size_px))
    w, h = shot.image.width, shot.image.height
    if w < size or h < size:
        return None  # the frame cannot hold a whole box
    # desktop -> captured pixels: img = desktop * scale - origin
    cx = center[0] * shot.scale - shot.origin[0]
    cy = center[1] * shot.scale - shot.origin[1]
    half = size // 2
    left = min(max(int(cx) - half, 0), w - size)
    top = min(max(int(cy) - half, 0), h - size)
    origin = (shot.origin[0] + left, shot.origin[1] + top)
    return Shot(
        shot.image.crop((left, top, left + size, top + size)),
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


_SAFE_TARGET = re.compile(r"[^A-Za-z0-9._-]+")


def _save_evidence(shot, target: str, prompt: str, raw: str, prompt_n,
                   directory: str) -> str | None:
    """v26: one ask = two files on disk. Returns the .png path, or None
    when evidence is off / unwritable -- never raises (the ask already
    succeeded; evidence must not kill it).

    <HHMMSS>-<n>-<safe target>.png -- the EXACT fitted frame sent
    <same>.txt -- the prompt, the raw reply, prompt_n, the timestamp
    """
    try:
        os.makedirs(directory, exist_ok=True)
    except Exception:
        return None
    stamp = time.strftime("%H%M%S")
    safe = _SAFE_TARGET.sub("-", str(target).strip())[:40].strip("-") or "ask"
    # unique even when two asks land in the same second
    uniq = f"{stamp}-{int(time.time() * 1000) % 1000:03d}"
    stem = os.path.join(directory, f"{uniq}-{safe}")
    png, txt = stem + ".png", stem + ".txt"
    try:
        shot.image.convert("RGB").save(png, format="PNG")
        with open(txt, "w", encoding="utf-8") as fh:
            fh.write(f"target: {target}\n\n--- prompt sent ---\n{prompt}\n\n"
                     f"--- raw reply ---\n{raw}\n\n"
                     f"prompt_n: {prompt_n}\nwritten: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        return png
    except Exception:
        return None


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
        width: int = 1344,
        height: int = 756,
        roi_px: int = 952,
        max_tokens: int = 48,
        timeout: float = 20.0,
        min_image_tokens: int = DEFAULT_MIN_IMAGE_TOKENS,
        max_image_tokens: int = DEFAULT_MAX_IMAGE_TOKENS,
        frame_source=None,
        hands=None,
        http=None,
        evidence: bool = False,
        evidence_dir: str = "",
        look_max_tokens: int = 200,
    ) -> None:
        self.url = str(url or "").rstrip("/")
        self.model = model
        self.width = int(width)
        self.height = int(height)
        self.roi_px = int(roi_px)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        # the no-resize window: mirrors the llama-server flags
        # --image-min-tokens / --image-max-tokens (v12.4.1; see the module
        # docstring). min wins if the values are crossed.
        self.min_image_tokens = max(1, int(min_image_tokens))
        self.max_image_tokens = max(self.min_image_tokens, int(max_image_tokens))
        self.min_window_px = self.min_image_tokens * IMAGE_TOKEN_PX
        self.max_window_px = self.max_image_tokens * IMAGE_TOKEN_PX
        self._clip_warning_shown = False
        # v12.4.3: the last sent image payload -- a REPEATED frame is a
        # llama-server prompt-cache hit (prompt_n ~ 7), not a resize
        self._last_image_b64: str | None = None
        # v26 -- the EVIDENCE law (the user's "no more guessing" law):
        # every grounding ask writes the EXACT fitted frame it sent plus
        # the model's raw reply to disk, so a bad click can be SEEN after
        # the fact instead of re-guessed. OFF by default here so direct
        # constructors (tests, probes) stay hermetic; PRODUCTION arms it
        # via register_uitars_tools (cfg.uitars_evidence, default on) and
        # the live probe arms it explicitly. A set failure is swallowed
        # (ground control never dies for evidence).
        self.evidence = bool(evidence)
        # expanduser ALWAYS (config.json may carry the literal "~"
        # spelling; an unexpanded path lands evidence under a literal
        # "./~/" directory -- caught in the v26 drill)
        self.evidence_dir = os.path.expanduser(
            str(evidence_dir or "").strip() or "~/.cache/dexiwa/ground")
        self.look_max_tokens = max(32, int(look_max_tokens))
        self._evidence_n = 0
        self.last_evidence: str | None = None  # the newest ask's .png path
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

    def _window_px(self, size: tuple[int, int]) -> int:
        """The 28-grid pixel count the server sees for an image of this
        size (its calc_size_preserved_ratio rounds to the 28 grid first;
        only the ROUNDED count decides whether it resizes)."""
        h, w = smart_resize(size[1], size[0])
        return w * h

    def _fit(self, shot: Shot) -> Shot:
        """T2: land the frame inside the server's no-resize pixel window
        (see the module docstring: outside it, llama-server resizes the
        image and parse_uitars's coordinate math silently breaks), at
        about uitars_width x uitars_height pixels, aspect PRESERVED --
        place() maps both axes through the one scale, so a stretched fit
        would displace every click on a non-16:9 display.

        A frame already inside the window is sent AS IS (no quality
        loss, e.g. a 1366x768 capture). A 16:9 1920x1080 frame lands
        exactly on 1344x756 (1296 image tokens, above the 1024-token
        grounding floor of llama.cpp #16842)."""
        image = shot.image
        w, h = image.size
        if w <= 0 or h <= 0:
            return shot
        if self.min_window_px <= self._window_px((w, h)) <= self.max_window_px:
            return shot  # already inside the no-resize window
        target_px = float(self.width) * float(self.height)
        scale = math.sqrt(target_px / (w * h))
        new_w = new_h = 0
        for _ in range(6):  # nudge until the ROUNDED result is in-window
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            if self._window_px((new_w, new_h)) >= self.min_window_px:
                break
            scale *= 1.06  # too small after rounding: grow a little
        if (new_w, new_h) == (w, h):
            return shot
        logical_w = w / shot.scale if shot.scale else 0.0
        new_scale = (new_w / logical_w) if logical_w > 0 else shot.scale
        return Shot(
            image=_resize_lanczos(image, new_w, new_h),
            monitor=shot.monitor,
            origin=shot.origin,
            scale=new_scale,
            display_scale=shot.display_scale,
        )

    # ---------- the ask (T1 lives in the request body) ----------

    def expected_image_tokens(self, shot: Shot) -> int:
        """The 28-grid image-token count of the frame as we send it
        (what a llama-server inside our no-resize window will encode)."""
        return self._window_px(shot.image.size) // IMAGE_TOKEN_PX

    def _warn_if_server_shrank_the_frame(self, data: dict, shot: Shot,
                                         image_b64: str) -> None:
        """v12.4.2/#16842 detector, v12.4.3 cache-proofed: llama-server
        reports timings.prompt_n per reply. Below the frame's own image
        tokens the server is RESIZING frames down (its --image-max-tokens
        sits under our window) -- llama.cpp #16842 token starvation and
        blurry grounding. Said ONCE per hand, with the fix. A REPEATED
        image is skipped: a prompt-cache hit also reports a tiny prompt_n
        (live 2026-12-28: 7 for the cached canvas, 1384 for a fresh frame)
        and is NOT clipping."""
        if self._clip_warning_shown:
            return
        repeated = image_b64 == self._last_image_b64
        self._last_image_b64 = image_b64
        if repeated:
            return  # the same frame again: served from KV, not resized
        prompt_n = (data.get("timings") or {}).get("prompt_n")
        if not isinstance(prompt_n, (int, float)) or isinstance(prompt_n, bool):
            return
        expected = self.expected_image_tokens(shot)
        if prompt_n >= expected - 32:
            return
        self._clip_warning_shown = True
        print(
            f"[uitars] llama-server used {int(prompt_n)} prompt tokens for a "
            f"frame carrying ~{expected} image tokens -- it is RESIZING "
            f"frames down (llama.cpp #16842: Qwen-VL grounding needs "
            f">= 1024 image tokens). Restart it with --image-min-tokens "
            f"{self.min_image_tokens} --image-max-tokens "
            f"{self.max_image_tokens} to match the no-resize window."
        )

    def _request(self, shot: Shot, target: str) -> tuple[str, dict]:
        """One model round-trip -> (raw action text, server reply).

        v26: the prompt is the OFFICIAL template and the ask leaves its
        EVIDENCE on disk (the fitted frame + the prompt + the raw reply),
        so a bad click is SEEN after the fact instead of re-guessed.
        """
        prompt = build_uitars_prompt(target)
        image_b64 = _jpeg_b64(shot.image)
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {  # image first (localdive vision_message image_first)
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64," + image_b64
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            # v26: 48, not 18 -- the official action spelling
            # click(start_box='<|box_start|>(x,y)<|box_end|>') is 14-20
            # tokens and 18 could truncate a legitimate one.
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "stream": False,
            "stop": ["')"],                # T1: stop right after the action
            # v12.4.3: llama-server's prompt cache serves a REPEATED image
            # from KV and reports timings.prompt_n ~ 7 -- indistinguishable
            # from #16842 clipping by the number alone. Ask for full
            # processing every time: a live screen rarely repeats a frame,
            # so the KV saving is ~zero and the clip detector stays truthful
            "cache_prompt": False,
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
        self._warn_if_server_shrank_the_frame(data, shot, image_b64)
        if self.evidence:
            prompt_n = (data.get("timings") or {}).get("prompt_n")
            self.last_evidence = _save_evidence(
                shot, target, prompt, text, prompt_n, self.evidence_dir)
            if self.last_evidence:
                self._evidence_n += 1
                print(f"[uitars] evidence #{self._evidence_n}: {self.last_evidence}"
                      " (+ .txt with the prompt and the raw reply)")
        return text, data

    def _ask(self, shot: Shot, target: str) -> Point:
        text, _ = self._request(shot, target)
        return parse_uitars(text, shot, shot.image.size)

    def look(self, shot: Shot, question: str) -> str:
        """v26 -- the eyes: ask the VLA about the frame, get text.

        The user's model law (2027-01-02, final form): image ANALYSIS
        goes ONLY through the UI-TARS island -- qwen3.5 stays the text
        planner and never sees a pixel. UI-TARS-2B-SFT is an action model
        first (VisualWebBench 72.9), so the answer is brief and factual,
        never a substitute for the brain's reasoning -- exactly what the
        eyes should be.
        """
        image_b64 = _jpeg_b64(shot.image)
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {
                            "url": "data:image/jpeg;base64," + image_b64}},
                        {"type": "text", "text": (
                            "Look at this screenshot of a desktop. Answer the "
                            f"question in one or two short plain sentences. "
                            f"Question: {question}")},
                    ],
                }
            ],
            "max_tokens": self.look_max_tokens,
            "temperature": 0,
            "stream": False,
            "cache_prompt": False,
        }
        data = self._http(body)
        try:
            return str((data.get("choices") or [{}])[0]
                       .get("message", {}).get("content", "")).strip()
        except (IndexError, AttributeError, TypeError):
            raise UITarsError("llama-server reply had no message content") from None

    def frame(self) -> Shot:
        """v26: one capture for callers outside the island (the eyes
        tool). Raises UITarsError when no capture backend exists."""
        return self._frames()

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
            # v12.4.1: a crop outside the no-resize window would be
            # resized by the server (broken parser math) -- skip it
            if crop is not None and (
                    self.min_window_px
                    <= self._window_px(crop.image.size)
                    <= self.max_window_px):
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
