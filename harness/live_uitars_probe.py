#!/usr/bin/env python3
"""Live UI-TARS island probe (v12.4.2) -- ONE command that settles every
open question from the 2026-12-28 live run:

  1. Is llama-server up?                 (health probe)
  2. Is it resizing our frames?          (the reply's timings.prompt_n vs
                                         the 28-grid token count of the
                                         frame we sent -- the llama.cpp
                                         #16842 starvation detector)
  3. Which coordinate convention does    (two synthetic targets at KNOWN
     the served model ACTUALLY speak?     positions on a 1344x756 canvas:
                                         the 0-1000 grid (UI-TARS paper,
                                         live-proven 2026-12-28) vs
                                         absolute pixels (bytedance
                                         README_coordinates.md). The
                                         PRODUCTION pipeline must land
                                         within 60 px of ground truth)
  4. Does the live screen locate work?   (portal frame -> "the clock in
                                         the top bar"; the frame is saved
                                         to /tmp for eyeballing)

Usage:
  python3 harness/live_uitars_probe.py            # everything (Levels 1-3)
  python3 harness/live_uitars_probe.py selftest   # synthetic only (verify.sh 6d)

Exit code 0 = the check passed; 1 = it did not. Every verdict is one
plain-text line, so a paste of the output is a complete diagnosis.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import contextlib  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

from PIL import Image, ImageDraw  # noqa: E402

from dexiwa.config import get_config  # noqa: E402
from dexiwa.grounding import read_answer  # noqa: E402
from dexiwa.platform.interfaces import Shot  # noqa: E402
from dexiwa.platform.uitars import UITarsHand, uitars_available  # noqa: E402

#: the T2 frame, already on the 28-grid and inside the no-resize window
#: (1296 image tokens -- above the 1024-token grounding floor of
#: llama.cpp #16842). The canvas is sent UNTOUCHED by _fit().
CANVAS_W, CANVAS_H = 1344, 756
TOLERANCE_PX = 60  # a 2B pointing at a ~100-px target lands within this

#: two targets whose grid and pixel readings are >200 px apart, so the
#: convention is decided without ambiguity: red circle center (400, 650)
#: grid-answers (298, 860); blue square center (1000, 220) grid-answers
#: (744, 291). A pixel-spelling model answers the centers themselves.
TARGETS = (("the red circle", (400, 650)), ("the blue square", (1000, 220)))


def _synthetic_frame(nonce: int = 0) -> Image.Image:
    """The two-target canvas, plus a per-request NONCE: 3 varying pixels
    in the bottom-left corner (far from both targets). v12.4.3 live
    finding: llama-server's prompt cache served the byte-identical
    v12.4.2 canvas from KV and reported prompt_n=7 (vs 1384 for a fresh
    frame), which the clip detector misread as resizing. A unique image
    per request makes a cache hit impossible, so timings.prompt_n is
    always the true encoding cost."""
    image = Image.new("RGB", (CANVAS_W, CANVAS_H), (36, 40, 46))
    draw = ImageDraw.Draw(image)
    for x in range(0, CANVAS_W, 96):  # faint texture (never a flat field)
        draw.line((x, 0, x, CANVAS_H), fill=(46, 50, 57), width=3)
    draw.ellipse((400 - 50, 650 - 50, 400 + 50, 650 + 50), fill=(225, 62, 62))
    draw.rectangle((1000 - 45, 220 - 45, 1000 + 45, 220 + 45), fill=(64, 96, 235))
    px = 6 + (nonce % 48)
    draw.point((px, CANVAS_H - 8), fill=(255, 255, 255))
    draw.point((px + 1, CANVAS_H - 8),
               fill=(255, 0, 0) if nonce % 2 else (0, 255, 0))
    draw.point((px, CANVAS_H - 7), fill=((nonce * 37) % 256, 0, 0))
    return image


def _make_hand(cfg, frame_source=None):
    """The PRODUCTION hand (same knobs uitars_tools registers it with),
    with a recording http wrapper so the raw reply is kept."""
    hand = UITarsHand(
        str(cfg.uitars_url),
        model=str(cfg.uitars_model),
        width=int(cfg.uitars_width),
        height=int(cfg.uitars_height),
        roi_px=int(cfg.uitars_roi_px),
        max_tokens=int(cfg.uitars_max_tokens),
        timeout=float(cfg.uitars_timeout_s),
        min_image_tokens=int(cfg.uitars_min_image_tokens),
        max_image_tokens=int(cfg.uitars_max_image_tokens),
        frame_source=frame_source,
    )
    real_http, seen = hand._http, {}

    def _recording(body):
        data = real_http(body)
        seen["data"] = data
        return data

    hand._http = _recording
    return hand, seen


def _last_reply(seen: dict) -> tuple[str, int | None]:
    data = seen.get("data") or {}
    try:
        text = str((data.get("choices") or [{}])[0]
                   .get("message", {}).get("content", ""))
    except (IndexError, AttributeError, TypeError):
        text = ""
    prompt_n = (data.get("timings") or {}).get("prompt_n")
    if isinstance(prompt_n, bool) or not isinstance(prompt_n, (int, float)):
        prompt_n = None
    return text, (int(prompt_n) if prompt_n is not None else None)


def _two_values(raw: str):
    """The first (x, y) pair of the model's action, Action:-stripped."""
    text = raw.rsplit("Action:", 1)[1] if "Action:" in raw else raw
    values = read_answer(text)
    if values and len(values) >= 2:
        return float(values[0]), float(values[1])
    return None


def selftest(cfg) -> int:
    """Synthetic two-target test through the production pipeline. Prints
    exactly ONE verdict line (verify.sh 6d matches its first word)."""
    if not uitars_available(str(cfg.uitars_url)):
        print(f"unreachable: llama-server not answering at {cfg.uitars_url}")
        return 1
    # v12.4.3: a UNIQUE canvas per request (nonce pixels) -- the prompt
    # cache cannot answer from KV, so the clip measurement is always cold
    nonce = int(time.time_ns() % 900_000)

    def frame() -> Shot:
        nonlocal nonce
        nonce += 1
        return Shot(_synthetic_frame(nonce), 1, (0, 0), 1.0)

    hand, seen = _make_hand(cfg, frame_source=frame)
    expected = hand.expected_image_tokens(frame())

    rows = []
    prompt_n = None
    for name, truth in TARGETS:
        # the hand's one-time clip warning goes to STDERR here: selftest's
        # stdout is a one-line protocol verify.sh matches on, and the
        # 'clipped' verdict below already carries the same information
        with contextlib.redirect_stdout(sys.stderr):
            point = hand.locate(name)  # production path: fit -> ask -> parse
        raw, pn = _last_reply(seen)
        if pn is not None:
            prompt_n = pn
        values = _two_values(raw)
        if values is None or not point.found:
            print(f"no_position raw={raw.strip()[:60]!r}"
                  + (f" prompt_n={prompt_n}" if prompt_n is not None else ""))
            return 1
        grid = (values[0] / 1000.0 * CANVAS_W, values[1] / 1000.0 * CANVAS_H)
        pixel = (values[0], values[1])
        g_err = math.hypot(grid[0] - truth[0], grid[1] - truth[1])
        p_err = (math.hypot(pixel[0] - truth[0], pixel[1] - truth[1])
                 if values[0] <= CANVAS_W and values[1] <= CANVAS_H
                 else float("inf"))
        prod_err = math.hypot(point.x - truth[0], point.y - truth[1])
        rows.append((name, g_err, p_err, prod_err, raw))

    clipped = prompt_n is not None and prompt_n < expected - 32
    if clipped:
        print(f"clipped prompt_n={prompt_n} but the frame carries {expected} "
              f"image tokens -- llama-server is RESIZING frames down; restart "
              f"it with --image-min-tokens {hand.min_image_tokens} "
              f"--image-max-tokens {hand.max_image_tokens} (llama.cpp #16842)")
        return 1
    pn = f" prompt_n={prompt_n}" if prompt_n is not None else ""
    if all(r[3] <= TOLERANCE_PX for r in rows):
        convention = ("grid" if sum(r[1] for r in rows) <= sum(r[2] for r in rows)
                      else "pixels")
        detail = " ".join(f"{r[0].split()[-1]}={min(r[1], r[2]):.0f}px" for r in rows)
        print(f"ok convention={convention} {detail} image_tokens={expected}{pn}")
        return 0
    if all(min(r[1], r[2]) <= TOLERANCE_PX for r in rows):
        # the model speaks the OTHER spelling: one branch of parse_uitars's
        # cascade is right, the priority just needs flipping
        detail = " ".join(f"{r[0].split()[-1]}: grid={r[1]:.0f}px "
                          f"pixel={r[2]:.0f}px" for r in rows)
        print(f"wrong_convention {detail} -- the model's spelling is clear but "
              f"parse_uitars picked the other reading; paste this line")
        return 1
    detail = " ".join(f"{r[0].split()[-1]}: grid={r[1]:.0f}px pixel={r[2]:.0f}px "
                      f"raw={r[4].strip()[:36]!r}" for r in rows)
    print(f"off_target {detail} -- the model saw the canvas but pointed "
          f"elsewhere; run the full probe and paste everything")
    return 1


def full(cfg) -> int:
    print(f"config: url={cfg.uitars_url} model={cfg.uitars_model} "
          f"window=[{cfg.uitars_min_image_tokens},{cfg.uitars_max_image_tokens}] "
          f"tokens frame={cfg.uitars_width}x{cfg.uitars_height} "
          f"roi={cfg.uitars_roi_px}px")
    print("-- 1-2-3: the synthetic self-test --")
    rc = selftest(cfg)

    print("-- 4: the live screen --")
    try:
        from dexiwa import platform

        scr = platform.screen()
        if scr is None:
            print("[!!] no capture backend (platform.screen() is None) -- "
                  "on GNOME Wayland check python3-gi and the portal consent")
            return 1
        shot = scr.capture()
    except Exception as exc:  # noqa: BLE001 -- the probe reports, never crashes
        print(f"[!!] screen capture failed: {exc}")
        return 1
    image = shot.image
    try:
        from dexiwa.platform import is_blank

        blank = is_blank(image)
    except Exception:  # noqa: BLE001
        blank = "?"
    out = "/tmp/dexiwa_uitars_frame.png"
    image.save(out)
    print(f"[ok] frame {image.size[0]}x{image.size[1]} origin={shot.origin} "
          f"scale={shot.scale:.3f} blank={blank}")
    print(f"[ok] frame saved: {out} (open it -- you should see your desktop)")

    hand, seen = _make_hand(cfg)
    target = "the clock in the top bar"
    point = hand.locate(target)
    raw, prompt_n = _last_reply(seen)
    print(f"raw answer: {raw.strip()[:120]!r}"
          + (f" (prompt_n={prompt_n})" if prompt_n is not None else ""))
    if not point.found:
        print(f"[!!] not found: {point.note}")
        return 1
    print(f"[ok] desktop point: ({point.x}, {point.y})")
    logical_h = (image.size[1] / shot.scale) if shot.scale else image.size[1]
    if point.y <= max(48.0, 0.08 * logical_h):
        print("[ok] the point IS in the top bar -- the VLA hand works "
              "end to end (Levels 1-3 complete)")
        return rc  # the self-test verdict still decides the exit code
    print(f"[..] the point is NOT in the top bar (y={point.y} of "
          f"{logical_h:.0f}) -- grounding is still off; if the self-test "
          f"above said 'clipped', restart llama-server with "
          f"--image-min-tokens 1024 --image-max-tokens 1536 and run me again")
    return 1


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    cfg = get_config()
    if not str(cfg.uitars_url or "").strip():
        print("[info] UI-TARS island disabled (uitars_url empty in config)")
        return 1
    if mode == "selftest":
        return selftest(cfg)
    return full(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
