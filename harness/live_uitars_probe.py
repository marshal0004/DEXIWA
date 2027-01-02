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
  python3 harness/live_uitars_probe.py look        # the eyes: real frame -> VLA -> text (verify.sh 6, v26)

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

#: v26 -- the BROWSER MOCKUP: the exact live 2027-01-02 failure scene
#: ("click on the searchbar and type youtube.com" -> clicks that landed
#: nowhere near any bar). A mock browser window: toolbar + address bar
#: at the TOP, a big search box in the MIDDLE (the trap -- "the
#: searchbar" is ambiguous to a weak 2B and the official prompt must
#: still land the named bar). Ground truth in canvas pixels.
BROWSER_TARGETS = (
    ("the address bar at the top of the browser", (580, 75),
     (300, 50, 940, 84)),
    ("the search box in the middle of the page", (670, 360),
     (460, 330, 880, 394)),
)
#: v27 -- HIT = INSIDE THE ELEMENT RECTANGLE. A click anywhere inside the
#: bar IS a correct click; the v26 center-only 60px tolerance was a FALSE
#: RED: the live 2027-01-02 verify.sh 6d line read "address bar: err=161px
#: y=69" while (312,91)-grid->(419,69) sits INSIDE the drawn address bar
#: (300..940 x 50..84) -- the model had clicked the bar; the probe
#: demanded 60px from the CENTER of a 640px-wide element and called the
#: whole island broken. Center distance stays in the verdict line as
#: info; containment decides.
BROWSER_RECT_MARGIN = 10


def _browser_frame(nonce: int = 0) -> Image.Image:
    """The mock browser scene on the T2 canvas (1344x756)."""
    image = Image.new("RGB", (CANVAS_W, CANVAS_H), (222, 225, 230))
    draw = ImageDraw.Draw(image)
    # the browser window
    draw.rectangle((48, 28, 1296, 730), fill=(250, 250, 251),
                   outline=(120, 124, 130), width=2)
    # dark toolbar with the address bar INSIDE it (the top band)
    draw.rectangle((48, 28, 1296, 104), fill=(58, 62, 68))
    for x in (92, 130, 168):  # back / forward / reload dots
        draw.ellipse((x - 12, 48, x + 12, 72), fill=(90, 96, 104))
    draw.rectangle((300, 50, 940, 84), fill=(255, 255, 255))  # the address bar
    draw.rectangle((966, 50, 1014, 84), fill=(200, 205, 210))  # go button
    # content: the centered big search box (the trap for "the searchbar")
    draw.rectangle((460, 330, 880, 394), fill=(255, 255, 255),
                   outline=(140, 144, 150), width=2)
    draw.ellipse((470, 344, 498, 372), outline=(120, 124, 130), width=3)
    draw.line((492, 366, 504, 378), fill=(120, 124, 130), width=3)
    for x in range(120, 1280, 220):  # page cards so it reads as a browser
        draw.rectangle((x, 470, x + 180, 640), fill=(238, 240, 244),
                       outline=(190, 194, 200))
    px = 8 + (nonce % 48)
    draw.point((px, CANVAS_H - 6), fill=(255, 0, 0) if nonce % 2 else (0, 200, 0))
    draw.point((px, CANVAS_H - 5), fill=((nonce * 37) % 256, 0, 0))
    return image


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
        # v26: probe asks leave evidence too (the raw reply + the frame
        # land under ~/.cache/dexiwa/ground exactly like the live lane)
        evidence=bool(getattr(cfg, "uitars_evidence", True)),
        evidence_dir=str(getattr(cfg, "uitars_evidence_dir", "") or ""),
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
    """Synthetic two-target + BROWSER-MOCKUP test through the production
    pipeline. Prints exactly ONE verdict line (verify.sh 6d matches its
    first word). v26: the browser scene reproduces the live 2027-01-02
    failure ("the searchbar" clicks that landed nowhere) on synthetic
    ground truth -- if the official prompt regresses, THIS line says so
    with the raw reply, and the ask's evidence is on disk like in the
    live lane."""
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

    def browser_frame() -> Shot:
        nonlocal nonce
        nonce += 1
        return Shot(_browser_frame(nonce), 1, (0, 0), 1.0)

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

    # v26: the browser mockup, same production hand, one more frame source
    hand_b, seen_b = _make_hand(cfg, frame_source=browser_frame)
    browser_rows = []
    for name, truth, rect in BROWSER_TARGETS:
        with contextlib.redirect_stdout(sys.stderr):
            point = hand_b.locate(name)
        raw, _pn = _last_reply(seen_b)
        if not point.found:
            print(f"off_target browser {name}: not found raw={raw.strip()[:48]!r}"
                  " -- the live 'searchbar' failure reproduced on the mock; "
                  "paste this line and the evidence under "
                  "~/.cache/dexiwa/ground")
            return 1
        err = math.hypot(point.x - truth[0], point.y - truth[1])
        browser_rows.append((name, truth, rect, point, err, raw))

    clipped = prompt_n is not None and prompt_n < expected - 32
    if clipped:
        print(f"clipped prompt_n={prompt_n} but the frame carries {expected} "
              f"image tokens -- llama-server is RESIZING frames down; restart "
              f"it with --image-min-tokens {hand.min_image_tokens} "
              f"--image-max-tokens {hand.max_image_tokens} (llama.cpp #16842)")
        return 1
    pn = f" prompt_n={prompt_n}" if prompt_n is not None else ""
    bar_row = browser_rows[0]  # the address bar -- the live failure target
    box_row = browser_rows[1]  # the middle search box

    def _inside(row) -> bool:
        name, _truth, rect, point, _err, _raw = row
        x0, y0, x1, y1 = rect
        m = BROWSER_RECT_MARGIN
        return (x0 + m) <= point.x <= (x1 - m) and (y0 + m) <= point.y <= (y1 - m)

    bar_ok = _inside(bar_row)
    box_ok = _inside(box_row)
    if all(r[3] <= TOLERANCE_PX for r in rows) and bar_ok and box_ok:
        convention = ("grid" if sum(r[1] for r in rows) <= sum(r[2] for r in rows)
                      else "pixels")
        detail = " ".join(f"{r[0].split()[-1]}={min(r[1], r[2]):.0f}px" for r in rows)
        browser_detail = (f"addressbar={bar_row[4]:.0f}px "
                          f"y={bar_row[3].y} searchbox={box_row[4]:.0f}px "
                          "(both INSIDE the element rect)")
        print(f"ok convention={convention} {detail} browser[{browser_detail}] "
              f"image_tokens={expected}{pn}")
        return 0
    if all(min(r[1], r[2]) <= TOLERANCE_PX for r in rows) and bar_ok \
            and box_ok:
        # the model speaks the OTHER spelling: one branch of parse_uitars's
        # cascade is right, the priority just needs flipping
        detail = " ".join(f"{r[0].split()[-1]}: grid={r[1]:.0f}px "
                          f"pixel={r[2]:.0f}px" for r in rows)
        print(f"wrong_convention {detail} -- the model's spelling is clear but "
              f"parse_uitars picked the other reading; paste this line")
        return 1
    browser_detail = (f"browser[{bar_row[0]}: err={bar_row[4]:.0f}px "
                      f"point=({bar_row[3].x},{bar_row[3].y}) "
                      f"rect={bar_row[2]} inside={bar_ok} "
                      f"raw={bar_row[5].strip()[:40]!r}; "
                      f"{box_row[0]}: err={box_row[4]:.0f}px inside={box_ok}]")
    detail = " ".join(f"{r[0].split()[-1]}: grid={r[1]:.0f}px pixel={r[2]:.0f}px "
                      f"raw={r[4].strip()[:36]!r}" for r in rows)
    print(f"off_target {detail} {browser_detail} -- the model saw the canvas "
          f"but pointed elsewhere; the browser numbers are the live "
          f"2027-01-02 failure mode; paste this line and the evidence "
          f"under ~/.cache/dexiwa/ground")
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


def look(cfg) -> int:
    """v26 -- the eyes through the VLA island: a REAL frame in, TEXT out
    (verify.sh section 6, the model law: qwen3.5 is the planner only).
    One verdict line; rc 0 on ok / no-display, 1 otherwise."""
    if not uitars_available(str(cfg.uitars_url)):
        print(f"unreachable llama-server not answering at {cfg.uitars_url} -- "
              "the eyes (and uitars_click) are down; start llama-server "
              "before dexiwa (see README: the VLA hands)")
        return 1
    try:
        from dexiwa import platform

        scr = platform.screen()
        if scr is None:
            print("no-display no capture backend here (headless run?) -- the "
                  "eyes check needs a real desktop; not a failure")
            return 0
        shot = scr.capture()
    except Exception as exc:  # noqa: BLE001 -- the probe reports, never crashes
        print(f"no-display capture failed: {exc} -- not a VLA failure")
        return 0
    hand = UITarsHand(str(cfg.uitars_url), model=str(cfg.uitars_model),
                      timeout=float(cfg.uitars_timeout_s),
                      evidence=bool(getattr(cfg, "uitars_evidence", True)),
                      evidence_dir=str(getattr(cfg, "uitars_evidence_dir", "") or ""))
    try:
        reply = hand.look(shot, "Name the applications or windows you can "
                                "see on this screen in one short sentence.")
    except Exception as exc:  # noqa: BLE001
        print(f"fail the island refused the look: {exc}")
        return 1
    reply = " ".join(str(reply or "").split())
    if len(reply) < 4:
        print(f"fail the island replied with nothing useful: {reply[:60]!r}")
        return 1
    print(f"ok the VLA island sees: {reply[:110]}")
    return 0


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    cfg = get_config()
    if not str(cfg.uitars_url or "").strip():
        print("[info] UI-TARS island disabled (uitars_url empty in config)")
        return 1
    if mode == "selftest":
        return selftest(cfg)
    if mode == "look":
        return look(cfg)
    return full(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
