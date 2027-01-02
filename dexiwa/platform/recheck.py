"""v26 — the recheck: prove the effect, or say honestly there was none.

THE LIVE LAW (2027-01-02, the "still zero result" log): the tool answered
ok for click+type+enter, the cat meowed "clicked the searchbar and typed
youtube.com and pressed enter to run it, meow!" — and the screen never
changed at all. jiwa's law (app/commands.js validate() + deepseek-task.js
"Recheck after each change of window, page or focus"): a step list is
checked, and the state is RE-READ after acting. dexiwa's recheck is the
deterministic half of that law: capture a small probe frame BEFORE the
sequence and one AFTER, diff them, and report

    {"changed": True/False/None, "diff_pct": float}

A no-change verdict after click+type is the honest "zero result" signal
the user saw with his own eyes but the tool protocol hid. It is NOT a
refusal — the actions already happened — it is the note that they had no
visible effect (missed click, wrong window, typed into nothing).

Calibration (live 2027-01-02 evidence): probes are downscaled to 320-wide
grayscale, so a blinking caret (~0.1-0.3 %) and the moved pointer
(~0.05 %) stay under the 0.5 % threshold while typed text (~1-3 %) and a
page navigation (>10 %) cross it.

Kill switch: DEXIWA_RECHECK=off disables both the per-click and the
sequence recheck (the fields say {"recheck": "off"}).

Everything here never raises: no capture backend (headless, helper down)
returns None probes and the verdict is {"changed": None} — honest
"unknown", never a crash.
"""

from __future__ import annotations

import os

from PIL import Image, ImageChops

#: The env that turns the recheck off (mirrors DEXIWA_SETTLE).
ENV = "DEXIWA_RECHECK"

#: % of pixels (at the 320-wide probe scale) that must differ for the
#: verdict "changed". See the module docstring for the calibration.
THRESHOLD_PCT = 0.5

#: The probe's working width (px). Small = fast + noise-resistant.
PROBE_W = 320

#: A single probe pixel counts as "differing" above this gray-level delta.
_PER_PIXEL_DELTA = 16


def enabled(env: dict | None = None) -> bool:
    value = (env if env is not None else os.environ).get(ENV, "")
    return str(value).strip().lower() not in {"off", "0", "no", "false"}


def _small(image) -> Image.Image | None:
    """The comparable probe: grayscale, 320 wide, never a crash."""
    try:
        g = image.convert("L")
        w, h = g.size
        if w > PROBE_W:
            g = g.resize((PROBE_W, max(1, round(h * PROBE_W / w))))
        return g
    except Exception:
        return None


def probe_frame():
    """One small probe frame of the REAL screen, or None (no backend).

    The caller owns the self-mask: capture with the cat hidden so a
    cat-animating-between-probes can never fake a "changed" verdict.
    """
    try:
        from .. import platform as _pf

        scr = _pf.screen()
        if scr is None:
            return None
        return _small(scr.capture().image)
    except Exception:
        return None


def changed(before, after, threshold_pct: float = THRESHOLD_PCT) -> dict:
    """The deterministic verdict. Never raises.

    {"changed": True|False|None, "diff_pct": float} — None means "no
    evidence" (a capture was unavailable), reported as unknown.

    Both probes are forced to GRAYSCALE first: an RGB histogram is
    768-long (256 per channel) and the "pixels that moved" slice below
    is only meaningful on the single-channel diff.
    """
    if before is None or after is None:
        return {"changed": None, "diff_pct": -1.0}
    try:
        if before.size != after.size:
            after = after.resize(before.size)
        diff = ImageChops.difference(before.convert("L"), after.convert("L"))
        hist = diff.histogram()
        total = sum(hist)
        if total <= 0:
            return {"changed": None, "diff_pct": -1.0}
        moved = sum(hist[_PER_PIXEL_DELTA:])
        pct = 100.0 * moved / total
        return {"changed": bool(pct >= threshold_pct), "diff_pct": round(pct, 3)}
    except Exception:
        return {"changed": None, "diff_pct": -1.0}


def recheck_fields(before, after) -> dict:
    """The tool-result fields for a before/after pair.

    {"recheck": "changed"|"no-change"|"unknown"|"off", "diff_pct": float,
     "note": ...} — the no-change note says plainly what the live log
    proved the user already knew: the screen did not react.
    """
    verdict = changed(before, after)
    if verdict["changed"] is True:
        return {"recheck": "changed", "diff_pct": verdict["diff_pct"]}
    if verdict["changed"] is False:
        return {
            "recheck": "no-change",
            "diff_pct": verdict["diff_pct"],
            "note": ("the screen did not visibly change after the action — "
                     "the click may have missed (evidence frames: "
                     "~/.cache/dexiwa/ground)"),
        }
    return {"recheck": "unknown", "diff_pct": verdict["diff_pct"]}
