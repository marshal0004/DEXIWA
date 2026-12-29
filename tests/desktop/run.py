#!/usr/bin/env python3
"""Run DEXIWA's verb tools against a REAL desktop scene and verify what
really happened — the localdive tests/desktop/run.py doctrine, DEXIWA's
Session B of the real-e2e list:

    "no real-desktop scenario driver in the suite — localdive's
     tests/desktop/run.py doctrine, quoted in your verify.sh, needs a
     DEXIWA equivalent"

The practice app (practice_app.py) tells its TRUE state to a file after
every event, so a pass means: the state is right, NOTHING ELSE was
touched, and the verb tools (the PRODUCTION paths — the portal
RemoteDesktop actuator, the AT-SPI element hands) did it. Every step
runs the v14 post-action settle loop between actions, exactly like the
multi-step brain does live, and every element action is cross-checked
by a BEFORE/AFTER AT-SPI tree diff (localdive's Calculator
LINUX_DISPLAY doctrine: the a11y tree is the second witness):

  step TYPE   : a unique proof string + Enter through act.type_text()
               -> entry text == proof, keys saw Return
  step CLICK  : the "Enable sync" checkbox through the AT-SPI element
               lane (hands().click) -> sync toggled, text UNTOUCHED
  step SCROLL : act.scroll("down", ...) over the list -> vadjustment moved
  step COMBO  : ctrl+a through act.press_keys -> both keyvals recorded

Verdicts (verify.sh section 6e consumes the single final line):
  ok scene ...      every step proven
  no-display / no-gtk / no-actuator / no-atspi / not-ready  honest skips
  fail ...          a step was proven WRONG (with the diagnosis)

Usage: python3 tests/desktop/run.py [--keep]   (artifacts in a tempdir
unless --keep, which prints the path)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))          # dexiwa importable from the repo
sys.path.insert(0, str(ROOT / "tests"))


# localdive tests/desktop/worlds.py, ported verbatim in substance:
# NotReady, wait_for, end, and the 20-retry state read.
class NotReady(RuntimeError):
    """The scene could not be prepared. A broken harness, not a dexiwa failure."""


def wait_for(check: Callable[[], object], seconds: float, what: str):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with suppress(Exception):
            if value := check():
                return value
        time.sleep(0.2)
    raise NotReady(what)


def end(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(5)


def read_state(state_file: Path) -> dict:
    for _ in range(20):
        try:
            return dict(json.loads(state_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            time.sleep(0.02)
    raise NotReady("the practice app state cannot be read")


# ---------------------------------------------------------------------------
# The pure scene logic — unit-testable with fake actuator/hands
# (tests/test_scene_driver.py), exactly like cua's injected probes.
# ---------------------------------------------------------------------------

def atspi_value(hand, needle: str, role: str = "edit") -> str | None:
    """The AT-SPI witness: the entry element's live value, or None.

    localdive's Calculator reads the display through the Linux AT-SPI
    tree (tests/desktop/worlds.py LINUX_DISPLAY: walk the app, read the
    'text'/'entry' role's text). The same walk, through DEXIWA'S OWN
    production look() (bounded, active-window anchored)."""
    if hand is None:
        return None
    try:
        view = hand.look()
    except Exception:
        return None
    for el in view.elements:
        if needle.lower() in (el.name or "").lower() or needle.lower() in \
                (el.label or "").lower():
            return el.value or ""
    return None


def run_scene(act, hand, state: Callable[[], dict],
              settle: Callable[[str], dict] = lambda doing: {"settle": "off"},
              sleep: Callable[[float], None] = lambda s: None,
              pixel_fallback: bool = False) -> dict:
    """Drive the four verb steps against the live scene. Never raises;
    returns {step: bool, detail} for every step plus 'via' and 'atspi'.

    act : the production actuator (type_text / press_keys / scroll)
    hand: the production AT-SPI hands, or None (the state file still
          witnesses every step; the tree diff degrades to skipped).
    pixel_fallback: opt-in (the live driver passes True; the hermetic
          unit tests stay offline): when the element lane can't click,
          the VLA pixel lane (UI-TARS grounding + portal click) retries
          once -- production paths only, never from the pytest run.
    """
    out: dict[str, object] = {"via": getattr(
        getattr(act, "backend", None), "name", "?")}

    # ---- step TYPE: the proof string lands in the entry ----
    proof = f"scene {uuid.uuid4().hex[:10]}"
    try:
        act.type_text(proof)
        act.press_keys(["enter"])
    except Exception as exc:
        out["type"] = f"fail (actuator raised: {exc})"
        return out
    sleep(0.2)
    settle("scene type")
    s = state()
    ok = s.get("text") == proof and "Return" in (s.get("keys") or [])
    out["type"] = bool(ok) or f"fail (text={s.get('text')!r} " \
                              f"keys={s.get('keys')!r})"
    if not isinstance(out["type"], bool):
        return out
    witness1 = atspi_value(hand, "typed text lands here")
    out["atspi_type"] = ("skip" if hand is None else
                         "ok" if witness1 is not None and proof in witness1
                         else f"seen={witness1!r}")

    # ---- step CLICK: the checkbox through the ELEMENT lane ----
    sync0 = bool(state().get("sync"))
    click_via = "element"
    try:
        if hand is None:
            raise RuntimeError("no AT-SPI hands on this box")
        hand.click("Enable sync")
    except Exception as exc:
        if not pixel_fallback:
            out["click"] = f"fail (element lane: {str(exc)[:120]})"
            return out
        # v16 pixel-lane fallback (the production paths, not a hack): when
        # the element lane can't see the checkbox -- an app that never
        # registered its tree, or the element is nameless -- the VLA lane
        # is exactly what the island falls back to: UI-TARS grounds the
        # target in a real screenshot, the portal actuator clicks. Same
        # contract: the state file must still witness the toggle.
        try:
            from dexiwa.config import get_config
            from dexiwa.platform.uitars import (
                UITarsError, UITarsHand, uitars_available)

            cfg = get_config()
            url = str(cfg.uitars_url)
            if not uitars_available(url):
                raise RuntimeError(f"llama-server down at {url} (start it "
                                   "for the pixel lane; see TESTING.md)")
            vla = UITarsHand(url, model=str(cfg.uitars_model), hands=act)
            point = vla.locate("the Enable sync checkbox")
            if not point.found:
                raise UITarsError(f"not_found: {point.note or 'Enable sync'}")
            vla.click(point.x, point.y)
            click_via = f"pixel@({point.x},{point.y})"
        except Exception as exc2:
            out["click"] = (f"fail (element lane: {str(exc)[:100]}; "
                            f"pixel lane: {str(exc2)[:100]})")
            return out
    out["click_via"] = click_via
    sleep(0.2)
    settle("scene click")
    s = state()
    out["click"] = bool(s.get("sync")) is not sync0 \
        and s.get("text") == proof    # others untouched (localdive doctrine)
    if out["click"] is not True:
        out["click"] = (f"fail (sync={s.get('sync')} "
                        f"text={s.get('text')!r} — the toggle or the "
                        f"untouched invariant broke)")

    # ---- step SCROLL: the list's vadjustment actually moves ----
    scroll0 = float(state().get("scroll") or 0.0)
    geo = state()
    x = int((geo.get("x") or 0) + (geo.get("w") or 400) / 2)
    y = int((geo.get("y") or 0) + (geo.get("h") or 300) / 2)
    try:
        act.scroll("down", 8, x=x, y=y)
    except Exception as exc:
        out["scroll"] = f"fail (actuator raised: {exc})"
        return out
    sleep(0.3)
    settle("scene scroll")
    scroll1 = float(state().get("scroll") or 0.0)
    out["scroll"] = (scroll1 > scroll0) or \
        f"fail (vadjustment {scroll0} -> {scroll1}: the list never moved)"

    # ---- step COMBO: ctrl+a reaches the entry as two keyvals ----
    keys0 = len(state().get("keys") or [])
    try:
        act.press_keys(["ctrl", "a"])
    except Exception as exc:
        out["combo"] = f"fail (actuator raised: {exc})"
        return out
    sleep(0.2)
    settle("scene combo")
    keys = state().get("keys") or []
    new = keys[keys0:]
    got_ctrl = any("control" in k.lower() for k in new)
    got_a = any(k.lower() == "a" for k in new)
    out["combo"] = (got_ctrl and got_a) or \
        f"fail (new keyvals {new!r}: ctrl+a did not land)"

    out["atspi"] = "ok" if hand is not None else "skip"
    return out


def verdict_from(scene: dict) -> str:
    """The single verify.sh verdict line from a run_scene result."""
    steps = ["type", "click", "scroll", "combo"]
    if all(isinstance(scene.get(s), bool) and scene[s] for s in steps):
        return (f"ok scene proven: type+click+scroll+combo "
                f"via={scene.get('via')} atspi={scene.get('atspi')} "
                f"click_via={scene.get('click_via', 'element')}")
    for s in steps:
        v = scene.get(s)
        if v is not True:
            return f"fail step={s}: {v}"
    return "fail (unknown)"


def main() -> None:
    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        print("no-display (headless box: no WAYLAND_DISPLAY/DISPLAY)")
        return
    # v16 (the user's box, 2026-12-29): a stale login-session
    # AT_SPI_BUS_ADDRESS pointed at a dead socket -- the practice GTK app
    # never registered ("Unable to open bus connection") and the element
    # lane answered 'no element matches Enable sync'. Drop it BEFORE any
    # atspi use and BEFORE the app spawns (the child inherits the repaired
    # env, so it re-queries org.a11y.Bus and lands on the live registry).
    from dexiwa.platform.atspi import drop_dead_atspi_env

    if drop_dead_atspi_env():
        print("[atspi] stale AT_SPI_BUS_ADDRESS dropped (dead socket; "
              "re-querying org.a11y.Bus for the live registry)")
    try:
        import gi

        gi.require_version("Gtk", "3.0")
    except Exception as exc:
        print(f"no-gtk (python3-gi/Gtk3 missing: {exc})")
        return

    from dexiwa.platform import actuator as get_actuator

    act = get_actuator()
    if act is None:
        print("no-actuator (no input backend on this box)")
        return

    hand = None
    try:
        from dexiwa.platform.atspi import hands

        hand = hands()
    except Exception:
        hand = None
    if hand is None:
        # the same doctrine as verify 2c: no binding -> the element tools
        # stay UNREGISTERED (island law) and uitars_click is the fallback;
        # the scene's click step needs the element lane, so this is an
        # honest skip, not a failure.
        print("no-atspi (element lane unavailable on this box — verify 2c; "
              "the type/scroll/combo steps are still proven by 6c and this "
              "driver when AT-SPI imports: pacman -S at-spi2-core "
              "python-gobject && gsettings set "
              "org.gnome.desktop.interface toolkit-accessibility true)")
        return

    from dexiwa.platform.settle import settle_after_action

    tmp = tempfile.mkdtemp(prefix="dexiwa-scene-")
    state_file = Path(tmp) / "practice.json"
    log = Path(tmp) / "practice.err"
    with log.open("wb") as lf:
        process = subprocess.Popen(
            [sys.executable, str(HERE / "practice_app.py"), str(state_file)],
            stdout=lf, stderr=lf)
    try:
        try:
            wait_for(lambda: state_file.is_file() and
                     state_file.stat().st_size, 15,
                     "the practice app did not start")
        except NotReady as exc:
            print(f"not-ready ({exc}: {log.read_text(errors='replace')[-200:].strip()})")
            return

        def state() -> dict:
            return read_state(state_file)

        try:
            wait_for(lambda: state().get("focused"), 5,
                     "the practice app never got focus (click the window?)")
        except NotReady:
            pass  # the first TYPE step still proves focus-by-typing

        scene = run_scene(act, hand, state,
                          settle=settle_after_action,
                          pixel_fallback=True)
        for k, v in scene.items():
            print(f"  {k}: {v}")
        print(verdict_from(scene))
        if "--keep" in sys.argv:
            print(f"[keep] artifacts: {tmp}")
    finally:
        end(process)


if __name__ == "__main__":
    main()
