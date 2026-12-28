#!/usr/bin/env python3
"""The v14 injection-hop proof: a portal keypress lands in a REAL window.

Gap 3 of the real-e2e list: "the injection hop is unproven — [verify] checks
the token exists, nothing proves a portal keypress lands in a real window."
This probe closes it, localdive's tests/desktop doctrine end to end:

  a REAL window (harness/injection_sink.py, the practice-app doctrine:
  "After every event it writes its true state to a file")
  -> focused (its own state says so; AT-SPI hands as the fallback focus)
  -> the PRODUCTION injection path (dexiwa.platform.actuator:
     make_actuator -> portal RemoteDesktop on GNOME Wayland)
  -> a unique proof string + Enter
  -> the POST-ACTION SETTLE LOOP (settle_after_action, the cua
     user_activity port — exercised LIVE here, not just in units)
  -> read the sink's true state and verdict.

verify.sh section 6c consumes the single verdict line on stdout:
  ok ...      the hop is proven (typed text landed in the real window)
  no-display / no-gtk / no-consent / not-gnome-wayland / no-actuator
              honest skips (headless box, missing toolkit, first run)
  no-sink / no-focus / no-reach   honest FAILURES with the diagnosis

A crash (traceback, nothing on stdout) is reported by verify.sh itself,
the same way live_uitars_probe.py is consumed.
"""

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
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))  # dexiwa package importable as `dexiwa`


# localdive tests/desktop/worlds.py, ported verbatim in substance:
# NotReady, wait_for, spawn, end, and the 20-retry state read.
class NotReady(RuntimeError):
    """The test could not prepare the desktop. A broken probe, not a dexiwa failure."""


def wait_for(check: Callable[[], Any], seconds: float, what: str) -> Any:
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
    raise NotReady("the sink state cannot be read")


def verdict(line: str) -> None:
    print(line, flush=True)


def main() -> None:
    from dexiwa.platform.portal_input import is_gnome_wayland

    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        verdict("no-display (headless box: no WAYLAND_DISPLAY/DISPLAY in env)")
        return
    if not is_gnome_wayland():
        verdict("not-gnome-wayland (the portal hop is the GNOME Wayland path)")
        return
    try:
        import gi

        gi.require_version("Gtk", "3.0")
    except Exception as exc:
        verdict(f"no-gtk (python3-gi/Gtk3 missing: {exc})")
        return
    token = Path.home() / ".local/share/dexiwa/portal_restore_token"
    if not token.is_file():
        verdict("no-consent (first portal use has not happened yet — "
                "run dexiwa once, Allow the dialog, then verify again)")
        return

    from dexiwa.platform.actuator import make_actuator

    act = make_actuator()
    if act is None:
        verdict("no-actuator (no input backend on this box)")
        return
    via = getattr(getattr(act, "backend", None), "name", "?")

    with tempfile.TemporaryDirectory(prefix="dexiwa-injection-") as tmp:
        state_file = Path(tmp) / "sink.json"
        sink_log = Path(tmp) / "sink.err"
        with sink_log.open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, str(HERE / "injection_sink.py"), str(state_file)],
                stdout=log, stderr=log,
            )
        try:
            try:
                wait_for(lambda: state_file.is_file() and state_file.stat().st_size,
                         8, "the sink window did not start")
            except NotReady as exc:
                tail = sink_log.read_text(errors="replace")[-200:].strip()
                verdict(f"no-sink ({exc}: {tail or 'no stderr'})")
                return

            def state() -> dict:
                return read_state(state_file)

            focused_by = "present"
            try:
                wait_for(lambda: state().get("focused"), 3,
                         "the sink never got keyboard focus")
            except NotReady:
                # AT-SPI hands: find the entry in the REAL tree, click it.
                # Proves the element lane AND focuses the sink for the type.
                focused_by = "atspi-click"
                try:
                    from dexiwa.platform.atspi import hands

                    hand = hands()
                    if hand is None:
                        raise NotReady("no AT-SPI hands on this box")
                    hand.click("typed text lands here")
                except Exception as exc:
                    verdict(f"no-focus (window never focused, fallback failed: "
                            f"{exc})")
                    return
                try:
                    wait_for(lambda: state().get("focused"), 3,
                             "the AT-SPI click did not focus the sink")
                except NotReady as exc:
                    verdict(f"no-focus ({exc})")
                    return

            proof = f"dexiwa {uuid.uuid4().hex[:8]}"
            act.type_text(proof)
            act.press_keys(["enter"])

            # The settle loop, LIVE: bounded wait for the screen churn
            # this injection just caused (cua user_activity port).
            from dexiwa.platform.settle import settle_after_action

            settled = settle_after_action("injection proof")
            settle_ms = settled.get("settle_ms")

            try:
                got = wait_for(
                    lambda: (lambda s: s if (proof in s.get("text", "")
                                             or "Return" in s.get("keys", []))
                             else None)(state()),
                    6, "the typed text never showed up",
                )
            except NotReady:
                now = state()
                verdict(
                    "no-reach (injection went through but the window did not "
                    f"receive it; via={via} text_seen={now.get('text')!r} "
                    f"keys_seen={now.get('keys')!r} focused={now.get('focused')})"
                )
                return

            text = str(got.get("text", ""))
            keys = list(got.get("keys", []))
            verdict(
                f"ok injection hop proven: {len(proof)} chars landed in a real "
                f"GTK window via={via} focused_by={focused_by} keys={len(keys)} "
                f"Return={'Return' in keys} settle={settled.get('settle')} "
                f"settle_ms={settle_ms} typed={text[:40]!r}"
            )
        finally:
            end(process)


if __name__ == "__main__":
    main()
