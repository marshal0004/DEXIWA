#!/usr/bin/env python3
"""The v15 island-confirm proof: the ask lands on the ISLAND and the
click answers the AGENT (Session C, live end to end).

Gap 4 of the real-e2e list: "confirm gate is terminal-only, not in the
island." The fix moved it onto the pill; this probe proves the whole
loop against the REAL code — no fakes past the model brain:

  a real Qt event loop (offscreen/xcb — the StatusIsland the e2e uses)
  -> the REAL agent wiring from cat.py run_gui (island_confirm bridge:
     events.put(confirm_ask) + ConfirmGate.ask)
  -> the pill actually SHOWS the ask (IslandModel.confirm active)
  -> the YES chip is really on screen (draw_island hit rects)
  -> a synthetic CLICK on the chip center (StatusIsland.mousePressEvent —
     the same path a real click takes)
  -> the agent worker's ctx.confirm() call RETURNS True.

The "brain" is the wire-exact ollama harness (tests/ollama_harness.py)
so no model download is needed; the confirm path itself is pure UI.

Verdicts (one line on stdout):
  ok confirm ...    the loop closed (ask shown, chip clicked, True returned)
  no-display        headless box
  fail ...          the loop broke (with the step that broke)
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    headless = not (os.environ.get("DISPLAY")
                    or os.environ.get("WAYLAND_DISPLAY"))
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and headless:
        # run_gui's has_display() gate reads DISPLAY; the offscreen QPA
        # needs no real server — a benign stand-in display name
        os.environ["DISPLAY"] = os.environ.get("DISPLAY") or ":99"
    elif headless:
        print("no-display (headless box and no offscreen Qt)")
        return

    from ollama_harness import serve

    url, rec, srv = serve(11503)
    from PyQt6.QtCore import QEvent as _QEvent, QTimer
    from PyQt6.QtGui import QMouseEvent as _QMouseEvent
    from PyQt6.QtWidgets import QApplication

    import dexiwa.cat as cat_mod
    from dexiwa.config import get_config
    from dexiwa.main import build_agent

    import tempfile

    home = tempfile.mkdtemp(prefix="dexiwa-confirm-")

    class StubCfg:
        island_enabled = True
        stroll_enabled = False      # keep the cat parked for the probe
        ambient_enabled = False
        echo_guard = False

    class _Gui:  # the e2e's QApplication.exec driver pattern
        pass

    state: dict = {}
    original_exec = QApplication.exec

    def driver_exec(self):
        app = QApplication.instance()

        def w(title):
            for wid in QApplication.allWidgets():
                if wid.windowTitle() == title:
                    return wid
            return None

        def t_300():
            # the island exists now (run_gui made it before exec)
            state["island"] = w("DEXIWA island")
            state["cat"] = w("DEXIWA")
            # the agent worker thread calls ctx.confirm() — exactly the
            # path a dangerous tool takes (registry dispatch)
            result: list = []

            def worker():
                result.append(agent.ctx.confirm(
                    "run 'rm -rf /tmp/dexiwa-junk' with {'path': "
                    "'/tmp/dexiwa-junk'}?"))

            threading.Thread(target=worker, daemon=True).start()
            state["thread"] = worker
            state["result"] = result

        def t_900():
            # the ask must be ON THE ISLAND now (the pure model state)
            island = state.get("island")
            model = island.model if island is not None else None
            snap = model.snapshot(time.time()) if model is not None else {}
            conf = snap.get("confirm") or {}
            state["ask_shown"] = bool(conf.get("active"))

        def t_1300():
            # the chips must be really painted: force a fresh paint pass
            # so _hit is current, then hit-test through the widget's own
            # _chip_at (the same path mousePressEvent takes)
            island = state["island"]
            island.grab()          # forces a synchronous repaint pass
            # _hit now holds the YES/NO chip rects from the fresh paint
            yes = (island._hit or {}).get("yes")
            state["has_chips"] = yes is not None
            if yes is not None:
                cx = yes.center().x() + 2
                cy = yes.center().y() + 2

                # a REAL QMouseButtonPress at the chip center — the
                # same event a user click produces
                from PyQt6.QtCore import QPointF, Qt as _Qt

                e = _QMouseEvent(
                    _QEvent.Type.MouseButtonPress,
                    QPointF(cx, cy), QPointF(cx, cy),
                    _Qt.MouseButton.LeftButton,
                    _Qt.MouseButton.LeftButton,
                    _Qt.KeyboardModifier.NoModifier)
                island.mousePressEvent(e)
                state["clicked"] = True

        def t_1800():
            got = state.get("result", [])
            ask_shown = state.get("ask_shown")
            has_chips = state.get("has_chips")
            clicked = state.get("clicked")
            answered = bool(got) and got[0] is True
            if answered and ask_shown and has_chips and clicked:
                state["verdict"] = ("ok confirm proven: ask shown on the "
                                    "island, YES chip clicked, agent worker "
                                    "unblocked with True")
            else:
                state["verdict"] = (f"fail confirm loop: ask_shown="
                                   f"{ask_shown} has_chips={has_chips} "
                                   f"clicked={clicked} answered={got}")
            app.quit()

        for ms, fn in [(300, t_300), (900, t_900), (1300, t_1300),
                       (1800, t_1800)]:
            QTimer.singleShot(ms, fn)
        return original_exec()

    QApplication.exec = driver_exec

    # stdout discipline (the injection-probe protocol): everything the
    # setup prints (the tool-registry banner lines, tray info) is
    # captured; the single verdict line is the ONLY thing on real stdout.
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        cfg = get_config(env={"DEXIWA_HOME": home, "OLLAMA_HOST": url})
        spoken: list = []
        agent = build_agent(cfg, speak_cb=spoken.append)
        state["agent"] = agent
        try:
            cat_mod.run_gui(agent=agent, cfg=StubCfg(), use_mic=False)
        except Exception as exc:
            state["verdict"] = (f"fail run_gui crashed: "
                                f"{type(exc).__name__}: {exc}")
    QApplication.exec = original_exec
    srv.shutdown()
    print(state.get("verdict", "fail (no verdict produced — see stderr)"))


if __name__ == "__main__":
    import os as _os

    try:
        main()
    except Exception as exc:  # noqa: BLE001 — the verdict protocol
        print(f"fail probe crashed: {type(exc).__name__}: {exc}")
    finally:
        # v16 (the user's box, 2026-12-29): the probe holds the harness
        # thread + Qt app threads; at interpreter shutdown a daemon
        # thread still owned <stdin> and Python died with
        # "Fatal Python error: _enter_buffered_busy ... (core dumped)"
        # AFTER printing the ok verdict. The verdict line is the whole
        # protocol -- leave before the interpreter tries to lock stdin.
        sys.stdout.flush()
        _os._exit(0)
