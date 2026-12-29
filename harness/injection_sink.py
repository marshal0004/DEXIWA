#!/usr/bin/env python3
"""A small GTK window with known controls that tells its true state.

localdive's desktop-test doctrine (tests/desktop/practice_app.py: "A small
desktop app with known controls. After every event it writes its true
state to a file. The real desktop tests let localdive work on the window
and read the file to see what happened."), implemented with GTK3 — the
toolkit a GNOME box always has (python3-gi), where localdive uses
PySide6. This is the SINK of the v14 injection-hop proof: a REAL window;
whatever the portal keypress hop actually delivers shows up here or
nowhere.

Usage: python3 injection_sink.py STATE_FILE

State JSON (rewritten atomically after every event):
  {"focused": bool,     -- window has keyboard focus
   "text": str,         -- what the entry ACTUALLY received
   "keys": [str],       -- keyval names as they arrived (Return, a, ...)
   "clicks": [{...}],  -- button presses on the window, with x/y and time
   "x", "y", "w", "h", -- the window's own report of its geometry
   "t": float}          -- monotonic time of the last state write
"""

import json
import os
import sys
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk  # noqa: E402

try:  # Gdk for keyval names; the state degrades to raw numbers without it
    from gi.repository import Gdk

    _GDK = True
except Exception:
    _GDK = False


class Sink:
    def __init__(self, state_file: Path) -> None:
        self.file = state_file
        self.state = {
            "focused": False,
            "text": "",
            "keys": [],
            "clicks": [],
            "x": None,
            "y": None,
            "w": None,
            "h": None,
            "t": time.monotonic(),
        }

        self.window = Gtk.Window(title="DEXIWA injection sink")
        self.window.set_default_size(520, 160)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_border_width(24)
        label = Gtk.Label()
        label.set_text(
            "dexiwa v14 injection-hop proof — the probe is typing into "
            "this REAL window; the state file records what actually landed."
        )
        label.set_line_wrap(True)
        box.pack_start(label, False, False, 0)
        self.entry = Gtk.Entry()
        self.entry.set_placeholder_text("typed text lands here")
        box.pack_start(self.entry, False, False, 0)
        self.window.add(box)

        # After every event it writes its true state (localdive doctrine).
        self.window.connect("focus-in-event", self._focus, True)
        self.window.connect("focus-out-event", self._focus, False)
        self.window.connect("configure-event", self._configure)
        self.window.connect("button-press-event", self._button)
        self.entry.connect("changed", self._changed)
        self.entry.connect("key-press-event", self._key)
        self.window.connect("destroy", Gtk.main_quit)

    # ---- one event -> one true-state write ----

    def _write(self) -> None:
        self.state["t"] = time.monotonic()
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state), encoding="utf-8")
        os.replace(tmp, self.file)

    def _focus(self, _w, _e, focused: bool) -> bool:
        self.state["focused"] = focused
        if focused:
            self.entry.grab_focus()
        self._write()
        return False

    def _configure(self, _w, event) -> bool:
        self.state.update(x=event.x, y=event.y,
                          w=event.width, h=event.height)
        self._write()
        return False

    def _button(self, _w, event) -> bool:
        self.state["clicks"].append({
            "button": event.button,
            "x": round(event.x),
            "y": round(event.y),
            "t": time.monotonic(),
        })
        self._write()
        return False

    def _changed(self, _e) -> None:
        self.state["text"] = self.entry.get_text() or ""
        self._write()

    def _key(self, _e, event) -> bool:
        self.state["keys"].append(
            Gdk.keyval_name(event.keyval) if _GDK else str(event.keyval)
        )
        self.state["t"] = time.monotonic()
        self._write()
        return False  # the entry still processes the keystroke


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    sink = Sink(Path(sys.argv[1]))
    sink.window.show_all()
    sink.window.present()
    GLib.timeout_add(500, sink._write)  # liveness heartbeat
    Gtk.main()


if __name__ == "__main__":
    main()
