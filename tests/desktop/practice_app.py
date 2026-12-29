#!/usr/bin/env python3
"""A small desktop app with known controls. After every event it writes its
true state to a file.

This is the DEXIWA scene driver's practice app — localdive's
tests/desktop/practice_app.py doctrine, ported to GTK3 (the toolkit every
GNOME box has; localdive uses PySide6 for the same reason on macOS):

    "A small desktop app with known controls. After every event it writes
     its true state to a file. The real desktop tests let [the assistant]
     work on the window and read the file to see what happened."

The injection sink (harness/injection_sink.py) proved the TYPE hop with
one entry field; the scene driver needs every control the verb tools act
on, so this app carries the full set:

- an entry (type / key combos land here; records text + every keyval)
- a checkbox "Enable sync" (click toggles a boolean)
- three radios Small/Medium/Large (click picks one)
- a 12-row list in a scrolled window (scroll moves vadjustment)
- a "Save settings" button (click counts)
- a second window class (the "others" doctrine: a world can open a
  second app whose state must stay UNTOUCHED while the first is acted on)

Usage: python3 practice_app.py STATE_FILE [--title NAME] [--at X,Y]

State JSON (rewritten atomically after EVERY event; heartbeat every 500 ms):
  {"focused": bool, "text": str, "keys": [str], "clicks": [{...}],
   "sync": bool, "size": "small|medium|large", "row": int|null,
   "scroll": float, "saved": int, "active": bool, "entry_focus": bool,
   "x", "y", "w", "h", "t": float}

entry_focus (v17): the ENTRY widget's has_focus() at write time. The
scene driver's COMBO step reads it -- a pointer click on the checkbox
moves keyboard focus there, and ctrl+a must be re-aimed at the entry
with one shift+tab first. The state file is the truth; guessing focus
is what shipped "new keyvals []".
"""

import json
import os
import sys
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk  # noqa: E402

try:  # Gdk for keyval names; state degrades to raw numbers without it
    from gi.repository import Gdk

    _GDK = True
except Exception:
    _GDK = False


class PracticeApp:
    ROWS = 12  # enough that scrolling the list actually moves

    def __init__(self, state_file: Path) -> None:
        self.file = state_file
        self.state = {
            "focused": False, "text": "", "keys": [], "clicks": [],
            "sync": False, "size": "medium", "row": None,
            "scroll": 0.0, "saved": 0, "active": False,
            "entry_focus": False,
            "x": None, "y": None, "w": None, "h": None,
            "t": time.monotonic(),
        }
        self.window = Gtk.Window(title="DEXIWA practice app")
        self.window.set_default_size(520, 380)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        box.set_border_width(16)

        self.entry = Gtk.Entry()
        self.entry.set_placeholder_text("typed text lands here")
        box.pack_start(self.entry, False, False, 0)

        self.check = Gtk.CheckButton(label="Enable sync")
        box.pack_start(self.check, False, False, 0)

        radios = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        self.radio_values = {}
        first = None
        for label in ("Small", "Medium", "Large"):
            rb = Gtk.RadioButton.new_with_label_from_widget(first, label)
            if first is None:
                first = rb
                rb.set_active(True)  # default: medium maps to first=Small?
            self.radio_values[label] = rb
            radios.pack_start(rb, False, False, 0)
        # default = Medium (matches state's "medium")
        self.radio_values["Medium"].set_active(True)
        box.pack_start(radios, False, False, 0)

        # the scrollable list: 12 rows of 40px each in a 120px viewport
        self.store = Gtk.ListStore(str)
        for i in range(self.ROWS):
            self.store.append([f"item {i:02d}"])
        self.list = Gtk.TreeView(model=self.store)
        self.list.set_size_request(-1, 120)
        cell = Gtk.CellRendererText()
        col = Gtk.TreeViewColumn("Items", cell, text=0)
        self.list.append_column(col)
        self.selection = self.list.get_selection()
        self.selection.set_mode(Gtk.SelectionMode.SINGLE)
        self.scroll_win = Gtk.ScrolledWindow()
        self.scroll_win.set_policy(Gtk.PolicyType.AUTOMATIC,
                                   Gtk.PolicyType.AUTOMATIC)
        self.scroll_win.set_size_request(480, 120)
        self.scroll_win.add(self.list)
        box.pack_start(self.scroll_win, True, True, 0)

        self.button = Gtk.Button(label="Save settings")
        box.pack_start(self.button, False, False, 0)

        self.window.add(box)

        # one event -> one true-state write (localdive doctrine)
        self.window.connect("focus-in-event", self._focus, True)
        self.window.connect("focus-out-event", self._focus, False)
        self.window.connect("configure-event", self._configure)
        self.window.connect("button-press-event", self._button)
        self.entry.connect("changed", self._entry_changed)
        self.entry.connect("key-press-event", self._key)
        self.check.connect("toggled", self._sync_toggled)
        self.button.connect("clicked", self._saved)
        for label, rb in self.radio_values.items():
            rb.connect("toggled", self._radio, label)
        self.selection.connect("changed", self._row_selected)
        self.scroll_win.get_vadjustment().connect(
            "value-changed", self._scrolled)
        self.window.connect("destroy", Gtk.main_quit)

    # ---- the true-state writes ----

    def _write(self) -> None:
        # entry_focus is read LIVE at write time (v17): every event write
        # carries who currently holds keyboard focus -- the true-state
        # doctrine, no guessing.
        self.state["entry_focus"] = bool(self.entry.has_focus())
        self.state["t"] = time.monotonic()
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state), encoding="utf-8")
        os.replace(tmp, self.file)

    def _focus(self, _w, _e, focused: bool) -> bool:
        self.state["focused"] = focused
        self.state["active"] = focused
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
            "button": event.button, "x": round(event.x),
            "y": round(event.y), "t": time.monotonic(),
        })
        self._write()
        return False

    def _entry_changed(self, _e) -> None:
        self.state["text"] = self.entry.get_text() or ""
        self._write()

    def _key(self, _e, event) -> bool:
        self.state["keys"].append(
            Gdk.keyval_name(event.keyval) if _GDK else str(event.keyval)
        )
        self.state["t"] = time.monotonic()
        self._write()
        return False  # the entry still processes the keystroke

    def _sync_toggled(self, _c) -> None:
        self.state["sync"] = bool(self.check.get_active())
        self._write()

    def _radio(self, _r, label: str) -> None:
        if self.radio_values[label].get_active():
            self.state["size"] = label.lower()
            self._write()

    def _row_selected(self, _s) -> None:
        model, it = self.selection.get_selected()
        self.state["row"] = None if it is None else int(model.get_path(it)[0])
        self._write()

    def _scrolled(self, _adj) -> None:
        self.state["scroll"] = round(float(_adj.get_value()), 1)
        self._write()

    def _saved(self, _b) -> None:
        self.state["saved"] += 1
        self._write()


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        raise SystemExit(2)
    state_file = Path(args[0])
    app = PracticeApp(state_file)
    if "--title" in args:
        app.window.set_title(args[args.index("--title") + 1])
    if "--at" in args:
        x, y = (int(v) for v in args[args.index("--at") + 1].split(","))
        app.window.move(x, y)
    app.window.show_all()
    app.window.present()
    GLib.timeout_add(500, app._write)  # liveness heartbeat
    Gtk.main()


if __name__ == "__main__":
    main()
