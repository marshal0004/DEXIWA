"""Windows on an X11 desktop, read with python-xlib.

TRANSPLANTED from localdive src/localdive/perception/x11.py (Apache-2.0)
— the EWMH replacement for dexiwa's wmctrl subprocess calls. Same file,
imports adapted; the Window dataclass lives in .interfaces.
"""

from __future__ import annotations

import time
from contextlib import suppress
from pathlib import Path
from threading import RLock
from typing import Any

from Xlib import X, display, error
from Xlib.protocol import event

from .interfaces import Window

_ALL_DESKTOPS = 0xFFFFFFFF
_NOT_APPS = {
    "_NET_WM_WINDOW_TYPE_DESKTOP",
    "_NET_WM_WINDOW_TYPE_DOCK",
    "_NET_WM_WINDOW_TYPE_NOTIFICATION",
    "_NET_WM_WINDOW_TYPE_TOOLTIP",
}


class X11Windows:
    shells = frozenset({"gnome-shell", "plasmashell", "kwin_x11"})

    def __init__(self) -> None:
        self._display = display.Display()
        self._display.set_error_handler(lambda *_: None)
        self._root = self._display.screen().root
        self._lock = RLock()

    def read(self) -> list[tuple[Window, bool]]:
        with self._lock:
            active = self._active()
            desktop = self._number(self._root, "_NET_CURRENT_DESKTOP", 0)
            screens = self._screens()
            found = []
            for identifier in reversed(self._stacking()):
                # A window may close while the list is read.
                with suppress(error.XError):
                    entry = self._window(identifier, active, desktop, screens)
                    if entry is not None:
                        found.append(entry)
            return found

    def activate(self, window: Window) -> bool:
        with self._lock, suppress(error.XError):
            target = self._display.create_resource_object("window", window.id)
            if self._property(self._root, "_NET_SUPPORTING_WM_CHECK") is None:
                target.configure(stack_mode=X.Above)
                target.set_input_focus(X.RevertToParent, X.CurrentTime)
                self._display.sync()
                return True
            # Source 2 is a pager, which window managers let through without a focus check.
            message = event.ClientMessage(
                window=target,
                client_type=self._display.intern_atom("_NET_ACTIVE_WINDOW"),
                data=(32, [2, X.CurrentTime, 0, 0, 0]),
            )
            mask = X.SubstructureRedirectMask | X.SubstructureNotifyMask
            self._root.send_event(message, event_mask=mask)
            self._display.flush()
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if self._active() in (window.id, *self._dialogs(window.id)):
                    return True
                time.sleep(0.02)
        return False

    def close(self, window: Window) -> bool:
        self._request(window, "_NET_CLOSE_WINDOW", [X.CurrentTime, 2, 0, 0, 0])
        return self._wait_hidden(window.id)

    def minimize(self, window: Window) -> bool:
        self._request(window, "WM_CHANGE_STATE", [3, 0, 0, 0, 0])
        return self._wait_hidden(window.id)

    def _request(self, window: Window, name: str, data: list[int]) -> None:
        with self._lock, suppress(error.XError):
            target = self._display.create_resource_object("window", window.id)
            message = event.ClientMessage(
                window=target,
                client_type=self._display.intern_atom(name),
                data=(32, data),
            )
            mask = X.SubstructureRedirectMask | X.SubstructureNotifyMask
            self._root.send_event(message, event_mask=mask)
            self._display.flush()

    def _wait_hidden(self, identifier: int) -> bool:
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if not self._visible(identifier):
                return True
            time.sleep(0.02)
        return not self._visible(identifier)

    def _visible(self, identifier: int) -> bool:
        with self._lock, suppress(error.XError):
            window = self._display.create_resource_object("window", identifier)
            return window.get_attributes().map_state == X.IsViewable
        return False

    def parent(self, pid: int) -> int:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return 0
        return int(stat.rpartition(")")[2].split()[1])

    def program(self, pid: int) -> str:
        try:
            return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""

    def _window(
        self, identifier: int, active: int, desktop: int, screens: list[tuple[int, int, int, int]]
    ) -> tuple[Window, bool] | None:
        window = self._display.create_resource_object("window", identifier)
        states = self._atoms(window, "_NET_WM_STATE")
        place = self._number(window, "_NET_WM_DESKTOP", _ALL_DESKTOPS)
        if (
            window.get_attributes().map_state != X.IsViewable
            or "_NET_WM_STATE_HIDDEN" in states
            or place not in (desktop, _ALL_DESKTOPS)
            or self._atoms(window, "_NET_WM_WINDOW_TYPE") & _NOT_APPS
        ):
            return None
        box = self._box(window)
        if not _seen(box, screens):
            return None
        title = self._property(window, "_NET_WM_NAME") or window.get_wm_name() or ""
        names = window.get_wm_class() or ("", "")
        return (
            Window(
                id=identifier,
                title=title.decode("utf-8", "replace") if isinstance(title, bytes) else title,
                app=names[1] or names[0],
                pid=self._number(window, "_NET_WM_PID", 0),
                box=box,
                focused=identifier == active,
            ),
            "_NET_WM_STATE_ABOVE" in states,
        )

    def client_box(self, window: Window) -> tuple[int, int, int, int]:
        """Return the place of a window without its title bar and with the shadow GTK draws."""
        with self._lock, suppress(error.XError):
            return self._client(self._display.create_resource_object("window", window.id))
        return window.box

    def _client(self, window: Any) -> tuple[int, int, int, int]:
        size = window.get_geometry()
        corner = self._root.translate_coords(window, 0, 0)
        return corner.x, corner.y, size.width, size.height

    def _box(self, window: Any) -> tuple[int, int, int, int]:
        """Return the window with its title bar and without the shadow GTK draws around it."""
        x, y, width, height = self._client(window)
        left, right, top, bottom = self._property(window, "_NET_FRAME_EXTENTS") or (0, 0, 0, 0)
        shadow = self._property(window, "_GTK_FRAME_EXTENTS")
        if shadow is not None:
            left, right, top, bottom = (-value for value in shadow)
        return x - left, y - top, width + left + right, height + top + bottom

    def _screens(self) -> list[tuple[int, int, int, int]]:
        try:
            resources = self._root.xrr_get_screen_resources()
            found = [
                self._root.xrr_get_crtc_info(crtc, resources.config_timestamp)
                for crtc in resources.crtcs
            ]
            return [(screen.x, screen.y, screen.width, screen.height) for screen in found]
        except Exception:
            screen = self._display.screen()
            return [(0, 0, screen.width_in_pixels, screen.height_in_pixels)]

    def _stacking(self) -> list[int]:
        listed = self._property(self._root, "_NET_CLIENT_LIST_STACKING")
        if listed is not None:
            return list(listed)
        return [child.id for child in self._root.query_tree().children]

    def _active(self) -> int:
        return self._number(self._root, "_NET_ACTIVE_WINDOW", 0)

    def _dialogs(self, identifier: int) -> list[int]:
        """Return the dialogs of a window. They take the focus in its place."""
        found = []
        for child in self._stacking():
            with suppress(error.XError):
                window = self._display.create_resource_object("window", child)
                if self._number(window, "WM_TRANSIENT_FOR", 0) == identifier:
                    found.append(child)
        return found

    def _property(self, window: Any, name: str) -> Any:
        atom = self._display.intern_atom(name)
        found = window.get_full_property(atom, X.AnyPropertyType)
        return None if found is None or not len(found.value) else found.value

    def _number(self, window: Any, name: str, default: int) -> int:
        value = self._property(window, name)
        return default if value is None else int(value[0])

    def _atoms(self, window: Any, name: str) -> set[str]:
        return {self._display.get_atom_name(atom) for atom in self._property(window, name) or ()}


def _seen(box: tuple[int, int, int, int], screens: list[tuple[int, int, int, int]]) -> bool:
    """Return whether at least two pixels of a window lie on a monitor."""
    x, y, width, height = box
    if width < 2 or height < 2:
        return False
    return any(
        left < x + width and x < left + wide and top < y + height and y < top + high
        for left, top, wide, high in screens
    )
