"""DEXIWA platform layer: X11 input, screenshots, windows.

TRANSPLANTED from localdive (https://github.com/EschatiaLabs/localdive,
Apache-2.0), files src/localdive/actions/x11.py, actions/input.py,
perception/screen.py, perception/x11.py — the proven in-process XTEST
control stack. Dexiwa previously spawned one xdotool/ydotool subprocess
PER ACTION (move, click, every scroll tick, every key), which is slow and
fragile; this layer talks to the X server directly through python-xlib
XTEST — the pattern every reference repo uses (localdive actions/x11.py,
DeskDive src/desktop/x11.rs:755, NOCA input_controller _LinuxXTestBackend).

Nothing here is invented: the code below is localdive's, with imports and
naming adapted for dexiwa. All hardware objects are lazy singletons via
`actuator()`, `screen()`, `windows()`; each returns None when X11 is not
available (headless test boxes, pure Wayland sessions) and callers fall
back to subprocess tools.
"""

from __future__ import annotations

import os

try:  # actuator needs only the stdlib at import time (pynput/Xlib are lazy)
    from .actuator import PynputActuator, make_actuator
except ImportError:  # pragma: no cover - exotic installs without stdlib-only path
    PynputActuator = None  # type: ignore[assignment]
    make_actuator = lambda: None  # type: ignore[misc]
try:
    from .screen import (
        BLANK_STDDEV,
        MSSScreen,
        PortalScreen,
        WaylandScreen,
        downscale,
        is_blank,
        png_base64,
    )
except ImportError:  # pillow missing (voice-only install)
    BLANK_STDDEV = None  # type: ignore[assignment]
    MSSScreen = None  # type: ignore[assignment]
    PortalScreen = None  # type: ignore[assignment]
    WaylandScreen = None  # type: ignore[assignment]
    downscale = None  # type: ignore[assignment]
    is_blank = None  # type: ignore[assignment]
    png_base64 = None  # type: ignore[assignment]
try:
    from .windows import Window, X11Windows
except ImportError:  # python-xlib missing (headless test boxes)
    Window = None  # type: ignore[assignment]
    X11Windows = None  # type: ignore[assignment]
try:
    from .wayland_input import YdotoolBackend, ydotool_available
except ImportError:  # stdlib-only installs
    YdotoolBackend = None  # type: ignore[assignment]
    ydotool_available = lambda *a, **k: False  # type: ignore[misc]
try:
    from .portal_input import (
        PortalError,
        PortalInputBackend,
        is_gnome_wayland,
        portal as portal_backend,
        portal_supported,
    )
except ImportError:  # stdlib-only installs
    PortalError = RuntimeError  # type: ignore[misc]
    PortalInputBackend = None  # type: ignore[assignment]
    is_gnome_wayland = lambda *a, **k: False  # type: ignore[misc]
    portal_backend = lambda: None  # type: ignore[misc]
    portal_supported = lambda *a, **k: False  # type: ignore[misc]

__all__ = [
    "PynputActuator",
    "make_actuator",
    "MSSScreen",
    "PortalScreen",
    "WaylandScreen",
    "is_blank",
    "downscale",
    "png_base64",
    "Window",
    "X11Windows",
    "YdotoolBackend",
    "ydotool_available",
    "PortalInputBackend",
    "PortalError",
    "portal_backend",
    "portal_supported",
    "is_gnome_wayland",
]


def actuator():
    """Lazy singleton for the XTEST actuator; None without an X display."""
    global _ACTUATOR
    if _ACTUATOR is _UNSET:
        _ACTUATOR = make_actuator()
    return _ACTUATOR


def screen():
    """Lazy singleton for the screenshot capture; None when unusable.

    F1 (2026-12-28): GNOME Wayland prefers the PORTAL ScreenCast stream
    (PortalScreen) -- grim needs wlr-screencopy no GNOME compositor has,
    gnome-screenshot/spectacle are optional packages nobody installs, the
    org.gnome.Shell.Screenshot D-Bus API is restricted on modern GNOME,
    and mss grabs a blank XWayland root. The portal is the one route that
    works everywhere on GNOME Wayland (the consent the user already
    granted for input), and it shares the helper with the actuator and
    the Dexter loop. Other Wayland compositors: the compositor tools
    (grim on wlroots). X11 session: mss as before.
    """
    global _SCREEN
    if _SCREEN is _UNSET:
        try:
            if os.environ.get("WAYLAND_DISPLAY") and WaylandScreen is not None:
                if PortalScreen is not None and portal_supported():
                    _SCREEN = PortalScreen()
                else:
                    _SCREEN = WaylandScreen(
                        mss_fallback=_new_mss_screen,
                    )
            else:
                _SCREEN = MSSScreen()
        except Exception:
            _SCREEN = None
    return _SCREEN


def _new_mss_screen():
    try:
        return MSSScreen()
    except Exception:
        return None


def windows():
    """Lazy singleton for the EWMH window list; None without X11."""
    global _WINDOWS
    if _WINDOWS is _UNSET:
        try:
            _WINDOWS = X11Windows()
        except Exception:
            _WINDOWS = None
    return _WINDOWS


_unset = object()
_UNSET: object = _unset
_ACTUATOR: object = _unset
_SCREEN: object = _unset
_WINDOWS: object = _unset

