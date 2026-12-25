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

try:  # actuator needs only the stdlib at import time (pynput/Xlib are lazy)
    from .actuator import PynputActuator, make_actuator
except ImportError:  # pragma: no cover - exotic installs without stdlib-only path
    PynputActuator = None  # type: ignore[assignment]
    make_actuator = lambda: None  # type: ignore[misc]
try:
    from .screen import MSSScreen, downscale, png_base64
except ImportError:  # pillow missing (voice-only install)
    MSSScreen = None  # type: ignore[assignment]
    downscale = None  # type: ignore[assignment]
    png_base64 = None  # type: ignore[assignment]
try:
    from .windows import Window, X11Windows
except ImportError:  # python-xlib missing (headless test boxes)
    Window = None  # type: ignore[assignment]
    X11Windows = None  # type: ignore[assignment]

__all__ = [
    "PynputActuator",
    "make_actuator",
    "MSSScreen",
    "downscale",
    "png_base64",
    "Window",
    "X11Windows",
]


def actuator():
    """Lazy singleton for the XTEST actuator; None without an X display."""
    global _ACTUATOR
    if _ACTUATOR is _UNSET:
        _ACTUATOR = make_actuator()
    return _ACTUATOR


def screen():
    """Lazy singleton for the mss screenshot capture; None when unusable."""
    global _SCREEN
    if _SCREEN is _UNSET:
        try:
            _SCREEN = MSSScreen()
        except Exception:
            _SCREEN = None
    return _SCREEN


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

