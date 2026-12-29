"""The hands of dexiwa: mouse moves, clicks, typing, scrolling, hotkeys.

TRANSPLANTED from localdive src/localdive/actions/input.py (Apache-2.0).
localdive's KillSwitch is replaced by a minimal StopFlag with the same
check()/stopped contract, and make_backend keeps only the Linux path.

Proven behavior this carries (all from the reference repos):
- click holds the button 0.03 s: some apps miss an instant press
  (localdive _HOLD_S; DeskDive ActionPacing::Standard 16-24 ms).
- typing pauses every 10 characters so a Stop can land (localdive).
- scroll steps sleep 0.015 s between ticks (localdive _SCROLL_S).
- key chords press in order, release in reverse (DeskDive driver.rs:735).
- every press goes through _holding() so NOTHING stays pressed after an
  error or exit (localdive atexit release — the stuck-key bug class).
"""

from __future__ import annotations

import atexit
import os
import re
import sys
import time
import unicodedata
from collections.abc import Callable, Collection, Iterator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from .wayland_input import YdotoolBackend
    from .x11_input import X11Keyboard

#: Pauses in seconds. Some apps miss a press that is over at once.
_HOLD_S, _SCROLL_S, _DRAG_S = 0.03, 0.015, 0.3
#: Characters between two pauses. Without any, a stop would come after a long queue of them.
_TYPE_GROUP, _TYPE_S = 10, 0.01
_TYPED_KEYS = {"\n": "enter", "\t": "tab"}
#: What separates the keys of one shortcut. A separator after another, as in ctrl++, is a key.
_PLUS = re.compile(r"(?<=[^\s+])\s*\+\s*")
_DASH_OR_SPACE = re.compile(r"(?<=[^\s-])\s*[\s-]\s*")
#: How people and models spell keys, without spaces, dashes and underscores.
KEY_NAMES = {
    spelling: name
    for name, spellings in {
        "ctrl": "control ctl ctrll leftctrl lctrl ctrlleft leftcontrol controlleft ctrlr rightctrl "
        "rctrl ctrlright rightcontrol controlright ⌃",
        "alt": "option opt altl leftalt lalt altleft altr rightalt ralt altright ⌥",
        "alt_gr": "altgr altgraph",
        "shift": "shiftl leftshift lshift shiftleft shiftr rightshift rshift shiftright ⇧",
        "cmd": "command cmdl leftcmd cmdr rightcmd leftcommand rightcommand ⌘",
        "win": "windows super meta winkey windowskey superl superr leftwin rightwin lwin rwin "
        "metaleft metaright start ⊞",
        "enter": "return ret kpenter numpadenter ↵ ⏎",
        "esc": "escape ⎋",
        "tab": "tabulator ⇥",
        "space": "spacebar spacekey",
        "backspace": "bksp bs ⌫",
        "delete": "del forwarddelete ⌦",
        "insert": "ins",
        "page_up": "pageup pgup prior ⇞",
        "page_down": "pagedown pgdn pgdown next ⇟",
        "up": "arrowup uparrow ↑",
        "down": "arrowdown downarrow ↓",
        "left": "arrowleft leftarrow ←",
        "right": "arrowright rightarrow →",
        "home": "pos1",
        "caps_lock": "capslock caps ⇪",
        "num_lock": "numlock",
        "scroll_lock": "scrolllock",
        "print_screen": "printscreen prtsc prtscn prtscr printscr print snapshot sysrq",
        "pause": "break pausebreak",
        "menu": "apps contextmenu application",
        "media_volume_up": "volumeup volup audiovolumeup mediavolumeup",
        "media_volume_down": "volumedown voldown audiovolumedown mediavolumedown",
        "media_volume_mute": "volumemute mute audiovolumemute mediavolumemute",
        "media_play_pause": "playpause play mediaplaypause",
        "media_next": "nexttrack mediatracknext medianext",
        "media_previous": "previoustrack prevtrack mediatrackprevious mediaprevious",
        "+": "plus",
        "-": "minus dash hyphen",
        "=": "equal equals",
        ",": "comma",
        ".": "period dot",
        "/": "slash",
        "\\": "backslash",
        ";": "semicolon",
        "'": "quote apostrophe",
        "`": "backtick backquote grave",
        "[": "bracketleft leftbracket",
        "]": "bracketright rightbracket",
    }.items()
    for spelling in spellings.split()
}


class StoppedError(RuntimeError):
    """The actuator was stopped mid-action; nothing stays pressed."""


class StopFlag:
    """Minimal KillSwitch (localdive safety/killswitch.py contract)."""

    def __init__(self) -> None:
        self.stopped = False

    def check(self) -> None:
        if self.stopped:
            raise StoppedError("Task stopped")

    def stop(self) -> None:
        self.stopped = True


class InputBackend(Protocol):
    #: Names that key_down knows. Every single character works as well.
    keys: Collection[str]

    def position(self) -> tuple[int, int]: ...

    def move_to(self, x: int, y: int) -> None: ...

    def mouse_down(self, button: str, clicks: int = 1) -> None: ...

    def mouse_up(self, button: str, clicks: int = 1) -> None: ...

    def scroll_by(self, dx: int, dy: int) -> None: ...

    def key_down(self, key: str) -> None: ...

    def key_up(self, key: str) -> None: ...

    def type_character(self, character: str) -> None: ...


class PynputBackend:
    def __init__(self) -> None:
        from pynput import keyboard, mouse

        self._keyboard = keyboard.Controller()
        self._mouse = mouse.Controller()
        self._key_enum = keyboard.Key
        self._key_code = keyboard.KeyCode
        self._button_enum = mouse.Button
        self.keys = {key.name for key in keyboard.Key} | {"win"}
        self._x11 = _x11_keyboard()

    def position(self) -> tuple[int, int]:
        x, y = self._mouse.position
        return round(x), round(y)

    def move_to(self, x: int, y: int) -> None:
        self._mouse.position = (x, y)

    def mouse_down(self, button: str, clicks: int = 1) -> None:
        self._mouse.press(self._button_enum[button])

    def mouse_up(self, button: str, clicks: int = 1) -> None:
        self._mouse.release(self._button_enum[button])

    def scroll_by(self, dx: int, dy: int) -> None:
        self._mouse.scroll(dx, dy)

    def _key(self, key: str) -> Any:
        if len(key) == 1:
            return self._key_code.from_char(key)
        return self._key_enum["cmd" if key == "win" else key]

    def key_down(self, key: str) -> None:
        if self._x11 is not None and self._x11.has(key):
            self._x11.press(key)
            return
        self._keyboard.press(self._key(key))

    def key_up(self, key: str) -> None:
        if self._x11 is None or not self._x11.release(key):
            self._keyboard.release(self._key(key))

    def type_character(self, character: str) -> None:
        if self._x11 is not None and self._x11.has(character):
            self._x11.press(character, typing=True)
            self._x11.release(character)
            return
        self._keyboard.type(character)


def _x11_keyboard() -> "X11Keyboard | None":
    """Return the keys of the X server where it can press them, else None."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        from Xlib import display

        from .x11_input import X11Keyboard

        connection = display.Display()
        if not connection.has_extension("XTEST"):
            connection.close()
            return None
        return X11Keyboard(connection)
    except Exception:
        # Without a display or the extension pynput's way stays the only one.
        return None


class PynputActuator:
    """Moves the pointer, clicks and types. Nothing stays pressed after an error or a stop.

    cursor_speed is the time in seconds the pointer takes to its target, 0 is at once.
    last_input is the time.monotonic() of the last event, pointer the last place it was moved to.
    """

    def __init__(
        self,
        backend: InputBackend | None = None,
        *,
        stop: StopFlag | None = None,
        platform: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        cursor_speed: float = 0.0,
    ) -> None:
        self.backend = backend or PynputBackend()
        self.stop = stop or StopFlag()
        self.platform = platform or sys.platform
        self.cursor_speed = cursor_speed
        self.last_input = 0.0
        self.pointer: tuple[int, int] | None = None
        self._sleep = sleep
        self._pressed: list[tuple[Callable[..., None], tuple[Any, ...]]] = []
        # A thread that is cut off at exit does not get to release anything itself.
        atexit.register(self._release)

    def _check(self) -> None:
        self.stop.check()

    def _check_while_pressed(self) -> None:
        """Like _check, but never waits for a pause with a button or key held down."""
        if self.stop.stopped:
            raise StoppedError("Task stopped")

    def _send(self, event: Callable[..., None], *values: Any) -> None:
        event(*values)
        self.last_input = time.monotonic()

    @contextmanager
    def _holding(
        self, down: Callable[..., None], up: Callable[..., None], *values: Any
    ) -> Iterator[None]:
        self._pressed.append((up, values))
        try:
            self._send(down, *values)
            yield
        finally:
            if (up, values) in self._pressed:
                self._pressed.remove((up, values))
                self._send(up, *values)

    def _release(self) -> None:
        while self._pressed:
            up, values = self._pressed.pop()
            up(*values)

    @staticmethod
    def _button(button: str) -> str:
        normalized = button.lower()
        if normalized not in {"left", "right", "middle"}:
            raise ValueError(f"Unknown mouse button: {button}")
        return normalized

    def move(self, x: int, y: int, glide: float | None = None) -> None:
        self._check()
        self._move(x, y, self.cursor_speed if glide is None else glide, self._check)

    def _move(self, x: int, y: int, seconds: float, check: Callable[[], None]) -> None:
        start_x, start_y = self.backend.position()
        steps = max(1, round(seconds * 60)) if (start_x, start_y) != (x, y) else 1
        begun = time.monotonic()
        for step in range(1, steps + 1):
            check()
            place = (
                round(start_x + (x - start_x) * step / steps),
                round(start_y + (y - start_y) * step / steps),
            )
            self._send(self.backend.move_to, *place)
            self.pointer = place
            if step < steps:
                # Sleeps last longer than asked on some systems, so aim at the time that is due.
                self._sleep(max(0.0, begun + seconds * step / steps - time.monotonic()))

    def click(self, x: int, y: int, button: str = "left", double: bool = False) -> None:
        selected = self._button(button)
        self.move(x, y)
        for clicks in (1, 2) if double else (1,):
            self._check()
            with self._holding(self.backend.mouse_down, self.backend.mouse_up, selected, clicks):
                self._sleep(_HOLD_S)
                self._check_while_pressed()
            self._sleep(_HOLD_S)

    def double_click(self, x: int, y: int, button: str = "left") -> None:
        self.click(x, y, button=button, double=True)

    def right_click(self, x: int, y: int) -> None:
        self.click(x, y, button="right")

    def drag(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        self.move(*start)
        self._check()
        with self._holding(self.backend.mouse_down, self.backend.mouse_up, "left"):
            self._sleep(_HOLD_S)
            self._move(*end, _DRAG_S, self._check_while_pressed)
            # Some apps only see the place to drop on when the pointer rests there.
            self._sleep(_HOLD_S)
            self._check_while_pressed()

    def type_text(self, text: str) -> None:
        lines = text.replace("\r\n", "\n").replace("\r", "\n")
        whole = getattr(self.backend, "type_string", None)
        if callable(whole):
            # ydotool types the whole string in one client invocation
            self._check()
            whole(lines)
            self.last_input = time.monotonic()
            return
        for count, character in enumerate(lines, start=1):
            self._check()
            if character in _TYPED_KEYS:
                self._tap(_TYPED_KEYS[character])
            elif unicodedata.category(character) not in {"Cc", "Cs"}:
                self._send(self.backend.type_character, character)
            if count % _TYPE_GROUP == 0:
                self._sleep(_TYPE_S)

    def press_keys(self, keys: list[str]) -> None:
        names = self._names(keys)
        self._check()
        with ExitStack() as held:
            for name in names:
                self._check_while_pressed()
                held.enter_context(self._holding(self.backend.key_down, self.backend.key_up, name))
                self._sleep(_TYPE_S)

    def _tap(self, name: str) -> None:
        with self._holding(self.backend.key_down, self.backend.key_up, name):
            pass

    def _names(self, keys: list[str]) -> list[str]:
        """Return the keys under the names the backend uses. Nothing is pressed for a wrong one."""
        names = []
        for spelled in keys:
            for part in [spelled] if len(spelled) == 1 else _PLUS.split(spelled.strip()):
                # "page down" and "page-down" are one key, "ctrl-c" and "ctrl shift t" are more.
                name = self._name(part)
                names.extend([name] if name else map(self._name, _DASH_OR_SPACE.split(part)))
                if None in names:
                    raise ValueError(
                        f"There is no key named {part!r} on this keyboard. Use a single character "
                        "or a name such as enter, esc, tab, space, up, page_down, f5, ctrl or alt."
                    )
        return names

    def _name(self, key: str) -> str | None:
        name = re.sub(r"(?<=\w)[\s_-]+(?=\w)|_", "", key.lower()) if len(key) > 1 else key
        name = KEY_NAMES.get(name, name)
        if name in {"mod", "cmd"}:
            return "cmd" if self.platform == "darwin" else "ctrl"
        if name in {"win", "alt_gr"}:
            return {"win": "cmd", "alt_gr": "alt"}[name] if self.platform == "darwin" else name
        if len(name) == 1:
            # Some capital letters have no single small one.
            return name.lower() if len(name.lower()) == 1 else name
        return name if name in self.backend.keys else None

    def scroll(
        self,
        direction: str,
        amount: int = 5,
        x: int | None = None,
        y: int | None = None,
    ) -> None:
        steps = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
        step = steps.get(direction.strip().lower())
        if step is None:
            raise ValueError(f"Unknown scroll direction: {direction}. Use up, down, left or right.")
        if x is not None and y is not None:
            self.move(x, y)
        for _ in range(amount):
            self._check()
            self._send(self.backend.scroll_by, *step)
            self._sleep(_SCROLL_S)


def _wayland_uinput_backend() -> "YdotoolBackend | None":  # noqa: F821
    """The uinput backend for Wayland sessions, or None when unusable.

    Live failure 2026-12-25: XTEST reaches only XWayland windows, so clicks
    and typing vanished into native Wayland apps (Firefox). ydotool's uinput
    device injects at kernel level and lands in every window.
    """
    if not os.environ.get("WAYLAND_DISPLAY"):
        return None
    try:
        from .wayland_input import YdotoolBackend, ydotool_available

        if ydotool_available():
            return YdotoolBackend()
    except Exception:
        return None
    return None


def _portal_backend():
    """The shared GNOME portal RemoteDesktop backend (v9): every reference
    repo's GNOME Wayland path — no daemon, no root, layout-aware typing,
    pointer confirmation. None when not a GNOME Wayland box / python3-gi
    missing; the actuator then degrades to ydotool, then XTEST. The SAME
    instance is shared with the Dexter tools (frames + input).
    """
    try:
        from .portal_input import portal

        return portal()
    except Exception:
        return None


def make_actuator() -> "PynputActuator | None":
    """Build the real actuator, or None on a machine without input control.

    v9 priority (the reference-repo consensus): GNOME portal
    RemoteDesktop first (opensky/freefall/DeskDive/divemakeup/opendive all
    inject through the portal on GNOME Wayland — none uses ydotool there),
    then ydotool's uinput, then XTEST. The portal backend starts lazily on
    the first real event, so building the actuator never blocks on the
    consent dialog; if sharing is refused, its methods raise and the
    desktop tools fall back to their subprocess paths.
    """
    try:
        portal = _portal_backend()
        if portal is not None:
            return PynputActuator(backend=portal)
        wayland = _wayland_uinput_backend()
        if wayland is not None:
            return PynputActuator(backend=wayland)
        return PynputActuator()
    except Exception:
        return None
