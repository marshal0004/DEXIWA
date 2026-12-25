"""The characters of the keyboard on X11, pressed as real keys.

TRANSPLANTED from localdive src/localdive/actions/x11.py (Apache-2.0),
adapted only in the pynput keysym-table import path.

pynput hands every single character to the window in front as a sent event. The X server does not
see it, so xterm and other programs that refuse sent events get nothing, and the hot keys of
dexiwa and of the window manager do not react. A press through XTEST comes from the X server
and arrives everywhere, as if the user had typed it. Characters that the layout does not have
keep the way of pynput.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib.util
import time
import unicodedata
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from Xlib import X
from Xlib.ext import xtest
from Xlib.protocol import event

_SHIFTS = (0xFFE1, 0xFFE2)
#: The keys that choose the third and fourth character of a key, AltGr on most keyboards.
_ALT_GR = (0xFE03, 0xFF7E)
_VOID = 0xFFFFFF
#: How long one reading of Caps Lock counts, in seconds.
_FRESH_S = 1.0


@cache
def _xlib() -> ctypes.CDLL:
    """Return libX11 with the functions of XKB typed, as ctypes would otherwise guess them."""
    library = ctypes.util.find_library("X11")
    if library is None:
        raise OSError("libX11 is not installed")
    x11 = ctypes.CDLL(library)
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XkbKeycodeToKeysym.restype = ctypes.c_ulong
    x11.XkbKeycodeToKeysym.argtypes = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_int, ctypes.c_int]
    return x11


class _XkbDisplay:
    """The keysyms of the X server's XKB keyboard, read through libX11 for one key, group and level.

    The core keyboard mapping that python-xlib reads has one row per key, and the columns of a
    group that has no AltGr characters are left out, so the row does not say which group a column
    belongs to. XKB does. libX11 keeps its own copy of the keyboard, read when the display is
    opened, so a new display is opened whenever the mapping changes.
    """

    def __init__(self) -> None:
        self._library = _xlib()
        self._display: int | None = self._library.XOpenDisplay(None)
        if not self._display:
            raise OSError("no X display for XKB")

    def __call__(self, code: int, group: int, level: int) -> int:
        return self._library.XkbKeycodeToKeysym(self._display, code, group, level)

    def close(self) -> None:
        self._library.XCloseDisplay(self._display)
        self._display = None


class X11Keyboard:
    """Presses the characters that the keyboard layout has as keys of that keyboard."""

    def __init__(self, connection: Any, open_xkb: Callable[[], Any] = _XkbDisplay) -> None:
        self._display = connection
        self._open_xkb = open_xkb
        self._xkb: Any = None
        self._rows: dict[int, Any] = {}
        #: group: its characters, each with its key, whether it needs Shift, whether it needs
        #: AltGr, and whether Caps Lock swaps it for its other case
        self._tables: dict[int, dict[str, tuple[int, bool, bool, bool]]] = {}
        self._shift = self._alt_gr = 0
        self._free: set[int] = set()
        self._caps_read = float("-inf")
        self._caps_lock = False
        #: the character, its key, and the keys of Shift and AltGr that were pressed for it
        self._held: list[tuple[str, int, list[int]]] = []
        self.read_layout()

    @property
    def _characters(self) -> dict[str, tuple[int, bool, bool, bool]]:
        """The characters of the keyboard group that is active now."""
        return self._table(self._group())

    def has(self, character: str) -> bool:
        """Tell whether a key of the keyboard types the character in the active group."""
        while self._display.pending_events():
            if isinstance(self._display.next_event(), event.MappingNotify):
                self.read_layout()
        return character in self._characters

    def press(self, character: str, *, typing: bool = False) -> None:
        """Press a character down, with Shift and AltGr where the layout needs them.

        typing asks for the character as written, also with Caps Lock on. Without it the key
        itself is pressed, which is what a shortcut names.
        """
        code, shift, alt_gr, swapped = self._characters[character]
        if typing and swapped and self._locked():
            # The lock swaps small and capital letters, as it does for the person at the keyboard.
            shift = not shift
        keys = [key for key, on in ((self._alt_gr, alt_gr), (self._shift, shift)) if on and key]
        for key in keys:
            xtest.fake_input(self._display, X.KeyPress, key)
        xtest.fake_input(self._display, X.KeyPress, code)
        self._held.append((character, code, keys))
        self._display.flush()

    def release(self, character: str) -> bool:
        """Let a pressed character up again, Shift and AltGr last. False when it is not down."""
        if not self._held or self._held[-1][0] != character:
            return False
        _, code, keys = self._held.pop()
        xtest.fake_input(self._display, X.KeyRelease, code)
        for key in reversed(keys):
            xtest.fake_input(self._display, X.KeyRelease, key)
        self._display.flush()
        return True

    def read_layout(self) -> None:
        """Read which key types which character in each group, and forget the groups read before."""
        first = self._display.display.info.min_keycode
        count = self._display.display.info.max_keycode - first + 1
        self._rows = dict(enumerate(self._display.get_keyboard_mapping(first, count), first))
        for code, symbols in self._rows.items():
            # pynput lends characters that are not on the keyboard to a key without any.
            if not any(symbol not in (0, _VOID) for symbol in symbols):
                self._free.add(code)
        self._shift = self._first(self._rows, _SHIFTS)
        self._alt_gr = self._first(self._rows, _ALT_GR)
        # Open the new keyboard before the old one is closed, so a failed open keeps the old one.
        previous = self._xkb
        self._xkb = self._open_xkb()
        if previous is not None:
            previous.close()
        self._tables = {}

    def _table(self, group: int) -> dict[str, tuple[int, bool, bool, bool]]:
        """Return the characters of one keyboard group, read once for each layout."""
        if group in self._tables:
            return self._tables[group]
        characters: dict[str, tuple[int, bool, bool, bool]] = {}
        for code in self._rows:
            if code in self._free:
                continue
            # The server wraps a group that the key does not have into the groups it has.
            groups = self._groups(code)
            found = [self._xkb(code, group % groups, level) for level in range(4)]
            texts = [_text(symbol) for symbol in _levels(found)]
            for index, text in enumerate(texts):
                pair = index & 2
                if not _plain(text):
                    continue
                if index & 1 and not self._shift or pair and not self._alt_gr:
                    # Without the key that chooses it, the character cannot be pressed.
                    continue
                characters.setdefault(
                    text,
                    (
                        code,
                        bool(index & 1),
                        bool(pair),
                        texts[pair].upper() == texts[pair + 1] != texts[pair],
                    ),
                )
        self._tables[group] = characters
        return characters

    def _groups(self, code: int) -> int:
        """Return how many keyboard groups a key has, counting from the first one."""
        count = 1
        for group in range(1, 4):
            if any(self._xkb(code, group, level) not in (0, _VOID) for level in range(4)):
                count = group + 1
        return count

    def _group(self) -> int:
        """Return the keyboard group that is active now, which the server keeps in the state."""
        return (self._display.screen().root.query_pointer().mask >> 13) & 3

    def _first(self, rows: dict[int, Any], symbols: tuple[int, ...]) -> int:
        """Return the first key that carries one of the symbols, or 0."""
        return next(
            (code for code, row in rows.items() if any(symbol in symbols for symbol in row)),
            0,
        )

    def _locked(self) -> bool:
        """Tell whether the Lock modifier is on, which is Caps Lock on every common layout."""
        if time.monotonic() - self._caps_read > _FRESH_S:
            state = self._display.screen().root.query_pointer().mask
            self._caps_lock = bool(state & X.LockMask)
            self._caps_read = time.monotonic()
        return self._caps_lock


def _levels(found: Sequence[int]) -> tuple[int, ...]:
    """Return the characters of a key in one group: plain, with Shift, with AltGr and with both.

    found holds the four levels of the group, as XKB gives them, so each one is where it belongs.
    """
    found = [0 if symbol == _VOID else symbol for symbol in found]
    return (*_pair(found, 0), *_pair(found, 2))


def _pair(found: list[int], start: int) -> tuple[int, int]:
    """Complete a pair as the X server does: a Latin letter alone brings its other case."""
    first = found[start] if len(found) > start else 0
    second = found[start + 1] if len(found) > start + 1 else 0
    if second or not first:
        return first, second
    if 0x41 <= first <= 0x5A:
        return first + 32, first
    if 0x61 <= first <= 0x7A:
        return first, first - 32
    return first, first


def _plain(text: str) -> bool:
    """Tell whether a character is written as it is, so it is no dead key."""
    return bool(text) and text.isprintable() and not unicodedata.combining(text)


def _text(symbol: int) -> str:
    """Return the character of a key symbol, or nothing when it has none."""
    code = symbol & 0xFFFFFF
    if symbol & 0xFF000000 == 0x01000000 and 0x20 <= code < 0x110000:
        try:
            return chr(code)
        except ValueError:
            return ""
    return _texts().get(symbol, "")


@cache
def _texts() -> dict[int, str]:
    """Return the character of every named key symbol, from the table that comes with pynput.

    The table is read from its file because importing pynput needs a display.
    """
    try:
        spec = importlib.util.find_spec("pynput")
        source = Path(next(iter(spec.submodule_search_locations or ())), "_util", "xorg_keysyms.py")
        spec = importlib.util.spec_from_file_location("dexiwa.keysyms", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except (ImportError, OSError, StopIteration, AttributeError):
        return {code: chr(code) for code in range(0x20, 0x7F)}
    texts = {symbol: text for symbol, text in module.SYMBOLS.values() if text}
    texts.update({code: chr(code) for code in range(0x20, 0x7F)})
    return texts
