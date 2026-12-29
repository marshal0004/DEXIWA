"""Wayland input through ydotool's uinput device (kernel-level injection).

Why this exists (live failure 2026-12-25): on a Wayland session the XTEST
stack reaches ONLY XWayland windows. Firefox and most GNOME apps run as
native Wayland windows, so the cat could open them (xdg-open/subprocess)
but every click/key typed into them vanished — "it opens firefox but is
stuck, can't do any search or type". ydotool injects through /dev/uinput,
which the compositor treats like a real keyboard/mouse, so events land in
EVERY window: native Wayland, XWayland and text consoles.

CLI contract verified against the ydotool source (ReimuNotMoe/ydotool,
Client/*.c, AGPL-3.0 — we call the binary, we do not copy its code):
- Client/ydotool.c:147-155 — socket: $YDOTOOL_SOCKET, else
  $XDG_RUNTIME_DIR/.ydotool_socket, else /tmp/.ydotool_socket.
- Client/tool_mousemove.c — `mousemove -a -x X -y Y` absolute move;
  `mousemove -w -x dx -y dy` emits REL_HWHEEL/REL_WHEEL (real scrolling).
- Client/tool_click.c help — button spec 0x<action><button>: action 0x40
  = down, 0x80 = up, 0xC0 = both; button 0=LEFT, 1=RIGHT, 2=MIDDLE.
- Client/tool_key.c help — `key <code>:<pressed>` with evdev KEY_* codes.
- Client/tool_type.c — `type <string>`.

Key codes below are the canonical ones from
/usr/include/linux/input-event-codes.h (the table ydotool's help points to).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import unicodedata

#: evdev codes (linux/input-event-codes.h) for everything the actuator's
#: KEY_NAMES spelling table can resolve to, plus every printable ASCII char.
_ROW_QP = "qwertyuiop"   # codes 16..25
_ROW_AL = "asdfghjkl"     # codes 30..38
_ROW_ZM = "zxcvbnm"      # codes 44..50
EVDEV_CODES: dict[str, int] = {
    "esc": 1,
    **{str(digit): 2 + digit for digit in range(10)},
    "-": 12, "=": 13, "backspace": 14, "tab": 15,
    **{ch: 16 + i for i, ch in enumerate(_ROW_QP)},
    "[": 26, "]": 27, "enter": 28, "ctrl": 29,
    **{ch: 30 + i for i, ch in enumerate(_ROW_AL)},
    ";": 39, "'": 40, "`": 41, "shift": 42, "\\": 43,
    **{ch: 44 + i for i, ch in enumerate(_ROW_ZM)},
    ",": 51, ".": 52, "/": 53,
    "space": 57, "caps_lock": 58,
    **{f"f{i}": 59 + i for i in range(1, 11)},  # f1..f10 = 59..68
    "num_lock": 69, "scroll_lock": 70, "f11": 87, "f12": 88,
    "print_screen": 99, "pause": 119,
    "ctrl_r": 97, "alt_r": 100,
    "home": 102, "up": 103, "page_up": 104,
    "left": 105, "right": 106, "end": 107, "down": 108, "page_down": 109,
    "insert": 110, "delete": 111,
    "media_volume_up": 115, "media_volume_down": 114, "media_volume_mute": 113,
    "media_play_pause": 164, "media_next": 163, "media_previous": 165,
    "win": 125, "menu": 139,
}

EVDEV_CODES["alt"] = 56   # KEY_LEFTALT
EVDEV_CODES["alt_gr"] = 100  # KEY_RIGHTALT, same code as alt_r

#: ydotool click button numbers (Client/tool_click.c help: 0=LEFT .. 2=MIDDLE)
_BUTTONS = {"left": 0x00, "right": 0x01, "middle": 0x02}
_DOWN, _UP, _FULL = 0x40, 0x80, 0xC0

#: Seconds for one ydotool invocation. Each event spawns the client, which
# connects, sends and exits; the daemon holds the uinput device.
_EVENT_TIMEOUT = 2.0


class YdotoolError(RuntimeError):
    """ydotool could not inject an event (daemon down, uinput refused)."""


def ydotool_sockets(env: dict | None = None) -> list[str]:
    """Socket paths ydotool would try, in the client's own order.

    v9 (2026-12-27 live root cause): ydotool >= 1.0 defaults BOTH ydotoold
    and its client to /run/ydotool-socket — which the Arch package's
    ydotool.service uses — and that path was missing here, so
    ydotool_available() went False on the live box, the hands fell back to
    X11 XTEST, and every click/type into a native Wayland window (Firefox)
    vanished. It is now first-checked (after $YDOTOOL_SOCKET, which always
    wins when set)."""
    env = env if env is not None else dict(os.environ)
    paths = []
    override = (env.get("YDOTOOL_SOCKET") or "").strip()
    if override:
        paths.append(override)
    paths.append("/run/ydotool-socket")           # ydotool >= 1.0 default (Arch)
    runtime = (env.get("XDG_RUNTIME_DIR") or "").strip()
    if runtime:
        paths.append(f"{runtime}/.ydotool_socket")
    paths.append("/tmp/.ydotool_socket")
    return paths


def ydotool_available(
    env: dict | None = None,
    which=None,
    exists=None,
) -> bool:
    """True when the ydotool client AND a daemon socket are present."""
    env = env if env is not None else dict(os.environ)
    which = which or shutil.which
    exists = exists or os.path.exists
    if which("ydotool") is None:
        return False
    if not any(
        [
            (env.get("WAYLAND_DISPLAY") or "").strip(),
            (env.get("XDG_SESSION_TYPE") or "").strip().lower() == "wayland",
        ]
    ):
        return False
    return any(exists(path) for path in ydotool_sockets(env))


class YdotoolBackend:
    """InputBackend protocol (actuator.py) on ydotool's uinput injection.

    Events land in native Wayland windows, XWayland windows and consoles.
    position() reports the last place we moved to (ydotool cannot read the
    real pointer; the actuator only uses it as the glide start, and with the
    default cursor_speed=0 it never matters). `keys` is every name EVDEV_CODES
    knows, which covers the actuator's KEY_NAMES spellings after its own
    normalization.
    """

    name = "ydotool"

    def __init__(self, runner=None, env: dict | None = None) -> None:
        self._runner = runner or self._run
        self._env = env
        self._place = (0, 0)

    @property
    def keys(self) -> set[str]:
        return set(EVDEV_CODES)

    def _run(self, argv: list[str]) -> None:
        try:
            done = subprocess.run(
                argv, capture_output=True, text=True,
                timeout=_EVENT_TIMEOUT, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise YdotoolError(f"ydotool {argv[0]} failed: {exc}") from exc
        if done.returncode != 0:
            detail = (done.stderr or done.stdout or "").strip().splitlines()
            raise YdotoolError(
                f"ydotool {argv[0]} exit {done.returncode}: "
                + (detail[0][:120] if detail else "no message")
            )

    # ---- pointer ----

    def position(self) -> tuple[int, int]:
        return self._place

    def move_to(self, x: int, y: int) -> None:
        self._runner(["ydotool", "mousemove", "-a", "-x", str(x), "-y", str(y)])
        self._place = (x, y)

    def mouse_down(self, button: str, clicks: int = 1) -> None:
        self._runner(["ydotool", "click", hex(_DOWN | _BUTTONS[button])])

    def mouse_up(self, button: str, clicks: int = 1) -> None:
        self._runner(["ydotool", "click", hex(_UP | _BUTTONS[button])])

    def scroll_by(self, dx: int, dy: int) -> None:
        # Client/tool_mousemove.c: -w emits REL_HWHEEL(x) + REL_WHEEL(y).
        # REL_WHEEL positive = scroll up, matching pynput's mouse.scroll.
        if dx or dy:
            self._runner(["ydotool", "mousemove", "-w", "-x", str(dx), "-y", str(dy)])

    # ---- keyboard ----

    def key_down(self, key: str) -> None:
        code = EVDEV_CODES.get(key)
        if code is None:
            raise YdotoolError(f"no evdev code for key {key!r}")
        self._runner(["ydotool", "key", f"{code}:1"])

    def key_up(self, key: str) -> None:
        code = EVDEV_CODES.get(key)
        if code is None:
            raise YdotoolError(f"no evdev code for key {key!r}")
        self._runner(["ydotool", "key", f"{code}:0"])

    def type_character(self, character: str) -> None:
        code = EVDEV_CODES.get(character)
        if code is not None:
            self._runner(["ydotool", "key", f"{code}:1", f"{code}:0"])
            return
        if character.isupper() and EVDEV_CODES.get(character.lower()) is not None:
            shift = EVDEV_CODES["shift"]
            letter = EVDEV_CODES[character.lower()]
            self._runner(["ydotool", "key", f"{shift}:1", f"{letter}:1",
                          f"{letter}:0", f"{shift}:0"])
            return
        if unicodedata.category(character) in {"Cc", "Cs"}:
            return
        # non-ASCII (unicode) — `type` handles it; strings starting with '-'
        # would be eaten as an option, so keep them for the keycode path only.
        if not character.lstrip().startswith("-"):
            self._runner(["ydotool", "type", "--", character])
            return
        raise YdotoolError(f"cannot type character {character!r}")

    def type_string(self, text: str) -> None:
        """One `ydotool type` for the whole string (one spawn, fast)."""
        lines = text.replace("\r\n", "\n").replace("\r", "\n")
        for line in lines.split("\n")[:-1]:
            if line:
                self._runner(["ydotool", "type", "--", line])
            self.key_down("enter")
            self.key_up("enter")
        last = lines.split("\n")[-1]
        if last:
            self._runner(["ydotool", "type", "--", last])
