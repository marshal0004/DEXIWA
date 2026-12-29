"""The GNOME portal hands and eyes: client of the vendored opensky helper.

WHY THIS EXISTS (v9, 2026-12-27): every reference repo that controls GNOME
Wayland — opensky, freefall, DeskDive, divemakeup, both opendives,
open-skydive — injects mouse/keyboard through the xdg-desktop-portal
RemoteDesktop interface (`NotifyPointerMotionAbsolute`, `NotifyPointerButton`,
`NotifyKeyboardKeysym`, ...) and NOT through ydotool. It is the sanctioned
GNOME path: no daemon, no root, no uinput, no input group; one consent
dialog, persisted with a restore token (persist_mode 2 = until revoked).

The live bug this kills: on Arch, ydotoold's socket is /run/ydotool-socket
(ydotool >= 1.0 default), which dexiwa's old availability check did not
know — so `ydotool_available()` was False, the cat silently fell back to
XTEST/X11, and every click/key into a native Wayland window (Firefox!)
vanished. "It opens firefox but can't do any search or type." The portal
backend also brings layout-aware typing (libxkbcommon through the helper)
and pointer-position confirmation — both beyond what ydotool offers.

Architecture (opensky app/gnome.js Portal class, ported to Python):
- one helper subprocess (dexiwa/platform/gnome_portal.py, vendored opensky
  code) holds the portal session; JSON lines go in, JSON lines (+ raw BGRA
  frame bytes) come out;
- a reader thread resolves pending requests by id and handles the async
  events (ready / token / closed / incomplete);
- the restore token is persisted at <data_dir>/portal_restore_token so the
  GNOME dialog is answered once per grant, not once per launch;
- the helper dying is not fatal: the next request respawns it with the
  stored token (opensky's resume pattern).

This module implements the InputBackend protocol (platform/actuator.py):
position/move_to/mouse_down/mouse_up/scroll_by/key_down/key_up/
type_character (+ type_string fast path), and additionally:
- frame() -> (width, height, BGRA bytes) for the Dexter VLA loop;
- monitor bounds in desktop coordinates for pixel<->desktop mapping.
"""

from __future__ import annotations

import json
import os

from . import user_activity  # noqa: F401 — quoted return annotations below
import queue
import subprocess
import threading
from pathlib import Path

#: X keysyms (X11/keysymdef.h) for the names the actuator can spell.
#: Table follows opensky app/gnome.js `symbols` + freefall clients/linux/
#: src/keysyms.rs (evdev_button 0x110/0x111/0x112 lives in the helper).
KEYSYMS: dict[str, int] = {
    "enter": 0xFF0D, "return": 0xFF0D, "tab": 0xFF09,
    "backspace": 0xFF08, "space": 0x20, "esc": 0xFF1B, "escape": 0xFF1B,
    "delete": 0xFFFF, "home": 0xFF50, "end": 0xFF57,
    "left": 0xFF51, "up": 0xFF52, "right": 0xFF53, "down": 0xFF54,
    "page_up": 0xFF55, "page_down": 0xFF56, "insert": 0xFF63,
    "ctrl": 0xFFE3, "shift": 0xFFE1, "alt": 0xFFE9,
    "win": 0xFFEB, "meta": 0xFFEB, "super": 0xFFEB, "cmd": 0xFFEB,
    "alt_gr": 0xFF7E, "print_screen": 0xFF61, "pause": 0xFF13,
    "menu": 0xFF67, "caps_lock": 0xFFE5,
    "num_lock": 0xFF7F, "scroll_lock": 0xFF14,
    **{f"f{i}": 0xFFBE + i - 1 for i in range(1, 13)},
    **{chr(c): c for c in range(0x20, 0x7F)},  # printable ASCII
}

#: Which env vars cross into the helper (opensky gnome.js connect()).
_ENV_KEEP = (
    "HOME", "USER", "LANG", "LANGUAGE", "DISPLAY", "WAYLAND_DISPLAY",
    "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS", "PIPEWIRE_REMOTE",
)
_ENV_PREFIXES = ("XDG_", "LC_")

_START_TIMEOUT = 600.0  # the GNOME consent dialog can wait for a person
_REQUEST_TIMEOUT = 10.0
_FRAME_TIMEOUT = 6.0
_MAX_FRAME_BYTES = 256 * 1024 * 1024


class PortalError(RuntimeError):
    """The portal helper refused or failed an operation."""


def is_gnome_wayland(env: dict | None = None) -> bool:
    """True on a GNOME Wayland session (opensky gnome.js isGnomeWayland)."""
    env = env if env is not None else dict(os.environ)
    return bool(
        (env.get("WAYLAND_DISPLAY") or "").strip()
        and not (env.get("HYPRLAND_INSTANCE_SIGNATURE") or "").strip()
        and not (env.get("SWAYSOCK") or "").strip()
        and "gnome" in (env.get("XDG_CURRENT_DESKTOP") or "").lower().split(":")
    )


_PROBE_CACHE: dict[str, bool] = {}


def portal_supported(python: str = "/usr/bin/python3",
                     env: dict | None = None) -> bool:
    """GNOME Wayland + a python3 that can import gi (python3-gi).

    Result is cached: the probe spawns `python3 -I -B -c 'import gi'` once.
    """
    key = "probe"
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    ok = False
    if is_gnome_wayland(env) and os.path.isfile(python):
        try:
            done = subprocess.run(
                [python, "-I", "-B", "-c", "import gi"],
                capture_output=True, timeout=4, check=False,
            )
            ok = done.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ok = False
    _PROBE_CACHE[key] = ok
    return ok


def helper_path() -> str:
    return str(Path(__file__).with_name("gnome_portal.py"))


class PortalInputBackend:
    """InputBackend on the vendored opensky GNOME portal helper.

    The first real request spawns the helper and answers the one-time GNOME
    consent dialog (the caller's user does that). All coordinates are
    desktop-logical pixels, the same units the actuator uses everywhere.
    """

    name = "portal"

    def __init__(self, python: str = "/usr/bin/python3",
                 env: dict | None = None,
                 token_path: str | None = None,
                 helper: str | None = None) -> None:
        self._python = python
        self._env = env
        self._helper = str(helper) if helper else helper_path()
        self._token_path = Path(
            token_path
            or os.path.join(
                os.environ.get("DEXIWA_HOME")
                or os.path.join(
                    os.environ.get("XDG_DATA_HOME")
                    or os.path.expanduser("~/.local/share"),
                    "dexiwa",
                ),
                "portal_restore_token",
            )
        )
        self._proc: subprocess.Popen | None = None
        self._stdin_lock = threading.Lock()
        self._requests: dict[int, queue.SimpleQueue] = {}
        self._req_lock = threading.Lock()
        self._next_id = 0
        self._reader: threading.Thread | None = None
        self._ready = threading.Event()
        self._dead = threading.Event()  # reader thread saw EOF
        self._bounds: dict | None = None
        self._skip_restore = False
        self._problem = ""

    # ---------- lifecycle (opensky Portal.resume/connect/close) ----------

    @property
    def bounds(self) -> dict | None:
        """The shared monitor rect in desktop coordinates, once started."""
        return self._bounds

    def _token_load(self) -> str | None:
        try:
            text = self._token_path.read_text().strip()
            return text or None
        except OSError:
            return None

    def _token_save(self, token: str) -> None:
        try:
            self._token_path.parent.mkdir(parents=True, exist_ok=True)
            self._token_path.write_text(str(token))
        except OSError:
            pass  # sharing continues; GNOME just asks again next time

    def _token_clear(self) -> None:
        try:
            self._token_path.unlink()
        except OSError:
            pass

    def _spawn(self) -> None:
        env = {"PATH": "/usr/bin:/bin"}
        source = self._env if self._env is not None else dict(os.environ)
        for name in _ENV_KEEP:
            if name in source:
                env[name] = source[name]
        for name, value in source.items():
            if name.startswith(_ENV_PREFIXES):
                env[name] = value
        self._ready.clear()
        self._dead.clear()
        self._problem = ""
        self._proc = subprocess.Popen(
            [self._python, "-I", "-B", self._helper],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._reader = threading.Thread(
            target=self._read_stdout, name="dexiwa-portal", daemon=True
        )
        self._reader.start()
        threading.Thread(
            target=self._drain_stderr, name="dexiwa-portal-err", daemon=True
        ).start()

    def _drain_stderr(self) -> None:
        # Keep the helper's stderr from filling a pipe; remember the tail for
        # the "Install python3-gi" class of failures (opensky gnome.js).
        try:
            assert self._proc is not None and self._proc.stderr is not None
            for chunk in iter(lambda: self._proc.stderr.read(4096), b""):
                self._problem = (self._problem + chunk.decode("utf-8", "replace"))[-2000:]
        except Exception:
            pass

    def _alive(self) -> bool:
        return (
            self._proc is not None
            and self._proc.poll() is None
            and not self._dead.is_set()
        )

    def _fail_all(self, message: str) -> None:
        self._dead.set()
        with self._req_lock:
            pending = list(self._requests.values())
            self._requests.clear()
        for q in pending:
            q.put({"__error__": message})

    def _read_stdout(self) -> None:
        """Reader thread: JSON lines + `bytes`-prefixed frame payloads."""
        assert self._proc is not None and self._proc.stdout is not None
        out = self._proc.stdout
        buf = bytearray()
        header: dict | None = None
        try:
            while True:
                chunk = out.read1(65536) if hasattr(out, "read1") else out.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    if header is not None:
                        need = int(header["bytes"])
                        if len(buf) < need:
                            break
                        payload = bytes(buf[:need])
                        del buf[:need]
                        self._settle(header, payload)
                        header = None
                        continue
                    end = buf.find(b"\n")
                    if end < 0:
                        break
                    line = bytes(buf[:end])
                    del buf[: end + 1]
                    try:
                        message = json.loads(line)
                    except ValueError:
                        self._fail_all("Invalid GNOME desktop response.")
                        return
                    if not isinstance(message, dict):
                        self._fail_all("Invalid GNOME desktop response.")
                        return
                    if "bytes" in message:
                        width = message.get("width")
                        height = message.get("height")
                        nbytes = message.get("bytes")
                        if (
                            not all(isinstance(v, int) for v in (width, height, nbytes))
                            or width < 1 or height < 1
                            or nbytes != width * height * 4
                            or nbytes > _MAX_FRAME_BYTES
                        ):
                            self._fail_all("Invalid GNOME screen frame.")
                            return
                        header = message
                    else:
                        self._handle_message(message)
        finally:
            self._fail_all("GNOME screen sharing ended.")

    def _handle_message(self, message: dict) -> None:
        event = message.get("event")
        if event == "ready":
            self._ready.set()
        elif event == "closed":
            self._fail_all("GNOME screen sharing ended.")
        elif event == "token":
            self._token_save(str(message.get("token", "")))
            self._skip_restore = False
        elif event == "incomplete":
            # A grant that can't share input+screen: forget the token so the
            # next start asks properly (opensky gnome.js 'incomplete').
            if not self._skip_restore:
                self._token_clear()
        else:
            self._settle(message, b"")

    def _settle(self, message: dict, payload: bytes) -> None:
        with self._req_lock:
            q = self._requests.pop(int(message.get("id", -1)), None)
        if q is None:
            return
        if message.get("error"):
            q.put({"__error__": str(message["error"])})
        else:
            message = dict(message)
            message["__payload__"] = payload
            q.put(message)

    def _request(self, op: str, values: dict | None = None,
                 timeout: float = _REQUEST_TIMEOUT) -> dict:
        """One helper round-trip. Raises PortalError; never returns junk."""
        if not self._alive():
            self._start()
        assert self._proc is not None and self._proc.stdin is not None
        with self._req_lock:
            self._next_id += 1
            rid = self._next_id
            q: queue.SimpleQueue = queue.SimpleQueue()
            self._requests[rid] = q
        line = json.dumps({"id": rid, "op": op, **(values or {})}) + "\n"
        with self._stdin_lock:
            try:
                self._proc.stdin.write(line.encode())
                self._proc.stdin.flush()
            except (OSError, ValueError):
                with self._req_lock:
                    self._requests.pop(rid, None)
                raise PortalError("GNOME screen sharing ended.")
        try:
            reply = q.get(timeout=timeout)
        except queue.Empty:
            with self._req_lock:
                self._requests.pop(rid, None)
            raise PortalError(f"portal {op} timed out after {timeout}s")
        if "__error__" in reply:
            raise PortalError(str(reply["__error__"]))
        return reply

    def _start(self) -> None:
        """Spawn the helper and start sharing (resume pattern)."""
        if self._alive() and self._bounds is not None:
            return
        if self._alive():
            self._close_proc()
        self._spawn()
        if not self._ready.wait(timeout=15):
            raise PortalError(
                "The GNOME desktop helper did not start. "
                + (self._problem.strip()[-200:] or "Install python3-gi.")
            )
        token = None if self._skip_restore else self._token_load()
        reply = self._request("start", {"token": token}, timeout=_START_TIMEOUT)
        monitor = reply.get("monitor")
        if not isinstance(monitor, dict):
            raise PortalError("portal start returned no monitor")
        self._bounds = monitor

    def _close_proc(self) -> None:
        proc, self._proc = self._proc, None
        self._bounds = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()  # helper closes the session and exits
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()

    def close(self) -> None:
        self._close_proc()
        self._fail_all("closed by dexiwa")

    # ---------- InputBackend protocol (platform/actuator) ----------

    @property
    def keys(self) -> set[str]:
        return set(KEYSYMS)

    def position(self) -> tuple[int, int]:
        reply = self._request("pointer")
        return int(round(reply.get("x", 0))), int(round(reply.get("y", 0)))

    def move_to(self, x: int, y: int) -> None:
        self._request("move", {"x": int(x), "y": int(y)})

    def mouse_down(self, button: str, clicks: int = 1) -> None:
        self._request("button", {"button": _button(button), "state": 1})

    def mouse_up(self, button: str, clicks: int = 1) -> None:
        self._request("button", {"button": _button(button), "state": 0})

    def scroll_by(self, dx: int, dy: int) -> None:
        # dexiwa's contract (pynput/ydotool backends): positive dy scrolls
        # UP. The portal's discrete wheel: positive steps scroll DOWN.
        if dy:
            self._request("scroll", {"steps": -int(dy), "axis": 0})
        if dx:
            self._request("scroll", {"steps": -int(dx), "axis": 1})

    def key_down(self, key: str) -> None:
        code = KEYSYMS.get(key)
        if code is None:
            raise PortalError(f"no keysym for key {key!r}")
        self._request("keyevent", {"code": code, "state": 1})

    def key_up(self, key: str) -> None:
        code = KEYSYMS.get(key)
        if code is None:
            raise PortalError(f"no keysym for key {key!r}")
        self._request("keyevent", {"code": code, "state": 0})

    def type_character(self, character: str) -> None:
        self._request("type", {"text": character})

    def type_string(self, text: str) -> None:
        """One helper `type` per whole string (one round-trip, fast)."""
        text = str(text or "")
        if not text:
            return
        try:
            self._request("type", {"text": text})
            return
        except PortalError:
            pass
        # Layout can't type the whole string: per character, skipping the
        # untypeable (the helper is layout-aware; chars it can't produce
        # are gone either way — same as the ydotool backend's policy).
        for ch in text.replace("\r\n", "\n").replace("\r", "\n"):
            if ch == "\n":
                self.key_down("enter")
                self.key_up("enter")
            else:
                try:
                    self._request("type", {"text": ch}, timeout=4)
                except PortalError:
                    continue

    # ---------- extras: frames for the Dexter VLA loop ----------

    def frame(self, timeout: float = _FRAME_TIMEOUT) -> tuple[int, int, bytes]:
        """The newest shared picture: (width, height, BGRA bytes)."""
        reply = self._request("frame", timeout=timeout)
        payload = reply.get("__payload__", b"")
        return int(reply["width"]), int(reply["height"]), bytes(payload)

    def user_active(self) -> bool:
        """Whether the person just produced input (opensky Activity)."""
        return bool(self._request("pointer").get("active"))

    # ---------- v14: cua user_activity adapter readings ----------

    def activity(self) -> "user_activity.Activity":
        """The PERSON's input state, our own injected events excluded.

        cua's adapter contract (user_activity.rs docstring): "Events the
        driver itself posts are not the user's; whether an adapter's
        reading excludes them is the adapter's contract." opensky's
        Activity marks only input later than our own as the person's, so
        `input`/`motion` below are the person's, never ours.
        """
        reply = self._request("pointer")
        return user_activity.Activity(
            button_held=False,  # Wayland reports no held-button state; cua's
            # macOS adapter reads it, ours honestly cannot. A held button
            # still shows up as fresh `input` for as long as it is down.
            since_last_input=reply.get("input"),
            since_pointer_motion=reply.get("motion"),
        )

    def screen_activity(self) -> "user_activity.Activity":
        """The shared monitor's churn: seconds since the screen changed.

        GNOME only sends a frame when something changed, so this reading
        is busy exactly while window animations, popups mapping, caret
        blinks, or the person's own use keep the screen moving — the race
        the post-action settle loop (settle.py) exists to not lose.
        """
        reply = self._request("pointer")
        return user_activity.Activity(
            button_held=False,
            since_last_input=reply.get("screen"),
            since_pointer_motion=None,
        )


def _button(button: str) -> str:
    normalized = str(button).lower()
    if normalized not in {"left", "right", "middle"}:
        raise PortalError(f"unknown mouse button {button!r}")
    return normalized


_SHARED: "PortalInputBackend | None" = None


def portal() -> "PortalInputBackend | None":
    """The process-wide portal backend, or None when unsupported.

    One helper process, one GNOME consent, one restore token — shared by
    the actuator (click/type) and the Dexter VLA loop (frames + input).
    """
    global _SHARED
    if _SHARED is None:
        try:
            if portal_supported():
                _SHARED = PortalInputBackend()
        except Exception:
            _SHARED = None
    return _SHARED
