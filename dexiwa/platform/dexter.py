"""Dexter-1-0.8B hands: the v106 binary WebSocket protocol client.

PORTED (v9) from lymvista/DeskDive (MIT OR Apache-2.0):
- src/models/motor/dexter/wire.rs — the v106 packet shapes (serde
  snake_case maps; JPEG payloads as MessagePack bin);
- src/models/motor/dexter/mod.rs — the drive loop: acquire (warm socket
  reuse) -> view -> warmup -> session_begin -> instruction -> obs ->
  actions -> Pointer::burst (play thresholds, cursor deadzone, scroll
  gain) -> session_end;
- engine/dexter/README.md — the Dexter-1-0.8B serving contract: run the
  DeskDive worker (`python -m deskdive_dexter --model-dir <snapshot>
  --device cuda:0`) or the upstream Steelman-Labs/dexter server; it serves
  ws://127.0.0.1:8765/ws; the worker never injects pointer input itself
  — THIS client is the injector.

The user's v9 architecture: qwen3.5:2b is the planner brain (Ollama),
Dexter-1-0.8B is the pointer policy. The brain decides WHAT ("click the
search bar"), Dexter computes the trajectory (normalized pointer states,
30 Hz), dexiwa applies it through the portal hands.

Wire facts pinned from DeskDive (all verified in their repo):
- protocol_version = 106; server config must answer control_hz>0,
  image_schedule.request_stride>0, image_on_every_capture=true,
  combine.name == "play_steps";
- every obs carries a JPEG (bin), state = [x, y, left, right, scroll]
  NORMALIZED, t in seconds since the session's first capture;
- actions.rows = 4 rows of the same shape; buttons are > play
  .button_threshold; scroll accumulates s*play.scroll_gain when
  |s| >= play.scroll_threshold; pointer snaps to the previous point
  inside play.cursor_deadzone;
- step_status: "none" | "complete" | "impossible" — complete ends the
  drive, impossible means the target was not found;
- first_frame_id = read_frame_id + 2; row i belongs at
  (first_frame_id + i - read_frame_id)/control_hz seconds after the
  observation was captured.

Soft dependencies: `websockets` (sync client) and `msgpack` — imported
lazily; a machine without them simply gets "Dexter unavailable".
"""

from __future__ import annotations

import io
import re
import threading
import time
import uuid

VERSION = 106
#: DeskDive engine/dexter pin: Dexter-1-0.8B snapshot + v106 protocol.
PACKAGE_VERSION = "dexiwa-0.1.0"

_SESSION_ID_OK = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class DexterError(RuntimeError):
    """The Dexter worker refused, timed out, or closed."""


# ---------------------------------------------------------------- wire ----

def _pack(obj: dict) -> bytes:
    import msgpack

    return msgpack.packb(obj, use_bin_type=True)


def _unpack(data: bytes) -> dict:
    import msgpack

    reply = msgpack.unpackb(data, raw=False)
    if not isinstance(reply, dict):
        raise DexterError("Invalid v106 packet")
    return reply


class Socket:
    """Binary websocket speaking the v106 maps (wire.rs Socket)."""

    def __init__(self, ws) -> None:
        self.ws = ws

    def send(self, request: dict) -> None:
        try:
            self.ws.send(_pack(request))
        except Exception as exc:
            raise DexterError(f"Cannot send v106 packet: {exc}") from exc

    def receive(self, timeout: float = 10.0) -> dict:
        while True:
            try:
                message = self.ws.recv(timeout=timeout)
            except Exception as exc:
                raise DexterError(f"VLA connection lost: {exc}") from exc
            if isinstance(message, str):
                raise DexterError("Expected binary MessagePack")
            reply = _unpack(message)
            kind = reply.get("type")
            if kind == "keepalive":
                continue
            if kind == "view_refused":
                raise DexterError(f"view_refused: {reply.get('reason', '?')}")
            return reply

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass


def _dial(url: str, open_timeout: float = 5.0, key: str = "") -> Socket:
    """Connect to a v106 server. `key` (v10) adds a Bearer Authorization
    header — the remote/hosted Steelman-Labs server path (wss://...);
    the local DeskDive worker needs none."""
    from websockets.sync.client import connect

    if url.rstrip("/").endswith(":8765") and "/ws" not in url:
        url = url.rstrip("/") + "/ws"  # DeskDive: "/" becomes "/ws"
    headers = {"Authorization": f"Bearer {key}"} if key else None
    try:
        return Socket(connect(url, open_timeout=open_timeout,
                               additional_headers=headers))
    except TypeError:  # websockets < 13 called it extra_headers
        try:
            return Socket(connect(url, open_timeout=open_timeout,
                                  extra_headers=headers))
        except TypeError:
            if key:
                raise DexterError(
                    "this websockets version cannot send the Dexter API key —"
                    " pip install -U websockets")
            return Socket(connect(url, open_timeout=open_timeout))
    except Exception as exc:
        raise DexterError(f"Cannot reach the Dexter worker at {url}: {exc}") from exc


def _validated_config(reply: dict) -> dict:
    """The v106 step-model checks (DeskDive dexter/mod.rs open())."""
    if reply.get("type") != "server_config":
        raise DexterError("Expected server_config")
    cfg = reply
    schedule = cfg.get("image_schedule") or {}
    play = cfg.get("play") or {}
    combine = (cfg.get("combine") or {}).get("name", "")
    numbers = [
        play.get("button_threshold"), play.get("scroll_gain"),
        play.get("scroll_threshold"), play.get("cursor_deadzone"),
    ]
    if (
        cfg.get("protocol_version") != VERSION
        or not cfg.get("control_hz")
        or not schedule.get("request_stride")
        or schedule.get("image_on_every_capture") is not True
        or combine != "play_steps"
        or not all(isinstance(n, (int, float)) and n >= 0 for n in numbers)
    ):
        raise DexterError("Expected a v106 step model")
    return cfg


def _jpeg(frame: bytes, width: int, height: int, quality: int = 90) -> bytes:
    """A BGRA portal frame OR an RGB capture -> JPEG q90 (DeskDive encode();
    RGBA is flattened so alpha never shifts the JPEG)."""
    from PIL import Image

    if len(frame) == width * height * 4:  # BGRA (portal stream)
        image = Image.frombytes("RGBA", (width, height), frame)
        b, g, r, _a = image.split()
        rgb = Image.merge("RGB", (r, g, b))
    else:  # RGB (screenshot fallback layer)
        rgb = Image.frombytes("RGB", (width, height), frame)
    out = io.BytesIO()
    rgb.save(out, format="JPEG", quality=quality)
    return out.getvalue()


# --------------------------------------------------------------- drive ----

class Pointer:
    """DeskDive motor/dexter Pointer: play thresholds + scroll accumulator."""

    def __init__(self, play: dict) -> None:
        self.button_threshold = float(play.get("button_threshold", 0.5))
        self.scroll_threshold = float(play.get("scroll_threshold", 0.5))
        self.scroll_gain = float(play.get("scroll_gain", 1.0))
        self.cursor_deadzone = float(play.get("cursor_deadzone", 0.0))
        self.held: tuple[float, float] | None = None
        self.scroll = 0.0

    def burst(self, actions: dict) -> list[dict]:
        """4 rows -> timed pointer states (DeskDive Pointer::burst)."""
        rows = actions.get("rows")
        first = actions.get("first_frame_id", 0)
        read = actions.get("read_frame_id", 0)
        inference = actions.get("inference_ms", 0.0)
        if (
            not isinstance(rows, list) or len(rows) != 4
            or not isinstance(first, int) or not isinstance(read, int)
            or first <= read
            or not isinstance(inference, (int, float)) or inference < 0
        ):
            raise DexterError("Invalid VLA action timing")
        states = []
        for i, row in enumerate(rows):
            if len(row) != 5:
                raise DexterError("Invalid VLA pointer state")
            x, y, left, right, s = row
            point = (float(x), float(y))
            if not all(
                isinstance(v, (int, float)) for v in (left, right, s)
            ):
                raise DexterError("Invalid VLA pointer state")
            if self.held is not None and (
                (point[0] - self.held[0]) ** 2 + (point[1] - self.held[1]) ** 2
            ) ** 0.5 < self.cursor_deadzone:
                point = self.held
            self.held = point
            if abs(s) >= self.scroll_threshold:
                self.scroll += s * self.scroll_gain
            ticks = int(self.scroll)
            self.scroll -= ticks
            # DeskDive: row i plays (first - read + i) ticks after the
            # observation; at control_hz this is the inter-row pacing.
            offset = (first - read + i)
            states.append({
                "offset": offset,
                "x": point[0],
                "y": point[1],
                "left": float(left) > self.button_threshold,
                "right": float(right) > self.button_threshold,
                "scroll": ticks,
                "inference_ms": float(inference),
            })
        return states


#: warm socket cache (DeskDive Dexter.warm): one worker URL -> one kept-open
#: socket with its negotiated config + view, reused while the view matches.
_WARM: dict[str, tuple[Socket, dict, dict]] = {}
_WARM_LOCK = threading.Lock()


def drop_warm(url: str) -> None:
    with _WARM_LOCK:
        warm = _WARM.pop(url, None)
    if warm:
        warm[0].close()


class DexterHands:
    """One instruction driven to completion on the live screen.

    frame_source() -> (width, height, BGRA bytes, view rect) supplies the
    pictures (the shared portal backend, or a WaylandScreen fallback);
    apply(state, hz) executes one timed pointer state through the hands.
    """

    def __init__(self, url: str, *, max_seconds: float = 30.0,
                 max_actions: int = 60, key: str = "") -> None:
        self.url = str(url or "").strip()
        self.max_seconds = float(max_seconds)
        self.max_actions = int(max_actions)
        self.key = str(key or "").strip()  # v10: remote/hosted server auth

    # ---- session management (DeskDive acquire/open) ----

    def _acquire(self, view: dict, jpeg: bytes, sid: str) -> tuple[Socket, dict]:
        with _WARM_LOCK:
            warm = _WARM.pop(self.url, None)
        if warm is not None:
            socket, config, warm_view = warm
            if warm_view == view:
                try:
                    self._begin_session(socket, sid)
                    return socket, config
                except DexterError as exc:
                    # transport-class errors reopen; protocol errors bubble
                    if "connection lost" not in str(exc) and "Cannot send" not in str(exc):
                        socket.close()
                        raise
                    socket.close()
            else:
                socket.close()
        return self._open(view, jpeg, sid)

    def _open(self, view: dict, jpeg: bytes, sid: str) -> tuple[Socket, dict]:
        socket = _dial(self.url, key=self.key)
        try:
            socket.send({
                "type": "config",
                "protocol_version": VERSION,
                "platform": "linux",
                "package_version": PACKAGE_VERSION,
                "features": [],
            })
            config = _validated_config(socket.receive())
            socket.send({"type": "view", "display": view, "wanted": view})
            reply = socket.receive()
            if reply.get("type") != "view_set" or reply.get("capture") != view:
                raise DexterError("VLA capture does not match observation")
            socket.send({"type": "warmup", "frame": jpeg})
            if socket.receive().get("type") != "warmup_done":
                raise DexterError("Expected warmup_done")
            self._begin_session(socket, sid)
            return socket, config
        except Exception:
            socket.close()
            raise

    @staticmethod
    def _begin_session(socket: Socket, sid: str) -> None:
        socket.send({"type": "session_begin", "session_id": sid})
        reply = socket.receive()
        if reply.get("type") != "session_ready" or reply.get("session_id") != sid:
            raise DexterError("Expected matching session_ready")

    @staticmethod
    def _end_session(socket: Socket, sid: str, quick: bool) -> None:
        try:
            socket.send({"type": "session_end", "session_id": sid})
            deadline = time.monotonic() + (0.1 if quick else 5.0)
            while time.monotonic() < deadline:
                reply = socket.receive(timeout=max(0.05, deadline - time.monotonic()))
                if reply.get("type") == "session_ended":
                    if reply.get("session_id") == sid:
                        return
                    raise DexterError("Expected matching session_ended")
                # obs_ack / late actions: drain until the ended reply
        except DexterError:
            if quick:
                return  # a failed step must not wait on inference

    # ---- the drive loop (DeskDive play()) ----

    def drive(self, instruction: str, frame_source, apply,
              should_stop=None, release_target: int | None = None,
              release_button: str = "left") -> dict:
        """Run one instruction to completion. Returns a status dict.

        release_target (DeskDive's `required`): stop once the applied
        trajectory released the button this many times — a "Click X" ends
        after ONE full down-up pair, not after every burst the worker emits.
        """
        instruction = str(instruction or "").strip()
        if not instruction:
            raise DexterError("empty Dexter instruction")
        sid = "dexiwa-" + uuid.uuid4().hex[:12]
        started = time.monotonic()
        width, height, frame, view = frame_source()
        if not width or not height or not frame:
            raise DexterError("no screen frame to show Dexter")
        jpeg = _jpeg(frame, width, height)
        socket, config = self._acquire(view, jpeg, sid)
        play = config.get("play") or {}
        hz = int(config.get("control_hz") or 30) or 30
        stride = int((config.get("image_schedule") or {}).get("request_stride") or 1) or 1
        pointer = Pointer(play)
        keep_warm = True
        result = {"ok": True, "status": "running", "actions": 0,
                  "inference_ms": 0.0, "w": width, "h": height}
        finished = False
        releases = 0
        prev_down = False
        try:
            socket.send({
                "type": "instruction",
                "session_id": sid,
                "frame_id": 0,
                "text": instruction,
            })
            frame_id = 0
            next_request = 0
            bursts = 0
            last_state = None
            while not finished:
                if should_stop is not None and should_stop():
                    result["status"] = "stopped"
                    result["ok"] = False
                    result["error"] = "stopped by the user"
                    keep_warm = False
                    break
                if time.monotonic() - started > self.max_seconds:
                    result["status"] = "timeout"
                    result["ok"] = False
                    result["error"] = (
                        f"Dexter drive exceeded {self.max_seconds:.0f}s"
                    )
                    break
                if bursts >= self.max_actions:
                    result["status"] = "max_actions"
                    result["ok"] = False
                    result["error"] = (
                        f"Dexter exceeded {self.max_actions} action bursts"
                    )
                    break
                # one observation: newest frame, own pointer state
                if frame_id > 0:
                    try:
                        width, height, frame, _view2 = frame_source()
                        if (width, height) != (result["w"], result["h"]):
                            # view changed mid-session: Dexter forbids it
                            result["status"] = "view_changed"
                            result["ok"] = False
                            result["error"] = "the screen size changed mid-drive"
                            keep_warm = False
                            break
                        jpeg = _jpeg(frame, width, height)
                    except Exception as exc:
                        raise DexterError(f"frame source failed: {exc}") from exc
                request = frame_id >= next_request
                if request:
                    next_request = frame_id + stride
                obs_state = _obs_state(last_state)
                t = time.monotonic() - started
                socket.send({
                    "type": "obs",
                    "session_id": sid,
                    "frame_id": frame_id,
                    "observation_id": frame_id,
                    "t": t,
                    "state": obs_state,
                    "request": request,
                    "frame": jpeg,
                })
                frame_id += 1
                # every capture is acked; requests also answer with actions
                while not finished:
                    reply = socket.receive(timeout=max(5.0, 120.0 / hz))
                    kind = reply.get("type")
                    if kind == "obs_ack":
                        if not request:
                            break
                        continue
                    if kind != "actions":
                        raise DexterError(f"Unexpected v106 reply: {kind}")
                    bursts += 1
                    result["actions"] = bursts
                    result["inference_ms"] = reply.get("inference_ms", 0.0)
                    status = reply.get("step_status")
                    states = pointer.burst(reply)
                    for state in states:
                        if should_stop is not None and should_stop():
                            result["status"] = "stopped"
                            result["ok"] = False
                            result["error"] = "stopped by the user"
                            keep_warm = False
                            finished = True
                            break
                        apply(state, hz)
                        last_state = state
                        down = bool(state.get(release_button))
                        if prev_down and not down:
                            releases += 1
                        prev_down = down
                    if finished:
                        break
                    if release_target is not None and releases >= release_target:
                        # DeskDive: `required.is_some_and(|(_, count)|
                        # releases == count)` — the click landed; stop.
                        result["status"] = "completed"
                        finished = True
                        break
                    if status == "impossible":
                        result["status"] = "target_not_found"
                        result["ok"] = False
                        result["error"] = "Dexter says the target is not on screen"
                        break
                    if status == "complete":
                        result["status"] = "completed"
                        finished = True
                        break
                    break  # one actions reply per request
                # keep the observation cadence near control_hz
                time.sleep(max(0.0, 1.0 / hz - 0.004))
        except Exception as exc:
            if isinstance(exc, DexterError):
                if "connection lost" in str(exc):
                    keep_warm = False
                raise
            raise DexterError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            self._end_session(socket, sid, quick=not result.get("ok", True))
            with _WARM_LOCK:
                if keep_warm and self.url not in _WARM:
                    _WARM[self.url] = (socket, config, view)
                elif not keep_warm:
                    _WARM.pop(self.url, None)
                    socket.close()
        return result


def _obs_state(last_state: dict | None) -> list:
    """The normalized own-pointer state [x, y, left, right, scroll]."""
    if not last_state:
        return [0.5, 0.5, 0.0, 0.0, 0.0]
    return [
        float(last_state.get("x", 0.5)),
        float(last_state.get("y", 0.5)),
        1.0 if last_state.get("left") else 0.0,
        1.0 if last_state.get("right") else 0.0,
        float(int(last_state.get("scroll", 0))),
    ]


def dexter_available(url: str, key: str = "") -> bool:
    """True when the v106 worker answers a config handshake. Cheap probe."""
    try:
        socket = _dial(url, open_timeout=1.5, key=key)
    except DexterError:
        return False
    try:
        socket.send({
            "type": "config",
            "protocol_version": VERSION,
            "platform": "linux",
            "package_version": PACKAGE_VERSION,
            "features": [],
        })
        _validated_config(socket.receive(timeout=3.0))
        return True
    except Exception:
        return False
    finally:
        socket.close()
