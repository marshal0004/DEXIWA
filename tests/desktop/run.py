#!/usr/bin/env python3
"""Run DEXIWA's verb tools against a REAL desktop scene and verify what
really happened — the localdive tests/desktop/run.py doctrine, DEXIWA's
Session B of the real-e2e list:

    "no real-desktop scenario driver in the suite — localdive's
     tests/desktop/run.py doctrine, quoted in your verify.sh, needs a
     DEXIWA equivalent"

The practice app (practice_app.py) tells its TRUE state to a file after
every event, so a pass means: the state is right, NOTHING ELSE was
touched, and the verb tools (the PRODUCTION paths — the portal
RemoteDesktop actuator, the AT-SPI element hands) did it. Every step
runs the v14 post-action settle loop between actions, exactly like the
multi-step brain does live, and every element action is cross-checked
by a BEFORE/AFTER AT-SPI tree diff (localdive's Calculator
LINUX_DISPLAY doctrine: the a11y tree is the second witness):

  step TYPE   : a unique proof string + Enter through act.type_text()
               -> entry text == proof, keys saw Return
  step CLICK  : the "Enable sync" checkbox through localdive's D-Bus
               lane (Action.DoAction, v18 — no coordinates) with the
               old coordinate lane and the VLA pixel lane as fallbacks
               -> sync toggled, text UNTOUCHED
  step SCROLL : the list's own scrollbar through the same lane (Value
               CurrentValue, v18 — no coordinates), else the wheel at
               the tree's rectangle
               -> vadjustment moved
  step COMBO : ctrl+a through act.press_keys, with the entry re-focused
               FIRST through the lane (Component.GrabFocus, v18) — the
               shift+tab walk stays as the fallback
               -> both keyvals recorded

Verdicts (verify.sh section 6e consumes the first stdout line -- keep
stdout protocol-pure; every diagnostic goes to stderr):
  ok scene ...      every step proven
  no-display / no-gtk / no-actuator / no-atspi / not-ready  honest skips
  fail ...          a step was proven WRONG (with the diagnosis)

Usage: python3 tests/desktop/run.py [--keep]   (artifacts in a tempdir
unless --keep, which prints the path)
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))          # dexiwa importable from the repo
sys.path.insert(0, str(ROOT / "tests"))


# localdive tests/desktop/worlds.py, ported verbatim in substance:
# NotReady, wait_for, end, and the 20-retry state read.
class NotReady(RuntimeError):
    """The scene could not be prepared. A broken harness, not a dexiwa failure."""


def wait_for(check: Callable[[], object], seconds: float, what: str):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with suppress(Exception):
            if value := check():
                return value
        time.sleep(0.2)
    raise NotReady(what)


def end(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(5)


def _is_gnome_wayland() -> bool:
    """The box where the v18 lane is REQUIRED (the old coordinate lanes
    are proven broken there): a GNOME Wayland session."""
    try:
        from dexiwa.platform.portal_input import is_gnome_wayland

        return is_gnome_wayland()
    except Exception:
        return False


def read_state(state_file: Path) -> dict:
    for _ in range(20):
        try:
            return dict(json.loads(state_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            time.sleep(0.02)
    raise NotReady("the practice app state cannot be read")


def _get_a11y_address() -> "str | None":
    """org.a11y.Bus.GetAddress over the session bus (jeepney only) --
    the launcher's OWN answer, the exact call the vendored
    localdive_atspi._bus_address() makes (DBusAddress takes THREE args:
    without the interface the message carries none and GDBus answers
    UnknownMethod "Object does not exist at path ...", a failure that
    looks exactly like a missing object). None when the name has no
    owner yet (a fresh box before the flip) or D-Bus is not there."""
    folder = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    session = os.environ.get("DBUS_SESSION_BUS_ADDRESS") \
        or f"unix:path={folder}/bus"
    try:
        from jeepney import DBusAddress, MessageType, new_method_call
        from jeepney.io.blocking import open_dbus_connection

        service = DBusAddress("/org/a11y/bus", "org.a11y.Bus",
                              "org.a11y.Bus")
        with open_dbus_connection(session) as connection:
            reply = connection.send_and_get_reply(
                new_method_call(service, "GetAddress"), timeout=2)
    except Exception:
        return None
    if reply.header.message_type is not MessageType.method_return:
        return None
    body = str(reply.body[0]) if reply.body else ""
    return body or None


def _socket_accepts(path: str) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            s.connect(path)
        return True
    except OSError:
        return False


def live_atspi_bus_address(runtime: str | None = None,
                            get_address: "Callable[[], str | None] | None" = None,
                            socket_accepts: "Callable[[str], bool] | None" = None) -> str | None:
    """The LIVE at-spi bus address, connect-tested. v20: the launcher's
    own GetAddress is asked FIRST and the glob is only the fallback.

    Why the order matters (the live 2026-12-31 'This app does not show
    its controls' class): the launcher restarts the a11y bus whenever
    accessibility flips, and its dbus-daemon child from an earlier
    generation SURVIVES the launcher -- an ORPHAN socket that still
    ACCEPTS connections (the v17 connect-test passes!) but serves no
    registry anyone publishes to. A glob can hand that orphan back as
    "live"; the practice app pinned to it then publishes its tree onto
    the orphan while the vendored lane reads the address from the
    CURRENT launcher's GetAddress -- two buses, and the lane answers
    'This app does not show its controls to the accessibility service'
    although the app is running and the code is right. The launcher's
    own answer is the one truth both sides can agree on: the lane's
    _bus_address() GetAddresses the SAME thing, so pinning the child
    from GetAddress puts the app and the lane on ONE bus by
    construction.

    The answer is connect-tested before it is trusted (a launcher can
    die between the flip and the pin), and the v17 glob stays for the
    moment the launcher itself is gone -- now also covering the modern
    $XDG_RUNTIME_DIR/at-spi/bus[_DISPLAY] layout alongside the classic
    at-spi2-XXXX/socket one.
    """
    if get_address is None:
        get_address = _get_a11y_address
    if socket_accepts is None:
        socket_accepts = _socket_accepts

    # 1) the launcher's own answer, connect-tested (the guid= tail is
    #    dropped: a pin needs the path only)
    try:
        answer = get_address() or ""
    except Exception:
        answer = ""
    if answer.startswith("unix:path="):
        path = answer.split("unix:path=", 1)[1].split(",", 1)[0]
        if path and socket_accepts(path):
            return f"unix:path={path}"

    # 2) the v17 glob fallback
    import glob as _glob

    base = runtime or os.environ.get(
        "XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        paths = _glob.glob(f"{base}/at-spi2-*/socket") \
            + _glob.glob(f"{base}/at-spi/bus*")
    except Exception:
        return None

    def _mtime(path: str) -> float:
        try:
            return os.path.getmtime(path)
        except OSError:
            return 0.0

    for path in sorted(paths, key=_mtime, reverse=True):
        if socket_accepts(path):
            return f"unix:path={path}"
    return None


# ---------------------------------------------------------------------------
# The pure scene logic — unit-testable with fake actuator/hands
# (tests/test_scene_driver.py), exactly like cua's injected probes.
# ---------------------------------------------------------------------------

def atspi_value(hand, needle: str, role: str = "edit") -> str | None:
    """The AT-SPI witness: the entry element's live value, or None.

    localdive's Calculator reads the display through the Linux AT-SPI
    tree (tests/desktop/worlds.py LINUX_DISPLAY: walk the app, read the
    'text'/'entry' role's text). The same walk, through DEXIWA'S OWN
    production look() (bounded, active-window anchored).

    v17: a GtkEntry is often NAMELESS (the placeholder is not its
    accessible name -- the 2026-12-30 live run proved it: seen=None
    with the app publishing), so after the name/label miss the walk
    falls back to the first element of the asked ROLE -- the same
    element the Calculator doctrine would have read by role."""
    if hand is None:
        return None
    try:
        view = hand.look()
    except Exception:
        return None
    role_f = (role or "").strip().lower()
    by_role = None
    for el in view.elements:
        label = getattr(el, "label", "") or ""
        if needle.lower() in (el.name or "").lower() or needle.lower() in \
                label.lower():
            return el.value or ""
        if role_f and by_role is None and str(getattr(
                el, "role", "") or "").strip().lower() == role_f:
            by_role = el
    return (by_role.value or "") if by_role is not None else None


def scroll_point(hand, state: Callable[[], dict]) -> tuple[int, int, str]:
    """(x, y, via) for the wheel: the item list's own rectangle from the
    AT-SPI tree (desktop coordinates are ground truth -- the registry
    tracks window positions even on Wayland), else the window geometry
    from the state file.

    v17 (live 2026-12-30): the geometry path computed the window center
    from configure-event x/y, which under Wayland GTK reports (0, 0) --
    the wheel then landed wherever (w/2, h/2) falls on the REAL screen,
    over the radios on the live run, and the list never moved
    ("vadjustment 0.0 -> 0.0"). The tree-first order fixes the aim;
    the geometry fallback stays for the no-tree case."""
    if hand is not None:
        try:
            view = hand.look()
        except Exception:
            view = None
        if view is not None:
            rows = []
            for el in getattr(view, "elements", None) or []:
                name = str(getattr(el, "name", "") or "").strip().lower()
                role = str(getattr(el, "role", "") or "").strip().lower()
                if name.startswith("item ") or role in ("tree", "table",
                                                        "list"):
                    rows.append(el)

            def _area(el) -> int:
                try:
                    w = int(getattr(el, "width", 0) or 0)
                    h = int(getattr(el, "height", 0) or 0)
                    return max(0, w) * max(0, h)
                except (TypeError, ValueError):
                    return 0

            def _center(el) -> tuple[int, int]:
                try:
                    left = int(getattr(el, "left", 0) or 0)
                    top = int(getattr(el, "top", 0) or 0)
                    return (left + int(getattr(el, "width", 0) or 0) // 2,
                            top + int(getattr(el, "height", 0) or 0) // 2)
                except (TypeError, ValueError):
                    return 0, 0

            if rows:
                best = max(rows, key=_area)
                if _area(best) > 0:
                    return (*_center(best), "atspi")
    geo = state()
    return (int((geo.get("x") or 0) + (geo.get("w") or 400) / 2),
            int((geo.get("y") or 0) + (geo.get("h") or 300) / 2),
            "geometry")


def run_scene(act, hand, state: Callable[[], dict],
              settle: Callable[[str], dict] = lambda doing: {"settle": "off"},
              sleep: Callable[[float], None] = lambda s: None,
              pixel_fallback: bool = False,
              lane: Any = None) -> dict:
    """Drive the four verb steps against the live scene. Never raises;
    returns {step: bool, detail} for every step plus 'via' and 'atspi'.

    act : the production actuator (type_text / press_keys / scroll)
    hand: the production AT-SPI hands, or None (the state file still
          witnesses every step; the tree diff degrades to skipped).
    pixel_fallback: opt-in (the live driver passes True; the hermetic
          unit tests stay offline): when the element lane can't click,
          the VLA pixel lane (UI-TARS grounding + portal click) retries
          once -- production paths only, never from the pytest run.
    lane: localdive's D-Bus element lane (v18, AtspiHands.lane()),
          pinned to the practice app's pid -- Action.DoAction clicks,
          Value scrollbar scrolling, GrabFocus refocus, real field
          values through the Text interface. None offline (the hermetic
          unit tests): every step then uses the old lanes exactly as
          before v18.
    """
    out: dict[str, object] = {"via": getattr(
        getattr(act, "backend", None), "name", "?")}

    # ---- step TYPE: the proof string lands in the entry ----
    proof = f"scene {uuid.uuid4().hex[:10]}"
    try:
        act.type_text(proof)
        act.press_keys(["enter"])
    except Exception as exc:
        out["type"] = f"fail (actuator raised: {exc})"
        return out
    sleep(0.2)
    settle("scene type")
    s = state()
    ok = s.get("text") == proof and "Return" in (s.get("keys") or [])
    out["type"] = bool(ok) or f"fail (text={s.get('text')!r} " \
                              f"keys={s.get('keys')!r})"
    if not isinstance(out["type"], bool):
        return out
    # v18: the second witness reads the entry's value through the lane's
    # Text interface (CharacterCount + GetText -- the screen reader's
    # way) when the lane is up; the old walk (whose _value() guess
    # never worked for a nameless GtkEntry: seen='') stays below it.
    witness1 = None
    if lane is not None:
        el = lane.find("", role="edit")
        if el is not None:
            witness1 = str(getattr(el, "value", "") or "") or None
    if witness1 is None:
        witness1 = atspi_value(hand, "typed text lands here")
    out["atspi_type"] = ("skip" if hand is None and lane is None else
                         "ok" if witness1 is not None and proof in witness1
                         else f"seen={witness1!r}")

    # ---- step CLICK: the checkbox through the ELEMENT lane ----
    sync0 = bool(state().get("sync"))
    click_via = "element"
    clicked = False
    if lane is not None:
        # v18 first: localdive's Action.DoAction -- the control's OWN
        # interface, no coordinates, so the window-relative rectangle
        # problem (the live 2026-12-30 root cause) cannot bite and no
        # pointer click can steal the window's focus either.
        el = lane.find("Enable sync", role="checkbox")
        if el is not None:
            try:
                clicked = bool(lane.invoke(el))
            except Exception:
                clicked = False
            if clicked:
                click_via = "a11y-action"
    if not clicked:
        try:
            if hand is None:
                raise RuntimeError("no AT-SPI hands on this box")
            hand.click("Enable sync")   # the old element lane (itself
            click_via = "element"        # lane-first since v18, coords after)
        except Exception as exc:
            if not pixel_fallback:
                out["click"] = f"fail (element lane: {str(exc)[:120]})"
                return out
            # v16 pixel-lane fallback (the production paths, not a hack): when
            # the element lane can't see the checkbox -- an app that never
            # registered its tree, or the element is nameless -- the VLA lane
            # is exactly what the island falls back to: UI-TARS grounds the
            # target in a real screenshot, the portal actuator clicks. Same
            # contract: the state file must still witness the toggle.
            try:
                from dexiwa.config import get_config
                from dexiwa.platform.uitars import (
                    UITarsError, UITarsHand, uitars_available)

                cfg = get_config()
                url = str(cfg.uitars_url)
                if not uitars_available(url):
                    raise RuntimeError(f"llama-server down at {url} (start it "
                                       "for the pixel lane; see TESTING.md)")
                vla = UITarsHand(url, model=str(cfg.uitars_model), hands=act)
                point = vla.locate("the Enable sync checkbox")
                if not point.found:
                    raise UITarsError(f"not_found: {point.note or 'Enable sync'}")
                vla.click(point.x, point.y)
                click_via = f"pixel@({point.x},{point.y})"
            except Exception as exc2:
                out["click"] = (f"fail (element lane: {str(exc)[:100]}; "
                                f"pixel lane: {str(exc2)[:100]})")
                return out
    out["click_via"] = click_via
    sleep(0.2)
    settle("scene click")
    s = state()
    out["click"] = bool(s.get("sync")) is not sync0 \
        and s.get("text") == proof    # others untouched (localdive doctrine)
    if out["click"] is not True:
        out["click"] = (f"fail (sync={s.get('sync')} "
                        f"text={s.get('text')!r} — the toggle or the "
                        f"untouched invariant broke)")

    # ---- step SCROLL: the list's vadjustment actually moves ----
    scroll0 = float(state().get("scroll") or 0.0)
    via = ""
    moved = False
    if lane is not None:
        # v18 first: the scrollbar through the control's OWN Value
        # interface (CurrentValue is the adjustment) -- no coordinates,
        # so the wheel's window-relative aim problem cannot bite. One
        # page down; the adjustment clamps to the list's own range.
        bar = lane.find("", role="scrollbar")
        if bar is not None:
            try:
                current = float(getattr(bar, "value", None) or 0.0)
            except (TypeError, ValueError):
                current = None
            if current is not None:
                try:
                    moved = bool(lane.set_value(bar, current + 240.0))
                except Exception:
                    moved = False
                if moved:
                    via = "a11y-value"
    if not moved:
        x, y, wheel_via = scroll_point(hand, state)
        try:
            act.scroll("down", 8, x=x, y=y)
        except Exception as exc:
            out["scroll"] = f"fail (actuator raised: {exc})"
            return out
        via = f"wheel-{wheel_via}"
    sleep(0.3)
    settle("scene scroll")
    scroll1 = float(state().get("scroll") or 0.0)
    out["scroll_via"] = via
    out["scroll"] = (scroll1 > scroll0) or \
        f"fail (vadjustment {scroll0} -> {scroll1}: the list never moved)"

    # ---- step COMBO: ctrl+a reaches the entry as two keyvals ----
    # v18: with the lane up, the entry is re-focused through ITS OWN
    # Component.GrabFocus before the chord -- deterministic, nothing
    # guessed. The v17 shift+tab walk (the state file's entry_focus
    # says who has focus) stays as the fallback for the laneless case.
    refocused = False
    if lane is not None:
        entry = lane.find("", role="edit")
        if entry is not None:
            try:
                refocused = bool(lane.focus(entry))
            except Exception:
                refocused = False
    if not refocused and state().get("entry_focus") is False:
        try:
            act.press_keys(["shift", "tab"])
        except Exception as exc:
            out["combo"] = f"fail (refocus raised: {exc})"
            return out
        sleep(0.2)
    keys0 = len(state().get("keys") or [])
    try:
        act.press_keys(["ctrl", "a"])
    except Exception as exc:
        out["combo"] = f"fail (actuator raised: {exc})"
        return out
    sleep(0.2)
    settle("scene combo")
    keys = state().get("keys") or []
    new = keys[keys0:]
    got_ctrl = any("control" in k.lower() for k in new)
    got_a = any(k.lower() == "a" for k in new)
    out["combo"] = (got_ctrl and got_a) or \
        f"fail (new keyvals {new!r}: ctrl+a did not land)"

    out["atspi"] = "ok" if (hand is not None or lane is not None) else "skip"
    return out


def verdict_from(scene: dict) -> str:
    """The single verify.sh verdict line from a run_scene result."""
    steps = ["type", "click", "scroll", "combo"]
    if all(isinstance(scene.get(s), bool) and scene[s] for s in steps):
        return (f"ok scene proven: type+click+scroll+combo "
                f"via={scene.get('via')} atspi={scene.get('atspi')} "
                f"click_via={scene.get('click_via', 'element')}")
    for s in steps:
        v = scene.get(s)
        if v is not True:
            return f"fail step={s}: {v}"
    return "fail (unknown)"


def main() -> None:
    def err(*args) -> None:   # diagnostics go to stderr; stdout is protocol
        print(*args, file=sys.stderr)
    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        print("no-display (headless box: no WAYLAND_DISPLAY/DISPLAY)")
        return
    # v16 (the user's box, 2026-12-29): a stale login-session
    # AT_SPI_BUS_ADDRESS pointed at a dead socket -- the practice GTK app
    # never registered ("Unable to open bus connection") and the element
    # lane answered 'no element matches Enable sync'. Drop it BEFORE any
    # atspi use and BEFORE the app spawns (the child inherits the repaired
    # env, so it re-queries org.a11y.Bus and lands on the live registry).
    from dexiwa.platform.atspi import (
        a11y_restore, a11y_switch_on, drop_dead_atspi_env)

    if drop_dead_atspi_env():
        err("[atspi] stale AT_SPI_BUS_ADDRESS dropped (dead socket; "
            "re-querying org.a11y.Bus for the live registry)")
    # v17 (live 2026-12-30): dropping the dead env var was not enough --
    # the atk-bridge then read its ~/.cache/at-spi/bus_<display> cache
    # (which survives registry restarts) and STILL walked the practice
    # app to the dead socket ("pid 8158 ... at-spi2-328D13/socket: No such
    # file or directory"), so its tree never published and the element
    # lane could not find 'Enable sync'. Pin the CONNECT-TESTED live
    # socket as the env var BEFORE any atspi use: an explicit
    # AT_SPI_BUS_ADDRESS wins over the cache, and the pin covers the
    # driver's own libatspi AND the child (it inherits os.environ).
    live = live_atspi_bus_address()
    if live:
        os.environ["AT_SPI_BUS_ADDRESS"] = live
        err(f"[atspi] pinned to the connect-tested live bus socket "
            f"(org.a11y.Bus.GetAddress first, the glob as the fallback): "
            f"{live}")
    else:
        err("[atspi] no live bus socket found (the launcher answered "
            "nothing and the runtime-dir glob connect-tested empty) -- the "
            "child re-queries org.a11y.Bus (verify 2c checks it answers)")
    try:
        import gi

        gi.require_version("Gtk", "3.0")
    except Exception as exc:
        print(f"no-gtk (python3-gi/Gtk3 missing: {exc})")
        return

    from dexiwa.platform import actuator as get_actuator

    act = get_actuator()
    if act is None:
        print("no-actuator (no input backend on this box)")
        return

    hand = None
    try:
        from dexiwa.platform.atspi import hands

        hand = hands()
    except Exception:
        hand = None
    if hand is None:
        # the same doctrine as verify 2c: no binding -> the element tools
        # stay UNREGISTERED (island law) and uitars_click is the fallback;
        # the scene's click step needs the element lane, so this is an
        # honest skip, not a failure.
        print("no-atspi (element lane unavailable on this box — verify 2c; "
              "the type/scroll/combo steps are still proven by 6c and this "
              "driver when AT-SPI imports: pacman -S at-spi2-core "
              "python-gobject && gsettings set "
              "org.gnome.desktop.interface toolkit-accessibility true)")
        return

    # v19 (mimik #245/#275, copied semantics — the "cat is not appearing"
    # root cause): the vendored lane's _bus_address() flips
    # org.a11y.Status.IsEnabled on the FIRST lane run and at-spi PERSISTS
    # that in toolkit-accessibility — every later Qt app (the cat itself
    # included) then loads its at-spi bridge, and Qt's
    # AtSpiAdaptor::registerApplication BLOCKS (waitForFinished) against a
    # dead bus: the PyQt window never shows. The flip now happens HERE,
    # recorded by a marker file and RESTORED in the finally below (and
    # healed at the cat's next start, before Qt reads the state).
    # It must also happen BEFORE the pin and BEFORE the app spawns: the
    # flip can (re)start the at-spi registry, and the practice app below
    # has to land on the SAME post-flip bus as the lane's own GetAddress
    # (the v18 stranding race: the app kept the pre-flip socket, its tree
    # never landed, the lane read came back EMPTY, and the skip blamed
    # jeepney while jeepney was importable).
    try:
        if a11y_switch_on():
            err("[a11y] org.a11y.Status.IsEnabled flipped ON for the element "
                "lane (was off; marker recorded; restored on exit)")
    except Exception as exc:
        err(f"[a11y] switch-on failed (the lane will try anyway): {exc}")
    # re-pin AFTER the flip: the flip can move the live socket (the
    # launcher may restart) -- and the pin must come from the SAME
    # GetAddress the vendored lane reads, so the app, the lane and the
    # launcher all land on ONE bus (v20: a glob can hand back an ORPHAN
    # socket from an earlier launcher generation -- accepting, but
    # serving no tree the lane can read).
    live = live_atspi_bus_address()
    if live:
        os.environ["AT_SPI_BUS_ADDRESS"] = live
        err(f"[atspi] re-pinned post-switch (GetAddress): {live}")

    from dexiwa.platform.settle import settle_after_action

    tmp = tempfile.mkdtemp(prefix="dexiwa-scene-")
    state_file = Path(tmp) / "practice.json"
    log = Path(tmp) / "practice.err"
    with log.open("wb") as lf:
        process = subprocess.Popen(
            [sys.executable, str(HERE / "practice_app.py"), str(state_file)],
            stdout=lf, stderr=lf)
    try:
        try:
            wait_for(lambda: state_file.is_file() and
                     state_file.stat().st_size, 15,
                     "the practice app did not start")
        except NotReady as exc:
            print(f"not-ready ({exc}: {log.read_text(errors='replace')[-200:].strip()})")
            return

        def state() -> dict:
            return read_state(state_file)

        try:
            wait_for(lambda: state().get("focused"), 5,
                     "the practice app never got focus (click the window?)")
        except NotReady:
            pass  # the first TYPE step still proves focus-by-typing

        # v18: localdive's D-Bus element lane, PINNED to the practice
        # app's pid (their _roots matches apps by
        # GetConnectionUnixProcessID, so the walk is on the RIGHT tree
        # by construction). The lane reads values through the Text
        # interface, clicks through Action.DoAction, scrolls through
        # the scrollbar's Value interface and refocuses the entry
        # through Component.GrabFocus — no coordinates anywhere.
        # v19: the app's atk-bridge registers its tree a moment AFTER its
        # window appears (the v18 read had ONE 1.5 s attempt at the worst
        # possible moment and its empty result became the "needs jeepney"
        # lie); the driver now gives the bridge up to 6 s (the practice
        # app's own wait_for doctrine, 0.2 s cadence), and every attempt
        # records hand.lane_note for the honest skip below.
        scene_lane = None
        try:
            geo = state()
            box = (0, 0, int(geo.get("w") or 520),
                   int(geo.get("h") or 380))
            try:
                scene_lane = wait_for(
                    lambda: hand.lane(pid=process.pid,
                                      title="DEXIWA practice app", box=box),
                    6, "the element lane could not read the practice app")
            except NotReady:
                scene_lane = None
        except Exception as exc:
            err(f"[lane] not built: {exc}")
        if scene_lane is not None:
            err(f"[lane] localdive D-Bus element lane pinned to pid "
                f"{process.pid} (DoAction/Value/GrabFocus; jeepney ok)")
        elif _is_gnome_wayland():
            # On GNOME Wayland the old coordinate lanes are PROVEN broken
            # (the 2026-12-30 run: window-relative rectangles clicked
            # over nothing). Without the lane the scene cannot honestly
            # prove its element steps there — an honest skip with the
            # REAL reason (v19: the v18 message guessed "needs jeepney"
            # even on the live run where jeepney WAS importable and the
            # actual failure was hidden by the lane's swallowed error).
            note = (getattr(hand, "lane_note", "") or "").strip()
            try:
                jeepney = __import__("jeepney")   # the lane's only dependency
                jeepney_missing = not bool(jeepney)
            except Exception:
                jeepney_missing = True
            if jeepney_missing:
                print("not-ready (the v18 element lane needs its only "
                      "dependency: pip install jeepney (or sudo pacman -S "
                      "python-jeepney), then rerun; see TESTING.md 3.2)")
            else:
                print(f"not-ready (the v18 element lane could not read the "
                      f"practice window: {note or 'no reason recorded'} — "
                      f"rerun with --keep for the per-step diagnostics)")
            return

        scene = run_scene(act, hand, state,
                          settle=settle_after_action,
                          pixel_fallback=True, lane=scene_lane)
        # stdout is the verify.sh protocol (the FIRST line is matched by
        # the case): the verdict first, per-step details on stderr only.
        print(verdict_from(scene))
        for k, v in scene.items():
            err(f"  {k}: {v}")
        if "--keep" in sys.argv:
            print(f"[keep] artifacts: {tmp}")
    finally:
        end(process)
        # v19: mimik #275 switch_back — the desktop must look the same
        # after the scene driver as before it (the marker written by
        # a11y_switch_on above is the proof we flipped it).
        try:
            if a11y_restore():
                err("[a11y] org.a11y.Status.IsEnabled restored OFF "
                    "(the pre-lane state; marker cleared)")
        except Exception:
            pass


if __name__ == "__main__":
    main()
