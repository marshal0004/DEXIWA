"""The scene driver contract, pinned with fakes (Session B).

localdive's tests/desktop/test_real.py pins the REAL desktop runs; the
logic that decides pass/fail is pinned HERE with fake actuator/hands,
cua's injected-probe doctrine (the same split the whole repo uses):

- verdict_from(): every step true -> one "ok scene proven" line naming
  the via and the atspi witness; any false step -> "fail step=...".
- run_scene() TYPE: text == proof AND Return in keys, or a fail detail.
- run_scene() CLICK: the toggle flipped AND the entry text UNTOUCHED
  (localdive's others-untouched doctrine — a click that also clobbered
  the entry is a fail).
- run_scene() SCROLL: vadjustment strictly increased.
- run_scene() COMBO: ctrl and a both recorded.
- run_scene() COMBO refocus (v17): when the state says the entry LOST
  focus (the click on the checkbox takes it), ONE shift+tab re-aims the
  chord at the entry BEFORE ctrl+a -- never sent when it kept focus.
- scroll_point() (v17): the wheel aims at the LIST's own rectangle from
  the AT-SPI tree; the window-geometry fallback only without one.
- live_atspi_bus_address() (v17): only a socket that ACCEPTS a
  connection is live -- an existing-but-dead file is not good enough.
- live_atspi_bus_address() (v20): the launcher's OWN GetAddress wins
  over any globbed socket -- an orphan from an earlier launcher
  generation still accepts connections but serves no tree the lane can
  read; the glob stays the fallback for a box with no launcher.
- atspi_value(): the second witness reads the live entry value from the
  tree; None without hands (honest skip); a nameless entry is found by
  ROLE (a GtkEntry's placeholder is not its accessible name).
"""

from __future__ import annotations

from tests.desktop.run import (
    atspi_value,
    live_atspi_bus_address,
    run_scene,
    scroll_point,
    verdict_from,
)


class FakeState:
    """The practice app's state file, in memory and mutable per step."""

    def __init__(self):
        self.d = {"focused": True, "text": "", "keys": [], "clicks": [],
                  "sync": False, "size": "medium", "row": None,
                  "scroll": 0.0, "saved": 0, "active": True,
                  "entry_focus": True,
                  "x": 40, "y": 40, "w": 520, "h": 380, "t": 0.0}

    def __call__(self):
        return dict(self.d)


class FakeActuator:
    """Records what the verb tools would inject; lands it in the state."""

    def __init__(self, state: FakeState, break_on: str = ""):
        self.state = state
        self.break_on = break_on
        self.backend = type("B", (), {"name": "portal"})()
        self.acted = []

    def type_text(self, text):
        self.acted.append(("type", text))
        if self.break_on == "type":
            raise RuntimeError("portal refused")
        self.state.d["text"] = text

    # keyvals AS THE REAL GTK APP RECORDS THEM (Gdk.keyval_name):
    # enter -> "Return", ctrl -> "Control_L" (+ the plain letter).
    _REAL_KEYVALS = {"enter": "Return", "ctrl": "Control_L", "control": "Control_L"}

    def press_keys(self, keys):
        self.acted.append(("keys", list(keys)))
        if self.break_on == "keys":
            raise RuntimeError("portal refused")
        got = [self._REAL_KEYVALS.get(str(k), str(k)) for k in keys]
        self.state.d["keys"] = self.state.d["keys"] + got

    def scroll(self, direction, amount=5, x=None, y=None):
        self.acted.append(("scroll", direction, amount, x, y))
        if self.break_on == "scroll":
            raise RuntimeError("portal refused")
        self.state.d["scroll"] = float(self.state.d["scroll"]) + amount * 31.0


class FakeElement:
    def __init__(self, name, value=""):
        self.name = name
        self.label = name
        self.value = value


class FakeTreeElement:
    """An element WITH tree geometry (scroll_point's contract, v17)."""

    def __init__(self, name="", role="", left=0, top=0, width=0,
                 height=0, value=""):
        self.name = name
        self.role = role
        self.left = left
        self.top = top
        self.width = width
        self.height = height
        self.value = value


class FakeView:
    def __init__(self, elements):
        self.elements = elements


class FakeHands:
    """click() toggles the checkbox through the element lane."""

    def __init__(self, state: FakeState, break_on: str = ""):
        self.state = state
        self.break_on = break_on

    def look(self):
        return FakeView([
            FakeElement("DEXIWA practice app"),
            FakeElement("typed text lands here", value=self.state.d["text"]),
            FakeElement("Enable sync"),
        ])

    def click(self, name, role="", nth=1):
        if self.break_on == "click":
            raise RuntimeError(f"NotFound: {name}")
        if "Enable sync" in name:
            self.state.d["sync"] = not self.state.d["sync"]
            return {"ok": True, "x": 100, "y": 100}
        raise RuntimeError(f"NotFound: {name}")


class TestVerdict:
    def test_all_steps_ok(self):
        v = verdict_from({"type": True, "click": True, "scroll": True,
                          "combo": True, "via": "portal", "atspi": "ok"})
        assert v.startswith("ok scene proven")
        assert "via=portal" in v and "atspi=ok" in v

    def test_failed_step_named(self):
        v = verdict_from({"type": True, "click": True, "scroll": True,
                          "combo": "fail (new keyvals [])"})
        assert v.startswith("fail step=combo")

    def test_first_failed_step_wins(self):
        v = verdict_from({"type": "fail (text='')", "click": True})
        assert v.startswith("fail step=type")


class TestRunScene:
    def _drive(self, **kw):
        state = FakeState()
        act = FakeActuator(state, break_on=kw.pop("break_act", ""))
        hand = FakeHands(state, break_on=kw.pop("break_hand", ""))
        scene = run_scene(act, hand, state, **kw)
        return scene, state, act

    def test_happy_path_proves_all_four_verbs(self):
        scene, _, act = self._drive()
        for step in ("type", "click", "scroll", "combo"):
            assert scene[step] is True, (step, scene[step])
        assert len(act.acted) >= 4
        assert verdict_from(scene).startswith("ok scene proven")

    def test_type_step_fails_when_text_lands_wrong(self):
        state = FakeState()
        act = FakeActuator(state)
        act.type_text = lambda t: None           # injection vanishes
        scene = run_scene(act, FakeHands(state), state)
        assert isinstance(scene["type"], str)
        assert verdict_from(scene).startswith("fail step=type")

    def test_click_keeps_entry_text_untouched(self):
        scene, state, _ = self._drive()
        assert scene["click"] is True and state.d["sync"] is True

    def test_click_step_requires_untouched_invariant(self):
        state = FakeState()
        act = FakeActuator(state)

        class ClobberingHands(FakeHands):
            def click(self, name, role="", nth=1):
                self.state.d["sync"] = not self.state.d["sync"]
                self.state.d["text"] = "clobbered"   # broke the invariant
                return {"ok": True}

        scene = run_scene(act, ClobberingHands(state), state)
        assert isinstance(scene["click"], str)
        assert "untouched" in scene["click"]

    def test_scroll_must_move_the_list(self):
        state = FakeState()
        act = FakeActuator(state)
        act.scroll = lambda direction, amount=5, x=None, y=None: None
        scene = run_scene(act, FakeHands(state), state)
        assert verdict_from(scene).startswith("fail step=scroll")

    def test_combo_requires_both_keyvals(self):
        state = FakeState()
        act = FakeActuator(state)
        real = {"enter": "Return", "ctrl": "Control_L", "control": "Control_L"}
        act.press_keys = lambda keys: state.d.__setitem__(
            "keys", state.d["keys"] + [real.get(str(k), str(k).upper()) for k in keys])
        scene = run_scene(act, FakeHands(state), state)
        assert scene["combo"] is True

    def test_actuator_refusal_is_a_fail_not_a_crash(self):
        scene, _, _ = self._drive(break_act="type")
        assert str(scene["type"]).startswith("fail (actuator raised")

    def test_no_hands_click_step_reports_element_lane(self):
        state = FakeState()
        scene = run_scene(FakeActuator(state), None, state)
        # the click step reports the missing element lane and stops there
        assert "element lane" in str(scene["click"])

    # ---- v17: the COMBO refocus contract ----

    def test_combo_refocuses_when_the_entry_lost_focus(self):
        state = FakeState()
        state.d["entry_focus"] = False      # the click took it
        act = FakeActuator(state)
        scene = run_scene(act, FakeHands(state), state)
        chords = [a[1] for a in act.acted if a[0] == "keys"]
        assert ["shift", "tab"] in chords       # the refocus happened
        assert ["ctrl", "a"] in chords          # and the chord followed it
        assert scene["combo"] is True

    def test_combo_keeps_focus_no_refocus_sent(self):
        state = FakeState()                     # entry_focus True
        act = FakeActuator(state)
        run_scene(act, FakeHands(state), state)
        chords = [a[1] for a in act.acted if a[0] == "keys"]
        assert ["shift", "tab"] not in chords   # nothing re-aimed

    def test_combo_refocus_failure_is_a_named_fail(self):
        state = FakeState()
        state.d["entry_focus"] = False

        class RefocusBreaker(FakeActuator):
            # only the shift+tab re-aim may fail; later chords still work
            def press_keys(self, keys):
                if list(keys) == ["shift", "tab"]:
                    raise RuntimeError("portal refused")
                return super().press_keys(keys)

        scene = run_scene(RefocusBreaker(state), FakeHands(state), state)
        assert str(scene["combo"]).startswith("fail (refocus raised")


class TestScrollPoint:
    """v17: the wheel aims at the LIST's own rectangle from the tree."""

    def test_prefers_the_list_rows_from_the_tree(self):
        class Hand:
            def look(self):
                return FakeView([
                    FakeTreeElement(name="typed text lands here", role="edit",
                                    left=100, top=50, width=300, height=30),
                    FakeTreeElement(name="item 03", role="listitem",
                                    left=100, top=200, width=280, height=24),
                    FakeTreeElement(name="item 04", role="listitem",
                                    left=100, top=224, width=280, height=40),
                ])

        x, y, via = scroll_point(Hand(), FakeState())
        assert via == "atspi"
        assert (x, y) == (100 + 140, 224 + 20)   # the widest row's center

    def test_tree_without_rows_falls_back_to_geometry(self):
        class Hand:
            def look(self):
                return FakeView([])

        x, y, via = scroll_point(Hand(), FakeState())
        assert via == "geometry"
        assert (x, y) == (40 + 260, 40 + 190)     # FakeState's window center

    def test_no_hand_falls_back_to_geometry(self):
        x, y, via = scroll_point(None, FakeState())
        assert via == "geometry"
        assert (x, y) == (40 + 260, 40 + 190)

    def test_a_larger_tree_element_wins_over_single_rows(self):
        class Hand:
            def look(self):
                return FakeView([
                    FakeTreeElement(name="item 00", role="listitem",
                                    left=10, top=10, width=20, height=20),
                    FakeTreeElement(name="", role="tree",
                                    left=0, top=200, width=480, height=120),
                ])

        x, y, via = scroll_point(Hand(), FakeState())
        assert via == "atspi"
        assert (x, y) == (240, 260)


class TestLiveAtspiBusAddress:
    """v17: only a socket that ACCEPTS a connection is live (the GLOB
    fallback in isolation -- get_address is injected to None because a
    box with a live launcher would otherwise quite rightly answer
    GetAddress with the REAL bus and beat these tmp_path sockets; that
    new GetAddress-first contract is pinned by the V20 class below)."""

    def test_returns_the_listening_socket(self, tmp_path):
        import socket as _socket

        live = tmp_path / "at-spi2-aa" / "socket"
        live.parent.mkdir(parents=True)
        srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        srv.bind(str(live))
        srv.listen(1)
        try:
            got = live_atspi_bus_address(runtime=str(tmp_path),
                                        get_address=lambda: None)
            assert got == f"unix:path={live}"
        finally:
            srv.close()
            live.unlink(missing_ok=True)

    def test_ignores_dead_files_and_empty_dirs(self, tmp_path):
        dead = tmp_path / "at-spi2-bb" / "socket"
        dead.parent.mkdir(parents=True)
        dead.write_text("not a socket")     # exists, but cannot answer
        (tmp_path / "at-spi2-cc").mkdir()   # a dir with NO socket at all
        try:
            assert live_atspi_bus_address(runtime=str(tmp_path),
                                         get_address=lambda: None) is None
        finally:
            dead.unlink(missing_ok=True)

    def test_prefers_the_listening_socket_over_a_dead_older_one(self, tmp_path):
        import socket as _socket
        import os as _os

        dead = tmp_path / "at-spi2-old" / "socket"
        dead.parent.mkdir(parents=True)
        dead.write_text("")
        live = tmp_path / "at-spi2-new" / "socket"
        live.parent.mkdir(parents=True)
        srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        srv.bind(str(live))
        srv.listen(1)
        # make the dead one the NEWEST by mtime: the ordering must still
        # connect-test every candidate and pick the one that answers
        _os.utime(dead, (_os.path.getmtime(live) + 100,) * 2)
        try:
            got = live_atspi_bus_address(runtime=str(tmp_path),
                                        get_address=lambda: None)
            assert got == f"unix:path={live}"
        finally:
            srv.close()
            live.unlink(missing_ok=True)
            dead.unlink(missing_ok=True)


class TestLiveAtspiBusAddressV20:
    """v20: the launcher's own GetAddress is the pin's source of truth;
    the glob is only the fallback (an ORPHAN socket from an earlier
    launcher generation accepts connections but serves no tree the
    lane can read -- the 2026-12-31 live 'This app does not show its
    controls' class)."""

    def test_the_launchers_answer_wins_over_a_newer_orphan(self, tmp_path):
        import socket as _socket

        # the LIVE socket the launcher named -- older by mtime, but the
        # launcher's answer is the truth
        live = tmp_path / "at-spi2-live" / "socket"
        live.parent.mkdir(parents=True)
        srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        srv.bind(str(live))
        srv.listen(1)
        # the ORPHAN: newer by mtime, also accepting (an earlier
        # generation's dbus-daemon child that survived its launcher)
        orphan = tmp_path / "at-spi2-new" / "socket"
        orphan.parent.mkdir(parents=True)
        orph = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        orph.bind(str(orphan))
        orph.listen(1)
        import os as _os

        _os.utime(orphan, (_os.path.getmtime(live) + 100,) * 2)
        try:
            got = live_atspi_bus_address(
                runtime=str(tmp_path),
                get_address=lambda: f"unix:path={live},guid=deadbeef")
            assert got == f"unix:path={live}"   # guid tail dropped
        finally:
            srv.close()
            live.unlink(missing_ok=True)
            orph.close()
            orphan.unlink(missing_ok=True)

    def test_a_dead_answer_falls_back_to_the_glob(self, tmp_path):
        import socket as _socket

        live = tmp_path / "at-spi2-live" / "socket"
        live.parent.mkdir(parents=True)
        srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        srv.bind(str(live))
        srv.listen(1)
        try:
            # the launcher died between the flip and the pin: its last
            # answer names a socket that no longer accepts
            got = live_atspi_bus_address(
                runtime=str(tmp_path),
                get_address=lambda: "unix:path=/no/such/socket")
            assert got == f"unix:path={live}"
        finally:
            srv.close()
            live.unlink(missing_ok=True)

    def test_no_launcher_answer_keeps_the_v17_glob(self, tmp_path):
        import socket as _socket

        live = tmp_path / "at-spi2-aa" / "socket"
        live.parent.mkdir(parents=True)
        srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        srv.bind(str(live))
        srv.listen(1)
        try:
            assert live_atspi_bus_address(
                runtime=str(tmp_path), get_address=lambda: None) \
                == f"unix:path={live}"
        finally:
            srv.close()
            live.unlink(missing_ok=True)

    def test_the_modern_at_spi_layout_is_globrd_too(self, tmp_path):
        # at-spi2 >= 2.56 pins the socket at $XDG_RUNTIME_DIR/at-spi/bus
        # (or bus_<display> under X11), not at-spi2-XXXX/socket
        import socket as _socket

        bus = tmp_path / "at-spi" / "bus_99"
        bus.parent.mkdir(parents=True)
        srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        srv.bind(str(bus))
        srv.listen(1)
        try:
            assert live_atspi_bus_address(
                runtime=str(tmp_path), get_address=lambda: None) \
                == f"unix:path={bus}"
        finally:
            srv.close()
            bus.unlink(missing_ok=True)

    def test_a_garbage_or_non_unix_answer_is_ignored(self, tmp_path):
        # a tcp: answer or an empty one never becomes a pin
        assert live_atspi_bus_address(runtime=str(tmp_path),
                                      get_address=lambda: "tcp:host=") \
            is None
        assert live_atspi_bus_address(runtime=str(tmp_path),
                                      get_address=lambda: "") is None


class TestAtspiWitness:
    def test_reads_entry_value_from_tree(self):
        state = FakeState()
        state.d["text"] = "scene abc123"
        assert atspi_value(FakeHands(state), "typed text lands here") == \
            "scene abc123"

    def test_none_without_hands(self):
        assert atspi_value(None, "anything") is None

    def test_none_when_element_absent(self):
        class Empty:
            def look(self):
                return FakeView([])

        assert atspi_value(Empty(), "nothing") is None

    def test_a_nameless_entry_is_found_by_role(self):
        class Hand:
            def look(self):
                return FakeView([
                    FakeTreeElement(name="Enable sync", role="checkbox",
                                    left=0, top=0, width=90, height=20),
                    FakeTreeElement(name="", role="edit",
                                    left=0, top=40, width=200, height=24),
                ])

        class State:
            def __call__(self):
                return {}

        assert atspi_value(Hand(), "typed text lands here") == ""


class FakeLaneElement:
    """One element as the vendored localdive reader emits it (v18)."""

    def __init__(self, role, name="", value=""):
        self.role, self.name, self.value = role, name, value


class FakeLane:
    """The localdive D-Bus element lane: DoAction clicks, Value scrollbar
    scrolling, GrabFocus refocus, Text-interface values (v18 contract)."""

    def __init__(self, state, fail=()):
        self.state = state
        self.fail = set(fail)
        self.acts = []

    def find(self, query, role="", nth=1):
        if "Enable sync" in (query or ""):
            if "invoke" in self.fail:
                return None            # the lane never saw the checkbox
            return FakeLaneElement("checkbox", "Enable sync")
        if role in ("edit", "textbox"):
            return FakeLaneElement("textbox", "typed text lands here",
                                   value=self.state.d["text"])
        if role in ("scrollbar", "slider"):
            if "scroll" in self.fail:
                return None            # no scrollbar in the tree
            return FakeLaneElement("slider", "", value="0.0")
        return None

    def invoke(self, el):
        self.acts.append(("invoke", el.name))
        if "invoke" in self.fail:
            return False
        self.state.d["sync"] = not self.state.d["sync"]
        return True

    def set_value(self, el, value):
        self.acts.append(("set_value", value))
        if "set_value" in self.fail:
            return False
        self.state.d["scroll"] = float(value)
        return True

    def focus(self, el):
        self.acts.append(("focus", el.role))
        if "focus" in self.fail:
            return False
        self.state.d["entry_focus"] = True
        return True


class TestRunSceneLane:
    """v18: the four steps prefer the lane's coordinate-free interfaces."""

    def _drive(self, **kw):
        state = FakeState()
        act = FakeActuator(state)
        hand = FakeHands(state)
        lane = kw.pop("lane", FakeLane(state))
        scene = run_scene(act, hand, state, lane=lane, **kw)
        return scene, state, act, lane

    def test_all_four_steps_through_the_lane(self):
        scene, state, _, lane = self._drive()
        for step in ("type", "click", "scroll", "combo"):
            assert scene[step] is True, (step, scene[step])
        assert scene["click_via"] == "a11y-action"
        assert scene["scroll_via"] == "a11y-value"
        assert scene["atspi_type"] == "ok"        # the Text interface read
        assert [a[0] for a in lane.acts] == ["invoke", "set_value", "focus"]
        assert verdict_from(scene).startswith("ok scene proven")

    def test_the_lane_click_does_not_clobber_the_entry(self):
        scene, state, _, _ = self._drive()
        assert scene["click"] is True and state.d["sync"] is True
        assert state.d["text"]                     # untouched by DoAction

    def test_lane_invoke_miss_falls_back_to_the_old_element_lane(self):
        state = FakeState()
        act = FakeActuator(state)
        lane = FakeLane(state, fail=("invoke",))
        scene = run_scene(act, FakeHands(state), state, lane=lane)
        assert scene["click"] is True
        assert scene["click_via"] == "element"     # FakeHands toggled it

    def test_lane_scroll_falls_back_to_the_wheel(self):
        state = FakeState()
        act = FakeActuator(state)
        lane = FakeLane(state, fail=("scroll",))
        scene = run_scene(act, FakeHands(state), state, lane=lane)
        assert scene["scroll"] is True
        assert scene["scroll_via"].startswith("wheel-")
        assert ("scroll", "down", 8, 40 + 260, 40 + 190) in act.acted

    def test_lane_value_failure_falls_back_to_the_wheel(self):
        state = FakeState()
        act = FakeActuator(state)
        lane = FakeLane(state, fail=("set_value",))
        scene = run_scene(act, FakeHands(state), state, lane=lane)
        assert scene["scroll"] is True and \
            scene["scroll_via"].startswith("wheel-")

    def test_lane_focus_replaces_the_shift_tab_walk(self):
        state = FakeState()
        state.d["entry_focus"] = False            # the click took it
        act = FakeActuator(state)
        lane = FakeLane(state)
        scene = run_scene(act, FakeHands(state), state, lane=lane)
        chords = [a[1] for a in act.acted if a[0] == "keys"]
        assert ["shift", "tab"] not in chords     # GrabFocus replaced it
        assert ("focus", "textbox") in [(a[0], a[1]) for a in lane.acts]
        assert scene["combo"] is True

    def test_lane_focus_failure_still_shift_tabs(self):
        state = FakeState()
        state.d["entry_focus"] = False
        act = FakeActuator(state)
        lane = FakeLane(state, fail=("focus",))
        scene = run_scene(act, FakeHands(state), state, lane=lane)
        chords = [a[1] for a in act.acted if a[0] == "keys"]
        assert ["shift", "tab"] in chords         # the v17 fallback walked
        assert scene["combo"] is True

    def test_lane_none_keeps_the_v17_behavior_exactly(self):
        # lane=None (offline / unit-test runs) is the pre-v18 code path
        scene, state, act = TestRunScene()._drive()
        assert verdict_from(scene).startswith("ok scene proven")
