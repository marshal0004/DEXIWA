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
- atspi_value(): the second witness reads the live entry value from
  the tree; None without hands (honest skip).
"""

from __future__ import annotations

from tests.desktop.run import (atspi_value, run_scene, verdict_from)


class FakeState:
    """The practice app's state file, in memory and mutable per step."""

    def __init__(self):
        self.d = {"focused": True, "text": "", "keys": [], "clicks": [],
                  "sync": False, "size": "medium", "row": None,
                  "scroll": 0.0, "saved": 0, "active": True,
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
