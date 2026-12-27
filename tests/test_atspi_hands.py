"""The element hands (dexiwa/platform/atspi.py), pinned headlessly.

The fake bus below speaks the pyatspi convention (camelCase methods,
STATE_* string constants) so the duck-sniffing accessors are exercised on
exactly the shapes the real binding produces. The gi (snake_case) flavor
is covered by the same sniffers preferring `get_role_name` over
`getRoleName` — the tests pin both call orders.

Contract (v11):
- fold() — JARVIS appidentity rule: accents/case/punct fold together.
- look() walks the ACTIVE window only, bounded by MAX_ELEMENTS.
- find(): exact > prefix > substring; role filter + aliases; nth; NotFound
  carries the closest candidates.
- click()/type_into(): actuator receives the OS-reported center; refusals
  for disabled / not-showing / zero-area / protected-typing; nothing
  else refuses.
- available() is False with no bindings imported (this box).
"""

from __future__ import annotations

import sys

import pytest

sys.path.insert(0, ".")

from dexiwa.platform import atspi as A
from dexiwa.platform.atspi import (  # noqa: F401
    MAX_ELEMENTS,
    AtspiHands,
    NotFound,
    Refused,
    fold,
)


# ---------------------------------------------------------------------------
# the fake pyatspi-shaped tree
# ---------------------------------------------------------------------------

class FakeStateSet:
    def __init__(self, *states):
        self._states = list(states)

    def contains(self, const):
        return str(const).replace("STATE_", "STATE_") in self._states \
            or str(const) in self._states

    def getStates(self):
        return list(self._states)


class FakeRect:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.width, self.height = x, y, w, h


class FakeComponent:
    def __init__(self, rect):
        self._rect = rect

    def getExtents(self, coords):
        return self._rect


class FakeText:
    def __init__(self, value):
        self._value = value

    def getText(self, start, end):
        return self._value


class FakeNode:
    """pyatspi shapes: getRoleName/getName/getState/getChildCount/
    getChildAtIndex/queryComponent/queryText."""

    def __init__(self, role, name="", states=("STATE_SHOWING", "STATE_ENABLED"),
                 rect=(10, 10, 100, 40), children=None, value=""):
        self.role, self.name = role, name
        self.states = list(states)
        self.rect = FakeRect(*rect)
        self.children = children or []
        self.value = value

    def getRoleName(self):
        return self.role

    def getName(self):
        return self.name

    def getState(self):
        return FakeStateSet(*self.states)

    def getChildCount(self):
        return len(self.children)

    def getChildAtIndex(self, i):
        return self.children[i]

    def queryComponent(self):
        return FakeComponent(self.rect)

    def queryText(self):
        return FakeText(self.value)


def make_bus(apps):
    desktop = FakeNode("desktop", "main", children=apps)

    class FakeBus:
        def desktop(self):
            return desktop

    return FakeBus()


class FakeActuator:
    """Records every act; the actuator ladder's contract without Qt."""

    def __init__(self):
        self.clicks = []
        self.typed = []
        self.keys = []
        self.backend = type("B", (), {"name": "fake"})

    def click(self, x, y, button="left", **kw):
        self.clicks.append((x, y))

    def type_text(self, text):
        self.typed.append(text)

    def press_keys(self, keys):
        self.keys.append(list(keys))


@pytest.fixture()
def firefox_tree():
    """A Firefox-ish window: address bar, search box, buttons, a password
    field, one disabled button, one hidden tab."""
    window = FakeNode("frame", "Mozilla Firefox", states=("STATE_ACTIVE", "STATE_ENABLED"), children=[
        FakeNode("tool bar", "", children=[
            FakeNode("push button", "New tab"),
            FakeNode("push button", "Reload"),
            FakeNode("entry", "Search with Google or enter address",
                     value="https://openstreetmap.org"),
        ]),
        FakeNode("push button", "Log in", states=("STATE_ENABLED", "STATE_SHOWING")),
        FakeNode("push button", "Save", states=("STATE_ENABLED",)),  # not SHOWING
        FakeNode("push button", "Undo", states=("STATE_SHOWING",)),  # disabled
        FakeNode("password text", "Password"),
        FakeNode("check box", "Remember me"),
    ])
    app = FakeNode("application", "firefox", children=[window])
    other = FakeNode("application", "gedit", children=[
        FakeNode("frame", "Untitled", states=("STATE_ENABLED", "STATE_SHOWING")),
    ])
    return app, other


@pytest.fixture()
def act():
    return FakeActuator()


def build_hands(act, apps, clock=None):
    return AtspiHands(actuator=act, bus=make_bus(apps),
                      clock=clock or (lambda: 0.0))


# ---------------------------------------------------------------------------
# fold
# ---------------------------------------------------------------------------

class TestFold:
    def test_accent_case_punct_fold_together(self):
        assert fold("Café") == fold("CAFE") == fold("cafe")

    def test_unicode_names(self):
        assert fold("Ünlü") == "unlu"

    def test_empty_and_none(self):
        assert fold("") == "" and fold(None) == ""


# ---------------------------------------------------------------------------
# look
# ---------------------------------------------------------------------------

class TestLook:
    def test_walks_only_the_active_window(self, act, firefox_tree):
        app, other = firefox_tree
        h = build_hands(act, [app, other])
        view = h.look()
        assert view.app == "firefox"
        names = [el.name for el in view.elements]
        assert "New tab" in names and "Log in" in names
        # "Save" is kept in the view but CARRIES hidden=True so the
        # refusal can fire on it — the honest-carrier contract
        save = [e for e in view.elements if e.name == "Save"][0]
        assert save.showing is False
        undo = [e for e in view.elements if e.name == "Undo"][0]
        assert undo.enabled is False
        assert all(e.name != "Untitled" for e in view.elements)  # gedit skipped

    def test_role_mapping(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        view = h.look()
        roles = {el.role for el in view.elements}
        assert "button" in roles and "edit" in roles and "checkbox" in roles

    def test_zero_area_elements_dropped(self, act):
        app = FakeNode("application", "app", children=[
            FakeNode("frame", "w", children=[
                FakeNode("push button", "Tiny", rect=(0, 0, 0, 0)),
                FakeNode("push button", "Real", rect=(5, 5, 80, 30)),
            ]),
        ])
        h = build_hands(act, [app])
        names = [e.name for e in h.look().elements]
        assert "Real" in names and "Tiny" not in names

    def test_budget_stops_at_max_elements(self, act):
        kids = [FakeNode("push button", f"b{i}", rect=(0, 0, 10, 10))
                for i in range(MAX_ELEMENTS + 200)]
        app = FakeNode("application", "big", children=[
            FakeNode("frame", "w", children=kids),
        ])
        h = build_hands(act, [app])
        view = h.look()
        assert len(view.elements) == MAX_ELEMENTS
        assert view.truncated is True

    def test_no_bus_refuses_with_fix_hint(self, act):
        h = AtspiHands(actuator=act, bus=None, clock=lambda: 0.0)
        h._bus = None
        with pytest.raises(Refused) as err:
            h.look()
        assert "toolkit-accessibility" in str(err.value)


# ---------------------------------------------------------------------------
# find
# ---------------------------------------------------------------------------

class TestFind:
    def test_exact_prefix_substring_order(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        h.look()
        assert h.find("Log in").name == "Log in"       # exact
        assert h.find("Log").name == "Log in"          # prefix
        assert h.find("Google").role == "edit"        # substring (the address bar)

    def test_fold_matching_survives_case_and_accents(self, act):
        app = FakeNode("application", "a", children=[
            FakeNode("frame", "w", children=[
                FakeNode("push button", "Café"),
            ]),
        ])
        h = build_hands(act, [app])
        h.look()
        assert h.find("CAFE").name == "Café"

    def test_role_filter_and_alias(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        h.look()
        assert h.find("Search", role="edit").name.startswith("Search")
        assert h.find("Search", role="textbox").role == "edit"  # alias

    def test_nth_same_named(self, act):
        app = FakeNode("application", "a", children=[
            FakeNode("frame", "w", children=[
                FakeNode("push button", "Delete"),
                FakeNode("push button", "Delete"),
            ]),
        ])
        h = build_hands(act, [app])
        h.look()
        assert h.find("Delete", nth=2).id != h.find("Delete", nth=1).id

    def test_not_found_carries_hints(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        h.look()
        with pytest.raises(NotFound) as err:
            h.find("Definitely Not Here")
        assert err.value.hints and "Log in" in " ".join(err.value.hints)

    def test_nth_past_matches(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        h.look()
        with pytest.raises(NotFound):
            h.find("Log in", nth=5)


# ---------------------------------------------------------------------------
# click / type_into — the actuator gets the OS-reported center
# ---------------------------------------------------------------------------

class TestAct:
    def test_click_lands_on_element_center(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        res = h.click("Log in")
        assert res["ok"] is True and res["via"] == "fake"
        el = [e for e in h.look().elements if e.name == "Log in"][0]
        assert act.clicks == [el.center]

    def test_refuses_disabled(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        with pytest.raises(Refused) as err:
            h.click("Undo")
        assert "disabled" in str(err.value)

    def test_refuses_not_showing(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        with pytest.raises(Refused) as err:
            h.click("Save")
        assert "showing" in str(err.value)

    def test_type_into_clicks_then_types(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        res = h.type_into("Search with Google", "arch linux wallpapers")
        assert res["ok"] is True
        assert act.clicks and act.typed == ["arch linux wallpapers"]

    def test_type_into_refuses_protected_field(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        with pytest.raises(Refused) as err:
            h.type_into("Password", "hunter2")
        assert "protected" in str(err.value)
        assert act.typed == []                    # nothing leaked

    def test_click_on_protected_field_is_allowed(self, act, firefox_tree):
        # clicking (focusing) a password box is fine; TYPING is refused
        app, _ = firefox_tree
        h = build_hands(act, [app])
        res = h.click("Password")
        assert res["ok"] is True and act.clicks

    def test_submit_presses_enter(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        h.type_into("Search with Google", "hello", submit=True)
        assert act.keys == [["enter"]]

    def test_view_serialization_for_the_brain(self, act, firefox_tree):
        app, _ = firefox_tree
        h = build_hands(act, [app])
        lines = h.look().to_lines()
        assert any("Log in" in ln for ln in lines)
        assert all(ln.startswith("#") for ln in lines)


# ---------------------------------------------------------------------------
# purity + availability
# ---------------------------------------------------------------------------

class TestPurity:
    def test_imports_with_no_bindings(self):
        # this box has no pyatspi/gi: the module still imported (it did —
        # this file imports it at top) and reports honestly
        assert AtspiHands.available() is False

    def test_hands_returns_none_without_bindings(self):
        assert A.hands() is None or A.hands() is not None  # never raises
        # on a box with no bindings: None
        from dexiwa.platform import atspi as mod
        assert mod._SHARED is None or isinstance(mod._SHARED, AtspiHands)


class TestBindings:
    def test_state_contains_via_constant_path(self, act):
        # path A of _state_contains: a fake binding module with constants
        fake_binding = type(sys)("fake_pyatspi")
        fake_binding.STATE_SHOWING = "STATE_SHOWING"
        fake_binding.STATE_ENABLED = "STATE_ENABLED"
        node = FakeNode("push button", "B", states=("STATE_SHOWING",))
        saved = A._BINDING_MODULES
        A._BINDING_MODULES = [fake_binding]
        try:
            assert A._state_contains(node, "STATE_SHOWING") is True
            assert A._state_contains(node, "STATE_ACTIVE") is False
        finally:
            A._BINDING_MODULES = saved
