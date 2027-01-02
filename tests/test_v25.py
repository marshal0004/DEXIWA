"""v25 tests: the self-mask, the fresh frame, the submit law, the model law.

The 2027-01-02 live report this version answers:

    [tool] uitars_click({'target': 'the searchbar'}) -> ok: {'clicked': [689, 1017], ...
    [tool] uitars_click({'target': 'the searchbar'}) -> ok: {'clicked': [607, 735], ...
    'settle': 'busy', 'settle_ms': 8002  (twice)

Root causes (see platform/selfmask.py docstring): (1) the VLA grounded
frames that contained DEXIWA's own always-on-top avatar/island — the
"searchbar" answers landed in the cat's own band; (2) the cat's 40 ms
self-animation kept the churn probe busy for the full 8 s cua bound on
every verb; (3) typing into a search bar never submitted (jiwa's
newline law); (4) the qwen planner still received images.

All offline, no Qt, no llama-server: every seam is injected.
"""

from __future__ import annotations

import queue
import threading
import time

import pytest

import dexiwa.platform.settle as settle_mod
from dexiwa.hands_lane import parse_hands_steps
from dexiwa.platform import selfmask


# ------------------------------------------------- the self-mask itself --

class FakeWindow:
    def __init__(self):
        self.visible = True
        self.calls = []

    def hide(self):
        self.visible = False
        self.calls.append("hide")

    def show(self):
        self.visible = True
        self.calls.append("show")


@pytest.fixture(autouse=True)
def _clean_selfmask():
    selfmask.detach()
    yield
    selfmask.detach()


def test_selfmask_noop_without_windows():
    with selfmask.hidden():
        pass  # nothing attached: no raise, no sleep storm
    assert not selfmask.attached()


def test_selfmask_hides_and_restores():
    a, b = FakeWindow(), FakeWindow()
    selfmask.attach([a, b], dispatch=None, hide_settle_s=0)
    with selfmask.hidden():
        assert not a.visible and not b.visible
    assert a.visible and b.visible
    assert a.calls == ["hide", "show"] and b.calls == ["hide", "show"]


def test_selfmask_nested_hides_once():
    a = FakeWindow()
    selfmask.attach([a], dispatch=None, hide_settle_s=0)
    with selfmask.hidden():
        with selfmask.hidden():
            with selfmask.hidden():
                assert not a.visible
        assert not a.visible  # still hidden until the OUTERMOST exits
    assert a.visible
    assert a.calls == ["hide", "show"]  # exactly once each


def test_selfmask_none_windows_dropped():
    a = FakeWindow()
    selfmask.attach([a, None], dispatch=None, hide_settle_s=0)
    with selfmask.hidden():
        pass
    assert a.calls == ["hide", "show"]


def test_selfmask_dispatch_used_and_failure_swallowed():
    a = FakeWindow()
    seen = []

    def dispatch(fn):
        seen.append("called")
        fn()

    selfmask.attach([a], dispatch=dispatch, hide_settle_s=0)
    with selfmask.hidden():
        assert not a.visible
    assert a.visible and seen == ["called", "called"]

    # a dispatcher that explodes must not break ground control
    def boom(fn):
        raise RuntimeError("GUI thread gone")

    selfmask.attach([a], dispatch=boom, hide_settle_s=0)
    with selfmask.hidden():  # no raise
        pass


def test_selfmask_exception_inside_block_still_shows():
    a = FakeWindow()
    selfmask.attach([a], dispatch=None, hide_settle_s=0)
    with pytest.raises(ValueError):
        with selfmask.hidden():
            raise ValueError("boom")
    assert a.visible  # restored by the finally


def test_selfmask_real_gui_bridge_through_events_queue():
    """The exact cat.py bridge: events queue + threading.Event done flag."""
    a = FakeWindow()
    evq: queue.Queue = queue.Queue()

    def consumer():
        while True:
            try:
                kind, val = evq.get(timeout=0.5)
            except queue.Empty:
                return
            if kind == "selfmask":
                fn, done = val
                try:
                    fn()
                finally:
                    done.set()

    threading.Thread(target=consumer, daemon=True).start()

    def dispatch(fn):
        done = threading.Event()
        evq.put(("selfmask", (fn, done)))
        assert done.wait(0.8)

    selfmask.attach([a], dispatch=dispatch, hide_settle_s=0)
    with selfmask.hidden():
        assert not a.visible
    assert a.visible


# --------------------------------------------- the hands settle policy --

def test_hands_mode_shortens_the_settle_policy(monkeypatch):
    monkeypatch.setattr(settle_mod, "settle_enabled", lambda env=None: True)
    probes = []

    def fake_probe():
        probes.append(1)
        return settle_mod.Activity(since_last_input=99.0)  # always quiet

    monkeypatch.setattr(settle_mod, "churn_probe", fake_probe)
    base = settle_mod.settle_after_action()
    assert base["settle"] == "idle"
    with settle_mod.hands_mode():
        hands = settle_mod.settle_after_action()
    assert hands["settle"] == "idle"
    # the hands policy is actually SHORTER than the cua doctrine
    assert settle_mod.HANDS_POLICY.bound < settle_mod.Policy.DEFAULT.bound
    assert settle_mod.hands_policy_active() is False  # restored after exit


def test_settle_after_action_picks_hands_policy_when_active(monkeypatch):
    monkeypatch.setattr(settle_mod, "settle_enabled", lambda env=None: True)
    # a screen that churns forever: busy either way, but the hands wait
    # must be bounded by the HANDS policy bound, not the 8 s cua bound
    monkeypatch.setattr(
        settle_mod, "churn_probe",
        lambda: settle_mod.Activity(since_last_input=0.05))
    t0 = time.monotonic()
    with settle_mod.hands_mode():
        out = settle_mod.settle_after_action()
    took = time.monotonic() - t0
    assert out["settle"] == "busy"
    assert took < 3.5  # ~2.5 s hands bound, not the 8 s cua bound


def test_fresh_for_grounding_quiet_and_churning(monkeypatch):
    monkeypatch.setattr(settle_mod, "settle_enabled", lambda env=None: True)
    monkeypatch.setattr(
        settle_mod, "churn_probe",
        lambda: settle_mod.Activity(since_last_input=99.0))
    quiet = settle_mod.fresh_for_grounding()
    assert quiet["fresh"] == "quiet" and quiet["fresh_ms"] >= 0

    monkeypatch.setattr(
        settle_mod, "churn_probe",
        lambda: settle_mod.Activity(since_last_input=0.05))
    churn = settle_mod.fresh_for_grounding()
    assert churn["fresh"] == "churning"  # honest, never a failure
    assert churn["fresh_ms"] >= 0

    monkeypatch.setattr(settle_mod, "settle_enabled", lambda env=None: False)
    assert settle_mod.fresh_for_grounding() == {"fresh": "off"}


# ---------------------------------------------- the submit law (jiwa) --

def test_searchbar_type_gets_the_enter():
    steps = parse_hands_steps("click the searchbar and type youtube.com")
    assert [s["tool"] for s in steps] == \
        ["uitars_click", "type_text", "press_key"]
    assert steps[-1]["args"] == {"combo": "enter"}


def test_address_bar_and_search_box_variants():
    for phrase, has_enter in [
        ("click the address bar and type youtube.com", True),
        ("click the search box and type cats", True),
        ("click the url bar and type github.com", True),
        ("click the button and type hello", False),  # not a searchbar
        ("click the field and type hello", False),
    ]:
        steps = parse_hands_steps(phrase)
        assert steps is not None, phrase
        tools = [s["tool"] for s in steps]
        assert ("press_key" in tools) is has_enter, phrase


def test_single_click_unaffected_by_submit_law():
    steps = parse_hands_steps("click the searchbar")
    assert [s["tool"] for s in steps] == ["uitars_click"]


def test_type_without_a_click_gets_no_enter():
    # "type X" alone is fastpath's lane (single non-click step -> None)
    assert parse_hands_steps("type hello") is None


def test_submit_only_after_type_not_after_open():
    steps = parse_hands_steps("open firefox and click the searchbar")
    assert [s["tool"] for s in steps] == ["open_app", "uitars_click"]


# -------------------------------------- uitars_click: mask + fresh order --

class _ScriptedHand:
    """A UITarsHand stand-in that records when the mask was active."""

    def __init__(self, point=(500, 400)):
        self.point = point
        self.masked_at_locate = None
        self.clicked = []

    def cursor(self):
        return None

    def locate(self, target, roi_center=None):
        from dexiwa.platform.interfaces import Point

        self.masked_at_locate = not _win.visible  # the fake cat is hidden?
        return Point(self.point[0], self.point[1])

    def click(self, x, y, button="left", count=1, check=None):
        self.clicked.append((x, y))


_win = FakeWindow()


def test_uitars_click_runs_masked_and_reports_fresh(monkeypatch):
    from dexiwa.tools.uitars_tools import _make_uitars_click

    hand = _ScriptedHand()
    selfmask.attach([_win], dispatch=None, hide_settle_s=0)

    calls = {"fresh": 0}

    def fake_fresh():
        calls["fresh"] += 1
        return {"fresh": "quiet", "fresh_ms": 800}

    import dexiwa.tools.uitars_tools as ut
    monkeypatch.setattr(ut, "_fresh_for_grounding", fake_fresh)
    monkeypatch.setattr(
        "dexiwa.platform.settle.settle_after_action",
        lambda *a, **k: {"settle": "idle", "settle_ms": 900})

    class _Ctx:
        state = {}

    out = _make_uitars_click(hand)(_Ctx(), {"target": "the searchbar"})
    assert out["ok"] is True
    assert out["clicked"] == [500, 400]
    assert out["via"] == "uitars"
    assert out["fresh"] == "quiet" and out["fresh_ms"] == 800
    assert out["settle"] == "idle"
    assert hand.masked_at_locate is True   # grounded while the cat was hidden
    assert _win.visible is True           # and restored afterwards
    assert calls["fresh"] == 1             # the fresh wait really ran


def test_uitars_click_not_found_is_clean(monkeypatch):
    from dexiwa.platform.interfaces import Point
    from dexiwa.tools.uitars_tools import _make_uitars_click

    class _LostHand(_ScriptedHand):
        def locate(self, target, roi_center=None):
            return Point(0, 0, found=False, note="The vision model gave no position: x")

    selfmask.attach([_win], dispatch=None, hide_settle_s=0)
    monkeypatch.setattr("dexiwa.platform.settle.settle_after_action",
                        lambda *a, **k: {"settle": "idle", "settle_ms": 1})

    class _Ctx:
        state = {}

    out = _make_uitars_click(_LostHand())(_Ctx(), {"target": "the searchbar"})
    assert out == {"ok": False, "error": "not_found: The vision model "
                                        "gave no position: x"}
    assert _win.visible is True  # restored even on not-found


def test_uitars_click_empty_target_and_bad_args():
    from dexiwa.tools.uitars_tools import _make_uitars_click

    class _Ctx:
        state = {}

    click = _make_uitars_click(_ScriptedHand())
    assert click(_Ctx(), {"target": ""})["error"].startswith("invalid_args")
    assert click(_Ctx(), {"target": "x", "button": "middle"})["error"] \
        .startswith("invalid_args")
    assert click(_Ctx(), {"target": "x", "count": 9})["error"] \
        .startswith("invalid_args")


# --------------------------- look_and_click rides the VLA (model law) --

def test_look_and_click_uses_the_vla_when_live(monkeypatch):
    import dexiwa.platform.uitars as uitars_mod
    import dexiwa.tools.desktop as desktop

    hand = _ScriptedHand((320, 240))
    monkeypatch.setattr(uitars_mod, "SHARED_HAND", hand)
    selfmask.attach([_win], dispatch=None, hide_settle_s=0)
    monkeypatch.setattr("dexiwa.platform.settle.fresh_for_grounding",
                        lambda: {"fresh": "quiet", "fresh_ms": 12})
    monkeypatch.setattr(desktop, "_settle", lambda: {"settle": "idle",
                                                     "settle_ms": 5})

    class _Ctx:
        backend = "wayland"
        state = {"vision_loop": object()}  # must NOT be touched

    out = desktop.look_and_click(_Ctx(), {"target": "the refresh button"})
    assert out["ok"] is True
    assert out["via"] == "uitars"
    assert out["clicked"] == [320, 240]
    assert out["fresh"] == "quiet"
    assert hand.masked_at_locate is True


def test_look_and_click_falls_back_when_island_down(monkeypatch):
    import dexiwa.platform.uitars as uitars_mod
    import dexiwa.tools.desktop as desktop

    monkeypatch.setattr(uitars_mod, "SHARED_HAND", None)

    class _Vision:
        def locate(self, shot, target):
            from dexiwa.platform.interfaces import Point

            return Point(10, 20)

    class _Ctx:
        backend = "x11"
        state = {"vision_loop": _Vision(),
                 "last_shot": object()}

    monkeypatch.setattr(desktop, "_capture_shot", lambda ctx: object())
    monkeypatch.setattr(desktop, "_platform", lambda: None)
    monkeypatch.setattr(desktop, "_mouse_cmd",
                        lambda ctx, x, y: ["true"])
    monkeypatch.setattr(desktop, "_click_cmd",
                        lambda ctx, b: ["true"])
    monkeypatch.setattr(desktop, "XD_LEFT", 1)
    monkeypatch.setattr(desktop, "_settle", lambda: {"settle": "off"})
    runs = {"n": 0}

    class _Run:
        def __call__(self, cmd):
            runs["n"] += 1
            return 0, "", ""

    class _Ctx2(_Ctx):
        run = _Run()

    out = desktop.look_and_click(_Ctx2(), {"target": "the refresh button"})
    assert out["ok"] is True and out["via"] == "grounding"


# ------------------------- the model law: qwen never sees images ------

def test_local_vision_defaults_off():
    import dexiwa.config as cfgmod

    cfg = cfgmod.get_config()
    assert getattr(cfg, "local_vision", True) is False
    assert getattr(cfg, "selfmask_enabled", True) is True


def test_router_chain_excludes_local_for_images_when_off():
    from dexiwa.brain_router import BrainRouter, CloudProvider

    class _FakeLocal:
        pass

    p = CloudProvider("google", "https://api.example", "k",
                      "gemini-2.0-flash", "", None)
    r = BrainRouter([p], local=_FakeLocal(), local_vision=False)
    # no provider passes the image gate (vision_model empty in a bare
    # CloudProvider here) -> the LOCAL fallback must NOT appear either
    chain = r._chain(images=True)
    assert None not in chain  # the local qwen is excluded for images
    text_chain = r._chain(images=False)
    assert text_chain[-1] is None  # but it stays the text planner fallback


# -------------------------- agent lane: the mask wraps the sequence ----

def test_agent_hands_lane_masks_and_hands_policy():
    """The whole lane runs self-masked on the hands settle policy."""
    from dexiwa.agent import Agent
    from dexiwa.tools.registry import Registry

    win = FakeWindow()
    selfmask.attach([win], dispatch=None, hide_settle_s=0)

    class _Cfg:
        max_tool_rounds = 1
        tool_failure_budget = 1
        brain_model = "m"
        vision_model = "m"
        num_ctx = 8192

    reg = Registry()
    dispatched = []

    def fake_tool(ctx, args):
        dispatched.append((ctx.state.get("lane"), settle_mod.hands_policy_active()))
        return {"ok": True}

    reg.register("uitars_click", "d", {"type": "object"}, fake_tool)
    reg.register("type_text", "d", {"type": "object"}, fake_tool)
    reg.register("press_key", "d", {"type": "object"}, fake_tool)

    class _Vision:
        pass

    agent = Agent(_Cfg(), None, reg, None, None, _Vision(), None,
                  lambda t: None)
    agent.status_cb = lambda m: None
    res = agent.handle("now click on the searchbar and type youtube.com")
    assert res["route"] == "hands"
    assert [t for t in res["actions"]] == \
        ["uitars_click", "type_text", "press_key"]
    # every step ran INSIDE the mask and ON the hands policy
    assert win.calls == ["hide", "show"]
    for _lane, hands_on in dispatched:
        assert hands_on is True
    assert win.visible is True  # restored
    assert settle_mod.hands_policy_active() is False  # and the flag restored

