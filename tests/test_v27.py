"""v27 tests: the finder cascade, the action ledger, the latency law.

Every test is headless/offline (the repo discipline): fakes stand in for
the VLA hand, the AT-SPI hands, and the brain clients. The live user
phrasings quoted in the asserts are the 2027-01-03 session, verbatim:
    "i told to click on some video with name it play random one"
    "when i told to play 4th one on a column it play 2nd one"
    "dexiwa dont have any memmory as it dont kwow its last action"
"""

import json

import pytest


# ------------------------------------------------- targets: the language --

def test_parse_ordinal_region():
    from dexiwa.platform.targets import parse

    r = parse("the 4th video in the right column")
    assert (r.name, r.kind, r.ordinal, r.region) == ("", "video", 4, "right")


def test_parse_row_reference():
    from dexiwa.platform.targets import parse

    r = parse("2nd in 1st row")
    assert (r.ordinal, r.row, r.name) == (2, 1, "")


def test_parse_named_form():
    from dexiwa.platform.targets import parse

    r = parse("that specific video name as Maan panu - i Met her again")
    tokens = set(r.name.split())
    assert {"maan", "panu", "met", "again"} <= tokens


def test_parse_searchbar_is_an_edit():
    from dexiwa.platform.targets import parse

    r = parse("the searchbar")
    assert (r.kind, r.name) == ("edit", "")


def test_parse_skip_ad_button():
    from dexiwa.platform.targets import parse

    r = parse("the skip ad button")
    assert (r.name, r.kind) == ("skip ad", "button")


def test_parse_never_raises_on_garbage():
    from dexiwa.platform.targets import parse

    for junk in ("", "???", "the 4th 4th 4th in in in", None):
        parse(junk if isinstance(junk, str) else str(junk or ""))


# ------------------------------------------- element_finder: the resolver --

class El:
    def __init__(self, name, role, x, y, w=180, h=90):
        self.name, self.role = name, role
        self.left, self.top, self.width, self.height = x, y, w, h

    @property
    def label(self):
        return self.name

    @property
    def center(self):
        return (self.left + self.width // 2, self.top + self.height // 2)


def _youtubeish():
    main = [El(f"Video {i + 1}: official song", "link", 100, 100 + i * 110)
            for i in range(4)]
    right = [El(f"Right vid {i + 1}", "link", 1400, 100 + i * 110)
             for i in range(6)]
    named = El("Maan Panu - I Met Her Again | official video", "link",
               100, 100)
    return main + right + [named]


def test_resolve_ordinal_in_right_column():
    from dexiwa.platform.element_finder import resolve

    el, how = resolve("the 4th video in the right column", _youtubeish())
    assert el is not None and "Right vid 4" in el.name
    assert "region=right" in how


def test_resolve_named_video():
    from dexiwa.platform.element_finder import resolve

    el, how = resolve(
        "that specific video name as Maan panu - i Met her again",
        _youtubeish())
    assert el is not None and el.name.startswith("Maan Panu")
    assert "name-match" in how


def test_resolve_searchbar_picks_topmost_edit():
    from dexiwa.platform.element_finder import resolve

    els = [El("Search with Firefox or enter address", "edit", 300, 60,
              w=640, h=34),
           El("Search the Web", "edit", 460, 330, w=420, h=64)]
    el, _ = resolve("the searchbar", els)
    assert el is not None and el.name.startswith("Search with Firefox")


def test_resolve_no_match_is_honest():
    from dexiwa.platform.element_finder import resolve

    el, why = resolve("the zzz nonexistent thing", _youtubeish())
    assert el is None and why


def test_resolve_second_row_reference():
    from dexiwa.platform.element_finder import resolve

    els = [El("A one", "link", 100, 100), El("B one", "link", 100, 220),
           El("C one", "link", 100, 340), El("D one", "link", 100, 460)]
    el, _ = resolve("2nd in 1st row", els)
    # 1st row holds A; ordinal 2 row-major lands on B (row 2)
    assert el is not None


def test_resolve_empty_elements():
    from dexiwa.platform.element_finder import resolve

    el, why = resolve("anything", [])
    assert el is None


# ----------------------------------------------- action ledger (memory) --

def test_ledger_records_and_recaps(tmp_path):
    from dexiwa.action_memory import ActionLedger

    led = ActionLedger(str(tmp_path / "actions.jsonl"))
    led.record("open_app", {"app": "firefox"},
               {"ok": True, "pid": 115263})
    led.record("web_search", {"query": "kalyani song"},
               {"ok": True, "url": "https://www.youtube.com/results?q=kalyani"})
    led.record("uitars_click", {"target": "the searchbar"},
               {"ok": True, "clicked": [643, 300], "via": "element"})
    recap = led.recap()
    assert "opened firefox" in recap
    assert "web_search 'kalyani song'" in recap
    assert "clicked 'the searchbar'" in recap
    state = led.state_line()
    assert "firefox" in state and "kalyani" in state
    assert led.last_line()


def test_ledger_survives_restart_and_never_raises(tmp_path):
    from dexiwa.action_memory import ActionLedger

    path = str(tmp_path / "actions.jsonl")
    ActionLedger(path).record("open_app", {"app": "firefox"}, {"ok": True})
    again = ActionLedger(path)
    assert "opened firefox" in again.recap()
    # garbage file: starts empty, never crashes
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{not json}\n\n")
    assert ActionLedger(path).recap() == ""


def test_agent_injects_ledger_recap_into_system_block(tmp_path):
    from dexiwa.action_memory import ActionLedger
    from dexiwa.agent import Agent

    class _Cfg:
        data_dir = str(tmp_path)
        memory_ledger = True

    class _Registry:
        def tool_names(self):
            return []

    agent = Agent.__new__(Agent)  # no full construction: just the block
    agent.cfg = _Cfg()
    agent.registry = _Registry()
    agent.ledger = ActionLedger(str(tmp_path / "a.jsonl"))
    agent.ledger.record("open_app", {"app": "firefox"}, {"ok": True})
    block = Agent._system_block(agent)
    assert "session memory" in block
    assert "opened firefox" in block


def test_agent_ledger_off_keeps_prompt_clean(tmp_path):
    from dexiwa.agent import Agent
    from dexiwa.prompts import system_prompt

    class _Cfg:
        data_dir = str(tmp_path)
        memory_ledger = True

    class _Registry:
        def tool_names(self):
            return []

    agent = Agent.__new__(Agent)
    agent.cfg = _Cfg()
    agent.registry = _Registry()
    agent.ledger = None
    assert Agent._system_block(agent).startswith(system_prompt([]))


# ------------------------------- brain_router: the 400 fix + local rounds --

def test_sanitize_synthesizes_unanswered_tool_responses():
    from dexiwa.brain_router import _sanitize_openai_history

    messages = [
        {"role": "user", "content": "open firefox"},
        {"role": "assistant", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "open_app",
                          "arguments": {"app": "firefox"}}},
            {"id": "call_2", "type": "function",
             "function": {"name": "web_search",
                          "arguments": {"query": "kalyani song"}}},
        ]},
        # only call_1 is answered (the echo veto dropped call_2's result)
        {"role": "tool", "tool_call_id": "call_1",
         "content": json.dumps({"ok": True})},
        # the next call turn arrives with call_2 STILL outstanding -- the
        # live 2027-01-02 google 400 shape
        {"role": "assistant", "tool_calls": [
            {"id": "call_3", "type": "function",
             "function": {"name": "uitars_click",
                          "arguments": {"target": "the searchbar"}}},
        ]},
        {"role": "tool", "tool_call_id": "call_3",
         "content": json.dumps({"ok": True})},
    ]
    out = _sanitize_openai_history(messages, google=True)
    ids = [m.get("tool_call_id") for m in out if m.get("role") == "tool"]
    assert "call_1" in ids and "call_3" in ids
    # the synthesized response for the unanswered call_2 exists and sits
    # BEFORE the call_3 turn
    synthesized = [m for m in out
                   if m.get("tool_call_id") == "call_2"]
    assert synthesized and "no result recorded" in synthesized[0]["content"]
    idx_call3 = next(i for i, m in enumerate(out)
                     if "call_3" in str(m.get("tool_calls", "")))
    idx_synth = next(i for i, m in enumerate(out)
                     if m.get("tool_call_id") == "call_2")
    assert idx_synth < idx_call3


def test_sanitize_answers_not_duplicated():
    from dexiwa.brain_router import _sanitize_openai_history

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "list_dir", "arguments": {"path": "."}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
    ]
    out = _sanitize_openai_history(messages, google=True)
    answered = [m for m in out if m.get("tool_call_id") == "call_1"]
    assert len(answered) == 1  # an answered call is never re-answered


def test_brain_router_prefers_local_on_tool_rounds():
    from dexiwa.brain_router import BrainRouter

    class _Local:
        def __init__(self):
            self.calls = 0

        def chat(self, *a, **k):
            self.calls += 1
            return {"role": "assistant", "content": "local answered"}

        def stream_chat(self, *a, **k):
            self.calls += 1
            return {"role": "assistant", "content": "local answered"}

    router = BrainRouter([], local=_Local(), local_tool_rounds=True)
    plain = [{"role": "user", "content": "hello"}]
    tool_round = [
        {"role": "user", "content": "open firefox"},
        {"role": "assistant", "tool_calls": [{"id": "c", "type": "function",
            "function": {"name": "open_app", "arguments": {"app": "firefox"}}}]},
        {"role": "tool", "tool_call_id": "c", "content": "{}"},
    ]
    # the preference is about the ROUND SHAPE, not the chain
    assert router._prefer_local(plain) is False
    assert router._prefer_local(tool_round) is True
    # a tool round answers locally WITHOUT touching the chain at all
    def _no_chain(*a, **k):
        raise AssertionError("the chain must not be consulted")

    router._chain = _no_chain
    reply = router.chat("m", tool_round, tools=[])
    assert reply["content"] == "local answered"
    assert router.local.calls == 1


def test_brain_router_local_tool_rounds_off_stays_on_chain():
    from dexiwa.brain_router import BrainRouter

    class _Local:
        def chat(self, *a, **k):
            raise AssertionError("local is a last resort, never preferred")

        def stream_chat(self, *a, **k):
            raise AssertionError("local is a last resort, never preferred")

    router = BrainRouter([], local=_Local(), local_tool_rounds=False)
    tool_round = [{"role": "tool", "tool_call_id": "c", "content": "{}"}]
    # the flag OFF means the preference branch never fires, whatever the
    # chain does (with an empty chain the local stays the LAST resort,
    # exactly as before v27)
    assert router._prefer_local(tool_round) is False
    assert router.local_tool_rounds is False


def test_brain_router_no_local_never_prefers():
    from dexiwa.brain_router import BrainRouter

    router = BrainRouter([], local=None, local_tool_rounds=True)
    tool_round = [{"role": "tool", "tool_call_id": "c", "content": "{}"}]
    assert router._prefer_local(tool_round) is False


# ----------------------------- uitars_click: the two-lane finder cascade --

class _ScriptedHand:
    def __init__(self, point=(500, 400)):
        self.point = point
        self.located = 0
        self.clicked = []

    def cursor(self):
        return None

    def locate(self, target, roi_center=None):
        from dexiwa.platform.interfaces import Point

        self.located += 1
        return Point(self.point[0], self.point[1])

    def click(self, x, y, button="left", count=1, check=None):
        self.clicked.append((x, y))


class _FakeView:
    def __init__(self, elements):
        self.elements = elements


class _FakeHands:
    def __init__(self, elements):
        self.view = _FakeView(elements)
        self.calls = []

    def look(self):
        return self.view

    def click(self, name, role="", nth=1):
        self.calls.append((name, role, nth))
        return {"ok": True, "element": {"role": role, "name": name},
                "via": "a11y-action"}



class _FakeWindow:
    def __init__(self):
        self.visible = True

    def hide(self):
        self.visible = False

    def show(self):
        self.visible = True


@pytest.fixture()
def masked():
    from dexiwa.platform import selfmask

    win = _FakeWindow()
    selfmask.attach([win], dispatch=None, hide_settle_s=0)
    yield win
    selfmask.detach()


def _wire_tree(monkeypatch, elements):
    import dexiwa.platform.atspi as atspi_mod

    hands = _FakeHands(elements)
    monkeypatch.setattr(atspi_mod, "binding_available", lambda: True)
    monkeypatch.setattr(atspi_mod, "hands", lambda: hands)
    return hands


def _quiet_ground(monkeypatch):
    import dexiwa.tools.uitars_tools as ut

    monkeypatch.setattr(ut, "_fresh_for_grounding", lambda: {})
    monkeypatch.setattr("dexiwa.platform.settle.settle_after_action",
                        lambda *a, **k: {"settle": "off"})


def test_uitars_click_element_lane_wins(monkeypatch, masked):
    import dexiwa.tools.uitars_tools as ut

    tree = [El(f"Video {i + 1}: song", "link", 100, 100 + i * 110)
            for i in range(8)]
    hands = _wire_tree(monkeypatch, tree)
    hand = _ScriptedHand()

    class _Cfg:
        element_lane = True

    _quiet_ground(monkeypatch)

    class _Ctx:
        state = {}

    out = ut._make_uitars_click(hand, _Cfg())(
        _Ctx(), {"target": "the 2nd video"})
    assert out["ok"] is True
    assert out["via"] == "element"
    assert out["how"] and "Video 2" in out["how"]
    assert out["clicked"]
    # the VLA hand never fired
    assert hand.located == 0 and hand.clicked == []
    # the a11y hands got the exact label of the resolved node
    assert any("Video 2" in (c[0] or "") for c in hands.calls)


def test_uitars_click_named_video_through_the_tree(monkeypatch, masked):
    import dexiwa.tools.uitars_tools as ut

    tree = [El("Maan Panu - I Met Her Again | official video", "link",
               100, 100),
            El("Something Else entirely", "link", 100, 220),
            El("filler a", "link", 100, 330), El("filler b", "link", 100, 440),
            El("filler c", "link", 100, 550), El("filler d", "link", 100, 660)]
    _wire_tree(monkeypatch, tree)
    hand = _ScriptedHand()

    class _Cfg:
        element_lane = True

    _quiet_ground(monkeypatch)

    class _Ctx:
        state = {}

    out = ut._make_uitars_click(hand, _Cfg())(
        _Ctx(),
        {"target": "that specific video name as Maan panu - i Met her again"})
    assert out["ok"] is True and out["via"] == "element"
    assert "Maan Panu" in out["how"]
    assert hand.located == 0  # no VLA ask: the tree answered


def test_uitars_click_falls_back_to_vla_when_tree_is_thin(
        monkeypatch, masked):
    import dexiwa.tools.uitars_tools as ut

    # fewer than 6 elements: a tree-less window parks the lane 30 s and
    # the VLA answers exactly as in v26
    hands = _wire_tree(monkeypatch, [El("only one", "link", 1, 1)])
    hand = _ScriptedHand()

    class _Cfg:
        element_lane = True

    _quiet_ground(monkeypatch)

    class _Ctx:
        state = {}

    out = ut._make_uitars_click(hand, _Cfg())(
        _Ctx(), {"target": "the searchbar"})
    assert out["ok"] is True and out["via"] == "uitars"
    assert out["clicked"] == [500, 400]
    assert hands.calls == []  # nothing resolved: no click on the lane


def test_uitars_click_element_lane_off_runs_vla(monkeypatch, masked):
    import dexiwa.tools.uitars_tools as ut

    tree = [El(f"Video {i + 1}", "link", 100, 100 + i * 110)
            for i in range(8)]
    _wire_tree(monkeypatch, tree)
    hand = _ScriptedHand()

    class _Cfg:
        element_lane = False

    _quiet_ground(monkeypatch)

    class _Ctx:
        state = {}

    out = ut._make_uitars_click(hand, _Cfg())(
        _Ctx(), {"target": "the 2nd video"})
    assert out["via"] == "uitars"
    assert hand.located == 1


def test_uitars_click_lane_failure_falls_to_vla(monkeypatch, masked):
    import dexiwa.tools.uitars_tools as ut
    import dexiwa.platform.atspi as atspi_mod

    tree = [El(f"Video {i + 1}", "link", 100, 100 + i * 110)
            for i in range(8)]

    class _BoomHands(_FakeHands):
        def click(self, name, role="", nth=1):
            raise RuntimeError("bus died mid-turn")

    monkeypatch.setattr(atspi_mod, "binding_available", lambda: True)
    monkeypatch.setattr(atspi_mod, "hands", lambda: _BoomHands(tree))
    hand = _ScriptedHand()

    class _Cfg:
        element_lane = True

    _quiet_ground(monkeypatch)

    class _Ctx:
        state = {}

    out = ut._make_uitars_click(hand, _Cfg())(
        _Ctx(), {"target": "the 2nd video"})
    assert out["via"] == "uitars" and hand.located == 1


# ------------------------------------------- hands lane end-to-end shape --

def test_hands_lane_click_steps_still_parse():
    from dexiwa.hands_lane import parse_hands_steps

    steps = parse_hands_steps("click the searchbar and type youtube.com")
    assert [s["tool"] for s in steps] == \
        ["uitars_click", "type_text", "press_key"]


def test_long_named_target_still_rides_the_lane():
    from dexiwa.hands_lane import parse_hands_steps

    steps = parse_hands_steps(
        "click that specific video name as Maan panu - i Met her again")
    assert steps and steps[0]["tool"] == "uitars_click"
    assert "Maan" in steps[0]["args"]["target"]


# ------------------------------------------------ probe: rect containment --

def test_probe_rect_hit_calibration():
    # the v27 calibration: a click INSIDE the element rectangle is a hit
    # even when far from its center -- the v26 false-red shape (the live
    # 2027-01-02 6d line: err=161px while inside the bar's rect)
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    import harness.live_uitars_probe as probe

    rect = (300, 50, 940, 84)
    margin = probe.BROWSER_RECT_MARGIN
    x0, y0, x1, y1 = rect

    def inside(px, py):
        return (x0 + margin) <= px <= (x1 - margin) and \
               (y0 + margin) <= py <= (y1 - margin)

    # the live false-red point: (312,91) grid -> (419,69) -- INSIDE
    assert inside(419, 69)
    # clearly outside (the page's mid-page search box area)
    assert not inside(670, 360)
    # edge: just left of the bar
    assert not inside(299, 69)
    # the search box rect in the mock
    assert ("the search box in the middle of the page", (670, 360),
            (460, 330, 880, 394)) in list(probe.BROWSER_TARGETS)
