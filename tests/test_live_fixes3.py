"""Contract tests for the 2026-12-25 second-round live fixes (headless).

Covers the root causes verified against the user's Arch log:
1. CoT tail spoken when the answer never arrived (prompts.final_answer now
   returns "" — the agent substitutes its own fallback, never the thoughts).
2. Per-token status echo flooded the terminal (agent._on_brain_token no
   longer calls status_cb per token; only lane transitions are emitted).
3. New input was dropped ("one thing at a time, boss") — Agent.cancel()
   epoch barge-in; handle returns route "cancelled" quietly.
4. num_predict cap + /no_think soft switch on every brain call (wire level).
5. Hybrid qwen3.5:2b: SlotManager allows {decision,llm,vision} when
   brain==vision; VisionLoop skips the VRAM swap and keeps the model warm.
6. Arabic smalltalk no longer wakes the 4B brain (chitchat vocabulary).
7. The status island (dexiwa.island) and Dexter's ambient/stroll life
   (dexiwa.ambient) — pure logic, no Qt.
"""

from __future__ import annotations

import random
import tempfile

import pytest

from dexiwa.agent import Agent, Cancelled
from dexiwa.config import get_config
from dexiwa.decision import DecisionRouter, is_chitchat
from dexiwa.fastpath import FastGrammar
from dexiwa.island import HIDE_AFTER_S, IslandModel, clamp_line
from dexiwa.ambient import AMBIENTS, BehaviorScheduler, StrollScheduler
from dexiwa.ollama_client import OllamaClient
from dexiwa.perception.vision import VisionLoop
from dexiwa.prompts import final_answer, system_prompt
from dexiwa.slots import SlotManager

# ---------------------------------------------------------------- M1: final_answer

class TestFinalAnswerCotOnly:
    def test_cot_only_returns_empty(self):
        # live log: the model reasoned to the end and the reply never came;
        # the old fallback SPOKE the reasoning tail. Now: "".
        text = ('Okay, the user said "حلو". I need to figure out what they '
                "mean. The tools I have are for Linux commands. So the "
                "reply would be a meow.\n\nWait, maybe the user meant a "
                "sweet file. Let me check the tools. I think the best "
                "response is a meow and a question.")
        assert final_answer(text) == ""

    def test_single_paragraph_cot_returns_empty(self):
        assert final_answer("Okay, the user said hello and I should meow back.") == ""

    def test_answer_after_cot_still_extracted(self):
        # frame condition: the good case is unchanged
        text = "Okay, the user said hi. So the reply should be a meow.\n\nMeow! Hi!"
        assert final_answer(text) == "Meow! Hi!"


# ---------------------------------------------------------------- M2: no token echo

def _agent_with_stream(deltas, cancel_after=None):
    """Real Agent, fake streaming client, no Qt/audio. Partial __new__
    construction like tests/test_live_fixes2._make_agent."""
    spoken, statuses = [], []

    class FakeClient:
        def chat(self, *a, **k):
            return {"content": ""}

        def stream_chat(self, model, messages, tools=None, think=None,
                        keep_alive="30m", on_text=None, options=None):
            for i, d in enumerate(deltas):
                if on_text:
                    on_text(d)
                if (cancel_after is not None and i == cancel_after
                        and agent._cancel_budget[0] > 0):
                    agent._cancel_budget[0] -= 1
                    agent.cancel()
            return {"role": "assistant", "content": "".join(deltas)}

    class FakeCfg:
        brain_model = "test:4b"
        max_tool_rounds = 2
        max_history_turns = 8
        brain_keep_alive = "30m"
        num_predict = 300

    class FakeRegistry:
        tools = {}
        def schemas(self):
            return []
        def tool_names(self):
            return []

    agent = Agent.__new__(Agent)
    agent.cfg = FakeCfg()
    agent.client = FakeClient()
    agent.registry = FakeRegistry()
    agent.history = []
    agent.grammar = FastGrammar(enabled=False)
    agent.router = None
    agent.slots = type("S", (), {"ensure": staticmethod(lambda lanes: None)})()
    agent.speak_cb = spoken.append
    agent.status_cb = statuses.append
    agent._log_latency = lambda *a, **k: None
    agent._stream_buf = ""
    agent._stream_spoke = False
    agent._stream_first_sentence = ""
    agent._cancel_budget = [1]  # the fake may cancel once (first turn only)
    return agent, spoken, statuses


DELTAS = ['Okay, the user said "hello." I need to respond warmly.',
          "\n\n",
          "Meow! Hello! What's up?"]


class TestNoTokenEcho:
    def test_statuses_carry_no_model_tokens(self):
        agent, _spoken, statuses = _agent_with_stream(DELTAS)
        agent.handle("describe the moon")
        # only the lane-transition line may appear — never streamed tokens
        assert statuses, "lane transition must still be announced"
        assert all("Okay" not in s and "user said" not in s for s in statuses), statuses

    def test_no_status_per_token(self):
        agent, _spoken, statuses = _agent_with_stream(["a"] * 50 + ["\n\n", "Meow!"])
        agent.handle("describe the moon")
        assert len(statuses) == 1, statuses  # one lane line, not 50 prints


# ---------------------------------------------------------------- M3: barge-in cancel

class TestCancel:
    def test_cancel_midstream_returns_quietly(self):
        agent, spoken, _s = _agent_with_stream(DELTAS, cancel_after=1)
        result = agent.handle("describe the moon")
        assert result["route"] == "cancelled"
        assert result["spoken"] == ""
        assert spoken == []  # no error line, no CoT — quiet unwind

    def test_next_turn_works_after_cancel(self):
        agent, spoken, _s = _agent_with_stream(DELTAS, cancel_after=1)
        agent.handle("describe the moon")
        result = agent.handle("describe the moon again")
        assert result["route"] == "llm"
        assert "Meow!" in " ".join(spoken), spoken

    def test_cancel_never_raises(self):
        agent = Agent.__new__(Agent)
        agent._epoch = 0
        agent.cancel()
        agent.cancel()
        assert agent._epoch == 2


# ---------------------------------------------------------------- M4: wire-level caps

class TestBrainWireContract:
    def _run_brain(self):
        bodies = []

        def req(url, body):
            bodies.append(body)
            return {"message": {"role": "assistant", "content": "ok"},
                    "done": True, "done_reason": "stop"}

        cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxa3-")})
        cfg.fast_path = False
        cfg.decision_model = ""
        client = OllamaClient("http://x", request=req)

        class Reg:
            tools = {}
            def schemas(self):
                return []
            def tool_names(self):
                return []

        class Mem:
            def get(self, q):
                return []

        agent = Agent(cfg, client, Reg(), Mem(), None, None, lambda q: True,
                      speak_cb=lambda t: None, status_cb=lambda m: None)
        agent.handle("tell me about cats")
        return bodies

    def test_num_predict_cap_on_every_brain_call(self):
        bodies = self._run_brain()
        brain = [b for b in bodies if b.get("model") == "qwen3.5:2b"]
        assert brain
        for b in brain:
            assert b.get("options", {}).get("num_predict") == 300, b

    def test_no_think_soft_switch_in_system_prompt(self):
        bodies = self._run_brain()
        brain = [b for b in bodies if b.get("model") == "qwen3.5:2b"]
        sys = brain[0]["messages"][0]["content"]
        assert "/no_think" in sys
        # think:false is pinned wire-level in test_fastpath.py

    def test_system_prompt_language_rule(self):
        sp = system_prompt(["open_app"])
        assert "/no_think" in sp
        assert "SAME language" in sp
        assert "/no_think" not in system_prompt(["open_app"], no_think=False)


# ---------------------------------------------------------------- M5: hybrid model

class FakeUnloadClient:
    def __init__(self):
        self.unloads = []

    def unload(self, model):
        self.unloads.append(model)
        return True


class TestHybridSlots:
    def test_hybrid_three_lanes_are_two_models(self):
        # qwen3.5:2b serves llm AND vision: {decision,llm,vision} is legal
        f = FakeUnloadClient()
        m = SlotManager(f, "qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:2b")
        r = m.ensure(["decision", "llm", "vision"])
        assert r["ok"] is True
        assert f.unloads == []  # nothing to evict: only 2 distinct models

    def test_hybrid_single_lane_never_unloads_itself(self):
        f = FakeUnloadClient()
        m = SlotManager(f, "qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:2b")
        m.ensure(["llm"])
        assert f.unloads == ["qwen3.5:0.8b"]  # router evicted, brain kept

    def test_distinct_models_still_refuse_three(self):
        # frame condition: old 3-distinct-model policy unchanged
        f = FakeUnloadClient()
        m = SlotManager(f, "laya", "qwen3.5:2b", "moondream")
        r = m.ensure(["decision", "llm", "vision"])
        assert r["ok"] is False and r["error"] == "too_many_lanes"


class TestHybridVision:
    def _vision_client(self):
        calls = {"unload": [], "chat": []}

        class C:
            def unload(self, model):
                calls["unload"].append(model)
                return True

            def chat(self, model, messages, think=None, keep_alive="30m",
                     images=None, options=None):
                calls["chat"].append({"model": model, "keep_alive": keep_alive,
                                      "images": images, "options": options})
                return {"content": "a screen with a terminal"}

        return C(), calls

    def test_hybrid_no_swap_and_stays_warm(self):
        c, calls = self._vision_client()
        v = VisionLoop(c, "qwen3.5:2b", "qwen3.5:2b")
        r = v.look("b64png", "what is on screen?")
        assert r["ok"] and r["description"] == "a screen with a terminal"
        assert calls["unload"] == []          # no VRAM swap: same weights
        assert calls["chat"][0]["keep_alive"] == "30m"  # stays resident
        assert calls["chat"][0]["images"] == ["b64png"]
        # v12.2: num_ctx rides on vision calls too (image tokens eat the
        # same context window; localdive _payload pattern)
        assert calls["chat"][0]["options"] == {"num_predict": 300, "num_ctx": 8192}

    def test_distinct_eyes_still_swap(self):
        # frame condition: moondream-era behavior unchanged
        c, calls = self._vision_client()
        v = VisionLoop(c, "qwen3:4b", "moondream:latest")
        v.look("b64png", "what is on screen?")
        assert calls["unload"] == ["qwen3:4b"]
        assert calls["chat"][0]["keep_alive"] == 0
        # v12.2: distinct eyes send the same options shape as hybrid (the
        # expire-immediately contract above is what stays distinct-eyes)
        assert calls["chat"][0]["options"] == {"num_predict": 300, "num_ctx": 8192}


# ---------------------------------------------------------------- M6: Arabic chitchat

class TestArabicChitchat:
    @pytest.mark.parametrize("text", [
        "حلو", "salam", "shukran", "marhaba", "tamam", "اهلا", "شكراً", "كيفك",
    ])
    def test_arabic_smalltalk_is_chitchat(self, text):
        assert is_chitchat(text) is True

    @pytest.mark.parametrize("text", [
        "افتح فايرفوكس", "open firefox", "what time is it", "اكتب لي قصيدة",
    ])
    def test_real_requests_still_escalate(self, text):
        assert is_chitchat(text) is False

    def test_router_answers_arabic_on_chitchat_lane(self):
        class FakeClient:
            def chat(self, model, messages, think=None, keep_alive="30m",
                     options=None):  # v12.2: num_ctx rides on router calls
                return {"content": "تمام! مياو"}

        class FakeRegistry:
            class Tool:
                dangerous = False
            tools = {}

        r = DecisionRouter(FakeClient(), "qwen3.5:0.8b", FakeRegistry())
        d = r.decide("حلو")
        assert d["route"] == "chitchat"
        assert d["reply"] == "تمام! مياو"


# ---------------------------------------------------------------- M7: island

class TestIsland:
    def test_heard_text_shown_immediately(self):
        m = IslandModel()
        m.update("listening", 0.0, heard="open firefox")
        snap = m.snapshot(0.5)
        assert snap["visible"] is True
        assert snap["lines"][0] == 'you: "open firefox"'
        assert snap["lines"][1] == "listening…"

    def test_thinking_stays_visible_all_turn(self):
        m = IslandModel()
        m.update("thinking", 0.0, heard="write a poem")
        # a 60s CPU turn must not make the island vanish
        assert m.snapshot(60.0)["visible"] is True

    def test_speaking_shows_reply_tail_then_hides(self):
        m = IslandModel()
        m.update("speaking", 0.0, reply="Meow! " + "x" * 100)
        snap = m.snapshot(0.5)
        assert snap["visible"] is True
        assert snap["lines"][0] == "saying:"
        assert len(snap["lines"][1]) <= 65  # clamped tail
        assert m.snapshot(HIDE_AFTER_S + 1.0)["visible"] is False

    def test_idle_lingers_briefly_then_hides(self):
        m = IslandModel()
        m.update("idle", 0.0, heard="hi")
        assert m.snapshot(1.0)["visible"] is True   # brief grace: you read it
        assert m.snapshot(13.0)["visible"] is False  # then the island hides

    def test_lines_clamped_and_never_empty_strings(self):
        assert clamp_line("a" * 100) == "a" * 47 + "…"
        m = IslandModel()
        m.update("listening", 0.0, heard="word " * 40)
        snap = m.snapshot(0.1)
        assert all(l for l in snap["lines"])
        assert all(len(l) <= 60 for l in snap["lines"])

    def test_unknown_lane_ignored(self):
        m = IslandModel()
        m.update("banana", 0.0)
        assert m.lane == "idle"


# ---------------------------------------------------------------- M8: ambient life

class TestBehaviorScheduler:
    def _calm(self):
        b = BehaviorScheduler(rng=random.Random(42))
        b.note_activity(1000.0)
        return b

    def test_sit_after_four_minutes_calm(self):
        b = self._calm()
        assert b.tick(1000.0 + 241.0) == "sit_down"
        assert b.posture == "sit"

    def test_sleep_after_long_calm(self):
        b = self._calm()
        b.tick(1241.0)   # sit
        state = b.tick(1000.0 + 600.0)
        assert state == "sleep_down"
        assert b.posture == "asleep"

    def test_activity_wakes_and_resets(self):
        b = self._calm()
        b.tick(1241.0)
        b.tick(1600.0)
        assert b.posture == "asleep"
        b.note_activity(1601.0)
        assert b.posture == "stand"
        assert b.tick(1602.0) is None  # calm clock restarted

    def test_busy_suppresses_ambients(self):
        b = self._calm()
        b.note_busy(1001.0)
        for t in range(1002, 1400, 10):
            assert b.tick(float(t)) is None

    def test_ambient_fires_when_calm(self):
        b = BehaviorScheduler(rng=random.Random(7))
        b.note_activity(0.0)
        fired = {b.tick(float(t)) for t in range(0, 4000)}
        assert fired & {a.state for a in AMBIENTS}, "no ambient ever fired"

    def test_ambient_respects_cooldown(self):
        b = BehaviorScheduler(rng=random.Random(3))
        b.note_activity(0.0)
        played = []
        for t in range(0, 20000):
            s = b.tick(float(t))
            if s in {a.state for a in AMBIENTS}:
                played.append((s, t))
        # same ambient never replays inside its cooldown window
        for state, t in played:
            for state2, t2 in played:
                if state2 == state and t2 > t:
                    gap_s = (t2 - t) / 1.0
                    spec = next(a for a in AMBIENTS if a.state == state)
                    assert gap_s >= spec.cooldown_s - 200, (state, t, t2)


class TestStrollScheduler:
    def test_first_step_schedules_only(self):
        s = StrollScheduler(rng=random.Random(5))
        x, event = s.step(1000.0, 500, 1920, 200)
        assert event == "" and x == 500

    def test_walks_toward_target(self):
        s = StrollScheduler(rng=random.Random(5))
        s.step(1000.0, 500, 1920, 200)
        s.s.mode = "strolling"
        s.s.target_x = 900
        x, event = s.step(1000.04, 500, 1920, 200)
        assert event == "right" and x > 500

    def test_arrives_then_dwells_then_heads_home(self):
        s = StrollScheduler(rng=random.Random(5))
        s.step(1000.0, 500, 1920, 200)
        s.s.mode = "strolling"
        s.s.target_x = 503  # one 6px tick away: arrives this step
        x, event = s.step(1000.04, 500, 1920, 200)
        assert event == "arrived" and x == 503
        assert s.s.mode == "dwelling"
        s.s.dwell_until = 1000.0
        _x, event = s.step(1001.0, 503, 1920, 200)
        assert event == "left"  # home is 500 < 503

    def test_pause_pushes_next_stroll_out(self):
        s = StrollScheduler(rng=random.Random(5))
        s.step(1000.0, 500, 1920, 200)
        s.pause(1000.0)
        assert s.s.next_at == 1300.0  # 5min stay-put (dexter's rule)

    def test_clamps_to_screen(self):
        s = StrollScheduler(rng=random.Random(5))
        s.s.mode = "strolling"
        s.s.target_x = 1900  # beyond the right edge
        x, _ = s.step(1000.0, 1715, 1920, 200)
        assert x <= 1720  # screen_w - width


# ---------------------------------------------------------------- M9: options passthrough

class TestOllamaOptions:
    def test_chat_sends_options(self):
        bodies = []

        def req(url, body):
            bodies.append(body)
            return {"message": {"role": "assistant", "content": "ok"}}

        c = OllamaClient("http://x", request=req)
        c.chat("m", [{"role": "user", "content": "hi"}],
               options={"num_predict": 300})
        assert bodies[0]["options"] == {"num_predict": 300}

    def test_chat_omits_options_when_none(self):
        bodies = []

        def req(url, body):
            bodies.append(body)
            return {"message": {"role": "assistant", "content": "ok"}}

        c = OllamaClient("http://x", request=req)
        c.chat("m", [{"role": "user", "content": "hi"}])
        assert "options" not in bodies[0]

    def test_stream_sends_options(self):
        bodies = []

        def stream_req(url, body):
            bodies.append(body)
            return iter([{"message": {"role": "assistant", "content": "hi"},
                          "done": True}])

        c = OllamaClient("http://x", stream_request=stream_req)
        msg = c.stream_chat("m", [{"role": "user", "content": "hi"}],
                            options={"num_predict": 50})
        assert msg["content"] == "hi"
        assert bodies[0]["options"] == {"num_predict": 50}
        assert bodies[0]["stream"] is True
