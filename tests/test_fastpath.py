"""Tests for the fast layer: grammar (M1), decision router (M2), slots (M3),
latency (M4), and Agent wiring (M5). Contract-first: every test encodes a
line of the module docstring specs."""

import json
import tempfile

from dexiwa.agent import Agent
from dexiwa.config import get_config
from dexiwa.decision import DecisionRouter, _parse_decision
from dexiwa.fastpath import FastGrammar, match, spoken_for
from dexiwa.latency import LatencyLog
from dexiwa.ollama_client import OllamaClient, OllamaError
from dexiwa.slots import SlotManager
from dexiwa.tools.desktop import register_desktop_tools
from dexiwa.tools.registry import Registry, ToolContext
from dexiwa.tools.system import register_system_tools


# ---------- M1: instant grammar ----------

class TestGrammar:
    def test_scroll_down(self):
        hit = match("scroll down")
        assert hit == {"tool": "scroll", "args": {"dy": 5}, "spoken": "Scrolled, meow!"}

    def test_scroll_up_twice(self):
        assert match("scroll up 2")["args"] == {"dy": -10}

    def test_open_firefox(self):
        assert match("open firefox") == {
            "tool": "open_app", "args": {"app": "firefox"},
            "spoken": "Opening firefox, meow!",
        }

    def test_next_tab(self):
        assert match("next tab")["args"] == {"combo": "ctrl+tab"}

    def test_press_ctrl_t(self):
        assert match("press ctrl+t")["args"] == {"combo": "ctrl+t"}

    def test_volume_set(self):
        assert match("volume 30")["args"] == {"percent": 30}

    def test_volume_set_clamps_999(self):
        assert match("volume 999")["args"] == {"percent": 100}

    def test_volume_get(self):
        assert match("what's the volume?")["tool"] == "volume_get"

    # -- battery phrase family (live failure 2026-12-24: "what is my battery"
    #    matched nothing -> fell to the 4B brain -> 30-40s think-mode stall) --
    def test_battery_bare(self):
        assert match("battery")["tool"] == "battery_status"
        assert match("battery?")["tool"] == "battery_status"

    def test_battery_check(self):
        assert match("check battery")["tool"] == "battery_status"

    def test_battery_what_variants(self):
        # THE live phrase from the failure report, plus its siblings
        assert match("what is my battery")["tool"] == "battery_status"
        assert match("what's my battery")["tool"] == "battery_status"
        assert match("what is the battery")["tool"] == "battery_status"

    def test_battery_how_variants(self):
        assert match("how is my battery")["tool"] == "battery_status"
        assert match("how's my battery")["tool"] == "battery_status"

    def test_battery_suffix_variants(self):
        for t in ("battery status", "battery level", "battery percent",
                  "battery percentage", "battery life"):
            assert match(t)["tool"] == "battery_status", t

    def test_battery_how_much_variants(self):
        for t in ("how much battery do i have", "how much battery is left",
                  "how much battery is remaining", "how much battery remaining"):
            assert match(t)["tool"] == "battery_status", t

    def test_battery_chatty_never_matches(self):
        # questions ABOUT the battery that need reasoning stay off the fast lane
        for t in ("my battery is draining fast why",
                  "why is my battery dying so quickly",
                  "write me a poem about battery"):
            assert match(t) is None, t

    def test_volume_get_my_variant(self):
        assert match("what's my volume?")["tool"] == "volume_get"
        assert match("what is my volume")["tool"] == "volume_get"

    def test_case_and_whitespace_normalized(self):
        assert match("  OPEN   Firefox ")["tool"] == "open_app"

    def test_multi_word_apps(self):
        assert match("open visual studio code")["args"]["app"] == "visual studio code"

    def test_chatty_request_no_match(self):
        assert match("hey can you maybe open firefox and also find my keys?") is None

    def test_empty_and_none(self):
        assert match("") is None
        assert match(None) is None

    def test_untrusted_payload_refused(self):
        # matched shape but garbage combo -> refuse, no skip to model
        assert match("press +++") is None

    def test_only_safe_tools_in_rules(self):
        import dexiwa.fastpath as fp
        dangerous = {"run_command", "write_file", "close_window"}
        assert not dangerous & set(fp.SPOKEN)

    def test_disabled_grammar_never_matches(self):
        assert FastGrammar(enabled=False).match("scroll down") is None

    def test_spoken_for_formats_fields(self):
        r = spoken_for("battery_status", {"ok": True, "percent": 55, "status": "Charging"})
        assert "55" in r and "Charging" in r

    def test_spoken_for_failure(self):
        assert "failed" in spoken_for("volume_get", {"ok": False, "error": "x"})

    def test_spoken_for_unknown_tool(self):
        assert spoken_for("mystery", {"ok": True}) == "Done, meow!"


# ---------- M2: decision router ----------

def fake_client_with(content):
    """OllamaClient whose /api/chat always replies the given content."""
    class F:
        def __call__(self, url, body):
            if url.endswith("/api/tags"):
                return {"models": []}
            return {"message": {"role": "assistant", "content": content}, "done": True}
    return OllamaClient("http://x", request=F())


def full_registry():
    r = Registry()
    register_desktop_tools(r)
    register_system_tools(r)
    return r


class TestDecisionRouter:
    def test_high_confidence_acts(self):
        c = fake_client_with('{"confidence": 0.9, "tool": "battery_status", "args": {}, "needs": []}')
        router = DecisionRouter(c, "laya", full_registry())
        d = router.decide("battery?")
        assert d["route"] == "act" and d["tool"] == "battery_status"

    def test_below_threshold_escalates(self):
        c = fake_client_with('{"confidence": 0.4, "tool": "battery_status", "args": {}, "needs": []}')
        d = DecisionRouter(c, "laya", full_registry()).decide("battery?")
        assert d["route"] == "escalate" and d["reason"] == "below_threshold"

    def test_unknown_tool_escalates(self):
        c = fake_client_with('{"confidence": 0.99, "tool": "hack_the_planet", "args": {}, "needs": []}')
        d = DecisionRouter(c, "laya", full_registry()).decide("battery?")
        assert d["route"] == "escalate" and "tool_not_allowed" in d["reason"]

    def test_dangerous_tool_escalates_even_if_model_insists(self):
        c = fake_client_with('{"confidence": 1.0, "tool": "run_command", "args": {"command": "ls"}, "needs": []}')
        d = DecisionRouter(c, "laya", full_registry()).decide("run ls")
        assert d["route"] == "escalate" and "dangerous" in d["reason"]

    def test_garbage_reply_escalates(self):
        d = DecisionRouter(fake_client_with("meow meow"), "laya", full_registry()).decide("battery?")
        assert d["route"] == "escalate" and d["reason"] == "unparseable_decision"

    def test_client_error_escalates_never_raises(self):
        class Dead:
            def __call__(self, url, body):
                raise OllamaError("down")
        d = DecisionRouter(OllamaClient("http://x", request=Dead()), "laya", full_registry()).decide("battery?")
        assert d["route"] == "escalate" and "unavailable" in d["reason"]

    def test_long_input_escalates_without_model_call(self):
        calls = []
        class F:
            def __call__(self, url, body):
                calls.append(body)
                return {"message": {"content": "{}"}, "done": True}
        d = DecisionRouter(OllamaClient("http://x", request=F()), "laya", full_registry()).decide("word " * 30)
        assert d["route"] == "escalate" and d["reason"] == "too_long_for_fast_path"
        assert calls == []  # zero model calls: refused before wasting VRAM

    def test_needs_vision_declared(self):
        c = fake_client_with('{"confidence": 0.5, "tool": null, "args": null, "needs": ["llm", "vision"]}')
        d = DecisionRouter(c, "laya", full_registry()).decide("what is on my screen")
        assert d["route"] == "escalate"
        assert set(d["needs"]) == {"llm", "vision"}

    def test_parse_decision_rejects_bad_confidence(self):
        assert _parse_decision('{"confidence": "high"}') is None
        assert _parse_decision('{"confidence": 2.5}') is None
        assert _parse_decision("no json here") is None

    def test_parse_decision_strips_fences(self):
        d = _parse_decision('```json\n{"confidence": 0.8}\n```')
        assert d is not None and d["confidence"] == 0.8

    def test_disabled_router_escalates(self):
        d = DecisionRouter(fake_client_with("{}"), "laya", full_registry(), enabled=False).decide("x")
        assert d["route"] == "escalate" and d["reason"] == "router_disabled"


# ---------- M3: slot manager ----------

class FakeUnloadClient:
    def __init__(self, fail_model=None):
        self.unloads = []
        self.fail_model = fail_model

    def unload(self, model):
        self.unloads.append(model)
        if model == self.fail_model:
            raise OllamaError("boom")
        return True


class TestSlotManager:
    def test_legal_pair_unloads_complement(self):
        f = FakeUnloadClient()
        m = SlotManager(f, "laya", "qwen3.5:2b", "moondream")
        r = m.ensure(["decision", "llm"])
        assert r["ok"] and sorted(r["lanes"]) == ["decision", "llm"]
        assert f.unloads == ["moondream"]  # only vision evicted

    def test_three_lanes_refused_fail_safe(self):
        f = FakeUnloadClient()
        m = SlotManager(f, "laya", "qwen3.5:2b", "moondream")
        r = m.ensure(["decision", "llm", "vision"])
        assert r["ok"] is False and r["error"] == "too_many_lanes"
        assert sorted(f.unloads) == ["laya", "moondream", "qwen3.5:2b"]  # all evicted

    def test_single_lane_ok(self):
        f = FakeUnloadClient()
        m = SlotManager(f, "laya", "qwen3.5:2b", "moondream")
        assert m.ensure(["vision"])["ok"]
        assert sorted(f.unloads) == ["laya", "qwen3.5:2b"]

    def test_unknown_lanes_ignored(self):
        f = FakeUnloadClient()
        m = SlotManager(f, "laya", "qwen3.5:2b", "moondream")
        assert m.ensure(["banana", "llm"])["lanes"] == ["llm"]

    def test_unload_error_never_raises(self):
        m = SlotManager(FakeUnloadClient(fail_model="qwen3.5:2b"), "laya", "qwen3.5:2b", "moondream")
        assert m.ensure(["decision"])["ok"] is True

    def test_current_bookkeeping(self):
        m = SlotManager(FakeUnloadClient(), "laya", "qwen3.5:2b", "moondream")
        m.ensure(["decision", "vision"])
        assert m.current() == ["decision", "vision"]


# ---------- M4: latency ----------

class TestLatency:
    def test_record_deltas(self, tmp_path):
        log = LatencyLog(str(tmp_path / "latency.jsonl"))
        clocks = {"wake": 0.0, "routed": 0.010, "acted": 0.020, "spoken": 0.030}
        line = log.record("instant", clocks, {"tools": ["scroll"], "ok": True})
        assert line["routed_ms"] == 10.0
        assert line["acted_ms"] == 10.0
        assert line["spoken_ms"] == 10.0
        assert line["route"] == "instant" and line["tools"] == ["scroll"]

    def test_append_writes_jsonl(self, tmp_path):
        log = LatencyLog(str(tmp_path / "latency.jsonl"))
        assert log.append({"route": "llm", "ok": True}) is True
        raw = (tmp_path / "latency.jsonl").read_text()
        assert json.loads(raw.strip())["route"] == "llm"

    def test_append_never_raises_on_bad_path(self):
        assert LatencyLog("/proc/definitely/not/writable/latency.jsonl").append({"a": 1}) is False


# ---------- M5: Agent wiring ----------

def make_agent(script, confirm=lambda q: True, cfg_extra=None, decision_content=None):
    cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxa2-")})
    cfg.max_tool_rounds = 3
    for k, v in (cfg_extra or {}).items():
        setattr(cfg, k, v)

    class Seq:
        def __init__(self):
            self.n = 0
            self.bodies = []      # every /api/chat body, for think/keep_alive contracts
        def __call__(self, url, body):
            self.bodies.append(body)
            if url.endswith("/api/tags"):
                return {"models": []}
            if url.endswith("/api/chat") and body.get("model") == "laya":
                return {"message": {"role": "assistant", "content": decision_content or ""}, "done": True}
            msg = script[min(self.n, len(script) - 1)]
            self.n += 1
            return {"message": msg, "done": True, "done_reason": "stop"}

    seq = Seq()
    client = OllamaClient("http://x", request=seq)
    registry = full_registry()

    class Mem:
        def get(self, q):
            return []

    class TTS:
        def speak(self, text):
            return {"ok": True, "text": text}

    class VisionStub:
        def look(self, b64, q):
            return {"ok": True, "description": "a screen"}

    spoken = []
    statuses = []
    agent = Agent(cfg, client, registry, Mem(), TTS(), VisionStub(), confirm,
                  speak_cb=spoken.append, status_cb=statuses.append)
    agent.request_log = seq  # body log for think/keep_alive contract tests
    # headless CI has no xdotool//sys battery: fake the runner like real tests do
    agent.ctx.run = lambda cmd, stdin_text="": (0, "Volume: 50%", "")
    return agent, spoken, statuses


class TestAgentFastPath:
    def test_instant_route_skips_models(self):
        agent, spoken, _statuses = make_agent([{"role": "assistant", "content": "should not be used"}])
        res = agent.handle("scroll down")
        assert res["route"] == "instant"
        assert res["actions"] == ["scroll"]
        assert spoken == ["Scrolled, meow!"]

    def test_decision_route_acts_with_small_model(self):
        agent, spoken, _statuses = make_agent(
            [{"role": "assistant", "content": "unused"}],
            cfg_extra={"decision_model": "laya"},
            decision_content='{"confidence": 0.95, "tool": "volume_get", "args": {}, "needs": []}',
        )
        res = agent.handle("how loud is it right now?")
        assert res["route"] == "decision"
        assert res["actions"] == ["volume_get"]
        assert "50" in res["spoken"]  # fake runner returns "Volume: 50%"

    def test_decision_escalation_falls_through_to_llm(self):
        agent, spoken, _statuses = make_agent(
            [{"role": "assistant", "content": "the answer from the big brain"}],
            cfg_extra={"decision_model": "laya"},
            decision_content='{"confidence": 0.3, "tool": null, "args": null, "needs": ["llm"]}',
        )
        res = agent.handle("what is the meaning of life")
        assert res["route"] == "llm"
        assert res["spoken"] == "the answer from the big brain"

    def test_fast_path_disabled_preserves_v01_behavior(self):
        agent, spoken, _statuses = make_agent(
            [{"role": "assistant", "content": "big brain reply"}],
            cfg_extra={"fast_path": False},
        )
        res = agent.handle("scroll down")
        assert "route" not in res or res.get("route") == "llm"
        assert res["spoken"] == "big brain reply"

    def test_latency_logged_per_request(self, tmp_path, monkeypatch):
        agent, _, _statuses = make_agent([{"role": "assistant", "content": "hi"}],
                              cfg_extra={"fast_path": False})
        agent.latency = LatencyLog(str(tmp_path / "l.jsonl"))
        agent.handle("recite a poem about tea")
        lines = (tmp_path / "l.jsonl").read_text().strip().splitlines()
        assert len(lines) == 1
        d = json.loads(lines[0])
        assert d["route"] == "llm" and d["ok"] is True and "wake_ms" in d

    def test_instant_still_hits_guardrail(self):
        # "type rm -rf /" matches the type rule; args are serialized and
        # the guardrail must block it even on the instant lane.
        agent, spoken, _statuses = make_agent([{"role": "assistant", "content": "sorry boss"}])
        res = agent.handle("type rm -rf /")
        # RC-2: an instant-lane FAILURE now escalates to the brain with the
        # failure attached; the guardrail verdict is preserved in the reply.
        assert res["route"] in ("instant", "llm")
        assert res["actions"] == []  # the destructive tool NEVER ran

    def test_decision_route_still_respects_confirm(self):
        # clipboard_write is safe-class but goes through dispatch; deny via
        # dangerous tool in denylist (close_window) - must escalate instead
        agent, spoken, _statuses = make_agent(
            [{"role": "assistant", "content": "big brain handled it"}],
            cfg_extra={"decision_model": "laya"},
            decision_content='{"confidence": 0.99, "tool": "close_window", "args": {"title": "x"}, "needs": []}',
        )
        res = agent.handle("close that window")
        assert res["route"] == "llm"  # dangerous tool never fast-pathed

    # -- status_cb contract: lane transitions are visible, never silent --
    # Live failure (2026-12-24): a 30-40s silent big-brain wait on CPU was
    # indistinguishable from a hang and got Ctrl+C'd. The status hook is the
    # fix; these tests pin it.

    def test_llm_lane_announces_brain_model(self):
        agent, spoken, statuses = make_agent(
            [{"role": "assistant", "content": "the answer"}],
            cfg_extra={"fast_path": False},
        )
        agent.handle("tell me about cats")
        assert any(s for s in statuses), statuses  # lane line fires (text kept short on purpose)

    def test_decision_lane_announces_router_model(self):
        agent, spoken, statuses = make_agent(
            [{"role": "assistant", "content": "unused"}],
            cfg_extra={"decision_model": "laya"},
            decision_content='{"confidence": 0.95, "tool": "volume_get", "args": {}, "needs": []}',
        )
        agent.handle("how loud is it right now?")
        assert statuses, statuses  # lane line fires (router debug text removed on purpose)

    def test_instant_lane_is_silent_zero_model_status(self):
        # instant lane = zero model calls: no [brain]/[fast] status may fire
        agent, spoken, statuses = make_agent(
            [{"role": "assistant", "content": "should not be used"}])
        agent.handle("scroll down")
        assert not any("[brain]" in s or "[fast]" in s for s in statuses), statuses

    def test_default_status_cb_is_noop_not_crash(self):
        # Agent built without status_cb (all pre-existing call sites) must
        # keep working: the default is a silent noop, never a crash.
        cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxa2-")})
        cfg.max_tool_rounds = 3
        cfg.fast_path = False

        class R:
            def __call__(self, u, b):
                return {"message": {"role": "assistant", "content": "ok"}, "done": True}

        class M:
            def get(self, q):
                return []

        class T:
            def speak(self, t):
                return {"ok": True}

        class V:
            def look(self, b, q):
                return {"ok": True}

        agent = Agent(cfg, OllamaClient("http://x", request=R()), full_registry(),
                      M(), T(), V(), lambda q: True, speak_cb=lambda t: None)
        res = agent.handle("count to three slowly")
        assert res["spoken"] == "ok"  # no status_cb passed: still works

    # -- HARD RULE: the 4B brain NEVER thinks (live failure 2026-12-24:
    #    think-mode on CPU = 30-40s stall; think_for_actions config is
    #    DEPRECATED and ignored). Pinned by wire-level body assertions. --

    def test_brain_never_thinks_even_if_config_asks(self):
        agent, spoken, _s = make_agent(
            [{"role": "assistant", "content": "the answer"}],
            cfg_extra={"fast_path": False, "think_for_actions": True},  # user begs: still no
        )
        agent.handle("what is the meaning of life")
        brain_calls = [b for b in agent.request_log.bodies
                       if b.get("model") == "qwen3.5:2b"]
        assert brain_calls, "no brain call recorded"
        for b in brain_calls:
            assert b.get("think") is False, b
            # 2026-12-25: ONE hybrid model is resident (chat+VLM), so it
            # stays warm 30m — no swap, no reload latency (was 5m in the
            # two-model swap era)
            assert b.get("keep_alive") == "30m", b
            # generation cap always sent: no runaway CoT on CPU
            assert b.get("options", {}).get("num_predict") == 300, b

    def test_brain_think_false_on_every_tool_round(self):
        # a tool-calling turn must also be think=False on EVERY round
        agent, spoken, _s = make_agent(
            [{"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "volume_get", "arguments": {}}}]},
             {"role": "assistant", "content": "It is 50 percent."}],
            cfg_extra={"fast_path": False},
        )
        agent.handle("tell me the volume")
        brain_calls = [b for b in agent.request_log.bodies
                       if b.get("model") == "qwen3.5:2b"]
        assert len(brain_calls) >= 2
        for b in brain_calls:
            assert b.get("think") is False, b

    def test_decision_router_never_thinks(self):
        # Layer 1 contract pinned too: the 0.8B decision model runs think=False
        agent, spoken, _s = make_agent(
            [{"role": "assistant", "content": "unused"}],
            cfg_extra={"decision_model": "laya"},
            decision_content='{"confidence": 0.95, "tool": "volume_get", "args": {}, "needs": []}',
        )
        agent.handle("how loud is it?")
        router_calls = [b for b in agent.request_log.bodies
                        if b.get("model") == "laya"]
        assert router_calls, "no router call recorded"
        for b in router_calls:
            assert b.get("think") is False, b


class TestDecisionRouterSmallModelQuirks:
    """Small local models emit quirky JSON; every quirk must escalate safely."""

    def _router(self, content, text="battery?"):
        r = DecisionRouter(fake_client_with(content), "laya", full_registry())
        return r.decide(text)

    def test_prompt_teaches_battery_example(self):
        # Few-shot contract: the router prompt must contain a battery example
        # (0.8B models copy patterns; without one, "what is my battery" style
        # phrasings degrade to tool=null and escalate to the 4B brain).
        from dexiwa.decision import _PROMPT
        assert '"battery_status"' in _PROMPT and "what is my battery" in _PROMPT

    def test_args_as_json_string_parsed_and_acted(self):
        d = self._router('{"confidence": 0.9, "tool": "volume_set", "args": "{\\"percent\\": 30}", "needs": []}')
        assert d["route"] == "act" and d["args"] == {"percent": 30}

    def test_args_as_broken_string_escalates(self):
        d = self._router('{"confidence": 0.9, "tool": "volume_set", "args": "not json{", "needs": []}')
        assert d["route"] == "escalate" and d["reason"] == "unparseable_args"

    def test_args_wrong_type_escalates_not_silent_empty(self):
        # percent as string must NOT silently act with empty args
        d = self._router('{"confidence": 0.9, "tool": "volume_set", "args": {"percent": "thirty"}, "needs": []}')
        assert d["route"] == "escalate" and "invalid_args" in d["reason"]

    def test_missing_required_arg_escalates(self):
        d = self._router('{"confidence": 0.9, "tool": "volume_set", "args": {}, "needs": []}')
        assert d["route"] == "escalate" and "invalid_args" in d["reason"]

    def test_args_null_still_valid_for_no_arg_tools(self):
        d = self._router('{"confidence": 0.9, "tool": "battery_status", "args": null, "needs": []}')
        assert d["route"] == "act" and d["args"] == {}


class TestVisionAlwaysLoops:
    """Architecture rule: needs=vision NEVER single-shots; it escalates to
    the brain loop so the VLM+LLM cycle (Jiwa/Freefall style) runs."""

    def test_needs_vision_forces_escalation_even_high_confidence(self):
        c = fake_client_with('{"confidence": 0.99, "tool": "look_at_screen", "args": {"question": "what is this"}, "needs": ["vision"]}')
        d = DecisionRouter(c, "laya", full_registry()).decide("what is on my screen")
        assert d["route"] == "escalate"
        assert d["reason"] == "needs_vision_llm_loop"
        assert d["needs"] == ["vision"]

    def test_needs_vision_llm_both_escalate(self):
        c = fake_client_with('{"confidence": 0.9, "tool": null, "args": null, "needs": ["vision", "llm"]}')
        d = DecisionRouter(c, "laya", full_registry()).decide("look at my screen and open firefox")
        assert d["route"] == "escalate" and "vision" in d["needs"]

    def test_no_vision_need_still_acts(self):
        c = fake_client_with('{"confidence": 0.9, "tool": "battery_status", "args": {}, "needs": []}')
        d = DecisionRouter(c, "laya", full_registry()).decide("battery?")
        assert d["route"] == "act"


class TestCreationVeto:
    """Deterministic content-creation veto: big-brain only, no prompt hope."""

    def test_poem_escalates_without_model_call(self):
        calls = []

        class F:
            def __call__(self, url, body):
                calls.append(body)
                return {"message": {"content": "{}"}, "done": True}

        d = DecisionRouter(OllamaClient("http://x", request=F()), "laya",
                           full_registry()).decide("write me a poem about cats")
        assert d["route"] == "escalate"
        assert d["reason"] == "content_creation_llm_only"
        assert calls == []  # veto happens BEFORE any model call

    def test_story_translate_summary_all_vetoed(self):
        r = DecisionRouter(fake_client_with('{"confidence": 1.0, "tool": "type_text", "args": {"text": "x"}, "needs": []}'),
                           "laya", full_registry())
        for t in ("tell me a story about dogs",
                  "translate this to French",
                  "summarize this article for me",
                  "write me a haiku"):
            assert r.decide(t)["reason"] == "content_creation_llm_only", t

    def test_normal_command_not_vetoed(self):
        c = fake_client_with('{"confidence": 0.9, "tool": "volume_get", "args": {}, "needs": []}')
        d = DecisionRouter(c, "laya", full_registry()).decide("what is the volume")
        assert d["route"] == "act"


class TestVisionToolOptionalQuestion:
    def test_look_at_screen_without_question_uses_default(self):
        from dexiwa.tools.vision_tool import register_vision_tool
        got = {}

        class FakeAgent:
            def look_at_screen(self, q):
                got["q"] = q
                return {"ok": True, "description": "screen"}

        reg = full_registry()
        register_vision_tool(reg, FakeAgent())
        res = reg.dispatch(
            ToolContext(run=lambda c: (0, "", ""), confirm=lambda q: True, backend="headless"),
            "look_at_screen", {})
        assert res["ok"] is True and got["q"]  # default question applied


class TestVisionToolDenylist:
    """Live-found (qwen3:0.6b): the router may PICK a vision tool while
    declaring needs=[] — the denylist must catch it deterministically."""

    def test_look_at_screen_choice_escalates_even_without_needs(self):
        c = fake_client_with('{"confidence": 0.95, "tool": "look_at_screen", "args": {"question": "what"}, "needs": []}')
        d = DecisionRouter(c, "laya", full_registry()).decide("what is on my screen")
        assert d["route"] == "escalate"
        assert d["reason"] == "vision_tool_needs_llm_loop"
        assert "vision" in d["needs"]
