"""v24 — the hands lane + the honest google round, pinned.

THE LIVE LOG (the user's box, 2027-01-01, running v23):
1. "now click on the searchbar and type youtube.com" -> [route] llm
   (max rounds) 169685 ms, tools=read_elements,list_windows,read_elements,
   look_at_screen,web_search,dexter_click,list_windows,type_text. Every
   cloud provider was failing exactly when ground control was needed
   (groq free-tier window / WAF, google 400, cloudflare empty stream), so
   the LOCAL 2B fallback carried the turn and flailed: dexter_click({})
   with NO arguments ("invalid_args: args: missing required 'target'"),
   read_elements against a Firefox that publishes no AT-SPI tree, and the
   final insult -- the 2B typed ITS OWN greeting into the window:
   type_text("Hello! How can I help you today?").

2. The google 400 text changed under v22's signature fix: "Please ensure
   that function call turn comes immediately after a user turn or after a
   function respons" -- a STRUCTURE rejection, not a signature one. Two
   wire shapes violate Gemini's compat rules: (a) the history window can
   START mid-round (history[-max_history_turns:] and the ctx trim strand
   an assistant/tool head), and (b) the 2B's echo reply carries content
   AND tool_calls in ONE assistant turn, which Gemini cannot map to its
   functionCall parts.

THE FIXES UNDER TEST (all deterministic, offline -- the reference reading:
freefall runner.rs:336-343 instant commands, lines.rs:130 bad_command
errors; autumn brain.rs AT_ONCE; jiwa commands.js validate-before-input):
- hands_lane.parse_hands_steps: a PURE ground-control sentence parses to
  steps; anything else returns None and the brain plans it (v23 law);
- Agent Layer 0c: the live phrase runs click -> type with ZERO model
  calls (a client whose script is empty fails loudly if touched), and a
  failing hands step RC-2 escalates to the brain naming what already ran;
- the typing-echo veto: a reply whose own content IS the type_text text
  is refused deterministically -- the tool is never dispatched;
- _sanitize_openai_history: the stranded head re-bases to the first user
  turn (a leading system survives); google strips the text of a mixed
  content+tool_calls turn; EVERY unsigned call of a multi-call turn
  carries the documented dummy signature (v22 stamped only call #1);
- _trim_history_to_budget: the window is snapped back to a user turn;
- invalid_args tool failures tell the model what the tool needs.
"""

from __future__ import annotations

import sys
import tempfile

import pytest

sys.path.insert(0, ".")

from dexiwa.agent import Agent
from dexiwa.brain_router import _sanitize_openai_history
from dexiwa.config import get_config
from dexiwa.hands_lane import parse_hands_steps
from dexiwa.ollama_client import OllamaClient
from dexiwa.tools.registry import Registry


class FakeOllama:
    """Scripted /api/chat responder (the test_agent_loop shape)."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, url, body):
        self.calls.append((url, body))
        if url.endswith("/api/tags"):
            return {"models": [{"name": "qwen3.5:2b"}]}
        msg = self.script.pop(0)
        return {"message": msg, "done": True, "done_reason": "stop"}

    def __call_stream__(self, url, body):
        self.calls.append((url, body))
        msg = self.script.pop(0)
        content = str(msg.get("content") or "")
        for tok in content.split(" "):
            if tok:
                yield {"message": {"role": "assistant", "content": tok + " "},
                       "done": False}
        if msg.get("tool_calls"):
            yield {"message": {"role": "assistant",
                               "tool_calls": msg["tool_calls"]},
                   "done": False}
        yield {"message": {"role": "assistant", "content": ""},
               "done": True, "done_reason": "stop"}


class Mem:
    def get(self, q):
        return []


class TTS:
    def speak(self, text):
        return {"ok": True, "text": text}


class VisionStub:
    def look(self, b64, q):
        return {"ok": True, "description": "a screen"}


def _mk_tool(fn):
    return fn


def hands_agent(script, tools):
    """An Agent with a recording registry; empty script = the brain must
    NEVER be touched (FakeOllama raises IndexError on any brain call)."""
    cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxh-")})
    cfg.max_tool_rounds = 4
    cfg.decision_model = ""   # router off: these tests pin the other lanes
    fake = FakeOllama(script)
    client = OllamaClient("http://x", request=fake)
    registry = Registry()
    for name, schema, fn in tools:
        registry.register(name, f"test {name}", schema, fn)
    spoken = []
    agent = Agent(cfg, client, registry, Mem(), TTS(), VisionStub(),
                  lambda q: True, speak_cb=spoken.append)
    return agent, fake, spoken


# --------------------------------------------- 1. the hands parser

class TestParseHands:
    def test_the_live_phrase(self):
        steps = parse_hands_steps(
            "now click on the searchbar and type youtube.com")
        # v25: the searchbar type SUBMITS (jiwa's newline law) — the
        # enter step is appended deterministically
        assert steps is not None and len(steps) == 3
        assert steps[0]["tool"] == "uitars_click"
        assert steps[0]["args"]["target"] == "the searchbar"
        assert steps[1]["tool"] == "type_text"
        assert steps[1]["args"]["text"] == "youtube.com"
        assert steps[2]["tool"] == "press_key"
        assert steps[2]["args"]["combo"] == "enter"

    def test_single_click_is_hands(self):
        steps = parse_hands_steps("click the search box")
        assert steps and steps[0]["tool"] == "uitars_click"
        assert steps[0]["args"]["target"] == "the search box"

    @pytest.mark.parametrize("text", [
        "click the searchbar and then type youtube.com and press enter",
        "click the url bar and type archlinux.org",
        "open firefox and click the url bar",
        "please click the searchbar and type youtube.com",
        "click the searchbar and scroll down",
    ])
    def test_hands_sequences(self, text):
        steps = parse_hands_steps(text)
        assert steps is not None and len(steps) >= 2
        assert all(s["tool"] in ("uitars_click", "type_text", "press_key",
                                "scroll", "open_app") for s in steps)

    @pytest.mark.parametrize("text", [
        "open firefox and search for arch linux wallpaper",  # v23 law: brain
        "what is my battery",
        "click the button and read the page",       # read: not a hands verb
        "click the thing and tell me what it says",
        "type hello",                               # single: fastpath owns
        "scroll down",                               # single: fastpath owns
        "",
        "open firefox and play lofi music",         # play: not hands
    ])
    def test_not_hands(self, text):
        assert parse_hands_steps(text) is None

    def test_unsafe_press_refuses_the_lane(self):
        # fastpath's own _combo_args veto: the unsafe combo can never ride
        # the deterministic lane (jiwa validate-before-input)
        assert parse_hands_steps("click the box and press rm -rf") is None

    def test_type_place_clause_dropped(self):
        steps = parse_hands_steps(
            "click the searchbar and type youtube.com into the search bar")
        assert steps[1]["args"]["text"] == "youtube.com"

    def test_past_forms_for_the_spoken_summary(self):
        steps = parse_hands_steps("click the searchbar and type youtube.com")
        assert steps[0]["past"].startswith("clicked")
        assert steps[1]["past"].startswith("typed")


# --------------------------------- 2. the agent hands lane (zero model)

class TestHandsLaneAgent:
    def _recording_registry(self):
        ran = []

        def click(ctx, args):
            ran.append(("uitars_click", args["target"]))
            return {"ok": True, "clicked": [120, 44], "target": args["target"],
                    "via": "uitars"}

        def type_text(ctx, args):
            ran.append(("type_text", args["text"]))
            return {"ok": True, "typed_chars": len(args["text"]),
                    "via": "portal"}

        def press_key(ctx, args):
            ran.append(("press_key", args["combo"]))
            return {"ok": True, "combo": args["combo"], "via": "portal"}

        return ran, [
            ("uitars_click",
             {"type": "object",
              "properties": {"target": {"type": "string", "minLength": 2}},
              "required": ["target"], "additionalProperties": False},
             click),
            ("type_text",
             {"type": "object",
              "properties": {"text": {"type": "string", "minLength": 1}},
              "required": ["text"], "additionalProperties": False},
             type_text),
            ("press_key",
             {"type": "object",
              "properties": {"combo": {"type": "string", "minLength": 1}},
              "required": ["combo"], "additionalProperties": False},
             press_key),
        ]

    def test_live_phrase_zero_model_calls(self):
        ran, tools = self._recording_registry()
        agent, fake, spoken = hands_agent([], tools)
        out = agent.handle("now click on the searchbar and type youtube.com")
        assert out["route"] == "hands"
        # v25: the enter step is appended (searchbar submission law)
        assert out["actions"] == ["uitars_click", "type_text", "press_key"]
        # both hands ran, in order, and the brain was never asked
        assert ran == [("uitars_click", "the searchbar"),
                       ("type_text", "youtube.com"),
                       ("press_key", "enter")]
        assert fake.calls == []
        # the spoken summary tells the user exactly what happened
        assert any("clicked" in s and "typed" in s for s in spoken)

    def test_hands_failure_rc2_escalates_with_what_ran(self):
        # only type_text registered: the uitars_click step fails
        # (llama-server down => unknown_tool) and the brain inherits the
        # REST of the plan plus the completed-steps note
        ran = []

        def type_text(ctx, args):
            ran.append(("type_text", args["text"]))
            return {"ok": True, "typed_chars": len(args["text"])}

        tools = [("type_text",
                  {"type": "object",
                   "properties": {"text": {"type": "string", "minLength": 1}},
                   "required": ["text"], "additionalProperties": False},
                  type_text)]
        agent, fake, _ = hands_agent(
            [{"role": "assistant", "content": "I planned the rest, meow."}],
            tools)
        out = agent.handle("click the searchbar and type youtube.com")
        assert out["route"] == "llm"
        # the failure note rode into the brain's user turn
        users = [m for m in agent.history if m.get("role") == "user"]
        assert any("my hands lane" in str(m.get("content")) for m in users)
        assert any("uitars_click" in str(m.get("content")) for m in users)
        # the surviving step never ran: the brain (scripted text-only)
        # inherited it as REMAINING work, not as done
        assert ("type_text", "youtube.com") not in ran
        assert out["actions"][0] == "uitars_click"  # the failed attempt


# ------------------------------------------- 3. the typing-echo veto

class TestEchoVeto:
    def test_model_typing_its_own_reply_is_vetoed(self):
        ran = []

        def type_text(ctx, args):
            ran.append(args["text"])
            return {"ok": True, "typed_chars": len(args["text"])}

        tools = [("type_text",
                  {"type": "object",
                   "properties": {"text": {"type": "string", "minLength": 1}},
                   "required": ["text"], "additionalProperties": False},
                  type_text)]
        script = [
            # the live shape: greeting text riding a type_text call for
            # the same text (the 2B fallback, 2027-01-01)
            {"role": "assistant", "content": "Hello! How can I help you today?",
             "tool_calls": [{"function": {"name": "type_text",
                                          "arguments": {"text":
                                          "Hello! How can I help you today?"}}}]},
            {"role": "assistant", "content": "I could not type that, meow."},
        ]
        agent, _, _ = hands_agent(script, tools)
        out = agent.handle("please write hello world in the notepad")
        # the typing tool NEVER dispatched the model's own text
        assert "Hello! How can I help you today?" not in ran
        assert any("[veto:" in str(m.get("content"))
                   for m in agent.history if m.get("role") == "tool")
        assert out["route"] == "llm"

    def test_user_asked_text_still_types(self):
        ran = []

        def type_text(ctx, args):
            ran.append(args["text"])
            return {"ok": True, "typed_chars": len(args["text"])}

        tools = [("type_text",
                  {"type": "object",
                   "properties": {"text": {"type": "string", "minLength": 1}},
                   "required": ["text"], "additionalProperties": False},
                  type_text)]
        script = [
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "type_text",
                                          "arguments": {"text": "hello world"}}}]},
            {"role": "assistant", "content": "typed it, meow"},
        ]
        agent, _, _ = hands_agent(script, tools)
        agent.handle("please type hello world in the notepad")
        assert ran == ["hello world"]  # the user's text passes untouched


# -------------------------------- 4. the google structural fixes

class TestSanitizeHistory:
    def test_stranded_head_rebases_to_user(self):
        msgs = [
            {"role": "assistant",
             "tool_calls": [{"function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "content": "r", "tool_name": "t"},
            {"role": "user", "content": "hi"},
            {"role": "assistant",
             "tool_calls": [{"function": {"name": "t2", "arguments": "{}"}}]},
            {"role": "tool", "content": "r2", "tool_name": "t2"},
        ]
        out = _sanitize_openai_history(msgs)
        assert out[0]["role"] == "user"
        # the surviving round is still a valid call->response pair
        assert out[1]["role"] == "assistant"
        assert out[2]["role"] == "tool"
        assert out[2]["tool_call_id"] == out[1]["tool_calls"][0]["id"]

    def test_leading_system_survives_the_rebase(self):
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "tool", "content": "orphan", "tool_name": "t"},
            {"role": "user", "content": "hi"},
        ]
        out = _sanitize_openai_history(msgs)
        assert out[0]["role"] == "system"
        assert out[1]["role"] == "user"
        assert len(out) == 2

    def test_window_starting_on_user_is_untouched(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo"}]
        out = _sanitize_openai_history(msgs)
        assert [m["role"] for m in out] == ["user", "assistant"]

    def test_google_drops_text_of_mixed_turn(self):
        mixed = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "I will click now",
             "tool_calls": [{"function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "content": "r", "tool_name": "t"},
        ]
        g = _sanitize_openai_history(mixed, google=True)
        assert "content" not in g[1]          # the calls ARE the turn
        p = _sanitize_openai_history(mixed, google=False)
        assert p[1].get("content") == "I will click now"  # local keeps text

    def test_every_unsigned_call_gets_the_dummy(self):
        two = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "open_app", "arguments": "{}"}},
                {"function": {"name": "web_search", "arguments": "{}"}}]},
            {"role": "tool", "content": "ra", "tool_name": "open_app"},
            {"role": "tool", "content": "rb", "tool_name": "web_search"},
        ]
        g = _sanitize_openai_history(two, google=True)
        calls = g[1]["tool_calls"]
        assert len(calls) == 2
        # v22 stamped only call #1; the live multi-call turn left #2 unsigned
        for c in calls:
            assert c["extra_content"]["google"]["thought_signature"] == \
                "skip_thought_signature_validator"

    def test_signed_call_is_never_overwritten(self):
        signed = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "tool_calls": [
                {"id": "x1",
                 "extra_content": {"google": {"thought_signature": "sig"}},
                 "function": {"name": "a", "arguments": "{}"}},
                {"function": {"name": "b", "arguments": "{}"}}]},
            {"role": "tool", "content": "ra", "tool_name": "a"},
            {"role": "tool", "content": "rb", "tool_name": "b"},
        ]
        g = _sanitize_openai_history(signed, google=True)
        calls = g[1]["tool_calls"]
        assert calls[0]["extra_content"]["google"]["thought_signature"] == "sig"
        assert "extra_content" in calls[1]      # the unsigned sibling covered


# ------------------------------ 5. the ctx trim never strands a head

class TestTrimSnap:
    def test_trim_snaps_to_a_user_turn(self):
        def noop(ctx, args):
            return {"ok": True}

        agent, _, _ = hands_agent(
            [{"role": "assistant", "content": "ok"}],
            [("uitars_click",
              {"type": "object",
               "properties": {"target": {"type": "string", "minLength": 2}},
               "required": ["target"], "additionalProperties": False},
              noop)])
        agent.history = [
            {"role": "assistant", "content": "old final"},
            {"role": "tool", "content": "old tool", "tool_name": "x"},
            {"role": "user", "content": "current"},
            {"role": "assistant", "content": "current final"},
        ]
        agent._trim_history_to_budget()
        assert agent.history[0]["role"] == "user"
        assert len(agent.history) == 2


# ------------------------ 6. invalid_args tells the model what it needs

class TestInvalidArgsHint:
    def test_missing_target_names_the_required_field(self):
        ran = []

        def grab(ctx, args):
            ran.append(args)
            return {"ok": True}

        tools = [("grab",
                  {"type": "object",
                   "properties": {"target": {"type": "string", "minLength": 2}},
                   "required": ["target"], "additionalProperties": False},
                  grab)]
        script = [
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "grab",
                                          "arguments": {}}}]},
            {"role": "assistant", "content": "recovered, meow"},
        ]
        agent, _, _ = hands_agent(script, tools)
        agent.handle("please grab the thing")
        # freefall's bad_command law: the failure NAMES the missing field
        tool_msgs = [m for m in agent.history if m.get("role") == "tool"]
        assert tool_msgs
        assert any("this tool needs: target" in str(m.get("content"))
                   for m in tool_msgs)
        assert ran == []  # the invalid call was never executed
