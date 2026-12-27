"""Contract tests for the 2026-12-25 live-failure fixes (headless).

Covers three live root causes from the user's Arch log:
1. Crash: cat.py drawText(QRect, str) — no such PyQt6 overload; the first
   bubble draw raised TypeError in paintEvent and core-dumped the app.
   Contract: _draw_bubble renders without raising (real QPainter, offscreen).
2. Reasoning spoken aloud: qwen3 with think=False still emits untagged CoT
   ("Okay, the user said ..."), which was (a) spoken live as the first
   streamed sentence and (b) spoken in full as the final reply.
   Contracts: prompts.final_answer extracts only the answer; the stream
   gate never speaks before a CoT terminator.
3. "hello" woke the big brain for minutes: no chitchat lane existed.
   Contracts: decision.is_chitchat gate; DecisionRouter chitchat route;
   Agent.handle speaks the chitchat reply without any brain call.
"""

from __future__ import annotations

import time

import pytest

from dexiwa.decision import DecisionRouter, is_chitchat
from dexiwa.prompts import final_answer, strip_thinking

# ---------------------------------------------------------------- M2: final_answer

COT_REPLY = (
    'Okay, the user said "Hello, hello, Dex. Hello, Dex." So they\'re '
    "greeting me. As DEXIWA, a playful purple AI cat, I need to respond "
    'warmly and briefly. The reply should be something like "Meow! Hello '
    'there, human!"\n\nMeow! Hello! What\'s up?'
)
ANSWER = "Meow! Hello! What's up?"


class TestFinalAnswer:
    def test_untagged_cot_removed(self):
        assert final_answer(COT_REPLY) == ANSWER

    def test_clean_answer_unchanged(self):
        assert final_answer("Meow! Hello!") == "Meow! Hello!"

    def test_tagged_thinking_removed(self):
        assert final_answer("<think" + "> long thought </think" + "> Meow!") == "Meow!"

    def test_unterminated_thinking_removed(self):
        assert final_answer("<think" + "> still going") == ""

    def test_empty(self):
        assert final_answer("") == ""

    def test_none_is_safe(self):
        assert final_answer(None) == ""

    def test_no_deliberation_unchanged(self):
        # a genuine multi-paragraph answer contains no deliberation markers
        text = "Roses are red.\n\nViolets are blue."
        assert final_answer(text) == "Roses are red. Violets are blue."

    def test_deliberation_then_multiline_answer(self):
        text = "Okay, the user wants a poem. I should write one.\n\nRoses are red."
        assert final_answer(text) == "Roses are red."

    def test_never_raises_random(self):
        # property-ish: no crash and always a str for nasty inputs
        for t in ["?", "...\n\n...", "<think<<think</think</think x",
                  "\n\n\n", "…", "¶" * 900 + "\n\n" + "hi"]:
            assert isinstance(final_answer(t), str)

    def test_deliberation_markers_are_the_split(self):
        # the marker words themselves define the boundary (spec vocabulary)
        for marker in ["the user said", "the reply should", "I need to",
                       "let me", "As DEXIWA"]:
            text = f"Prefix. {marker} something.\n\nThe answer."
            assert final_answer(text) == "The answer.", marker


# ---------------------------------------------------------------- M3: stream gate

def _make_agent():
    """Minimal real Agent with fake client/registry — no Qt, no audio."""
    from dexiwa.agent import Agent

    class FakeClient:
        def __init__(self):
            self.stream_calls = 0

        def chat(self, model, messages, think=None, keep_alive="30m"):
            return {"content": ""}

        def stream_chat(self, model, messages, tools=None, think=None,
                        keep_alive="30m", on_text=None, options=None):
            self.stream_calls += 1
            deltas = [
                'Okay, the user said "hello." I need to respond warmly.',
                "\n\n",
                "Meow! Hello! What's up?",
            ]
            for d in deltas:
                if on_text:
                    on_text(d)
            return {"role": "assistant", "content": COT_REPLY}

    class FakeCfg:
        brain_model = "test:4b"
        max_tool_rounds = 2
        max_history_turns = 8
        brain_keep_alive = "5m"

    class FakeRegistry:
        tools = {}
        def schemas(self):
            return []
        def tool_names(self):
            return []

    from dexiwa.fastpath import FastGrammar

    spoken = []
    agent = Agent.__new__(Agent)
    agent.cfg = FakeCfg()
    agent.client = FakeClient()
    agent.registry = FakeRegistry()
    agent.history = []
    agent.grammar = FastGrammar(enabled=False)  # disabled: no instant hit
    agent.router = None
    agent.slots = type("S", (), {"ensure": staticmethod(lambda lanes: None)})()
    agent.speak_cb = spoken.append
    agent.status_cb = lambda s: None
    agent._log_latency = lambda *a, **k: None
    agent._stream_buf = ""
    agent._stream_spoke = False
    agent._stream_first_sentence = ""
    return agent, spoken


class TestStreamGate:
    def test_live_speak_never_cot(self):
        agent, spoken = _make_agent()
        agent._on_brain_token(
            'Okay, the user said "hello." I need to respond warmly.'
        )
        assert spoken == []  # CoT paragraph: nothing spoken yet

    def test_live_speak_after_paragraph_break(self):
        agent, spoken = _make_agent()
        agent._on_brain_token("Okay, the user said hello. I need to be brief.")
        agent._on_brain_token("\n\n")
        agent._on_brain_token("Meow! Hello! What's up?")
        # the FIRST sentence after the break is spoken (early-speak design)
        assert spoken == ["Meow!"], spoken
        assert all("Okay, the user" not in s for s in spoken)

    def test_live_speak_after_think_close(self):
        agent, spoken = _make_agent()
        agent._on_brain_token("reasoning ")
        agent._on_brain_token("</think")
        agent._on_brain_token(">Meow! Hi there.")
        # first complete sentence after the tag close is spoken early
        assert spoken == ["Meow!"], spoken
        assert all("reasoning" not in s for s in spoken)

    def test_final_reply_is_answer_not_cot(self):
        agent, spoken = _make_agent()
        result = agent.handle("tell me a fun fact")
        assert result["route"] == "llm"
        # spoken aloud: first answer sentence during stream, then the
        # remainder at completion — CoT never appears in either
        assert "Okay, the user" not in " ".join(spoken), spoken
        assert "Meow!" in " ".join(spoken), spoken
        # the returned reply is the extracted answer, never the CoT
        assert result["spoken"] in ("", ANSWER, "Hello! What's up?"), result["spoken"]


# ---------------------------------------------------------------- M4: chitchat gate

class TestIsChitchat:
    @pytest.mark.parametrize("text", [
        "hello", "Hello, hello, Dex. Hello, Dex.", "hi dex", "hey there",
        "how are you", "thanks!", "bye", "meow", "what's up", "good night",
        "sup dex",
    ])
    def test_greetings_pass(self, text):
        assert is_chitchat(text) is True

    @pytest.mark.parametrize("text", [
        "what is the meaning of life", "how do I open firefox",
        "open firefox", "write me a poem", "hello, can you open firefox",
        "", None, "what time is it", "tell me a joke", "set volume to 50",
        "hi what time is it",
    ])
    def test_requests_fail(self, text):
        assert is_chitchat(text) is False


def _router(reply_content="Meow! Hello!", fail=False):
    class FakeClient:
        def __init__(self):
            self.chat_calls = []
        def chat(self, model, messages, think=None, keep_alive="30m",
                 options=None):  # v12.2: the router now sends num_ctx too
            self.chat_calls.append(messages[0]["content"][:30])
            if fail:
                from dexiwa.ollama_client import OllamaError
                raise OllamaError("down")
            return {"content": reply_content}

    class FakeRegistry:
        class Tool:
            dangerous = False
        tools = {}
    client = FakeClient()
    r = DecisionRouter(client, "small:0.8b", FakeRegistry())
    return r, client


class TestChitchatRoute:
    def test_hello_routes_to_chitchat(self):
        r, client = _router()
        d = r.decide("hello")
        assert d["route"] == "chitchat"
        assert d["reply"] == "Meow! Hello!"
        assert len(client.chat_calls) == 1  # one small-model call, that's all

    def test_chitchat_reply_strips_cot(self):
        r, _ = _router(reply_content="The user greeted me. I should meow.\n\nMeow! Hi!")
        d = r.decide("hi dex")
        assert d["route"] == "chitchat"
        assert d["reply"] == "Meow! Hi!"

    def test_chitchat_failure_escalates(self):
        r, _ = _router(fail=True)
        d = r.decide("hello")
        assert d["route"] == "escalate"

    def test_chitchat_empty_reply_escalates(self):
        r, _ = _router(reply_content="")
        d = r.decide("hello")
        assert d["route"] == "escalate"

    def test_tool_request_still_acts_path(self):
        # frame condition: non-chitchat behavior unchanged
        class FakeClient:
            def chat(self, model, messages, think=None, keep_alive="30m",
                     options=None):  # v12.2: num_ctx rides on router calls
                return {"content": '{"confidence": 0.95, "tool": "battery_status",'
                                   ' "args": {}, "needs": []}'}

        class Tool:
            dangerous = False
            schema = {}

        class FakeRegistry:
            tools = {"battery_status": Tool()}
        r = DecisionRouter(FakeClient(), "small:0.8b", FakeRegistry())
        d = r.decide("what is my battery")
        assert d["route"] == "act"
        assert d["tool"] == "battery_status"


# ---------------------------------------------------------------- M5: agent wiring

class TestAgentChitchatWiring:
    def test_handle_hello_no_brain(self):
        from dexiwa.agent import Agent

        class FakeRouter:
            model = "small:0.8b"
            enabled = True
            def decide(self, text):
                return {"route": "chitchat", "confidence": 1.0,
                        "reply": "Meow! Hello!", "needs": []}

        agent, _ = _make_agent()
        agent.router = FakeRouter()
        spoken = []
        agent.speak_cb = spoken.append
        result = agent.handle("hello")
        assert result["route"] in ("chitchat", "smalltalk")
        # the deterministic smalltalk lane answers greetings BEFORE the
        # router (faster); either way the reply is a canned greeting and
        # THE BRAIN WAS NEVER CALLED — the point of this contract.
        assert result["spoken"]
        assert spoken == [result["spoken"]]
        assert agent.client.stream_calls == 0


# ---------------------------------------------------------------- M1: bubble paint

class TestBubblePaint:
    @pytest.fixture(autouse=True)
    def _qt(self):
        pytest.importorskip("PyQt6")
        try:
            from PyQt6.QtWidgets import QApplication
        except ImportError as e:
            pytest.skip(f"Qt libs unavailable: {e}")
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        self.app = QApplication.instance() or QApplication([])
        yield

    def test_drawtext_three_arg_overload_works(self):
        # ground truth: the exact call draw_bubble now makes
        from PyQt6.QtGui import QPainter, QPixmap
        from PyQt6.QtCore import QRect, Qt
        pm = QPixmap(300, 200)
        p = QPainter(pm)
        try:
            p.drawText(QRect(10, 10, 180, 80),
                       int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                       "hello")
        finally:
            p.end()

    def test_draw_bubble_never_raises(self):
        # the REAL bubble painter (module-level, real QPainter): this is
        # the exact code paintEvent calls, on the exact text shapes
        from dexiwa.cat import draw_bubble
        from PyQt6.QtGui import QPainter, QPixmap
        for text in ["hi", "x" * 200, "", "multi\nline", "héllo …"]:
            pm = QPixmap(400, 200)
            p = QPainter(pm)
            try:
                draw_bubble(p, 400, text)
            finally:
                p.end()

    def test_two_arg_drawtext_rejected(self):
        # documents the root cause: PyQt6 has no drawText(QRect, str)
        from PyQt6.QtGui import QPainter, QPixmap
        from PyQt6.QtCore import QRect
        pm = QPixmap(300, 200)
        p = QPainter(pm)
        try:
            with pytest.raises(TypeError):
                p.drawText(QRect(10, 10, 180, 80), "hello")
        finally:
            p.end()
