"""v12.2 context-budget contracts (live failure 2026-12-27).

Every llm-lane turn died with:
  OllamaError: HTTP 400 ... "the prompt is longer than the context length
  currently available to the model"
while instant/smalltalk lanes worked. Root causes, all pinned here:
- RC-1 the request never carried num_ctx (no Config field -> dead branch
  in agent.py), so Ollama served the model at its loaded default context
  (4096) while the REAL payload (system + 29 tool schemas) measures
  ~3.6-4.8k tokens BEFORE any history;
- RC-2 nothing budgeted history against the context window;
- RC-3 no check ever sent the real agent payload against a context limit
  (the e2e harness accepts anything; verify's real-ollama curls are toy
  prompts) -- which is how ALL GREEN shipped with a dead brain lane.

The fix (localdive providers/ollama.py:191-204 _payload pattern):
num_ctx rides on EVERY call (the first call LOADS the runner at that
context), old history is trimmed to a token budget before the call, and a
context-overflow 400 gets ONE shrinking retry.

Contract (checked here):
- the REAL registry's fixed payload (system + tool schemas) fits the
  default budget (num_ctx - num_predict - ctx_margin);
- every brain /api/chat body carries options.num_ctx (+ num_predict);
- _trim_history_to_budget drops the oldest PAST-turn messages (fat tool
  results first) and never touches the current turn;
- a 400 "context length" error triggers exactly one shrink + retry, and
  the retried request carries only current-turn history;
- a 400 that persists still ends in the spoken apology (no retry loop);
- vision (look AND locate) and the decision router carry num_ctx too;
- warm() loads the model at num_ctx (localdive load pattern);
- Config round-trips num_ctx/ctx_margin through config.json.
"""

import json
import tempfile

import pytest

from dexiwa.agent import Agent, _est_tokens
from dexiwa.config import Config, get_config
from dexiwa.decision import DecisionRouter
from dexiwa.ollama_client import OllamaClient, OllamaError
from dexiwa.perception.vision import VisionLoop
from dexiwa.tools.registry import Registry
from dexiwa.tools.system import register_system_tools


class Recording:
    """Minimal fake: raises queued errors, then answers queued messages."""

    def __init__(self, replies=None, errors=None):
        self.replies = list(replies or [])
        self.errors = list(errors or [])
        self.calls = []

    def __call__(self, url, body):
        self.calls.append((url, body))
        if url.endswith("/api/ps"):
            return {"models": []}  # nothing loaded -> warm issues the load
        if url.endswith("/api/tags"):
            return {"models": [{"name": "qwen3.5:2b"}]}
        if self.errors:
            raise self.errors.pop(0)
        msg = self.replies.pop(0)
        return {"message": msg, "done": True, "done_reason": "stop"}


def make_agent(fake, cfg=None):
    cfg = cfg or get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxb-")})
    cfg.decision_model = ""  # brain lane only
    client = OllamaClient("http://x", request=fake)
    registry = Registry()
    register_system_tools(registry)

    class Mem:
        def get(self, q):
            return []

    class VisionStub:
        def look(self, b64, q):
            return {"ok": True, "description": "a screen"}

    return Agent(cfg, client, registry, Mem(), None, VisionStub(),
                 lambda q: True, speak_cb=lambda t: None)


class TestRealPayloadFits:
    def test_fixed_payload_fits_default_budget(self):
        """RC-1/RC-3 regression: the REAL payload (system + ALL tool
        schemas main.py registers) must fit num_ctx - num_predict -
        ctx_margin with room for a first user message. At the old reality
        (payload ~4k tok vs 4096 loaded ctx) this is exactly what failed."""
        from dexiwa.tools.desktop import register_desktop_tools
        from dexiwa.tools.shell import register_shell_tools
        from dexiwa.prompts import system_prompt

        registry = Registry()
        register_desktop_tools(registry, vision=None,
                               dexter_url="ws://127.0.0.1:8765/ws")
        register_system_tools(registry)
        register_shell_tools(registry)
        cfg = Config()
        agent = make_agent(Recording(), cfg=cfg)
        agent.registry = registry  # the full production set

        fixed = agent._fixed_tokens()
        budget = agent._ctx_budget()
        user_msg = _est_tokens("open firefox and search for arch linux wallpapers")
        assert fixed + user_msg < budget, (
            f"fixed {fixed} + first user msg {user_msg} >= budget {budget} "
            f"(num_ctx={cfg.num_ctx}, num_predict={cfg.num_predict}, "
            f"ctx_margin={cfg.ctx_margin}) -- raise num_ctx or slim the tools"
        )
        # and the v12.1 reality stays documented: 4096 could NEVER fit it
        assert fixed + user_msg > 4096 - 300, (
            "the v12.1 failure premise disappeared: if this no longer holds "
            "the num_ctx=8192 default is over-provisioned for nothing"
        )

    def test_est_tokens_conservative(self):
        """len//3: matches JSON reality (the live 14.3k-char payload cost
        ~4.7k tokens on a 4096 runner) and slightly over-counts prose,
        which only trims history early -- the safe direction."""
        assert _est_tokens("") == 1
        assert _est_tokens("x" * 300) == 100
        # the v12.1 reality, restated in estimator units: the fixed part
        # alone overshoots a 4096 runner's usable window
        fixed_chars = 14300  # measured: system 2,092 + 29 tool schemas 12,176
        assert _est_tokens("x" * fixed_chars) > 4096 - 300


class TestNumCtxOnTheWire:
    def test_brain_calls_carry_num_ctx_every_time(self):
        fake = Recording(replies=[
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "list_dir", "arguments": {"path": "."}}}]},
            {"role": "assistant", "content": "done, boss"},
        ])
        agent = make_agent(fake)
        cfg = agent.cfg
        res = agent.handle("please list the directory and tell me when done")
        assert res["route"] == "llm"
        chats = [b for u, b in fake.calls if u.endswith("/api/chat")]
        assert len(chats) == 2  # tool round + final reply
        for body in chats:
            assert body["options"]["num_ctx"] == cfg.num_ctx
            assert body["options"]["num_predict"] == cfg.num_predict

    def test_warm_loads_model_at_num_ctx(self):
        """localdive load pattern: the LOAD request carries num_ctx so the
        runner is born at the context the brain calls will ask for."""
        fake = Recording(replies=[{"role": "assistant", "content": "hi"}])
        client = OllamaClient("http://x", request=fake)
        # /api/ps says nothing is loaded -> warm issues the load call
        assert client.warm("qwen3.5:2b", num_ctx=8192) is True
        _, body = fake.calls[-1]
        assert body["options"]["num_ctx"] == 8192
        assert body["options"]["num_predict"] == 1

    def test_vision_look_sends_num_ctx(self):
        fake = Recording(replies=[{"role": "assistant",
                                   "content": "a red button center"}])
        client = OllamaClient("http://x", request=fake)
        v = VisionLoop(client, "qwen3.5:2b", "qwen3.5:2b", num_ctx=8192)
        res = v.look("b64", "where is the button")
        assert res["ok"]
        _, body = fake.calls[-1]
        assert body["options"]["num_ctx"] == 8192

    def test_vision_locate_sends_num_ctx(self):
        from types import SimpleNamespace

        import dexiwa.platform.screen as screen_mod
        from dexiwa.platform.interfaces import Shot

        fake = Recording(replies=[{"role": "assistant",
                                   "content": '{"x": 500, "y": 500}'}])
        client = OllamaClient("http://x", request=fake)
        v = VisionLoop(client, "qwen3.5:2b", "qwen3.5:2b", num_ctx=8192)
        from PIL import Image

        shot = Shot(image=Image.new("RGB", (64, 64)), monitor=0, origin=(0, 0))
        # heavy image IO is not this test's subject: stub the encoders
        screen_mod.downscale = lambda img, side: (img, 1.0)
        screen_mod.png_base64 = lambda img: "b64"
        v.locate(shot, "the search box")
        _, body = fake.calls[-1]
        assert body["options"]["num_ctx"] == 8192
        assert body["options"]["num_predict"] == 128

    def test_decision_router_sends_num_ctx(self):
        fake = Recording(replies=[{"role": "assistant", "content": json.dumps(
            {"confidence": 0.95, "tool": "list_dir", "args": {"path": "."},
             "needs": []})}])
        client = OllamaClient("http://x", request=fake)
        registry = Registry()
        register_system_tools(registry)
        router = DecisionRouter(client, "qwen3.5:0.8b", registry,
                                enabled=True, num_ctx=2048)
        d = router.decide("list my files")
        assert d["route"] == "act"
        _, body = fake.calls[-1]
        assert body["options"]["num_ctx"] == 2048


class TestBudgetTrim:
    def test_trim_drops_oldest_tool_result_keeps_current_turn(self):
        agent = make_agent(Recording())
        # past turn: user + assistant + a FAT tool result
        agent.history = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "list_dir", "arguments": {"path": "."}}}]},
            {"role": "tool", "content": "z" * 20000, "tool_name": "list_dir"},
            {"role": "assistant", "content": "old answer"},
            # current turn
            {"role": "user", "content": "new question"},
        ]
        agent.cfg.num_ctx = 2000  # tight budget: fixed ~1k + margin
        agent._trim_history_to_budget()
        contents = [m.get("content", "") for m in agent.history]
        assert "new question" in contents            # current turn survives
        assert all("z" * 100 not in c for c in contents)  # fat result gone
        # oldest messages went first; history shrank
        assert len(agent.history) < 5
        assert agent.history[-1]["role"] == "user"

    def test_trim_never_eats_current_turn_alone(self):
        agent = make_agent(Recording())
        agent.history = [
            {"role": "user", "content": "only the current turn, already huge " * 400},
        ]
        agent.cfg.num_ctx = 512  # impossibly tight
        agent._trim_history_to_budget()
        assert len(agent.history) == 1  # nothing dropped: nothing legal to drop
        assert agent.history[0]["role"] == "user"


class TestOverflowRetry:
    def test_400_context_length_retries_once_and_recovers(self):
        err = OllamaError(
            'HTTP 400 from http://127.0.0.1:11434/api/chat: {"error":'
            '"the prompt is longer than the context length currently '
            'available to the model; shorten the prompt, adjust the..."}')
        fake = Recording(
            replies=[{"role": "assistant", "content": "recovered, boss"}],
            errors=[err],
        )
        agent = make_agent(fake)
        # a PAST turn exists so the shrink has something to drop
        agent.history = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer " * 50},
            {"role": "user", "content": "what time is it"},
        ]
        agent.cfg.max_tool_rounds = 2
        res = agent.handle("what time is it")  # user msg appended again by handle
        assert res["route"] == "llm"
        assert res["spoken"] == "recovered, boss"
        chats = [b for u, b in fake.calls if u.endswith("/api/chat")]
        assert len(chats) == 2  # exactly one retry
        first_roles = [m["role"] for m in chats[0]["messages"]]
        retry_roles = [m["role"] for m in chats[1]["messages"]]
        assert "assistant" in first_roles          # past turn was in call 1
        assert "assistant" not in retry_roles      # shrunk out for call 2
        assert retry_roles == ["system", "user"]   # bare current turn

    def test_400_persistent_ends_in_apology_not_loop(self):
        err = OllamaError("HTTP 400 ... prompt is longer than the context length")
        fake = Recording(replies=[], errors=[err, err, err, err])
        agent = make_agent(fake)
        # a past turn exists: try -> shrink -> ONE retry -> still 400 -> stop
        agent.history = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer " * 50},
        ]
        res = agent.handle("open the pod bay doors hal")
        assert "brain is not answering" in res["spoken"]
        chats = [b for u, b in fake.calls if u.endswith("/api/chat")]
        assert len(chats) == 2  # first try + ONE retry, never a third

    def test_400_fresh_session_nothing_to_shrink_no_retry(self):
        """A fresh session's first call has no past turn and no tool
        results: the shrink is a no-op, so the 400 re-raises immediately
        (one wire call, apology) instead of a pointless identical retry."""
        err = OllamaError("HTTP 400 ... prompt is longer than the context length")
        fake = Recording(replies=[], errors=[err])
        agent = make_agent(fake)
        res = agent.handle("open the pod bay doors hal")
        assert "brain is not answering" in res["spoken"]
        chats = [b for u, b in fake.calls if u.endswith("/api/chat")]
        assert len(chats) == 1

    def test_non_context_errors_do_not_retry(self):
        fake = Recording(replies=[], errors=[OllamaError("cannot reach")])
        agent = make_agent(fake)
        res = agent.handle("open the pod bay doors hal")
        assert "brain is not answering" in res["spoken"]
        chats = [b for u, b in fake.calls if u.endswith("/api/chat")]
        assert len(chats) == 1  # connection errors are not overflow retries


class TestConfigContract:
    def test_defaults_and_roundtrip(self):
        cfg = Config()
        assert cfg.num_ctx == 8192
        assert cfg.ctx_margin == 256
        clone = Config.from_json(cfg.to_json())
        assert clone.num_ctx == cfg.num_ctx
        assert clone.ctx_margin == cfg.ctx_margin
        # user override via config.json survives resolve_paths
        clone.num_ctx = 16384
        again = Config.from_json(clone.to_json())
        assert again.num_ctx == 16384

    def test_get_config_reads_persisted_num_ctx(self):
        home = tempfile.mkdtemp(prefix="dxc-")
        cfg = get_config(env={"DEXIWA_HOME": home})
        from pathlib import Path

        Path(home, "config.json").write_text(json.dumps({"num_ctx": 4096}))
        cfg2 = get_config(env={"DEXIWA_HOME": home})
        assert cfg2.num_ctx == 4096
