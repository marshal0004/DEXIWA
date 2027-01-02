"""v13 tests: the cloud brain's rate guard, keys.env, Cloudflare provider,
and the raw-mode retry that survives Ollama's server-side XML tool-parse 500.

LIVE root causes these pin (2026-12-28):
- qwen3.5:2b emitted a mis-nested XML tool call; Ollama's Go parser
  refused the WHOLE reply with HTTP 500 "XML syntax error on line 3:
  element <function> closed by </parameter>" and the turn died mid
  tool-loop. The raw-mode retry (no `tools` on the wire + client-side
  extraction) must recover the turn.
- The user's free plans have HARD limits ("dont cross limit at any how"):
  Groq 10 RPM / 100 RPD / 8K TPM / 200K TPD, Cloudflare 10,000
  Neurons/day. The router must never build a request outside the caps.
"""

import json
import tempfile
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from dexiwa.brain_router import (
    AUTO_ORDER,
    BUILTIN_PROVIDERS,
    BrainRouter,
    CloudProvider,
    _RateBudget,
    providers_from_env,
)
from dexiwa.config import load_keys_env
from dexiwa.ollama_client import OllamaError, extract_tool_calls


# ---------------------------------------------------------------- parser --


class TestExtractToolCalls:
    def test_fenced_json_block(self):
        text = '```tool_code\n{"name": "read_elements", "arguments": {"query": "search"}}\n```'
        calls = extract_tool_calls(text)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "read_elements"
        assert calls[0]["function"]["arguments"] == {"query": "search"}

    def test_live_malformed_xml_missing_close(self):
        # the EXACT live failure shape: <function> ... </parameter> with NO
        # </function>; Ollama's Go parser 500'd, ours must parse it
        text = ("<function>\n<name>read_elements</name>\n"
                '<parameter name="query">search</parameter>')
        calls = extract_tool_calls(text)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "read_elements"
        assert calls[0]["function"]["arguments"] == {"query": "search"}

    def test_wellformed_xml(self):
        text = ('<function name="click_element">'
                '<parameter name="name">Search</parameter>'
                "</function>")
        calls = extract_tool_calls(text)
        assert calls[0]["function"]["arguments"] == {"name": "Search"}

    def test_xml_value_coercion(self):
        text = ('<function><name>click</name>'
                '<parameter name="x">244</parameter>'
                '<parameter name="y">31</parameter>'
                '<parameter name="text">hi there</parameter>'
                "</function>")
        args = extract_tool_calls(text)[0]["function"]["arguments"]
        assert args["x"] == 244 and args["y"] == 31 and args["text"] == "hi there"

    def test_bare_json_object(self):
        calls = extract_tool_calls('{"name": "open_app", "arguments": {"app": "firefox"}}')
        assert calls[0]["function"]["name"] == "open_app"

    def test_multiple_fenced_calls(self):
        text = ('```tool_code\n{"name": "a", "arguments": {}}\n```\n'
                '```tool_code\n{"name": "b", "arguments": {}}\n```')
        assert [c["function"]["name"] for c in extract_tool_calls(text)] == ["a", "b"]

    def test_prose_has_no_calls(self):
        assert extract_tool_calls("The quick brown fox. I will click now.") == []
        assert extract_tool_calls("") == []

    def test_unknown_names_dropped(self):
        text = '```tool_code\n{"name": "definitely_not_a_tool", "arguments": {}}\n```'
        assert extract_tool_calls(text, known={"read_elements"}) == []
        # without a known-set the call passes through (caller validates)
        assert extract_tool_calls(text)[0]["function"]["name"] == "definitely_not_a_tool"

    def test_arguments_as_json_string_repaired(self):
        calls = extract_tool_calls(
            '{"name": "t", "arguments": "{\\"x\\": 1}"}')
        assert calls[0]["function"]["arguments"] == {"x": 1}


# ------------------------------------------------------------- keys.env --


class TestKeysEnv:
    def test_load_from_cwd(self, monkeypatch, tmp_path):
        f = tmp_path / "keys.env"
        f.write_text("# comment\nGROQ_API_KEY=gsk_test_1\n"
                     'GOOGLE_API_KEY="quoted"\n\nBAD LINE NO EQUALS\n')
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        loaded = load_keys_env()
        assert loaded == [str(f)]
        import os
        assert os.environ["GROQ_API_KEY"] == "gsk_test_1"
        assert os.environ["GOOGLE_API_KEY"] == "quoted"
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def test_exported_env_wins(self, monkeypatch, tmp_path):
        f = tmp_path / "keys.env"
        f.write_text("GROQ_API_KEY=from_file\n")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("GROQ_API_KEY", "from_export")
        load_keys_env()
        import os
        assert os.environ["GROQ_API_KEY"] == "from_export"

    def test_explicit_path_wins(self, monkeypatch, tmp_path):
        first = tmp_path / "keys.env"
        first.write_text("GROQ_API_KEY=file_one\n")
        explicit = tmp_path / "other.keys.env"
        explicit.write_text("GROQ_API_KEY=file_two\n")
        monkeypatch.setenv("DEXIWA_KEYS_ENV", str(explicit))
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        loaded = load_keys_env()
        import os
        assert loaded == [str(explicit)]  # first FOUND file wins, no merge
        assert os.environ["GROQ_API_KEY"] == "file_two"
        monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def test_no_files_anywhere(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("DEXIWA_KEYS_ENV", raising=False)
        assert load_keys_env() == []


# ----------------------------------------------------- provider wiring --


class TestProvidersFromEnv:
    def test_cloudflare_built_from_account_id(self):
        env = {"CLOUDFLARE_API_TOKEN": "cfut_x", "CLOUDFLARE_ACCOUNT_ID": "acc123"}
        providers, use_local = providers_from_env(env)
        cf = [p for p in providers if p.name == "cloudflare"]
        assert len(cf) == 1
        assert cf[0].base == ("https://api.cloudflare.com/client/v4/"
                              "accounts/acc123/ai/v1")
        assert cf[0].model == "@cf/openai/gpt-oss-20b"
        assert use_local

    def test_cloudflare_needs_both_token_and_account(self):
        assert providers_from_env({"CLOUDFLARE_API_TOKEN": "cfut_x"})[0] == []
        assert providers_from_env({"CLOUDFLARE_ACCOUNT_ID": "acc"})[0] == []

    def test_groq_default_model_and_caps(self):
        providers, _ = providers_from_env({"GROQ_API_KEY": "gsk"})
        groq = providers[0]
        assert groq.model == "openai/gpt-oss-20b"
        assert groq.budget is not None
        caps = BUILTIN_PROVIDERS["groq"]["caps"]
        # every cap sits strictly UNDER the published free limits
        assert caps["rpm"] < 10 and caps["rpd"] < 100
        assert caps["tpm"] < 8_000 and caps["tpd"] < 200_000

    def test_auto_order_includes_cloudflare(self):
        assert "cloudflare" in AUTO_ORDER
        env = {"GROQ_API_KEY": "g", "CLOUDFLARE_API_TOKEN": "t",
               "CLOUDFLARE_ACCOUNT_ID": "a", "GEMINI_API_KEY": "g2"}
        providers, _ = providers_from_env(env)
        assert [p.name for p in providers] == ["groq", "google", "cloudflare"]

    def test_gemini_key_alias_enables_google(self):
        providers, _ = providers_from_env({"GEMINI_API_KEY": "k"})
        assert providers[0].name == "google"

    def test_minimax_model_is_current(self):
        assert BUILTIN_PROVIDERS["minimax"]["model"] == "MiniMax-M4"


# ------------------------------------------------------------ rate guard --


class TestRateBudget:
    def test_unlimited_never_blocks(self):
        b = _RateBudget()
        for _ in range(100):
            b.record(10_000)
        assert b.blocked_for(10_000) == 0.0

    def test_rpm_window_blocks_then_frees(self):
        b = _RateBudget(rpm=2)
        b.record(1, now=0.0)
        b.record(1, now=0.5)
        assert b.blocked_for(0, now=1.0) > 0          # 2 in the window
        assert b.blocked_for(0, now=61.0) == 0.0       # both aged out

    def test_tpm_blocks(self):
        b = _RateBudget(tpm=100)
        b.record(60, now=0.0)
        assert b.blocked_for(50, now=1.0) > 0          # 60+50 >= 100
        assert b.blocked_for(30, now=1.0) == 0.0

    def test_rpd_blocks_until_midnight(self):
        b = _RateBudget(rpd=1)
        b.record(1)
        wait = b.blocked_for(0)
        assert wait > 0
        assert b.daily_state()["reqs"] == 1

    def test_neuron_budget_blocks(self):
        b = _RateBudget(neurons_pd=100, neurons_headroom=10)
        b.record(0, neurons=95.0)
        assert b.blocked_for(0) > 0                     # 95 + 10 >= 100
        b2 = _RateBudget(neurons_pd=100, neurons_headroom=10)
        b2.record(0, neurons=80.0)
        assert b2.blocked_for(0) == 0.0                # 80 + 10 < 100: allowed

    def test_daily_state_roundtrip(self):
        b = _RateBudget(rpd=90)
        b.record(1)
        b.record(2)
        state = b.daily_state()
        fresh = _RateBudget(rpd=90)
        fresh.load_daily(state)
        assert fresh.daily_state()["reqs"] == 2
        assert fresh.daily_state()["tokens"] == 3

    def test_load_daily_ignores_other_day(self):
        fresh = _RateBudget(rpd=90)
        fresh.load_daily({"day": "2001-01-01", "reqs": 89, "tokens": 9})
        assert fresh.daily_state()["reqs"] == 0


# ----------------------------------------------------------- the router --


class _FakeResp:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode()

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _reply(content="ok", model="m"):
    return {"choices": [{"message": {"role": "assistant", "content": content},
                          "finish_reason": "stop"}],
            "usage": {"total_tokens": 120, "neurons": 3.5},
            "model": model}


def _http_error(code, body=b"{}", headers=None):
    msg = Message()
    if headers:
        for k, v in headers.items():
            msg[k] = v
    return urllib.error.HTTPError("https://x.test", code, "boom", msg, None)


def _make_router(responses, budget_specs=None, state_path=None,
                 monkeypatch=None):
    """responses: {provider_name: reply dict | exception}. Patch urlopen
    for the life of the test when monkeypatch is given (None = the module
    global stays patched — tests that finish before any network use)."""
    budget_specs = budget_specs or {}
    providers = []
    for name in responses:
        providers.append(CloudProvider(
            name, f"https://{name}.test/v1", "k", "m", "",
            budget=_RateBudget(**budget_specs.get(name, {}))))
    calls = []

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode())
        calls.append((req.full_url, body))
        for name, out in responses.items():
            if f"https://{name}.test" in req.full_url:
                if isinstance(out, Exception):
                    raise out
                return _FakeResp(out)
        raise AssertionError(f"unexpected url {req.full_url}")

    import dexiwa.brain_router as br
    if monkeypatch is not None:
        monkeypatch.setattr(br.urllib.request, "urlopen", fake_urlopen)
    else:
        br.urllib.request.urlopen = fake_urlopen
    router = BrainRouter(providers, local=None, timeout=5.0,
                         state_path=state_path)
    return router, calls


class TestBrainRouterBudget:
    def test_budget_full_provider_is_skipped(self, monkeypatch):
        router, calls = _make_router(
            {"groq": _reply("from groq"),
             "google": _reply("from google")},
            budget_specs={"groq": {"rpm": 1}, "google": {}},
            monkeypatch=monkeypatch)
        # groq answered once already (its rpm=1 window is now full)
        router.providers[0].budget.record(10)
        msg = router.chat("m", [{"role": "user", "content": "hi"}])
        assert msg["content"] == "from google"
        assert all("groq.test" not in url for url, _ in calls)

    def test_usage_recorded_exactly_and_neurons(self):
        router, calls = _make_router({"groq": _reply()})
        router.chat("m", [{"role": "user", "content": "hi"}])
        groq = router.providers[0]
        assert groq.budget.daily_state()["tokens"] == 120
        assert groq.budget.daily_state()["neurons"] == 3.5
        assert groq.budget.daily_state()["reqs"] == 1

    def test_cloudflare_neuron_cap_stops_the_provider(self):
        router, calls = _make_router(
            {"cloudflare": _reply(), "google": _reply("from google")},
            budget_specs={"cloudflare": {"neurons_pd": 10},
                          "google": {}})
        router.providers[0].budget.record(0, neurons=8.0)  # 8+100 headroom >= cap
        msg = router.chat("m", [{"role": "user", "content": "hi"}])
        assert msg["content"] == "from google"

    def test_daily_state_persists_across_restart(self):
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "budget.json")
            r1, _ = _make_router({"groq": _reply()})
            r1.state_path = path
            r1.chat("m", [{"role": "user", "content": "hi"}])
            saved = json.loads(Path(path).read_text())
            assert saved["providers"]["groq"]["reqs"] == 1
            r2, _ = _make_router({"groq": _reply()})
            r2.state_path = path
            r2._load_state()
            assert r2.providers[0].budget.daily_state()["reqs"] == 1

    def test_429_cooldown_switches_provider(self):
        err = _http_error(429, b'{"error":"rate"}', {"Retry-After": "120"})
        router, calls = _make_router({"groq": err, "google": _reply("from google")})
        msg = router.chat("m", [{"role": "user", "content": "hi"}])
        assert msg["content"] == "from google"
        assert router.providers[0].down_until > 0

    def test_stream_usage_chunk_recorded(self):
        # a stream whose final SSE chunk carries usage
        lines = [
            b'data: {"choices":[{"delta":{"content":"me"}}]}',
            b'data: {"choices":[{"delta":{}}],"usage":{"total_tokens": 55, "neurons": 2.0}}',
            b"data: [DONE]",
        ]

        class StreamResp:
            def __init__(self, chunks):
                self._chunks = chunks

            def read(self):
                return b""

            def __iter__(self):
                return iter(self._chunks)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        import dexiwa.brain_router as br
        providers = [CloudProvider("groq", "https://groq.test/v1", "k", "m", "",
                                   budget=_RateBudget(rpd=90))]
        router = BrainRouter(providers, local=None, timeout=5.0)

        def fake_urlopen(req, timeout=None):
            assert b'"stream": true' in req.data
            return StreamResp(lines)

        monkey = pytest.MonkeyPatch()
        monkey.setattr(br.urllib.request, "urlopen", fake_urlopen)
        try:
            got = []
            msg = router.stream_chat("m", [{"role": "user", "content": "hi"}],
                                     on_text=got.append)
        finally:
            monkey.undo()
        assert msg["content"] == "me" and got == ["me"]
        assert providers[0].budget.daily_state()["tokens"] == 55


# ------------------------------------------------- the raw-mode retry --


def _agent_with_flaky_brain(tmpdir, raw_reply, registry_tool="probe_tool"):
    from dexiwa.agent import Agent
    from dexiwa.config import get_config
    from dexiwa.tools.registry import Registry

    cfg = get_config(env={"DEXIWA_HOME": tmpdir})
    cfg.max_tool_rounds = 3
    cfg.decision_model = ""

    class FlakyBrain:
        def __init__(self):
            self.calls = []  # (tools, n_th_call)

        def stream_chat(self, model, msgs, tools=None, think=None,
                        keep_alive=None, on_text=None, options=None):
            self.calls.append(tools)
            if len(self.calls) == 1:
                raise OllamaError(
                    'HTTP 500 from http://127.0.0.1:11434/api/chat: '
                    '{"error":"XML syntax error on line 3: element '
                    '<function> closed by </parameter>"}')
            return {"role": "assistant", "content": raw_reply}

        def chat(self, *a, **k):
            return {"role": "assistant", "content": raw_reply}

    brain = FlakyBrain()
    registry = Registry()
    ran = []

    def run_probe(ctx, args):
        ran.append(dict(args))
        return {"ok": True, "note": "probe ran"}

    registry.register(
        registry_tool, "probe tool for the raw retry",
        {"type": "object", "properties": {"q": {"type": "string"}}},
        run_probe)

    class Mem:
        def get(self, q):
            return []

    spoken = []

    agent = Agent(cfg, brain, registry, Mem(), None, None,
                  lambda q: True, speak_cb=spoken.append)
    return agent, brain, ran, spoken


class TestRawModeRetry:
    def test_xml_500_recovers_and_dispatches(self, tmp_path):
        raw = '```tool_code\n{"name": "probe_tool", "arguments": {"q": "hello"}}\n```'
        agent, brain, ran, spoken = _agent_with_flaky_brain(
            str(tmp_path), raw)
        res = agent.handle("click the search box and type hello")
        assert ran == [{"q": "hello"}]          # the tool actually ran
        # v24: this live phrase is now a hands sequence, so the hands lane
        # tries uitars_click FIRST (not registered here -> unknown_tool),
        # RC-2 escalates to the brain, and the brain's raw-mode recovery
        # runs the probe. The tool itself still ran exactly once.
        assert res["actions"] == ["uitars_click", "probe_tool"]
        # call 1 = normal (with tools, died with the XML 500), call 2 = the
        # raw retry (NO tools param, extracted client-side); call 3 = the
        # next round after the tool result. The SHAPE is what matters:
        assert brain.calls[0] is not None
        assert brain.calls[1] is None

    def test_malformed_xml_shape_also_dispatches(self, tmp_path):
        raw = ('<function><name>probe_tool</name>'
               '<parameter name="q">typed words</parameter>')
        agent, brain, ran, spoken = _agent_with_flaky_brain(str(tmp_path), raw)
        agent.handle("do it")
        assert ran == [{"q": "typed words"}]

    def test_raw_prose_reply_becomes_the_answer(self, tmp_path):
        agent, brain, ran, spoken = _agent_with_flaky_brain(
            str(tmp_path), "I could not do that, meow.")
        res = agent.handle("i adopted a rabbit today")
        assert ran == []
        assert res["route"] == "llm"

    def test_non_xml_errors_are_not_retried_raw(self, tmp_path):
        from dexiwa.agent import Agent
        from dexiwa.config import get_config
        from dexiwa.tools.registry import Registry

        class DeadBrain:
            def __init__(self):
                self.calls = 0

            def stream_chat(self, *a, **k):
                self.calls += 1
                raise OllamaError("cannot reach http://127.0.0.1:11434: refused")

        cfg = get_config(env={"DEXIWA_HOME": str(tmp_path)})
        cfg.max_tool_rounds = 3
        cfg.decision_model = ""
        brain = DeadBrain()
        registry = Registry()

        class Mem:
            def get(self, q):
                return []

        agent = Agent(cfg, brain, registry, Mem(), None, None,
                      lambda q: True, speak_cb=lambda t: None)
        res = agent.handle("do something")
        assert brain.calls == 1                     # NO raw retry for this error
        assert res.get("error")                    # the apology path kept


# ---------------------------------------------------- v16: strict history --

class TestSanitizeOpenaiHistory:
    """The replayed-history normalizer (v13.1 F1 + v16).

    Pins the exact live failure chain (2026-12-29, the user's box):
    round 1 [system, user] was ACCEPTED by Google; round 2 replayed the
    tool round-trip and Google's OpenAI-compat layer answered
    HTTP 400 "INVALID_ARGUMENT" -- Ollama shapes that are legal locally
    but rejected strictly: tool_calls without id/type, role:"tool"
    without tool_call_id (only Ollama's tool_name), non-OpenAI message
    keys riding along."""

    @staticmethod
    def _history():
        # exactly what the agent's history holds after a tool round
        return [
            {"role": "system", "content": "you are a desktop cat"},
            {"role": "user", "content": "please list the directory"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"function": {"name": "list_dir",
                              "arguments": {"path": "."}}}]},
            {"role": "tool", "content": {"ok": True, "entries": [".git"]},
             "tool_name": "list_dir"},
        ]

    def test_tool_calls_get_id_and_type(self):
        from dexiwa.brain_router import _sanitize_openai_history as s
        out = s(self._history())
        call = out[2]["tool_calls"][0]
        assert call.get("id") and call.get("type") == "function"
        assert call["function"]["arguments"] == '{"path": "."}'

    def test_tool_message_gets_matching_tool_call_id(self):
        from dexiwa.brain_router import _sanitize_openai_history as s
        out = s(self._history())
        assert out[3]["tool_call_id"] == out[2]["tool_calls"][0]["id"]

    def test_multiple_calls_pair_in_order(self):
        from dexiwa.brain_router import _sanitize_openai_history as s
        hist = self._history()
        hist[2]["tool_calls"] = [
            {"function": {"name": "list_dir", "arguments": {}}},
            {"function": {"name": "read_file",
                          "arguments": {"path": "README.md"}}},
        ]
        hist.append({"role": "tool", "content": "ok", "tool_name": "read_file"})
        out = s(hist)
        ids = [c["id"] for c in out[2]["tool_calls"]]
        assert out[3]["tool_call_id"] == ids[0]   # first tool -> first call
        assert out[4]["tool_call_id"] == ids[1]   # second tool -> second call

    def test_non_openai_keys_dropped(self):
        from dexiwa.brain_router import _sanitize_openai_history as s
        out = s(self._history())
        for m in out:
            assert set(m) <= {"role", "content", "tool_calls",
                              "tool_call_id", "name"}, m

    def test_tool_content_becomes_string(self):
        from dexiwa.brain_router import _sanitize_openai_history as s
        out = s(self._history())
        assert isinstance(out[3]["content"], str)
        assert ".git" in out[3]["content"]

    def test_history_untouched(self):
        from dexiwa.brain_router import _sanitize_openai_history as s
        hist = self._history()
        before = json.dumps(hist, sort_keys=True)
        s(hist)
        assert json.dumps(hist, sort_keys=True) == before  # never mutated

    def test_plain_text_turns_pass_through(self):
        from dexiwa.brain_router import _sanitize_openai_history as s
        hist = [{"role": "system", "content": "s"},
                {"role": "user", "content": "hi"}]
        assert s(hist) == hist

    def test_agent_failure_steering_message_survives(self):
        # the failed-call steering note the agent writes (string content,
        # tool_name only) must still pair and stringify
        from dexiwa.brain_router import _sanitize_openai_history as s
        hist = self._history()
        hist[3] = {"role": "tool", "content": "list_dir already failed "
                   "this turn. Re-calling it cannot change the outcome.",
                   "tool_name": "list_dir"}
        out = s(hist)
        assert out[3]["tool_call_id"] == out[2]["tool_calls"][0]["id"]
        assert isinstance(out[3]["content"], str)

    def test_existing_ids_are_kept(self):
        # google/openai replies already carry ids -- the pairing must
        # honor them, not invent new ones
        from dexiwa.brain_router import _sanitize_openai_history as s
        hist = self._history()
        hist[2]["tool_calls"][0]["id"] = "call_abc123"
        hist[2]["tool_calls"][0]["type"] = "function"
        out = s(hist)
        assert out[2]["tool_calls"][0]["id"] == "call_abc123"
        assert out[3]["tool_call_id"] == "call_abc123"
