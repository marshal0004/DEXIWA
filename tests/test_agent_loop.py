"""Tests for Ollama client, agent loop, speech, vision (Modules 3-4)."""

import pytest
import tempfile

from dexiwa.agent import Agent
from dexiwa.config import get_config
from dexiwa.memory import Memory
from dexiwa.ollama_client import OllamaClient, OllamaError
from dexiwa.perception.vision import VisionLoop, look_prompt
from dexiwa.speech import PiperTTS, Transcriber, TranscriberUnavailable, vad_split
from dexiwa.tools.registry import Registry, ToolContext
from dexiwa.tools.system import register_system_tools


class FakeOllama:
    """Scripted /api/chat responder matching the verified Ollama shapes.

    Doubles as both request and stream_request: non-stream calls return the
    full message; stream calls synthesize per-token NDJSON chunks from the
    same script (content split on spaces, tool_calls in the final chunk).
    """

    def __init__(self, script):
        self.script = list(script)  # list of message dicts, consumed in order
        self.calls = []             # (url, body) pairs for assertions

    def __call__(self, url, body):
        self.calls.append((url, body))
        if url.endswith("/api/tags"):
            return {"models": [{"name": "qwen3.5:2b"}, {"name": "moondream"}]}
        if url.endswith("/api/ps"):
            return {"models": [{"name": "qwen3.5:2b"}]}
        msg = self.script.pop(0)
        return {"message": msg, "done": True, "done_reason": "stop"}

    def __call_stream__(self, url, body):
        self.calls.append((url, body))
        msg = self.script.pop(0)
        content = str(msg.get("content") or "")
        for tok in content.split(" "):
            if tok:
                yield {"message": {"role": "assistant", "content": tok + " "}, "done": False}
        if msg.get("tool_calls"):
            yield {"message": {"role": "assistant", "tool_calls": msg["tool_calls"]}, "done": False}
        yield {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"}


class TestOllamaClient:
    def test_chat_request_shape(self):
        fake = FakeOllama([{"role": "assistant", "content": "hi"}])
        client = OllamaClient("http://127.0.0.1:11434", request=fake)
        msg = client.chat("qwen3.5:2b", [{"role": "user", "content": "yo"}], tools=[{"type": "function", "function": {"name": "t", "parameters": {}}}], think=True)
        assert msg["content"] == "hi"
        url, body = fake.calls[0]
        assert url == "http://127.0.0.1:11434/api/chat"
        assert body["model"] == "qwen3.5:2b"
        assert body["stream"] is False
        assert body["tools"][0]["type"] == "function"
        assert body["think"] is True

    def test_images_attach_to_last_user(self):
        fake = FakeOllama([{"role": "assistant", "content": "seen"}])
        client = OllamaClient("http://x", request=fake)
        client.chat("m", [{"role": "user", "content": "look"}], images=["b64"])
        _, body = fake.calls[0]
        assert body["messages"][-1]["images"] == ["b64"]

    def test_images_without_user_raises(self):
        client = OllamaClient("http://x", request=FakeOllama([]))
        with pytest.raises(OllamaError):
            client.chat("m", [{"role": "system", "content": "s"}], images=["b"])

    def test_unload(self):
        fake = FakeOllama([])
        # unload needs a special reply; craft a dedicated fake
        class U:
            def __call__(self, url, body):
                if body and body.get("keep_alive") == 0 and body.get("messages") == []:
                    return {"done_reason": "unload", "done": True}
                return {"message": {}, "done": True}

        client = OllamaClient("http://x", request=U())
        assert client.unload("qwen3.5:2b") is True

    def test_unload_false_when_not_unloaded(self):
        class U:
            def __call__(self, url, body):
                return {"done_reason": "stop", "done": True}

        client = OllamaClient("http://x", request=U())
        assert client.unload("brain") is False

    def test_list_models(self):
        client = OllamaClient("http://x", request=FakeOllama([]))
        assert client.list_models() == ["qwen3.5:2b", "moondream"]

    def test_http_error_raises_ollama_error(self):
        def bad(url, body):
            raise OllamaError("HTTP 500")

        client = OllamaClient("http://x", request=bad)
        with pytest.raises(OllamaError):
            client.chat("m", [])

    def test_no_message_raises(self):
        client = OllamaClient("http://x", request=lambda u, b: {"done": True})
        with pytest.raises(OllamaError):
            client.chat("m", [])


def make_agent(script, confirm=lambda q: True, mem_hits=None):
    cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxa-")})
    cfg.max_tool_rounds = 3
    cfg.decision_model = ""  # these tests exercise the big-brain lane only
    fake = FakeOllama(script)
    client = OllamaClient("http://x", request=fake)
    registry = Registry()
    register_system_tools(registry)

    class Mem:
        def get(self, q):
            return [{"text": t} for t in (mem_hits or [])]

    class TTS:
        def speak(self, text):
            return {"ok": True, "text": text}

    spoken = []

    class VisionStub:
        def look(self, b64, q):
            return {"ok": True, "description": "a screen"}

    agent = Agent(
        cfg, client, registry, Mem(), TTS(), VisionStub(), confirm,
        speak_cb=spoken.append,
    )
    return agent, fake, spoken


class TestAgentLoop:
    def test_plain_reply_spoken(self):
        agent, fake, spoken = make_agent([{"role": "assistant", "content": "meow hi"}])
        res = agent.handle("i adopted a rabbit today")
        assert res["spoken"] == "meow hi"
        assert spoken == ["meow hi"]
        assert res["actions"] == []

    def test_streamed_first_sentence_spoken_early(self):
        # jiwa/Freefall pattern: the first complete sentence is spoken
        # DURING generation; only the remainder is spoken at the end.
        cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxa-")})
        cfg.max_tool_rounds = 3
        cfg.decision_model = ""
        chunks = [
            {"message": {"role": "assistant", "content": "The volume is"}, "done": False},
            {"message": {"role": "assistant", "content": " 50 percent."}, "done": False},
            {"message": {"role": "assistant", "content": " All good."}, "done": False},
            {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"},
        ]
        client = OllamaClient("http://x", request=lambda u, b: {},
                              stream_request=lambda u, b: iter(chunks))
        registry = Registry()
        register_system_tools(registry)

        class Mem:
            def get(self, q):
                return []

        class TTS:
            def speak(self, text):
                return {"ok": True}

        class VisionStub:
            def look(self, b64, q):
                return {"ok": True}

        spoken = []
        agent = Agent(cfg, client, registry, Mem(), TTS(), VisionStub(),
                      lambda q: True, speak_cb=spoken.append)
        res = agent.handle("tell me the volume")
        assert spoken[0] == "The volume is 50 percent."  # early, mid-stream
        assert res["spoken"] == "All good."              # remainder at end
        assert len(spoken) == 2                          # no repeat of sentence 1

    def test_stream_no_sentence_no_early_speak(self):
        # no terminator before done -> nothing early, one speak at the end
        cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxa-")})
        cfg.max_tool_rounds = 3
        cfg.decision_model = ""
        chunks = [
            {"message": {"role": "assistant", "content": "just words"}, "done": False},
            {"message": {"role": "assistant", "content": " no end"}, "done": True, "done_reason": "stop"},
        ]
        client = OllamaClient("http://x", request=lambda u, b: {},
                              stream_request=lambda u, b: iter(chunks))
        registry = Registry()
        register_system_tools(registry)

        class Mem:
            def get(self, q):
                return []

        class TTS:
            def speak(self, text):
                return {"ok": True}

        class VisionStub:
            def look(self, b64, q):
                return {"ok": True}

        spoken = []
        agent = Agent(cfg, client, registry, Mem(), TTS(), VisionStub(),
                      lambda q: True, speak_cb=spoken.append)
        res = agent.handle("tell me a fun fact about mars")
        assert spoken == ["just words no end"]
        assert res["spoken"] == "just words no end"

    def test_tool_call_round_trip(self):
        agent, fake, spoken = make_agent(
            [
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "list_dir", "arguments": {"path": "."}}}]},                {"role": "assistant", "content": "folder listed"},
            ]
        )
        res = agent.handle("list my files")
        assert res["actions"] == ["list_dir"]
        assert res["spoken"] == "folder listed"
        # history: user, assistant(tool_calls), tool, assistant(final)
        roles = [m["role"] for m in agent.history]
        assert roles == ["user", "assistant", "tool", "assistant"]
        tool_msg = agent.history[2]
        assert tool_msg["tool_name"] == "list_dir"

    def test_system_prompt_and_tools_every_call(self):
        agent, fake, spoken = make_agent(
            [
                {"role": "assistant", "content": "one"},
                {"role": "assistant", "content": "two"},
            ]
        )
        agent.handle("a")
        agent.handle("b")
        for url, body in fake.calls:
            assert body["messages"][0]["role"] == "system"
            assert "DEXIWA" in body["messages"][0]["content"]
            assert any(t["function"]["name"] == "list_dir" for t in body["tools"])

    def test_batched_tool_calls_one_round(self):
        # Fix 2: several independent tools in ONE reply all dispatch in that
        # same round — one generation for N actions, not N generations.
        # (v12.4: volume_get/volume_set instead of battery_status — both go
        # through the injected ctx.run, so the test is hermetic: containers
        # have no /sys/class/power_supply and a failing tool would exercise
        # the F5 dead-tool guard instead of the batching contract)
        batched = {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "volume_get", "arguments": {}}},
            {"function": {"name": "volume_set", "arguments": {"percent": 50}}},
        ]}
        agent, fake, spoken = make_agent(
            [batched, {"role": "assistant", "content": "Done, boss."}]
        )
        agent.ctx.run = lambda cmd, stdin_text="": (0, "50%", "")
        res = agent.handle("volume check and set please")
        assert res["actions"] == ["volume_get", "volume_set"]  # both in round 1
        assert len(fake.calls) == 2  # 1 tool round + 1 final reply, not 3 calls
        roles = [m["role"] for m in agent.history]
        assert roles == ["user", "assistant", "tool", "tool", "assistant"]

    def test_tool_result_truncated_to_400(self):
        # Fix 3: tool results are capped at 400 chars — prompt re-eval is the
        # hidden CPU tax on every round (was 2000).
        batched = {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "run_command",
                          "arguments": {"command": "echo spam"}}}
        ]}
        agent, fake, spoken = make_agent(
            [batched, {"role": "assistant", "content": "ok."}]
        )
        agent.ctx.run = lambda cmd, stdin_text="": (0, "y" * 5000, "")
        agent.handle("run it")
        tool_msgs = [m for m in agent.history if m["role"] == "tool"]
        assert tool_msgs and all(len(m["content"]) <= 400 for m in tool_msgs)

    def test_max_rounds_stops_gracefully(self):
        tool_reply = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "list_dir", "arguments": {"path": "."}}}]}
        agent, fake, spoken = make_agent([tool_reply] * 10)
        res = agent.handle("loop forever")
        assert res["actions"] == ["list_dir"] * 3  # max_tool_rounds
        assert "too long" in res["spoken"]

    def test_thinking_stripped_before_speak(self):
        OPEN, CLOSE = "<" + "think>", "</" + "think>"
        agent, fake, spoken = make_agent(
            [{"role": "assistant", "content": f"{OPEN}ponder{CLOSE}Hi boss!"}]
        )
        res = agent.handle("feed the fish twice today")
        assert res["spoken"] == "Hi boss!"
        assert "ponder" not in spoken[0]

    def test_memory_hits_injected(self):
        agent, _, _ = make_agent([{"role": "assistant", "content": "ok"}], mem_hits=["likes fish"])
        agent.handle("what do I like")
        user_msg = agent.history[0]["content"]
        assert "[remembered about you: likes fish]" in user_msg

    def test_ollama_error_no_crash(self):
        def dead(url, body):
            raise OllamaError("cannot reach")

        cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxa-")})
        client = OllamaClient("http://x", request=dead)
        registry = Registry()
        register_system_tools(registry)
        spoken = []
        agent = Agent(cfg, client, registry, Memory(tempfile.mkdtemp(prefix="dxam-") + "/m.json"), None, None, lambda q: True, speak_cb=spoken.append)
        res = agent.handle("open the pod bay doors hal")
        assert "brain is not answering" in res["spoken"]
        assert res["actions"] == []

    def test_dangerous_tool_denied(self):
        agent, _, _ = make_agent(
            [
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_command", "arguments": {"command": "ls"}}}]},
                {"role": "assistant", "content": "done then"},
            ],
            confirm=lambda q: False,
        )
        res = agent.handle("run ls")
        # tool result recorded as denied, model sees it and answers
        tool_result = [m for m in agent.history if m["role"] == "tool"][0]
        assert "denied_by_user" in tool_result["content"]

    def test_arguments_object_passes_through(self):
        # Ollama sends arguments as an OBJECT (verified) — dispatch must accept it
        agent, _, _ = make_agent(
            [
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "list_dir", "arguments": {"path": "."}}}]},
                {"role": "assistant", "content": "ok"},
            ]
        )
        res = agent.handle("go")
        assert res["actions"] == ["list_dir"]


class TestSpeech:
    def test_vad_splits_silence_burst_silence(self):
        import array as _a

        rate = 16000
        silence = _a.array("h", [0] * rate)          # 1s
        burst = _a.array("h", [20000] * rate)       # 1s loud
        pcm = (silence + burst + silence).tobytes()
        segs = vad_split(pcm, rate)
        assert len(segs) == 1
        start, end = segs[0]
        assert 700 <= start <= 1300   # starts within the loud second
        assert 1300 <= end <= 2100    # ends after hangover

    def test_vad_all_silence(self):
        assert vad_split(b"\x00" * 32000, 16000) == []

    def test_vad_empty(self):
        assert vad_split(b"", 16000) == []

    def test_transcriber_unavailable(self):
        t = Transcriber("small")
        # faster-whisper is not installed in CI: contract = clean raise
        try:
            t._ensure_model()
        except TranscriberUnavailable:
            pass  # expected here
        except Exception:
            pytest.fail("unexpected error from missing faster-whisper")

    def test_piper_not_installed(self):
        def dead_runner(cmd, stdin_text=""):
            return 127, "", "No module named piper_tts"

        tts = PiperTTS("voice.onnx", runner=dead_runner)
        res = tts.speak("hello")
        assert res["ok"] is False and "piper failed" in res["error"]

    def test_piper_speaks_via_module_form(self):
        import pathlib

        from dexiwa.speech import _sys_executable

        calls = []

        def fake_runner(cmd, stdin_text=""):
            calls.append(cmd)
            pathlib.Path("/tmp/dexiwa_tts.wav").write_bytes(b"RIFF")
            return 0, "", ""

        tts = PiperTTS("en_US-lessac-medium", runner=fake_runner)
        res = tts.speak("**hello** (world)")
        assert res["ok"], res
        # markdown stripped, text passed after -- per verified piper1-gpl CLI
        # (2026-12-25 re-probe: the pip module is invoked with the CURRENT
        # interpreter, not a bare "python3" — same env the package is in)
        assert calls[0] == [
            _sys_executable(), "-m", "piper_tts", "-m", "en_US-lessac-medium",
            "-f", "/tmp/dexiwa_tts.wav", "--", "hello world",
        ]

    def test_piper_falls_back_to_binary_form(self):
        import pathlib

        from dexiwa.speech import _sys_executable

        calls = []

        def fake_runner(cmd, stdin_text=""):
            calls.append(cmd)
            if cmd[0] == _sys_executable():
                return 1, "", "No module named piper_tts"
            pathlib.Path("/tmp/dexiwa_tts.wav").write_bytes(b"RIFF")
            return 0, "", ""

        tts = PiperTTS("v.onnx", runner=fake_runner)
        res = tts.speak("hi")
        assert res["ok"], res
        assert calls[1] == ["piper", "-m", "v.onnx", "-f", "/tmp/dexiwa_tts.wav"]

    def test_piper_empty_text(self):
        tts = PiperTTS("v.onnx", runner=lambda c: (0, "", ""))
        assert tts.speak("  ").get("error") == "nothing_to_say"


class TestVision:
    def test_look_prompt_mentions_question(self):
        assert "the error dialog" in look_prompt("the error dialog")

    def test_vision_loop_unloads_brain_and_describes(self):
        calls = []

        def fake(url, body):
            calls.append((url, body))
            if body is not None and body.get("keep_alive") == 0 and body.get("messages") == []:
                return {"done_reason": "unload", "done": True}
            return {"message": {"role": "assistant", "content": "a red button center"}, "done": True}

        client = OllamaClient("http://x", request=fake)
        v = VisionLoop(client, "qwen3.5:2b", "moondream")
        res = v.look("b64data", "where is the button")
        assert res["ok"] and res["description"] == "a red button center"
        unload_calls = [c for c in calls if c[1] and c[1].get("keep_alive") == 0]
        assert any(c[1]["model"] == "qwen3.5:2b" for c in unload_calls)  # brain unloaded
        look_calls = [c for c in calls if c[1] and c[1].get("messages") and c[1]["messages"][-1].get("images")]
        assert look_calls and look_calls[0][1]["model"] == "moondream"
        assert look_calls[0][1]["keep_alive"] == 0  # eyes expire immediately

    def test_vision_error_returns_dict(self):
        def dead(url, body):
            raise OllamaError("nope")

        client = OllamaClient("http://x", request=dead)
        v = VisionLoop(client, "brain", "eyes")
        res = v.look("b", "?")
        assert res["ok"] is False and "nope" in res["error"]


class TestPromptContracts:
    def test_batching_rule_in_system_prompt(self):
        # Fix 2 pinned at the prompt level: the old "one tool per reply"
        # rule (root cause 2) must never come back.
        from dexiwa.prompts import system_prompt
        p = system_prompt(["list_dir"])
        assert "ONE reply" in p
        assert "One tool call per reply" not in p
