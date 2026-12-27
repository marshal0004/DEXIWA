"""Contract tests for the v8 live fixes (2026-12-27 conversation.txt).

Four root causes from the live log, each pinned here:

1. FALSE-FAIL ON HANDOFF LAUNCH: "open firefox" while Firefox ran — the
   launcher IPCs the running instance and exits 0; the old probe called
   that "launch failed: process exited immediately (code 0)" and the brain
   retried 3+ times per turn. _real_spawn: rc 0 IS success now (localdive
   actions/apps.py _launch semantics).
2. WRONG-BROWSER URL: open_url went through xdg-open -> the DEFAULT
   browser (Chromium on the live box) while the user asked for Firefox.
   open_url now takes browser="firefox" and launches the resolved browser
   binary directly (remote semantics: new tab in the running instance).
3. BLIND ON GNOME: grim cannot capture on GNOME ("compositor doesn't
   support the screen capture protocol") and gnome-screenshot/spectacle
   were not installed — the cat answered "the screen seems completely
   black". WaylandScreen now tries GNOME Shell's own D-Bus screenshot API
   via gdbus (zero new packages on any GNOME session).
4. THE NOISE GATE: "(coughing)", "Ah", "IP", "7" each burned a 10-30 s
   4B brain turn answering garbage. _is_non_speech filters whisper's
   paralinguistic events and micro-fillers BEFORE any model is paid for.
5. THE WATCHDOG: the "check my IP" turn produced NO output for 2m13s+
   while holding the busy lock (stalled socket or slow-forever gen).
   OllamaClient.stream_chat now has a wall-clock deadline (default 90 s).
"""

import tempfile
import time

import pytest

from dexiwa.agent import Agent, _is_non_speech
from dexiwa.config import get_config
from dexiwa.memory import Memory
from dexiwa.ollama_client import OllamaClient, OllamaError
from dexiwa.tools.desktop import open_url
from dexiwa.tools.registry import Registry


class _FakeSpawnCtx:
    """ToolContext with a recording spawn (desktop tools' success path)."""

    def __init__(self, spawn_result):
        self._spawn_result = spawn_result
        self.spawned = []

    def spawn(self, argv):
        self.spawned.append(list(argv))
        return dict(self._spawn_result)


# ---- 1. spawn handoff semantics --------------------------------------


class TestSpawnHandoff:
    def test_exit_zero_is_success(self):
        from dexiwa.agent import Agent as A  # noqa: NMC

        # `true` exits 0 immediately = handed off to a running instance
        res = A._real_spawn(["true"])
        assert res["ok"] is True
        assert res.get("handed_off") is True

    def test_still_running_is_success(self):
        res = Agent._real_spawn(["sleep", "5"])
        assert res["ok"] is True
        assert "handed_off" not in res

    def test_nonzero_exit_is_failure(self):
        res = Agent._real_spawn(["false"])  # exits 1
        assert res["ok"] is False
        assert "code 1" in res["error"]

    def test_missing_binary_is_failure(self):
        res = Agent._real_spawn(["no-such-binary-dexiwa"])
        assert res["ok"] is False


# ---- 2. open_url browser targeting -----------------------------------


class TestOpenUrlBrowser:
    def test_default_is_xdg_open(self):
        ctx = _FakeSpawnCtx({"ok": True, "pid": 7})
        res = open_url(ctx, {"url": "youtube.com"})
        assert res["ok"] is True
        assert ctx.spawned[0][0] == "xdg-open"
        assert res["browser"].startswith("xdg-open")

    def test_named_browser_launches_its_binary(self, monkeypatch):
        monkeypatch.setattr(
            "dexiwa.tools.desktop.resolve_app",
            lambda name: {"argv": ["/usr/lib/firefox/firefox"], "via": "firefox"},
        )
        ctx = _FakeSpawnCtx({"ok": True, "pid": 9, "handed_off": True})
        res = open_url(ctx, {"url": "https://youtube.com", "browser": "firefox"})
        assert res["ok"] is True
        assert ctx.spawned[0] == ["/usr/lib/firefox/firefox", "https://youtube.com"]
        assert res["browser"] == "firefox"

    def test_unresolvable_browser_reports_the_error(self, monkeypatch):
        monkeypatch.setattr(
            "dexiwa.tools.desktop.resolve_app",
            lambda name: {"error": "app_not_found: firefox"},
        )
        ctx = _FakeSpawnCtx({"ok": True})
        res = open_url(ctx, {"url": "youtube.com", "browser": "firefox"})
        assert res["ok"] is False
        assert "app_not_found" in res["error"]
        assert ctx.spawned == []

    def test_spawn_failure_propagates(self):
        ctx = _FakeSpawnCtx({"ok": False, "error": "boom"})
        res = open_url(ctx, {"url": "youtube.com"})
        assert res["ok"] is False

    def test_schema_has_browser_param(self):
        from dexiwa.tools.desktop import register_desktop_tools

        reg = Registry()
        register_desktop_tools(reg)
        assert "browser" in reg.tools["open_url"].schema["properties"]


# ---- 3. GNOME Shell D-Bus eyes ---------------------------------------


class TestGnomeShellCapture:
    @staticmethod
    def _screen_with(runner, which, mss_fallback=lambda: None):
        from dexiwa.platform.screen import WaylandScreen

        return WaylandScreen(runner=runner, which=which, mss_fallback=mss_fallback)

    def test_gdbus_call_built_and_parsed(self):
        from dexiwa.platform.screen import _gnome_shell_capture, GNOME_SHELL_SHOT

        # the exact wire contract: org.gnome.Shell.Screenshot(true, false, path)
        assert GNOME_SHELL_SHOT[:6] == [
            "gdbus", "call", "--session", "--dest", "org.gnome.Shell.Screenshot",
            "--object-path",
        ]

        def runner(argv, timeout):
            assert argv[:6] == GNOME_SHELL_SHOT[:6]
            assert argv[-3:] == ["true", "false", "/tmp/x.png"]
            return 0, "(true, '/tmp/x.png')", ""

        import os as _os

        try:  # a real tiny PNG so the ok-branch sees a file
            with open("/tmp/x.png", "wb") as fh:
                fh.write(bytes.fromhex("89504e470d0a1a0a"))
            ok, used, err = _gnome_shell_capture(
                runner, lambda n: "/usr/bin/gdbus", "/tmp/x.png"
            )
            assert ok is True and used == "/tmp/x.png"
        finally:
            _os.path.exists("/tmp/x.png") and _os.unlink("/tmp/x.png")

    def _png(self, tmp_path, name="shot.png"):
        from PIL import Image

        p = tmp_path / name
        Image.new("RGB", (40, 30), (10, 200, 30)).save(p)
        return str(p)

    def test_capture_falls_through_to_gnome_shell(self, tmp_path):
        shot_path = self._png(tmp_path)

        def runner(argv, timeout):
            if argv[0] == "grim":
                return 1, "", "grim: compositor doesn't support the protocol"
            if argv[0] == "gdbus":
                # the shell wrote to its own path and told us where
                return 0, f"(true, '{shot_path}')", ""
            return 1, "", "unexpected"

        # only grim + gdbus available; gnome-screenshot/spectacle absent
        def which(name):
            return {"grim": "/usr/bin/grim", "gdbus": "/usr/bin/gdbus"}.get(name)

        screen = self._screen_with(runner, which)
        shot = screen.capture()
        assert shot.origin == (0, 0)
        assert shot.image.size == (40, 30)
        assert screen._method == "gnome-shell"

    def test_gnome_failure_reports_in_error(self):
        def runner(argv, timeout):
            if argv[0] == "grim":
                return 1, "", "grim: no protocol"
            if argv[0] == "gdbus":
                return 1, "", "Error: GDBus.Error:unknown method"
            return 1, "", "x"

        def which(name):
            return {"grim": "/grim", "gdbus": "/gdbus"}.get(name)

        screen = self._screen_with(runner, which, mss_fallback=lambda: None)
        with pytest.raises(RuntimeError) as e:
            screen.capture()
        assert "grim" in str(e.value) and "gnome" in str(e.value)


# ---- 4. the noise gate -----------------------------------------------


class TestNoiseGate:
    def test_noise_words(self):
        for t in ["(coughing)", "(crashing)", "(music)", "Ah", "ah.", "Uh",
                  "IP", "ip", "7", "i", "umm", "hmm?", "Hmm", "Oof!", "wow"]:
            assert _is_non_speech(t) is True, t

    def test_real_commands_pass(self):
        for t in ["open firefox", "what time is it", "check my IP address",
                  "now search youtube.com", "hello", "ok",
                  "yes, type youtube.com on firefox"]:
            assert _is_non_speech(t) is False, t

    def test_gate_never_raises_on_garbage(self):
        for t in ["", "   ", "???", "\n\t", "((((", 123, None]:
            _is_non_speech(t)  # must not raise

    def test_noise_turn_makes_zero_model_calls(self):
        """The live failure: 'Ah' burned a 10-30 s 4B turn. Now: route
        'noise', zero client calls, nothing spoken."""
        home = tempfile.mkdtemp(prefix="dxv8-")
        cfg = get_config(env={"DEXIWA_HOME": home})
        cfg.max_tool_rounds = 2
        cfg.decision_model = ""
        calls = []

        def fake_request(url, body):
            calls.append((url, body))
            return {"message": {"role": "assistant", "content": "should not run"}}

        client = OllamaClient("http://x", request=fake_request)
        spoken = []

        class VisionStub:
            def look(self, b64, q):
                return {"ok": True, "description": "x"}

        agent = Agent(cfg, client, Registry(), Memory(home + "/m.json"),
                      None, VisionStub(), lambda q: True,
                      speak_cb=spoken.append)
        res = agent.handle("(coughing)")
        assert res["route"] == "noise"
        assert res["spoken"] == ""
        assert calls == []  # the whole point: no model paid
        res2 = agent.handle("Ah")
        assert res2["route"] == "noise"
        assert calls == [] and spoken == []


# ---- 5. the watchdog --------------------------------------------------


class TestWatchdog:
    def test_stalled_stream_raises_after_deadline(self):
        def slow_stream(url, body):
            yield {"message": {"role": "assistant", "content": "par"}, "done": False}
            time.sleep(0.25)  # longer than the 0.05 s budget
            yield {"message": {"role": "assistant", "content": "tial"}, "done": True}

        client = OllamaClient("http://x", stream_request=slow_stream, timeout=0.05)
        with pytest.raises(OllamaError) as e:
            client.stream_chat("m", [{"role": "user", "content": "hi"}])
        assert "watchdog" in str(e.value)

    def test_healthy_stream_finishes_within_budget(self):
        def fast_stream(url, body):
            yield {"message": {"role": "assistant", "content": "meow"}, "done": True}

        client = OllamaClient("http://x", stream_request=fast_stream, timeout=5)
        msg = client.stream_chat("m", [{"role": "user", "content": "hi"}])
        assert msg["content"] == "meow"

    def test_default_budget_is_sane(self):
        from dexiwa.ollama_client import STREAM_TIMEOUT_S

        assert 30 <= STREAM_TIMEOUT_S <= 180  # 90: ~2.4x the slowest live turn

    def test_build_agent_passes_config_budget(self):
        from dexiwa.main import build_agent

        cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxv8b-")})
        cfg.brain_timeout_s = 33.0
        agent = build_agent(cfg)
        assert agent.client.timeout == 33.0
