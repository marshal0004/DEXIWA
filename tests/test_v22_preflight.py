"""v22 contract tests: the preflight + the two cloud-brain live fixes.

Every test pins a root cause from the 2027-01-01 live log:
- `[tools] UI-TARS island OFF — llama-server not answering` -> the
  preflight: discovery, the exact server argv, spawn + health-wait,
  idempotence, and the a11y lifecycle door.
- `groq failed: HTTP 403: error code: 1010` -> the named User-Agent
  (groq's edge WAF bans the default python-urllib signature).
- `google failed: HTTP 400: ... missing a thought_signature in
  functionCall parts` -> extra_content preserved for google providers
  and Google's documented placeholder stamped on unsigned failover
  calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dexiwa import preflight
from dexiwa.config import Config


class _Cfg(Config):
    """A config with a writable data_dir (the preflight logs there)."""

    def __init__(self, tmp: Path, **kw):
        super().__init__(data_dir=str(tmp))
        for k, v in kw.items():
            setattr(self, k, v)


def _make_home(tmp: Path) -> Path:
    """The user's real layout in miniature: ~/llama/llama-b13368/llama-server
    + ~/models/ui-tars/{UI-TARS gguf, mmproj gguf}."""
    home = tmp / "home"
    (home / "llama" / "llama-b13368").mkdir(parents=True)
    binp = home / "llama" / "llama-b13368" / "llama-server"
    binp.write_text("#!/bin/sh\nexit 0\n")
    binp.chmod(0o755)
    models = home / "models" / "ui-tars"
    models.mkdir(parents=True)
    (models / "UI-TARS-2B-SFT-Q4_K_M.gguf").write_bytes(b"m" * 16)
    (models / "mmproj-UI-TARS-2B-SFT-f16.gguf").write_bytes(b"p" * 16)
    return home


# --------------------------------------------------------------- discovery


class TestDiscovery:
    def test_the_users_real_layout_is_autodiscovered(self, tmp_path):
        home = _make_home(tmp_path)
        cfg = _Cfg(tmp_path)
        assert preflight.discover_llama_bin(cfg, home=home) == \
            str(home / "llama" / "llama-b13368" / "llama-server")
        model, mmproj = preflight.discover_ui_tars_models(cfg, home=home)
        assert model.endswith("UI-TARS-2B-SFT-Q4_K_M.gguf")
        assert mmproj.endswith("mmproj-UI-TARS-2B-SFT-f16.gguf")

    def test_the_newest_llama_build_wins(self, tmp_path):
        home = _make_home(tmp_path)
        newer = home / "llama" / "llama-b14000" / "llama-server"
        newer.parent.mkdir(parents=True, exist_ok=True)
        newer.write_text("#!/bin/sh\nexit 0\n")
        newer.chmod(0o755)
        import os

        os.utime(newer, (2_000_000_000, 2_000_000_000))  # the future
        cfg = _Cfg(tmp_path)
        assert preflight.discover_llama_bin(cfg, home=home) == str(newer)

    def test_a_configured_but_missing_binary_is_an_honest_miss(self, tmp_path):
        cfg = _Cfg(tmp_path, uitars_llama_bin=str(tmp_path / "nope"))
        assert preflight.discover_llama_bin(cfg, home=tmp_path) is None

    def test_configured_paths_win_over_the_glob(self, tmp_path):
        home = _make_home(tmp_path)
        other = tmp_path / "elsewhere"
        other.mkdir()
        binp = other / "llama-server"
        binp.write_text("#!/bin/sh\nexit 0\n")
        binp.chmod(0o755)
        model = other / "my.gguf"
        model.write_bytes(b"m")
        mmproj = other / "my-mmproj.gguf"
        mmproj.write_bytes(b"p")
        cfg = _Cfg(tmp_path, uitars_llama_bin=str(binp),
                   uitars_model_file=str(model),
                   uitars_mmproj_file=str(mmproj))
        assert preflight.discover_llama_bin(cfg, home=home) == str(binp)
        got_model, got_mmproj = preflight.discover_ui_tars_models(
            cfg, home=home)
        assert got_model == str(model)
        assert got_mmproj == str(mmproj)


# ------------------------------------------------------------- the argv


class TestServerArgv:
    def test_the_exact_command_line(self, tmp_path):
        cfg = _Cfg(tmp_path, uitars_url="http://127.0.0.1:8080/v1",
                   uitars_model="ui-tars-2b",
                   uitars_min_image_tokens=1024,
                   uitars_max_image_tokens=1536,
                   uitars_server_extra_args="-ngl 99 -c 4096")
        argv = preflight.uitars_server_argv(
            cfg, "/bin/llama-server", "/m.gguf", "/p.gguf")
        assert argv == [
            "/bin/llama-server",
            "-m", "/m.gguf",
            "--mmproj", "/p.gguf",
            "--host", "127.0.0.1",
            "--port", "8080",
            "--alias", "ui-tars-2b",
            "--image-min-tokens", "1024",
            "--image-max-tokens", "1536",
            "-ngl", "99", "-c", "4096",
        ]

    def test_host_and_port_come_from_the_url(self, tmp_path):
        cfg = _Cfg(tmp_path, uitars_url="http://127.0.0.1:9090/v1",
                   uitars_server_extra_args="")
        argv = preflight.uitars_server_argv(
            cfg, "/bin/llama-server", "/m.gguf", "/p.gguf")
        assert "--port" in argv
        assert argv[argv.index("--port") + 1] == "9090"


# ------------------------------------------------------- ensure the server


class _FakeProc:
    def __init__(self, rc=None):
        self.pid = 4242
        self.returncode = rc
        self._rc = rc

    def poll(self):
        return self._rc


class TestEnsureUitarsServer:
    def test_already_answering_means_no_spawn(self, tmp_path, monkeypatch):
        cfg = _Cfg(tmp_path)
        calls = []
        monkeypatch.setattr(preflight, "uitars_available",
                            lambda url, timeout=2.5: calls.append(url) or True)
        ok, note = preflight.ensure_uitars_server(
            cfg, popen=lambda *a, **k: calls.append("spawn"))
        assert ok and "already answering" in note
        assert calls == [cfg.uitars_url]

    def test_dry_run_never_spawns(self, tmp_path, monkeypatch):
        cfg = _Cfg(tmp_path)
        monkeypatch.setattr(preflight, "uitars_available",
                            lambda url, timeout=2.5: False)
        ok, note = preflight.ensure_uitars_server(
            cfg, spawn=False, popen=lambda *a, **k: pytest.fail("no spawn"))
        assert not ok and "dry run" in note

    def test_missing_binary_reports_the_config_knob(self, tmp_path, monkeypatch):
        cfg = _Cfg(tmp_path, uitars_llama_bin=str(tmp_path / "nope"))
        monkeypatch.setattr(preflight, "uitars_available",
                            lambda url, timeout=2.5: False)
        monkeypatch.setattr(preflight, "_vram_warning", lambda: None)
        ok, note = preflight.ensure_uitars_server(cfg)
        assert not ok and "uitars_llama_bin" in note

    def test_spawn_then_health_poll_success(self, tmp_path, monkeypatch):
        home = _make_home(tmp_path)
        cfg = _Cfg(tmp_path, uitars_llama_bin="",
                   uitars_start_timeout_s=5.0)
        # health flips to True after the first poll
        state = {"up": False}

        def fake_available(url, timeout=2.5):
            return state["up"]

        spawned = {}

        def fake_popen(argv, **kwargs):
            spawned["argv"] = argv
            spawned["kwargs"] = kwargs
            state["up"] = True  # the server is up the moment it spawns
            return _FakeProc()

        monkeypatch.setattr(preflight, "uitars_available", fake_available)
        monkeypatch.setattr(preflight, "_vram_warning", lambda: None)
        ok, note = preflight.ensure_uitars_server(
            cfg, popen=fake_popen, home=home)
        assert ok, note
        assert "pid 4242" in note
        argv = spawned["argv"]
        assert argv[0].endswith("llama-server")
        assert "--image-min-tokens" in argv
        assert spawned["kwargs"]["start_new_session"] is True  # detached
        # the log file was created under <data_dir>/logs/
        assert (tmp_path / "logs" / "uitars-server.log").exists()

    def test_a_server_that_dies_shows_the_log_tail(self, tmp_path, monkeypatch):
        home = _make_home(tmp_path)
        cfg = _Cfg(tmp_path)

        def fake_popen(argv, **kwargs):
            log = Path(kwargs["stdout"].name)
            log.write_text("cudaMalloc failed: out of memory")
            return _FakeProc(rc=1)

        monkeypatch.setattr(preflight, "uitars_available",
                            lambda url, timeout=2.5: False)
        monkeypatch.setattr(preflight, "_vram_warning", lambda: None)
        ok, note = preflight.ensure_uitars_server(
            cfg, popen=fake_popen, home=home, timeout_s=3.0)
        assert not ok
        assert "exited immediately" in note
        assert "out of memory" in note

    def test_empty_url_is_the_disabled_island(self, tmp_path):
        cfg = _Cfg(tmp_path, uitars_url="")
        ok, note = preflight.ensure_uitars_server(cfg)
        assert not ok and "disabled" in note


# ------------------------------------------------------------------ a11y


class TestA11y:
    def test_the_v19_lifecycle_door_is_used(self, tmp_path, monkeypatch):
        from dexiwa.platform import atspi

        calls = []
        monkeypatch.setattr(atspi, "a11y_switch_on", lambda *a, **k:
                            calls.append(1) or True)
        cfg = _Cfg(tmp_path, preflight_a11y=True)
        note = preflight.ensure_a11y(cfg, flip=True, quiet=True)
        assert calls == [1]
        assert "switched on" in note

    def test_preflight_a11y_false_leaves_the_bus_alone(self, tmp_path):
        cfg = _Cfg(tmp_path, preflight_a11y=False)
        note = preflight.ensure_a11y(cfg, flip=True, quiet=True)
        assert "left alone" in note


# ------------------------------------------------------- run_preflight


class TestRunPreflight:
    def test_disabled_is_a_no_op(self, tmp_path, capsys):
        cfg = _Cfg(tmp_path, preflight_enabled=False)
        report = preflight.run_preflight(cfg, quiet=True)
        assert report == {"skipped": True}

    def test_the_full_report_shape(self, tmp_path, monkeypatch):
        cfg = _Cfg(tmp_path)
        monkeypatch.setattr(preflight, "ensure_uitars_server",
                            lambda cfg, **k: (True, "started (pid 1)"))
        monkeypatch.setattr(preflight, "ensure_a11y",
                            lambda cfg, **k: "switched on (restore at exit)")
        report = preflight.run_preflight(cfg, quiet=True)
        assert report["uitars"] == (True, "started (pid 1)")
        assert report["a11y"] == "switched on (restore at exit)"
        for key in ("brain", "portal", "ydotool"):
            assert isinstance(report[key], str) and report[key]


# ------------------------------------------------- the cloud-brain fixes


class TestUserAgent:
    def test_every_cloud_request_carries_a_named_ua(self, monkeypatch):
        """groq's edge WAF: HTTP 403 code 1010 on python-urllib."""
        from dexiwa import brain_router as br

        captured = {}

        class _Resp:
            def __init__(self):
                self.status = 200

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": "meow"}}]
                }).encode()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            captured["headers"] = dict(req.headers)
            captured["url"] = req.full_url
            return _Resp()

        monkeypatch.setattr(br.urllib.request, "urlopen", fake_urlopen)
        provider = br.CloudProvider(
            "groq", "https://api.groq.com/openai/v1", "k",
            "openai/gpt-oss-20b", "openai/gpt-oss-20b")
        router = br.BrainRouter([provider], local=None, timeout=30)
        reply = router.chat("m", [{"role": "user", "content": "hi"}])
        assert reply["content"] == "meow"
        assert "dexiwa" in captured["headers"].get("User-agent", "")


class TestThoughtSignature:
    """google failed: HTTP 400 'Function call is missing a
    thought_signature in functionCall parts' (the user's live log)."""

    ASSISTANT = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "web_search",
                         "arguments": "{\"query\": \"arch wallpapers\"}"},
        }],
    }
    SIGNED = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "web_search", "arguments": "{}"},
            "extra_content": {"google": {"thought_signature": "CqQBAXJ1"}},
        }],
    }

    def test_google_preserves_a_real_signature(self):
        from dexiwa.brain_router import _sanitize_openai_history as s

        history = [self.SIGNED, {"role": "tool", "content": "ok"}]
        out = s(history, google=True)
        call = out[0]["tool_calls"][0]
        assert call["extra_content"] == {"google": {
            "thought_signature": "CqQBAXJ1"}}

    def test_google_stamps_the_placeholder_on_unsigned_failover_calls(self):
        from dexiwa.brain_router import _sanitize_openai_history as s

        history = [self.ASSISTANT, {"role": "tool", "content": "ok"}]
        out = s(history, google=True)
        call = out[0]["tool_calls"][0]
        assert call["extra_content"]["google"]["thought_signature"] == \
            "skip_thought_signature_validator"

    def test_strict_providers_keep_the_old_behaviour(self):
        from dexiwa.brain_router import _sanitize_openai_history as s

        history = [self.SIGNED, {"role": "tool", "content": "ok"}]
        out = s(history, google=False)
        assert "extra_content" not in out[0]["tool_calls"][0]

    def test_build_body_routes_the_flag_by_provider_base(self, monkeypatch):
        from dexiwa.brain_router import BrainRouter, CloudProvider

        router = BrainRouter([], local=None, timeout=5)
        google = CloudProvider(
            "google", "https://generativelanguage.googleapis.com/v1beta/openai",
            "k", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite")
        groq = CloudProvider(
            "groq", "https://api.groq.com/openai/v1", "k",
            "openai/gpt-oss-20b", "openai/gpt-oss-20b")
        history = [self.ASSISTANT, {"role": "tool", "content": "ok"}]
        body_g = router._build_body(google, history, [], None, {}, False)
        body_q = router._build_body(groq, history, [], None, {}, False)
        assert body_g["messages"][0]["tool_calls"][0].get(
            "extra_content", {}).get("google", {}).get(
                "thought_signature") == "skip_thought_signature_validator"
        assert "extra_content" not in body_q["messages"][0]["tool_calls"][0]
