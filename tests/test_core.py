"""Tests for config, prompts, memory (Module 1 contracts)."""

from pathlib import Path

from dexiwa.config import Config, get_config
from dexiwa.memory import Memory
from dexiwa.prompts import action_prompt, strip_thinking, system_prompt

OPEN = "<" + "think>"
CLOSE = "</" + "think>"


class TestConfig:
    def test_defaults_and_paths(self, tmp_path):
        # v12 hermetic: a fresh tmp_path per run — the old hardcoded
        # /tmp/dexhome kept state from previous verify.sh runs (a stale
        # config.json there flipped defaults) and produced env-only failures.
        cfg = get_config(env={"HOME": str(tmp_path)})
        assert cfg.ollama_url == "http://127.0.0.1:11434"
        assert cfg.db_path.endswith("dexiwa.db")
        assert cfg.data_dir == str(tmp_path / ".local/share/dexiwa")
        assert cfg.max_tool_rounds >= 1

    def test_dexiwa_home_override(self, tmp_path):
        cfg = get_config(env={"DEXIWA_HOME": str(tmp_path)})
        assert cfg.data_dir == str(tmp_path)
        assert cfg.db_path == str(tmp_path / "dexiwa.db")

    def test_ollama_host_env(self):
        cfg = get_config(env={"OLLAMA_HOST": "http://192.168.1.5:11434"})
        assert cfg.ollama_url == "http://192.168.1.5:11434"
        cfg = get_config(env={"OLLAMA_HOST": "127.0.0.1:11435"})
        assert cfg.ollama_url == "http://127.0.0.1:11435"

    def test_json_round_trip(self, tmp_path):
        cfg = get_config(env={"DEXIWA_HOME": str(tmp_path)})
        cfg.brain_model = "testbrain:1b"
        text = cfg.to_json()
        cfg2 = Config.from_json(text)
        assert cfg2.brain_model == "testbrain:1b"
        assert cfg2.db_path == cfg.db_path

    def test_corrupt_config_file_falls_back(self, tmp_path):
        (tmp_path / "config.json").write_text("{not json")
        cfg = get_config(env={"DEXIWA_HOME": str(tmp_path)})
        # 2026-12-25 swap: ONE hybrid qwen3.5:2b (chat + VLM) replaces the
        # qwen3:4b brain + moondream eyes pair
        assert cfg.brain_model == "qwen3.5:2b"  # default survives
        assert cfg.vision_model == "qwen3.5:2b"  # same hybrid weights
        # v13.2: the fast router targets the ONE model the box actually has
        # pulled (qwen3.5:2b) — the old 0.8b default was never pulled, so
        # every fast-lane call 404'd and silently escalated.
        assert cfg.decision_model == "qwen3.5:2b"
        assert cfg.num_predict == 300  # generation cap: no runaway CoT


class TestPrompts:
    def test_system_prompt_lists_tools(self):
        sp = system_prompt(["open_app", "click"])
        assert "DEXIWA" in sp
        assert "open_app" in sp and "click" in sp
        assert "XXX" not in sp and "TODO" not in sp

    def test_action_prompt_verbatim(self):
        assert action_prompt("open   firefox  now") == "open   firefox  now"

    def test_strip_thinking_terminated(self):
        assert strip_thinking(f"hi {OPEN}secret{CLOSE} there") == "hi there"

    def test_strip_thinking_unterminated(self):
        assert strip_thinking(f"yo {OPEN}leaked") == "yo"

    def test_strip_thinking_plain(self):
        assert strip_thinking("just normal words") == "just normal words"


class TestMemory:
    def test_roundtrip_and_get(self, tmp_path):
        m = Memory(str(tmp_path / "mem.json"))
        m.add("User hates VSCode", ["editor"])
        m.add("User likes fish", ["food"])
        assert len(m.get("hates")) == 1
        assert "VSCode" in m.get("hates vscode")[0]["text"]
        assert m.get("")[0]["text"] == "User likes fish"  # newest first

    def test_forget(self, tmp_path):
        m = Memory(str(tmp_path / "mem.json"))
        m.add("first")
        m.add("second")
        removed = m.forget(0)  # position in reversed list = newest
        assert removed["text"] == "second"
        assert m.get("") [0]["text"] == "first"

    def test_forget_invalid(self, tmp_path):
        import pytest

        m = Memory(str(tmp_path / "mem.json"))
        with pytest.raises(IndexError):
            m.forget(5)

    def test_empty_text_rejected(self, tmp_path):
        import pytest

        m = Memory(str(tmp_path / "mem.json"))
        with pytest.raises(ValueError):
            m.add("   ")

    def test_corrupt_file_starts_empty(self, tmp_path):
        p = tmp_path / "mem.json"
        p.write_text("garbage{{{")
        m = Memory(str(p))
        assert m.get("") == []

    def test_persistence_across_instances(self, tmp_path):
        p = str(tmp_path / "mem.json")
        Memory(p).add("remembered")
        assert Memory(p).get("remembered")
