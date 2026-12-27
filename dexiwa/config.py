"""Configuration for DEXIWA.

Contract (spec, checked by tests/test_config.py):
- get_config() returns a Config with: ollama_url, brain_model, vision_model,
  data_dir, db_path, max_tool_rounds, stt_model, tts_voice, brain_keep_alive.
  (think_for_actions is deprecated: kept for old config.json files, ignored.)
- $DEXIWA_HOME overrides the data directory (default ~/.local/share/dexiwa).
- OLLAMA_HOST, if set and starting with http:// or https://, becomes ollama_url.
- save/load round-trips every field through JSON without loss.
- Values read only from the env/args given to get_config, never from memory.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field
from pathlib import Path


def _default_data_home(env: dict | None = None) -> Path:
    env = env if env is not None else dict(os.environ)
    override = env.get("DEXIWA_HOME", "").strip()
    if override:
        return Path(override)
    home = env.get("XDG_DATA_HOME") or env.get("HOME") or str(Path.home())
    return Path(home) / ".local" / "share" / "dexiwa"


def _ollama_url_from_env(env: dict) -> str:
    host = (env.get("OLLAMA_HOST") or "").strip()
    if host.startswith("http://") or host.startswith("https://"):
        return host.rstrip("/")
    if host and (host.startswith("127.0.0.1") or host.startswith("localhost")):
        # OLLAMA_HOST without a scheme, e.g. "127.0.0.1:11434"
        return "http://" + host.rstrip("/")
    return "http://127.0.0.1:11434"


@dataclass
class Config:
    ollama_url: str = "http://127.0.0.1:11434"
    # qwen3.5:4b is the 2026-12-25 swap the user asked for: ONE hybrid model
    # with chat + VLM in the same weights, replacing the qwen3:4b (brain) +
    # moondream (eyes) pair. One model resident = no VRAM swap, no reload
    # latency, and screenshots go through the same /api/chat call.
    brain_model: str = "qwen3.5:4b"         # big brain (chat + tools + VLM)
    vision_model: str = "qwen3.5:4b"        # eyes (same hybrid weights)
    num_predict: int = 300          # hard generation cap: no more minute-long CoT
    brain_timeout_s: float = 90.0    # v8 watchdog: one brain call max; stalled/slow
                                    # streams become an apology, not eternal thinking
    stt_model: str = "stt-whisper-base"  # opensky's verified default class (was tiny)
    stt_language: str = ""            # "" = auto-detect; ISO code pins it ("en", "hi", ...)
    stt_compute: str = "int8"          # kept for old config.json files (ignored now)
    tts_voice: str = ""                # piper voice name or .onnx path; "" = auto
    data_dir: str = ""
    think_for_actions: bool = False   # DEPRECATED, ignored: brain ALWAYS runs think=False
    no_think_tag: bool = True         # append "/no_think" to the system prompt (soft switch)
    max_tool_rounds: int = 8           # hard cap on think->act cycles per turn
    max_history_turns: int = 6        # short-term window; small prompts re-eval faster on CPU
    confirm_destructive: bool = True   # ask before pay/send/delete-class acts
    fps: int = 10                     # cat animation rate
    field_vision_swap: bool = True     # unload brain before loading vision model (distinct models only)
    decision_model: str = "qwen3.5:0.8b"      # small fast router; "" = disabled
    decision_threshold: float = 0.75   # confidence needed to act without the big LLM
    fast_path: bool = True             # instant grammar + decision routing layer
    brain_keep_alive: str = "30m"     # ONE resident hybrid model: keep it warm (was 5m for the swap era)
    decision_keep_alive: str = "30m"  # router is tiny (1.2GB): keep WARM - no cold reload between queries
    ambient_enabled: bool = True       # idle behaviors: coffee/reading/phone/glasses + sit/sleep (Dexter port)
    stroll_enabled: bool = True        # the cat walks across the screen on its own (X11; auto-detected)
    island_enabled: bool = True        # top-bar status island: shows what you said + what the cat is doing

    db_path: str = field(init=False, default="")
    memory_path: str = field(init=False, default="")

    def resolve_paths(self) -> "Config":
        """Fill derived paths. Idempotent; required before use of db_path."""
        if not self.data_dir:
            self.data_dir = str(_default_data_home())
        base = Path(self.data_dir)
        self.data_dir = str(base)
        self.db_path = str(base / "dexiwa.db")
        self.memory_path = str(base / "long_term.json")
        return self

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, indent=2, sort_keys=True)

    @staticmethod
    def from_json(text: str) -> "Config":
        d = json.loads(text)
        fields = Config.__dataclass_fields__
        known = {k for k in d if k in fields and fields[k].init}
        cfg = Config(**{k: d[k] for k in known})
        return cfg.resolve_paths()


def get_config(env: dict | None = None, overrides: dict | None = None) -> Config:
    env = env if env is not None else dict(os.environ)
    cfg = Config()
    cfg.ollama_url = _ollama_url_from_env(env)
    cfg.data_dir = str(_default_data_home(env))
    cfg.resolve_paths()

    # persisted user overrides, if present
    overrides_path = Path(cfg.data_dir) / "config.json"
    if overrides_path.is_file():
        try:
            cfg = Config.from_json(overrides_path.read_text())
        except (ValueError, TypeError):
            pass  # corrupt file: fall back to defaults rather than crash
    if overrides:
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    cfg.ollama_url = _ollama_url_from_env(env)  # env always wins over file
    cfg.resolve_paths()
    return cfg
