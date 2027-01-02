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
import re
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


# ---- v13: the keys.env loader (the "where do my API keys live" answer) ----
#: First file found wins per variable; a var already in the environment is
#: NEVER overwritten (exported env beats the file). Lines: KEY=VALUE,
#: optional double/single quotes, # comments, blank lines. The file is
#: meant to stay OUT of git (gitignored: keys.env) — see keys.env.example.
KEYS_ENV_FILENAME = "keys.env"

_KEY_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def load_keys_env(env: dict | None = None) -> list[str]:
    """Load API keys from keys.env into os.environ (and the given env dict
    when provided). Search order: $DEXIWA_KEYS_ENV (explicit path),
    ./keys.env next to where you run dexiwa, ~/.config/dexiwa/keys.env.
    Returns the list of files actually read (empty when none exist).
    Never raises; malformed lines are skipped, never a crash."""
    target = env if env is not None else os.environ
    paths: list[Path] = []
    explicit = str(target.get("DEXIWA_KEYS_ENV") or "").strip()
    if explicit:
        paths.append(Path(explicit))
    try:
        paths.append(Path.cwd() / KEYS_ENV_FILENAME)
    except Exception:  # pragma: no cover — unwritable cwd
        pass
    home = target.get("HOME") or str(Path.home())
    paths.append(Path(home) / ".config" / "dexiwa" / KEYS_ENV_FILENAME)

    loaded: list[str] = []
    for path in paths:
        try:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        loaded.append(str(path))
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = _KEY_LINE_RE.match(line)
            if not m:
                continue
            var, value = m.group(1), m.group(2).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if not value:
                continue
            # exported env vars always win over the file
            if not str(target.get(var) or "").strip():
                target[var] = value
                if env is None:
                    os.environ[var] = value
        break  # first FOUND file wins; later files are not merged
    return loaded


@dataclass
class Config:
    ollama_url: str = "http://127.0.0.1:11434"
    # v9 (2026-12-27): the user swapped the brain DOWN to qwen3.5:2b — half
    # the resident weight of the 4B, and the planner half of the new pair:
    # qwen3.5:2b (planner/chat/tools) + Dexter-1-0.8B (VLA hands, see
    # dexter_url). Pull with: ollama pull qwen3.5:2b
    brain_model: str = "qwen3.5:2b"         # planner brain (chat + tools)
    vision_model: str = "qwen3.5:2b"        # eyes (grounding; same weights)
    num_predict: int = 300          # hard generation cap: no more minute-long CoT
    # v12.2 (2026-12-27 live failure: EVERY llm-lane turn died with
    # "HTTP 400 ... the prompt is longer than the context length currently
    # available to the model"): DEXIWA's real payload — system prompt +
    # 29 tool schemas — measures ~3.6-4.8k tokens BEFORE any history, but
    # Ollama serves the model at its LOADED context (default 4096) unless
    # the request says otherwise. num_ctx is now sent on EVERY brain call
    # (agent.py _chat), so the first call LOADS the model at this context
    # — the localdive providers/ollama.py:191-204 _payload pattern (their
    # tests pin `options.num_ctx` on every request INCLUDING the load).
    # 8192 = localdive's default for the same qwen3.5 family; a 2B model's
    # KV cache at 8k fits a 4GB card next to the weights. Tune down if
    # Ollama spills to CPU too hard; up if you raise the tool count.
    num_ctx: int = 8192
    ctx_margin: int = 256            # tokens reserved inside num_ctx for the
                                     # chat template + safety (budget = num_ctx
                                     # - num_predict - ctx_margin)
    brain_timeout_s: float = 90.0    # v8 watchdog: one brain call max; stalled/slow
                                    # streams become an apology, not eternal thinking
    stt_model: str = "stt-whisper-base"  # opensky's verified default class (was tiny)
    stt_language: str = ""            # "" = auto-detect; ISO code pins it ("en", "hi", ...)
    stt_compute: str = "int8"          # kept for old config.json files (ignored now)

    # ---- v11: STT accuracy knobs (the "mistaken words" complaint) ----
    # Silero VAD: 0.5 clipped quiet onsets on a laptop mic (the first word
    # of the sentence then hallucinated). 0.42 opens earlier; the whisper
    # hallucination guard is the backstop for the extra noise it admits.
    stt_vad_threshold: float = 0.42    # Silero speech-prob gate (0.3 noisier / 0.5 stricter)
    stt_min_silence: float = 0.3       # s of silence before a segment closes (was 0.1: mid-word cuts)
    stt_min_speech: float = 0.1        # s of speech before a segment opens (was 0.06: keys/clicks opened it)
    stt_pad_silence: float = 0.2       # s of silence glued to each decode (clipped onsets hallucinate)
    stt_hallucination_guard: bool = True  # drop whisper's phantom short-burst transcripts
    # self-echo guard (JARVIS core/echo.py doctrine, text domain): transcripts
    # that repeat what the cat just said within this window are dropped.
    echo_guard: bool = True
    # element hands (v11): prefer AT-SPI element tools over coordinate clicks
    # in the tool descriptions handed to the brain.
    atspi_tools: bool = True
    tts_voice: str = ""                # piper voice name or .onnx path; "" = auto
    data_dir: str = ""
    think_for_actions: bool = False   # DEPRECATED, ignored: brain ALWAYS runs think=False
    no_think_tag: bool = True         # append "/no_think" to the system prompt (soft switch)
    max_tool_rounds: int = 8           # hard cap on think->act cycles per turn
    # F5 (2026-12-28): NOCA config.py:214 donor (tool_retries, "Consecutive
    # corrections per executor tool before the step fails") -- distinct
    # failed tool calls per turn before the loop stops feeding dead tools
    # and reports honestly (the 45s same-error retry spiral).
    tool_failure_budget: int = 3
    max_history_turns: int = 6        # short-term window; small prompts re-eval faster on CPU
    confirm_destructive: bool = True   # ask before pay/send/delete-class acts
    fps: int = 10                     # cat animation rate
    field_vision_swap: bool = True     # unload brain before loading vision model (distinct models only)
    # v13.2: ONE model for brain + vision + routing. The 0.8b default was
    # never pulled on the target box (the user runs qwen3.5:2b ONLY), so
    # every fast-lane call 404'd and silently escalated — a fast lane that
    # exists on paper only. Routing on the same 2b still keeps the lane
    # (grammar-independent, quota-free locally, survives cloud failover).
    decision_model: str = "qwen3.5:2b"       # fast router; "" = disabled
    decision_threshold: float = 0.75   # confidence needed to act without the big LLM
    fast_path: bool = True             # instant grammar + decision routing layer
    brain_keep_alive: str = "30m"     # ONE resident hybrid model: keep it warm (was 5m for the swap era)
    decision_keep_alive: str = "30m"  # router is tiny (1.2GB): keep WARM - no cold reload between queries
    ambient_enabled: bool = True       # idle behaviors: coffee/reading/phone/glasses + sit/sleep (Dexter port)
    stroll_enabled: bool = True        # the cat walks across the screen on its own (X11; auto-detected)
    island_enabled: bool = True        # top-bar status island: shows what you said + what the cat is doing

    # ---- v9: the Dexter-1-0.8B hands (DeskDive engine/dexter contract) ----
    # The VLA pointer model the user picked to control the laptop "perfectly
    # and with accuracy": qwen3.5:2b plans, Dexter-1-0.8B points. Served by
    # the DeskDive worker (engine/dexter, `python -m deskdive_dexter
    # --model-dir ... --device cuda:0`) or the upstream Steelman-Labs/dexter
    # server, speaking the v106 binary websocket protocol at this URL.
    dexter_url: str = "ws://127.0.0.1:8765/ws"
    dexter_max_seconds: float = 30.0    # one drive() may run at most this long
    dexter_max_actions: int = 60       # hard cap on applied action bursts
    # The browser named searches/URLs open in when the utterance does not
    # name one ("" = xdg-open default). The 2026-12-27 live failure: asked
    # for Firefox, got the default browser (Chromium).
    web_browser: str = "firefox"

    # ---- v10: the cloud brain (failover chain) ----
    # "" = auto: every provider with an API key in the env (Groq, Google,
    # OpenRouter, GLM, MiniMax, custom) in that order, local Ollama LAST
    # (offline fallback). An explicit comma list fixes the priority, e.g.
    # "groq,google,local" or "local" (local-only, v9 behavior). Keys live
    # ONLY in env vars, never in this file: GROQ_API_KEY, GOOGLE_API_KEY
    # (or GEMINI_API_KEY), OPENROUTER_API_KEY, GLM_API_KEY, MINIMAX_API_KEY,
    # or DEXIWA_CLOUD_URL+KEY+MODEL for any OpenAI-compatible endpoint.
    brain_providers: str = ""

    # ---- v10: optional Bearer key for a REMOTE Dexter server ----
    # DEXIWA_API_KEY/DEXTER_API_KEY env wins over this field. For the
    # local DeskDive worker leave it empty.
    dexter_key: str = ""

    # ---- v12.4: the UI-TARS-2B VLA hand (perfectly isolated island) ----
    # qwen3.5:2b stays the brain/planner; UI-TARS-2B (GGUF, served by
    # llama.cpp llama-server with its mmproj) is the pointing hand for
    # pixel-accurate clicks. ISOLATION (user law + DeskDive
    # motor/grounding/mod.rs:413 "No action enters the Brain tool
    # protocol"): the island has its own module (platform/uitars.py), its
    # own error type, its own config block, and exactly ONE brain-facing
    # tool (uitars_click); a dead llama-server only disables that tool --
    # it can never break the brain, the eyes, or the Dexter hands.
    # Empty url = the island stays completely unregistered.
    # The four RTX 2050 real-time techniques (T1-T4) live in
    # platform/uitars.py; the defaults below are the technique constants:
    # 1344x756 frames (T2), ROI 952px (T3), 18 max tokens (T1).
    # v12.4.1/v12.4.2 (llama.cpp #16842): Qwen-VL grounding needs
    # >= 1024 image tokens -- start the server with
    # --image-min-tokens 1024 --image-max-tokens 1536 and mirror those
    # two numbers in uitars_min/max_image_tokens below: the no-resize
    # pixel window is derived from them (tokens * 784 px), _fit() keeps
    # every frame inside it, and a server that resizes anyway is
    # DETECTED (timings.prompt_n) and reported once. Coordinates: the
    # model answers on the 0-1000 grid (live-proven 2026-12-28); values
    # over 1000 are read as pixels of the sent frame
    # (bytedance README_coordinates.md).
    uitars_url: str = "http://127.0.0.1:8080/v1"
    uitars_model: str = "ui-tars-2b"          # llama-server --alias / model id
    uitars_width: int = 1344                  # T2: frame pixel budget width (28|48)
    uitars_height: int = 756                  # T2: frame pixel budget height (28|27)
    uitars_roi_px: int = 952                  # T3: cursor crop box (28|34 = 1156 tokens)
    uitars_max_tokens: int = 48               # v26: the OFFICIAL action spelling is 14-20 tokens
    uitars_timeout_s: float = 20.0            # one grounding call budget
    uitars_min_image_tokens: int = 1024       # mirror --image-min-tokens
    uitars_max_image_tokens: int = 1536       # mirror --image-max-tokens
    # v26 -- the EVIDENCE law: every grounding ask writes the exact frame
    # it sent + the model's raw reply under the evidence dir (the user's
    # "I give logs again and again" loop ends here: the next bad click
    # is SEEN, not re-guessed). DEXIWA_RECHECK=off disables the
    # before/after effect verdicts.
    uitars_evidence: bool = True
    uitars_evidence_dir: str = "~/.cache/dexiwa/ground"
    recheck_enabled: bool = True

    # ---- v27: the finder cascade + the action ledger + the latency law ----
    # (the 2027-01-03 root causes: "click some video with name it play
    # random one / play 4th one on a column it play 2nd one"; "dexiwa
    # dont have any memmory as it dont kwow its last action what it
    # open, what current open"; "[route] llm 28-40 s every turn")
    # element_lane: uitars_click resolves NAMED/POSITIONAL targets through
    # the AT-SPI tree first (localdive finder cascade: exact name -> fuzzy
    # name -> the eyes), VLA fallback. The brain's tool schema is
    # unchanged; the result gains "via": "element".
    element_lane: bool = True
    # memory_ledger: every tool dispatch lands in actions.jsonl and the
    # recap enters every brain round's system prompt (localdive
    # history.py + NOCA ledger.py doctrine).
    memory_ledger: bool = True
    # brain_local_tool_rounds: a round that already carries tool results
    # plans on the LOCAL qwen3.5 (1-3 s) instead of the cloud chain; the
    # final user-facing answer stays cloud. Cuts the 28-40 s turns.
    brain_local_tool_rounds: bool = True

    # ---- v25: the self-mask + the model-separation law ----
    # hide the cat + island windows during ground control (click/type
    # sequences): the VLA grounds the REAL desktop (2027-01-02 live root
    # cause: both "searchbar" answers landed in the avatar's own band)
    # and the churn probe reads the real desktop, not our own animation.
    selfmask_enabled: bool = True
    selfmask_hide_ms: int = 150               # compositor settle after the hide
    # the user's law (2027-01-02): "the vlm or image action or analysis
    # must go ONLY on UI-TARS-2B VLA; qwen3.5 is only for planner". Image
    # ACTION always rides the VLA (uitars_click / look_and_click); image
    # ANALYSIS rides the cloud vision line. False = the local qwen NEVER
    # receives an image even as a fallback. True restores the old
    # local-eyes last-resort (fully-offline setups).
    local_vision: bool = False

    # ---- v22: the preflight (auto-start the hands' backends) ----
    # The 2027-01-01 live law (user): when dexiwa starts (mic or --no-mic),
    # every backend it needs starts with it, in the background. The VLA
    # hand's llama-server is autodiscovered (these paths first, then
    # ~/llama/*/llama-server newest, then PATH; models under
    # ~/models/ui-tars/) and spawned detached with the #16842 no-resize
    # flags. Escape: --no-preflight, or preflight_enabled=False.
    preflight_enabled: bool = True
    preflight_a11y: bool = True       # the v19 lifecycle; screen readers untouched
    # v23: the same law for the local brain and the off-portal hand --
    # ollama serve / ydotoold autostart (idempotent, never fatal).
    preflight_ollama: bool = True
    preflight_ydotoold: bool = True
    ollama_start_timeout_s: float = 30.0
    # v23: a HARD cloud failure (WAF 403/401, a stalled stream) parks the
    # provider for this long instead of the 60 s cooldown. 0 = old behavior.
    brain_hard_down_s: float = 6 * 3600.0
    uitars_llama_bin: str = ""        # "" = autodiscover
    uitars_model_file: str = ""       # "" = autodiscover ~/models/ui-tars/
    uitars_mmproj_file: str = ""      # "" = autodiscover (mmproj*.gguf)
    uitars_server_extra_args: str = "-ngl 99 -c 4096"
    uitars_start_timeout_s: float = 150.0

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
