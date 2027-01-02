"""The cloud brain: multi-provider failover for the cat's mind (v10).

The user's box: RTX 2050 4 GB VRAM, 16 GB RAM, < 7 GB free disk. No room
for qwen3.5:2b AND the Dexter VLA worker on the GPU, and no room for the
~15 GB torch stack at all. So the BRAIN moves to free cloud APIs — Groq,
Google AI Studio (Gemini), OpenRouter, GLM, MiniMax, or any
OpenAI-compatible endpoint — with automatic failover:

- a provider that errors, rate-limits (429), hangs or answers empty is
  marked down for a cooldown (default 60 s) and the NEXT provider answers
  the same call — one try/except, microseconds of switching overhead;
- the provider that last succeeded is tried FIRST next call (sticky
  ordering), so the steady state is a single fast provider;
- the local Ollama stays in the chain as the LAST resort, so the cat
  still thinks when the network dies (and can be deleted from disk to
  reclaim its ~3 GB when not needed — see SETUP.md step 3).

Why Python and not a separate Rust gateway: failover latency is the HTTP
timeout of the FAILING provider (seconds), not the router's own overhead
(microseconds in Python). A Rust switcher would add a toolchain, a second
daemon to babysit and a config surface, for zero user-visible speedup.
This router runs inside the already-running dexiwa process, uses only
urllib (stdlib — no new dependency), and degrades to the exact v9
behavior when no API key is set (build_agent then wires the plain
OllamaClient through, tests unchanged).

Contract (spec):
- providers_from_env(env, order) reads ONLY the env dict given to it.
  Built-ins, enabled by their key env var being non-empty:
    groq        GROQ_API_KEY             model openai/gpt-oss-20b (text)
    google      GOOGLE_API_KEY or        model gemini-2.0-flash (sees images)
                GEMINI_API_KEY
    cloudflare  CLOUDFLARE_API_TOKEN +   model @cf/openai/gpt-oss-20b
                CLOUDFLARE_ACCOUNT_ID     (verified live 2026-12-28: native
                                          tool calls, usage.neurons exact)
    openrouter  OPENROUTER_API_KEY       model deepseek/deepseek-chat-v3-0324:free
    glm         GLM_API_KEY or           model glm-4-flash
                ZHIPU_API_KEY
    minimax     MINIMAX_API_KEY          model MiniMax-M4 (prepaid: 402
                                          until balance is topped up)
    custom      DEXIWA_CLOUD_URL +       model DEXIWA_CLOUD_MODEL
                DEXIWA_CLOUD_KEY
  Every model id is overridable via <NAME>_MODEL / <NAME>_VISION_MODEL
  env vars (free-tier lineups churn weekly; failover absorbs a 404).
  v13 free-tier guard ("dont cross limit at any how"): each provider has
  client-side caps (rpm/rpd/tpm/tpd, cloudflare neurons/day) enforced
  BEFORE a request is built — a full window skips the provider (never
  fails it) until it reopens, the next provider answers, and the daily
  counters persist in a state file so restarts never reset the day.
  order="" (default) = auto: every provider that has a key, in the
  canonical order above, then local last. An explicit order —
  "groq,google,local" — fixes the priority; "local" means include the
  local Ollama as last resort (omit it to go cloud-only).
  Returns (providers, use_local).
- BrainRouter.chat/stream_chat are drop-in for OllamaClient's surface:
  same parameter names (model, messages, tools, think, keep_alive,
  images, options, on_text). The `model` argument names the LOCAL model
  only; each cloud provider answers with ITS configured model.
  think/keep_alive are ignored in the cloud; options.num_predict maps
  to OpenAI max_tokens; images attach to the last user message as
  image_url data-URL parts and route only to vision-capable providers
  (a vision_model is configured; local Ollama is assumed VLM-capable —
  qwen3.5:2b is). Errors raise OllamaError so every existing
  `except OllamaError` path (apology, escalate, vision fallback) works.
- Tool calls: OpenAI ships tool_calls.function.arguments as a JSON
  STRING; ollama_client.normalize_tool_calls + _repair_arguments already
  unwrap that into the dict the agent loop validates, and this router
  runs every reply through normalize_tool_calls before returning.
- Streaming: SSE `data: {...}` lines; content deltas go to on_text as
  they arrive (the cat starts speaking before generation finishes);
  indexed tool_call deltas are assembled the same way. A stream that
  ends with neither content nor tool calls counts as a provider failure
  (content filter / empty) and switches.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from .ollama_client import (
    OllamaClient,
    OllamaError,
    normalize_tool_calls,
)
from .prompts import strip_thinking

#: Built-in provider table. key_envs are tried in order; "" model env
#: falls back to the default. vision_model "" = provider is text-only
#: (an explicit <NAME>_VISION_MODEL makes it serve images too).
#: "caps" = the client-side free-tier guard (v13): rpm/rpd/tpm/tpd and
#: Cloudflare's neurons/day, 0 = unlimited on that axis. Defaults sit
#: comfortably UNDER every published free limit so the router never
#: builds a request that crosses one ("dont cross limit at any how" —
#: user law 2026-12-28); when a window is full the provider is SKIPPED
#: (not failed) until it reopens and the next provider answers.
#: Models verified against the live catalogs 2026-12-28 (Groq Developer
#: plan line-up, the Cloudflare /ai/models search list, MiniMax /v1/models).
BUILTIN_PROVIDERS: dict[str, dict] = {
    "groq": {
        "base": "https://api.groq.com/openai/v1",
        "key_envs": ("GROQ_API_KEY",),
        "model_env": "GROQ_MODEL",
        "model": "openai/gpt-oss-20b",
        "vision_model_env": "GROQ_VISION_MODEL",
        "vision_model": "",
        # Groq Developer free plan (user's table 2026-12-28):
        # 10 RPM / 100 RPD / 8K TPM / 200K TPD. Caps 20-25% under.
        "caps": {"rpm": 8, "rpd": 90, "tpm": 6_000, "tpd": 150_000},
    },
    "google": {
        "base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_envs": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        "model_env": "GOOGLE_MODEL",
        "model": "gemini-2.0-flash",
        "vision_model_env": "GOOGLE_VISION_MODEL",
        "vision_model": "gemini-2.0-flash",  # the default model sees images
        # AI Studio free quotas are generous per-project; the guard only
        # keeps a polite distance, 429s fail-over anyway.
        "caps": {"rpm": 12, "rpd": 900, "tpm": 200_000, "tpd": 8_000_000},
    },
    "cloudflare": {
        # built dynamically from CLOUDFLARE_ACCOUNT_ID (special case in
        # providers_from_env): .../client/v4/accounts/<ID>/ai/v1
        "key_envs": ("CLOUDFLARE_API_TOKEN", "CF_API_TOKEN"),
        "account_envs": ("CLOUDFLARE_ACCOUNT_ID", "CF_ACCOUNT_ID"),
        "model_env": "CLOUDFLARE_MODEL",
        "model": "@cf/openai/gpt-oss-20b",
        "vision_model_env": "CLOUDFLARE_VISION_MODEL",
        "vision_model": "@cf/meta/llama-4-scout-17b-16e-instruct",
        # Workers AI free tier: 10,000 Neurons/day HARD STOP (no overage
        # charges, but no more answers either). Verified live 2026-12-28:
        # gpt-oss-20b costs ~3.3 neurons for a small call and the reply's
        # usage reports the exact neuron cost; the router counts them and
        # stops at 9,000 (100-neuron preflight headroom).
        "caps": {"rpm": 10, "rpd": 0, "tpm": 10_000, "tpd": 0,
                 "neurons_pd": 9_000},
    },
    "openrouter": {
        "base": "https://openrouter.ai/api/v1",
        "key_envs": ("OPENROUTER_API_KEY",),
        "model_env": "OPENROUTER_MODEL",
        "model": "deepseek/deepseek-chat-v3-0324:free",
        "vision_model_env": "OPENROUTER_VISION_MODEL",
        "vision_model": "",
        # OpenRouter free: 20 req/min, 50 req/day.
        "caps": {"rpm": 15, "rpd": 45, "tpm": 0, "tpd": 0},
    },
    "glm": {
        "base": "https://open.bigmodel.cn/api/paas/v4",
        "key_envs": ("GLM_API_KEY", "ZHIPU_API_KEY"),
        "model_env": "GLM_MODEL",
        "model": "glm-4-flash",
        "vision_model_env": "GLM_VISION_MODEL",
        "vision_model": "",
        "caps": {},
    },
    "minimax": {
        "base": "https://api.minimaxi.chat/v1",
        "key_envs": ("MINIMAX_API_KEY",),
        "model_env": "MINIMAX_MODEL",
        "model": "MiniMax-M4",
        "vision_model_env": "MINIMAX_VISION_MODEL",
        "vision_model": "",
        # prepaid: 402 insufficient_balance until credit is added; the
        # failover skips it automatically, no guard needed.
        "caps": {},
    },
}

#: Auto order when brain_providers is empty: cloud first, local last.
AUTO_ORDER = ("groq", "google", "cloudflare", "openrouter", "glm", "minimax")

_RETRY_AFTER_CAP_S = 15 * 60  # never trust a silly-large Retry-After


class _RateBudget:
    """Client-side free-tier guard for one provider ("dont cross limit at
    any how" — user law 2026-12-28).

    Four axes plus Cloudflare's Neurons/day: rpm / rpd / tpm / tpd /
    neurons_pd (0 = unlimited on that axis). blocked_for(est_tokens)
    returns how long to wait before a request with ~est_tokens tokens MAY
    be sent (0 = allowed now); record(tokens, neurons) runs AFTER the
    provider answered. The minute window is a list of (t, tokens) stamps
    pruned at 60 s; the daily counters roll over at local midnight. Pure
    arithmetic, every entry point wrapped — a broken guard must never
    block the cat. Daily counters persist (BrainRouter state file) so a
    restart does not reset the day."""

    __slots__ = ("rpm", "rpd", "tpm", "tpd", "neurons_pd", "neurons_headroom",
                 "_win", "_day", "_day_reqs", "_day_tokens", "_day_neurons")

    def __init__(self, rpm: int = 0, rpd: int = 0, tpm: int = 0, tpd: int = 0,
                 neurons_pd: int = 0, neurons_headroom: float = 100.0):
        self.rpm = int(rpm or 0)
        self.rpd = int(rpd or 0)
        self.tpm = int(tpm or 0)
        self.tpd = int(tpd or 0)
        self.neurons_pd = int(neurons_pd or 0)
        self.neurons_headroom = float(neurons_headroom)
        self._win: list[tuple[float, int]] = []
        self._day = time.strftime("%Y-%m-%d")
        self._day_reqs = 0
        self._day_tokens = 0
        self._day_neurons = 0.0

    # ------------------------------------------------------- windows --

    def _rollover(self) -> None:
        today = time.strftime("%Y-%m-%d")
        if today != self._day:
            self._day = today
            self._day_reqs = 0
            self._day_tokens = 0
            self._day_neurons = 0.0

    def _prune(self, now: float) -> None:
        while self._win and now - self._win[0][0] >= 60.0:
            self._win.pop(0)

    @staticmethod
    def _seconds_to_midnight() -> float:
        lt = time.localtime()
        secs_today = lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec
        return float(min(86_400 - secs_today, 86_400))

    # ------------------------------------------------------- queries --

    def blocked_for(self, est_tokens: int = 0, now: float | None = None) -> float:
        """Seconds until a request may be sent; 0 = allowed right now."""
        try:
            if not any((self.rpm, self.rpd, self.tpm, self.tpd, self.neurons_pd)):
                return 0.0
            if now is None:
                now = time.monotonic()
            self._rollover()
            self._prune(now)
            wait = 0.0
            if self.rpm and len(self._win) >= self.rpm:
                wait = max(wait, self._win[0][0] + 60.0 - now)
            if self.tpm:
                window_tokens = sum(tok for _, tok in self._win)
                if window_tokens + max(0, int(est_tokens)) >= self.tpm:
                    wait = max(wait, self._win[0][0] + 60.0 - now if self._win
                                else 1.0)
            if self.rpd and self._day_reqs >= self.rpd:
                wait = max(wait, self._seconds_to_midnight())
            if self.tpd and self._day_tokens + max(0, int(est_tokens)) >= self.tpd:
                wait = max(wait, self._seconds_to_midnight())
            if (self.neurons_pd
                    and self._day_neurons + self.neurons_headroom
                    >= self.neurons_pd):
                wait = max(wait, self._seconds_to_midnight())
            return max(0.0, wait)
        except Exception:
            return 0.0

    def record(self, tokens: int = 0, neurons: float = 0.0,
               now: float | None = None) -> None:
        """Count one answered request (exact usage when the provider
        reported it, the conservative estimate otherwise)."""
        try:
            if now is None:
                now = time.monotonic()
            self._rollover()
            self._win.append((now, max(0, int(tokens))))
            self._prune(now)
            self._day_reqs += 1
            self._day_tokens += max(0, int(tokens))
            self._day_neurons += max(0.0, float(neurons or 0.0))
        except Exception:
            pass

    # ---------------------------------------------------- persistence --

    def daily_state(self) -> dict:
        return {"day": self._day, "reqs": self._day_reqs,
                "tokens": self._day_tokens, "neurons": self._day_neurons}

    def load_daily(self, state: dict) -> None:
        """Restore today's counters (a state file from an earlier run of
        the same day); a different day's file is ignored."""
        try:
            if (state or {}).get("day") == time.strftime("%Y-%m-%d"):
                self._day_reqs = int(state.get("reqs", 0) or 0)
                self._day_tokens = int(state.get("tokens", 0) or 0)
                self._day_neurons = float(state.get("neurons", 0) or 0.0)
        except Exception:
            pass


class CloudProvider:
    """One OpenAI-compatible endpoint + its key, models, budget, health."""

    __slots__ = ("name", "base", "key", "model", "vision_model",
                 "down_until", "failures", "budget")

    def __init__(self, name: str, base: str, key: str,
                 model: str, vision_model: str,
                 budget: "_RateBudget | None" = None):
        self.name = name
        self.base = base.rstrip("/")
        self.key = key
        self.model = model
        self.vision_model = vision_model
        self.down_until = 0.0
        self.failures = 0
        self.budget = budget

    def model_for(self, images: bool) -> str:
        return self.vision_model if images else self.model

    def __repr__(self) -> str:  # pragma: no cover — debug aid
        return (f"CloudProvider({self.name}: {self.model}"
                f"{', eyes: ' + self.vision_model if self.vision_model else ''})")


def providers_from_env(env: dict, order: str = ""
                       ) -> tuple[list[CloudProvider], bool]:
    """Read providers from an env dict. Returns (providers, use_local).

    order "" (default) = auto: providers with keys in AUTO_ORDER order,
    local included. An explicit comma list ("groq,google,local") picks
    named providers only; "local" controls whether the Ollama fallback is
    kept. A named provider without a key is skipped silently."""
    raw = (order or "").strip()
    if raw:
        names = [n.strip().lower() for n in raw.split(",") if n.strip()]
        use_local = "local" in names
    else:
        names = list(AUTO_ORDER)
        use_local = True

    found: list[CloudProvider] = []
    for name in names:
        if name == "local":
            continue
        if name == "custom":
            url = (env.get("DEXIWA_CLOUD_URL") or "").strip()
            key = (env.get("DEXIWA_CLOUD_KEY") or "").strip()
            model = (env.get("DEXIWA_CLOUD_MODEL") or "").strip()
            if not (url and key and model):
                continue
            vision = (env.get("DEXIWA_CLOUD_VISION_MODEL") or "").strip()
            found.append(CloudProvider("custom", url, key, model, vision))
            continue
        if name == "cloudflare":
            spec = BUILTIN_PROVIDERS["cloudflare"]
            key = ""
            for key_env in spec["key_envs"]:
                key = (env.get(key_env) or "").strip()
                if key:
                    break
            account = ""
            for acc_env in spec["account_envs"]:
                account = (env.get(acc_env) or "").strip()
                if account:
                    break
            if not (key and account):
                continue
            base = (f"https://api.cloudflare.com/client/v4/accounts/"
                    f"{account}/ai/v1")
            model = ((env.get(spec["model_env"]) or "").strip()
                     or spec["model"])
            vision = ((env.get(spec["vision_model_env"]) or "").strip()
                      or spec["vision_model"])
            found.append(CloudProvider(
                "cloudflare", base, key, model, vision,
                budget=_RateBudget(**spec["caps"])))
            continue
        spec = BUILTIN_PROVIDERS.get(name)
        if spec is None:
            continue
        key = ""
        for key_env in spec["key_envs"]:
            key = (env.get(key_env) or "").strip()
            if key:
                break
        if not key:
            continue
        model = ((env.get(spec["model_env"]) or "").strip()
                 or spec["model"])
        vision = ((env.get(spec["vision_model_env"]) or "").strip()
                  or spec["vision_model"])
        found.append(CloudProvider(
            name, spec["base"], key, model, vision,
            budget=_RateBudget(**spec["caps"]) if spec.get("caps") else None))
    return found, use_local


class _CloudFailure(OllamaError):
    """A provider attempt failed; carries an optional cooldown hint."""

    def __init__(self, provider: str, reason: str,
                 cooldown_s: float | None = None):
        super().__init__(f"[{provider}] {reason}")
        self.cooldown_s = cooldown_s


#: The only keys a strict OpenAI-compat endpoint accepts on a message.
#: Ollama-shaped extras (tool_name, images, thinking, model refs) must be
#: dropped or the strict providers (Google AI Studio) answer
#: HTTP 400 "INVALID_ARGUMENT".
_OPENAI_MSG_KEYS = frozenset(
    {"role", "content", "tool_calls", "tool_call_id", "name"})


def _fix_tool_call(call: dict, idx: int, keep_signature: bool = False) -> dict:
    """One tool_call -> strict OpenAI shape.

    Ollama's reply carries no ``id`` (and no ``type``) on tool calls --
    optional for Ollama, REQUIRED by the OpenAI spec and enforced by
    Google's compat layer with a 400. Synthesize a stable id
    (``call_<n>_<idx>``) so the tool message can reference it back.

    v22 (live 2027-01-01, the user's log): Gemini 3+ models attach the
    thought signature at ``extra_content.google.thought_signature`` on
    each tool call (Google's OpenAI-compat wire format, Dec 2026) and
    REJECT the next request without it: "Function call is missing a
    thought_signature in functionCall parts". keep_signature=True
    (google providers only -- strict providers reject unknown
    tool-call fields) passes ``extra_content`` through verbatim.
    """
    call = dict(call)
    fn = call.get("function")
    if isinstance(fn, dict):
        fn = dict(fn)
        args = fn.get("arguments")
        if isinstance(args, (dict, list)):
            fn["arguments"] = json.dumps(args, ensure_ascii=False)
        elif not isinstance(args, str):
            fn["arguments"] = json.dumps(args or {})
        fn.setdefault("name", "")
        fn["name"] = str(fn["name"])
        call["function"] = fn
    else:
        call["function"] = {"name": str(call.get("name", "")),
                            "arguments": "{}"}
    cid = str(call.get("id") or "").strip()
    call["id"] = cid or f"call_{idx}"
    call["type"] = str(call.get("type") or "function")
    fixed = {"id": call["id"], "type": call["type"],
             "function": {"name": call["function"]["name"],
                          "arguments": call["function"]["arguments"]}}
    extra = call.get("extra_content")
    if keep_signature and isinstance(extra, dict) and extra:
        fixed["extra_content"] = extra
    return fixed


def _sanitize_openai_history(messages: list[dict],
                             google: bool = False) -> list[dict]:
    """Normalize an Ollama-shaped chat history into STRICT OpenAI JSON.

    v13.1 F1 (live fix 2026-12-28): local Ollama happily echoes back what
    it produced -- tool_calls.function.arguments as a dict and content as
    dict/list -- but the strict cloud providers (Google AI Studio,
    Cloudflare Workers AI) reject those in the NEXT request with
    HTTP 400 "... Value is not a string ...": the agent's replayed
    history killed every following cloud turn.

    v16 (live fix 2026-12-29, the user's box): the SECOND round of a
    cloud tool turn died with Google "HTTP 400 INVALID_ARGUMENT" -- round
    1 ([system, user]) was fine, round 2 added the tool round-trip and
    Google's OpenAI-compat layer enforces what Ollama never sends:
    (a) every tool_call needs ``id`` + ``type: "function"``;
    (b) every role:"tool" message needs ``tool_call_id`` matching the
        assistant call it answers -- the agent appends tool results with
        only Ollama's ``tool_name`` field;
    (c) only the OpenAI message keys may ride along -- ``tool_name``,
        ``images`` etc. are rejected as unknown fields.

    Normalization (a COPY; the caller-owned history that Ollama keeps
    using is never mutated -- the agent's local state stays exactly what
    it produced):
    - tool_calls[]: id/type/function{name, arguments-as-JSON-string}
    - role:"tool": tool_call_id paired in order to the assistant's calls
      before it, content forced to a string
    - content dict/list -> JSON text (string content passes through)
    - non-OpenAI keys dropped

    v22 (live 2027-01-01): google=True ALSO preserves each call's
    ``extra_content`` (Gemini's thought_signature carrier) and, when an
    assistant turn's calls carry none (the failover case -- a call the
    LOCAL ollama brain made, then the chain switched to google), stamps
    the FIRST call with Google's documented placeholder
    ``skip_thought_signature_validator`` so the round is accepted.
    """
    out: list[dict] = []
    pending_ids: list[str] = []          # ids the assistant just offered
    call_n = 0

    def _flush_unanswered() -> None:
        """v27 (live 2027-01-02 log: google HTTP 400 'Please ensure that
        function call turn comes immediately after a user turn or after
        a function response' -- then the provider sat down 60 s and every
        later turn burned the failover). An assistant turn made calls the
        caller never answered (a call dropped by the echo veto / the
        failed-call list / a history slice): Gemini's compat layer then
        sees the NEXT assistant tool-call turn standing after a
        non-response and rejects the whole request. Synthesize the
        missing responses BEFORE the next turn -- honest placeholders,
        never fabricated results."""
        while pending_ids:
            cid = pending_ids.pop(0)
            out.append({"role": "tool", "tool_call_id": cid,
                        "content": ("[no result recorded for this call "
                                     "(dropped by the caller)]")})

    for m in messages:
        m = dict(m)
        role = str(m.get("role") or "")
        calls = m.get("tool_calls")
        if isinstance(calls, list) and calls:
            _flush_unanswered()  # a new call turn: the old one must close
            fixed = []
            for c in calls:
                if isinstance(c, dict):
                    call_n += 1
                    fixed.append(_fix_tool_call(c, call_n, keep_signature=google))
            if google:
                # v24: EVERY unsigned call in the turn needs the dummy -- a
                # MULTI-call turn (open_app + web_search from the local
                # brain) left call #2 unsigned and Google answered 400 on
                # the next replay. The v22 single-stamp only covered the
                # first call.
                for c in fixed:
                    if "extra_content" not in c:
                        c["extra_content"] = {
                            "google": {"thought_signature":
                                       "skip_thought_signature_validator"}}
            m["tool_calls"] = fixed
            pending_ids = [c["id"] for c in fixed]
            content = m.get("content")
            if content is None or content == "":
                m.pop("content", None)   # tool-call turns carry no text
            elif google:
                # v24 (live 2027-01-01 log): Gemini's compat layer cannot
                # map text + functionCall parts in ONE model turn -- the
                # 2B local fallback's echo shape (content "Hello! How
                # can I help you today?" riding the type_text call) got
                # the next google request a 400 "Please ensure that
                # function call turn comes immediately after a user turn
                # or after a function response". The calls ARE the turn:
                # the text is dropped on the google wire only -- the
                # caller-owned history keeps it for the local replay.
                m.pop("content", None)
        elif role == "user":
            _flush_unanswered()  # a user turn also closes the round
        elif "tool_calls" in m:
            m.pop("tool_calls", None)     # [] or non-list: not a call
            pending_ids = []
        if role == "tool":
            # answer the next outstanding call in order (OpenAI pairing)
            if not str(m.get("tool_call_id") or "").strip():
                cid = pending_ids.pop(0) if pending_ids else \
                    f"call_{call_n}"
                m["tool_call_id"] = cid
            else:
                cid = str(m["tool_call_id"])
            # v27: an ANSWERED id is consumed -- _flush_unanswered must
            # never re-answer it (a double response is its own 400).
            if cid in pending_ids:
                pending_ids.remove(cid)
            content = m.get("content")
            if not isinstance(content, str):
                m["content"] = json.dumps(content, ensure_ascii=False) \
                    if isinstance(content, (dict, list)) else str(content)
        else:
            content = m.get("content")
            if isinstance(content, (dict, list)):
                m["content"] = json.dumps(content, ensure_ascii=False)
            elif content is not None and not isinstance(content, str):
                m["content"] = str(content)
        # strict providers reject unknown fields on the message
        m = {k: v for k, v in m.items() if k in _OPENAI_MSG_KEYS}
        out.append(m)
    # v24 (live 2027-01-01/02 logs): the slice `history[-max_history_turns:]`
    # and the ctx trim can start the window MID-ROUND -- a function
    # call/response turn with no user turn before it. Gemini's compat
    # layer rejects the whole request ("Please ensure that function call
    # turn comes immediately after a user turn or after a function
    # response"). Re-base: drop the stranded head up to (not including)
    # the first user turn; a leading system turn survives.
    lead = 1 if (out and str(out[0].get("role")) == "system") else 0
    i = lead
    while i < len(out) and str(out[i].get("role")) != "user":
        i += 1
    if lead < i < len(out):
        out = out[:lead] + out[i:]
    return out


def _retry_after_from(exc: urllib.error.HTTPError) -> float | None:
    """Parse a sane Retry-After from a 429/5xx; None = use default."""
    try:
        value = exc.headers.get("Retry-After") or ""
        value = value.strip()
        if not value:
            return None
        seconds = int(value)
        return float(seconds) if 0 < seconds <= _RETRY_AFTER_CAP_S else None
    except (ValueError, TypeError):
        return None


class BrainRouter:
    """Drop-in replacement for OllamaClient with provider failover."""

    # v23: hard-failure reasons a 60 s cooldown cannot heal — a WAF ban
    # (groq's edge 403 "error code: 1010" on the user's network, live
    # 2027-01-01) and an auth rejection are per-key/per-IP states lasting
    # hours-to-days; a stream stall (watchdog) on the same provider is the
    # same WAF holding the connection open. Retrying those every 60 s burned
    # up to a 90 s watchdog on EVERY new turn before the failover even
    # started (the live "click the search box" turn that never came back).
    # Such providers sit down for the session instead.
    _HARD_DOWN_RX = re.compile(
        r"HTTP 40[13]\b|stream watchdog|error code: 1010", re.IGNORECASE)
    _HARD_DOWN_S = 6 * 3600.0  # hours, not seconds; 0 = old behavior

    def __init__(self, providers: list[CloudProvider],
                 local: OllamaClient | None = None,
                 timeout: float = 90.0,
                 cooldown_s: float = 60.0,
                 local_vision: bool = False,
                 state_path: str | None = None,
                 hard_down_s: float | None = None,
                 local_tool_rounds: bool = False):
        self.providers = list(providers)
        self.local = local
        self.timeout = float(timeout)
        self.cooldown_s = float(cooldown_s)
        #: v23: how long a HARD failure (403/401/stall) stays down. None ->
        #: the class default (6 h). 0 disables the hard-down rule.
        self.hard_down_s = float(
            hard_down_s if hard_down_s is not None else self._HARD_DOWN_S)
        #: v25 (the user's model law, 2027-01-02): the local planner
        #: (qwen3.5) NEVER sees an image by default — image action rides
        #: the UI-TARS VLA, image analysis rides the cloud vision line.
        #: True restores the old local-eyes last-resort fallback.
        self.local_vision = bool(local_vision)
        #: v27 -- THE LATENCY LAW (the 2027-01-02 live log: [route] llm
        #: 28-40 s EVERY turn -- groq's free-tier window was full, google
        #: 400'd the tool round, and the chain answered through
        #: cloudflare). A round that already carries TOOL RESULTS is
        #: continuation planning, not user-facing speech: the local
        #: qwen3.5 planner answers it in ~1-3 s and the cloud chain stays
        #: for the FINAL user-facing answer (browser-use's doctrine:
        #: "Every call is a full model turn: do not spend one on a lone
        #: peek"; NOCA plans once, executes many). Local failure falls
        #: through to the cloud chain exactly as before.
        self.local_tool_rounds = bool(local_tool_rounds)
        #: v13: daily budget counters persist here so a restart never
        #: resets the free-tier day (best-effort; unreadable = start at 0).
        self.state_path = str(state_path) if state_path else None
        #: sticky order: the provider that last answered sits first
        self._order = list(self.providers)
        if self.state_path:
            self._load_state()

    # ------------------------------------------------------------ state --

    def _load_state(self) -> None:
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                state = json.load(fh)
            providers = state.get("providers") or {}
            for p in self.providers:
                if p.budget is not None and p.name in providers:
                    p.budget.load_daily(providers[p.name])
        except Exception:
            pass  # missing/corrupt state = a fresh day, never a crash

    def _save_state(self) -> None:
        if not self.state_path:
            return
        try:
            state = {
                "day": time.strftime("%Y-%m-%d"),
                "providers": {
                    p.name: p.budget.daily_state()
                    for p in self.providers if p.budget is not None
                },
            }
            tmp = self.state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(state, fh)
            os.replace(tmp, self.state_path)
        except Exception:
            pass  # persistence is best-effort, never a crash

    # ------------------------------------------------------------ chain --

    def _chain(self, images: bool, est_tokens: int = 0) -> list[CloudProvider | None]:
        """Candidate list, None = the local Ollama (always last).

        v13: a provider whose free-tier window is full (RPM/RPD/TPM/TPD or
        Cloudflare neurons) is skipped for exactly as long as the window
        needs to reopen — marked down WITHOUT a failure counter and with a
        dedicated think line, so 'the provider is slow' is never confused
        with 'the provider is broken'. Limits are never crossed."""
        now = time.monotonic()
        chain: list[CloudProvider | None] = []
        for p in self._order:
            if now < p.down_until:
                continue
            if images and not p.vision_model:
                continue
            wait = p.budget.blocked_for(est_tokens) if p.budget else 0.0
            if wait > 0:
                p.down_until = max(p.down_until, now + wait)
                print(f"[brain] {p.name}: free-tier window full "
                      f"— next provider answers (window reopens in "
                      f"{wait:.0f}s; the limit is never crossed)")
                continue
            chain.append(p)
        if self.local is not None and (not images or self.local_vision):
            chain.append(None)
        return chain

    def _fail(self, provider: CloudProvider, reason: str,
              cooldown_s: float | None = None) -> None:
        provider.failures += 1
        wait = self.cooldown_s if cooldown_s is None else cooldown_s
        if (self.hard_down_s > 0 and self._HARD_DOWN_RX.search(reason or "")):
            wait = max(wait, self.hard_down_s)
        provider.down_until = time.monotonic() + wait
        print(f"[brain] {provider.name} failed: {reason[:160]} "
              f"— switching provider (down {wait:.0f}s)")

    def _succeed(self, provider: CloudProvider) -> None:
        if provider in self._order:
            self._order.remove(provider)
            self._order.insert(0, provider)

    # ------------------------------------------------------------- body --

    def _build_body(self, provider: CloudProvider, messages: list[dict],
                    tools, images, options, stream: bool) -> dict:
        """Ollama-shaped request -> OpenAI chat.completions body."""
        msgs = [dict(m) for m in messages]
        # v13.1 F1: strict providers reject Ollama's loose history shapes
        # (dict tool_calls.function.arguments, dict/list content) with
        # 400 "Value is not a string" — sanitize a fresh copy so the
        # agent's own history (which Ollama keeps accepting) is untouched.
        # v22: google providers keep the Gemini thought_signature
        # (extra_content) on the replayed calls.
        msgs = _sanitize_openai_history(
            msgs, google="generativelanguage" in (provider.base or ""))
        if images:
            if not msgs or msgs[-1].get("role") != "user":
                raise OllamaError("images need a trailing user message")
            content = msgs[-1].get("content")
            parts: list[dict] = []
            if isinstance(content, str) and content.strip():
                parts.append({"type": "text", "text": content})
            for b64 in images:
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + b64},
                })
            msgs[-1]["content"] = parts
        body: dict = {
            "model": provider.model_for(bool(images)),
            "messages": msgs,
            "stream": bool(stream),
        }
        if tools:
            # ollama's tool schema is already the OpenAI shape
            body["tools"] = tools
        if options and options.get("num_predict"):
            body["max_tokens"] = int(options["num_predict"])
        return body

    def _request(self, provider: CloudProvider, body: dict):
        req = urllib.request.Request(
            f"{provider.base}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {provider.key}",
                # v22 (live 2027-01-01): groq's edge WAF answers the default
                # python-urllib signature with HTTP 403 error code 1010
                # ("banned based on your browser's signature"). A named
                # client UA passes; speech.py already ships one for the
                # same class of block.
                "User-Agent": "dexiwa/22 (+https://github.com/marshal0004/DEXIWA)",
            },
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=self.timeout)

    # ------------------------------------------------------------- chat --

    def _prefer_local(self, messages: list[dict]) -> bool:
        """v27: this round already carries tool results -- plan locally."""
        try:
            return (self.local is not None and self.local_tool_rounds
                    and any(m.get("role") == "tool" for m in messages))
        except Exception:
            return False

    def chat(self, model: str, messages: list[dict],
             tools: list[dict] | None = None,
             think=None, keep_alive: str = "30m",
             images: list[str] | None = None,
             options: dict | None = None) -> dict:
        # conservative preflight estimate: JSON is ~3 chars/token, so //3
        # OVER-counts (better to skip a provider than to cross a limit)
        est = (len(json.dumps(messages))
               + len(json.dumps(tools or []))) // 3
        # v27: the tool-result round plans LOCALLY first (the latency
        # law -- see __init__); a local failure falls through to the
        # cloud chain unchanged.
        if self._prefer_local(messages):
            try:
                return self.local.chat(
                    model, messages, tools=tools, think=think,
                    keep_alive=keep_alive, images=images, options=options,
                )
            except OllamaError:
                pass
        for entry in self._chain(bool(images), est):
            if entry is None:  # local last resort
                return self.local.chat(
                    model, messages, tools=tools, think=think,
                    keep_alive=keep_alive, images=images, options=options,
                )
            body = self._build_body(entry, messages, tools, images,
                                    options, stream=False)
            try:
                with self._request(entry, body) as resp:
                    data = json.loads(resp.read().decode())
            except urllib.error.HTTPError as e:
                retry = _retry_after_from(e)
                detail = e.read().decode(errors="replace")[:200]
                self._fail(entry, f"HTTP {e.code}: {detail}", retry)
                continue
            except urllib.error.URLError as e:
                self._fail(entry, f"unreachable: {e.reason}")
                continue
            except (TimeoutError, ValueError) as e:
                self._fail(entry, f"bad reply: {e}")
                continue
            try:
                message = data["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                self._fail(entry, f"no choices in reply: {str(data)[:160]}")
                continue
            content = message.get("content") or ""
            tool_calls = message.get("tool_calls")
            if not tool_calls and not str(content).strip():
                finish = (data.get("choices") or [{}])[0].get("finish_reason")
                self._fail(entry, f"empty reply (finish={finish})")
                continue
            self._succeed(entry)
            content = str(message.get("content") or "")
            if "<think>" in content:
                content = strip_thinking(content)
            reply = {"role": "assistant", "content": content}
            if tool_calls:
                reply["tool_calls"] = tool_calls
            self._record_usage(entry, data.get("usage"), est, content)
            return normalize_tool_calls(reply)
        raise OllamaError(
            "all brain providers are down — set another API key "
            "(GROQ/GOOGLE/CLOUDFLARE/OPENROUTER/GLM) or start the local ollama")

    # ---------------------------------------------------------- stream --

    def stream_chat(self, model: str, messages: list[dict],
                    tools: list[list[dict] | dict] | None = None,
                    think=None, keep_alive: str = "30m",
                    on_text=None, options: dict | None = None) -> dict:
        est = (len(json.dumps(messages))
               + len(json.dumps(tools or []))) // 3
        # v27: the tool-result round plans LOCALLY first (the latency
        # law -- see __init__); failure falls through to the chain.
        if self._prefer_local(messages):
            try:
                return self.local.stream_chat(
                    model, messages, tools=tools, think=think,
                    keep_alive=keep_alive, on_text=on_text,
                    options=options,
                )
            except OllamaError:
                pass
        for entry in self._chain(False, est):
            if entry is None:  # local last resort
                return self.local.stream_chat(
                    model, messages, tools=tools, think=think,
                    keep_alive=keep_alive, on_text=on_text,
                    options=options,
                )
            body = self._build_body(entry, messages, tools, None,
                                    options, stream=True)
            deadline = time.monotonic() + self.timeout
            parts: list[str] = []
            tool_parts: dict[int, dict] = {}
            usage: dict = {}
            try:
                with self._request(entry, body) as resp:
                    for raw in resp:
                        if time.monotonic() > deadline:
                            raise TimeoutError("stream watchdog")
                        line = raw.decode(errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                        except ValueError:
                            continue
                        if isinstance(chunk.get("usage"), dict):
                            usage = chunk["usage"]  # final chunk carries it
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            parts.append(str(piece))
                            if on_text is not None:
                                on_text(str(piece))
                        for call in delta.get("tool_calls") or []:
                            self._absorb_tool_delta(tool_parts, call)
                        # some providers end with a full message chunk
                        final_msg = choices[0].get("message")
                        if isinstance(final_msg, dict) and final_msg.get("content"):
                            if not parts:
                                parts.append(str(final_msg["content"]))
                        if isinstance(final_msg, dict) and final_msg.get("tool_calls"):
                            for call in final_msg["tool_calls"]:
                                self._absorb_tool_delta(tool_parts, call)
            except urllib.error.HTTPError as e:
                retry = _retry_after_from(e)
                detail = e.read().decode(errors="replace")[:200]
                self._fail(entry, f"HTTP {e.code}: {detail}", retry)
                continue
            except (urllib.error.URLError, TimeoutError) as e:
                self._fail(entry, f"stream failed: {e}")
                continue
            content = "".join(parts)
            if not tool_parts and not content.strip():
                self._fail(entry, "streamed an empty reply")
                continue
            self._succeed(entry)
            if "<think>" in content:
                content = strip_thinking(content)
            reply = {"role": "assistant", "content": content}
            if tool_parts:
                reply["tool_calls"] = [
                    {"id": slot.get("id") or "",
                     "type": "function",
                     "function": {"name": slot.get("name") or "",
                                   "arguments": slot.get("arguments") or ""}}
                    for _, slot in sorted(tool_parts.items())
                ]
            self._record_usage(entry, usage, est, content)
            return normalize_tool_calls(reply)
        raise OllamaError(
            "all brain providers are down — set another API key "
            "(GROQ/GOOGLE/CLOUDFLARE/OPENROUTER/GLM) or start the local ollama")

    def _record_usage(self, entry: CloudProvider, usage: dict | None,
                      est: int, content: str) -> None:
        """v13: count the answered request against the free-tier guard.
        Exact when the provider reported usage (total_tokens, Cloudflare's
        neurons); otherwise the conservative estimate + reply length."""
        if entry.budget is None:
            return
        try:
            u = usage if isinstance(usage, dict) else {}
            tokens = int(u.get("total_tokens") or 0)
            if tokens <= 0:
                tokens = int(est) + len(content) // 4
            neurons = float(u.get("neurons") or 0.0)
            entry.budget.record(tokens, neurons)
            self._save_state()
        except Exception:
            pass  # accounting must never break the reply

    @staticmethod
    def _absorb_tool_delta(tool_parts: dict[int, dict], call: dict) -> None:
        """Merge one streamed tool_call delta into its slot by index."""
        if not isinstance(call, dict):
            return
        index = call.get("index")
        if index is None:
            index = len(tool_parts)
        slot = tool_parts.setdefault(
            int(index), {"id": "", "name": "", "arguments": ""})
        if call.get("id"):
            slot["id"] = str(call["id"])
        function = call.get("function") or {}
        if function.get("name"):
            slot["name"] = str(function["name"])
        if function.get("arguments"):
            slot["arguments"] += str(function["arguments"])

    # ------------------------------------------------- ollama-compatible --

    def is_alive(self) -> bool:
        return bool(self.providers) or (
            self.local is not None and self.local.is_alive())

    def list_models(self) -> list[str]:
        names = [f"{p.name}:{p.model}" for p in self.providers]
        if self.local is not None:
            names.extend(self.local.list_models())
        return names

    def loaded_models(self) -> list[str]:
        return self.local.loaded_models() if self.local is not None else []

    def unload(self, model: str) -> bool:
        return self.local.unload(model) if self.local is not None else False

    def warm(self, model: str, keep_alive: str = "30m",
             num_ctx: int | None = None) -> bool:
        if self.local is None:
            return True  # cloud needs no warming
        # v12.2: num_ctx passthrough so a local warm loads the runner at
        # the context the brain calls will use (localdive load pattern).
        return self.local.warm(model, keep_alive, num_ctx=num_ctx)

    def describe(self) -> str:
        bits = [f"{p.name}:{p.model_for(False)}" for p in self._order]
        if self.local is not None:
            bits.append("local(ollama)")
        return " -> ".join(bits) if bits else "none"

    def vision_line(self) -> str:
        """Providers that can answer image calls, for --check."""
        bits = [f"{p.name}:{p.vision_model}"
                for p in self.providers if p.vision_model]
        if self.local is not None and self.local_vision:
            bits.append("local(ollama)")
        return " -> ".join(bits) if bits else "NONE"
