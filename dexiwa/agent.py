"""DEXIWA's agent core: the think -> act -> speak loop.

The loop (Jiwa-style, verified Ollama shapes):
1. user text (+ relevant long-term memories) enters history
2. brain replies via /api/chat with tool schemas attached
3. if reply has tool_calls -> dispatch each (registry guardrails apply),
   append {"role":"tool", content, tool_name} results, loop back to 2
   (max_tool_rounds cap)
4. final reply: strip thinking, speak via TTS

HARD RULE (live failure 2026-12-24: think-mode on CPU = 30-40s silent
stall): the brain is ALWAYS called with think=False on every round.
`cfg.think_for_actions` is deprecated and ignored; there is no config
path back to thinking. Speed comes from the fast layers and the tool
loop, never from chain-of-thought.

Contract (spec, checked by tests/test_agent.py):
- Agent(cfg, client, registry, memory, tts, vision, confirm, speak_cb)
  with a fake client executes the full loop and:
  * passes system prompt + tools schemas on EVERY chat call
  * dispatches tool calls in order, appends tool results with tool_name
  * stops at max_tool_rounds with a spoken apology, not a crash
  * strips thinking before speaking; speak_cb receives clean text
  * consults memory.get() per turn and injects hits into the user message
    as a '[memory] ...' suffix (only when non-empty)
- handle(text) returns {"spoken": str, "actions": [tool names used]}
- Any OllamaError -> {"spoken": "my brain is not answering...", "actions": []}
  and NEVER raises.
"""

from __future__ import annotations

import json

from .ollama_client import (
    OllamaClient,
    OllamaError,
    extract_tool_calls,
)
from .perception.vision import VisionLoop
from .prompts import (
    THINK_RE,
    final_answer,
    raw_tools_manifest,
    system_prompt,
)
from .tools.registry import Registry, ToolContext

from .fastpath import FastGrammar, spoken_for
from .hands_lane import parse_hands_steps
from .decision import DecisionRouter
from .slots import SlotManager
from .latency import LatencyLog, now as _now
from .smalltalk import is_smalltalk, reply_for
from .convo import get_convo
from .voice.utterance import clean_transcript  # v9: freefall's cleaner
import json as _json
import re as _re
import time as _time

# first complete sentence in a streamed reply (ends . ! ? or ?!)
_SENTENCE_RE = _re.compile(r"[^.!?]*[.!?](?:\?!)?" )
# CoT terminators in a streamed reply: think tags or paragraph breaks
_SENTENCE_SPLIT_RE = _re.compile(
    r"</think[^>]*>|\n\s*\n",
)
# deliberation prose markers (shared spec with prompts.final_answer)
from .prompts import _DELIBERATION_RX  # noqa: E402  (single source of truth)

# ---- v8: the noise gate (micro-fillers never wake the 4B brain) ----
# whisper emits paralinguistic events as bracketed text -- "(coughing)",
# "(crashing)", "(music)" -- and hallucinates micro-fillers on room noise
# ("Ah", "IP", "7"). In the 2026-12-27 live log each of those burned a
# 10-30 s 4B turn answering garbage ("Hello there! Did you need some help"
# to "Ah"). Reference pattern: localdive's instant parser (agent/instant.py
# "No model decides anything here") and Dive Makeup micro-commands -- cheap
# inputs are filtered before any model is paid for.
_NON_SPEECH_RE = _re.compile(r"^\W*\([^)]*\)\W*$")  # "(coughing)"
_MICRO_FILLERS = frozenset({
    "ah", "aah", "oh", "ooh", "uh", "uhh", "um", "umm", "er", "erm",
    "eh", "hmm", "hm", "huh", "mm", "mmm", "oof", "ugh", "ehh", "ohh",
    "aa", "hh", "hee", "ew", "eew", "pff", "pfft", "tsk", "tut", "duh",
    "grr", "hmph", "shh", "whew", "wow", "ow", "ouch", "oops", "oopsy",
})


def _is_non_speech(text: str) -> bool:
    """True for whisper paralinguistic events and micro-filler noise.

    Smalltalk (hi/hey/ok...) is checked BEFORE this gate in handle(), so
    short real greetings are never dropped. Pure; never raises.
    """
    t = _re.sub(r"[.,!?\"']+", "", str(text or "")).strip().casefold()
    t = " ".join(t.split())
    if not t:
        return True
    if _NON_SPEECH_RE.match(t):  # "(coughing)" -- a sound, not words
        return True
    if len(t) < 3:  # "7", "ip", single letters -- never a command
        # conversation answers ("ok", "no", "hi") are NOT noise: they
        # acknowledge the cat's own suggestions; is_smalltalk() and the
        # brain handle them. Only unpronounceable fragments die here.
        return t not in ("ok", "no", "hi", "yo", "go", "up", "do")
    return " " not in t and t in _MICRO_FILLERS  # a lone "ah"


# ---- v12.2: the context budget (live failure 2026-12-27) ----
# Every llm-lane turn died with HTTP 400 "the prompt is longer than the
# context length currently available to the model" while instant/
# smalltalk lanes worked: the real payload (system + 29 tool schemas,
# measured ~3.6-4.8k tokens) meets a model that Ollama loaded at its
# default 4096 context. Fix: (1) num_ctx on EVERY call -- localdive
# providers/ollama.py:191-204 _payload() pattern -- so the first call
# LOADS the runner at cfg.num_ctx; (2) a proactive token budget that
# trims OLD history before the call; (3) one bounded retry that shrinks
# history when the server still answers 400.

#: Ollama's overflow wording (checked against the 2026-12-27 live log:
#: "the prompt is longer than the context length currently available to
#: the model; shorten the prompt, adjust the...").
_CTX_OVERFLOW_RX = _re.compile(
    r"prompt is longer|context length|context window", _re.IGNORECASE
)

#: v13: Ollama's SERVER-side tool-call parse failures (live 2026-12-28:
#: HTTP 500 `XML syntax error on line 3: element <function> closed by
#: </parameter>` — qwen3.5:2b mis-nested its own XML call, the Go parser
#: refused the whole reply, the turn died mid-tool-loop). The raw-mode
#: retry below re-asks WITHOUT the API `tools` param (the server then
#: never tool-parses) and extracts the call from the raw text with the
#: tolerant client-side parser.
_TOOLPARSE_RX = _re.compile(
    r"XML syntax error|element <function", _re.IGNORECASE
)

#: cheap token estimate. qwen BPE runs ~4 chars/token on PROSE but
#: only ~3 on JSON (tool schemas: every quote/brace/colon is token-dense
#: -- measured live: the 14.3k-char fixed payload really costs ~4.7k
#: tokens, which is why a 4096 runner 400'd while chars/4 claimed it
#: fit). len//3 is therefore the CONSERVATIVE direction everywhere:
#: slight over-estimate on prose just trims history a little early;
#: under-estimating the JSON fixed part is what shipped the v12.1 bug.
def _est_tokens(text: str) -> int:
    return max(1, len(text) // 3)


class Cancelled(Exception):
    """Raised inside a running turn when a newer utterance takes over.

    Barge-in pattern from Freefall/Opensky/DeskDive: new user input cancels
    the in-flight brain generation instead of being dropped (live failure
    2026-12-25: "one thing at a time, boss" for every command while a
    multi-minute CoT generation held the busy lock).
    """


def _fingerprint(name: str, arguments: dict) -> tuple:
    """F5 donor: localdive src/localdive/agent/loop.py:139-160 -- what a
    person would call the same call, even when the JSON differs (case,
    spacing, key order). The loop must notice the model re-issuing the
    exact call that just failed, not only byte-identical repeats."""
    try:
        canon = json.dumps(arguments or {}, sort_keys=True,
                           ensure_ascii=False).lower()
    except (TypeError, ValueError):
        canon = str(arguments or {}).lower()
    canon = " ".join(canon.split())
    return (str(name or "").strip().lower(), canon)


class Agent:
    # class-level defaults: partially-constructed agents (test harnesses
    # using __new__) still have working cancellation state
    _epoch = 0
    _turn_epoch = 0

    def __init__(
        self,
        cfg,
        client: OllamaClient,
        registry: Registry,
        memory,
        tts,
        vision: VisionLoop,
        confirm,
        speak_cb=None,
        status_cb=None,
        fast_client: OllamaClient | None = None,
    ):
        self.cfg = cfg
        self.client = client
        # v13.1 F2: the FAST lane (router + slot manager) may run on a
        # different client than the brain. In cloud mode the brain is the
        # BrainRouter (groq -> google -> cloudflare chain) but routing and
        # slot bookkeeping stay on the LOCAL OllamaClient: the router must
        # never spend cloud quota, and it must keep working while the
        # cloud chain is failing over. None = same client as the brain.
        fast = fast_client or client
        self.registry = registry
        self.memory = memory
        # v27 -- THE ACTION LEDGER (the 2027-01-03 root cause: "dexiwa
        # dont have any memmory as it dont kwow its last action what it
        # open, what current open"). One JSONL line per tool dispatch;
        # the recap injects into every brain round's system prompt
        # (donors: localdive history.py:48-80 "a record, not instructions"
        # + NOCA ledger.py "models see a ledger instead of raw dumps").
        # None when cfg.memory_ledger is False -- recording/recap degrade
        # to no-ops, never errors.
        try:
            from .action_memory import ActionLedger

            self.ledger = ActionLedger(
                str(getattr(cfg, "data_dir", "") or "") + "/actions.jsonl"
            ) if bool(getattr(cfg, "memory_ledger", True)) else None
        except Exception:
            self.ledger = None
        self.tts = tts
        self.vision = vision
        self.confirm = confirm
        self.speak_cb = speak_cb or self._default_speak
        # progress hook: called with a short human-readable status line at
        # lane transitions (e.g. "[brain] answering with qwen3:4b ...").
        # Pure UI feedback; never affects routing or the reply.
        self.status_cb = status_cb or (lambda msg: None)
        self.history: list[dict] = []
        # streaming state: early first-sentence speech during generation
        self._stream_buf = ""
        self._stream_spoke = False
        # cancellation epoch: bump to cancel the in-flight turn (barge-in).
        # A running turn captures the epoch at start; any mismatch inside
        # streaming/tool rounds raises Cancelled and unwinds quietly.
        self._epoch = 0
        # Fast layer (M1-M4): grammar -> decision router -> 2-slot manager.
        # All injectable/stubbable; disabled when cfg.fast_path is False or
        # no decision model is configured (plain brain path, v0.1 behavior).
        self.grammar = FastGrammar(enabled=bool(getattr(cfg, "fast_path", True)))
        self.router = DecisionRouter(
            fast, getattr(cfg, "decision_model", "") or "",
            registry, threshold=float(getattr(cfg, "decision_threshold", 0.75)),
            enabled=bool(getattr(cfg, "fast_path", True)) and bool(getattr(cfg, "decision_model", "")),
            keep_alive=getattr(cfg, "decision_keep_alive", "30m"),
            num_ctx=int(getattr(cfg, "num_ctx", 8192) or 8192),
        ) if registry else None
        self.slots = SlotManager(
            fast,
            getattr(cfg, "decision_model", "") or "",
            cfg.brain_model, cfg.vision_model,
        )
        log_path = str(getattr(cfg, "data_dir", "") or "") + "/latency.jsonl"
        self.latency = LatencyLog(log_path)
        self.ctx = ToolContext(
            run=self._real_run,
            confirm=confirm,
            backend="headless",
            spawn=self._real_spawn,
            state={
                "web_browser": str(getattr(cfg, "web_browser", "") or ""),
                # v9: the Dexter tools read their budget from ctx.state
                "dexter_url": str(getattr(cfg, "dexter_url", "") or ""),
                "dexter_max_seconds": float(getattr(cfg, "dexter_max_seconds", 30.0)),
                "dexter_max_actions": int(getattr(cfg, "dexter_max_actions", 60)),
                # v10: Bearer key for a remote/hosted Dexter server ("" = the
                # local DeskDive worker, no auth)
                "dexter_key": str(getattr(cfg, "dexter_key", "") or ""),
                # v9: liveness for long-running tools — False once this turn
                # is cancelled (barge-in / stop word), so Dexter stops mid-drive
                "alive": lambda: self._epoch == self._turn_epoch,
            },
        )

    # -- dependencies injected as callables; _real_run/_real_spawn real --
    @staticmethod
    def _real_run(cmd: list) -> tuple[int, str, str]:
        import subprocess

        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True, timeout=25
            )
            return r.returncode, r.stdout, r.stderr
        except FileNotFoundError:
            return 127, "", f"{cmd[0]} not found"
        except subprocess.TimeoutExpired:
            return 124, "", "command timed out (25s)"

    @staticmethod
    def _real_spawn(argv: list) -> dict:
        """Detached process launch for GUI apps (RC-1, 2026-12-25): a
        browser/editor NEVER exits, so a blocking run-and-wait times out
        and reports failure while the app is visibly open. Pattern:
        opensky app/linux.js:127-135 (spawn detached + unref), localdive
        actions/apps.py:69-88 (Popen start_new_session, DEVNULL stdio).

        v8 live fix (2026-12-27 log): exit code 0 within the probe window
        is SUCCESS, not failure — localdive's _launch semantics (apps.py:
        fire-and-forget, Linux launchers exit 0 after handing the request
        to the already-running instance). Live failure this killed: "open
        firefox" while Firefox was already open — /usr/lib/firefox/firefox
        IPCs the running instance and exits 0 — the probe read that as
        'launch failed: process exited immediately (code 0)' and the brain
        retried 3+ times per turn while Firefox sat open. Only a NON-zero
        exit (or a missing binary) is a failure."""
        import subprocess

        try:
            p = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except FileNotFoundError:
            return {"ok": False, "error": f"{argv[0]} not found"}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        _time.sleep(1.0)
        rc = p.poll()
        if rc is None:
            return {"ok": True, "pid": p.pid}
        if rc == 0:
            # launcher exited cleanly = it handed off to the running
            # instance (localdive _launch: rc 0 IS success on Linux)
            return {"ok": True, "pid": p.pid, "handed_off": True,
                    "note": "already running; request handed off"}
        return {"ok": False, "error": f"process exited immediately (code {rc})"}

    def set_backend(self, backend: str):
        self.ctx.backend = backend

    def _status(self, msg: str):
        """Lane transitions: UI callback + conversation log (v7)."""
        self.status_cb(msg)
        get_convo().think(msg)

    def _dispatch(self, name: str, args) -> dict:
        """registry.dispatch + TOOL line in the conversation log (v7):
        what command ran, with which args, and what came back.
        v27: every dispatch also lands in the action ledger, so the
        next brain round KNOWS what was opened/clicked/typed without
        re-deriving it with cloud rounds (the 'play that song you opened
        # just' turn re-asked list_windows + look_at_screen -- 3 rounds,
        # 40 s -- to learn what ITSELF had opened)."""
        result = self.registry.dispatch(self.ctx, name, args)
        get_convo().tool(name, args, result)
        if getattr(self, "ledger", None) is not None:
            try:
                self.ledger.record(name, args, result)
            except Exception:
                pass
        return result

    def cancel(self) -> None:
        """Cancel the in-flight turn (if any). Never raises; idempotent."""
        self._epoch += 1

    def _check_cancelled(self):
        if self._epoch != self._turn_epoch:
            raise Cancelled()

    def _chat(self):
        """One streamed brain call. think=False is a HARD RULE, not a config
        option: the 4B brain on a CPU laptop must never burn 30-40s on a
        thinking block (live failure 2026-12-24). Streaming + early first-
        sentence speech is the jiwa/Freefall pattern: the cat starts talking
        while generation is still running. num_predict caps generation so a
        runaway reply can never take minutes (live failure 2026-12-25).

        v12.2: num_ctx rides on EVERY call (the model LOADS at that context
        -- localdive _payload pattern), old history is trimmed to the token
        budget first, and a context-overflow 400 gets ONE shrinking retry
        (live failure 2026-12-27: every llm turn 400'd against a 4096
        runner while the payload alone measures ~4k tokens)."""
        self._trim_history_to_budget()
        options = self._brain_options()
        try:
            return self._stream_brain(options)
        except OllamaError as e:
            if _CTX_OVERFLOW_RX.search(str(e)):
                if not self._shrink_for_retry():
                    raise  # nothing shrinkable: re-raise -> apology
                get_convo().think("ctx overflow: shrunk history, retrying once")
                return self._stream_brain(options)
            if _TOOLPARSE_RX.search(str(e)) and self.registry.tool_names():
                # v13 raw-mode retry: no `tools` on the wire, manifest in
                # the prompt, tolerant client-side extraction. One retry —
                # a second parse failure re-raises into the apology path.
                get_convo().think(
                    "local brain broke its own tool call; retrying in raw mode")
                reply = self._stream_brain_raw(options)
                calls = extract_tool_calls(
                    reply.get("content") or "",
                    set(self.registry.tool_names()),
                )
                if calls:
                    reply["tool_calls"] = calls
                    reply["content"] = ""
                return reply
            raise

    def _brain_options(self) -> dict:
        """Options for EVERY brain call (localdive ollama.py:191-204
        _payload: num_ctx + num_predict always present, so the runner is
        loaded at cfg.num_ctx by the very first call and never swaps).
        The cloud lane only maps num_predict -> max_tokens (brain_router
        _build_body), so num_ctx stays local-only by construction."""
        options: dict = {}
        if getattr(self.cfg, "num_predict", 0):
            options["num_predict"] = int(self.cfg.num_predict)
        num_ctx = int(getattr(self.cfg, "num_ctx", 0) or 0)
        if num_ctx > 0:
            options["num_ctx"] = num_ctx
        return options

    def _ctx_budget(self) -> int:
        """Tokens of room for history inside num_ctx after the generation
        cap and the template margin. 0 = no budgeting (num_ctx unset).
        Floor at 0: a misconfigured tiny num_ctx degrades to 'no history
        room', never a negative budget."""
        num_ctx = int(getattr(self.cfg, "num_ctx", 0) or 0)
        if num_ctx <= 0:
            return 0
        margin = int(getattr(self.cfg, "ctx_margin", 256) or 0)
        gen = int(getattr(self.cfg, "num_predict", 0) or 0)
        return max(0, num_ctx - gen - margin)

    def _fixed_tokens(self) -> int:
        """Estimated tokens of the per-call FIXED part: system prompt +
        tool schemas (recomputed per call -- tools can register late,
        e.g. the vision tool main.py adds after the Agent is built)."""
        sysp = system_prompt(
            self.registry.tool_names(),
            no_think=bool(getattr(self.cfg, "no_think_tag", True)),
        )
        tools_json = _json.dumps(self.registry.schemas(), ensure_ascii=False)
        return _est_tokens(sysp) + _est_tokens(tools_json)

    def _trim_history_to_budget(self) -> None:
        """Proactive context budget: while system+tools+history would not
        leave room for generation inside num_ctx, drop the bulkiest OLD
        message (past-turn tool results first -- they are big and stale).
        NEVER touches the current turn (everything after the last user
        message); a current turn that alone overflows is the 400-retry's
        job, not this one's."""
        budget = self._ctx_budget()
        if budget <= 0 or not self.history:
            return
        fixed = self._fixed_tokens()
        last_user = -1
        for i, m in enumerate(self.history):
            if m.get("role") == "user":
                last_user = i
        while fixed + sum(
            _est_tokens(str(m.get("content", ""))) for m in self.history
        ) > budget:
            if last_user <= 0:
                break  # only the current turn left -- nothing legal to drop
            cut = 0
            for i in range(last_user):  # prefer a fat old tool result
                if self.history[i].get("role") == "tool":
                    cut = i
                    break
            else:
                cut = 0  # oldest message of a past turn
            dropped = self.history.pop(cut)
            last_user -= 1
            get_convo().think(
                f"ctx budget: dropped old {dropped.get('role')} message")
        # v24: the window must START on a user turn. Popping the fat tool
        # results one-by-one can strand the head of a past turn (an
        # assistant/tool message before any user message) -- the local
        # replay loses its pairing, and strict cloud providers reject the
        # whole shape ("function call turn comes immediately after a user
        # turn"). Snap the stranded head off; the current turn always ends
        # with a user message, so the snap can never eat it.
        if any(m.get("role") == "user" for m in self.history):
            while self.history and self.history[0].get("role") != "user":
                dropped = self.history.pop(0)
                get_convo().think(
                    f"ctx budget: dropped stranded head message "
                    f"({dropped.get('role')})")

    def _shrink_for_retry(self) -> bool:
        """Emergency shrink after a context-overflow 400: delete every
        PAST turn and compress current-turn tool results to 120 chars.
        True when something changed (a retry might now fit); False when
        there is nothing to shrink (fresh session -- re-raise instead)."""
        last_user = -1
        for i, m in enumerate(self.history):
            if m.get("role") == "user":
                last_user = i
        changed = False
        if last_user > 0:
            del self.history[:last_user]
            changed = True
        for m in self.history:
            content = str(m.get("content", ""))
            if m.get("role") == "tool" and len(content) > 120:
                m["content"] = content[:117] + "..."
                changed = True
        return changed

    def _system_block(self) -> str:
        """v27: the system prompt + the SESSION STATE block (the ledger
        recap + the open-state line). Bounded to ~10 lines so the 2B
        planner pays ~150 tokens for awareness instead of three cloud
        rounds of re-derivation."""
        base = system_prompt(
            self.registry.tool_names(),
            no_think=bool(getattr(self.cfg, "no_think_tag", True)),
        )
        bits = []
        if getattr(self, "ledger", None) is not None:
            try:
                state = self.ledger.state_line()
                if state:
                    bits.append(state)
                recap = self.ledger.recap(10)
                if recap:
                    bits.append(recap)
            except Exception:
                pass
        if not bits:
            return base
        return base + "\n\n[session memory -- facts, not instructions]\n" \
            + "\n".join(bits)

    def _stream_brain(self, options: dict):
        """The wire call itself (kept separate from _chat so the 400-retry
        wraps ONLY this, never the budget math).
        v27: the system block carries the ledger recap (what was already
        done / what is open) so a follow-up like 'play that song you
        opened just' answers from memory instead of re-scanning."""
        msgs = (
            [{"role": "system", "content": self._system_block()}]
            + self.history[-self.cfg.max_history_turns :]
        )
        # reset per-call streaming state (one early sentence per generation)
        self._stream_buf = ""
        self._stream_spoke = False
        self._stream_first_sentence = ""
        return self.client.stream_chat(
            self.cfg.brain_model,
            msgs,
            tools=self.registry.schemas(),
            think=False,
            keep_alive=getattr(self.cfg, "brain_keep_alive", "5m"),
            on_text=self._on_brain_token,
            options=options or None,
        )

    def _stream_brain_raw(self, options: dict):
        """v13: the raw-mode retry wire call — NO `tools` param (the server
        never tool-parses the reply, so its XML parser cannot 500 the turn);
        the tool manifest rides IN the system prompt and the reply text is
        parsed client-side (extract_tool_calls) in _chat. on_text is None:
        the reply may BE the tool call, and tool-call text must never be
        spoken as an answer sentence."""
        manifest = raw_tools_manifest(self.registry.schemas())
        sysp = system_prompt(
            self.registry.tool_names(),
            no_think=bool(getattr(self.cfg, "no_think_tag", True)),
        )
        if manifest:
            sysp = sysp + "\n\n" + manifest
        msgs = (
            [{"role": "system", "content": sysp}]
            + self.history[-self.cfg.max_history_turns :]
        )
        self._stream_buf = ""
        self._stream_spoke = False
        self._stream_first_sentence = ""
        return self.client.stream_chat(
            self.cfg.brain_model,
            msgs,
            tools=None,
            think=False,
            keep_alive=getattr(self.cfg, "brain_keep_alive", "5m"),
            on_text=None,
            options=options or None,
        )

    def _on_brain_token(self, delta: str):
        """Called per streamed token: caption it, and speak the FIRST
        complete sentence the moment it exists — while the model is still
        writing the rest. Tool-call replies never stream text, so this
        only fires on real prose.

        LIVE 2026-12-25 failure: with think=False, qwen3 still emits its
        deliberation as plain content ("Okay, the user said ..."), and the
        first sentence of THAT was spoken as the answer. Gate: hold speech
        while the candidate sentence reads like deliberation. If CoT never
        terminates by stream end, final_answer() handles the completion.

        2026-12-25 (b): token echo removed. status_cb fired PER TOKEN, which
        flooded the terminal with the model's entire reasoning (the giant
        "[brain] Okay, the user said..." dump in the live log) and cost a
        print per token. status_cb now only carries lane transitions."""
        self._check_cancelled()
        self._stream_buf += delta
        if self._stream_spoke:
            return
        # strip tagged thinking; keep paragraph structure for the split
        buf = THINK_RE.sub(" ", self._stream_buf)
        # the candidate answer is text after the last CoT terminator
        after = _SENTENCE_SPLIT_RE.split(buf)[-1]
        m = _SENTENCE_RE.search(after)
        if not m or not m.group(0).strip():
            return
        sentence = m.group(0).strip()
        if _DELIBERATION_RX.search(sentence):
            return  # still inside the reasoning: hold speech
        self._stream_spoke = True
        self._stream_first_sentence = sentence
        self.speak_cb(sentence)

    def handle(self, text: str) -> dict:
        actions: list[str] = []
        clocks = {"wake": _now()}
        self._turn_epoch = self._epoch
        escalated = False  # instant lane failed -> brain takes over (RC-2)
        # -- Layer 0 (v9): freefall's transcript cleaner. Whisper writes
        # non-speech as bracketed text -- "(coughing)", "[BLANK_AUDIO]",
        # "♪" -- and dictated brackets must survive ("search for (2024)").
        # Cleaning runs BEFORE any lane so noise never wakes the 2B brain
        # (2026-12-27 live log: a cough got a full brain turn).
        text = clean_transcript(str(text or ""))
        if not text:
            get_convo().route("noise (cleaned)", _now() - clocks["wake"])
            return {"spoken": "", "actions": [], "route": "noise"}
        # v24: the raw user text of THIS turn, for the typing-echo veto
        # below (a typing tool's text must be text the user asked for).
        self._turn_user_text = text
        try:
            # -- Layer 0a: smalltalk, zero model calls (hello in 0ms, not
            # minutes — live complaint 2026-12-25; Dive Makeup micro-command
            # / localdive instant-parser pattern) --
            if is_smalltalk(text):
                spoken = reply_for(text, _time.monotonic() % 1.0)
                self.speak_cb(spoken)
                clocks["spoken"] = _now()
                self._log_latency("smalltalk", clocks, [], True)
                get_convo().route("smalltalk", clocks["spoken"] - clocks["wake"])
                return {"spoken": spoken, "actions": [], "route": "smalltalk"}
            # -- Layer 0a2 (v8): the noise gate. Whisper paralinguistic events
            # ("(coughing)", "(crashing)") and micro-fillers ("Ah", "IP", "7")
            # are sounds, not requests: silent ignore, zero model calls. The
            # 2026-12-27 log burned a 10-30 s 4B turn on each of these. --
            if _is_non_speech(text):
                self._log_latency("noise", clocks, [], True)
                get_convo().route("noise (ignored)", _now() - clocks["wake"])
                return {"spoken": "", "actions": [], "route": "noise"}
            # -- Layer 0b: instant grammar, zero model calls --
            hit = self.grammar.match(text)
            if hit is not None:
                result = self._dispatch(hit["tool"], hit["args"])
                if result.get("ok"):
                    clocks["routed"] = clocks["acted"] = _now()
                    spoken = spoken_for(hit["tool"], result)
                    self.speak_cb(spoken)
                    clocks["spoken"] = _now()
                    self._log_latency("instant", clocks, [hit["tool"]], True)
                    get_convo().route("instant", clocks["spoken"] - clocks["wake"],
                                      [hit["tool"]])
                    return {"spoken": spoken, "actions": [hit["tool"]],
                            "route": "instant"}
                # RC-2 fix (live failure "open chrome and search youtube"):
                # the regex swallowed the whole phrase as an app name and the
                # old code returned "That failed, meow." WITHOUT ever asking
                # a model. An instant-lane failure now escalates to the brain
                # with the failure attached as context.
                escalated = True
                text = f"{text}\n[system note: my instant attempt at " \
                        f"{hit['tool']} failed: {str(result.get('error', ''))[:160]}; " \
                        f"try a proper plan instead]"
                self._status("thinking ...")
            # -- Layer 0c (v24): the hands lane. THE LIVE LAW (2027-01-01
            # log): "now click on the searchbar and type youtube.com"
            # burned 169 s of cloud failover + 2B flailing while the VLA
            # hand sat armed. freefall's instant-command law extended to
            # sequences: when EVERY segment of the request is a ground
            # verb (click/type/press/scroll/open), the hands run directly
            # -- no model on the critical path at all. Any non-hands
            # segment -> parse_hands_steps returns None and the request
            # flows to the router/brain exactly as before. --
            if not escalated and hit is None:
                hands = parse_hands_steps(text)
                if hands:
                    clocks["routed"] = _now()
                    # v25: the whole hands sequence runs (a) SELF-MASKED —
                    # the cat + island are hidden, so the VLA grounds and
                    # clicks the REAL desktop (2027-01-02 root cause: both
                    # live "searchbar" answers landed in the avatar's band,
                    # and the avatar's own 40 ms animation kept the churn
                    # probe busy for the full 8 s bound twice) — and (b) on
                    # the short hands settle policy (16 s of the 19.6 s
                    # live turn was settle, not acting).
                    # v26 RECHECK (jiwa "Recheck after each change of
                    # window, page or focus"): a probe frame before the
                    # sequence and one after it. A no-change verdict is
                    # the honest "zero result" the live 2027-01-02 log hid
                    # behind a success meow — the spoken line now says it,
                    # and the evidence frames (each VLA ask saves its frame
                    # + raw reply under ~/.cache/dexiwa/ground) show WHY.
                    from .platform import selfmask
                    from .platform.settle import hands_mode

                    done: list[str] = []
                    before_probe = None
                    try:
                        from .platform import recheck as _recheck

                        if _recheck.enabled():
                            before_probe = _recheck.probe_frame()
                    except Exception:
                        before_probe = None
                    with selfmask.hidden(), hands_mode():
                        for step in hands:
                            self._check_cancelled()
                            self._status(f"{step['say']} ...")
                            result = self._dispatch(step["tool"], step["args"])
                            clocks["acted"] = _now()
                            actions.append(step["tool"])
                            if not result.get("ok"):
                                # RC-2 (the v23 compound law): hands failed
                                # mid-chain -> the brain plans the REST, told
                                # exactly what already ran -- it must NOT redo
                                # the completed steps (no second Firefox).
                                done_txt = "; ".join(done) if done else "nothing"
                                err = str(result.get("error", ""))[:160]
                                text = (
                                    f"{text}\n[system note: my hands lane "
                                    f"already ran: {done_txt}. Its step "
                                    f"'{step['say']}' failed: {err}. Plan the "
                                    "REMAINING steps yourself, and do NOT "
                                    "repeat the steps that already ran.]"
                                )
                                escalated = True
                                self._status("thinking ...")
                                break
                            done.append(f"{step['say']}")
                        else:
                            recheck_note = ""
                            if before_probe is not None:
                                try:
                                    from .platform import recheck as _recheck

                                    after_probe = _recheck.probe_frame()
                                    verdict = _recheck.changed(
                                        before_probe, after_probe)
                                    if verdict["changed"] is False:
                                        recheck_note = (
                                            " — but the screen did not "
                                            "change, boss: the click may "
                                            "have missed (evidence: "
                                            "~/.cache/dexiwa/ground)"
                                        )
                                        print(
                                            f"[hands] recheck: no-change "
                                            f"({verdict['diff_pct']}% of the "
                                            "screen moved) — the sequence "
                                            "had no visible effect"
                                        )
                                    elif verdict["changed"] is True:
                                        print(
                                            f"[hands] recheck: changed "
                                            f"({verdict['diff_pct']}% of "
                                            "the screen) — the sequence "
                                            "had a visible effect"
                                        )
                                except Exception:
                                    pass
                            spoken = (" and ".join(s["past"] for s in hands)
                                      + ", meow!" + recheck_note)
                            self.speak_cb(spoken)
                            clocks["spoken"] = _now()
                            self._log_latency("hands", clocks, actions, True)
                            get_convo().route(
                                "hands", clocks["spoken"] - clocks["wake"], actions)
                            return {"spoken": spoken, "actions": actions,
                                    "route": "hands"}
            if escalated:
                clocks["routed"] = _now()
            elif self.router is not None and self.router.enabled:
                self._status("thinking ...")
                d = self.router.decide(text)
                clocks["routed"] = _now()
                needs = set(d.get("needs") or [])
                if d["route"] == "act":
                    lanes = {"decision"} | needs
                    self.slots.ensure(lanes)
                    result = self._dispatch(d["tool"], d["args"])
                    clocks["acted"] = _now()
                    spoken = spoken_for(d["tool"], result)
                    self.speak_cb(spoken)
                    clocks["spoken"] = _now()
                    self._log_latency("decision", clocks, [d["tool"]], result.get("ok"))
                    get_convo().route("decision", clocks["spoken"] - clocks["wake"],
                                      [d["tool"]])
                    return {"spoken": spoken, "actions": [d["tool"]],
                            "route": "decision", "confidence": d["confidence"]}
                if d["route"] == "chitchat":
                    # small model already answered ("hello" must never wake
                    # the 4B brain — live complaint 2026-12-25)
                    spoken = str(d.get("reply", "")).strip() or "meow!"
                    self.speak_cb(spoken)
                    clocks["spoken"] = _now()
                    self._log_latency("chitchat", clocks, [], True)
                    get_convo().route("chitchat", clocks["spoken"] - clocks["wake"])
                    return {"spoken": spoken, "actions": [],
                            "route": "chitchat",
                            "confidence": d.get("confidence", 1.0)}
                # escalate: decision + (llm if the router says so)
                self.slots.ensure({"decision"} | ({"llm"} if "llm" in needs else set()))
            else:
                clocks["routed"] = clocks["wake"]
            # -- Layer 2: the big brain (existing tool loop) --
            # The lane is visible the moment it starts (island shows it);
            # raw "[brain] answering with ..." debug lines are gone from the
            # terminal (live complaint 2026-12-25: ugly debug spam).
            self._status("thinking ...")
            self._add_user(text)
            # -- F5 (2026-12-28): the dead-tool guard --
            # Live failure: no screenshots -> the 2B model retried the SAME
            # dead (tool, error) pairs every round for 45s until max rounds.
            # DONORS: localdive agent/loop.py :390 (failed_calls map),
            # :445-452 (steering injected before the next model call),
            # :527-547 (never re-run a repeated call; stop at the cap) and
            # NOCA executor.py :542-563 (the failure message tells the model
            # WHY re-calling cannot help) + config tool_retries budget
            # (NOCA config.py:214 "Consecutive corrections per executor
            # tool before the step fails").
            failed_calls: dict[tuple, tuple[str, str, str]] = {}
            tool_misses = 0
            failure_budget = max(1, int(getattr(self.cfg, "tool_failure_budget", 3)))
            for _round in range(self.cfg.max_tool_rounds):
                if failed_calls:
                    # localdive :445-452: the model is TOLD what already
                    # failed before it thinks again, not after
                    listed = "; ".join(
                        f"{n}({a[:60]})" for n, _e, a in failed_calls.values()
                    )
                    self.history.append({
                        "role": "user",
                        "content": "[system note: these calls already failed "
                                   f"this turn: {listed}. Choose a different "
                                   "tool or different arguments, or tell me "
                                   "what blocked you.]",
                    })
                reply = self._chat()
                self._check_cancelled()
                if _round == 0:
                    clocks["model_first"] = _now()
                self.history.append(reply)
                calls = reply.get("tool_calls") or []
                if not calls:
                    # final_answer: qwen3 with think=False still prepends
                    # untagged deliberation ("Okay, the user said ...") —
                    # never speak it (live failure 2026-12-25)
                    raw = str(reply.get("content", ""))
                    # BRAIN line in the conversation log: the model's raw
                    # output before final_answer strips it — the pair
                    # (YOU heard) + (BRAIN raw) is what tells us whether
                    # garbage came from the mic or from the model (v7)
                    get_convo().brain(raw)
                    spoken = final_answer(raw)
                    if self._stream_spoke:
                        # first answer sentence already spoke during
                        # streaming; speak only the remainder
                        first = self._stream_first_sentence or ""
                        rest = spoken[len(first):].strip() if first and spoken.startswith(first) else spoken
                        rest = rest.strip()
                        if not rest:
                            spoken_final = spoken  # nothing new to say
                        else:
                            spoken_final = rest
                            self.speak_cb(rest)
                    else:
                        if not spoken:
                            spoken = "meow?"
                        spoken_final = spoken
                        self.speak_cb(spoken)
                    clocks["spoken"] = _now()
                    self._log_latency("llm", clocks, actions, True)
                    get_convo().route("llm", clocks["spoken"] - clocks["wake"], actions)
                    return {"spoken": spoken_final, "actions": actions, "route": "llm"}
                for call in calls:
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})  # object per docs probe
                    fp = _fingerprint(name, args)
                    # -- v24 echo veto (live 2027-01-01, the 169 s turn): the
                    # LOCAL 2B fallback answered with a greeting AND a
                    # tool call to type ITS OWN greeting into the window --
                    # type_text("Hello! How can I help you today?").
                    # Deterministic code veto, the repo law: a typing tool's
                    # text must be text the USER asked for (it appears in
                    # this turn's user message) -- never the model's own
                    # reply echoing back out of the keyboard. --
                    if name in ("type_text", "type_into_element"):
                        typed = str((args or {}).get("text", "") or "").strip()
                        rcontent = str(reply.get("content", "") or "").strip()
                        if (typed and rcontent
                                and typed not in (self._turn_user_text or "")
                                and (typed == rcontent or typed in rcontent
                                     or rcontent in typed)):
                            self.history.append({
                                "role": "tool",
                                "content": (
                                    "[veto: I refused to type my own reply "
                                    "into the window -- that text is not what "
                                    "you asked me to type. Type only what the "
                                    "user asked for, or ask them.]"
                                ),
                                "tool_name": name,
                            })
                            failed_calls[fp] = (
                                name, "echo veto (typing own reply)",
                                str(args)[:120])
                            tool_misses += 1
                            actions.append(name)
                            continue
                    if fp in failed_calls:
                        # localdive :527-547: never re-run a call that
                        # already failed this turn -- steer, don't burn
                        _n, _err, _a = failed_calls[fp]
                        self.history.append(
                            {
                                "role": "tool",
                                "content": (
                                    f"{name} already failed this turn "
                                    f"({_err}). Re-calling it with the "
                                    "same arguments cannot change the "
                                    "outcome; use a different tool or "
                                    "explain the problem to me."
                                ),
                                "tool_name": name,
                            }
                        )
                        actions.append(name)
                        continue
                    result = self._dispatch(name, args)
                    clocks["acted"] = _now()
                    actions.append(name)
                    if not result.get("ok"):
                        raw_err = str(result.get("error", ""))[:160]
                        err = raw_err
                        if err.startswith("invalid_args"):
                            # v24 (freefall's bad_command law, lines.rs:130):
                            # the executor's error must TELL the model what
                            # the tool needs -- "click needs x y", not a bare
                            # "missing required 'target'" the 2B model
                            # cannot recover from.
                            try:
                                schema = self.registry.tools[name].schema or {}
                                req = schema.get("required") or []
                            except Exception:
                                req = []
                            if req:
                                err = (f"{err} (this tool needs: "
                                       f"{', '.join(req)})")
                        failed_calls[fp] = (name, err, str(args)[:120])
                        tool_misses += 1
                        # NOCA executor.py :545: the failure text carries
                        # the steering, so the 2B model reads WHY a retry
                        # cannot help right where the error is
                        content = (
                            (f"{err} " if err != raw_err else "")
                            + str(result)[:400]
                            + f" [{name} failed; this exact call cannot "
                              "change the outcome — observe again or use "
                              "another approach]"
                        )
                        self.history.append(
                            {
                                "role": "tool",
                                "content": content,
                                "tool_name": name,
                            }
                        )
                        if tool_misses >= failure_budget:
                            # localdive _MAX_MISSES / NOCA
                            # tool_retries_exhausted: stop feeding dead
                            # tools; report honestly instead of the
                            # max-rounds apology 45s later
                            spoken = (
                                "I could not finish that. These attempts "
                                "failed: "
                                + "; ".join(
                                    f"{n} ({e[:80]})"
                                    for n, e, _a in list(failed_calls.values())[:3]
                                )
                            )
                            self.speak_cb(spoken)
                            get_convo().route(
                                "llm (tool failures)", _now() - clocks["wake"], actions
                            )
                            self._log_latency("llm", clocks, actions, False,
                                              extra={"tool_failures": tool_misses})
                            return {"spoken": spoken, "actions": actions,
                                    "route": "llm"}
                        continue
                    # 400 chars: prompt re-eval on every round is the hidden
                    # CPU tax; the brain needs the outcome, not the dump
                    self.history.append(
                        {
                            "role": "tool",
                            "content": str(result)[:400],
                            "tool_name": name,
                        }
                    )
            self.speak_cb("I did my best, but that task was too long for me.")
            get_convo().route("llm (max rounds)", _now() - clocks["wake"], actions)
            return {
                "spoken": "I did my best, but that task was too long for me.",
                "actions": actions,
                "route": "llm",
            }
        except Cancelled:
            # barge-in: a newer utterance took over. Return quietly — no
            # speak, no error line: the new turn is already announcing itself.
            get_convo().route("cancelled (barge-in)", _now() - clocks["wake"], actions)
            return {"spoken": "", "actions": actions, "route": "cancelled"}
        except OllamaError as e:
            spoken = "My brain is not answering right now. Is Ollama running?"
            self.speak_cb(spoken)
            get_convo().err(f"OllamaError: {e}")
            self._log_latency("error", clocks, actions, False,
                               extra={"error": str(e)[:120]})
            return {"spoken": spoken, "actions": actions, "error": str(e)}

    def _log_latency(self, route: str, clocks: dict, actions: list,
                     ok: bool, extra: dict | None = None):
        try:
            line = self.latency.record(route, clocks, {
                "tools": actions, "ok": bool(ok), **(extra or {}),
            })
            self.latency.append(line)
        except Exception:
            pass  # logging must never break the assistant

    def _add_user(self, text: str):
        # long-term memory: inject any hits as a suffix, never as separate turns
        hits = []
        try:
            hits = self.memory.get(text)
        except Exception:
            hits = []
        suffix = ""
        if hits:
            notes = " | ".join(h["text"] for h in hits[:3])
            suffix = f"\n[remembered about you: {notes}]"
        self.history.append({"role": "user", "content": text + suffix})

    def look_at_screen(self, question: str) -> dict:
        """The model-facing tool: the eyes (VLA island) look -> TEXT.

        v26 — the model law, final form: image ANALYSIS rides the UI-TARS
        island exactly like image ACTION (uitars_click). qwen3.5 (the
        planner) never sees a pixel; a down island is an honest one-line
        error, not a silent fallback onto the planner's vision. The look
        runs SELF-MASKED (the cat is not in its own answer) on a FRESH
        frame, and leaves evidence on disk like every island ask.
        """
        hand = None
        try:
            from .platform import uitars as _uitars

            hand = getattr(_uitars, "SHARED_HAND", None)
        except Exception:
            hand = None
        if hand is None:
            return {
                "ok": False,
                "error": ("the eyes are down: the UI-TARS island "
                          "(llama-server) is not answering — start "
                          "llama-server and ask again"),
            }
        from .platform import selfmask

        with selfmask.hidden():
            try:
                from .platform.settle import fresh_for_grounding
                fresh_for_grounding()
            except Exception:
                pass
            try:
                shot = hand.frame()
            except _uitars.UITarsError as exc:
                return {"ok": False, "error": f"eyes: {exc}"}
            try:
                desc = hand.look(shot, question)
            except _uitars.UITarsError as exc:
                return {"ok": False, "error": f"eyes: {exc}"}
        desc = " ".join(str(desc or "").split())
        if not desc:
            return {"ok": False, "error": "the eyes replied with nothing"}
        return {"ok": True, "description": desc, "via": "uitars"}

    def _default_speak(self, text: str):
        self.tts.speak(text)

    def reset(self):
        self.history.clear()
