# DEXIWA fix plan — Rattle discipline (Promise → Contract → Proof → Verdict)

## Phase 0 — Trusted base (probed, not assumed)

- Python 3.x, PyQt6 (probe run in this session): `drawText(QRect, str)` → **TypeError**;
  `drawText(QRect, int, str)` → **accepted**. Evidence in session log.
- Baseline: `python -m pytest -q` → **208 passed** (exit 0).
- Axioms (assumed, not checked): real Ollama/qwen3 behavior on the user's machine
  cannot be exercised here (no GPU/no models). All model-behavior fixes are pinned by
  fake-client contract tests instead.

## Root causes (verified against the user's traceback/log)

**RC1 — crash.** `dexiwa/cat.py:501` `p.drawText(rect, shown)` uses a PyQt6 overload
that does not exist. Any bubble draw → TypeError → paintEvent dies → core dump.
Matches the user's traceback line-for-line.

**RC2 — reasoning spoken / minutes of wait.** The brain is called with `think=False`,
but qwen3:4b still emits its deliberation as *plain content with no <think</think tags*
(user's log shows `[brain] Okay, the user said "Hello..."` followed by `Meow! ...`).
Consequences: (a) `_on_brain_token` speaks the **first sentence of the reasoning**
("Okay, the user said ...") as the early answer — that's the "it answers, then thinks
again, then answers again" effect; (b) the final speak reads the whole CoT because
`strip_thinking` only removes *tagged* blocks.

**RC3 — "hello" escalates to the big model.** `DecisionRouter.decide` has exactly two
routes: `act` (a tool) and `escalate` (the brain). A greeting maps to no tool, so it
escalates by design. There is no chitchat lane for the small model to answer directly.

## Module-by-module plan (each module: promise → contract → proof)

### M1 — `dexiwa/cat.py` (RC1)

- **Promise:** `_draw_bubble` renders text inside the bubble without raising, for any
  `bubble_text`, including text longer than 90 chars (truncated) and empty-ish text.
- **Contract:** `p.drawText(rect, int(Qt.TextFlag.TextWordWrap), shown)` — the
  3-argument overload proven to exist by the probe.
- **Proof:** new headless Qt test `tests/test_bubble_paint.py`:
  instantiate the real `CatWindow` (offscreen), force `bubble_text`/`bubble_until`,
  call `win.repaint()` / grab the pixmap — must not raise. Plus a direct
  `QPainter.drawText(QRect, int, str)` smoke on a pixmap.
  Mutation: revert to 2-arg → test must fail.

### M2 — `dexiwa/prompts.py` (RC2, part 1): final-answer extraction

- **Promise (new function `final_answer(text)`):** given a reply that may contain
  qwen3-style untagged CoT followed by the real answer, return ONLY the answer.
  Heuristic (spec, from the observed failure shape): qwen3's CoT ends and the answer
  begins at the last paragraph break before a short final block — concretely, split on
  blank lines / newlines and keep the last non-empty chunk that is ≤ 400 chars;
  if the whole text is one chunk, return it stripped (nothing to split).
  Also strip `<think</think` blocks first (existing `strip_thinking`).
- **Contract (machine-checked):**
  - `final_answer("Okay, the user said... So the reply should be X.\n\nMeow! Hello!")`
    → `"Meow! Hello!"` (CoT removed)
  - `final_answer("Meow! Hello!")` → unchanged (short clean answer kept)
  - `final_answer("<think</think...")` → tags removed
  - `final_answer("")` → `""`; never raises for any str input.
- **Proof:** example tests on every branch + property test: for all inputs,
  `final_answer(t)` is a suffix-or-equal of `strip_thinking(t)` and never raises.

### M3 — `dexiwa/agent.py` (RC2, part 2): stop speaking the reasoning live

- **Promise:** during streaming, the cat does NOT speak until text that survives
  `final_answer`-style filtering exists; the early-spoken sentence can never be CoT.
  Simplest contract-honoring change: `_on_brain_token` accumulates and speaks only
  after the stream contains a `</think` or a paragraph break (blank line) — the two
  observable CoT terminators. If none appears by stream end, the final-answer path
  (M2) handles it.
- **Contract:** `_stream_spoke` may only become True when the buffered text contains
  a CoT terminator (blank line or `</think`); the sentence spoken must come from text
  AFTER that terminator.
- **Proof:** fake streaming-client test: feed CoT-then-answer deltas; assert the
  spoken sentence is from the answer part, never contains "Okay, the user" style CoT.
- **Also:** final reply speak path uses `final_answer(...)` (M2) instead of raw
  `strip_thinking(...)`.

### M4 — `dexiwa/decision.py` (RC3): chitchat fast-lane

- **Promise:** greetings/chitchat ("hello", "hi dex", "how are you", "thanks") are
  answered by the SMALL decision model directly (route `"chitchat"`), never waking
  the big brain. Anything tool-like, content-creating, or long still escalates.
- **Contract:**
  - New deterministic gate `_is_chitchat(text)`: regex whitelist (hi/hello/hey/yo +
    optional name, how are you, good morning/night, thanks/thank you, bye, meow);
    word count ≤ 6; no question mark requiring knowledge (no "what/why/how does");
    no veto from `_creation_veto`.
  - `decide()` on chitchat: one `client.chat(decision_model, CHITCHAT_PROMPT, think=False)`
    call → returns `{"route": "chitchat", "reply": <str>}`; reply passes through
    `final_answer`; empty/failed → escalate (safe default, never crash).
  - Non-chitchat behavior IDENTICAL to before (frame condition: all existing
    decision tests must still pass unchanged — 208 baseline).
- **Proof:** fake-client tests: "hello" → route chitchat, brain NOT called;
  "open firefox" → act as before; "write me a poem" → escalate as before;
  chitchat client failure → escalate.

### M5 — `dexiwa/agent.py` (RC3 wiring): handle route "chitchat"

- **Promise:** `handle()` speaks the chitchat reply immediately, logs latency route
  `"chitchat"`, never enters the brain loop.
- **Contract:** in `handle`, after `router.decide`, a `route == "chitchat"` branch
  that speaks `d["reply"]` and returns `{"route": "chitchat", ...}`.
- **Proof:** agent test with fake router/client: "hello" → spoken reply, zero
  `stream_chat` (brain) calls.

## Verdict procedure (Phase 4/5)

1. Full suite fresh: `QT_QPA_PLATFORM=offscreen LD_LIBRARY_PATH=... python -m pytest -q`
   → exit 0 required (208 old + ~20 new).
2. Mutation checks (each must turn the suite red, then restore green):
   - M1: revert drawText to 2-arg.
   - M2: make `final_answer` return input unchanged.
   - M3: remove the terminator gate in `_on_brain_token`.
   - M4: make `_is_chitchat` always False (old behavior).
3. Push to `marshal0004/DEXIWA` main; user pulls and tests on the real machine.

## Claim ledger (to be filled from fresh runs before reporting)

| ID | Claim | Evidence | Status |
|----|-------|----------|--------|
| C1 | bubble paint never raises | new Qt test green | TBD |
| C2 | CoT never spoken (live or final) | M2+M3 tests green | TBD |
| C3 | "hello" never wakes the brain | M4+M5 tests green | TBD |
| C4 | all 208 existing tests still pass | full suite exit 0 | TBD |
| C5 | mutations caught | mutation log | TBD |
| C6 | real-machine latency fixed | user's local run (OPEN here) | OPEN |
