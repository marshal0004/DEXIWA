# Why DEXIWA doesn't feel like jiwa — root cause analysis

Deep comparison, 2026-12-24: AryaBandhu/jiwa (v0.9.3, Electron) vs this
repo (v0.2, Python), both read at source level.

## The premise is wrong first

**jiwa has no local LLM.** Its brain is a cloud API you pick in the UI
(Gemini / OpenAI / OpenRouter / AI-ML API). Cloud models generate at
50-200+ tok/s on datacenter GPUs and jiwa **streams** them
(`app/chat-stream.js`). Its local pieces are only the wake word, an
offline command grammar, and an optional Vosk worker for early
recognition.

So "jiwa works great with an LLM" is true — but the LLM is a cloud
model with instant first token, not a 0.8B/4B pair on a laptop CPU.
DEXIWA's stack is a different, harder project: everything local. That
said, DEXIWA's own pipeline still has fixable self-inflicted delays.
Below, ranked by impact.

## Root causes, ranked (all verified in this repo's code)

### 1. Every model call is non-streaming — `ollama_client.py:83`

`"stream": False` on every chat call. The user hears NOTHING until the
model finishes the entire reply. A 50-token reply at 25 tok/s = 2s of
dead silence even when everything works perfectly. jiwa's floating bar
shows tokens as they arrive; DEXIWA shows nothing, then a whole
sentence at once. This alone is most of the "it feels dead" gap.

### 2. The tool loop is serial, one call per full generation — `agent.py:167-196`

`prompts.py` literally instructs: "One tool call per reply; wait for
the result before the next." So a 2-step task = 2+ COMPLETE model
generations, each non-streamed, each re-processing the whole prompt.
At 25 tok/s each round costs seconds before a single action happens.
(Freefall's planner streams one command per line and executes line 1
while line 2 is still being written.)

### 3. The prompt is huge and re-processed every round

Every brain call sends: system prompt + tool schemas (all tools, full
JSON schemas) + up to 12 history turns + tool results capped at 2000
chars each. On CPU, prompt evaluation of a 1500+ token prompt on a 4B
model takes seconds — and it happens again on EVERY tool round.
Generation at 25 tok/s is not the bottleneck; prompt re-eval is the
hidden tax. Also `keep_alive: "5m"` (recently fixed from 30m) still
means a cold model reload (~seconds, GBs from disk/RAM) whenever the
brain lane hasn't been used for 5 minutes.

### 4. The whole pipeline is serial and blocking

user speaks -> VAD hangover waits for fixed silence (VAD_HANGOVER_MS)
-> faster-whisper transcribes the whole segment (CPU, seconds) ->
router 0.8B loads + generates JSON -> brain loads + generates -> piper
synthesizes -> audio plays via `Popen().wait()` (main.py:76 — the loop
BLOCKS until playback finishes). Nothing overlaps: jiwa runs a Vosk
worker in parallel with the cloud stream and starts speaking partial
results immediately.

### 5. TTS plays full audio before the next turn can start

`speak()` in `main.py` waits on the audio player. While DEXIWA is
meowing, it cannot listen or process. Perceived responsiveness of a
voice assistant is dominated by overlap, not by any single stage.

## What is NOT the problem

- The 0.8B router concept (grammar -> router -> brain is sound; jiwa
  and Freefall do the same split).
- The 4B brain's raw speed. 25 tok/s is genuinely enough for short
  spoken replies IF the reply is streamed and prompts are kept small.
- The models themselves being "wrong" (Kev vs Qwen — separate issue,
  see SETUP.md; switching routers won't fix any of the five above).

## Fix plan — STATUS (2026-12-24, second pass)

1. **[FIXED] Stream the brain.** `OllamaClient.stream_chat()` parses
   Ollama's NDJSON; the agent speaks the FIRST complete sentence while
   generation is still running, then only the remainder at the end
   (no repeat). If no `stream_request` is injected, it transparently
   falls back to the non-streaming `request` (old fakes/backends work).
2. **[FIXED] Allow batched tool calls.** The "one tool call per reply"
   rule is gone from `prompts.py`; the prompt now says to batch all
   independent tools into one reply, and the dispatch loop (which
   already iterated `tool_calls`) executes them all in that round.
   One generation for N actions instead of N generations. The old rule
   is contract-pinned away (`TestPromptContracts`).
3. **[FIXED] Shrink the prompt.** Tool results capped at 400 chars
   (was 2000), history window 6 turns (was 12). Prompt re-eval on CPU
   was the hidden tax; both are contract-tested.
4. **[FIXED] Non-blocking playback.** `speak_pipeline(cfg, blocking=False)`
   fires audio on a daemon thread: the loop keeps hearing while the cat
   meows (root cause 5). Terminal fallback unchanged.
5. **[FIXED] Router stays warm.** New `decision_keep_alive: "30m"`
   (the 0.8B is tiny — cold-reloading it per query wasted seconds);
   the 4B brain keeps `brain_keep_alive: "5m"` (it is the RAM hog).
6. **[OPEN] Esc / double-space kill switch + speak-interrupt.** Not
   built yet; the SIGUSR1 mic-mute hotkey pattern exists to copy.

Mutations M1 (early speech removed), M2 (one-tool rule restored),
M3 (truncation back to 2000) all caught by the suite; 190 passed.

## Fix plan (in order of payoff per effort) — original, kept for the record

1. **Stream the brain** (`stream: True`, parse the NDJSON): print/
   caption tokens as they arrive; speak the first sentence as soon as
   it is complete, while the rest is still generating. Biggest single
   perceived win. Requires an OllamaClient.stream_chat().
2. **Overlap the stages**: transcribe while the user is still talking
   (already true); start TTS on first sentence during generation; do
   not block the loop on playback (fire-and-forget or a playback
   thread with a "stop speaking" hotkey, like jiwa's Esc).
3. **Shrink and reuse the prompt**: cap history at 4-6 turns, trim
   tool schemas to name+one-line description (register full schemas
   only for tools the router/brain shortlisted), cap tool results at
   200 chars for anything not the current round.
4. **Allow multiple tool calls per round**: drop the "one tool per
   reply" rule; dispatch all tool_calls in the reply (the dispatch
   loop already iterates them — the PROMPT is what prevents batching).
5. **Keep the router warm** (`keep_alive: "30m"` for the 0.8B only —
   it is small; the 5m cap should apply to the 4B brain, which is the
   RAM hog).
6. Optional: Esc/double-space kill switch + speak-interrupt (jiwa's
   most-copied UX feature; SIGUSR1 hotkey pattern already exists).

Rough expectation after 1+2+3: first audio in well under a second for
grammar hits (already true), 1-2s for router-lane acts, and for brain
replies the FIRST sentence starts speaking during generation instead
of after it — which is what makes jiwa "feel alive" despite DEXIWA
being 100% local.
