# DEXIWA — Dexter's body, Jiwa's hands

A local-only desktop voice assistant: **the real Dexter cat** on your Linux
desktop, with a Jiwa-style agent loop for full computer control. No cloud,
no API keys, no streaming — everything runs on your machine.

```
     qwen3.5:2b  (planner brain AND eyes, Ollama)   UI-TARS-2B (VLA pixel hand,
     http://127.0.0.1:8080 — llama-server, click by screenshot)
          ↑↓  tool calls
   agent loop  ↔  20 tools (apps, mouse, keys, windows, files, shell, volume, vision)
          ↑                          ↑
   sherpa-onnx whisper-base (ears)  same qwen3.5:2b (eyes: screenshot → text)
          ↑                          ↑
        mic (silero VAD)        mss/scrot screenshot
          ↓
        piper (mouth) → Dexter lip-syncs his real sprites
```

## What's inside

| Module | File | What it does |
|---|---|---|
| Body | `dexiwa/cat.py` | Real Dexter sprites (25 webp clips, 39 animations parsed from the original bundle), frameless always-on-top overlay, drag-to-move, speech bubble, tray icon |
| Brain | `dexiwa/agent.py` | Think→act→speak loop, tool-call round trips, memory injection, guardrails |
| Hands | `dexiwa/tools/` | 20 Linux desktop tools with JSON schemas + safety guardrail + confirmation |
| Eyes | `dexiwa/perception/vision.py` | Screenshot → qwen3.5:2b (same weights as the brain: no VRAM swap), returns TEXT only; deixis grounding for find-and-click |
| Ears | `dexiwa/voice/` | silero VAD + sherpa-onnx whisper-base STT (CPU-only), live partials into the island |
| Mouth | `dexiwa/speech.py` | piper TTS (voice auto-downloaded, SHA-256 pinned) + markdown stripping |
| Memory | `dexiwa/memory.py` | Keyword long-term memory (`remember ...` in chat) |
| Ollama | `dexiwa/ollama_client.py` | Minimal client, shapes verified against official docs |

## Setup (your machine)

```bash
./setup.sh          # installs system tools + pip deps + suggests ollama pulls
python -m dexiwa.main --check   # all green = ready
bash verify.sh             # full chain: curl + unit + live E2E
```

**How to actually test it — voice, typing, clicking, scrolling, full
computer control, step by step with the exact phrases: read
[TESTING.md](TESTING.md).**

The status island (v15, the pill at the top of the screen) is the live
test instrument: amber LISTENING with a dancing wave and VU meter,
periwinkle THINKING with pulsing dots, green ON IT with a progress arc,
purple SAYING with equalizer bars — and a **CONFIRM bar with YES/NO
chips** for dangerous actions (answered by click, voice or terminal,
auto-No at a 30 s drain).

### The brain — cloud (v10, 0 GB) or local (v9)

Export ONE or more free API keys and the cat's planner+vision move to the
cloud with automatic failover (Groq -> Google AI Studio -> OpenRouter ->
GLM -> MiniMax -> local Ollama as the offline last resort):

```bash
export GROQ_API_KEY="..."     # console.groq.com — llama-3.3-70b-versatile
export GOOGLE_API_KEY="..."   # aistudio.google.com — gemini-2.0-flash (sees images: the EYES)
```

No keys set = the local v9 behavior (qwen3.5:2b on Ollama):

```bash
ollama pull qwen3.5:2b     # brain + eyes + router in ONE model (local mode)
```

Cloud mode needs ZERO brain disk — you can `ollama rm` the local models
and keep the ~3 GB. Per-provider model overrides: `GROQ_MODEL`,
`GOOGLE_MODEL`, `OPENROUTER_MODEL`, `GLM_MODEL`, `MINIMAX_MODEL` (+
`*_VISION_MODEL`); any OpenAI-compatible endpoint via `DEXIWA_CLOUD_URL`+
`DEXIWA_CLOUD_KEY`+`DEXIWA_CLOUD_MODEL`; priority order via the
`brain_providers` config field (e.g. "groq,google,local"). Keys live in
env vars only, never in config.json.

### The VLA hands (v12.4 — UI-TARS-2B via llama-server)

The cat's pixel-accurate pointer control: serve UI-TARS-2B (GGUF +
mmproj) with llama-server on :8080 — the `uitars_click` tool
screenshot-grounds the target and clicks the pixel through the portal.
Start it BEFORE dexiwa, with the llama.cpp #16842 law honored:

```bash
llama-server -m UI-TARS-2B-Q4_K_M.gguf --mmproj mmproj.gguf \
    --port 8080 --image-min-tokens 1024 --image-max-tokens 1536
```

verify.sh 6d self-tests it with two targets at known positions **and a
browser mockup (an address bar at the top + a big centered search box —
the exact 2027-01-02 live trap)**, requiring <= 60 px accuracy on all
four (a `clipped` verdict means the frames got resized — restart with
the flags above). Without llama-server the hands lane reports the island
down honestly (the element hands + portal keys still work for the rest).

(The v9 Dexter-1-0.8B worker — DeskDive `engine/dexter` on
ws://127.0.0.1:8765/ws — still works via `dexter_url` if you host it;
the UI-TARS island replaced it as the default: 4 GB VRAM, one binary,
no 11.5 GB venv.)

**Disk reality (measured):** the worker venv needs ~7 GB (torch 2.10 CUDA
stack) + 4.4 GB model = ~11.5 GB steady. If you don't have that:

1. run cloud brain + portal/ydotool hands only (0 GB — covers open apps /
sites / search / typing / volume / vision-click);
2. host the worker's venv+model on a USB drive (GPU still works — it loads
   into VRAM at start, startup is just slower);
3. ask Steelman Labs (steelmanlabs.com — join the waitlist / contact) for
   the hosted Dexter API: then `dexter_url` = the `wss://...` endpoint they
give you + `DEXTER_API_KEY` in the env, and `dexter_key` carries the
Bearer auth (v10) — zero local GPU/disk for the hands.

Without Dexter, bash+ydotool cover most desktop-pet tasks; only precise
in-app clicking/dragging needs the VLA.

### The element hands (v11 — no model, no GPU, no guessing)

The JARVIS element-not-coordinate law, transplanted: **a click lands on an
ELEMENT, not on a coordinate a model made up.** The OS accessibility tree
(AT-SPI) knows the exact rectangle of every named control; DEXIWA reads it
and drives the same portal/ydotool/XTEST actuator to the center of that
rectangle. The brain gets three new tools:

- `read_elements` — the active window's controls, `#id role 'name'` lines;
- `click_element(name, role?, nth?)` — click by exact name (refuses
  disabled / hidden controls honestly);
- `type_into_element(name, text, submit?)` — click the field, then type
  (refuses OS-marked secret fields unconditionally — passwords are never
  typed, by design).

Enable (one-time, on the live box):

```bash
sudo pacman -S at-spi2-core python3-gi
gsettings set org.gnome.desktop.interface toolkit-accessibility true
# then RESTART the apps you want the cat to see (Firefox publishes its
# tree on next launch); verify.sh section 2c checks the bus
```

Background input (v9, restated because it matters): on GNOME the hands go
through xdg-desktop-portal RemoteDesktop — the cat types and clicks while
you keep using the PC, your cursor is never hijacked, and the one-time
consent is persisted as a restore token at
`~/.local/share/dexiwa/portal_restore_token`.

### The ears + the self-echo guard (v11)

- STT hygiene: Silero VAD threshold 0.5→**0.42** (quiet onsets were
  clipped, the first word then hallucinated), min-silence 0.1→**0.3**
  (mid-word cuts), **0.2 s silence padded** into every decode (clipped
  onsets hallucinate), and a **hallucination guard** that drops whisper's
  phantom short-burst transcripts ("Thank you." on a noise blip). All
  knobs in `config.json`: `stt_vad_threshold`, `stt_min_silence`,
  `stt_min_speech`, `stt_pad_silence`, `stt_hallucination_guard`.
- The self-echo guard (JARVIS core/echo.py doctrine, text domain): the cat
  knows what it just said; a mic transcript that is the same folded words
  inside 8 s is echo and is dropped (exact repetition always, containment
  ≥0.8 fragments too). A transcript that adds 2+ new words always passes —
  "now close firefox please boss" right after "firefox is open" is a user
  turn, never echo. `echo_guard: true` in config; the convo log shows the
  drops.

### The island (v11 — glass edition)

The top-bar pill is now dynamic: a gradient glass pill, a lane-colored
pulse chip (amber listening / periwinkle thinking / green acting / purple
speaking), a live 5-bar VU meter that dances with your voice while you
talk, and fade in/out instead of popping. Pure logic in
`dexiwa/island.py` (`lane_accent`, `note_level`), rendering in `cat.py`.

## The fast layer (v0.2)

Three tiers so the cat feels instant on a 4GB card. Set
`decision_model` in your config (e.g. a Laya/Kev-class 0.4-0.8B Ollama
model) to enable the middle tier; it is off until then.

```
user text ─► 1. instant grammar  ─ (~1ms, zero model calls)
                "scroll down", "open firefox", "next tab", "volume 30" ...
             2. decision model   ─ (small, ~0.4-0.8B; act if confident)
                high confidence ─► act directly
                low confidence  ─► escalate to the big brain (3.)
             3. big brain loop   ─ (qwen3.5:2b, full tool reasoning)
```

- **2-slot rule**: at most TWO models resident — decision+llm,
  decision+vision, or llm+vision. The slot manager unloads the third
  (Ollama `keep_alive:0`, docs-verified) so your 4GB VRAM never thrashes.
- **Safety is lane-independent**: fast-path actions still go through the
  same Registry guardrail; dangerous tools (`run_command`, `write_file`,
  `close_window`) can never be fast-pathed — they always escalate.
- **Latency clocks**: every request appends one JSONL line to
  `~/.local/share/dexiwa/latency.jsonl` (wake/routed/model_first/acted/
  spoken) so you can see exactly which tier eats the time.
- Config: `decision_model`, `decision_threshold` (default 0.75),
  `fast_path` (default on; grammar alone is safe with no decision model).

### Wayland users
The cat's eyes and hands on Wayland (v6): `sudo pacman -S grim ydotool`, then
`sudo systemctl enable --now ydotool` (Arch system unit) — the daemon behind ydotool's uinput
device. Without grim the cat is blind (mss sees only XWayland → black frame);
without the daemon, typing into native Wayland apps (Firefox & co.) does
nothing, because XTEST reaches XWayland windows only. X11 works out of the
box with xdotool/wmctrl/scrot.

## Run

```bash
python3 -m dexiwa                # Dexter on screen; mic on (terminal input if mic dead)
python3 -m dexiwa.main           # same thing — the explicit-module form also works
python -m dexiwa.main --headless # pure terminal chat
python -m dexiwa.main --check    # environment self-test
python -m dexiwa.main --no-mic   # GUI cat, but type to him in the terminal
```

Mic needs `pip install sounddevice` plus PipeWire/PulseAudio. When the mic
is on you will see `[mic] listening — just talk to the cat`; end a request
with a short pause (~0.6s of silence) and Dexter will think, act, and speak.

### The hands lane (v24) — now self-masked and self-submitting (v25)

Pure ground-control requests run with **zero model calls on the critical
path** — no cloud, no 2B, no AT-SPI tree:

```text
you> now click on the searchbar and type youtube.com
[hands] click the searchbar ... [hands] type youtube.com ... press enter ...
clicked the searchbar, typed youtube.com and pressed enter to run it, meow!
```

Every segment must be a hands verb (`click ... / type ... / press ...
/ scroll up|down / open ...`). Click goes through the UI-TARS VLA hand
(eyes+hand on llama-server, started by the preflight); the rest go through
the portal keys. Anything else ("... and search for X") escalates to the
brain loop as before; a failing hands step hands the remainder to the
brain with the completed steps named. Browsers whose AT-SPI tree is empty
(started before the a11y flip) are exactly the case the VLA hand covers.

**v25 — why your clicks landed nowhere (the 2027-01-02 live root cause):**
the VLA grounded frames that contained DEXIWA's own always-on-top cat and
island — on a quiet desktop the only "searchbar-looking" interactive thing
can be the cat's own face, and both live answers landed in the cat's band
while the same pipeline is 11 px-accurate on a clean frame (verify 6d). The
whole hands sequence now runs **self-masked**: the cat and island windows
hide (through the UI thread) while the VLA looks, clicks, types and
settles, then reappear — jiwa hides its own always-on-top bar the same way
when it would interfere. Two more reference-repo laws landed with it:

- typing into a search/address bar **submits** — the press-enter step is
  appended deterministically (jiwa's newline law: text that just sits in
  the box looks broken even when the click and typing were perfect);
- the settle clock for hands steps is short (0.8 s quiet, 2.5 s bound) —
  the cat's own 40 ms animation used to keep the churn probe busy for the
  full 8 s bound on every verb (16 s of the 19.6 s live turn was settle,
  not acting).

**v25 — the model law:** qwen3.5 is the planner and NEVER sees an image by
default (`"local_vision": true` in `config.json` restores the old local
eyes fallback for fully-offline setups). Image ACTION rides UI-TARS
(`uitars_click`, and `look_and_click` too when the island is live); image
ANALYSIS (what's on my screen) rides the cloud vision line
(gemini → cloudflare).

**v26 — the official prompt, the evidence, the recheck.** Three laws that
close the 2027-01-02 "still zero result" loop:

- **THE OFFICIAL PROMPT** — the v12.4 grounding prompt spelled the action
  space `click(point='<point>x1 y1</point>')`: that is the **Qwen2.5-VL**
  format, NOT what UI-TARS-2B was SFT-trained on. v26 sends the
  **official template verbatim** (OSWorld `mm_agents/prompts.py`
  `UITARS_USR_PROMPT_NOTHOUGHT` — the harness bytedance/UI-TARS itself
  points at), with the trained spelling
  `click(start_box='<|box_start|>(x1,y1)<|box_end|>')` and the full action
  space; `max_tokens` 18 → 48 so a legitimate official action is never
  truncated. Parsing still cascades over every spelling (box tags, bare,
  >1000-pixel).
- **THE EVIDENCE LAW** — every grounding ask writes the EXACT fitted frame
  it sent + the model's raw reply under `~/.cache/dexiwa/ground/`
  (`<time>-<target>.png` + `.txt`). A bad click is now SEEN after the fact,
  not re-guessed — paste the two files and the diagnosis is mechanical.
  `"uitars_evidence": false` in config turns it off.
- **THE RECHECK LAW** (jiwa "Recheck after each change of window, page or
  focus") — the hands sequence captures a probe frame before and after;
  if the screen did not visibly change, the cat SAYS so ("clicked the
  searchbar … — but the screen did not change, boss: the click may have
  missed") instead of meowing success over a zero result. Every
  `uitars_click` result carries `recheck: changed|no-change|unknown` and
  the evidence path. `DEXIWA_RECHECK=off` is the kill switch.

And the eyes law finished: image ANALYSIS (`look_at_screen`) now rides the
UI-TARS island too — a down llama-server is an honest one-line error, and
the qwen planner NEVER receives a pixel. verify.sh section 6 retired the
old qwen-vision check and now proves the eyes through the island (6d
simultaneously gained the browser-mockup scene: an address bar at the top
and a big search box in the middle — the exact live trap — both must be
landed; v27 grades them as RECTANGLE CONTAINMENT, not 60-px-from-center:
the 2027-01-02 "err=161px" verdict was a point INSIDE the bar).

**v27 — the finder cascade, the action ledger, the latency law.** The
2027-01-03 live report: "click some video with name it play random one /
play 4th one on a column it play 2nd one / dexiwa dont have any memmory
as it dont kwow its last action what it open". Root causes researched
across the reference repos (localdive, NOCA, browser-use, DeskDive, cua,
OpenManus, OSWorld, bytedance/UI-TARS — all cloned under analysis) and
fixed with their exact code:

- **THE FINDER CASCADE** (`dexiwa/platform/targets.py` +
  `element_finder.py`, donor: localdive `agent/targets.py:188-215`
  `_ORDINALS` + `agent/finder.py:423-441` row-major geometric indexing,
  Apache-2.0): `uitars_click` first parses the target's own words —
  "4th", "right column", "1st row", "name as Maan Panu" — and resolves it
  deterministically against the ACTIVE window's AT-SPI element list
  (token/fuzzy name match, region filter, row clustering, row-major
  ordinal). Click then rides the existing a11y lane (DoAction first,
  coordinates after). Only when the tree cannot answer does the VLA see
  the screen. The brain's tool schema is unchanged — the result gains
  `"via": "element"` + a `how` line naming the exact element. Firefox
  must publish its tree: start it AFTER the cat (or restart it once) —
  the preflight prints exactly that. `"element_lane": false` in config
  restores the pure-VLA click.
- **THE ACTION LEDGER** (`dexiwa/action_memory.py`, donors: localdive
  `history.py:48-80` "a record, not instructions" + NOCA `ledger.py`):
  every tool dispatch lands one line in `~/.local/share/dexiwa/actions
  .jsonl`, and every brain round's system prompt carries a bounded recap
  ("14:32 opened firefox", "14:35 web_search 'kalyani song' →
  youtube.com/results?...", "current state: apps you opened: firefox").
  "play that song you opened just" now answers from memory instead of
  three cloud rounds of re-derivation. `"memory_ledger": false` turns it
  off.
- **THE LATENCY LAW** (the 28-40 s llm turns): a round that already
  carries tool results plans on the LOCAL qwen3.5 (1-3 s); the cloud
  chain answers the final user-facing text (browser-use's "every call is
  a full model turn" + NOCA's plan-once). Plus the google 400 repair —
  tool calls the caller never answered get synthesized responses so the
  next replay is never rejected (the live "Please ensure that function
  call turn comes immediately after a user turn" poisoning, 60 s
  cooldowns), and the hands settle bound 2.5 s → 1.6 s (autoplay makes
  'busy' carry no information there; the recheck probe already proves
  the effect). `"brain_local_tool_rounds": false` restores the old
  routing.

### Hotkeys & always-active

The cat is **always active** while running: mic always listening (VAD cuts
your sentences), no wake word needed yet. Two hotkey paths:

- **Mic mute hotkey** — bind any key in your compositor/DE settings to
  `scripts/dexiwa-mic-toggle.sh` (GNOME: Settings → Keyboard → Custom
  Shortcuts; Hyprland/sway: a `bind`/`bindsym` line — examples inside the
  script). The cat mutes/unmutes instantly and confirms by voice.
- **Right-click the cat** — Mute mic / Hide / Show / Quit menu.

### Autostart on login

Copy `scripts/dexiwa-autostart.desktop` to `~/.config/autostart/` after
editing its `Exec`/`Path` lines to your real DEXIWA folder. On Wayland,
mouse/keyboard control additionally needs `ydotoold` running
(TROUBLESHOOTING.md §7b).

Talk to him in the terminal or by mic. Say things like:
- "open firefox and search for cat toys"
- "what's on my screen?"  (the same qwen3.5:2b looks — no model swap)
- "set volume to 30"
- "remember that I hate VSCode"
- "read the error dialog and tell me what it says"

Dexter asks out loud before anything destructive (`run_command`, file writes,
closing windows): the guardrail also hard-blocks `rm -rf`, `sudo`, pipe-to-shell
and friends even if the model tries.

## Safety model

1. **Schema validation** — bad arguments never reach the system.
2. **Guardrail regex** — destructive commands are blocked mechanically, no
   prompt injection can bypass it.
3. **Human confirmation** — dangerous tools print a yes/no question.
4. **Sandbox** — file tools stay under `$HOME`; vision results are text-only
   so screenshots never bloat the chat context.

## Tests

```bash
pip install pytest
python -m pytest tests/ -q    # 316 tests, all headless-safe
python3 scripts/mutation_gate.py   # mutation gate: 5/5 must be caught
python3 tests/e2e_live.py         # LIVE E2E: real models, real audio, real GUI
```

Live verification against a real cloud model (z.ai stand-in for Ollama):
see `harness/EVIDENCE.md` for the full routing-chain proof and the honest
model-substitution disclosure. Something broken locally? `TROUBLESHOOTING.md`
maps every symptom to a fix and tells me exactly what evidence to send.

## Asset provenance

Cat sprites + wakeword/VAD models were extracted from the user's own
[marshal0004/dexter-code](https://github.com/marshal0004/dexter-code) repo
(dist snapshot). Keep this repo **private** — those assets belong to the
original Dexter project.

## Hardware expectations (i5 / 16GB / 4GB VRAM)

- Voice reply: ~3-8s local (qwen3.5:2b); ~1-3s cloud mode (70B-class API)
- Vision look-and-report: local = one qwen3.5:2b call (seconds); cloud =
  one gemini-2.0-flash call (~1-3s, free tier)
- STT: whisper-base decodes a short command in well under a second on CPU
- First-try click precision: ~80-90% on simple screens (verify-retry loop
  improves this)
- UI-TARS VLA steps: expect ~0.5-1 s/frame on the RTX 2050 (4 GB VRAM,
  Q4 quant) — click/scroll tasks work; the element hands stay faster when
  a named control exists
