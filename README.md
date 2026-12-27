# DEXIWA — Dexter's body, Jiwa's hands

A local-only desktop voice assistant: **the real Dexter cat** on your Linux
desktop, with a Jiwa-style agent loop for full computer control. No cloud,
no API keys, no streaming — everything runs on your machine.

```
     qwen3.5:2b  (planner brain AND eyes, Ollama)   Dexter-1-0.8B (VLA hands,
     ws://127.0.0.1:8765/ws — DeskDive engine/dexter worker)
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
pip install -e '.[dexter]' # websockets+msgpack: the Dexter-1 v106 hands client
python -m dexiwa.main --check   # all green = ready
bash verify.sh             # full chain: curl + unit + live E2E
```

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
ollama pull qwen3.5:2b     # the planner brain+eyes model (local mode)
ollama pull qwen3.5:0.8b  # optional fast router
```

Cloud mode needs ZERO brain disk — you can `ollama rm` the local models
and keep the ~3 GB. Per-provider model overrides: `GROQ_MODEL`,
`GOOGLE_MODEL`, `OPENROUTER_MODEL`, `GLM_MODEL`, `MINIMAX_MODEL` (+
`*_VISION_MODEL`); any OpenAI-compatible endpoint via `DEXIWA_CLOUD_URL`+
`DEXIWA_CLOUD_KEY`+`DEXIWA_CLOUD_MODEL`; priority order via the
`brain_providers` config field (e.g. "groq,google,local"). Keys live in
env vars only, never in config.json.

### The Dexter-1 hands (v9)

The cat's precise pointer control runs as a separate worker: clone
[DeskDive](https://github.com/lymvista/DeskDive), build the venv in
`engine/dexter`, then `python -m deskdive_dexter --model-dir <snapshot>
--device cuda:0` — it serves the v106 protocol at ws://127.0.0.1:8765/ws
(health: http://127.0.0.1:8765/healthz). qwen3.5:2b plans, Dexter-1-0.8B
drives the pointer. Without the worker the cat falls back to the
portal/ydotool hands.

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
python -m dexiwa.main            # Dexter on screen; mic on (terminal input if mic dead)
python -m dexiwa.main --headless # pure terminal chat
python -m dexiwa.main --check    # environment self-test
python -m dexiwa.main --no-mic   # GUI cat, but type to him in the terminal
```

Mic needs `pip install sounddevice` plus PipeWire/PulseAudio. When the mic
is on you will see `[mic] listening — just talk to the cat`; end a request
with a short pause (~0.6s of silence) and Dexter will think, act, and speak.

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
- Dexter-1 VLA steps: a 4090 does ~200 ms/frame; expect ~0.5-1 s/frame on
  the RTX 2050 — click/scroll tasks work, fast gesture sequences may
  drop frames
