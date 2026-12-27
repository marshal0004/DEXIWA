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
ollama pull qwen3.5:2b     # the planner brain+eyes model
ollama pull qwen3.5:0.8b  # optional fast router
pip install -e '.[dexter]' # websockets+msgpack: the Dexter-1 v106 hands client
python -m dexiwa.main --check   # all green = ready
bash verify.sh             # full chain: curl + unit + live E2E
```

### The Dexter-1 hands (v9)

The cat's precise pointer control runs as a separate worker: clone
[DeskDive](https://github.com/lymvista/DeskDive), build the venv in
`engine/dexter`, then `python -m deskdive_dexter --model-dir <snapshot>
--device cuda:0` — it serves the v106 protocol at ws://127.0.0.1:8765/ws
(health: http://127.0.0.1:8765/healthz). qwen3.5:2b plans, Dexter-1-0.8B
drives the pointer. Without the worker the cat falls back to the
portal/ydotool hands.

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

- Voice reply: ~3-8s with thinking off
- Vision look-and-report: no VRAM swap anymore (one hybrid model), so a look
  costs one qwen3.5:2b call — seconds, not tens of seconds
- STT: whisper-base decodes a short command in well under a second on CPU
- First-try click precision: ~80-90% on simple screens (verify-retry loop
  improves this)
