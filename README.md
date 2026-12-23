# DEXIWA — Dexter's body, Jiwa's hands

A local-only desktop voice assistant: **the real Dexter cat** on your Linux
desktop, with a Jiwa-style agent loop for full computer control. No cloud,
no API keys, no streaming — everything runs on your machine.

```
     qwen3.5:4b  (brain, Ollama)
          ↑↓  tool calls
   agent loop  ↔  20 tools (apps, mouse, keys, windows, files, shell, volume, vision)
          ↑                          ↑
   faster-whisper (ears)        moondream (eyes, VRAM-swapped)
          ↑                          ↑
        mic                    grim/scrot screenshot
          ↓
        piper (mouth) → Dexter lip-syncs his real sprites
```

## What's inside

| Module | File | What it does |
|---|---|---|
| Body | `dexiwa/cat.py` | Real Dexter sprites (25 webp clips, 39 animations parsed from the original bundle), frameless always-on-top overlay, drag-to-move, speech bubble, tray icon |
| Brain | `dexiwa/agent.py` | Think→act→speak loop, tool-call round trips, memory injection, guardrails |
| Hands | `dexiwa/tools/` | 20 Linux desktop tools with JSON schemas + safety guardrail + confirmation |
| Eyes | `dexiwa/perception/vision.py` | Screenshot → moondream with the 4GB-VRAM swap trick, returns TEXT only |
| Ears | `dexiwa/speech.py` | Energy VAD + faster-whisper STT |
| Mouth | `dexiwa/speech.py` | piper TTS with markdown stripping |
| Memory | `dexiwa/memory.py` | Keyword long-term memory (`remember ...` in chat) |
| Ollama | `dexiwa/ollama_client.py` | Minimal client, shapes verified against official docs |

## Setup (your machine)

```bash
./setup.sh          # installs system tools + pip deps + suggests ollama pulls
ollama pull qwen3.5:4b
ollama pull moondream
python -m dexiwa.main --check   # all green = ready
```

### Wayland users
`ydotool` needs its daemon: `sudo systemctl enable --now ydotool` (or run
`ydotoold`), because it drives a uinput virtual device. X11 works out of the
box with xdotool/wmctrl/scrot.

## Run

```bash
python -m dexiwa.main            # Dexter on screen + terminal prompts
python -m dexiwa.main --headless # pure terminal chat
python -m dexiwa.main --check    # environment self-test
python -m dexiwa.main --mic      # (optional, if sounddevice installed) mic loop
```

Talk to him in the terminal or by mic. Say things like:
- "open firefox and search for cat toys"
- "what's on my screen?"  (uses moondream; Dexter thinks ~10-30s on the swap)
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
python -m pytest tests/ -q    # 92 tests, all headless-safe
```

## Asset provenance

Cat sprites + wakeword/VAD models were extracted from the user's own
[marshal0004/dexter-code](https://github.com/marshal0004/dexter-code) repo
(dist snapshot). Keep this repo **private** — those assets belong to the
original Dexter project.

## Hardware expectations (i5 / 16GB / 4GB VRAM)

- Voice reply: ~3-8s with thinking off
- Vision look-and-report: +10-30s per look (VRAM swap)
- First-try click precision: ~80-90% on simple screens (verify-retry loop
  improves this)
