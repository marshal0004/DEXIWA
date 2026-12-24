# DEXIWA on Arch Linux — full setup guide

Everything below was verified against official sources in Dec 2026:
package names from `archlinux.org/packages`, ydotool daemon behavior from the
upstream README, piper commands from the piper1-gpl CLI docs. Your i5 / 16GB
RAM / 4GB VRAM machine is the target.

## 0. Clone

```bash
git clone https://github.com/marshal0004/DEXIWA.git
cd DEXIWA
```

## 1. System packages (all in the official `extra` repo — no AUR needed)

```bash
sudo pacman -S --needed ollama piper ydotool wmctrl scrot xdotool xclip grim \
                      python-pyqt6 python-pillow
```

| Package | What it gives DEXIWA |
|---|---|
| `ollama` | the brain server (qwen3:4b + moondream:latest) |
| `piper` | the mouth (TTS) |
| `ydotool` | mouse/keyboard injection — works on X11 **and** Wayland |
| `wmctrl` | window list/focus/close/move |
| `scrot` / `grim` | screenshots on X11 / Wayland |
| `xdotool` / `xclip` | X11 input + clipboard |
| `python-pyqt6` | the cat's overlay window |

## 2. Services

```bash
# brain
sudo systemctl enable --now ollama

# ydotool ships a systemd USER service for its ydotoold daemon
systemctl --user enable --now ydotool
```

`ydotoold` holds a persistent virtual input device (it needs `/dev/uinput`
access — the packaged user service handles this). Without the daemon,
ydotool commands fail with a socket error.

**Wayland note:** if typing comes out wrong, your compositor is applying a
non-US layout to the daemon's virtual keyboard (`ydotoold virtual device`).
Hyprland fix:

```
device:ydotoold-virtual-device {
    kb_layout = us
}
```

## 3. Python voice stack (pip — not in pacman repos)

```bash
pip install faster-whisper piper-tts sounddevice pytest
```

Or in a venv if you keep your system Python clean:

```bash
python -m venv ~/.venvs/dexiwa && source ~/.venvs/dexiwa/bin/activate
pip install faster-whisper piper-tts sounddevice pytest
```

## 4. Models

```bash
ollama pull qwen3.5:4b      # brain (~3.3GB)
ollama pull moondream:latest  # eyes (~1.7GB)
ollama pull qwen3.5:0.8b     # decision router (~1.2GB) — the fast layer
```

**Fast layer (v0.2).** Every request now goes through three tiers:

```
1. instant grammar   (~1ms, ZERO model calls — "scroll down", "open firefox",
                      "next tab", "volume 30", …)
2. decision model    (qwen3.5:0.8b — same family as your brain)
      ├─ confidence ≥ threshold (0.75) → act directly, instantly
      └─ confidence low          → escalate to the 4B brain loop
3. big brain loop    (qwen3:4b, full tool reasoning — unchanged v0.1 path)
```

To enable the decision tier, edit `~/.local/share/dexiwa/config.json`:

```json
{
  "brain_model": "qwen3:4b",
  "vision_model": "moondream:latest",
  "decision_model": "qwen3.5:0.8b",
  "decision_threshold": 0.75
}
```

Why `qwen3.5:0.8b`: it is the exact 0.8B you asked for, it matches the
brain's family (same prompt conventions, same tokenizer habits), and at
1.2GB it leaves room for the 2-slot rule (only two models resident at
once — the slot manager unloads the third automatically). Alternatives
verified in the A/B benchmark (`harness/ab_decision_models.py`):
`qwen3:0.6b` (523MB, 7/10 routing accuracy with the few-shot prompt) and
`qwen3:1.7b` (1.4GB — *more* conservative, not better; bigger ≠ better
router). If the 0.8B mis-routes on your machine, lower
`decision_threshold` to make it act more, or raise it to make it
escalate more — then check `~/.local/share/dexiwa/latency.jsonl` to see
which tier each request actually took.

**`qwen3.5:0.8b` is NOT `jaredpalmer/kev-0.8b`.** If you have seen
"Kev-0.8B" benchmarks (decision-v7 0.827/0.838 acc, transfer-v4
0.648/0.697 OOD): those belong to a different checkpoint — a rank-16
LoRA decision adapter on the frozen `Qwen/Qwen3.5-0.8B-Base` that
answers typed questions (noul/choice/score) with calibrated
probabilities in one forward pass instead of generating text.

The real Kev-0.8B **is** on Ollama now, but under its own name:
`ollama pull kev:0.8b-q8_0` (812MB, Q8_0, needs Ollama >= 0.40.4;
`ollama pull kev` alone gets the 9B default — wrong one for a laptop).
It does not speak `/api/chat` and has no think parameter — you call
`/v1/systemone` with a state + typed questions. So it is still not a
drop-in swap for the router lane: `decision.py` prompts a chat model
for JSON and parses text, while Kev scores options you supply. Wiring
Kev in means a new client method for `/v1/systemone` and rethinking
`decision_threshold` (Kev's "confidence" measures how concentrated the
options are, not how likely the answer is right). Until that lane
exists, the router stays `qwen3.5:0.8b` chat — same base family,
different checkpoint, different serving path.

Without a decision model (`"decision_model": ""`), DEXIWA uses the
instant grammar + big brain only — everything still works, just slower
for non-grammar requests.

First reply after boot takes longer (model loads into VRAM). With 4GB VRAM
the brain and eyes time-share the GPU — DEXIWA swaps them automatically
(`field_vision_swap: true`).

## 5. Piper voice

```bash
python3 -m piper_tts.download_voices en_US-lessac-medium
```

(List all voices with the same command and no argument. DEXIWA's default
voice name is `en_US-amy-medium` — change `tts_voice` in
`~/.local/share/dexiwa/config.json` to any voice you downloaded.)

## 6. Verify

```bash
python -m dexiwa.main --check
```

Expect all `[ok]` and `[info] session backend: x11` (or `wayland`).
Then run the test suite (headless-safe):

```bash
python -m pytest tests/ -q     # 152 tests
```

## 7. Run

```bash
python -m dexiwa.main            # Dexter appears bottom-left, terminal prompts
python -m dexiwa.main --headless # no GUI, pure terminal chat
```

Try:

- "open firefox"
- "what's on my screen?" — Dexter thinks 10–30s (VRAM swap to moondream)
- "set volume to 30"
- "remember that I hate VSCode" — stored in long-term memory
- "run df -h" — asks confirmation first (dangerous tool)
- "close firefox" — asks confirmation first

Drag Dexter around with the mouse — he does his drag-flail animation.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `[!!] Ollama NOT reachable` | `sudo systemctl start ollama` |
| ydotool: `Failed to connect to socket` | `systemctl --user start ydotool`; re-login if it dies |
| Clicks do nothing on Wayland | ydotoold isn't running (see §2) |
| Typed text is wrong characters | compositor layout on the virtual keyboard (§2 Wayland note) |
| No voice output | `pip install piper-tts` and §5; aplay/paplay/ffplay needed to play |
| First answer is slow | normal: model load into VRAM after idle |
| `qwen3.5:4b` not found | `ollama pull qwen3.5:4b` (exact tag matters) |
| `qwen3.5:0.8b` not found | `ollama pull qwen3.5:0.8b` — it exists in the Ollama library (1.2GB); check for typos, older Ollama versions may need an update: `sudo pacman -Syu ollama` |
| Decision model mis-routes (does the wrong tool) | raise `decision_threshold` (e.g. 0.85) so it escalates more; capture the request + `~/.local/share/dexiwa/latency.jsonl` line |
| Everything escalates, nothing is instant | check the tier in `latency.jsonl`; grammar tier needs exact phrases ("scroll down"), decision tier needs `decision_model` set and Ollama running |
| GPU out of memory loading a third model | the slot manager should prevent this — if you see it, file it with `ollama ps` output (which models are resident) |
| `[mic] transcription failed: libcublas.so.12` | ctranslate2 ≥4 wheels need CUDA-12 libs even with no GPU. DEXIWA now preloads them if present; install once: `pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12` (or pin `ctranslate2==3.24.0 faster-whisper==0.10.1`). After 3 straight failures the mic stops retrying and prints this fix — type to the cat in the terminal meanwhile |
| Cat won't move when dragged | fixed: on Wayland the window is moved by the compositor (`startSystemMove`); the old delta-drag was a protocol no-op. Drag it now and it walks (walk-left/walk-right clips) |
| Left-click does nothing | fixed: a plain click now pets the cat (reaction clip + a line in the bubble). Right-click still opens the menu |

## 9. Config

`~/.local/share/dexiwa/config.json` (created on first run):

```json
{
  "brain_model": "qwen3:4b",
  "vision_model": "moondream:latest",
  "decision_model": "qwen3.5:0.8b",
  "decision_threshold": 0.75,
  "tts_voice": "en_US-lessac-medium",
  "confirm_destructive": true,
  "brain_keep_alive": "5m"
}
```

Full fast-layer knobs: `fast_path` (grammar+router, default on),
`decision_model` ("" = tier disabled), `decision_threshold` (0.75),
`max_tool_rounds` (8), `max_history_turns` (6 — small prompts re-eval
faster on CPU), `brain_keep_alive` (4B brain RAM hold: `5m` default,
`1m` on RAM-tight laptops), `decision_keep_alive` (`30m` — the tiny
router stays warm so it never cold-reloads between queries).

Note: `think_for_actions` is deprecated and ignored — the brain always
runs with thinking disabled (`think: false`) for fast CPU replies.
The brain also STREAMS now: the first complete sentence is spoken
while generation is still running (see PERFORMANCE.md), and audio
playback no longer blocks the listening loop.

`OLLAMA_HOST` env var overrides the Ollama URL;
`DEXIWA_HOME` moves all data elsewhere.

## 10. Autostart (optional)

```bash
mkdir -p ~/.config/autostart
cat > ~/.config/autostart/dexiwa.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=DEXIWA
Exec=/bin/bash -lc 'cd ~/DEXIWA && python -m dexiwa.main'
X-GNOME-Autostart-enabled=true
EOF
```

(Adjust the path to where you cloned it. On Hyprland add
`exec-once = cd ~/DEXIWA && python -m dexiwa.main` to `hyprland.conf`.)
