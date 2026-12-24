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
| `ollama` | the brain server (qwen3.5:4b + moondream) |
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
ollama pull qwen3.5:4b     # brain (~2.5GB)
ollama pull moondream       # eyes (~1.7GB)
```

**Optional fast layer (v0.2):** pull a small decision model (Laya/Kev
class, 0.4–0.8B) and set `"decision_model": "<tag>"` in
`~/.local/share/dexiwa/config.json`. Common commands ("scroll down",
"open firefox", "volume 30", …) then run instantly with no model at all
(grammar tier), and short unambiguous requests skip the 4B brain. Without
a decision model, DEXIWA uses the instant grammar + big brain only —
everything still works, just slower for non-grammar requests.

First reply after boot takes longer (model loads into VRAM). With 4GB VRAM
the brain and eyes time-share the GPU — DEXIWA swaps them automatically.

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
python -m pytest tests/ -q     # 93 tests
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

## 9. Config

`~/.local/share/dexiwa/config.json` (created on first run):

```json
{
  "brain_model": "qwen3.5:4b",
  "vision_model": "moondream",
  "tts_voice": "en_US-lessac-medium",
  "think_for_actions": true,
  "confirm_destructive": true
}
```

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
