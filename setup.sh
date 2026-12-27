#!/usr/bin/env bash
# DEXIWA setup: system tools + python deps + optional model pulls.
set -u

echo "== DEXIWA setup =="

need_root() { [ "$(id -u)" -eq 0 ]; }

# --- system packages (best-effort per distro) ---
if command -v pacman >/dev/null; then
  # Arch: all verified in the official 'extra' repo (probed 2026-12)
  PKGS="ollama piper ydotool wmctrl scrot xdotool xclip grim python-pyqt6 python-pillow"
  echo "pacman detected. Installing: $PKGS"
  if need_root; then
    pacman -S --needed --noconfirm $PKGS
  else
    sudo pacman -S --needed --noconfirm $PKGS
  fi
  # ydotool ships a systemd USER service for its ydotoold daemon
  systemctl --user enable --now ydotool 2>/dev/null \
    || echo "[warn] run: systemctl --user enable --now ydotool"
elif command -v apt-get >/dev/null; then
  PKGS="wmctrl scrot xdotool xclip pulseaudio-utils python3-pyqt6"
  echo "apt detected. Installing: $PKGS"
  if need_root; then
    apt-get update -qq && apt-get install -y -qq $PKGS
  else
    sudo apt-get update -qq && sudo apt-get install -y -qq $PKGS
  fi
elif command -v dnf >/dev/null; then
  echo "dnf detected."
  if need_root; then
    dnf install -y wmctrl scrot xdotool xclip piper pulseaudio-utils
  else
    sudo dnf install -y wmctrl scrot xdotool xclip piper pulseaudio-utils
  fi
else
  echo "[warn] unknown package manager; install manually: wmctrl scrot xdotool xclip piper"
fi

# --- Wayland extras ---
if [ -n "${WAYLAND_DISPLAY:-}" ] && ! command -v ydotool >/dev/null; then
  echo "[warn] Wayland session but no ydotool (Arch: pacman -S ydotool)"
fi

# --- python deps (voice stack via pip; GUI via pacman on Arch) ---
echo "== python dependencies =="
pip install --quiet faster-whisper piper-tts pytest ||
  pip3 install --user --quiet faster-whisper piper-tts pytest

# --- piper voice (verified: piper1-gpl download_voices) ---
echo "== piper voice =="
python3 -m piper_tts.download_voices en_US-lessac-medium 2>/dev/null ||
  echo "[action] voice download failed; run: python3 -m piper_tts.download_voices en_US-lessac-medium"

# --- models ---
echo "== models =="
if command -v ollama >/dev/null; then
  ollama pull qwen3.5:2b &
  ollama pull qwen3.5:0.8b &
  wait
else
  echo "[action] install ollama (Arch: pacman -S ollama; then systemctl enable --now ollama), then:"
  echo "          ollama pull qwen3.5:2b && ollama pull qwen3.5:0.8b"
fi

echo "== done. verify with: python -m dexiwa.main --check =="
