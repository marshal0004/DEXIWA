#!/usr/bin/env bash
# DEXIWA setup: system tools + python deps + optional model pulls.
set -u

echo "== DEXIWA setup =="

need_root() { [ "$(id -u)" -eq 0 ]; }

# --- system packages (best-effort per distro) ---
if command -v apt-get >/dev/null; then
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
elif command -v pacman >/dev/null; then
  echo "pacman detected."
  if need_root; then
    pacman -S --noconfirm wmctrl scrot xdotool xclip piper pulseaudio-utils
  else
    sudo pacman -S --noconfirm wmctrl scrot xdotool xclip piper pulseaudio-utils
  fi
else
  echo "[warn] unknown package manager; install manually: wmctrl scrot xdotool xclip piper"
fi

# --- Wayland extras (ydotool lives outside most default repos) ---
if [ -n "${WAYLAND_DISPLAY:-}" ] && ! command -v ydotool >/dev/null; then
  echo "[warn] Wayland session but no ydotool: build from github.com/ReimuNotMoe/ydotool"
  echo "       then: sudo systemctl enable --now ydotool"
fi

# --- python deps ---
echo "== python dependencies =="
pip install --quiet faster-whisper piper-tts PyQt6 pillow pytest ||
  pip3 install --user --quiet faster-whisper piper-tts PyQt6 pillow pytest

# --- models ---
echo "== models =="
if command -v ollama >/dev/null; then
  ollama pull qwen3.5:4b &
  ollama pull moondream &
  wait
else
  echo "[action] install ollama from https://ollama.com, then:"
  echo "          ollama pull qwen3.5:4b && ollama pull moondream"
fi

echo "== done. verify with: python -m dexiwa.main --check =="
