#!/bin/sh
# DEXIWA mic hotkey — bind any key to this script (Wayland-safe).
#
# Apps cannot grab global keys on Wayland; instead your compositor runs
# this script, which flips DEXIWA's microphone with SIGUSR1.
#
# Example bindings:
#   GNOME:  Settings -> Keyboard -> Custom Shortcuts -> "DEXIWA mic"
#           Command: /path/to/DEXIWA/scripts/dexiwa-mic-toggle.sh
#   KDE:    System Settings -> Shortcuts -> Custom -> same command
#   Hyprland (hyprland.conf):
#           bind = SUPER, F10, exec, /path/to/DEXIWA/scripts/dexiwa-mic-toggle.sh
#   sway (config):
#           bindsym $mod+F10 exec /path/to/DEXIWA/scripts/dexiwa-mic-toggle.sh
#
# The cat confirms by voice: "mic muted" / "listening again".

if pkill -USR1 -f "dexiwa.main"; then
    echo "dexiwa: mic toggled"
else
    echo "dexiwa is not running (no 'dexiwa.main' process found)" >&2
    exit 1
fi
