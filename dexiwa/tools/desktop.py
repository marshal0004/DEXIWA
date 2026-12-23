"""Desktop-control tools (Jiwa hands, Linux edition).

Every tool runs commands ONLY through ctx.run(cmd_list) — never a shell
string, never subprocess directly — so tests inject a fake runner and the
real runner uses subprocess with shell=False.

Backend notes (probed from upstream docs, 2026-12):
- xdotool: X11 only (XTEST); ydotool: X11+Wayland via uinput (needs ydotoold).
- wmctrl: window list/activate/close/move-resize; MVARG format g,x,y,w,h.
- ydotool: mousemove --absolute -x -y; click 0xC0 left / 0xC1 right;
  type 'text'; key <code>:1/<code>:0 (codes from input-event-codes.h).

Contract (spec, checked by tests/test_desktop_tools.py):
- open_app(ctx, {"app": "firefox"}) resolves a .desktop file by
  case-insensitive name match and runs its Exec line; returns
  {"ok": True, "app": <resolved name>} or {"ok": False, "error": "app_not_found: <name>"}.
- click(ctx, {"x": int, "y": int}) moves the mouse then clicks left button;
  coordinates must be 0..100000 ints (schema-enforced).
- type_text / press_key / scroll / screenshot / list_windows / activate_window
  / close_window / move_window behave per their schemas; all return
  {"ok": True, ...fields} or {"ok": False, "error": str}.
- The mouse backend is chosen from ctx.backend: "wayland" -> ydotool,
  everything else -> xdotool (on a real machine "headless" is never used).
"""

from __future__ import annotations

import base64
import shlex
from pathlib import Path

from .registry import ToolContext

# ydotool button codes (verified in ydotool README): 0xC0 left, 0xC1 right.
YD_LEFT = "0xC0"
YD_RIGHT = "0xC1"
# xdotool button numbers: 1=left 3=right 4=wheel-up 5=wheel-down (X11 standard).
XD_LEFT = "1"
XD_RIGHT = "3"

APPS_DIR = Path("/usr/share/applications")

SCHEMA_POS = {
    "type": "integer",
    "minimum": 0,
    "maximum": 100000,
}


def _mouse_cmd(ctx: ToolContext, x: int, y: int) -> list[str]:
    if ctx.backend == "wayland":
        return ["ydotool", "mousemove", "--absolute", "-x", str(x), "-y", str(y)]
    return ["xdotool", "mousemove", str(x), str(y)]


def _click_cmd(ctx: ToolContext, button: str) -> list[str]:
    if ctx.backend == "wayland":
        return ["ydotool", "click", YD_LEFT if button == XD_LEFT else YD_RIGHT]
    return ["xdotool", "click", button]


def open_app(ctx: ToolContext, args: dict) -> dict:
    name = args["app"].strip().lower()
    if not name:
        return {"ok": False, "error": "invalid_args: empty app name"}
    best = None
    if APPS_DIR.is_dir():
        for f in APPS_DIR.glob("*.desktop"):
            if name in f.stem.lower().replace("_", " "):
                best = f
                break
            if name.replace(" ", "") == f.stem.lower().replace("_", ""):
                best = f
                break
    if best is None:
        return {"ok": False, "error": f"app_not_found: {args['app']}"}
    exec_line = ""
    for line in best.read_text(errors="replace").splitlines():
        if line.startswith("Exec="):
            exec_line = line[5:].strip()
            break
    if not exec_line:
        return {"ok": False, "error": f"app_not_found: no Exec line in {best.name}"}
    cmd = shlex.split(exec_line)
    code, out, err = ctx.run(cmd)
    if code != 0:
        return {"ok": False, "error": f"launch failed ({code}): {err.strip()[:200]}"}
    return {"ok": True, "app": best.stem, "command": exec_line[:120]}


def click(ctx: ToolContext, args: dict) -> dict:
    button = XD_RIGHT if args.get("button") == "right" else XD_LEFT
    code, out, err = ctx.run(_mouse_cmd(ctx, args["x"], args["y"]))
    if code != 0:
        return {"ok": False, "error": f"move failed: {err.strip()[:120]}"}
    code, out, err = ctx.run(_click_cmd(ctx, button))
    if code != 0:
        return {"ok": False, "error": f"click failed: {err.strip()[:120]}"}
    return {"ok": True, "x": args["x"], "y": args["y"], "button": args.get("button", "left")}


def double_click(ctx: ToolContext, args: dict) -> dict:
    pos = {"x": args["x"], "y": args["y"]}
    first = click(ctx, pos)
    if not first.get("ok"):
        return first
    code, out, err = ctx.run(_click_cmd(ctx, XD_LEFT))
    if code != 0:
        return {"ok": False, "error": f"second click failed: {err.strip()[:120]}"}
    return {"ok": True, "x": args["x"], "y": args["y"]}


def type_text(ctx: ToolContext, args: dict) -> dict:
    if ctx.backend == "wayland":
        cmd = ["ydotool", "type", args["text"]]
    else:
        cmd = ["xdotool", "type", "--", args["text"]]
    code, out, err = ctx.run(cmd)
    if code != 0:
        return {"ok": False, "error": f"type failed: {err.strip()[:120]}"}
    return {"ok": True, "typed_chars": len(args["text"])}


def press_key(ctx: ToolContext, args: dict) -> dict:
    combo = args["combo"]
    if ctx.backend == "wayland":
        # Translate only named combos we probed; anything else is refused
        # honestly rather than guessed (Rattle rule: no API from memory).
        named = {
            "alt+f4": ["ydotool", "key", "56:1", "62:1", "62:0", "56:0"],
            "ctrl+l": ["ydotool", "key", "29:1", "38:1", "38:0", "29:0"],
            "enter": ["ydotool", "key", "28:1", "28:0"],
            "esc": ["ydotool", "key", "1:1", "1:0"],
        }
        cmd = named.get(combo.lower())
        if cmd is None:
            return {"ok": False, "error": f"key_combo_unsupported_on_wayland: {combo}"}
    else:
        cmd = ["xdotool", "key", combo]
    code, out, err = ctx.run(cmd)
    if code != 0:
        return {"ok": False, "error": f"key failed: {err.strip()[:120]}"}
    return {"ok": True, "combo": combo}


def scroll(ctx: ToolContext, args: dict) -> dict:
    amount = args["dy"]
    if ctx.backend == "wayland":
        # No wheel code verified for ydotool: refuse honestly (see probe notes).
        return {"ok": False, "error": "scroll_unsupported_on_wayland_ydotool"}
    button = "4" if amount < 0 else "5"  # 4=up, 5=down; dy>0 scrolls down
    repeats = min(abs(amount), 20)
    for _ in range(repeats):
        code, out, err = ctx.run(["xdotool", "click", button])
        if code != 0:
            return {"ok": False, "error": f"scroll failed: {err.strip()[:120]}"}
    return {"ok": True, "scrolled": repeats, "direction": "down" if amount > 0 else "up"}


def screenshot(ctx: ToolContext, args: dict) -> dict:
    if ctx.backend == "wayland":
        cmd = ["grim", "/tmp/dexiwa_screen.png"]
    else:
        cmd = ["scrot", "/tmp/dexiwa_screen.png"]
    code, out, err = ctx.run(cmd)
    if code != 0:
        return {"ok": False, "error": f"screenshot failed: {err.strip()[:120]}"}
    path = Path("/tmp/dexiwa_screen.png")
    if not path.is_file():
        return {"ok": False, "error": "screenshot file missing"}
    b64 = base64.b64encode(path.read_bytes()).decode()
    ctx.state["last_screenshot"] = b64  # kept out of chat history
    return {"ok": True, "path": str(path), "note": "image stored; use look_at_screen next"}


def list_windows(ctx: ToolContext, args: dict) -> dict:
    code, out, err = ctx.run(["wmctrl", "-l", "-p", "-G"])
    if code != 0:
        return {"ok": False, "error": f"wmctrl failed: {err.strip()[:120]}"}
    wins = []
    for line in out.splitlines():
        parts = line.split(None, 8)
        if len(parts) >= 9:
            wins.append(
                {
                    "id": parts[0],
                    "desktop": parts[1],
                    "pid": parts[2],
                    "geometry": " ".join(parts[3:7]),
                    "title": parts[8][:100],
                }
            )
    return {"ok": True, "windows": wins, "count": len(wins)}


def activate_window(ctx: ToolContext, args: dict) -> dict:
    code, out, err = ctx.run(["wmctrl", "-a", args["title"]])
    if code != 0:
        return {"ok": False, "error": f"activate failed: {err.strip()[:120]}"}
    return {"ok": True, "activated": args["title"]}


def close_window(ctx: ToolContext, args: dict) -> dict:
    code, out, err = ctx.run(["wmctrl", "-c", args["title"]])
    if code != 0:
        return {"ok": False, "error": f"close failed: {err.strip()[:120]}"}
    return {"ok": True, "closed": args["title"]}


def move_window(ctx: ToolContext, args: dict) -> dict:
    mvarg = (
        f"0,{args['x']},{args['y']},{args.get('w', -1)},{args.get('h', -1)}"
    )
    code, out, err = ctx.run(["wmctrl", "-r", args["title"], "-e", mvarg])
    if code != 0:
        return {"ok": False, "error": f"move failed: {err.strip()[:120]}"}
    return {"ok": True, "window": args["title"], "geometry": mvarg}


def register_desktop_tools(registry) -> None:
    registry.register(
        "open_app",
        "Open an installed application by name, e.g. firefox, code, nautilus.",
        {
            "type": "object",
            "properties": {"app": {"type": "string", "minLength": 1, "maxLength": 64}},
            "required": ["app"],
            "additionalProperties": False,
        },
        open_app,
    )
    registry.register(
        "click",
        "Move the mouse to pixel (x, y) and click. button: left (default) or right.",
        {
            "type": "object",
            "properties": {"x": SCHEMA_POS, "y": SCHEMA_POS, "button": {"type": "string", "enum": ["left", "right"]}},
            "required": ["x", "y"],
            "additionalProperties": False,
        },
        click,
    )
    registry.register(
        "double_click",
        "Move the mouse to pixel (x, y) and double-click.",
        {
            "type": "object",
            "properties": {"x": SCHEMA_POS, "y": SCHEMA_POS},
            "required": ["x", "y"],
            "additionalProperties": False,
        },
        double_click,
    )
    registry.register(
        "type_text",
        "Type literal text into the focused window.",
        {
            "type": "object",
            "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 500}},
            "required": ["text"],
            "additionalProperties": False,
        },
        type_text,
    )
    registry.register(
        "press_key",
        "Press a key combo, e.g. 'enter', 'ctrl+l', 'alt+f4'.",
        {
            "type": "object",
            "properties": {"combo": {"type": "string", "minLength": 1, "maxLength": 40}},
            "required": ["combo"],
            "additionalProperties": False,
        },
        press_key,
    )
    registry.register(
        "scroll",
        "Scroll the current window. dy>0 scrolls down, dy<0 up (max 20 notches).",
        {
            "type": "object",
            "properties": {"dy": {"type": "integer", "minimum": -20, "maximum": 20}},
            "required": ["dy"],
            "additionalProperties": False,
        },
        scroll,
    )
    registry.register(
        "screenshot",
        "Take a full-screen screenshot and store it for look_at_screen. No arguments.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        screenshot,
    )
    registry.register(
        "list_windows",
        "List open windows with their titles and geometry. No arguments.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        list_windows,
    )
    registry.register(
        "activate_window",
        "Give focus to the window whose title contains the given text.",
        {
            "type": "object",
            "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 120}},
            "required": ["title"],
            "additionalProperties": False,
        },
        activate_window,
    )
    registry.register(
        "close_window",
        "Gracefully close the window whose title contains the given text. Ask user for confirmation if unsure.",
        {
            "type": "object",
            "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 120}},
            "required": ["title"],
            "additionalProperties": False,
        },
        close_window,
        dangerous=True,
    )
    registry.register(
        "move_window",
        "Move/resize a window by title substring: x,y position and optional w,h.",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string", "minLength": 1, "maxLength": 120},
                "x": SCHEMA_POS,
                "y": SCHEMA_POS,
                "w": SCHEMA_POS,
                "h": SCHEMA_POS,
            },
            "required": ["title", "x", "y"],
            "additionalProperties": False,
        },
        move_window,
    )
