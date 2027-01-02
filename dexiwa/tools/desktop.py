"""Desktop-control tools (Jiwa hands, Linux edition) — platform-first.

v4 REBUILD (2026-12-25): the input layer is the localdive XTEST
transplant (dexiwa/platform/). On a machine with an X display every
click/scroll/type/key runs IN-PROCESS through python-xlib XTEST — no
subprocess per action anymore (the old design spawned one xdotool call
per move, click, scroll tick and key, which is why it felt slow and
fragile). When the platform layer is unavailable (headless test boxes,
pure-Wayland sessions without XWayland, missing pynput) the tool falls
back to the previous subprocess paths — verified behavior preserved.

New capability — look_and_click(target): capture -> deixis grounding via
qwen3.5:4b (0-1000 grid, localdive/NOCA's proven contract) -> real
desktop pixel -> XTEST click. "search for the submit button and click
it" now works end-to-end like localdive/DeskDive/NOCA.

Everything still runs commands ONLY through ctx.run(cmd_list) /
ctx.spawn(argv) — never a shell string, never subprocess directly — so
tests inject fakes. The actuator path is the sole sanctioned exception:
it is in-process input injection, not a command.

Contract (spec, checked by tests/test_tools_all.py):
- open_app(ctx, {"app": "firefox"}) resolves a .desktop file (alias /
  normalized stem / Name= match) or a PATH binary and DETACHES it.
- click/double_click/type_text/press_key/scroll/drag/screenshot/
  list_windows/activate_window/close_window/move_window behave per
  their schemas; all return {"ok": True, ...fields} or
  {"ok": False, "error": str}.
- look_and_click(ctx, {"target": "the refresh button"}) needs a vision
  loop at registration; headless registries simply don't get it.
"""

from __future__ import annotations

import base64
import re
import shlex
import shutil
from pathlib import Path

from .registry import ToolContext

# ydotool button codes (verified in ydotool README): 0xC0 left, 0xC1 right.
YD_LEFT = "0xC0"
YD_RIGHT = "0xC1"
# xdotool button numbers: 1=left 3=right 4=wheel-up 5=wheel-down (X11 standard).
XD_LEFT = "1"
XD_RIGHT = "3"

APPS_DIR = Path("/usr/share/applications")
USER_APPS_DIR = Path.home() / ".local" / "share" / "applications"

SCHEMA_POS = {
    "type": "integer",
    "minimum": 0,
    "maximum": 100000,
}


def _platform():
    """The localdive transplant layer, or None when unusable."""
    try:
        from .. import platform
    except ImportError:
        return None
    return platform


def _settle():
    """The post-action settle loop (v14, cua user_activity port).

    Gap A of the real-e2e list: "no post-action settle loop — multi-step
    clicks race window animations." Every mutating verb tool runs this
    after its action: wait_until_idle on the shared monitor's churn with
    cua's shipped policy (3s quiet, 150ms re-read, 8s bound). Never
    raises; a box without a live portal reading reads idle, and
    DEXIWA_SETTLE=off turns it into {"settle": "off"}. See
    dexiwa/platform/settle.py and dexiwa/platform/user_activity.py.
    """
    try:
        from ..platform.settle import settle_after_action
        return settle_after_action()
    except Exception:
        return {"settle": "off"}


# Common spoken names -> actual .desktop stems / binaries (extend freely).
APP_ALIASES = {
    "chrome": "chromium",
    "google chrome": "chromium",
    "google chromium": "chromium",
    "chromium browser": "chromium",
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
    "code oss": "code",
    "edge": "microsoft-edge",
    "microsoft edge": "microsoft-edge",
    "files": "org.gnome.Nautilus",
    "file manager": "org.gnome.Nautilus",
    "nautilus": "org.gnome.Nautilus",
    "explorer": "org.gnome.Nautilus",
    "terminal": "org.gnome.Console",
    "console": "org.gnome.Console",
    "settings": "org.gnome.Settings",
    "calculator": "org.gnome.Calculator",
    "text editor": "org.gnome.TextEditor",
    "whatsapp": "whatsapp-desktop",
    "spotify": "spotify",
    "discord": "discord",
    "libreoffice": "libreoffice-startcenter",
    "office": "libreoffice-startcenter",
}

# .desktop Exec field codes are placeholders for the file manager, not the
# app: %f %F %u %U %d %D %n %N %i %c %k %v %m (spec: desktop-entry-spec).
_FIELD_CODE = re.compile(r"%[a-zA-Z]")


def _norm(s: str) -> str:
    """Case/separator-insensitive comparison key: only [a-z0-9] survive."""
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _desktop_files() -> list[Path]:
    files: list[Path] = []
    for d in (APPS_DIR, USER_APPS_DIR):
        if d.is_dir():
            files.extend(d.glob("*.desktop"))
    return files


def _desktop_field(path: Path, field: str) -> str:
    """First `Field=value` line of a .desktop file ('' when absent)."""
    try:
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith(field + "="):
                return line[len(field) + 1 :].strip()
    except Exception:
        pass
    return ""


def _exec_line(path: Path) -> str:
    return _desktop_field(path, "Exec")


def resolve_app(name: str) -> dict:
    """Name -> launch plan {"argv": [...], "via": str} or {"error": str}.

    Resolution order: alias table -> exact normalized .desktop stem ->
    normalized substring in stem -> normalized Name=/GenericName= match ->
    PATH binary -> URL (xdg-open). Never raises; errors carry a hint that
    lists near-miss .desktop stems so the brain can self-correct."""
    raw = str(name or "").strip()
    if not raw:
        return {"error": "invalid_args: empty app name"}
    n = _norm(raw)
    candidates = [raw]
    for spoken, canonical in APP_ALIASES.items():
        if n == _norm(spoken):
            candidates.append(canonical)
    # a URL-ish "app" (open youtube.com) goes straight to the opener
    if re.match(r"^(https?://)?[\w.-]+\.[A-Za-z]{2,}(/.*)?$", raw) and " " not in raw:
        return {"argv": ["xdg-open", raw], "via": f"xdg-open {raw}"}
    files = _desktop_files()
    for cand in candidates:
        cn = _norm(cand)
        if not cn:
            continue
        for f in files:  # exact normalized stem first
            if cn == _norm(f.stem):
                return _plan_from_desktop(f)
    for cand in candidates:
        cn = _norm(cand)
        for f in files:  # substring in stem
            if cn in _norm(f.stem):
                return _plan_from_desktop(f)
    for cand in candidates:  # Name= / GenericName= (localized app names)
        cn = _norm(cand)
        for f in files:
            if cn and cn in _norm(_desktop_field(f, "Name") +
                                  " " + _desktop_field(f, "GenericName")):
                return _plan_from_desktop(f)
    which = shutil.which(raw)  # direct binary (e.g. alacritty, kitty)
    if which:
        return {"argv": [which], "via": f"binary {which}"}
    near = sorted({_norm(f.stem) for f in files})
    near = [s for s in near if n and (n in s or s in n)][:5]
    hint = f"close matches: {near}" if near else "no close match"
    return {"error": f"app_not_found: {raw} ({hint})"}


def _plan_from_desktop(f: Path) -> dict:
    exec_line = _exec_line(f)
    if not exec_line:
        return {"error": f"app_not_found: no Exec line in {f.name}"}
    argv = [t for t in shlex.split(exec_line) if not _FIELD_CODE.match(t)]
    if not argv:
        return {"error": f"app_not_found: unusable Exec in {f.name}"}
    return {"argv": argv, "via": f.stem, "desktop_file": f.name}


def open_app(ctx: ToolContext, args: dict) -> dict:
    plan = resolve_app(args["app"])
    if "error" in plan:
        return {"ok": False, "error": plan["error"]}
    argv = plan["argv"]
    spawn = getattr(ctx, "spawn", None)
    if spawn is not None:
        res = spawn(argv)
        if not res.get("ok"):
            return {"ok": False, "error": f"launch failed: {res.get('error', 'spawn failed')}"}
        out = {"ok": True, "app": plan["via"], "pid": res.get("pid"),
               "command": " ".join(argv)[:120]}
        # v14: the app window is mapping and animating now — the settle loop
        # waits the churn out (the "open then click" race, gap A).
        out.update(_settle())
        return out
    # injected-fake fallback (tests, headless harnesses): blocking run
    code, out, err = ctx.run(argv[:1] + argv[1:])
    if code != 0:
        return {"ok": False, "error": f"launch failed ({code}): {err.strip()[:200]}"}
    result = {"ok": True, "app": plan["via"], "command": " ".join(argv)[:120]}
    result.update(_settle())
    return result


def open_url(ctx: ToolContext, args: dict) -> dict:
    """Open a URL, optionally in a NAMED browser.

    v8 live fix (2026-12-27 log): open_url went through xdg-open, which
    opens the URL in the DEFAULT browser -- on the user's box that is
    Chromium, so "search youtube" (asked while Firefox was open) landed
    in Chrome while the cat insisted it was using Firefox. Localdive's
    open_target (actions/apps.py) resolves the spoken browser to its
    launcher first; we do the same when the brain passes browser="firefox":
    ["/usr/lib/firefox/firefox", url] -- firefox remote semantics open a
    new tab in the RUNNING instance and exit 0 (= success since the v8
    spawn fix). xdg-open stays the default when no browser is named."""
    url = str(args.get("url", "")).strip()
    if not re.match(r"^(https?://)?[\w.-]+\.[A-Za-z]{2,}(/.*)?$", url):
        return {"ok": False, "error": f"invalid_url: {url}"}
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    browser = str(args.get("browser", "") or "").strip()
    argv = ["xdg-open", url]
    via = "xdg-open (default browser)"
    if browser:
        plan = resolve_app(browser)
        if "error" in plan:
            return {"ok": False, "error": plan["error"]}
        argv = plan["argv"] + [url]  # e.g. firefox <url> -> new tab
        via = plan.get("via", browser)
    spawn = getattr(ctx, "spawn", None)
    if spawn is not None:
        res = spawn(argv)
        if not res.get("ok"):
            return {"ok": False, "error": f"open failed: {res.get('error', 'spawn failed')}"}
        out = {"ok": True, "url": url, "browser": via, "pid": res.get("pid")}
        out.update(_settle())  # v14: the tab/animation churn settles
        return out
    code, out, err = ctx.run(argv)
    if code != 0:
        return {"ok": False, "error": f"open failed: {err.strip()[:120]}"}
    return {"ok": True, "url": url, "browser": via}


# ---- input: platform XTEST first, subprocess fallback (kept verbatim) ----

def click(ctx: ToolContext, args: dict) -> dict:
    pf = _platform()
    act = pf.actuator() if pf is not None else None
    button = "right" if args.get("button") == "right" else "left"
    if act is not None:
        try:
            act.click(args["x"], args["y"], button=button)
            out = {"ok": True, "x": args["x"], "y": args["y"], "button": button, "via": getattr(getattr(act, "backend", None), "name", "xtest")}
            out.update(_settle())
            return out
        except Exception as e:
            return {"ok": False, "error": f"click failed: {e}"}
    xd_button = XD_RIGHT if button == "right" else XD_LEFT
    code, out, err = ctx.run(_mouse_cmd(ctx, args["x"], args["y"]))
    if code != 0:
        return {"ok": False, "error": f"move failed: {err.strip()[:120]}"}
    code, out, err = ctx.run(_click_cmd(ctx, xd_button))
    if code != 0:
        return {"ok": False, "error": f"click failed: {err.strip()[:120]}"}
    result = {"ok": True, "x": args["x"], "y": args["y"], "button": args.get("button", "left")}
    result.update(_settle())
    return result


def double_click(ctx: ToolContext, args: dict) -> dict:
    pf = _platform()
    act = pf.actuator() if pf is not None else None
    if act is not None:
        try:
            act.double_click(args["x"], args["y"])
            out = {"ok": True, "x": args["x"], "y": args["y"], "via": getattr(getattr(act, "backend", None), "name", "xtest")}
            out.update(_settle())
            return out
        except Exception as e:
            return {"ok": False, "error": f"double click failed: {e}"}
    pos = {"x": args["x"], "y": args["y"]}
    first = click(ctx, pos)
    if not first.get("ok"):
        return first
    code, out, err = ctx.run(_click_cmd(ctx, XD_LEFT))
    if code != 0:
        return {"ok": False, "error": f"second click failed: {err.strip()[:120]}"}
    result = {"ok": True, "x": args["x"], "y": args["y"]}
    result.update(_settle())  # v14 (the first click's settle is inside click())
    return result


def drag(ctx: ToolContext, args: dict) -> dict:
    """Drag from (x1, y1) to (x2, y2) — localdive actuator.drag
    (press, glide 0.3 s, settle, release; nothing stays held on error)."""
    pf = _platform()
    act = pf.actuator() if pf is not None else None
    if act is not None:
        try:
            act.drag((args["x1"], args["y1"]), (args["x2"], args["y2"]))
            out = {"ok": True, "from": [args["x1"], args["y1"]],
                    "to": [args["x2"], args["y2"]], "via": getattr(getattr(act, "backend", None), "name", "xtest")}
            out.update(_settle())
            return out
        except Exception as e:
            return {"ok": False, "error": f"drag failed: {e}"}
    return {"ok": False, "error": "drag needs the XTEST platform layer (X11 required)"}


def _which(*names: str) -> str | None:
    for n in names:
        w = shutil.which(n)
        if w:
            return w
    return None


def type_text(ctx: ToolContext, args: dict) -> dict:
    text = str(args["text"])
    pf = _platform()
    act = pf.actuator() if pf is not None else None
    if act is not None:
        try:
            act.type_text(text)
            out = {"ok": True, "typed_chars": len(text), "via": getattr(getattr(act, "backend", None), "name", "xtest")}
            out.update(_settle())
            return out
        except Exception as e:
            return {"ok": False, "error": f"type failed: {e}"}
    if ctx.backend == "wayland":
        # ydotool needs the ydotoold daemon; wtype works on wlroots compositors
        # without any daemon. Try ydotool, fall back to wtype, report BOTH
        # errors honestly when neither works.
        code, out, err = ctx.run(["ydotool", "type", text])
        if code == 0:
            result = {"ok": True, "typed_chars": len(text), "via": "ydotool"}
            result.update(_settle())
            return result
        if _which("wtype"):
            code, out, err = ctx.run(["wtype", "--", text])
            if code == 0:
                result = {"ok": True, "typed_chars": len(text), "via": "wtype"}
                result.update(_settle())
                return result
        return {
            "ok": False,
            "error": f"typing failed on Wayland: {err.strip()[:120]}. "
                     "Fix: run the ydotoold daemon (see TROUBLESHOOTING.md 7b) "
                     "or install wtype (pacman -S wtype)",
        }
    cmd = ["xdotool", "type", "--", text]
    code, out, err = ctx.run(cmd)
    if code != 0:
        return {"ok": False, "error": f"type failed: {err.strip()[:120]}"}
    result = {"ok": True, "typed_chars": len(text)}
    result.update(_settle())
    return result


# Linux kernel input-event-codes.h (the same source the verified ydotool
# examples came from): LEFTCTRL=29 L=38 ENTER=28 ESC=1 ALT=56 F4=62 T=20
# W=17 R=19 A=30 C=46 V=47 X=45 LEFTSHIFT=42 TAB=15 SPACE=57 BACKSPACE=14
# F5=63 LEFTMETA=125.
_KEY = {
    "ctrl": 29, "alt": 56, "shift": 42, "super": 125, "meta": 125,
    "enter": 28, "return": 28, "esc": 1, "tab": 15, "space": 57,
    "backspace": 14, "f4": 62, "f5": 63, "a": 30, "c": 46, "v": 47,
    "l": 38, "r": 19, "t": 20, "w": 17, "x": 45,
}

# wtype -k takes xkb keysym names for single keys (wtype README).
_WTYPE_KEY = {
    "enter": "Return", "return": "Return", "esc": "Escape", "tab": "Tab",
    "space": "space", "backspace": "BackSpace", "delete": "Delete",
    "home": "Home", "end": "End",
}


def _ydotool_key_cmd(parts: list[str]) -> list[str] | None:
    """[ctrl, t] -> full ydotool key press/release argv, or None on unknown."""
    codes = []
    for p in parts:
        code = _KEY.get(p.lower())
        if code is None:
            return None
        codes.append(code)
    cmd = ["ydotool", "key"]
    for c in codes:
        cmd.append(f"{c}:1")
    for c in reversed(codes):
        cmd.append(f"{c}:0")
    return cmd


def press_key(ctx: ToolContext, args: dict) -> dict:
    combo = str(args["combo"]).strip()
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    if not parts:
        return {"ok": False, "error": "invalid combo"}
    pf = _platform()
    act = pf.actuator() if pf is not None else None
    if act is not None:
        try:
            # localdive _names: "ctrl+l", "alt f4" and ["ctrl","shift","t"]
            # all normalize through KEY_NAMES before XTEST.
            act.press_keys([combo])
            out = {"ok": True, "combo": combo, "via": getattr(getattr(act, "backend", None), "name", "xtest")}
            out.update(_settle())
            return out
        except Exception as e:
            return {"ok": False, "error": f"key combo failed: {e}"}
    if ctx.backend == "wayland":
        # Verified fallback: at most ONE modifier plus one key through
        # ydotool kernel codes (alt+f4, ctrl+l, enter, esc, ctrl+t ...).
        # Multi-modifier chords are refused honestly (no probe backing).
        if len(parts) > 2 or any(p not in _KEY for p in parts):
            return {
                "ok": False,
                "error": f"key_combo_unsupported_on_wayland: {combo} "
                         "(single-modifier combos via ydotool; more needs "
                         "the XTEST layer or ydotoold daemon)",
            }
        cmd = _ydotool_key_cmd(parts)
        if cmd is not None:
            code, out, err = ctx.run(cmd)
            if code == 0:
                return {"ok": True, "combo": combo, "via": "ydotool"}
        # single key via wtype (no daemon needed, wlroots compositors)
        if len(parts) == 1 and _which("wtype") and parts[0] in _WTYPE_KEY:
            code, out, err = ctx.run(["wtype", "-k", _WTYPE_KEY[parts[0]]])
            if code == 0:
                return {"ok": True, "combo": combo, "via": "wtype"}
        return {
            "ok": False,
            "error": f"key_combo_unsupported_on_wayland: {combo} "
                     "(needs the XTEST layer, ydotoold daemon or wtype)",
        }
    cmd = ["xdotool", "key", combo]
    code, out, err = ctx.run(cmd)
    if code != 0:
        return {"ok": False, "error": f"key failed: {err.strip()[:120]}"}
    return {"ok": True, "combo": combo}


def scroll(ctx: ToolContext, args: dict) -> dict:
    """Scroll: dy>0 down, dy<0 up (whole wheel ticks; 3 = small, 8 = about
    a page — DeskDive tools.rs wording). Localdive actuator path first."""
    amount = args["dy"]
    direction = "down" if amount > 0 else "up"
    pf = _platform()
    act = pf.actuator() if pf is not None else None
    if act is not None:
        try:
            act.scroll(direction, abs(amount))
            out = {"ok": True, "scrolled": abs(amount), "direction": direction, "via": getattr(getattr(act, "backend", None), "name", "xtest")}
            out.update(_settle())
            return out
        except Exception as e:
            return {"ok": False, "error": f"scroll failed: {e}"}
    if ctx.backend == "wayland":
        if _which("wlrctl"):
            notches = max(-20, min(20, amount))
            code, out, err = ctx.run(
                ["wlrctl", "mouse", "scroll", str(notches)])
            if code == 0:
                result = {"ok": True, "scrolled": abs(notches),
                          "direction": "down" if notches > 0 else "up",
                          "via": "wlrctl"}
                result.update(_settle())
                return result
        return {
            "ok": False,
            "error": "scroll_unsupported_on_wayland: install wlrctl "
                     "(wlroots compositors) or run ydotoold for input "
                     "(TROUBLESHOOTING.md 7b)",
        }
    button = "4" if amount < 0 else "5"  # 4=up, 5=down; dy>0 scrolls down
    repeats = min(abs(amount), 20)
    for _ in range(repeats):
        code, out, err = ctx.run(["xdotool", "click", button])
        if code != 0:
            return {"ok": False, "error": f"scroll failed: {err.strip()[:120]}"}
    result = {"ok": True, "scrolled": repeats, "direction": "down" if amount > 0 else "up"}
    result.update(_settle())
    return result


# ---- screenshots: mss in-process first, then one proven method per backend ----
# grim: sway/Hyprland/niri (wlroots). gnome-screenshot: GNOME. spectacle:
# KDE (-b background, -n no notification, -o output). scrot/maim: X11.
_SHOT_WAYLAND = [
    ("grim", lambda p: ["grim", str(p)]),
    ("gnome-screenshot", lambda p: ["gnome-screenshot", "-f", str(p)]),
    ("spectacle", lambda p: ["spectacle", "-b", "-n", "-o", str(p)]),
]
_SHOT_X11 = [
    ("scrot", lambda p: ["scrot", "-z", str(p)]),
    ("maim", lambda p: ["maim", str(p)]),
    ("import", lambda p: ["import", "-window", "root", str(p)]),
    ("gnome-screenshot", lambda p: ["gnome-screenshot", "-f", str(p)]),
]

# Vision prefill tax — every reference project downscales before the model
# (localdive max_side 1280 PNG; DeskDive max-edge 1280 JPEG q85; NOCA
# model_width + JPEG q90). We follow DeskDive: JPEG q85 for the describe
# path, and the grounding path keeps its own 1920 LANCZOS fit.
SHOT_MAX_EDGE = 1024
SHOT_JPEG_QUALITY = 85


def _downscale_to_jpeg_b64(path: Path) -> tuple[str, int]:
    """(base64 jpeg, bytes) shrunk for the VLM; falls back to raw PNG b64."""
    try:
        from PIL import Image

        im = Image.open(path)
        im.thumbnail((SHOT_MAX_EDGE, SHOT_MAX_EDGE))
        im = im.convert("RGB")
        out = path.with_suffix(".dexiwa.jpg")
        im.save(out, "JPEG", quality=SHOT_JPEG_QUALITY)
        data = out.read_bytes()
        out.unlink(missing_ok=True)
        return base64.b64encode(data).decode(), len(data)
    except Exception:
        return base64.b64encode(path.read_bytes()).decode(), path.stat().st_size


def _shot_from_platform(ctx: ToolContext) -> dict | None:
    """Capture through the mss transplant; also fills the Shot for grounding."""
    pf = _platform()
    scr = pf.screen() if pf is not None else None
    if scr is None:
        return None
    try:
        shot = scr.capture()
    except Exception as e:
        return {"ok": False, "error": f"capture failed: {e}"}
    jpeg_b64, nbytes = _jpeg_from_image(shot.image)
    ctx.state["last_screenshot"] = jpeg_b64
    ctx.state["last_screenshot_bytes"] = nbytes
    ctx.state["last_shot"] = shot  # grounding needs origin/scale + full-res
    return {"ok": True, "method": type(scr).__name__, "jpeg_bytes": nbytes,
            "note": "image stored (downscaled); use look_at_screen or look_and_click next"}


def _jpeg_from_image(image) -> tuple[str, int]:
    """DeskDive brain path: JPEG q85, quarter-shrink under the byte cap."""
    try:
        from ..platform.screen import jpeg_base64

        return jpeg_base64(image, quality=SHOT_JPEG_QUALITY, max_bytes=256 * 1024)
    except Exception:
        # platform.screen unavailable (no pillow): encode via PIL directly
        import io

        buf = io.BytesIO()
        image.convert("RGB").save(buf, "JPEG", quality=SHOT_JPEG_QUALITY)
        data = buf.getvalue()
        return base64.b64encode(data).decode(), len(data)


def screenshot(ctx: ToolContext, args: dict) -> dict:
    """F1 (2026-12-28): ONE capture chain, owned by the platform layer.

    The 2026-12-27 live failure: this tool ran the platform chain, THREW
    AWAY its error when it failed, then ran its own grim/gnome-screenshot/
    spectacle cascade -- two divergent chains, and the log could never say
    why the gnome-shell gdbus attempt had failed. The platform chain now
    carries every method (portal ScreenCast first on GNOME Wayland, then
    the compositor tools, then the GNOME Shell D-Bus API, then the mss
    last resort). The subprocess cascade below stays ONLY as the fallback
    for boxes where the platform layer itself is unusable (no pillow,
    exotic sessions) -- and it now reports BOTH chains' errors, so
    nothing is ever swallowed again.
    """
    res = _shot_from_platform(ctx)
    if res is not None and res.get("ok"):
        return res
    platform_error = str((res or {}).get("error", "") or
                         "platform capture unavailable on this box")
    path = Path("/tmp/dexiwa_screen.png")
    methods = _SHOT_WAYLAND if ctx.backend == "wayland" else _SHOT_X11
    cached = ctx.state.get("shot_method")
    if cached:
        methods = [m for m in methods if m[0] == cached] + \
                  [m for m in methods if m[0] != cached]
    errors = [f"platform: {platform_error[:140]}"]
    for name, build in methods:
        path.unlink(missing_ok=True)
        code, out, err = ctx.run(build(path))
        if code == 0 and path.is_file():
            ctx.state["shot_method"] = name
            b64, nbytes = _downscale_to_jpeg_b64(path)
            ctx.state["last_screenshot"] = b64  # kept out of chat history
            ctx.state["last_screenshot_bytes"] = nbytes
            return {"ok": True, "path": str(path), "method": name,
                    "jpeg_bytes": nbytes,
                    "note": "image stored (downscaled); use look_at_screen next"}
        errors.append(f"{name}: {(err or out).strip()[:60]}")
    return {
        "ok": False,
        "error": "screenshot failed — tried: " + "; ".join(errors) +
                 ". On GNOME Wayland the portal ScreenCast is the working "
                 "route (answer the one-time sharing dialog); grim needs "
                 "wlroots, gnome-screenshot/spectacle are optional installs",
    }


# ---- windows: EWMH transplant first, wmctrl fallback ----

def list_windows(ctx: ToolContext, args: dict) -> dict:
    pf = _platform()
    wins = pf.windows() if pf is not None else None
    if wins is not None:
        try:
            found = [w for w, _above in wins.read()]
            ctx.state["windows"] = [
                {"id": w.id, "title": w.title[:100], "app": w.app,
                 "box": list(w.box), "focused": w.focused}
                for w in found
            ]
            return {"ok": True, "windows": ctx.state["windows"],
                    "count": len(found), "via": "ewmh"}
        except Exception as e:
            return {"ok": False, "error": f"window list failed: {e}"}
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


def _find_window(ctx: ToolContext, title: str):
    """Exact-ish window lookup through the EWMH layer; None when absent."""
    pf = _platform()
    wins = pf.windows() if pf is not None else None
    if wins is None:
        return None, None
    try:
        needle = title.lower()
        for w, _above in wins.read():
            if needle in w.title.lower() or needle in w.app.lower():
                return w, wins
    except Exception:
        return None, None
    return None, wins


def activate_window(ctx: ToolContext, args: dict) -> dict:
    w, wins = _find_window(ctx, args["title"])
    if wins is not None and w is not None:
        try:
            ok = wins.activate(w)
            out = {"ok": bool(ok), "activated": args["title"], "via": "ewmh"}
            out.update(_settle())  # v14: window raise animates; settle it
            return out
        except Exception as e:
            return {"ok": False, "error": f"activate failed: {e}"}
    code, out, err = ctx.run(["wmctrl", "-a", args["title"]])
    if code != 0:
        return {"ok": False, "error": f"activate failed: {err.strip()[:120]}"}
    result = {"ok": True, "activated": args["title"]}
    result.update(_settle())
    return result


def close_window(ctx: ToolContext, args: dict) -> dict:
    w, wins = _find_window(ctx, args["title"])
    if wins is not None and w is not None:
        try:
            ok = wins.close(w)
            return {"ok": bool(ok), "closed": args["title"], "via": "ewmh"}
        except Exception as e:
            return {"ok": False, "error": f"close failed: {e}"}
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


# ---- the grounding flow: capture -> qwen3.5:4b deixis -> XTEST click ----

def _capture_shot(ctx: ToolContext):
    """The Shot for grounding: a FRESH capture when possible, else the last one."""
    res = screenshot(ctx, {})
    if res.get("ok"):
        shot = ctx.state.get("last_shot")
        if shot is not None:
            return shot
    return ctx.state.get("last_shot")


def look_and_click(ctx: ToolContext, args: dict) -> dict:
    """The localdive flow, end to end: eyes find it, hands click it.

    v25 — the user's model law (2027-01-02): "it must go only on
    UI-TARS-2B VLA; the qwen model is only for planner." When the VLA
    island is live (SHARED_HAND, set by register_uitars_tools), the
    click's vision goes THROUGH THE VLA (self-masked, fresh frame) and
    the qwen vision loop below is only the fallback for a down
    llama-server — image ACTION never rides the planner model.
    """
    target = str(args["target"]).strip()
    hand = None
    try:
        from ..platform import uitars as _uitars

        hand = getattr(_uitars, "SHARED_HAND", None)
    except Exception:
        hand = None
    if hand is not None:
        from ..platform import selfmask

        with selfmask.hidden():
            try:
                from ..platform.settle import fresh_for_grounding
                fresh = fresh_for_grounding()
            except Exception:
                fresh = {}
            try:
                point = hand.locate(target)
            except _uitars.UITarsError as exc:
                return {"ok": False, "error": f"uitars: {exc}"}
            if not point.found:
                return {"ok": False, "error": f"not_found: {point.note or target}"}
            try:
                hand.click(point.x, point.y)
            except _uitars.UITarsError as exc:
                return {"ok": False, "error": f"uitars: {exc}"}
            out = {"ok": True, "clicked": [point.x, point.y], "target": target,
                   "box": list(point.box) if point.box else None,
                   "via": "uitars"}
            out.update(fresh)
            out.update(_settle())  # inside the mask: churn = the app's own reply
        return out
    vision = ctx.state.get("vision_loop")
    if vision is None:
        return {"ok": False, "error": "look_and_click needs a vision loop"}
    shot = _capture_shot(ctx)
    if shot is None:
        return {"ok": False, "error": "no screenshot to look at"}
    point = vision.locate(shot, target)
    if not point.found:
        return {"ok": False, "error": f"not_found: {point.note or target}"}
    pf = _platform()
    act = pf.actuator() if pf is not None else None
    if act is None:
        # headless/test: report the point; the click fallback needs xdotool
        code, out, err = ctx.run(_mouse_cmd(ctx, point.x, point.y))
        if code == 0:
            code, out, err = ctx.run(_click_cmd(ctx, XD_LEFT))
        if code != 0:
            return {"ok": False, "error": f"click failed: {err.strip()[:120]}"}
        return {"ok": True, "clicked": [point.x, point.y], "target": target,
                "box": list(point.box) if point.box else None, "via": "grounding"}
    try:
        act.click(point.x, point.y)
    except Exception as e:
        return {"ok": False, "error": f"click failed after finding it: {e}"}
    out = {"ok": True, "clicked": [point.x, point.y], "target": target,
           "box": list(point.box) if point.box else None, "via": "grounding+xtest"}
    out.update(_settle())  # v14: the click's effect (menu, page) animates
    return out


# ---- legacy helpers used by the subprocess fallbacks (kept verbatim) ----

def _mouse_cmd(ctx: ToolContext, x: int, y: int) -> list[str]:
    if ctx.backend == "wayland":
        return ["ydotool", "mousemove", "--absolute", "-x", str(x), "-y", str(y)]
    return ["xdotool", "mousemove", str(x), str(y)]


def _click_cmd(ctx: ToolContext, button: str) -> list[str]:
    if ctx.backend == "wayland":
        return ["ydotool", "click", YD_LEFT if button == XD_LEFT else YD_RIGHT]
    return ["xdotool", "click", button]


def register_desktop_tools(registry, vision=None, dexter_url: str = "") -> None:
    # v9: the search lane (benson templates + jiwa parser) — see
    # tools/websearch.py; the live failure it kills is "search X" landing
    # on open_url(youtube.com) in the wrong browser.
    from .websearch import SCHEMA as _SEARCH_SCHEMA, web_search

    registry.register(
        "web_search",
        "Search the web: builds the real engine URL (google, duckduckgo, "
        "youtube, amazon, github, reddit, wikipedia, bing) for the query "
        "and opens it in the user's browser. Use this for EVERY search "
        "request, never open_url with a bare site URL.",
        _SEARCH_SCHEMA,
        web_search,
    )
    # v9: the Dexter-1-0.8B hands (platform/dexter.py + tools/dexter.py) —
    # registered only when a worker URL is configured (cfg.dexter_url).
    if dexter_url:
        from .dexter import register_dexter_tools

        register_dexter_tools(registry, dexter_url)
    # v13: the element hands (AT-SPI) — read/click/type controls BY NAME,
    # exact rectangles from the OS, no coordinate guessing (the JARVIS
    # element-not-coordinate law). Registration is gated on the binding
    # being importable in THIS python (the island law, like uitars): a
    # dead backend never enters the schema; register_atspi_tools prints
    # the enabling recipe itself and returns False.
    try:
        from .atspi_tools import register_atspi_tools

        register_atspi_tools(registry)
    except Exception as e:  # the cat must still boot without the hands
        print(f"[tools] element hands unavailable: {e}")
    registry.register(
        "open_app",
        "Open an installed application by name (firefox, chromium, code...).",
        {
            "type": "object",
            "properties": {"app": {"type": "string", "minLength": 1, "maxLength": 64}},
            "required": ["app"],
            "additionalProperties": False,
        },
        open_app,
    )
    registry.register(
        "open_url",
        "Open a website or URL in the default browser, or in a specific "
        "browser via the 'browser' argument (firefox, chromium) when the "
        "user names one -- never silently open the wrong browser.",
        {
            "type": "object",
            "properties": {
                "url": {"type": "string", "minLength": 3, "maxLength": 500},
                "browser": {"type": "string", "minLength": 2, "maxLength": 32},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        open_url,
    )
    registry.register(
        "click",
        "Move mouse to (x, y) and click; button: left (default) or right. "
        "Coordinate GUESSING: only use when the model has real coordinates "
        "from a screenshot; for NAMED controls prefer read_elements + "
        "click_element (exact OS rectangles).",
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
        "Move mouse to (x, y) and double-click.",
        {
            "type": "object",
            "properties": {"x": SCHEMA_POS, "y": SCHEMA_POS},
            "required": ["x", "y"],
            "additionalProperties": False,
        },
        double_click,
    )
    registry.register(
        "drag",
        "Drag with the left button from (x1, y1) to (x2, y2) — moving icons, "
        "selecting text, resizing panels.",
        {
            "type": "object",
            "properties": {
                "x1": SCHEMA_POS, "y1": SCHEMA_POS,
                "x2": SCHEMA_POS, "y2": SCHEMA_POS,
            },
            "required": ["x1", "y1", "x2", "y2"],
            "additionalProperties": False,
        },
        drag,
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
        "Press a key combo: enter, tab, esc, ctrl+l, ctrl+t, alt+f4...",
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
        "Scroll the current window. dy>0 down, dy<0 up. 3 ticks = small "
        "scroll, 8 ticks = about one page. Max 20.",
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
        "Capture the screen (stored for look_at_screen). No arguments.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        screenshot,
    )
    if vision is not None:
        # the grounding flow: eyes find, hands click (localdive finder.py)
        def _bind(v):
            def _run(ctx: ToolContext, args: dict) -> dict:
                ctx.state["vision_loop"] = v
                return look_and_click(ctx, args)
            return _run

        registry.register(
            "look_and_click",
            "Find something on screen by description and click it — e.g. "
            "'the YouTube search box', 'the refresh button', 'the address bar'. "
            "Use this instead of raw coordinates when the position is unknown.",
            {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "minLength": 2, "maxLength": 120},
                },
                "required": ["target"],
                "additionalProperties": False,
            },
            _bind(vision),
        )
    registry.register(
        "list_windows",
        "List open windows with titles and geometry. No arguments.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        list_windows,
    )
    registry.register(
        "activate_window",
        "Focus the window whose title contains the given text.",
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
        "Close the window whose title contains the given text (asks user if unsure).",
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
        "Move/resize a window by title substring: x,y and optional w,h.",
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
