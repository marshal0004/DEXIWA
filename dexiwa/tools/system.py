"""System tools: shell (guarded), files, clipboard, volume, system info.

Contract (spec, checked by tests/test_system_tools.py):
- run_command executes argv lists through ctx.run with a timeout; output is
  truncated to 2000 chars; returns {"ok", "stdout", "stderr"}.
  It is flagged dangerous=True (confirm each time) AND guardrail-blocked for
  destructive patterns — the guardrail is the machine check that cannot be
  talked around; confirm is the human check.
- read_file/write_file/list_dir resolve relative paths against the app's
  WORKING DIRECTORY first, then $HOME (NOCA _resolve_filesystem_path
  donor, F3): a path escaping both trees (after resolve) ->
  {"ok": False, "error": "path_outside_home"}.
- write_file is dangerous=True (confirm before overwrite).
- volume_get/volume_set via pactl (probe: 'pactl set-sink-volume @DEFAULT_SINK@ 50%').
- battery_status returns parsed /sys/class/power_supply/BAT*/capacity +
  status, or {"ok": False, "error": "no_battery"}.
- clipboard_read/clipboard_write via xclip or wl-paste/wl-copy by backend.
"""

from __future__ import annotations

from pathlib import Path

from .registry import ToolContext

HOME = Path.home()
#: F3 (2026-12-28 live failure: read_file("SETUP.md") -> FAIL
#: file_not_found, TWICE, while SETUP.md sat in the app's directory where
#: the app was running): the old _home_path() resolved every relative
#: path against $HOME -- the model looked for ~/SETUP.md. DONOR: NVIDIA
#: NOCA controllers/terminal_controller/services/terminal_service.py
#: :236-240 _resolve_filesystem_path -- relative paths resolve against
#: the SERVICE's working directory; NOCA :53 anchors it once at init
#: (os.getcwd()) so a runtime cd cannot move the base, and :70-77 keeps
#: expanduser("~") as the fallback. DeskDive (src/shell/command.rs:270)
#: corroborates: carry ONE explicit absolute base, never a drifting one.
WORKDIR = Path.cwd().resolve()

MAX_OUT = 2000


def _tool_path(raw: str) -> Path:
    """NOCA's ladder: absolute -> WORKDIR (if it exists) -> $HOME (if it
    exists) -> $HOME (preserving the old not-found error semantics)."""
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    for base in (WORKDIR, HOME):
        cand = (base / p).resolve()
        if cand.exists():
            return cand
    return (HOME / p).resolve()


def _inside_allowed(p: Path) -> bool:
    """Containment: the home tree OR the app's own working tree (the app
    dir may legitimately live outside $HOME; the old _inside_home would
    then refuse the app's own files -- the F3 bug's second face)."""
    for root in (HOME.resolve(), WORKDIR):
        try:
            p.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def run_command(ctx: ToolContext, args: dict) -> dict:
    """Run a shell command. 2026-12-25 fix (RC-3): commands run through
    `/bin/bash -c` — the live failure `ps aux | grep chromium` was
    shlex-split into argv WITHOUT a shell, so `ps` received a literal `|`
    argument and every piped/compound command failed. bash -c keeps the
    guardrail meaning (patterns match the serialized args BEFORE exec)
    while letting the model write normal shell syntax (pipes, &&, quotes).
    Pattern: DeskDive src/subprocess/unix.rs:27-53 (own process group) —
    approximated here with argv + timeout in the runner."""
    cmd = args["command"]
    if isinstance(cmd, (list, tuple)):
        cmd = " ".join(str(c) for c in cmd)
    code, out, err = ctx.run(["/bin/bash", "-c", str(cmd)])
    if code == 127:
        err = (err or "") + " (command not found — check the name)"
    return {
        "ok": code == 0,
        "exit_code": code,
        "stdout": out[:MAX_OUT],
        "stderr": err[:MAX_OUT],
    }


def read_file(ctx: ToolContext, args: dict) -> dict:
    p = _tool_path(args["path"])
    if not _inside_allowed(p):
        return {"ok": False, "error": "path_outside_home"}
    if not p.is_file():
        return {"ok": False, "error": f"file_not_found: {args['path']} "
                                      f"(looked at {p})"}
    text = p.read_text(errors="replace")
    return {"ok": True, "content": text[:4000], "truncated": len(text) > 4000,
            "path": str(p)}


def write_file(ctx: ToolContext, args: dict) -> dict:
    p = _tool_path(args["path"])
    if not _inside_allowed(p):
        return {"ok": False, "error": "path_outside_home"}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(args["content"])
    return {"ok": True, "path": str(p), "chars": len(args["content"])}


def list_dir(ctx: ToolContext, args: dict) -> dict:
    p = _tool_path(args["path"])
    if not _inside_allowed(p):
        return {"ok": False, "error": "path_outside_home"}
    if not p.is_dir():
        return {"ok": False, "error": f"dir_not_found: {args['path']} "
                                      f"(looked at {p})"}
    entries = sorted(
        [
            (e.name + "/" if e.is_dir() else e.name)
            for e in p.iterdir()
        ][:200]
    )
    return {"ok": True, "entries": entries, "count": len(entries)}


def clipboard_write(ctx: ToolContext, args: dict) -> dict:
    if ctx.backend == "wayland":
        cmd = ["wl-copy"]
    else:
        cmd = ["xclip", "-selection", "clipboard"]
    # text goes via stdin in the real runner; the fake runner records argv only,
    # so we pass the text as a trailing arg record in state for testing.
    ctx.state["last_clipboard"] = args["text"]
    code, out, err = ctx.run(cmd)
    if code != 0:
        return {"ok": False, "error": f"clipboard write failed: {err.strip()[:120]}"}
    return {"ok": True, "chars": len(args["text"])}


def clipboard_read(ctx: ToolContext, args: dict) -> dict:
    if ctx.backend == "wayland":
        cmd = ["wl-paste", "--no-newline"]
    else:
        cmd = ["xclip", "-selection", "clipboard", "-o"]
    code, out, err = ctx.run(cmd)
    if code != 0:
        return {"ok": False, "error": f"clipboard read failed: {err.strip()[:120]}"}
    return {"ok": True, "content": out[:2000]}


def volume_get(ctx: ToolContext, args: dict) -> dict:
    code, out, err = ctx.run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
    if code != 0:
        return {"ok": False, "error": f"pactl failed: {err.strip()[:120]}"}
    import re

    m = re.search(r"(\d+)%", out)
    if not m:
        return {"ok": False, "error": f"could not parse pactl output: {out[:100]}"}
    return {"ok": True, "volume": int(m.group(1))}


def volume_set(ctx: ToolContext, args: dict) -> dict:
    vol = max(0, min(100, args["percent"]))
    code, out, err = ctx.run(
        ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{vol}%"]
    )
    if code != 0:
        return {"ok": False, "error": f"pactl failed: {err.strip()[:120]}"}
    return {"ok": True, "volume": vol}


def battery_status(ctx: ToolContext, args: dict) -> dict:
    base = Path("/sys/class/power_supply")
    if not base.is_dir():
        return {"ok": False, "error": "no_battery"}
    for bat in sorted(base.glob("BAT*")):
        cap_f = bat / "capacity"
        stat_f = bat / "status"
        if cap_f.is_file() and stat_f.is_file():
            return {
                "ok": True,
                "battery": bat.name,
                "percent": int(cap_f.read_text().strip() or 0),
                "status": stat_f.read_text().strip(),
            }
    return {"ok": False, "error": "no_battery"}


def register_system_tools(registry) -> None:
    registry.register(
        "run_command",
        "Run a shell command (full bash syntax: pipes, &&, quotes allowed) "
        "and return stdout/stderr. Use when other tools cannot do it.",
        {
            "type": "object",
            "properties": {
                "command": {"type": "string", "minLength": 1, "maxLength": 500}
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        run_command,
        dangerous=True,
    )
    registry.register(
        "read_file",
        "Read a text file. Relative paths resolve against the app's "
        "working directory first, then your home directory.",
        {
            "type": "object",
            "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 300}},
            "required": ["path"],
            "additionalProperties": False,
        },
        read_file,
    )
    registry.register(
        "write_file",
        "Write (or overwrite) a text file. Relative paths resolve against "
        "the app's working directory first, then your home directory.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 300},
                "content": {"type": "string", "maxLength": 20000},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        write_file,
        dangerous=True,
    )
    registry.register(
        "list_dir",
        "List entries of a directory. Relative paths resolve against the "
        "app's working directory first, then your home directory.",
        {
            "type": "object",
            "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 300}},
            "required": ["path"],
            "additionalProperties": False,
        },
        list_dir,
    )
    registry.register(
        "clipboard_write",
        "Put text on the clipboard.",
        {
            "type": "object",
            "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 5000}},
            "required": ["text"],
            "additionalProperties": False,
        },
        clipboard_write,
    )
    registry.register(
        "clipboard_read",
        "Read the clipboard text. No arguments.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        clipboard_read,
    )
    registry.register(
        "volume_get",
        "Get the current speaker volume percentage. No arguments.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        volume_get,
    )
    registry.register(
        "volume_set",
        "Set speaker volume. Values over 100 are clamped to 100.",
        {
            "type": "object",
            "properties": {"percent": {"type": "integer", "minimum": 0, "maximum": 1000}},
            "required": ["percent"],
            "additionalProperties": False,
        },
        volume_set,
    )
    registry.register(
        "battery_status",
        "Check the laptop battery charge and charging state. No arguments.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        battery_status,
    )
