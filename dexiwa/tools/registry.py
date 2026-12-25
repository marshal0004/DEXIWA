"""Tool registry and dispatch with guardrail.

Contract (spec, checked by tests/test_tools.py):
- Registry.register(name, description, schema, dangerous, run) stores a tool.
- tool_names() returns sorted names; schemas() returns OpenAI-style
  {"type":"function","function":{...}} defs ready for Ollama `tools`.
- dispatch(ctx, name, args):
    * unknown name  -> {"ok": False, "error": "unknown_tool: <name>"}
    * schema fail   -> {"ok": False, "error": "invalid_args: <why>"}
    * dangerous and ctx.confirm(...) False -> {"ok": False, "error": "denied_by_user"}
    * otherwise     -> run(ctx, args) result (never raises; runner errors are
      caught and returned as {"ok": False, "error": "..."}).
- The guardrail ALWAYS runs before confirm(): regex patterns for rm -rf,
  sudo, dd, mkfs, shutdown, fork bombs etc. match the serialized args and
  return {"ok": False, "error": "blocked_by_guardrail: <pattern>"}.
- ToolContext(run, confirm, backend) is pure dependency injection:
  run(cmd: list[str]) -> (code, stdout, stderr); confirm(question) -> bool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .validator import validate

# Patterns checked against the *serialized* argument dict of every dispatch.
DESTRUCTIVE_PATTERNS = [
    r"\brm\s+(-[a-z]+\s+)*-?[rf]",      # rm -rf style deletions
    r"\bsudo\b",
    r"\bdd\s+if=",
    r"\bmkfs\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bfdisk\b|\bparted\b|\bgparted\b",
    r"\bcurl\b[^|]*\|\s*(ba)?sh",      # pipe download into shell
    r"\bwget\b[^|]*\|\s*(ba)?sh",
    r":\(\)\s*\{.*\};\s*:",             # fork bomb
    r">\s*/dev/sd[a-z]",
    r"\bchmod\s+-R\s+777\b",
    r"\bmv\s+/\S*\s+/",                # mv at filesystem root
]
_GUARD = [re.compile(p) for p in DESTRUCTIVE_PATTERNS]


@dataclass
class ToolContext:
    """Everything a tool may touch. Injected — no globals, no direct subprocess.

    spawn (2026-12-25, RC-1): detached process launcher for GUI apps.
    ctx.run(cmd) BLOCKS until the command exits — correct for `scrot`,
    `pactl`, `bash -c` one-shots, and WRONG for app launching (a browser
    never exits; the 15s timeout then killed/failed it: live log "open
    firefox" -> "That failed, meow."). Tools that launch apps call
    ctx.spawn(argv) -> {"ok", "pid"} (Popen, start_new_session, DEVNULL fds
    — the opensky/localdive pattern: opensky app/linux.js:127-135,
    localdive actions/apps.py:69-88) and then check liveness themselves."""

    run: Callable[[list], tuple[int, str, str]]
    confirm: Callable[[str], bool]
    backend: str = "unknown"  # "x11" | "wayland" | "headless"
    state: dict = field(default_factory=dict)
    spawn: Callable[[list], dict] | None = None


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    run: Callable[[ToolContext, dict], dict]
    dangerous: bool = False


class Registry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, name, description, schema, run, dangerous=False):
        self.tools[name] = Tool(name, description, schema, run, dangerous)

    def tool_names(self) -> list[str]:
        return sorted(self.tools)

    def schemas(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.schema,
                },
            }
            for t in sorted(self.tools.values(), key=lambda t: t.name)
        ]

    def guardrail_hit(self, args: dict) -> str | None:
        import json

        blob = json.dumps(args, ensure_ascii=False)
        for pattern in DESTRUCTIVE_PATTERNS:
            if re.search(pattern, blob):
                return pattern
        return None

    def dispatch(self, ctx: ToolContext, name: str, args: dict | None) -> dict:
        tool = self.tools.get(name)
        if tool is None:
            return {"ok": False, "error": f"unknown_tool: {name}"}
        args = args if isinstance(args, dict) else {}
        ok, why = validate(args, tool.schema)
        if not ok:
            return {"ok": False, "error": f"invalid_args: {why}"}
        hit = self.guardrail_hit(args)
        if hit:
            return {"ok": False, "error": f"blocked_by_guardrail: {hit}"}
        if tool.dangerous and not ctx.confirm(
            f"DEXIWA wants to run '{name}' with {args}. Allow?"
        ):
            return {"ok": False, "error": "denied_by_user"}
        try:
            return tool.run(ctx, args)
        except Exception as e:  # tools must never raise out of dispatch
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
