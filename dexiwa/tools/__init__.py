"""Tool layer: registry, schema validation, guardrail, dispatch.

Contract (spec, checked by tests/test_tools.py):
- @register(name, schema, dangerous=False) adds a tool; registry.tool_names()
  lists names sorted; registry.schemas() returns OpenAI-style function defs
  usable directly as Ollama `tools` payloads.
- dispatch(name, args) with an unknown name returns
  {"ok": False, "error": "unknown_tool: <name>"}.
- dispatch with args not matching the schema returns
  {"ok": False, "error": "invalid_args: <explanation>"} and NEVER calls run.
- dispatch on a tool flagged dangerous with confirm() returning False returns
  {"ok": False, "error": "denied_by_user"} and NEVER calls run.
- Every result dict has exactly keys {ok, error?, ...tool fields} and tools
  never raise out of dispatch.
- Tool functions receive `ctx` (a ToolContext) — never raw subprocess — so
  tests can inject a fake runner and a fake confirmer.
"""

from __future__ import annotations

from .registry import ToolContext, Registry
from .validator import validate

__all__ = ["ToolContext", "Registry", "ToolResult", "validate"]
