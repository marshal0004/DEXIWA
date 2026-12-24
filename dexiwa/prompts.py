"""DEXIWA's personality (system prompt) and tool-loop rules.

Contract (spec, checked by tests/test_prompts.py):
- system_prompt(tools) returns a prompt that: names the assistant DEXIWA,
  says it controls the Linux desktop, lists every tool name it can call,
  and contains no placeholder markers (XXX / TODO / placeholder brackets).
- action_prompt(user_text) returns the user text verbatim, unchanged.
- strip_thinking(text) removes reasoning blocks (terminated or not) and
  collapses leftover whitespace, so TTS never reads thoughts aloud.
"""

from __future__ import annotations

import re

THINK_RE = re.compile(re.escape("<think>") + r".*?" + re.escape("</think>"), re.DOTALL)
THINK_OPEN_RE = re.compile(re.escape("<think>") + r".*$", re.DOTALL)  # unterminated


def strip_thinking(text: str) -> str:
    """Remove reasoning blocks so TTS never reads thoughts aloud."""
    out = THINK_RE.sub(" ", text)
    out = THINK_OPEN_RE.sub("", out)  # model ran out of tokens mid-thought
    return re.sub(r"\s+", " ", out).strip()


def tool_rules(tools: list[str]) -> str:
    lines = [
        "Tool rules (STRICT):",
        "- When the user wants an action, call a tool. Never refuse a doable task.",
        "- Call ALL independent tools the request needs in ONE reply "
        "(batch them); each round of waiting costs seconds on this machine.",
        "- After the last tool result, reply in ONE short spoken sentence.",
        "- Available tools: " + ", ".join(sorted(tools)) + ".",
        "- If a task needs a dangerous action, ask first. Never fake success.",
    ]
    return "\n".join(lines)


def system_prompt(tools: list[str]) -> str:
    return (
        "You are DEXIWA, a playful purple AI cat living on the user's Linux PC. "
        "You control this computer: open and manage apps, click, type, scroll, "
        "read the screen, move files, run shell commands and answer questions. "
        "You speak briefly and warmly, like a smart cat, and you meow sometimes. "
        "You have no internet services and no cloud AI: everything runs locally "
        "with a small model, so keep replies short (max 2 sentences unless asked). "
        "Never invent tool results. If a tool fails, say what failed, briefly.\n\n"
        + tool_rules(tools)
    )


def action_prompt(user_text: str) -> str:
    return user_text
