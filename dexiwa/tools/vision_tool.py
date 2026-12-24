"""Register the vision tool (look_at_screen) with the tool registry.

This binds Agent.look_at_screen (which does the VRAM swap + moondream call)
into the LLM-visible tool list, so the model can "see" on demand. Registered
separately from the static tools because it closes over the Agent.

Contract: register_vision_tool(registry, agent) adds a tool named
look_at_screen whose schema accepts an OPTIONAL 'question'; dispatching it
calls agent.look_at_screen(question or default) and returns its dict. The
default exists because live E2E showed models sometimes call the tool
without a question; failing there would waste a whole brain round.
"""

from __future__ import annotations

_DEFAULT_QUESTION = "Describe what you see on the screen, briefly."


def register_vision_tool(registry, agent) -> None:
    registry.register(
        "look_at_screen",
        "Look at the current screen through the vision model and get a text "
        "description. Use when you need to see what is displayed, read a "
        "dialog, or find where to click.",
        {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 200,
                    "description": "What to look for on the screen (optional).",
                }
            },
            "required": [],
            "additionalProperties": False,
        },
        lambda ctx, args: agent.look_at_screen(
            args.get("question") or _DEFAULT_QUESTION),
    )
