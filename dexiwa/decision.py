"""M2 — Decision router: small model first, escalate on low confidence.

Freefall steal (the fast decision split): every request first hits a small
local decision model (Laya/Kev class, ~0.4-0.8B). High confidence ->
act directly and instantly. Low confidence / any doubt -> escalate to the
larger LLM (the existing Agent tool loop). The decision model also declares
which model lanes the request needs (llm / vision), which drives the 2-slot
manager (M3).

Contract (spec, checked by tests/test_fastpath.py):
- DecisionRouter(client, decision_model, tool_names, threshold, max_words).
- decide(text) NEVER raises; returns a dict with at least:
    {"route": "act"|"escalate", "confidence": float, "reason": str}
  and for route "act" also {"tool": str, "args": dict}.
- Safe defaults: any parse failure, missing JSON, unknown tool, invalid
  args, over-long input, or a client error -> route "escalate" (never act
  on garbage). The small model can only pick tools from tool_names and
  only safe (non-dangerous) tools; dangerous work always escalates.
- route "act" results are still dispatched via Registry.dispatch, so the
  guardrail still applies.
"""

from __future__ import annotations

import json
import re

from .ollama_client import OllamaClient, OllamaError
from .tools.registry import Registry

# Tools the fast path may never execute directly (destructive-class).
_ACT_DENYLIST = {"run_command", "write_file", "close_window"}

# Vision tools are NEVER single-shot-able on the decision lane, regardless
# of what the model declares in `needs`: seeing requires the VLM+LLM loop
# (live-verified: qwen3:0.6b picks look_at_screen without vision in needs).
_VISION_TOOL_DENYLIST = {"look_at_screen", "read_screen", "vision_loop"}

# Content-creation requests ALWAYS belong to the big brain, no matter how
# confident the small model is (live-verified failure mode: a thinking-off
# router routed "write me a poem" to type_text). Deterministic code veto,
# not a prompt hope.
_CONTENT_CREATION = [
    r"\bpoem\b", r"\bpoetry\b", r"\bstory\b", r"\bessay\b", r"\bjoke\b",
    r"\bsong\b", r"\bsummary\b", r"\bsummariz", r"\bwrite me\b",
    r"\bcompose\b", r"\bparaphrase\b", r"\btranslate\b",
]
_CREATION_RX = [re.compile(p, re.IGNORECASE) for p in _CONTENT_CREATION]


def _creation_veto(text: str) -> bool:
    return any(rx.search(text) for rx in _CREATION_RX)

_PROMPT = (
    "You are the fast decision module of a desktop cat assistant. "
    "Given the user request, reply with ONLY a JSON object: "
    '"confidence": <number 0.0-1.0>, "tool": <tool name or null>, '
    '"args": <object or null>, "needs": <array with any of "llm","vision">. '
    "Rules: use a tool ONLY if it is in the allowed list and the request maps "
    "to it exactly. If the request is ambiguous, chatty, multi-step, asks to "
    'create or generate content (poem, story, answer, summary), or needs '
    'reasoning, set tool=null and include "llm" in needs. type_text means '
    "typing literal text into the focused window — never use it for composing "
    'content. If it needs to see the screen, include "vision" in needs. '
    "A request that names an allowed tool's job clearly gets confidence 0.9+. "
    "Only drop below 0.75 when the mapping is genuinely unclear.\n"
    "Examples:\n"
    'Request "open firefox" -> {{"confidence": 0.95, "tool": "open_app", '
    '"args": {{"app": "firefox"}}, "needs": []}}\n'
    'Request "set volume to 30" -> {{"confidence": 0.95, "tool": "volume_set", '
    '"args": {{"percent": 30}}, "needs": []}}\n'
    'Request "what is my battery" -> {{"confidence": 0.95, "tool": "battery_status", '
    '"args": {{}}, "needs": []}}\n'
    'Request "what is the meaning of life" -> {{"confidence": 0.1, "tool": null, '
    '"args": null, "needs": ["llm"]}}\n'
    'Request "what does my screen show" -> {{"confidence": 0.2, "tool": null, '
    '"args": null, "needs": ["vision", "llm"]}}\n'
    "Allowed tools: {tools}\nRequest: {text}"
)


def _parse_decision(raw: str) -> dict | None:
    """Pull the decision JSON out of a model reply; None when absent/broken."""
    try:
        text = str(raw or "").strip()
        # strip code fences and any thinking block
        text = re.sub(r"```(?:json)?|```", " ", text)
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        d = json.loads(m.group(0))
        if not isinstance(d, dict) or "confidence" not in d:
            return None
        conf = d["confidence"]
        if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
            return None
        d["confidence"] = float(conf)
        return d
    except Exception:
        return None


class DecisionRouter:
    def __init__(
        self,
        client: OllamaClient,
        decision_model: str,
        registry: Registry,
        threshold: float = 0.75,
        max_words: int = 25,
        enabled: bool = True,
        keep_alive: str = "30m",
    ):
        self.client = client
        self.model = decision_model
        self.registry = registry
        self.threshold = threshold
        self.max_words = max_words
        self.enabled = enabled
        self.keep_alive = keep_alive  # router is tiny: keep it WARM, no cold reloads
        self.lane = "decision"  # this module itself runs on the decision lane

    def decide(self, text: str) -> dict:
        """Classify a request. Never raises; defaults to escalate."""
        if not self.enabled:
            return {"route": "escalate", "confidence": 0.0,
                    "reason": "router_disabled"}
        t = str(text or "").strip()
        if not t:
            return {"route": "escalate", "confidence": 0.0, "reason": "empty"}
        if len(t.split()) > self.max_words:
            return {"route": "escalate", "confidence": 0.0,
                    "reason": "too_long_for_fast_path"}
        if _creation_veto(t):
            # deterministic: content creation is big-brain work, always
            return {"route": "escalate", "confidence": 0.0,
                    "reason": "content_creation_llm_only",
                    "needs": ["llm"]}
        try:
            msg = self.client.chat(
                self.model,
                [{"role": "user", "content": _PROMPT.format(
                    tools=", ".join(self._allowed_tools()), text=t[:400])}],
                think=False,
                keep_alive=getattr(self, "keep_alive", "30m"),
            )
        except OllamaError as e:
            return {"route": "escalate", "confidence": 0.0,
                    "reason": f"decision_model_unavailable: {e}"[:120]}
        d = _parse_decision(msg.get("content", ""))
        if d is None:
            return {"route": "escalate", "confidence": 0.0,
                    "reason": "unparseable_decision"}
        needs = d.get("needs") or []
        needs = [n for n in needs if n in ("llm", "vision")]
        # Architecture rule: vision tasks belong to the VLM+LLM loop (the
        # brain reasons over screenshot->VLM descriptions, possibly across
        # several rounds, Jiwa/Freefall style). The decision model may NEVER
        # single-shot a vision tool: seeing is multi-round reasoning.
        if "vision" in needs:
            return {"route": "escalate", "confidence": d["confidence"],
                    "reason": "needs_vision_llm_loop", "needs": needs}
        tool = d.get("tool")
        args = d.get("args")
        if d["confidence"] < self.threshold or tool is None:
            return {"route": "escalate", "confidence": d["confidence"],
                    "reason": "low_confidence" if tool is None
                    else "below_threshold", "needs": needs}
        if tool in _ACT_DENYLIST:
            return {"route": "escalate", "confidence": d["confidence"],
                    "reason": f"tool_dangerous: {tool}", "needs": needs}
        if tool in _VISION_TOOL_DENYLIST:
            # deterministic: seeing is multi-round brain work
            return {"route": "escalate", "confidence": d["confidence"],
                    "reason": "vision_tool_needs_llm_loop",
                    "needs": sorted(set(needs + ["vision"]))}
        if tool not in self._allowed_tools():
            return {"route": "escalate", "confidence": d["confidence"],
                    "reason": f"tool_not_allowed: {tool}", "needs": needs}
        if not isinstance(args, dict):
            # small models often emit args as a JSON string; parse once,
            # and if that fails treat as unparseable (escalate, never guess)
            if isinstance(args, str) and args.strip():
                try:
                    args = json.loads(args)
                except Exception:
                    return {"route": "escalate", "confidence": d["confidence"],
                            "reason": "unparseable_args", "needs": needs}
            if not isinstance(args, dict):
                args = {}
        # schema-validate BEFORE acting: a wrong-typed arg must escalate,
        # not fail inside dispatch after the fast lane claimed a win
        ok, why = _validate_args(self.registry, tool, args)
        if not ok:
            return {"route": "escalate", "confidence": d["confidence"],
                    "reason": f"invalid_args: {why}", "needs": needs}
        return {"route": "act", "confidence": d["confidence"],
                "tool": tool, "args": args, "needs": needs,
                "reason": "high_confidence"}

    def _allowed_tools(self) -> set:
        """Fast path may only use non-dangerous registered tools."""
        try:
            return {
                name for name, tool in self.registry.tools.items()
                if not tool.dangerous
            }
        except Exception:
            return set()


def _validate_args(registry: Registry, tool_name: str, args: dict) -> tuple[bool, str]:
    """Schema-check fast-path args before acting; returns (ok, why)."""
    from .tools.validator import validate

    tool = registry.tools.get(tool_name)
    if tool is None:
        return False, f"unknown_tool: {tool_name}"
    try:
        return validate(args, tool.schema)
    except Exception as e:
        return False, f"validator_error: {e}"
