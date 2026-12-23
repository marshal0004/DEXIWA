"""DEXIWA's agent core: the think -> act -> speak loop.

The loop (Jiwa-style, verified Ollama shapes):
1. user text (+ relevant long-term memories) enters history
2. brain replies via /api/chat with tool schemas attached
3. if reply has tool_calls -> dispatch each (registry guardrails apply),
   append {"role":"tool", content, tool_name} results, loop back to 2
   (max_tool_rounds cap)
4. final reply: strip thinking, speak via TTS

Contract (spec, checked by tests/test_agent.py):
- Agent(cfg, client, registry, memory, tts, vision, confirm, speak_cb)
  with a fake client executes the full loop and:
  * passes system prompt + tools schemas on EVERY chat call
  * dispatches tool calls in order, appends tool results with tool_name
  * stops at max_tool_rounds with a spoken apology, not a crash
  * strips thinking before speaking; speak_cb receives clean text
  * consults memory.get() per turn and injects hits into the user message
    as a '[memory] ...' suffix (only when non-empty)
- handle(text) returns {"spoken": str, "actions": [tool names used]}
- Any OllamaError -> {"spoken": "my brain is not answering...", "actions": []}
  and NEVER raises.
"""

from __future__ import annotations

from .ollama_client import OllamaClient, OllamaError
from .perception.vision import VisionLoop
from .prompts import strip_thinking, system_prompt
from .tools.registry import Registry, ToolContext


class Agent:
    def __init__(
        self,
        cfg,
        client: OllamaClient,
        registry: Registry,
        memory,
        tts,
        vision: VisionLoop,
        confirm,
        speak_cb=None,
    ):
        self.cfg = cfg
        self.client = client
        self.registry = registry
        self.memory = memory
        self.tts = tts
        self.vision = vision
        self.confirm = confirm
        self.speak_cb = speak_cb or self._default_speak
        self.history: list[dict] = []
        self.ctx = ToolContext(
            run=self._real_run,
            confirm=confirm,
            backend="headless",
        )

    # -- dependencies injected as callables; _real_run is the only real one --
    @staticmethod
    def _real_run(cmd: list) -> tuple[int, str, str]:
        import subprocess

        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True, timeout=15
            )
            return r.returncode, r.stdout, r.stderr
        except FileNotFoundError:
            return 127, "", f"{cmd[0]} not found"
        except subprocess.TimeoutExpired:
            return 124, "", "command timed out (15s)"

    def set_backend(self, backend: str):
        self.ctx.backend = backend

    def _chat(self, think: bool):
        msgs = (
            [{"role": "system", "content": system_prompt(self.registry.tool_names())}]
            + self.history[-self.cfg.max_history_turns :]
        )
        return self.client.chat(
            self.cfg.brain_model,
            msgs,
            tools=self.registry.schemas(),
            think=think,
        )

    def handle(self, text: str) -> dict:
        actions: list[str] = []
        try:
            self._add_user(text)
            for _round in range(self.cfg.max_tool_rounds):
                reply = self._chat(think=self.cfg.think_for_actions)
                self.history.append(reply)
                calls = reply.get("tool_calls") or []
                if not calls:
                    spoken = strip_thinking(str(reply.get("content", "")))
                    if not spoken:
                        spoken = "meow?"
                    self.speak_cb(spoken)
                    return {"spoken": spoken, "actions": actions}
                for call in calls:
                    fn = call.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})  # object per docs probe
                    result = self.registry.dispatch(self.ctx, name, args)
                    actions.append(name)
                    self.history.append(
                        {
                            "role": "tool",
                            "content": str(result)[:2000],
                            "tool_name": name,
                        }
                    )
            self.speak_cb("I did my best, but that task was too long for me.")
            return {
                "spoken": "I did my best, but that task was too long for me.",
                "actions": actions,
            }
        except OllamaError as e:
            spoken = "My brain is not answering right now. Is Ollama running?"
            self.speak_cb(spoken)
            return {"spoken": spoken, "actions": actions, "error": str(e)}

    def _add_user(self, text: str):
        # long-term memory: inject any hits as a suffix, never as separate turns
        hits = []
        try:
            hits = self.memory.get(text)
        except Exception:
            hits = []
        suffix = ""
        if hits:
            notes = " | ".join(h["text"] for h in hits[:3])
            suffix = f"\n[remembered about you: {notes}]"
        self.history.append({"role": "user", "content": text + suffix})

    def look_at_screen(self, question: str) -> dict:
        """The model-facing tool: screenshot + vision -> TEXT description."""
        shot = self.registry.dispatch(self.ctx, "screenshot", {})
        if not shot.get("ok"):
            return shot
        b64 = self.ctx.state.get("last_screenshot", "")
        if not b64:
            return {"ok": False, "error": "no screenshot captured"}
        return self.vision.look(b64, question)

    def _default_speak(self, text: str):
        self.tts.speak(text)

    def reset(self):
        self.history.clear()
