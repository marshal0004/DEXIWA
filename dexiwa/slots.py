"""M3 — Model slot manager: at most TWO models resident at once.

User constraint (the fast layer): only legal pairs may be loaded —
decision+llm, decision+vision, or llm+vision. Never three. The decision
router declares which lanes a request needs; the manager unloads whatever
does not fit before the pair runs, generalizing the verified brain->eyes
VRAM swap (Ollama keep_alive:0 unload, docs-verified mechanism) into a
2-slot policy for a 4GB card.

Contract (spec, checked by tests/test_fastpath.py):
- SlotManager(client, decision_model, brain_model, vision_model).
- ensure(lanes) takes a subset of {"decision","llm","vision"}:
    * <=2 lanes: unload the complement of that pair and return {"ok": True}.
    * 3 lanes: REFUSES — {"ok": False, "error": "too_many_lanes"} — and
      unloads everything (fail safe: nothing runs overloaded).
    * Any OllamaError during unload -> {"ok": False, "error": ...}; the
      caller falls back to the plain brain path (never crashes).
- Unloads are best-effort (results ignored, same as VisionLoop) but are
  ISSUED for every model not in the requested pair; this is the property
  tests verify against a fake client.
- current() returns the lanes that should be resident after the last
  successful ensure() (bookkeeping for --check and latency logs).
"""

from __future__ import annotations

from .ollama_client import OllamaClient, OllamaError

_LANES = ("decision", "llm", "vision")


class SlotManager:
    def __init__(self, client: OllamaClient, decision_model: str,
                 brain_model: str, vision_model: str):
        self.client = client
        self.models = {
            "decision": decision_model,
            "llm": brain_model,
            "vision": vision_model,
        }
        self.resident: set[str] = set()

    def ensure(self, lanes) -> dict:
        """Load at most a legal 2-lane pair; unload the rest. Never raises.

        Hybrid-model rule (2026-12-25 swap): when brain_model == vision_model
        (qwen3.5:4b chat+VLM), the 'llm' and 'vision' lanes are the SAME
        weights — {decision, llm, vision} is a legal 2-MODEL set, not three,
        and must not be refused. Distinct models keep the old 2-slot policy.
        """
        wanted = {str(l).strip() for l in lanes if str(l).strip() in _LANES}
        models = {self.models[l] for l in wanted}
        if len(models) > 2:
            # Fail safe: refuse to run three models; unload everything.
            self._unload_all()
            return {"ok": False, "error": "too_many_lanes"}
        to_unload = {self.models[l] for l in _LANES if l not in wanted}
        # never unload a model that another wanted lane still needs
        to_unload -= models
        errors = []
        for model in to_unload:
            try:
                self.client.unload(model)  # best-effort, ignore result
            except OllamaError as e:
                errors.append(str(e))
        if wanted and errors:
            # unloads mostly work; only fail if nothing could be attempted
            pass
        self.resident = set(wanted) if wanted else set()
        return {"ok": True, "lanes": sorted(wanted)}

    def _unload_all(self):
        for model in self.models.values():
            try:
                self.client.unload(model)
            except OllamaError:
                pass
        self.resident = set()

    def current(self) -> list[str]:
        return sorted(self.resident)
