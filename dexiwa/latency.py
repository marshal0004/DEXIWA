"""M4 — Latency clocks: one JSONL line per request, six timestamps.

Freefall steal (six-clock latency logging): you cannot optimize "feels
slow" without knowing which clock eats the time. Every request logs:
  t0 wake            — request entered handle()
  t1 routed          — grammar + decision model done, route chosen
  t2 model_first     — (llm path only) first brain reply back
  t3 acted           — tool dispatch finished (either path)
  t4 spoken          — speak_cb fired
  plus route, tools used, escalate reason, ok flag.

Contract (spec, checked by tests/test_fastpath.py):
- LatencyLog(path): append(line_dict) writes one JSON line to the file and
  NEVER raises (logging must not break the assistant); write errors are
  swallowed and reported only via the return value.
- record(route, spoke... ) -> builds the six-clock dict from monotonic
  timestamps passed in as a dict; missing clocks are omitted, never faked.
- stopclock() context-free helper returns a zero-point for perf monotonic.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def now() -> float:
    """Monotonic clock zero-point (perf counters for elapsed math)."""
    return time.perf_counter()


class LatencyLog:
    def __init__(self, path: str):
        self.path = Path(path)

    def append(self, line: dict) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            return True
        except Exception:
            return False  # logging must never break the assistant

    def record(self, route: str, clocks: dict, extra: dict | None = None) -> dict:
        """Build one JSONL line from {clock_name: perf_counter_value}."""
        names = ["wake", "routed", "model_first", "acted", "spoken"]
        line: dict = {"route": route, "ts": int(time.time())}
        prev = None
        for name in names:
            if name not in clocks:
                continue  # clock absent (e.g. no model call): skip, never fake
            if prev is not None:
                line[f"{name}_ms"] = round((clocks[name] - clocks[prev]) * 1000, 1)
            else:
                line[f"{name}_ms"] = 0.0
            prev = name
        if extra:
            line.update(extra)
        return line
