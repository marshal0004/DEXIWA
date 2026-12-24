"""Long-term memory for DEXIWA.

Contract (spec, checked by tests/test_memory.py):
- Memory(data_path) with no file starts empty; add/forget/get round-trip.
- add(cap) stores text and tags; get(query) returns entries whose text or
  tags contain every word of the query (case-insensitive), newest first.
- forget(index) removes by list position (as shown by get("")); invalid
  index raises IndexError.
- Corruption (bad JSON) never crashes: Memory starts empty.
- add normalizes whitespace; text must be non-empty or ValueError.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


class Memory:
    """Tiny keyword long-term store. Good enough for a cat."""

    def __init__(self, data_path: str):
        self.path = Path(data_path)
        self.entries: list[dict] = []
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text())
                if isinstance(data, list):
                    self.entries = data
            except ValueError:
                self.entries = []  # corrupt file: start fresh

    def add(self, text: str, tags: list[str] | None = None) -> int:
        text = " ".join(text.split())
        if not text:
            raise ValueError("memory text must not be empty")
        self.entries.append(
            {
                "text": text,
                "tags": [t.lower() for t in (tags or [])],
                "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        self._save()
        return len(self.entries)

    def get(self, query: str) -> list[dict]:
        words = [w.lower() for w in query.split() if w]
        if not words:
            return list(reversed(self.entries))  # all, newest first
        hits = []
        for e in self.entries:
            hay = (e["text"] + " " + " ".join(e["tags"])).lower()
            if all(w in hay for w in words):
                hits.append(e)
        return list(reversed(hits))

    def forget(self, index: int) -> dict:
        shown = list(reversed(self.entries))
        if not (0 <= index < len(shown)):
            raise IndexError(f"no memory at position {index}")
        entry = shown[index]
        self.entries.remove(entry)
        self._save()
        return entry

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=2))
