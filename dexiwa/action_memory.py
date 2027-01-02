"""v27 — the action ledger: what the cat did, and what it left open.

DONORS:
- localdive (Apache-2.0) src/localdive/agent/history.py:48-80
  `recorded_task()` -- one JSONL line per task {time, mode, goal, app, ok,
  steps, summary}; `recent_text()` :175-179 feeds the last 3 into the
  prompt as "a record, not instructions".
- NOCA (Apache-2.0) agent/src/noca_agent/ledger.py:1-10 -- "Models see a
  ledger instead of raw observation dumps: each step's outcome, the state
  it left, the facts it recorded" + executor.py:905-916 `terminate(state=
  ..., facts=...)`: "state: what this step left on the target for later
  steps (open applications, windows, files, pages)".
- DeskDive (MIT OR Apache-2.0) crates/deskdive-adapters/src/memory.rs
  Blackboard{objective, last_effect, intended_next_move} -- the compact
  "what my last action did" field.

THE 2027-01-03 LIVE ROOT CAUSE (the user's own words): "i think dexiwa
dont have any memmory also as it dont kwow its last action what it open,
what current open". The live log proves it: 'play that song you opened
just' -> the brain re-asked look_at_screen + screenshot + list_windows
(3 cloud rounds, 40 s) to learn what IT had opened itself. The old
memory.py is a keyword store for USER facts, not an action ledger; this
module is the missing half.

Design:
    ActionLedger(path)            JSONL, one line per tool dispatch
    .record(tool, args, result)   never raises; brief one-line outcome
    .recap(limit=10)              the compact session state injected
                                   into the system prompt every turn:
                                   "- 14:32 opened firefox (ok)"
                                   "- 14:35 web_search 'kalyani song' ->
                                     youtube.com/results?..."
                                   "- last action: click ... via element"
    .last_line()                  the single most recent line (the
                                   Blackboard's last_effect)
    .state_line()                 what is OPEN right now, derived from
                                   the ledger: apps opened, urls searched
                                   or opened, windows listed -- the
                                   NOCA terminate(state=...) handoff.

The recap is BOUNDED (10 lines) so the 2B planner pays ~150 tokens for
session awareness instead of re-deriving it with cloud rounds.

Purity: stdlib only; corrupt/missing files start empty (the memory.py
law); recording never raises (a memory failure must never kill a tool).
"""

from __future__ import annotations

import json
import os
import time


def _brief(tool: str, args: dict, result: dict) -> str:
    """One line for the ledger: what the tool DID, not what it returned."""
    ok = bool(result.get("ok")) if isinstance(result, dict) else False
    a = args if isinstance(args, dict) else {}
    if tool == "open_app":
        app = str(a.get("app", "") or "?")
        pid = (result or {}).get("pid") if isinstance(result, dict) else None
        return f"opened {app}" + (f" (pid {pid})" if pid else "")
    if tool in ("web_search", "open_url"):
        url = str((result or {}).get("url") or a.get("query", "") or "?")
        q = str(a.get("query", "") or "")
        return (f"web_search '{q}' -> {url}" if q else f"opened {url}"
                ) + ("" if ok else " (failed)")
    if tool in ("uitars_click", "look_and_click", "click", "click_element",
                "dexter_click"):
        target = str(a.get("target") or a.get("name") or "?")
        via = str((result or {}).get("via", "") or "")
        clicked = (result or {}).get("clicked") or (result or {}).get("x")
        where = f" at {list(clicked)}" if isinstance(clicked, (list, tuple)) \
            else ""
        return f"clicked '{target}'{where}" + (f" via {via}" if via else "") \
            + ("" if ok else " (failed)")
    if tool in ("type_text", "type_into_element"):
        text = str(a.get("text", "") or "")
        shown = text if len(text) <= 24 else text[:21] + "..."
        return f"typed '{shown}'" + ("" if ok else " (failed)")
    if tool == "press_key":
        return f"pressed {a.get('combo', '?')}"
    if tool == "scroll":
        return f"scrolled dy={a.get('dy', '?')}"
    if tool == "list_windows":
        wins = (result or {}).get("windows") or []
        names = [str(w.get("title", "?"))[:24] for w in wins
                 if isinstance(w, dict)][:6]
        return f"windows open: {', '.join(names)}" if names else "no windows"
    if tool == "activate_window":
        return f"focused window {(result or {}).get('activated', '?')}"
    if tool == "look_at_screen":
        d = str((result or {}).get("description", "") or "")[:80]
        return f"looked: {d}"
    if tool in ("screenshot",):
        return "took a screenshot"
    if not ok:
        err = str((result or {}).get("error", "") or "")[:80]
        return f"{tool} failed: {err}"
    return f"{tool} (ok)"


class ActionLedger:
    """The JSONL action ledger. Every method never raises."""

    def __init__(self, path: str, limit: int = 400):
        self.path = os.path.expanduser(str(path or "") or
                                       "~/.local/share/dexiwa/actions.jsonl")
        self.limit = int(limit)
        self._lines: list[dict] = []
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self._lines.append(json.loads(line))
                    except ValueError:
                        continue
        except OSError:
            self._lines = []

    def record(self, tool: str, args, result) -> None:
        try:
            entry = {
                "ts": time.strftime("%H:%M:%S"),
                "tool": str(tool or "?")[:32],
                "brief": _brief(str(tool or "?"),
                                args if isinstance(args, dict) else {},
                                result if isinstance(result, dict) else {}),
            }
            self._lines.append(entry)
            if len(self._lines) > self.limit:
                self._lines = self._lines[-self.limit:]
            directory = os.path.dirname(self.path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass  # a ledger failure must never kill a tool dispatch

    def recap(self, limit: int = 10) -> str:
        """The system-prompt session state block ("" when empty)."""
        if not self._lines:
            return ""
        lines = [f"- {e.get('ts', '?')} {e.get('brief', '')}"
                 for e in self._lines[-int(limit):]]
        head = "What you already did this session (most recent last):"
        return head + "\n" + "\n".join(lines)

    def state_line(self) -> str:
        """NOCA terminate(state=...): what is open NOW, from the ledger."""
        apps, urls = [], []
        for e in self._lines:
            brief = str(e.get("brief", ""))
            tool = str(e.get("tool", ""))
            if tool == "open_app" and brief.startswith("opened "):
                apps.append(brief[7:].split(" (pid")[0].strip())
            elif "web_search" in brief and "->" in brief:
                urls.append(brief.split("->", 1)[1].strip().split()[0])
        bits = []
        if apps:
            seen: list[str] = []
            for a in reversed(apps):
                if a not in seen:
                    seen.append(a)
            bits.append("apps you opened: " + ", ".join(seen[-4:]))
        if urls:
            bits.append("last web page: " + urls[-1])
        if not bits:
            return ""
        return "Current state: " + "; ".join(bits) + "."

    def last_line(self) -> str:
        """The Blackboard's last_effect: one line for the tool result."""
        if not self._lines:
            return ""
        e = self._lines[-1]
        return f"{e.get('ts', '?')} {e.get('brief', '')}"
