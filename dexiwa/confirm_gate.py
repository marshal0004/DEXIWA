"""The thread-safe YES/NO gate behind the island confirm (Session C).

The 2026-12-29 gap: the confirm gate was TERMINAL-ONLY —
``main.py _default_confirm`` does ``input("[confirm] ... [y/N]")``, so a
voice-only session (no terminal in sight, the user across the room) could
never approve a dangerous tool; it just wedged the agent worker until
stdin answered. Session C closes it: the ask goes to the ISLAND (the
pill the user actually sees) with YES/NO chips, and ANY lane can answer:

- the ISLAND click (cat.py StatusIsland.mousePressEvent -> events)
- the VOICE (``"yes"`` / ``"no"`` in on_text, island.is_yes/is_no)
- the TERMINAL (the same on_text lane — typing ``y`` in the you> prompt)
- nobody -> auto-No at the TTL (the safe default, cua's dialog timeout)

Thread model: ``ask()`` runs on the AGENT WORKER thread (tools are
dispatched there); the answers arrive on the Qt UI thread or the
mic/stdin threads. One lock + one Event make that safe. The pure ask
STATE (what the pill renders) is island.py's ConfirmState; this gate is
only the waiting half — the caller shows the island ask BEFORE calling
``ask()``.

Contract (tests/test_confirm_gate.py; no Qt, no GUI):
- ask(question) blocks, returns True/False; False after the timeout.
- answer(yes) is idempotent-safe: a second answer returns False and
  changes nothing (a late click after the gate closed).
- answer() BEFORE ask() returns False (a stray click, no question open).
- pending() is the question currently open, else None.
- is_yes/is_no sets live in island.py (shared by voice + terminal).
"""

from __future__ import annotations

import threading

from .island import CONFIRM_TTL_S

#: UI grace on top of the visible TTL: the island drains to 0 at the TTL;
#: the gate gives the paint+click a second before it closes the ask.
GRACE_S = 1.0


class ConfirmGate:
    """ask() blocks the worker thread; answer() unblocks it from any thread."""

    def __init__(self, timeout_s: float = CONFIRM_TTL_S):
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._question: str | None = None
        self._answered = threading.Event()
        self._result = False

    def ask(self, question: str, timeout_s: float | None = None) -> bool:
        """Open the ask and block for the answer. Timeout -> False (No)."""
        timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        with self._lock:
            self._question = str(question or "allow this?")
            self._result = False
            self._answered.clear()
        self._answered.wait(timeout + GRACE_S)
        with self._lock:
            self._question = None
            return bool(self._result)

    def answer(self, yes: bool) -> bool:
        """Answer the open ask. True iff an ask was actually open."""
        with self._lock:
            if self._question is None:
                return False   # late click / stray key: nothing pending
            self._result = bool(yes)
        self._answered.set()
        return True

    def pending(self) -> str | None:
        """The question waiting for an answer right now, else None."""
        with self._lock:
            return self._question
