"""The conversation log: everything the cat hears, thinks, does and says.

2026-12-25 v7 — born from the live session where the cat heard SOMETHING,
thought 16 times, spoke "Chinese letters" for 30 seconds, and the terminal
showed none of it: no recognized text, no tool calls, no routes, no errors.
We were blind exactly where it broke.

THE CONTRACT (checked by tests/test_convo.py):
- init_convo(cfg) opens `conversation.txt` in the CWD (or cfg.convo_log)
  and writes a session header. Every later event is one line:
    [HH:MM:SS] TAG   text
  flushed immediately (a ^C loses nothing already written).
- get_convo() returns the active log, or a no-op NULL object when dexiwa
  runs embedded (tests, e2e harnesses) — library callers never crash and
  never write files.
- ECHO policy: the four categories that were previously INVISIBLE —
  YOU (what the mic recognized), TOOL (what command ran, with args and
  outcome), ROUTE (which lane answered, how long), ERR — are echoed to
  the terminal with their tags. CAT/THINK already show as
  "[dexiwa says] ..."/"thinking ...", so they are file-only; PARTIAL,
  BRAIN (raw model output), CONFIRM, MIC, AMBIENT, SYS are file-only
  context for the log you send back for analysis.
- Thread-safe: mic thread, Qt thread and the TTS playback thread all
  log through one lock; multiline text is collapsed to one line so the
  log stays greppable.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

#: categories echoed to the terminal (the ones the terminal never showed)
_ECHO_TAGS = {"YOU", "TOOL", "ROUTE", "ERR"}

#: max chars of args/results/raw kept per line — the file must stay
#: readable; full dumps belong in the tool results, not the conversation
_TRIM = 180

_CONVO_LOG_PATH = "conversation.txt"


def _one_line(text: str, trim: int = _TRIM) -> str:
    """Collapse to one grep-friendly line, trimmed."""
    line = " ".join(str(text).split())
    return line if len(line) <= trim else line[: trim - 1] + "…"


class _NullConvo:
    """The no-op stand-in when dexiwa runs embedded (tests, harnesses)."""

    def you(self, text: str, source: str = "heard") -> None: ...
    def partial(self, text: str) -> None: ...
    def cat(self, text: str) -> None: ...
    def think(self, msg: str) -> None: ...
    def brain(self, raw: str) -> None: ...
    def tool(self, name: str, args, result: dict) -> None: ...
    def confirm(self, question: str, answer: bool) -> None: ...
    def route(self, route: str, seconds: float, actions=None) -> None: ...
    def err(self, text: str) -> None: ...
    def mic(self, text: str) -> None: ...
    def ambient(self, name: str) -> None: ...
    def sys(self, text: str) -> None: ...
    def close(self) -> None: ...


class ConvoLog:
    """One conversation.txt writer. init_convo() creates it."""

    def __init__(self, path: str | Path, echo: bool = True):
        self.path = Path(path)
        self.echo = echo
        self._lock = threading.Lock()
        self._fh = self.path.open("a", encoding="utf-8")
        self._session = time.strftime("%Y-%m-%d %H:%M:%S")
        self._write(
            "SYS",
            f"=== dexiwa session {self._session} (pid {os.getpid()}, "
            f"log {self.path}) ===",
            echo_line=f"conversation log: {self.path}",
        )

    # -- one entry, one line --
    def _write(self, tag: str, text: str, echo_line: str | None = None) -> None:
        stamp = time.strftime("%H:%M:%S")
        try:
            with self._lock:
                self._fh.write(f"[{stamp}] {tag:<5} {_one_line(text, 4000)}\n")
                self._fh.flush()
        except Exception:
            pass  # logging must never break the cat
        if echo_line is not None and self.echo:
            try:
                print(f"[{tag.lower()}] {echo_line}", flush=True)
            except Exception:
                pass

    def _echo(self, tag: str, text: str) -> None:
        """File entry + terminal echo for the previously-invisible events."""
        self._write(tag, text, echo_line=_one_line(text) if tag in _ECHO_TAGS else None)

    # -- the vocabulary of a dexiwa turn, in order of appearance --
    def you(self, text: str, source: str = "heard") -> None:
        self._echo("YOU", f"({source}) {text}")

    def partial(self, text: str) -> None:
        self._write("PART", text)

    def cat(self, text: str) -> None:
        self._write("CAT", text)

    def think(self, msg: str) -> None:
        self._write("THINK", msg)

    def brain(self, raw: str) -> None:
        self._write("BRAIN", raw)

    def tool(self, name: str, args, result: dict) -> None:
        ok = bool(result.get("ok")) if isinstance(result, dict) else False
        detail = ""
        if isinstance(result, dict):
            detail = result.get("error") or result
        self._echo(
            "TOOL",
            f"{name}({_one_line(args)}) -> "
            f"{'ok' if ok else 'FAIL'}: {_one_line(detail)}",
        )

    def confirm(self, question: str, answer: bool) -> None:
        self._write("CONF", f"{'yes' if answer else 'NO'} — {question}")

    def route(self, route: str, seconds: float, actions=None) -> None:
        tools = ",".join(actions or []) or "-"
        self._echo("ROUTE", f"{route} {seconds * 1000:.0f} ms, tools={tools}")

    def err(self, text: str) -> None:
        self._echo("ERR", text)

    def mic(self, text: str) -> None:
        self._write("MIC", text)

    def ambient(self, name: str) -> None:
        self._write("AMBI", name)

    def sys(self, text: str) -> None:
        self._write("SYS", text)

    def close(self) -> None:
        try:
            with self._lock:
                self._fh.write(
                    f"[{time.strftime('%H:%M:%S')}] SYS   "
                    f"=== session closed {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
                )
                self._fh.close()
        except Exception:
            pass


#: module state: the active log, or None -> get_convo() answers NULL
_active: ConvoLog | None = None
_NULL = _NullConvo()


def init_convo(cfg=None, echo: bool = True) -> ConvoLog:
    """Open the conversation log (main() only; idempotent)."""
    global _active
    path = str(getattr(cfg, "convo_log", "") or "") or _CONVO_LOG_PATH
    if _active is not None:
        _active.close()
    try:
        _active = ConvoLog(Path(path), echo=echo)
    except Exception as e:  # read-only CWD etc. must never kill dexiwa
        print(f"[convo] log disabled ({e})", file=sys.stderr)
        _active = _NULL  # type: ignore[assignment]
        return _active  # type: ignore[return-value]
    return _active


def get_convo() -> _NullConvo | ConvoLog:
    """The active log, or the no-op object when dexiwa runs embedded."""
    return _active if _active is not None else _NULL
