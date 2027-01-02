"""v25 — the self-mask: the cat steps OUT of its own sight during ground control.

THE LIVE ROOT CAUSE (2027-01-02 log, the "still only 5% works" report):

    [tool] uitars_click({'target': 'the searchbar'}) -> ok: {'clicked': [689, 1017], ...
    [tool] uitars_click({'target': 'the searchbar'}) -> ok: {'clicked': [607, 735], ...
    'settle': 'busy', 'settle_ms': 8002  (twice; 'the desktop kept changing')

Two separate facts, one owner — DEXIWA's OWN always-on-top windows:

1. The cat avatar (bottom-center, strolls around the lower half of the
   screen, 40 ms animation timer) and the status island (top-center) are
   INSIDE every frame the VLA grounds on. The same grounding pipeline is
   proven 11 px-accurate on a synthetic frame (verify 6d: circle=11px
   square=6px), yet both live "searchbar" answers landed in the bottom
   band where the cat lives — the only searchbar-looking interactive
   thing on that frame was the cat's own face. No reference repo has
   this failure mode because none of them grounds with a big animated
   pet floating over the screen, and the working ones HIDE their own
   overlay: jiwa app/main.js share() — "The bar stays above other
   windows, so it would cover GNOME's dialog." -> bar.hide().

2. The churn probe ("seconds since the screen last changed") can never
   read quiet while the cat animates itself every 40 ms — GNOME pushes
   a frame per repaint. That is why BOTH settles burned the whole 8 s
   bound on an otherwise quiet desktop, and the post-click churn was the
   clicked avatar reacting (the click landed on it).

THE FIX (this module): hands ground control runs with the cat + island
HIDDEN — the grounding frame contains only the REAL desktop, clicks can
only land on real things, and the churn probe converges the moment the
cat stops painting. The cat reappears when the sequence ends. This is
jiwa's bar-hide generalized to the whole ground-control turn.

Thread law: agent turns run on the mic/stdin thread, Qt widgets only on
the GUI thread. The hide/show is dispatched THROUGH the existing events
queue (the same mechanism every other cross-thread UI touch already
uses in cat.py _drain_events) and only ever blocks the caller for a
bounded ~0.8 s; a GUI thread that does not answer leaves the cat
visible and ground control proceeds (honest degradation, never a crash,
never a hang).

Contract (tests/test_v25.py, no Qt needed):
- attach(widgets, dispatch=None, hide_settle_s=...) wires windows in;
  detach() unwires. hidden() is a no-op with nothing attached.
- hidden() is reentrant (nested calls hide/show exactly once) and NEVER
  raises; a failing hide/show is swallowed — ground control must not
  die because the cat could not look away.
- dispatch(fn) runs fn on the GUI thread; the default (None) runs it
  inline (tests, plain fake windows).
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

#: Bounded wait for the GUI thread to apply one hide/show (s). The events
#: queue drains every 40 ms, so even a busy island answers well inside
#: this; a cat that cannot answer in 0.8 s is parked and we proceed.
_GUI_WAIT_S = 0.8

_depth = 0
_lock = threading.Lock()
_widgets: list = []
_dispatch = None
_hide_settle_s = 0.15


def attach(widgets, dispatch=None, hide_settle_s: float = 0.15) -> None:
    """Wire the cat's own windows (and an optional GUI-thread dispatcher).

    widgets: the Qt windows to hide/show (the avatar + the island); None
    entries are dropped. dispatch: callable(fn) that runs fn ON the GUI
    thread (the events-queue bridge built in cat.py run_gui); None runs
    it inline — for tests and non-Qt fakes.
    """
    global _widgets, _dispatch, _hide_settle_s
    _widgets = [w for w in (widgets or []) if w is not None]
    _dispatch = dispatch
    _hide_settle_s = max(0.0, float(hide_settle_s))


def detach() -> None:
    """Unwire: hidden() becomes a no-op (tests / shutdown)."""
    global _widgets, _dispatch
    with _lock:
        _widgets = []
        _dispatch = None


def attached() -> bool:
    """True when windows are wired (the lane logs this once per run)."""
    return bool(_widgets)


def _apply(fn) -> None:
    """Run one hide/show — through the dispatcher when wired, inline else.

    The dispatcher path is bounded: a GUI thread that does not answer
    leaves the windows as they are (the cat stays visible, ground
    control continues — strictly today's behavior, never worse).
    """
    if _dispatch is not None:
        try:
            _dispatch(fn)
        except Exception:
            pass  # the GUI bridge hiccuped: proceed with the cat visible
        return
    try:
        fn()
    except Exception:
        pass  # plain fake windows in tests; a raise here is swallowed


@contextmanager
def hidden():
    """Run ground control with the cat + island off the screen.

    Reentrant: the hands lane wraps the whole turn, uitars_click wraps
    its own ask — the windows hide once (depth 0 -> 1) and show once at
    the end (depth -> 0). After the hide we sleep _hide_settle_s so the
    compositor pushes the cat-less frame BEFORE any capture; without
    this the portal can still hand back the last cat-ful frame.
    """
    global _depth
    with _lock:
        first = _depth == 0 and bool(_widgets)
        _depth += 1
    if first:
        _apply(lambda: [w.hide() for w in _widgets])
        if _hide_settle_s:
            time.sleep(_hide_settle_s)
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            restore = _depth == 0 and bool(_widgets)
        if restore:
            _apply(lambda: [w.show() for w in _widgets])
