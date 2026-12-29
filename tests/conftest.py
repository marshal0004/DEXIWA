"""Shared pytest plumbing: THE one Qt application for the whole session.

The live bug this kills (v11, user's machine AND sandbox, deterministic):
``QPainter.drawText`` on a ``QImage`` while NO ``QGuiApplication`` exists
in the process is a Qt ``qFatal`` -> SIGABRT (the "Fatal Python error:
Aborted" core dump in the middle of ``tests/test_island_v11.py``, main
thread parked in ``cat.py draw_island`` -> ``drawText``). It is not a
Python exception, so "never raises" contracts and pytest cannot catch it;
the whole process dies mid-suite.

test_live_fixes2.py always created a ``QApplication`` before painting —
the v11 island tests cited that pattern but dropped the one line that
mattered. Instead of every future test file re-copying it, this conftest
guarantees it once per session:

- ``QT_QPA_PLATFORM=offscreen`` is set BEFORE the first PyQt6 import
  (the QPA platform is chosen at Qt load time; conftest.py is imported
  before any test module);
- exactly one ``QApplication`` (or bare ``QGuiApplication`` on PyQt6
  installs without QtWidgets) is created before the first test runs and
  kept referenced for the whole session;
- boxes without PyQt6 are unaffected: no app is created and every Qt test
  still importorskips itself, as before.
"""

from __future__ import annotations

import os

import pytest

# Before any PyQt6 import anywhere in the suite. setdefault: a desktop
# run that explicitly chose a platform keeps its choice.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# v14: the post-action settle loop ships ON for the real box, but the unit
# suite would pay cua's settle sleep (>=150ms per verb tool call, no portal
# reading on a test box) times hundreds of existing tool tests. Turn it off
# for THIS process only; tests/test_user_activity.py exercises the loop for
# real with injected probes and quick policies (cua's own test doctrine),
# and harness/live_injection_probe.py runs it LIVE on the desktop. setdefault:
# a run that explicitly chose keeps its choice.
os.environ.setdefault("DEXIWA_SETTLE", "off")

_APP: object = None  # module-level reference: the app must outlive tests


@pytest.fixture(scope="session", autouse=True)
def _qapp() -> None:
    """One QApplication per test session, offscreen (see module docstring)."""
    global _APP
    app_cls = None
    try:
        from PyQt6.QtWidgets import QApplication as app_cls  # type: ignore
    except ImportError:
        try:
            from PyQt6.QtGui import QGuiApplication as app_cls  # type: ignore
        except ImportError:
            app_cls = None
    if app_cls is None:
        return  # no Qt on this box: the Qt tests importorskips themselves
    if app_cls.instance() is None:
        _APP = app_cls([])  # offscreen via QT_QPA_PLATFORM above
