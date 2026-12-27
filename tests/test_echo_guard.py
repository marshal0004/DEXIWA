"""The self-echo guard (dexiwa/voice/echo_guard.py), pinned headlessly.

JARVIS core/echo.py doctrine, text domain (v11). Contract:
- exact repetition of a recent spoken line always drops (window within);
- after the window everything passes (user may quote the cat later);
- a transcript that ADDS >= ECHO_NEW_WORD_MARGIN new words passes even
  when it contains the spoken words ("firefox is open" -> "now close
  firefox please boss" must reach the lanes);
- high-overlap fragments of the spoken line drop (mic caught a tail);
- no spoken history, empty text, and typed input semantics are the
  CALLER's (the guard only judges text+time); guard never raises.
"""

from __future__ import annotations

import sys

import pytest

sys.path.insert(0, ".")

from dexiwa.voice.echo_guard import (  # noqa: F401
    ECHO_WINDOW_S,
    EchoGuard,
    similarity,
)


class TestSimilarity:
    def test_identical_word_sets(self):
        assert similarity("open firefox now", "firefox open now") == 1.0

    def test_disjoint(self):
        assert similarity("open firefox", "close terminal") == 0.0

    def test_partial(self):
        s = similarity("open the firefox browser now", "open firefox")
        assert 0.0 < s < 1.0

    def test_empty(self):
        assert similarity("", "x") == 0.0 and similarity("", "") == 0.0


class TestEchoGuard:
    def test_exact_echo_dropped(self):
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken("firefox is open now", 100.0)
        assert g.allow("firefox is open now", 101.0) is False

    def test_fold_equality_dropped(self):
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken("It's open!", 100.0)
        assert g.allow("ITS OPEN", 101.0) is False

    def test_after_window_passes(self):
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken("firefox is open now", 100.0)
        assert g.allow("firefox is open now", 100.0 + ECHO_WINDOW_S + 0.1) is True

    def test_user_quoting_plus_instruction_passes(self):
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken("firefox is open now", 100.0)
        # 2+ NEW words beyond the spoken line: a user adding an instruction
        assert g.allow("ok now close firefox please boss", 101.0) is True

    def test_high_overlap_fragment_dropped(self):
        # the mic caught a TAIL of the spoken line (queue lag failure)
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken("opening firefox for you now boss", 100.0)
        assert g.allow("firefox for you", 101.0) is False

    def test_no_history_passes(self):
        g = EchoGuard(clock=lambda: 100.0)
        assert g.allow("anything at all", 101.0) is True

    def test_empty_text_passes(self):
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken("words", 100.0)
        assert g.allow("", 101.0) is True

    def test_never_raises_on_junk(self):
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken(None, None)  # type: ignore[arg-type]
        assert g.allow(None, None) is True  # type: ignore[arg-type]

    def test_window_prunes_old_spoken(self):
        g = EchoGuard(clock=lambda: 0.0)
        g.note_spoken("one", 0.0)
        # advance the clock: the note should be pruned on the next note
        g._clock = lambda: 100.0  # type: ignore[assignment]
        g.note_spoken("two", 100.0)
        assert g._spoken == [("two", ["two"], 100.0)]

    def test_many_lines_all_guarded(self):
        g = EchoGuard(clock=lambda: 100.0)
        for i, line in enumerate(["line one", "line two", "line three"]):
            g.note_spoken(line, 100.0 + i * 0.1)
        for line in ["line one", "line two", "line three"]:
            assert g.allow(line, 101.0) is False

    def test_different_text_passes(self):
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken("firefox is open now", 100.0)
        assert g.allow("close firefox now", 101.0) is True

    def test_reason_is_human_readable(self):
        g = EchoGuard(clock=lambda: 100.0)
        g.note_spoken("hello", 100.0)
        r = g.reason("hello", 100.5)
        assert "echo guard" in r and "hello" in r


@pytest.mark.parametrize("a,b,expect_min", [
    ("thank you", "thank you", 1.0),
    ("the cat sat", "cat sat mat", 0.5),
])
def test_similarity_bounds(a, b, expect_min):
    assert similarity(a, b) >= expect_min
