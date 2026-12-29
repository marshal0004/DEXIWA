"""The v15 island contract tests: aurora renderer + Session C confirm.

Everything pure/headless (no display needed beyond the offscreen Qt the
conftest provides). Pins:

- snapshot() v15 keys: icon (lane glyph kind), label, progress (0..1 or
  None), confirm (dict or None) — ADDITIVE: the v11 keys stay identical.
- ConfirmState: ask -> open; answer consumes once (a 2nd answer is
  rejected); TTL expiry auto-closes as NO; remaining() drains 1 -> 0.
- ConfirmGate (thread bridge): ask blocks until answer(); timeout ->
  False; late answer returns False (not consumed); pending().
- draw_island v15: never raises for any lane/kwargs combo; returns the
  YES/NO hit rects when a confirm is active ({} otherwise); lane glyphs
  produce DIFFERENT pixels per lane (the v15 live bug: the kind map was
  keyed by icon name so every lane drew the idle dot); the old v11
  contract (accent/level change pixels) is already pinned in
  test_island_v11.py and must keep passing untouched.
"""

from __future__ import annotations

import threading
import time

import pytest

from dexiwa.island import (LANE_ICONS, ConfirmState, IslandModel,
                           is_no, is_yes)
from dexiwa.confirm_gate import ConfirmGate


class TestSnapshotV15:
    def test_v11_keys_untouched(self):
        m = IslandModel()
        m.update("listening", 10.0, heard="open the browser")
        snap = m.snapshot(10.5)
        for key in ("visible", "lane", "lines", "accent", "level", "phase"):
            assert key in snap
        assert snap["visible"] is True and snap["lane"] == "listening"

    def test_v15_keys_present(self):
        m = IslandModel()
        m.update("thinking", 10.0)
        snap = m.snapshot(10.2)
        assert snap["icon"] == LANE_ICONS["thinking"]
        assert snap["label"]  # non-empty while active
        assert snap["progress"] is None
        assert snap["confirm"] is None

    def test_every_lane_has_an_icon_kind(self):
        m = IslandModel()
        for lane in ("listening", "thinking", "acting", "speaking"):
            m.update(lane, 1.0)
            snap = m.snapshot(1.1)
            assert snap["icon"] == LANE_ICONS[lane], lane

    def test_progress_fraction_from_note_progress(self):
        m = IslandModel()
        m.note_progress(3, 10, 5.0)
        assert m.snapshot(5.1)["progress"] == 0.3
        m.note_progress(10, 10, 6.0)
        assert m.snapshot(6.1)["progress"] == 1.0

    def test_note_progress_junk_never_raises(self):
        m = IslandModel()
        m.note_progress("x", "y", 5.0)
        m.note_progress(-1, 0, 5.0)
        assert m.progress_fraction() is None

    def test_confirm_visible_even_from_idle(self):
        m = IslandModel()
        m.ask("run rm -rf /tmp/junk?", 10.0)
        snap = m.snapshot(11.0)
        assert snap["visible"] and snap["confirm"]["active"]
        assert "rm -rf" in snap["confirm"]["question"]


class TestConfirmState:
    def test_ask_open_answer_consumes_once(self):
        c = ConfirmState()
        c.ask("allow?", now=0.0, ttl=30.0)
        assert c.open()
        assert c.answer(True, 0.5) is True
        assert not c.open()
        assert c.answer(False, 1.0) is False   # late answer: rejected
        assert c.result is True                 # first answer stands

    def test_ttl_expiry_is_no(self):
        c = ConfirmState()
        c.ask("allow?", now=0.0, ttl=2.0)
        assert c.expired(1.9) is False
        assert c.expired(2.1) is True
        assert c.result is False                # safe default: NO
        assert c.answer(True, 2.5) is False      # expired: nothing to answer

    def test_remaining_drains(self):
        c = ConfirmState()
        c.ask("q", now=0.0, ttl=10.0)
        assert abs(c.remaining(0.0) - 1.0) < 1e-9
        assert abs(c.remaining(5.0) - 0.5) < 1e-9
        assert c.remaining(20.0) == 0.0

    def test_snapshot_none_when_closed(self):
        c = ConfirmState()
        assert c.snapshot(0.0) is None
        c.ask("q", now=0.0, ttl=5.0)
        assert c.snapshot(0.1)["active"] is True
        c.answer(False, 0.5)
        assert c.snapshot(0.6) is None


class TestYesNoWords:
    @pytest.mark.parametrize("word", ["yes", "YES!", "yeah", "yep", "sure",
                                     "ok", "okay", "do it", "go ahead", "好的"])
    def test_yes_words(self, word):
        assert is_yes(word)

    @pytest.mark.parametrize("word", ["no", "Nope.", "nah", "stop", "don't",
                                     "cancel", "不行", "不要"])
    def test_no_words(self, word):
        assert is_no(word)

    def test_sentences_are_neither(self):
        assert not is_yes("open the browser please")
        assert not is_no("open the browser please")


class TestConfirmGate:
    def test_ask_blocks_until_answer(self):
        g = ConfirmGate(timeout_s=5)
        results = []

        def worker():
            results.append(g.ask("allow?"))

        t = threading.Thread(target=worker)
        t.start()
        time.sleep(0.1)
        assert g.pending() == "allow?"
        assert g.answer(True) is True
        t.join(2)
        assert results == [True]

    def test_timeout_returns_false(self):
        g = ConfirmGate(timeout_s=0.2)
        t0 = time.monotonic()
        assert g.ask("allow?") is False
        assert time.monotonic() - t0 < 3      # did not hang forever

    def test_late_answer_not_consumed(self):
        g = ConfirmGate(timeout_s=0.2)
        g.ask("q")                            # nobody answers, expires
        assert g.answer(True) is False       # late click: nothing pending
        assert g.pending() is None


class TestDrawIslandV15:
    def _paint(self, **kw):
        from PyQt6.QtGui import QImage, QPainter

        img = QImage(500, 64, QImage.Format.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        from dexiwa.cat import draw_island

        hit = draw_island(p, 500, 64, kw.pop("lines", ["x", "y"]), **kw)
        p.end()
        return img, hit

    @pytest.mark.parametrize("lane", ["listening", "thinking", "acting",
                                      "speaking", "idle"])
    @pytest.mark.parametrize("lvl,prog", [(0.0, None), (0.8, 0.5)])
    def test_never_raises_any_lane_kwarg_combo(self, lane, lvl, prog):
        img, hit = self._paint(lane=lane, level=lvl, phase=12.0,
                               label=lane, progress=prog,
                               confirm=None)
        assert not img.isNull() and hit == {}

    def test_confirm_returns_yes_no_hit_rects(self):
        img, hit = self._paint(
            lane="acting", phase=1.0, label="confirm",
            confirm={"question": "run rm?", "remaining": 0.7, "active": True})
        assert set(hit) == {"yes", "no"}
        from PyQt6.QtCore import QRectF

        assert isinstance(hit["yes"], QRectF) and isinstance(hit["no"], QRectF)
        assert hit["no"].x() > hit["yes"].x()                # NO is right of YES

    def test_each_lane_glyph_paints_different_pixels(self):
        outs = {}
        for lane in ("listening", "thinking", "acting", "speaking"):
            img, _ = self._paint(lane=lane, phase=7.0, label=lane,
                                 lines=["a", "b"], level=0.6)
            crop = img.copy(0, 0, 70, 64)
            import tempfile
            from pathlib import Path

            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            f.close()
            crop.save(f.name, "PNG")       # QImage.bits() is a voidptr in PyQt6
            outs[lane] = Path(f.name).read_bytes()
            Path(f.name).unlink()
        import hashlib

        hashes = {lane: hashlib.sha1(png).hexdigest() for lane, png in
                  outs.items()}
        assert len(set(hashes.values())) == 4, hashes  # 4 distinct glyphs

    def test_confirm_drain_changes_pixels_over_time(self):
        a, _ = self._paint(lane="acting", phase=1.0, label="c",
                           confirm={"question": "q?", "remaining": 1.0,
                                    "active": True})
        b, _ = self._paint(lane="acting", phase=1.0, label="c",
                           confirm={"question": "q?", "remaining": 0.1,
                                    "active": True})
        assert a != b
