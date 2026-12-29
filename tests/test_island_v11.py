"""The island v11 additions (dexiwa/island.py), pinned headlessly.

The v4 contract (visible/lines semantics) stays pinned by
tests/test_live_fixes3.py — this file pins ONLY the v11 surface:
- lane_accent(): each working lane has its own accent; unknown -> idle gray.
- note_level()/snapshot()["level"]: clamped on the way in, decays linearly
  once the room goes quiet, 0 without any level ever seen.
- snapshot()["accent"] / ["phase"]: present, backward compatible keys.
- draw_island() never raises for 0-2 lines (real QPainter, offscreen) and
  accepts the new kwargs — guarded by importorskip so headless boxes skip
  the Qt part, exactly like test_live_fixes2.py does it.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, ".")

from dexiwa.island import (  # noqa: F401
    LEVEL_DECAY_S,
    LANE_ACCENTS,
    IslandModel,
    lane_accent,
)


class TestLaneAccent:
    def test_every_working_lane_has_an_accent(self):
        for lane in ("listening", "thinking", "acting", "speaking"):
            assert lane_accent(lane) == LANE_ACCENTS[lane]
            assert lane_accent(lane) != LANE_ACCENTS["idle"]

    def test_unknown_lane_is_idle_gray(self):
        assert lane_accent("nonsense") == LANE_ACCENTS["idle"]
        assert lane_accent("idle") == LANE_ACCENTS["idle"]

    def test_accent_is_rgb_tuple(self):
        for lane in LANE_ACCENTS:
            r, g, b = lane_accent(lane)
            assert all(isinstance(v, int) and 0 <= v <= 255 for v in (r, g, b))


class TestLevel:
    def test_no_level_seen_is_zero(self):
        m = IslandModel()
        snap = m.snapshot(10.0)
        assert snap["level"] == 0.0

    def test_level_clamped(self):
        m = IslandModel()
        m.note_level(7.5, 10.0)
        m.note_level(-3.0, 10.0)
        assert m.level == 0.0
        m.note_level(1.0, 10.0)
        assert m.level == 1.0

    def test_note_level_never_raises_on_junk(self):
        m = IslandModel()
        m.note_level("nope", 10.0)  # type: ignore[arg-type]
        m.note_level(0.5, None)  # type: ignore[arg-type]

    def test_level_decays_linearly(self):
        m = IslandModel()
        m.note_level(1.0, 10.0)
        assert m.snapshot(10.0)["level"] == 1.0
        half = m.snapshot(10.0 + LEVEL_DECAY_S / 2)["level"]
        assert abs(half - 0.5) < 1e-6
        assert m.snapshot(10.0 + LEVEL_DECAY_S + 1)["level"] == 0.0

    def test_snapshot_has_v11_keys_and_old_keys(self):
        m = IslandModel()
        m.update("listening", 10.0, heard="hello cat")
        snap = m.snapshot(10.5)
        for key in ("visible", "lane", "lines", "accent", "level", "phase"):
            assert key in snap
        assert snap["visible"] is True and snap["lane"] == "listening"
        assert snap["accent"] == LANE_ACCENTS["listening"]


class TestDrawIslandV11:
    """Real QPainter on a QImage, offscreen — the test_live_fixes2 pattern."""

    @pytest.fixture(autouse=True)
    def _qt(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        pytest.importorskip("PyQt6")

    def _paint(self, lines, **kw):
        from PyQt6.QtGui import QImage, QPainter

        img = QImage(420, 56, QImage.Format.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        try:
            from dexiwa.cat import draw_island

            draw_island(p, 420, 56, lines, **kw)
        finally:
            p.end()
        return img

    def test_never_raises_for_zero_to_two_lines(self):
        self._paint([])
        self._paint(["one line"])
        self._paint(["one line", "two lines"])

    def test_accepts_v11_kwargs(self):
        img = self._paint(["you: 'hello'"], accent=(255, 176, 48),
                          level=0.9, phase=1.2)
        assert not img.isNull()

    def test_meter_changes_pixels(self):
        from PyQt6.QtGui import QImage

        quiet = self._paint(["you: 'hello'"], level=0.0)
        loud = self._paint(["you: 'hello'"], level=0.95)
        # the meter region (right side) must differ between silent and loud
        quiet_b = QImage(quiet).convertToFormat(QImage.Format.Format_Grayscale8)
        loud_b = QImage(loud).convertToFormat(QImage.Format.Format_Grayscale8)
        diff = sum(
            1 for x in range(380, 420, 2) for y in range(10, 50, 2)
            if quiet_b.pixel(x, y) != loud_b.pixel(x, y)
        )
        assert diff > 0

    def test_accent_changes_pixels(self):
        a = self._paint(["you: 'hello'"], accent=(255, 176, 48), phase=0.0)
        b = self._paint(["you: 'hello'"], accent=(72, 196, 120), phase=0.0)
        assert a.pixel(0, 28) != b.pixel(0, 28)
