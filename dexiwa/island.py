"""The status island: a top-bar pill showing what you said and what the
cat is doing — the DEXIWA port of the pattern every reference app uses
(Freefall's pill + transcript bubble, Opensky's bar #words, Dive Makeup's
LiveBar SetHeard, DeskDive's HUD partial, localdive's pill transcript).

Live failure it fixes (2026-12-25): the user talked to the cat and the
ONLY feedback was a terminal print — no way to see what was heard, which
lane was running, or whether the reply was CoT garbage. The island shows
all three, live.

Contract (spec, checked by tests/test_island.py; pure, no Qt):
- IslandModel.update(lane, text) stores the latest lane + text; lanes:
  "listening", "thinking", "acting", "speaking", "idle".
- IslandModel.snapshot(now) -> {"visible": bool, "lane": str,
  "lines": [str, ...]}: visible while a lane is active OR for
  HIDE_AFTER_S after the last update; hidden otherwise. lines is 1-2
  short strings (what you said / what it is doing / the streamed reply
  tail), each clamped to MAX_LINE chars, never empty strings.
- LANE_LABELS maps every lane to a human label; unknown lane -> "...".
- Pure: the Qt widget in cat.py only renders snapshot(); all decisions
  live here, headless-testable.
"""

from __future__ import annotations

HIDE_AFTER_S = 6.0     # island fades this long after the last update
MAX_LINE = 48          # chars per island line (2 lines max)
REPLY_TAIL_CHARS = 64  # streamed reply tail shown while speaking

LANE_LABELS = {
    "listening": "listening…",
    "thinking": "thinking…",
    "acting": "on it!",
    "speaking": "saying:",
    "idle": "",
}
LANE_ORDER = ("listening", "thinking", "acting", "speaking")

# ---- v11: the island got eyes — lane accents + a live VU meter ----
#: Each lane gets one accent color (RGB). The pill's chip, border and
#: meter draw with it, so the state is readable from across the room:
#: amber while you talk, periwinkle while it thinks, green while it acts,
#: purple while it speaks. Pure data; the Qt widget only paints it.
LANE_ACCENTS = {
    "listening": (255, 176, 48),   # warm amber — your turn, the meter is live
    "thinking": (124, 148, 255),   # periwinkle — brain streaming
    "acting": (72, 196, 120),      # green — tools running
    "speaking": (188, 122, 255),   # purple — the cat is talking
    "idle": (150, 145, 170),       # calm gray
}
#: VU meter bars per side (the level meter only shows while listening).
METER_BARS = 5
#: mic level decays this fast (linear, 1.0 -> 0) once the room goes quiet,
#: so the meter settles instead of freezing at the last loud block.
LEVEL_DECAY_S = 0.9


def lane_accent(lane: str) -> tuple[int, int, int]:
    """The RGB accent for a lane ('idle'/unknown -> calm gray). Pure."""
    return LANE_ACCENTS.get(lane, LANE_ACCENTS["idle"])


def island_point(area_x: int, area_y: int, area_w: int, win_w: int,
                 margin: int = 8) -> tuple[int, int]:
    """The island's anchor: top-center of the work area. Pure, clamped.

    This is opensky's bar anchor verbatim (app/bar-bounds.js
    BarBounds.place: ``this.center = area.x + area.width / 2; this.top =
    area.y + 7``) — the pill the user asked for at the TOP of the screen.
    Honored on X11/XWayland (the xcb platform cat.py prefers); a
    pure-Wayland compositor may keep its own placement."""
    x = area_x + max(0, (area_w - win_w) // 2)
    y = area_y + margin
    return x, y


def clamp_line(text: str, limit: int = MAX_LINE) -> str:
    """One island line: whitespace-collapsed, clamped with an ellipsis."""
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    return s[: limit - 1] + "…"


class IslandModel:
    def __init__(self):
        self.lane = "idle"
        self.heard = ""      # what the user just said
        self.reply = ""      # streamed answer tail (while speaking)
        self.updated_at: float | None = None
        # v11: the live mic level (0..1) and when it was last seen — the
        # island's VU meter source (cat.py wires mic on_level -> here).
        self.level = 0.0
        self.level_at: float | None = None

    def note_level(self, level: float, now: float) -> None:
        """A mic loudness block arrived (v11 VU meter). Clamped, never raises."""
        try:
            self.level = max(0.0, min(1.0, float(level)))
            self.level_at = float(now)
        except (TypeError, ValueError):
            return

    def update(self, lane: str, now: float, heard: str | None = None,
               reply: str | None = None) -> None:
        if lane in LANE_ORDER or lane == "idle":
            self.lane = lane
        if heard is not None:
            self.heard = heard
        if reply is not None:
            self.reply = reply
        self.updated_at = now

    def heard_line(self) -> str:
        """The newest words of what was heard — divemakeup LiveBar
        heardTail pattern: live partials grow forward, so the tail is the
        part the user is saying RIGHT NOW (newest ~6 words kept)."""
        words = " ".join(str(self.heard or "").split()).split(" ")
        tail = " ".join(words[-6:]) if len(words) > 6 else " ".join(words)
        return clamp_line(tail)

    def snapshot(self, now: float) -> dict:
        """What the island should show right now. Never raises.

        Visibility: working lanes (listening/thinking/acting) stay visible
        for the WHOLE turn (a 60s CPU brain call must read as "thinking",
        not vanish); "speaking" and idle linger only HIDE_AFTER_S after the
        last update, then the island hides.

        v11 additions (backward compatible — the original keys are byte-
        identical): 'accent' (lane RGB), 'level' (decayed mic loudness,
        0..1) and 'phase' (seconds since epoch, for pulse animation)."""
        age = None if self.updated_at is None else now - self.updated_at
        active = self.lane in LANE_ORDER
        working = active and self.lane != "speaking"
        visible = working or (age is not None and age <= HIDE_AFTER_S)
        lines: list[str] = []
        if active:
            label = LANE_LABELS.get(self.lane, "…")
            if self.lane == "speaking":
                lines.append(label)
                tail = clamp_line(self.reply, REPLY_TAIL_CHARS)
                if tail:
                    lines.append(tail)
            elif self.heard:
                lines.append(f'you: "{self.heard_line()}"')
                lines.append(label)
            else:
                lines.append(label)
        elif self.heard and (age is not None and age <= HIDE_AFTER_S * 2):
            # idle but something was said recently: keep showing it a bit
            lines.append(f'you: "{self.heard_line()}"')
        level = 0.0
        if self.level_at is not None:
            # linear ramp to zero over LEVEL_DECAY_S: half at half the time
            level = self.level * max(
                0.0, 1.0 - (now - self.level_at) / LEVEL_DECAY_S
            )
        return {"visible": visible and bool(lines), "lane": self.lane,
                "lines": [l for l in lines if l][:2],
                "accent": lane_accent(self.lane),
                "level": min(1.0, level),
                "phase": float(now)}
