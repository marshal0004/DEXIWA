"""Dexter's ambient life, ported: idle behaviors, posture, and strolls.

Ported from the dexter-code reference (dist bundle, class lft/FG constants):
the original cat plays ambient clips (coffee/reading/phone/glasses/
clipboard) every 60-150s while calm, sits after 4min calm, falls asleep
after 5min, and STROLLS across the screen (real window movement every
16ms, 140-900px away, dwelling 20-60s). DEXIWA v0.2 had none of this —
the cat only reacted to events, which is why it "does nothing" (live
complaint 2026-12-25).

Contract (spec, checked by tests/test_ambient.py; pure, no Qt):
- BehaviorScheduler(rng).tick(now) returns a STATE name (from
  STATE_CLIPS in cat.py) to play, or None. Posture transitions:
  stand -> sit after SIT_AFTER_S calm; sit -> sleep after SLEEP_AFTER_S
  calm; ANY activity (note_activity) wakes it (sleep_up/stand_up) and
  resets the calm clock. Ambients fire only while calm and not busy
  (note_busy suppresses: the cat does not sip coffee mid-task), respect
  per-clip cooldowns, and are weighted-random with recency penalty.
- StrollScheduler(rng).step(now, x, screen_w) -> (new_x, event): "" do
  nothing, "left"/"right" keep walking (window moved to new_x),
  "arrived" reached target (play idle, dwell), "home" returned home.
  First stroll 40-90s after start, then every STROLL_GAP_S range; user
  interaction (pause) pushes the next stroll 5min out (dexter's
  stay-put rule). Never raises; clamps inside [0, screen_w - width].
- Both are deterministic under an injected random.Random(seed).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

# ---- dexter-code constants (dist bundle, 2026-12 probe) ----
AMBIENT_GAP_S = (60, 150)      # next ambient 60-150s after the last one
AMBIENT_RECHECK_S = 1.5        # nothing eligible: look again in 1.5s
SIT_AFTER_S = 240.0            # stand -> sit after 4min calm
SLEEP_AFTER_S = 300.0          # calm clock start -> asleep after 5min
STAND_AFTER_S = 120.0          # sit -> stand again after 2min (dexter dOe)
RECENCY_WEIGHTS = (0.1, 0.4, 0.7)  # recent ambients are 10x less likely

STROLL_FIRST_S = (40, 90)      # first stroll 40-90s after launch
STROLL_GAP_S = (180, 960)      # then a stroll every 3-16min (calm profile)
STROLL_REACH_PX = (140, 340)   # how far it walks (calm profile)
STROLL_DWELL_S = (20, 60)      # how long it stays before walking home
STROLL_SPEED_PX_S = 150.0      # window speed (dexter: 228px/s, eased; ours is flat)
STROLL_PAUSE_S = 300.0         # after a manual drag: stay put 5min


@dataclass(frozen=True)
class AmbientSpec:
    """One idle behavior clip (dexter's ambient table, calm profile)."""
    state: str        # STATE_CLIPS key in cat.py
    weight: int
    cooldown_s: float
    min_calm_s: float


AMBIENTS = (
    AmbientSpec("coffee", 3, 600.0, 60.0),      # 10min cooldown
    AmbientSpec("reading", 3, 720.0, 60.0),     # 12min
    AmbientSpec("glasses", 4, 360.0, 40.0),     # 6min
    AmbientSpec("phone", 3, 540.0, 60.0),       # 9min
    AmbientSpec("clipboard", 3, 480.0, 90.0),   # 8min
)
AMBIENT_STATES = frozenset(a.state for a in AMBIENTS)
AMBIENT_PLAY_S = 20.0   # how long one ambient loops before settling back


class BehaviorScheduler:
    """Pure idle-life logic. The Qt layer calls tick(now) on a timer and
    plays whatever state comes back; everything else is bookkeeping."""

    def __init__(self, rng: random.Random | None = None,
                 ambients: tuple[AmbientSpec, ...] = AMBIENTS):
        self.rng = rng or random.Random()
        self.ambients = ambients
        self.posture = "stand"           # stand | sit | asleep
        self.calm_since: float | None = None   # None = not calm yet
        self.next_ambient_at = float("inf")
        self.last_played: dict[str, float] = {}
        self.recent: list[str] = []

    # -- events from the outside world --
    def note_activity(self, now: float) -> None:
        """User pet/drag/type or agent speak: wake up, restart calm clock."""
        self.calm_since = now
        self.next_ambient_at = min(self.next_ambient_at, now + 25.0)
        self.posture = "stand"

    def note_busy(self, now: float) -> None:
        """Agent is listening/thinking/acting: no ambients until calm again."""
        self.calm_since = None
        self.posture = "stand"
        self.next_ambient_at = float("inf")

    def _calm_for(self, now: float) -> float:
        return 0.0 if self.calm_since is None else now - self.calm_since

    def _pick_ambient(self, now: float) -> str | None:
        calm = self._calm_for(now)
        eligible = [
            a for a in self.ambients
            if now - self.last_played.get(a.state, -1e9) >= a.cooldown_s
            and calm >= a.min_calm_s
        ]
        if not eligible:
            return None
        weights = [
            a.weight * RECENCY_WEIGHTS[min(self.recent.count(a.state), 2)]
            for a in eligible
        ]
        return self.rng.choices(eligible, weights=weights)[0].state

    def tick(self, now: float) -> str | None:
        """Return a STATE_CLIPS key to play now, or None. Never raises."""
        # posture: sit / sleep / stand transitions on the calm clock
        calm = self._calm_for(now)
        if self.posture == "stand" and self.calm_since is not None:
            if calm >= SLEEP_AFTER_S:
                self.posture = "asleep"
                self.next_ambient_at = float("inf")
                return "sleep_down"
            if calm >= SIT_AFTER_S:
                self.posture = "sit"
                self.next_ambient_at = now + 25.0  # dexter Dr: settle after posture change
                return "sit_down"
        elif self.posture == "sit" and self.calm_since is not None:
            if calm >= SLEEP_AFTER_S + SIT_AFTER_S:
                self.posture = "asleep"
                self.next_ambient_at = float("inf")
                return "sleep_down"
            if calm < SIT_AFTER_S:
                # user was active again: stand back up
                self.posture = "stand"
                return "stand_up"
        # ambients only while calm and eligible
        if now >= self.next_ambient_at and self.posture != "asleep":
            pick = self._pick_ambient(now)
            if pick is None:
                self.next_ambient_at = now + AMBIENT_RECHECK_S
            else:
                self.last_played[pick] = now
                self.recent = [pick] + self.recent[:2]
                self.next_ambient_at = now + self.rng.uniform(*AMBIENT_GAP_S)
                return pick
        return None


@dataclass
class StrollState:
    mode: str = "waiting"              # waiting | strolling | dwelling
    next_at: float = 0.0
    target_x: int = 0
    home_x: int = 0
    dwell_until: float = 0.0


class StrollScheduler:
    """Pure stroll logic: the cat occasionally walks somewhere and back.

    step(now, x, screen_w, width) is called every UI tick (~40ms); it
    returns (new_x, event). Movement is flat-speed toward target_x; the
    caller applies new_x to the window (X11) or ignores it (Wayland,
    where self-move is a protocol no-op — the Qt layer detects that and
    stops strolling)."""

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.s = StrollState()
        self.started = False

    def pause(self, now: float) -> None:
        """Manual drag/placement: stay put for 5 minutes (dexter iPe)."""
        self.s.mode = "waiting"
        self.s.next_at = now + STROLL_PAUSE_S

    def _new_target(self, x: int, screen_w: int, width: int) -> int:
        reach = self.rng.uniform(*STROLL_REACH_PX)
        direction = -1 if self.rng.random() < 0.5 else 1
        lo, hi = 0, max(0, screen_w - width)
        t = x + int(direction * reach)
        # reject targets too close to the current spot: push to the other side
        if abs(t - x) < 100:
            t = x - int(direction * reach)
        return max(lo, min(hi, t))

    def step(self, now: float, x: int, screen_w: int, width: int,
             dt: float = 0.04) -> tuple[int, str]:
        s = self.s
        if not self.started:
            self.started = True
            s.next_at = now + self.rng.uniform(*STROLL_FIRST_S)
            s.home_x = x
        if s.mode == "waiting":
            if now >= s.next_at:
                s.target_x = self._new_target(x, screen_w, width)
                s.mode = "strolling"
                return x, "left" if s.target_x < x else "right"
            return x, ""
        if s.mode == "strolling":
            d = 1 if s.target_x > x else -1
            lo, hi = 0, max(0, screen_w - width)
            new_x = max(lo, min(hi, x + int(d * STROLL_SPEED_PX_S * dt)))
            if (d > 0 and new_x >= s.target_x) or (d < 0 and new_x <= s.target_x):
                new_x = s.target_x
                s.mode = "dwelling"
                s.dwell_until = now + self.rng.uniform(*STROLL_DWELL_S)
                return new_x, "arrived"
            return new_x, "left" if d < 0 else "right"
        # dwelling: sit there, then walk home
        if now >= s.dwell_until:
            s.target_x = s.home_x
            s.mode = "strolling"
            return x, "left" if s.target_x < x else "right"
        return x, ""
