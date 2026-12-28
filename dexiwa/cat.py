"""DEXIWA's body: the REAL Dexter cat sprite player.

Uses the actual dexter-code sprites (25 animated webp clips, 39 animation
definitions parsed from the original bundle into manifest.json) with the
exact frame ranges/fps/modes the original app used.

Layout of assets: dexiwa/assets/cat/<name>.webp + manifest.json,
plus cat-still.png for the tray icon. (Extracted from the user's own
dexter-code repo dist snapshot.)

Contract (checked by tests/test_cat_sprites.py, no Qt needed):
- ClipBook.load() parses manifest.json; clip(name) returns the definition
  dict and raises KeyError for unknown clips.
- SpriteBook.frame(sprite, idx) decodes any frame of a webp via PIL, wraps
  idx modulo the real frame count; missing file raises FileNotFoundError.
- AnimPlayer pure logic: play(clip) starts a clip; tick() advances per clip
  fps; loop clips wrap in [range]; once clips stop at range end and set
  done=True; after done, the window falls back to idle.
- state_to_clip maps agent states -> clip names; unknown state raises.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .ambient import AMBIENT_STATES, AMBIENT_PLAY_S, BehaviorScheduler, StrollScheduler
from .convo import get_convo
from .island import METER_BARS, IslandModel

ASSETS_DIR = Path(__file__).parent / "assets" / "cat"


class ClipBook:
    def __init__(self, clips: dict, sprites: dict):
        self.clips = clips
        self.sprites = sprites  # name -> {file, frames, size}

    @staticmethod
    def load(manifest_path: str | Path | None = None) -> "ClipBook":
        p = Path(manifest_path) if manifest_path else ASSETS_DIR / "manifest.json"
        data = json.loads(p.read_text())
        return ClipBook(data["clips"], data["sprites"])

    def clip(self, name: str) -> dict:
        if name not in self.clips:
            raise KeyError(f"unknown clip: {name}")
        return self.clips[name]

    def has(self, name: str) -> bool:
        return name in self.clips

    def frame_count(self, name: str) -> int:
        c = self.clip(name)
        sprite = self.sprites.get(c["source"], {})
        return sprite.get("frames", 1)


@dataclass
class SpriteFrameSource:
    """One webp + its decoded frames (PIL), cached in RAM."""

    path: Path
    frames: list = field(default_factory=list)
    n: int = 0
    duration_ms: list = field(default_factory=list)

    def ensure(self):
        if self.frames:
            return
        from PIL import Image

        im = Image.open(self.path)
        self.n = getattr(im, "n_frames", 1)
        for i in range(self.n):
            im.seek(i)
            self.frames.append(im.convert("RGBA"))
            self.duration_ms.append(im.info.get("duration", 100))

    def frame(self, idx: int):
        self.ensure()
        return self.frames[idx % self.n]


class SpriteBook:
    def __init__(self, assets_dir: Path):
        self.dir = Path(assets_dir)
        self._cache: dict[str, SpriteFrameSource] = {}

    @staticmethod
    def load(assets_dir: str | Path | None = None) -> "SpriteBook":
        d = Path(assets_dir) if assets_dir else ASSETS_DIR
        return SpriteBook(d)

    def source(self, sprite_name: str) -> SpriteFrameSource:
        if sprite_name not in self._cache:
            p = self.dir / f"{sprite_name}.webp"
            if not p.is_file():
                raise FileNotFoundError(f"sprite missing: {p}")
            self._cache[sprite_name] = SpriteFrameSource(p)
        return self._cache[sprite_name]

    def frame(self, sprite_name: str, idx: int):
        return self.source(sprite_name).frame(idx)


class AnimPlayer:
    """Pure animation logic. tick() advances; paints pull (sprite, frame)."""

    def __init__(self, book: ClipBook):
        self.book = book
        self.current: str | None = None
        self.frame_idx = 0
        self.tick_count = 0
        self.done = False
        self.fps_override: int | None = None

    def play(self, clip: str, fps: int | None = None):
        if not self.book.has(clip):
            raise KeyError(f"unknown clip: {clip}")
        if self.current == clip and not self.done:
            return  # already playing
        self.current = clip
        self.frame_idx = 0
        self.tick_count = 0
        self.done = False
        self.fps_override = fps

    def _clip_def(self) -> dict:
        return self.book.clip(self.current)

    def _range(self) -> tuple[int, int]:
        d = self._clip_def()
        r = d.get("range")
        if r:
            return r[0], r[1]
        n = self.book.frame_count(self.current)
        return 0, n - 1

    def tick(self):
        """Advance one frame (caller drives the timer at the clip fps)."""
        if self.current is None:
            return
        self.tick_count += 1
        d = self._clip_def()
        lo, hi = self._range()
        if d.get("mode", "loop").startswith("once"):
            if self.frame_idx < hi:
                self.frame_idx += 1
                if self.frame_idx >= hi and d.get("mode") in ("once", "once-reverse"):
                    self.done = True
            else:
                self.done = True
        else:  # loop
            self.frame_idx = lo + ((self.frame_idx + 1 - lo) % (hi - lo + 1))

    def frame(self):
        if self.current is None:
            return None
        lo, hi = self._range()
        return lo, hi, min(self.frame_idx, hi)

    def fps(self) -> int:
        if self.fps_override:
            return self.fps_override
        return self._clip_def().get("fps", 8)

    def sprite_name(self) -> str:
        return self._clip_def()["source"]


STATE_CLIPS = {
    "idle": "idle",
    "armed": "armed",
    "listening": "listening",
    "listening_in": "listening-in",
    "listening_out": "listening-out",
    "thinking": "thinking",
    "thinking_in": "thinking-in",
    "thinking_out": "thinking-out",
    "speaking": "speaking",
    "walk_left": "walk-left",
    "walk_right": "walk-right",
    "drag_left": "drag-left",
    "drag_right": "drag-right",
    "sleep": "asleep-idle",
    "sleep_down": "sleep-down",
    "sleep_up": "sleep-up",
    "sit_down": "sit-down",
    "sit_idle": "sit-idle",
    "stand_up": "stand-up",
    "portal_in": "portal-in",
    "portal_out": "portal-out",
    "drop": "drop",
    "thumbs_up": "react-success",
    "idea": "react-idea",
    "confused": "react-confused",
    "sad": "react-sad",
    "angry": "react-error",
    "coffee": "amb-coffee",
    "reading": "amb-reading",
    "glasses": "amb-glasses",
    "phone": "amb-phone",
    "clipboard": "amb-clipboard",
    "hero": "launch-entrance",
    "siu": "react-siu",
    "six_seven": "react-six-seven",
}


def state_to_clip(state: str) -> str:
    """Agent state name -> Dexter clip name (KeyError on unknown)."""
    return STATE_CLIPS[state]


# ---- pure click/drag decision logic (headless-testable, no Qt) ----
# Root cause this fixes (live log 2026-12-24): every left press played the
# drag clip ("dancing") and self.move() delta-drag, which is a SILENT NO-OP
# on Wayland (clients may not move their own windows). The walk clips were
# dead code. Now: press+release inside time/dist budget = a click (pet
# reaction); beyond it = a drag (compositor system-move on Wayland, delta
# fallback on X11) with direction-correct walk animation.
CLICK_MAX_MS = 500      # held longer than this (without moving) = not a click
CLICK_MAX_DIST_PX = 8   # moved farther than this = a drag, not a click

# petting reaction when the cat is plain-clicked
PET_STATES = ("siu", "thumbs_up", "idea")
PET_LINES = ("meow~", "purrr…", "hi boss!", "*stretches*")


def classify_press(dx_px: int, dy_px: int, held_ms: float,
                   max_ms: float = CLICK_MAX_MS,
                   max_dist: int = CLICK_MAX_DIST_PX) -> str:
    """Pure: decide press+release intent -> 'click' or 'drag'.

    Movement is what makes a drag — on Wayland the compositor only moves
    the window once the pointer travels, so a long still hold is just the
    user holding the cat (still a pet). held_ms is kept in the signature
    for future use (e.g. long-press gestures) but does not flip the
    verdict on its own.
    """
    if abs(dx_px) + abs(dy_px) <= max_dist:
        return "click"
    return "drag"


def walk_state_for(dx_px: int) -> str | None:
    """Pure: horizontal movement -> the state whose clip faces that way."""
    if dx_px > 0:
        return "walk_right"
    if dx_px < 0:
        return "walk_left"
    return None


def pet_reaction(roll: float) -> tuple[str, str]:
    """Pure: roll in [0,1) -> (state, line). Deterministic, testable."""
    i = int(roll * len(PET_STATES)) % len(PET_STATES)
    j = int(roll * len(PET_LINES)) % len(PET_LINES)
    return PET_STATES[i], PET_LINES[j]


def has_display() -> bool:
    import os

    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def prefer_xcb_platform(display: str | None, wayland: str | None,
                        forced: str | None) -> str | None:
    """Which QT_QPA_PLATFORM to force before QApplication is created. Pure.

    Root cause this fixes (live 2026-12-25): on a Wayland session Qt picks
    the wayland QPA, where clients may NOT position their own windows —
    self.move() is a silent protocol no-op. The reference apps the cat is
    modeled on (dexter-code and opensky) are Electron, which on Linux
    renders through XWayland by default: there window geometry is honored.
    Live symptoms: the island parked mid-screen instead of top, the cat
    spawned mid-screen and never strolled. Whenever an X display exists
    (X11 or XWayland) we run on xcb exactly like the reference apps; only a
    pure-Wayland machine (no DISPLAY at all) keeps the wayland QPA.
    """
    if forced:
        return None  # the user forced a platform: never override it
    if display:
        return "xcb"
    if wayland:
        return "wayland"
    return None


def spawn_point(screen_w: int, screen_h: int, win_w: int, win_h: int,
                margin: int = 28) -> tuple[int, int]:
    """Dexter's spawn spot: bottom-center of the screen. Pure, clamped."""
    x = max(0, (screen_w - win_w) // 2)
    y = max(0, screen_h - win_h - margin)
    return x, y


def cat_busy(listening_on: bool, thinking_on: bool,
             speaking_until: float, now: float) -> bool:
    """Is the cat busy RIGHT NOW? Pure predicate (checked by tests).

    speaking_until/now must be the SAME clock: the monotonic clock (v13.2 —
    a wall clock can step under NTP and extend busy; references: freefall
    tracks playback with a monotonic playing_until, agent.py).

    Root cause this fixes (live 2026-12-25): busy was read off the island
    lane, which sticks at "speaking" FOREVER after the cat says anything
    (nothing resets it) — so ambient behaviors and strolls were permanently
    disabled after the first spoken line and the cat froze. The truth is
    the explicit on/off lane events + the bubble window."""
    return bool(listening_on or thinking_on or now < speaking_until)


def create_tray(app, win, icon, tray_cls, menu_cls, tooltip="DEXIWA — local desktop cat"):
    """Create the tray icon only if the desktop actually has a system tray.

    Root cause this guards: on Wayland/GNOME (no StatusNotifierWatcher
    registered on the session bus) Qt's DBus tray backend fails with
    "org.freedesktop.DBus.Error.ServiceUnknown: The name is not activatable".

    Contract (checked by tests/test_tray.py with fake Qt classes, no display):
    - precondition: app and win are live Qt objects, icon is a QIcon.
    - postcondition (tray available): returns the tray object; its context
      menu contains "Quit DEXIWA" wired to app.quit; tooltip is set; show()
      was called exactly once; win is NOT touched (frame condition).
    - postcondition (tray unavailable): returns None; tray_cls is never
      constructed; nothing is shown; win and app are unchanged.
    - postcondition (Qt raises anything): same as unavailable, no exception
      escapes.
    - totality: never raises.
    """
    try:
        if not tray_cls.isSystemTrayAvailable():
            print("[info] no system tray on this desktop — right-click the cat to quit")
            return None
        tray = tray_cls(icon)
        menu = menu_cls()
        quit_a = menu.addAction("Quit DEXIWA")
        quit_a.triggered.connect(app.quit)
        tray.setContextMenu(menu)
        tray.setToolTip(tooltip)
        tray.show()
        return tray
    except Exception as e:  # Qt backend errors must never kill the cat
        print(f"[info] system tray unavailable ({type(e).__name__}) — right-click the cat to quit")
        return None


def draw_bubble(p, window_width: int, text: str):
    """Paint the speech bubble. Module-level so tests can call it with a
    real QPainter headlessly.

    Contract (tests/test_live_fixes2.py): never raises for any text
    (empty, long, multiline). The text draw uses the 3-argument
    drawText(QRect, flags, str) — PyQt6 has NO 2-argument overload (live
    crash 2026-12-25: TypeError in paintEvent -> core dump)."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QColor, QFont, QPen

    shown = text if len(text) <= 90 else text[:88] + "…"
    p.setFont(QFont("Sans-serif", 10))
    rect = p.boundingRect(window_width - 190, 10, 180, 100, 0, shown)
    p.setPen(QPen(QColor(60, 40, 100), 2))
    p.setBrush(QColor(255, 255, 255, 235))
    p.drawRoundedRect(rect.adjusted(-8, -4, 8, 8), 12, 12)
    p.setPen(QPen(QColor(40, 30, 70)))
    # flags argument is mandatory in PyQt6: alignment | word wrap
    p.drawText(rect, int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap), shown)


def draw_island(p, w: int, h: int, lines: list[str],
                 accent: tuple = (124, 148, 255), level: float = 0.0,
                 phase: float = 0.0):
    """Paint the top-bar status island — v11 glass edition.

    Module-level so tests can call it headlessly, like draw_bubble. The
    v4 pill was one flat violet rectangle; this one borrows the reference
    apps' HUD discipline (DeskDive HUD, divemakeup LiveBar, Freefall's
    pill): a gradient glass pill with a LANE-COLORED pulse chip, an
    optional live VU meter fed by the mic (level 0..1), and lane accents
    readable across the room. Signature is backward compatible: the 4
    original args render the calm pill.

    Contract (tests/test_live_fixes3.py, kept): never raises for 0-2
    lines, any text; uses only the verified 3-argument drawText overload.
    """
    import math

    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPen

    ar, ag, ab = accent
    # -- pill: vertical glass gradient, lane-tinted border --
    grad = QLinearGradient(0, 0, 0, h)
    grad.setColorAt(0.0, QColor(30, 24, 58, 240))
    grad.setColorAt(1.0, QColor(14, 11, 30, 246))
    p.setBrush(QBrush(grad))
    p.setPen(QPen(QColor(ar, ag, ab, 190), 1))
    p.drawRoundedRect(0, 0, w, h, h // 2, h // 2)
    # -- the lane chip: a dot that pulses while the lane is alive --
    pulse = 0.5 + 0.5 * abs(math.sin(float(phase) * 2.4))
    r = max(4, h // 9)
    p.setPen(QPen(Qt.PenStyle.NoPen))
    p.setBrush(QColor(ar, ag, ab, int(90 + 165 * pulse)))
    p.drawEllipse(h // 3 - r, h // 2 - r, 2 * r, 2 * r)
    # -- the VU meter: METER_BARS amber bars, lit up to the live level --
    meter_w = 0
    level = max(0.0, min(1.0, float(level or 0.0)))
    if level > 0.02:
        bar_w, gap = 4, 3
        meter_w = METER_BARS * (bar_w + gap)
        full = h // 2 - 12
        for i in range(METER_BARS):
            on = level >= (i + 1) / METER_BARS * 0.92
            bh = full * ((i + 1) / METER_BARS) ** 0.6
            x = w - meter_w - 12 + i * (bar_w + gap)
            color = QColor(ar, ag, ab) if on else QColor(120, 112, 150, 120)
            p.setBrush(color)
            p.drawRoundedRect(int(x), int(h / 2 + 6 - bh), bar_w, int(bh) + 2,
                               1, 1)
    # -- text, kept exactly the v4 placement (shifted for the chip) --
    p.setPen(QPen(QColor(240, 238, 255)))
    p.setFont(QFont("Sans-serif", 9))
    y = 14
    text_w = max(40, w - 20 - (meter_w + 16) - 12)
    for line in lines[:2]:
        p.drawText(20, y, text_w, 24,
                   int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                   line)
        y += 26


def run_gui(agent=None, cfg=None, use_mic: bool = True) -> int:
    """The real-Dexter overlay window. Needs a display; returns Qt exit code.

    use_mic: open the microphone so the cat can hear you; pass --no-mic on
    the desktop to force the terminal-input fallback instead.
    """
    if not has_display():
        raise RuntimeError("no DISPLAY/WAYLAND_DISPLAY: use --headless")
    # Reference-app platform choice (dexter-code/opensky are Electron: they
    # render through XWayland on Linux, where window positioning works).
    # Set BEFORE any PyQt6 import: the QPA platform is picked at load time.
    import os

    platform = prefer_xcb_platform(
        os.environ.get("DISPLAY"), os.environ.get("WAYLAND_DISPLAY"),
        os.environ.get("QT_QPA_PLATFORM"),
    )
    if platform is not None:
        os.environ["QT_QPA_PLATFORM"] = platform
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtGui import QColor, QImage, QIcon, QPainter, QPixmap
    from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

    book = ClipBook.load()
    sprites = SpriteBook.load()

    class CatWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("DEXIWA")
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.resize(200, 230)
            self._drag = None
            self._press_pos = None   # click-vs-drag tracking (see handlers)
            self._press_t = 0.0
            self._dragged = False
            self.player = AnimPlayer(book)
            self.player.play("idle")
            self.bubble_text = ""
            self.bubble_until = 0.0
            # explicit lane flags (the island lane is display state, NOT a
            # busy source — see cat_busy; listening/thinking come in paired
            # True/False events from the agent loop)
            self._listening_on = False
            self._thinking_on = False
            self._last_frame_time = 0.0
            self._qt_frames: dict[tuple, QImage] = {}

            # Dexter's idle life (2026-12-25 port): ambient behaviors,
            # posture sit/sleep, and strolls across the screen.
            self.behaviors = BehaviorScheduler()
            self.strolls = StrollScheduler()
            self._ambient_until = 0.0
            self._stroll_move_works = None  # None=unprobed; False=Wayland no-op
            self._stroll_last_x = None
            # the status island model (pure; rendered by StatusIsland below)
            self.island = IslandModel()

            self.events: queue.Queue = queue.Queue()
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._tick)
            self.timer.start(40)
            self._pending_after = None  # loop-clip to play once a once-clip ends

        # ---- agent hooks ----
        def say(self, text: str):
            # v13.2: the bubble window is MONOTONIC (wall clocks step under
            # NTP and stretch busy — live flake 2026-12-28: the island stuck
            # at "speaking" past its 4 s window on the e2e check). The lane
            # itself settles on the explicit "spoken" event (audio drained)
            # — localdive response.audio.stopped — with the 40 ms tick
            # settle kept as the opensky-style guarded safety net.
            self.bubble_text = text
            self.bubble_until = time.monotonic() + max(4, min(14, 0.05 * len(text)))
            self.set_state("speaking")
            self.island.update("speaking", time.time(), reply=text)
            self.behaviors.note_activity(time.time())

        def _settle_speaking(self, text: str | None = None):
            """Speech is OVER: free the lane (v13.2, reference-verified).

            localdive session/duplex.py: the TTS worker blocks, then posts
            back; _silent("done") publishes response.audio.stopped and the
            UI restores state — speaking->idle is an explicit done event,
            never a display-state guess. JARVIS main.py:3081 gates the same
            release on turn_done AND an empty audio queue; dexter-code's
            waitForPlaybackToFinish requires server-done AND queue-drained
            AND 250 ms silence. Guards here (opensky bar.js:347 re-checks
            the mode inside the callback; NOCA tasks.go EndedAt once-guard
            swallows late events):
            - a live listening/thinking lane always wins (never downgraded);
            - a late "spoken" for an older line can't settle a newer one
              (text must match the LAST said line).
            """
            if self._listening_on or self._thinking_on:
                return
            if self.island.lane != "speaking":
                return
            if text is not None and self.bubble_text != text:
                return  # a newer line is on the pill; this done event is stale
            self.island.update("idle", time.time())
            self.behaviors.note_activity(time.monotonic())

        def enter(self):
            """Dexter's arrival (dexter-code launch-entrance): the portal
            clip plays once (~2.1s, range [9,60] @ 24fps), then the loop
            falls back to idle; the greeting bubble/TTS runs in parallel."""
            try:
                self.set_state("hero")  # launch-entrance, mode once
            except KeyError:
                pass

        def listening(self, on: bool):
            self._listening_on = bool(on)
            self.set_state("listening_in" if on else "listening_out")
            if on:
                self.island.update("listening", time.time())
                self.behaviors.note_busy(time.time())
            else:
                self.island.update("idle", time.time())

        def thinking(self, on: bool):
            self._thinking_on = bool(on)
            self.set_state("thinking_in" if on else "thinking_out")
            if on:
                self.island.update("thinking", time.time())
                self.behaviors.note_busy(time.time())
            else:
                self.island.update("idle", time.time())
                self.behaviors.note_activity(time.time())

        def acting(self):
            """A tool is running right now (instant/decision lane hit)."""
            self.island.update("acting", time.time())
            self.behaviors.note_busy(time.time())

        def set_state(self, state: str):
            try:
                clip = state_to_clip(state)
            except KeyError:
                return
            self.player.play(clip)

        def _drain_events(self):
            """Apply worker-thread events on the UI thread (Qt is not thread-safe)."""
            try:
                while True:
                    kind, val = self.events.get_nowait()
                    if kind == "say":
                        self.say(val)
                    elif kind == "listening":
                        self.listening(val)
                    elif kind == "thinking":
                        self.thinking(val)
                    elif kind == "acting":
                        self.acting()
                    elif kind == "spoken":
                        # v13.2: the audio pipeline DRAINED — speech is over.
                        # localdive pattern (duplex.py _spoken -> _silent
                        # ("done") -> response.audio.stopped): release the
                        # speaking lane on the real end of audio, not on a
                        # bubble-expiry guess.
                        self._settle_speaking(val if isinstance(val, str) else None)
                    elif kind == "heard":
                        # the user said something: show it in the island
                        # IMMEDIATELY (Freefall/Opensky pattern: you see
                        # what was heard before any model runs)
                        self.island.update("listening", time.time(), heard=val)
                        self.behaviors.note_busy(time.time())
                    elif kind == "partial":
                        # LIVE speech-to-text: what the ears decoded so far,
                        # while the user is STILL talking (divemakeup
                        # LiveBar.SetHeard pattern). The island's heard
                        # text is replaced by the newest partial.
                        try:
                            self.island.update("listening", time.time(), heard=val)
                        except Exception:
                            pass  # UI feedback must never break the loop
                    elif kind == "level":
                        # v11: mic loudness block — the island's VU meter
                        # (divemakeup LiveBar level). Clamped inside.
                        try:
                            self.island.note_level(float(val), time.time())
                        except Exception:
                            pass
            except queue.Empty:
                pass

        # ---- animation + ambient life ----
        def _tick(self):
            self._drain_events()
            now = time.monotonic()
            # busy truth: explicit lane flags + the bubble window (cat_busy).
            # The island LANE must never gate life again: it sticks at
            # "speaking" after the first spoken line and froze the cat
            # (live 2026-12-25: no ambient, no strolls, dead cat).
            # v13.2: monotonic clock end-to-end (bubble anchor, busy math,
            # settle deadline) — wall-clock steps can no longer stretch
            # the busy window; the settle call itself is the guarded
            # opensky-style callback (re-checks lane + live flags inside).
            busy = cat_busy(self._listening_on, self._thinking_on,
                            self.bubble_until, time.monotonic())
            if self.island.lane == "speaking" and time.monotonic() > self.bubble_until:
                self._settle_speaking()  # safety net: the bubble window ran out
            # strolls: only while not busy and enabled (the xcb platform
            # choice makes self.move() honored on X11 AND XWayland, like
            # the Electron reference apps; pure-Wayland keeps the no-op)
            if getattr(cfg, "stroll_enabled", True) and not busy:
                self._stroll_step(now)
            interval = 1.0 / max(1, self.player.fps())
            if now - self._last_frame_time >= interval:
                self._last_frame_time = now
                self.player.tick()
                if self.player.done:
                    self.set_state("idle")
                    # a once-clip just ended: play its follow-up loop
                    # (sit-down -> sit-idle, sleep-down -> asleep-idle)
                    if getattr(self, "_pending_after", None) is not None:
                        apply_after = self._pending_after
                        self._pending_after = None
                        apply_after()
                if (getattr(cfg, "ambient_enabled", True) and not busy
                        and now >= self._ambient_until):
                    self._ambient_step(now)
                self.update()

        def _ambient_step(self, now: float):
            """Dexter's idle behaviors: coffee/reading/phone/glasses/sit/sleep."""
            state = self.behaviors.tick(now)
            if state is None:
                return
            get_convo().ambient(state)
            try:
                self.set_state(state)
            except KeyError:
                return
            if state in AMBIENT_STATES:
                self._ambient_until = now + AMBIENT_PLAY_S
            elif state == "sit_down":
                # sit-idle loops after the once clip
                self._ambient_until = now + 4.0
                self._after_ambient("sit_idle")
            elif state == "sleep_down":
                self._ambient_until = now + 4.0
                self._after_ambient("sleep")

        def _after_ambient(self, state: str):
            """Queue the follow-up loop clip after a once-clip finishes."""
            def _apply():
                try:
                    self.set_state(state)
                except KeyError:
                    pass
            # reuse the frame timer: check every tick until the once-clip is done
            self._pending_after = _apply

        def _stroll_step(self, now: float):
            """Move the window toward the stroll target; animate walking."""
            screen = self.screen() or QApplication.instance().primaryScreen()
            if screen is None:
                return
            g = screen.availableGeometry()
            new_x, event = self.strolls.step(now, self.x(), g.width(), self.width())
            if not event:
                return
            if event in ("left", "right"):
                if self._stroll_move_works is None:
                    # probe: does self.move() actually work here (X11 yes,
                    # Wayland no-op)? One move + compare settles it.
                    self.move(new_x, self.y())
                    self._stroll_move_works = (self.x() == new_x)
                    self._stroll_last_x = self.x()
                elif self._stroll_move_works:
                    self.move(new_x, self.y())
                if self._stroll_move_works:
                    self.set_state("walk_left" if event == "left" else "walk_right")
                else:
                    # Wayland: can't self-move; walk in place briefly, then stop
                    self.set_state("walk_left" if event == "left" else "walk_right")
                    self.strolls.pause(now)
                    self._stroll_last_x = self.x()
            elif event == "arrived":
                self.set_state("idle")
            self._stroll_last_x = self.x()

        def _qt_frame(self, sprite: str, idx: int) -> QImage:
            key = (sprite, idx)
            if key not in self._qt_frames:
                pil = sprites.frame(sprite, idx)
                data = pil.tobytes("raw", "RGBA")
                img = QImage(
                    data, pil.width, pil.height, 4 * pil.width,
                    QImage.Format.Format_RGBA8888,
                )
                self._qt_frames[key] = img.copy()  # detach from temp buffer
            return self._qt_frames[key]

        # ---- drag / click ----
        # Wayland: globalPosition() cannot be trusted AND self.move() is a
        # protocol no-op (only the compositor may move windows). So:
        #   - press starts Qt's startSystemMove() — the xdg-shell sanctioned
        #     drag; works on Wayland and X11 alike
        #   - move events only pick the walk_left/walk_right clip direction
        #     (the compositor moves the window; we just animate)
        #   - release inside the click budget (short + no travel) = pet the
        #     cat: a happy reaction clip + a spoken line, not a dead drag
        def mousePressEvent(self, e):
            self._press_pos = e.position().toPoint()
            self._press_global = None
            self._press_t = time.monotonic()
            self._dragged = False
            self.behaviors.note_activity(time.monotonic())
            try:
                self.windowHandle().startSystemMove()
            except Exception:
                self._drag = e.position().toPoint()  # X11 fallback: delta drag

        def mouseMoveEvent(self, e):
            if self._press_pos is None:
                return
            dx = e.position().x() - self._press_pos.x()
            dy = e.position().y() - self._press_pos.y()
            if self._drag is not None:
                # X11 fallback (startSystemMove failed): classic delta drag
                self.move(self.pos() + (e.position().toPoint() - self._drag))
                self._drag = e.position().toPoint()
            if abs(dx) + abs(dy) > CLICK_MAX_DIST_PX:
                self._dragged = True
                st = walk_state_for(int(dx))
                if st is not None:
                    self.set_state(st)

        def mouseReleaseEvent(self, e):
            held_ms = (time.monotonic() - self._press_t) * 1000.0
            dx = e.position().x() - self._press_pos.x()
            dy = e.position().y() - self._press_pos.y()
            kind = classify_press(int(dx), int(dy), held_ms)
            self._press_pos = None
            self._drag = None
            if kind == "drag":
                self.set_state("idle")
                # manual placement: stay put for a while (dexter's rule)
                self.strolls.pause(time.monotonic())
                return
            # plain click = pet the cat
            state, line = pet_reaction(
                (time.monotonic() % 1.0)
            )
            self.say(line)
            if getattr(self, "on_pet", None):
                try:
                    self.on_pet()
                except Exception:
                    pass

        def contextMenuEvent(self, e):
            # Fallback quit path for desktops without a system tray.
            m = QMenu()
            mic = getattr(self, "mic", None)
            if mic is not None:
                label = "Mute mic" if not mic.muted else "Unmute mic"
                m.addAction(label).triggered.connect(
                    lambda: (setattr(mic, "muted", not mic.muted), self._mic_state())
                )
            m.addAction("Hide cat").triggered.connect(self.hide)
            m.addAction("Show cat").triggered.connect(self.show)
            m.addAction("Quit DEXIWA").triggered.connect(QApplication.instance().quit)
            m.exec(e.globalPos())

        def _mic_state(self):
            mic = getattr(self, "mic", None)
            if mic is not None:
                self.say("mic muted" if mic.muted else "listening again")

        # ---- paint ----
        def paintEvent(self, _):
            f = self.player.frame()
            if f is None:
                return
            _lo, _hi, idx = f
            sprite = self.player.sprite_name()
            img = self._qt_frame(sprite, idx)
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.drawImage(self.rect(), img)
            if self.bubble_text and time.monotonic() < self.bubble_until:
                self._draw_bubble(p)

        def _draw_bubble(self, p: QPainter):
            draw_bubble(p, self.width(), self.bubble_text)

    class StatusIsland(QWidget):
        """The top-bar island v11: glass pill, lane accent, live VU meter.

 Pattern ported from Freefall (pill + transcript bubble), Opensky
 (bar #words), Dive Makeup (LiveBar) and DeskDive (HUD partial):
 the user ALWAYS sees the heard text and the live lane, so a slow
 model reads as "thinking", not "dead". v11: the refresh is 10 Hz
 (200 -> 100 ms) so the lane chip pulses and the mic meter dances;
 the pill fades in/out instead of popping; the accent + level + phase
 come from the pure snapshot (island.py), never computed here."""

        def __init__(self, model: IslandModel):
            super().__init__()
            self.model = model
            self.setWindowTitle("DEXIWA island")
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.resize(420, 56)
            self._lines: list[str] = []
            self._opacity = 0.0
            self._target_opacity = 0.0
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._refresh)
            self._timer.start(100)  # 10 Hz: the chip pulse + VU meter move
            self._place_top_center()

        def _place_top_center(self):
            """Park top-center of the primary screen's work area — opensky's
            bar anchor (BarBounds.place: center = area.x + area.width/2,
            top = area.y + 7). Honored on X11/XWayland (the xcb platform
            this app now prefers); a pure-Wayland session keeps the
            compositor's placement — display still works, position may not."""
            screen = QApplication.instance().primaryScreen()
            if screen is None:
                return
            g = screen.availableGeometry()
            from .island import island_point

            self.move(*island_point(g.x(), g.y(), g.width(), self.width()))

        def _refresh(self):
            snap = self.model.snapshot(time.time())
            if snap["visible"]:
                self._lines = snap["lines"]
                self._accent = snap.get("accent", (124, 148, 255))
                self._level = snap.get("level", 0.0)
                self._phase = snap.get("phase", 0.0)
                self._place_top_center()
                self._target_opacity = 1.0
                if not self.isVisible():
                    self.setWindowOpacity(0.0)
                    self.show()
            else:
                self._target_opacity = 0.0
            # the fade: two 10%-steps per 100 ms tick — never a pop
            step = 0.2
            if abs(self._opacity - self._target_opacity) > 0.01:
                self._opacity += step * (1 if self._target_opacity > self._opacity else -1)
                self._opacity = max(0.0, min(1.0, self._opacity))
                self.setWindowOpacity(self._opacity)
            if self._opacity <= 0.02 and self._target_opacity == 0.0 \
                    and self.isVisible():
                self.hide()
            self.update()

        def paintEvent(self, _):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            draw_island(p, self.width(), self.height(),
                        getattr(self, "_lines", []),
                        accent=getattr(self, "_accent", (124, 148, 255)),
                        level=getattr(self, "_level", 0.0),
                        phase=getattr(self, "_phase", 0.0))

    app = QApplication.instance() or QApplication([])
    win = CatWindow()
    # Dexter's spawn spot: bottom-center of the primary screen.
    screen = app.primaryScreen()
    if screen is not None:
        g = screen.availableGeometry()
        win.move(*spawn_point(g.width(), g.height(), win.width(), win.height()))
    win.show()
    # the arrival: portal entrance clip, THEN "hi boss!" (dexter greets
    # after the portal closes — the greeting must not kill the entrance); the
    # calm clock starts NOW, so posture (sit/sleep) and the first ambient
    # behavior are on the schedule from second one.
    win.behaviors.note_activity(time.monotonic())
    win.enter()

    def _greet():
        if agent is not None and agent.speak_cb is not None:
            try:
                agent.speak_cb("hi boss!")  # bubble + TTS audio greeting
            except Exception:
                win.say("hi boss!")
        else:
            win.say("hi boss!")

    QTimer.singleShot(2300, _greet)  # launch-entrance runs ~2.1 s first

    # the status island: what you said + what the cat is doing, always visible
    island_win = None
    if cfg is None or getattr(cfg, "island_enabled", True):
        try:
            island_win = StatusIsland(win.island)
            island_win.show()
        except Exception as e:  # the island must never kill the cat
            print(f"[info] status island unavailable: {e}")
            island_win = None

    # tray: the real cat still as the icon
    icon_pixmap = QPixmap(str(ASSETS_DIR / "cat-still.png"))
    if icon_pixmap.isNull():
        icon_pixmap = QPixmap(64, 64)
        icon_pixmap.fill(QColor(150, 110, 220))
    tray = create_tray(app, win, QIcon(icon_pixmap.scaled(64, 64)), QSystemTrayIcon, QMenu)
    if tray is not None:
        tray.activated.connect(
            lambda r: win.show() if r != QSystemTrayIcon.ActivationReason.Context else None
        )

    # Ctrl+C in the terminal must quit the app (Qt swallows SIGINT otherwise;
    # the 40ms animation timer keeps Python running so the handler fires).
    import signal

    signal.signal(signal.SIGINT, lambda *_: app.quit())

    _audio_speak = None  # the original piper pipeline (agent-aware wiring below)
    if agent is not None:
        events = win.events
        # v11 self-echo guard (JARVIS core/echo.py doctrine, text domain):
        # the cat knows exactly what it just said; a mic transcript that is
        # mostly its own recent words inside the echo window is echo, not a
        # user turn. This complements the v6 blanket mic-mute (which misses
        # synthesis latency, queue lag, overlapping playbacks, long tails).
        from .voice.echo_guard import EchoGuard
        echo_guard = (EchoGuard() if getattr(cfg, "echo_guard", True)
                     else None)
        # speak(text) may run on a worker thread: bubble via the event queue
        # (UI thread), audio via the blocking piper pipeline (worker thread).
        _audio_speak = agent.speak_cb

        def speak(text):
            if echo_guard is not None:
                echo_guard.note_spoken(text)  # FIRST: the guard must know the
                # line before the mic can hear it back
            events.put(("say", text))
            get_convo().cat(text)
            if _audio_speak is not None:
                try:
                    _audio_speak(text)  # blocks until the user has heard it
                finally:
                    # v13.2 (localdive duplex.py:834-875): when the TTS call
                    # returns, POST the done event — the speaking lane is
                    # released by the real end of audio (and on TTS errors
                    # too: never strand the cat mid-"speaking").
                    events.put(("spoken", text))

        agent.speak_cb = speak

        # status lines (lane transitions) go to the terminal AND the island;
        # token-level echo is gone (agent.py no longer emits it — live
        # failure 2026-12-25: per-token prints flooded the terminal).
        def status(msg: str):
            print(f"\r{msg}", flush=True)
            lane = ("listening" if "listen" in msg.lower() else
                    "thinking" if "brain" in msg.lower() or "fast" in msg.lower() else
                    "acting" if "instant" in msg.lower() or "decision" in msg.lower() else None)
            if lane is not None:
                events.put(("acting" if lane == "acting" else
                            ("listening" if lane == "listening" else "thinking"), True))

        agent.status_cb = status

        busy = threading.Lock()

        def on_text(text: str, source: str = "heard"):
            """User said/typed something.

            Live failure 2026-12-25: the old code dropped EVERY new input
            with "one thing at a time, boss" while a (multi-minute) brain
            call held the lock. New contract:
            - the heard text is shown in the island IMMEDIATELY, always;
            - instant grammar commands (no model involved) NEVER wait;
            - anything else BARGES IN: the in-flight turn is cancelled
              (Agent.cancel(), epoch pattern) and the new input takes over
              — the Freefall/Opensky/DeskDive barge-in pattern.

            v7: every input lands in conversation.txt with its SOURCE
            (heard = microphone, typed = terminal) — the mic-vs-keyboard
            distinction is exactly what the 16-thinking mystery needs.

            v9 (freefall audio/utterance.py, MIT): the transcript cleaner
            runs BEFORE any lane. "(coughing)", "[BLANK_AUDIO]" and "♪" are
            sounds, not requests — noise-only transcripts die here, in 0ms,
            instead of burning a 2B brain turn (2026-12-27 live log). The
            log keeps the RAW heard text; the lanes see the cleaned one.
            A bare stop word ("stop", "arrête", "停止") cancels the running
            turn instead of queueing behind it.
            """
            raw = (text or "").strip()
            if not raw:
                return
            get_convo().you(raw, source)
            # v11 echo guard: a transcript of the cat's OWN last words is
            # echo, not a user turn — answer it and the cat talks to itself
            # (the exact JARVIS failure this layer exists for). Only mic
            # text is checked; typed input can never be echo.
            if source == "heard" and echo_guard is not None \
                    and not echo_guard.allow(raw):
                get_convo().think(
                    f"echo guard: dropped own-voice transcript {raw[:60]!r}")
                return
            events.put(("heard", raw))  # island: you see what was heard, always
            from .voice.utterance import clean_transcript, is_stop
            cleaned = clean_transcript(raw)
            if not cleaned:
                get_convo().think("cleaned transcript is noise-only; ignored")
                return
            if is_stop(cleaned):
                agent.cancel()  # epoch bump: the running turn unwinds quietly
                get_convo().think("stop word: in-flight turn cancelled")
                events.put(("say", "stopping, boss"))
                return
            text = cleaned
            # instant lane: zero model calls — never blocked by a busy brain
            if agent.grammar.match(text) is not None and not busy.locked():
                events.put(("acting", True))
                try:
                    agent.handle(text)
                finally:
                    events.put(("thinking", False))
                return
            if busy.locked():
                agent.cancel()  # epoch bump: the running turn unwinds quietly
                events.put(("say", "one sec — switching to that, boss"))
                if not busy.acquire(timeout=15):
                    speak("still busy, boss — try again in a moment")
                    return
            else:
                busy.acquire()
            events.put(("listening", False))
            events.put(("thinking", True))
            try:
                agent.handle(text)
            finally:
                events.put(("thinking", False))
                busy.release()

        mic_started = False
        mic = None
        if use_mic:
            try:
                from .perception.mic import make_listener

                def _on_state(open_mouth: bool):
                    # the cat plays its listening clip WHILE you talk, and
                    # the island lights up (localdive overlay/pill pattern)
                    events.put(("listening", open_mouth))

                def _on_partial(text: str):
                    # LIVE transcript: the island shows what was heard so
                    # far while the user is still talking (divemakeup
                    # LiveBar.SetHeard pattern - "newest 18 words")
                    get_convo().partial(text)
                    events.put(("partial", text))

                def _on_progress(key, done, total):
                    if total:
                        print(f"\r[voice] downloading {key}: "
                              f"{done / 1048576:.0f}/{total / 1048576:.0f} MB",
                              end="", flush=True)
                    else:
                        print(f"\r[voice] downloading {key} ...",
                              end="", flush=True)

                mic = make_listener(cfg, on_text, on_state=_on_state,
                                    on_partial=_on_partial,
                                    on_level=lambda v: events.put(("level", v)),
                                    progress=_on_progress)
                mic_started = mic is not None and mic.start()
            except Exception as e:
                print(f"[mic] unavailable: {e}")
                get_convo().err(f"mic unavailable: {e}")
        win.mic = mic
        if mic_started:
            print("[mic] listening — just talk to the cat")
            get_convo().mic("listening")
            # v6 echo guard: the piper playback mutes the mic while the cat
            # talks (speak.set_mic) — without it the mic hears the cat's own
            # voice and whisper hallucinates foreign replies to it. _audio_speak
            # is the ORIGINAL pipeline closure (agent.speak_cb was rewrapped).
            if _audio_speak is not None and hasattr(_audio_speak, "set_mic"):
                try:
                    _audio_speak.set_mic(mic)
                except Exception:
                    pass

        # Terminal input ALWAYS runs alongside the mic when stdin is a tty
        # (root cause of the dead session in the 2026-12-24 log: the mic
        # OPENED fine, so this fallback never started — then transcription
        # broke and the user had no way to talk to the cat at all).
        if sys.stdin is not None and sys.stdin.isatty():
            def _stdin_loop():
                while True:
                    try:
                        line = input("you> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        return
                    if line:
                        on_text(line, "typed")

            threading.Thread(target=_stdin_loop, daemon=True).start()
            print("[input] terminal ready — type to the cat any time")

    rc = app.exec()
    get_convo().sys("session closed")
    return rc
