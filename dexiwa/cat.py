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


def has_display() -> bool:
    import os

    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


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


def run_gui(agent=None, cfg=None, use_mic: bool = True) -> int:
    """The real-Dexter overlay window. Needs a display; returns Qt exit code.

    use_mic: open the microphone so the cat can hear you; pass --no-mic on
    the desktop to force the terminal-input fallback instead.
    """
    if not has_display():
        raise RuntimeError("no DISPLAY/WAYLAND_DISPLAY: use --headless")
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtGui import QColor, QFont, QImage, QIcon, QPainter, QPen, QPixmap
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
            self.player = AnimPlayer(book)
            self.player.play("idle")
            self.bubble_text = ""
            self.bubble_until = 0.0
            self._last_frame_time = 0.0
            self._qt_frames: dict[tuple, QImage] = {}

            self.events: queue.Queue = queue.Queue()
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._tick)
            self.timer.start(40)

        # ---- agent hooks ----
        def say(self, text: str):
            self.bubble_text = text
            self.bubble_until = time.time() + max(4, min(14, 0.05 * len(text)))
            self.set_state("speaking")

        def listening(self, on: bool):
            self.set_state("listening_in" if on else "listening_out")

        def thinking(self, on: bool):
            self.set_state("thinking_in" if on else "thinking_out")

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
            except queue.Empty:
                pass

        # ---- animation ----
        def _tick(self):
            self._drain_events()
            now = time.monotonic()
            interval = 1.0 / max(1, self.player.fps())
            if now - self._last_frame_time >= interval:
                self._last_frame_time = now
                self.player.tick()
                if self.player.done:
                    self.set_state("idle")
                self.update()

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

        # ---- drag ----
        # Wayland note: globalPosition() cannot be trusted there (compositors
        # do not report global pointer coordinates), so delta-drag via local
        # position() + our own pos() works on every backend.
        def mousePressEvent(self, e):
            self._drag = e.position().toPoint()
            self.set_state("drag_left")

        def mouseMoveEvent(self, e):
            if self._drag is not None:
                self.move(self.pos() + (e.position().toPoint() - self._drag))

        def mouseReleaseEvent(self, e):
            self._drag = None
            self.set_state("idle")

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
            if self.bubble_text and time.time() < self.bubble_until:
                self._draw_bubble(p)

        def _draw_bubble(self, p: QPainter):
            text = self.bubble_text
            shown = text if len(text) <= 90 else text[:88] + "…"
            p.setFont(QFont("Sans-serif", 10))
            rect = p.boundingRect(self.width() - 190, 10, 180, 100, 0, shown)
            p.setPen(QPen(QColor(60, 40, 100), 2))
            p.setBrush(QColor(255, 255, 255, 235))
            p.drawRoundedRect(rect.adjusted(-8, -4, 8, 8), 12, 12)
            p.setPen(QPen(QColor(40, 30, 70)))
            p.drawText(rect, shown)

    app = QApplication.instance() or QApplication([])
    win = CatWindow()
    win.show()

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

    if agent is not None:
        events = win.events
        # speak(text) may run on a worker thread: bubble via the event queue
        # (UI thread), audio via the blocking piper pipeline (worker thread).
        _audio_speak = agent.speak_cb

        def speak(text):
            events.put(("say", text))
            if _audio_speak is not None:
                _audio_speak(text)

        agent.speak_cb = speak

        # status lines (lane transitions) bubble to the terminal; the cat's
        # own "thinking" bubble state is already driven by the events queue.
        agent.status_cb = lambda msg: print(f"\r{msg}", flush=True)

        busy = threading.Lock()

        def on_text(text):
            text = (text or "").strip()
            if not text:
                return
            if not busy.acquire(blocking=False):
                speak("one thing at a time, boss")
                return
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
                from .perception.mic import MicListener
                from .speech import Transcriber

                stt_model = cfg.stt_model if cfg is not None else "small"
                mic = MicListener(Transcriber(stt_model), on_text)
                mic_started = mic.start()
            except Exception as e:
                print(f"[mic] unavailable: {e}")
        win.mic = mic
        if mic_started:
            print("[mic] listening — just talk to the cat")

            # Global hotkey: any keybind can run scripts/dexiwa-mic-toggle.sh,
            # which sends SIGUSR1 — the cat mutes/unmutes instantly. This is the
            # Wayland-safe way to have a hotkey (apps cannot grab global keys).
            def _toggle_mic(signum, frame):
                mic.muted = not mic.muted
                events.put(("say", "mic muted" if mic.muted else "listening again"))

            import signal as _signal

            _signal.signal(_signal.SIGUSR1, _toggle_mic)
        elif sys.stdin is not None and sys.stdin.isatty():
            # terminal fallback: type to the cat while the mic is dead
            def _stdin_loop():
                while True:
                    try:
                        line = input("you> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        return
                    if line:
                        on_text(line)

            threading.Thread(target=_stdin_loop, daemon=True).start()

    return app.exec()
