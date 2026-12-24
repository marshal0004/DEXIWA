"""Microphone listener: sounddevice capture -> energy VAD -> faster-whisper.

This is the ears of the cat. It exists because until now GUI mode had NO
input path at all (main.py never started a mic loop), so the cat could
never hear anything.

Contract (checked by tests/test_mic.py with fake sd + fake transcriber,
no audio hardware needed):

- _VadTracker.process(rms) is the streaming form of speech.vad_split:
  same thresholds (VAD_ENERGY, VAD_HANGOVER_MS, VAD_MIN_SPEECH_MS) and
  same segment semantics; returns (start_ms, end_ms) exactly once when a
  segment closes (and it is at least VAD_MIN_SPEECH_MS long), else None.
  Segments are force-closed at MAX_SEGMENT_MS so a stuck-open mic cannot
  grow a segment forever. Pure: no IO, testable frame by frame.
- MicListener(transcriber, on_text, sd=None, rate=16000, block_ms=30):
  - start() returns True iff an int16 mono InputStream opened. Missing
    sounddevice, missing mic, or any PortAudio error -> False, never raises.
  - The audio callback only computes RMS energies, feeds the tracker and
    buffers bytes (no blocking calls, no transcription there).
  - When a segment closes, a worker thread writes a temp wav, calls
    transcriber.transcribe(path), and calls on_text(text) iff the text is
    non-empty. Transcription errors are printed and swallowed; they never
    kill the listener and never call on_text.
  - stop() is idempotent; after it returns, no further on_text fires.
  - muted=True drops frames in the audio callback (before the VAD): no
    segment opens, nothing is transcribed; setting muted=False resumes
    normal operation on the next block. Toggle-friendly for hotkeys.
- No audio library is imported at module top (sd is injected or imported
  lazily inside start()), mirroring speech.py's discipline.
"""

from __future__ import annotations

import array
import queue
import threading
import wave
from pathlib import Path

from ..speech import VAD_ENERGY, VAD_HANGOVER_MS, VAD_MIN_SPEECH_MS, TranscriberUnavailable

MAX_SEGMENT_MS = 30_000  # force-close a segment after 30s of talking
MS_PER_FRAME = 10  # VAD frame size, same as speech.vad_split


class _VadTracker:
    """Streaming twin of speech.vad_split (differential-tested against it)."""

    def __init__(self, ms_per_frame: int = MS_PER_FRAME):
        self.msf = ms_per_frame
        self.idx = 0  # frames processed so far
        self.start_ms: float | None = None
        self.silent_ms = 0.0

    @property
    def open(self) -> bool:
        return self.start_ms is not None

    def process(self, energy: float) -> tuple[int, int] | None:
        """Feed one 10ms RMS frame (0..1 scale). Return closed segment or None."""
        now_ms = self.idx * self.msf
        self.idx += 1
        loud = energy >= VAD_ENERGY
        if loud:
            if self.start_ms is None:
                self.start_ms = now_ms
            self.silent_ms = 0.0
            if now_ms - self.start_ms >= MAX_SEGMENT_MS:
                return self._close(now_ms)
            return None
        if self.start_ms is None:
            return None
        self.silent_ms += self.msf
        if self.silent_ms >= VAD_HANGOVER_MS:
            return self._close(now_ms)
        return None

    def _close(self, now_ms: float) -> tuple[int, int] | None:
        end = now_ms - self.silent_ms
        start = self.start_ms
        self.start_ms = None
        self.silent_ms = 0.0
        if start is not None and end - start >= VAD_MIN_SPEECH_MS:
            return (int(start), int(end))
        return None


class MicListener:
    """Record mic audio, cut speech segments, transcribe, call on_text."""

    def __init__(self, transcriber, on_text, sd=None, rate: int = 16000, block_ms: int = 30):
        self.transcriber = transcriber
        self.on_text = on_text
        self.sd = sd
        self.rate = rate
        self.block_ms = block_ms
        self.muted = False  # hotkey toggle: drop frames while True
        self._stream = None
        self._worker = None
        self._stop = threading.Event()
        self._segments: "queue.Queue[bytes]" = queue.Queue()
        self._tracker = _VadTracker()
        self._buffer = bytearray()
        self._buf_lock = threading.Lock()

    # ---- lifecycle ----
    def start(self) -> bool:
        if self._worker is not None:
            return True
        sd = self.sd
        if sd is None:
            try:
                import sounddevice as sd  # type: ignore[no-redef]
            except Exception as e:
                print(f"[mic] sounddevice not available: {e}")
                return False
        try:
            blocksize = int(self.rate * self.block_ms / 1000)
            self._stream = sd.InputStream(
                samplerate=self.rate,
                channels=1,
                dtype="int16",
                blocksize=blocksize,
                callback=self._audio_cb,
            )
            self._stream.start()
        except Exception as e:
            print(f"[mic] cannot open microphone: {e}")
            self._stream = None
            return False
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._worker is not None:
            self._worker.join(timeout=2)
            self._worker = None

    # ---- audio thread ----
    def _audio_cb(self, indata, frames, time_info, status):
        """PortAudio callback: fast only — RMS + VAD + buffering."""
        if self.muted:
            return  # dropped: the cat pretends to be asleep
        try:
            pcm = bytes(indata.tobytes())
        except Exception:
            return
        frames_per_10ms = self.rate // 100
        samples = array.array("h")
        usable = len(pcm) - len(pcm) % 2
        samples.frombytes(pcm[:usable])
        was_open = self._tracker.open
        closed = None
        i = 0
        while i < len(samples):
            chunk = samples[i : i + frames_per_10ms]
            i += frames_per_10ms
            if not chunk:
                continue
            rms = (sum(s * s for s in chunk) / len(chunk)) ** 0.5 / 32768.0
            seg = self._tracker.process(rms)
            if seg is not None:
                closed = seg
        with self._buf_lock:
            if self._tracker.open or was_open:
                self._buffer.extend(pcm)
            if closed is not None:
                data = bytes(self._buffer)
                self._buffer.clear()
                self._segments.put(data)

    # ---- worker thread ----
    # circuit breaker: after this many consecutive transcription failures,
    # the listener stops trying (root cause of the repeated
    # "[mic] transcription failed: libcublas..." spam in the 2026-12-24
    # log) and announces the OFFLINE state once, clearly, with a fix.
    MAX_TRANSCRIBE_FAILURES = 3

    def _run(self):
        failures = 0
        while not self._stop.is_set():
            try:
                data = self._segments.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._transcribe(data)
                failures = 0  # success resets the breaker
            except TranscriberUnavailable as e:
                print(
                    f"[mic] transcription offline: {e}\n"
                    "[mic] type to the cat in the terminal instead; "
                    "mic segments are dropped until it is fixed"
                )
                self._drain_untranscribable()
                return
            except Exception as e:
                failures += 1
                if failures >= self.MAX_TRANSCRIBE_FAILURES:
                    print(
                        f"[mic] transcription failed {failures}x in a row "
                        f"({type(e).__name__}: {e}) — mic loop giving up; "
                        "type to the cat in the terminal instead"
                    )
                    self._drain_untranscribable()
                    return
                print(f"[mic] transcription failed ({failures}/{self.MAX_TRANSCRIBE_FAILURES}): "
                      f"{type(e).__name__}: {e}")

    def _drain_untranscribable(self):
        """Give up quietly: drop any queued segments without transcribing."""
        while True:
            try:
                self._segments.get_nowait()
            except queue.Empty:
                return

    def _transcribe(self, pcm: bytes) -> None:
        if not pcm:
            return
        path = Path("/tmp/dexiwa_utt.wav")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(pcm)
        res = self.transcriber.transcribe(str(path))
        text = (res.get("text") or "").strip()
        if text:
            self.on_text(text)
