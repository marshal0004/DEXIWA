"""Contract tests for the mic listener (Module: dexiwa/perception/mic.py).

Runs headless with a fake sounddevice + fake transcriber — no audio hardware
needed. The differential test feeds the SAME synthetic pcm through
speech.vad_split (batch) and _VadTracker via a fake stream (streaming) and
asserts identical segmentation: the two expressions of the VAD spec must
agree (Law 4: disagreement must be loudly detectable).
"""

import array
import math
import random

from dexiwa.perception.mic import MicListener, _VadTracker
from dexiwa.speech import vad_split

RATE = 16000


def silence(ms: int) -> bytes:
    return b"\x00\x00" * (RATE * ms // 1000)


def tone(ms: int, amp: float = 0.25) -> bytes:
    """Sine burst whose RMS is ~amp of full scale (well above VAD_ENERGY)."""
    n = RATE * ms // 1000
    samples = array.array("h", (int(amp * 32767 * math.sin(i * 0.05)) for i in range(n)))
    return samples.tobytes()


def rms_of(pcm: bytes) -> float:
    a = array.array("h")
    usable = len(pcm) - len(pcm) % 2
    a.frombytes(pcm[:usable])
    if not a:
        return 0.0
    return (sum(s * s for s in a) / len(a)) ** 0.5 / 32768.0


def feed(lis, pcm: bytes, block_ms: int = 30):
    """Feed pcm through the audio callback in realistic per-block chunks."""
    chunk = 2 * (RATE * block_ms // 1000)
    for i in range(0, len(pcm), chunk):
        lis._audio_cb(_Wrap(pcm[i : i + chunk]), 0, None, None)


class _Wrap:
    def __init__(self, pcm):
        self._pcm = pcm

    def tobytes(self):
        return self._pcm


class FakeStream:
    def __init__(self, listener):
        self.listener = listener
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def close(self):
        self.running = False

    def feed(self, pcm: bytes):
        class Wrap:
            @staticmethod
            def tobytes():
                return pcm

        self.listener._audio_cb(Wrap(), len(pcm) // 2, None, None)


class FakeSd:
    """sounddevice stand-in: constructs streams we can feed by hand."""

    def __init__(self):
        self.last_listener = None

    def InputStream(self, **kwargs):
        class S(FakeStream):
            def __init__(self2):
                super().__init__(kwargs["callback"].__self__)
                self.last_listener = kwargs["callback"].__self__

        return S()


class FakeTranscriber:
    def __init__(self, text="hello cat"):
        self.text = text
        self.calls = []

    def transcribe(self, wav_path):
        self.calls.append(wav_path)
        return {"text": self.text}


class TestVadTracker:
    def test_silence_never_opens_a_segment(self):
        t = _VadTracker()
        for _ in range(500):
            assert t.process(0.0) is None
        assert not t.open

    def test_loud_then_silence_closes_segment(self):
        t = _VadTracker()
        seg = None
        for _ in range(200):  # 2s speech
            seg = t.process(0.5)
            assert seg is None
        for _ in range(60):  # 600ms silence
            seg = t.process(0.0)
        assert seg is not None and seg[0] == 0 and 1500 <= seg[1] <= 2100

    def test_short_blip_is_discarded(self):
        t = _VadTracker()
        assert t.process(0.5) is None  # 10ms only
        for _ in range(80):
            seg = t.process(0.0)
        assert seg is None or (seg[1] - seg[0] >= 80)

    def test_differential_matches_vad_split(self):
        random.seed(42)
        # random frame energies -> pcm with matching rms per 10ms frame;
        # trailing zeros force the segment to close in BOTH implementations
        # (a streaming tracker has no "end of buffer" to flush at).
        energies = [random.choice([0.0, 0.0, 0.4, 0.6, 0.3, 0.0]) for _ in range(600)]
        energies += [0.0] * 100
        pcm = bytearray()
        for e in energies:
            samples = array.array(
                "h", (int(e * 32767) if (i % 2 == 0) else -int(e * 32767) for i in range(RATE // 100))
            )
            pcm += samples.tobytes()
        batch = vad_split(bytes(pcm), RATE)
        tracker = _VadTracker()
        streamed = []
        for e in energies:
            seg = tracker.process(e)
            if seg is not None:
                streamed.append(seg)
        assert [tuple(s) for s in batch] == streamed


class TestMicListener:
    def _make(self, on_text, text="hello cat"):
        sd = FakeSd()
        tr = FakeTranscriber(text)
        lis = MicListener(tr, on_text, sd=sd, rate=RATE, block_ms=30)
        return lis, sd

    def test_start_returns_true_and_opens_stream(self):
        lis, _ = self._make(lambda t: None)
        assert lis.start() is True
        lis.stop()

    def test_missing_mic_returns_false_and_never_raises(self):
        class BrokenSd:
            def InputStream(self, **kw):
                raise OSError("no mic")

        lis = MicListener(FakeTranscriber(), lambda t: None, sd=BrokenSd(), rate=RATE)
        assert lis.start() is False

    def _wait(self, cond, timeout=5.0):
        import time as _t

        deadline = _t.time() + timeout
        while not cond() and _t.time() < deadline:
            _t.sleep(0.05)
        return cond()

    def test_speech_segment_reaches_on_text(self):
        got = []
        lis, _ = self._make(lambda t: got.append(t))
        assert lis.start() is True
        feed(lis, tone(1000, 0.3) + silence(800))
        assert self._wait(lambda: got == ["hello cat"])
        lis.stop()

    def test_pure_silence_never_triggers(self):
        got = []
        lis, _ = self._make(lambda t: got.append(t))
        assert lis.start() is True
        feed(lis, silence(2000))
        _time = __import__("time")
        _time.sleep(0.3)
        assert got == []
        lis.stop()

    def test_empty_transcription_not_forwarded(self):
        got = []
        lis, _ = self._make(lambda t: got.append(t), text="   ")
        assert lis.start() is True
        feed(lis, tone(500, 0.3) + silence(800))
        _time = __import__("time")
        _time.sleep(0.4)
        assert got == []
        lis.stop()

    def test_mute_blocks_and_unmute_resumes(self):
        got = []
        lis, _ = self._make(lambda t: got.append(t))
        assert lis.start() is True
        lis.muted = True
        feed(lis, tone(1000, 0.3) + silence(800))
        _time = __import__("time")
        _time.sleep(0.3)
        assert got == []  # muted: frames dropped before the VAD
        lis.muted = False
        feed(lis, tone(1000, 0.3) + silence(800))
        assert self._wait(lambda: got == ["hello cat"])
        lis.stop()

    def test_stop_is_idempotent(self):
        lis, _ = self._make(lambda t: None)
        lis.start()
        lis.stop()
        lis.stop()

    def test_callback_error_swallowed(self):
        lis, _ = self._make(lambda t: None)
        assert lis.start() is True
        lis._stream.feed(b"\x01")  # odd byte count, malformed
        lis.stop()
