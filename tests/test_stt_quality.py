"""STT decode hygiene (dexiwa/voice/stt.py + vad.py), pinned headlessly.

The v11 "exact words" complaint: the ears opened late (VAD threshold),
clipped onsets (no silence padding), hallucinated phantom phrases on noise
bursts. This file pins:

- SherpaSTT.transcribe(): 0.2 s silence glued to both ends fed to the
  recognizer (clipped onsets hallucinate the first word);
- the hallucination guard: whisper's documented phantom short-burst
  transcripts drop, REAL short speech keeps its words;
- SpeechDetector config passthrough: threshold/min_silence/min_speech
  reach the sherpa config object (vad.py new signature);
- load_stt() forwards pad_silence + hallucination_guard.

sherpa_onnx is faked via sys.modules (the test_mic.py eviction trick,
reversed) so the import path itself is exercised.
"""

from __future__ import annotations

import sys
import types

import pytest


@pytest.fixture(autouse=True)
def _fake_sherpa(monkeypatch):
    """A minimal sherpa_onnx module: VadModel.create returns the config."""
    fake = types.ModuleType("sherpa_onnx")

    class SileroVadModelConfig:
        def __init__(self, **kw):
            self.kw = kw

    class VadModelConfig:
        def __init__(self, **kw):
            self.kw = kw

    class _VadModel:
        @staticmethod
        def create(cfg):
            return ("vad", cfg)

    fake.SileroVadModelConfig = SileroVadModelConfig
    fake.VadModelConfig = VadModelConfig
    fake.VadModel = _VadModel
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    for name in [n for n in list(sys.modules) if n.startswith("dexiwa.voice.stt")]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield fake


class _FakeRecognizer:
    """Records the waveform it was handed; returns a scripted transcript."""

    def __init__(self, reply=""):
        self.seen = None
        self.reply = reply

    def create_stream(self):
        return self

    def accept_waveform(self, rate, samples):
        self.seen = samples

    def decode_stream(self, stream):
        pass

    @property
    def result(self):
        return types.SimpleNamespace(text=self.reply)


def _stt(reply="", pad=0.2, guard=True):
    from dexiwa.voice.stt import SherpaSTT

    return SherpaSTT(_FakeRecognizer(reply), pad_silence=pad,
                     hallucination_guard=guard)


class TestSilencePadding:
    def test_silence_glued_to_both_ends(self):
        import numpy as np

        stt = _stt()
        audio = np.ones(16000, dtype=np.float32)
        stt.transcribe(audio, 16000)
        n = int(0.2 * 16000)
        assert stt._recognizer.seen.size == audio.size + 2 * n
        assert (stt._recognizer.seen[:n] == 0).all()
        assert (stt._recognizer.seen[-n:] == 0).all()

    def test_pad_zero_keeps_audio_verbatim(self):
        import numpy as np

        stt = _stt(pad=0.0)
        audio = np.ones(1000, dtype=np.float32)
        stt.transcribe(audio, 16000)
        assert (stt._recognizer.seen == audio).all()


class TestHallucinationGuard:
    def test_phantom_short_burst_dropped(self):
        import numpy as np

        stt = _stt(reply="Thank you.")
        burst = np.ones(int(0.6 * 16000), dtype=np.float32)
        assert stt.transcribe(burst, 16000) == ""

    def test_real_short_speech_kept(self):
        import numpy as np

        # a real short sentence saying thank you must survive
        stt = _stt(reply="Thank you.")
        long_enough = np.ones(int(1.5 * 16000), dtype=np.float32)
        assert stt.transcribe(long_enough, 16000) == "Thank you."

    def test_guard_disabled_keeps_phantom(self):
        import numpy as np

        stt = _stt(reply="Thank you.", guard=False)
        burst = np.ones(int(0.6 * 16000), dtype=np.float32)
        assert stt.transcribe(burst, 16000) == "Thank you."

    def test_empty_audio_short_circuits(self):
        import numpy as np

        stt = _stt()
        assert stt.transcribe(np.zeros(0, dtype=np.float32), 16000) == ""


class TestVadConfig:
    def test_threshold_and_durations_reach_the_config(self):
        from dexiwa.voice.vad import SpeechDetector

        det = SpeechDetector("silero.onnx", threshold=0.42,
                              min_silence_duration=0.3, min_speech_duration=0.1)
        _, cfg = det._vad
        silero = cfg.kw["silero_vad"]
        assert silero.kw["threshold"] == 0.42
        assert silero.kw["min_silence_duration"] == 0.3
        assert silero.kw["min_speech_duration"] == 0.1
        assert silero.kw["window_size"] == 512

    def test_new_defaults_are_the_v11_values(self):
        import inspect

        from dexiwa.voice.vad import SpeechDetector

        sig = inspect.signature(SpeechDetector.__init__)
        assert sig.parameters["threshold"].default == 0.42
        assert sig.parameters["min_silence_duration"].default == 0.3
        assert sig.parameters["min_speech_duration"].default == 0.1


class TestLoadSttForwardsKnobs:
    def test_kwargs_forwarded(self, monkeypatch, tmp_path):
        import dexiwa.voice.stt as stt_mod

        calls = {}

        def fake_build(info, model_dir, *, num_threads, language):
            calls["build"] = (num_threads, language)
            return _FakeRecognizer("hi")

        def fake_get(key):
            return types.SimpleNamespace(kind="stt")

        def fake_ensure(key, cache=None, progress=None):
            return tmp_path

        monkeypatch.setattr(stt_mod, "build_recognizer", fake_build)
        monkeypatch.setattr(stt_mod, "get", fake_get)
        monkeypatch.setattr(stt_mod, "ensure_model", fake_ensure)
        stt = stt_mod.load_stt("stt-whisper-base", pad_silence=0.35,
                               hallucination_guard=False)
        assert stt.pad_silence == 0.35 and stt.hallucination_guard is False
        assert calls["build"] == (1, "")
