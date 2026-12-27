"""Voice activity detection on top of the sherpa-onnx Silero VAD.

TRANSPLANTED verbatim from localdive src/localdive/voice/vad.py
(Apache-2.0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sherpa_onnx

WINDOW_SIZE = 512
"""Samples per Silero window at 16 kHz (32 ms)."""


class VadError(RuntimeError):
    """The VAD model could not be loaded."""


class SpeechDetector:
    """Says for each block of 512 samples at 16 kHz whether somebody speaks.

    v11 knobs (the "mistaken words" complaint): the v4 transplant pinned
    threshold 0.5 / min_silence 0.1 / min_speech 0.06. On a laptop mic at
    arm's length, 0.5 clips quiet onsets — the first phoneme is lost and
    whisper then invents the first word. 0.42 (Silero's own low-noise
    recommendation band) opens earlier; whisper's hallucination guard
    (stt.py) is the backstop for the extra noise this lets through.
    min_silence 0.3 (was 0.1) stops mid-word cuts; min_speech 0.1 (was
    0.06) ignores keyboard clicks and taps. All three are configurable
    from config.json (stt_vad_threshold / stt_min_silence / stt_min_speech).
    """

    def __init__(self, model: Path | str, *, threshold: float = 0.42,
                 min_silence_duration: float = 0.3,
                 min_speech_duration: float = 0.1) -> None:
        try:
            self._vad = sherpa_onnx.VadModel.create(
                sherpa_onnx.VadModelConfig(
                    silero_vad=sherpa_onnx.SileroVadModelConfig(
                        model=str(model),
                        threshold=threshold,
                        min_silence_duration=min_silence_duration,
                        min_speech_duration=min_speech_duration,
                        window_size=WINDOW_SIZE,
                    ),
                    sample_rate=16_000,
                    num_threads=1,
                    provider="cpu",
                )
            )
        except Exception as exc:
            raise VadError(f"cannot load the VAD model {model}: {exc}") from exc

    def is_speech(self, block: np.ndarray) -> bool:
        return bool(self._vad.is_speech(block))

    def reset(self) -> None:
        self._vad.reset()
