"""Speech recognition through sherpa-onnx.

TRANSPLANTED from localdive src/localdive/voice/stt.py (Apache-2.0),
adapted: load_stt uses dexiwa's voice/models.py registry (same schema).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Protocol

import numpy as np
import sherpa_onnx

from .models import DEFAULT_STT, ModelInfo, Progress, ensure_model, get

SAMPLE_RATE = 16_000
PARTIAL_INTERVAL = 0.6
log = logging.getLogger(__name__)

# Exact 99 language codes built into OpenAI Whisper tiny/base (sherpa-onnx calls
# SHERPA_ONNX_EXIT(-1) on the first decode if given any code outside this table).
WHISPER_LANGUAGES: frozenset[str] = frozenset(
    {
        "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs",
        "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu",
        "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka",
        "kk", "km", "kn", "ko", "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml",
        "mn", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt",
        "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw",
        "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", "yi", "yo",
        "zh",
    }
)


def whisper_language(language: str) -> str:
    """Return a Whisper-supported language code, or '' for auto-detect if unknown."""
    cleaned = (language or "").strip().casefold()
    if not cleaned or cleaned == "auto":
        return ""
    if cleaned in WHISPER_LANGUAGES:
        return cleaned
    log.warning(
        "Unsupported Whisper language code %r; falling back to automatic language detection.",
        language,
    )
    return ""


class STTError(RuntimeError):
    """A recognizer could not be built or decoding failed."""


def _pick(model_dir: Path, pattern: str) -> Path:
    matches = sorted(p for p in model_dir.glob(pattern) if p.is_file())
    if not matches:
        raise STTError(f"{model_dir}: no file matches {pattern}")
    quantized = [p for p in matches if ".int8." in p.name]
    return (quantized or matches)[0]


def build_recognizer(
    info: ModelInfo,
    model_dir: Path,
    *,
    num_threads: int = 1,
    language: str = "",
) -> object:
    """Create the sherpa-onnx recognizer for a registry entry."""
    if info.engine not in ("moonshine_v2", "moonshine", "sense_voice", "whisper"):
        raise STTError(f"{info.key}: unknown STT engine {info.engine!r}")
    tokens = str(_pick(model_dir, "*tokens.txt"))
    if info.engine == "whisper":
        whisper_lang = whisper_language(language)
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(_pick(model_dir, "*encoder*.onnx")),
            decoder=str(_pick(model_dir, "*decoder*.onnx")),
            tokens=tokens,
            language=whisper_lang,
            task="transcribe",
            num_threads=num_threads,
        )
    if info.engine == "moonshine_v2":
        loader = getattr(sherpa_onnx.OfflineRecognizer, "from_moonshine_v2", None)
        if loader is None:
            raise STTError(
                f"{info.key} needs sherpa-onnx 1.13 or newer, run pip install -U sherpa-onnx"
            )
        return loader(
            encoder=str(_pick(model_dir, "encoder_model.*")),
            decoder=str(_pick(model_dir, "decoder_model_merged.*")),
            tokens=tokens,
            num_threads=num_threads,
        )
    if info.engine == "moonshine":
        return sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(_pick(model_dir, "preprocess*.onnx")),
            encoder=str(_pick(model_dir, "encode*.onnx")),
            uncached_decoder=str(_pick(model_dir, "uncached_decode*.onnx")),
            cached_decoder=str(_pick(model_dir, "cached_decode*.onnx")),
            tokens=tokens,
            num_threads=num_threads,
        )
    sv_lang = language if language in {"zh", "en", "ja", "ko", "yue"} else "auto"
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(_pick(model_dir, "model*.onnx")),
        tokens=tokens,
        num_threads=num_threads,
        language=sv_lang,
        use_itn=True,
    )


class Utterance(Protocol):
    """One sentence of the user while it is spoken."""

    def feed(self, samples: np.ndarray) -> str:
        """Add 16 kHz audio and return the text so far, which may lag behind."""
        ...

    def text(self) -> str:
        """The text of all audio so far. More audio may follow."""
        ...


class SherpaSTT:
    """Implements the STT protocol on top of a sherpa-onnx OfflineRecognizer.

    partial_interval is the new audio in seconds between two texts of an unfinished sentence.
    """

    def __init__(
        self,
        recognizer: object,
        sample_rate: int = SAMPLE_RATE,
        partial_interval: float = PARTIAL_INTERVAL,
    ) -> None:
        self._recognizer = recognizer
        self.sample_rate = sample_rate
        self.partial_interval = partial_interval

    def begin(self) -> Utterance:
        return _WholeUtterance(self)

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return ""
        try:
            stream = self._recognizer.create_stream()  # type: ignore[attr-defined]
            stream.accept_waveform(sample_rate, samples)
            self._recognizer.decode_stream(stream)  # type: ignore[attr-defined]
            return str(getattr(stream.result, "text", "") or "").strip()
        except Exception as exc:
            raise STTError(f"transcription failed: {exc}") from exc


class _WholeUtterance:
    """Decodes all audio again for every new text, for models that cannot stream."""

    def __init__(self, recognizer: SherpaSTT) -> None:
        self._recognizer = recognizer
        self._audio: list[np.ndarray] = []
        self._new = 0
        self._text = ""
        self._cost = 0.0

    def feed(self, samples: np.ndarray) -> str:
        self._audio.append(samples)
        self._new += samples.size
        # A slow computer shows fewer partial texts and spends at most a third of its time here.
        if self._new >= SAMPLE_RATE * max(self._recognizer.partial_interval, 2 * self._cost):
            self._decode()
        return self._text

    def text(self) -> str:
        if self._new:
            self._decode()
        return self._text

    def _decode(self) -> None:
        self._new = 0
        started = time.monotonic()
        self._text = self._recognizer.transcribe(np.concatenate(self._audio), SAMPLE_RATE)
        self._cost = time.monotonic() - started


def load_stt(
    key: str = DEFAULT_STT,
    *,
    cache: Path | None = None,
    num_threads: int = 1,
    language: str = "",
    partial_interval: float = PARTIAL_INTERVAL,
    progress: Progress | None = None,
) -> SherpaSTT:
    """Download (when needed), load and return a recognizer from the registry."""
    info = get(key)
    if info.kind != "stt":
        raise STTError(f"{key} is a {info.kind} model, expected stt")
    model_dir = ensure_model(key, cache=cache, progress=progress)
    recognizer = build_recognizer(info, model_dir, num_threads=num_threads, language=language)
    return SherpaSTT(recognizer, partial_interval=partial_interval)
