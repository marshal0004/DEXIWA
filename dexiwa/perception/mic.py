"""Microphone listener: localdive's sherpa-onnx voice stack behind the
MicListener interface cat.py already uses.

2026-12-25 v4 — FULL TRANSPLANT replaces the faster-whisper ears:
- STT engine: sherpa-onnx OfflineRecognizer (whisper/sense-voice/
  moonshine) — CPU-only, no cuBLAS, no in-process CUDA crash-loop.
- VAD: Silero (643 KB ONNX) instead of the fixed energy threshold.
- Endpointing: localdive listener.py Sentences — BEFORE=0.5 s pre-roll,
  PAUSE=0.35 s mid-sentence cut, LONG_PAUSE=0.8 s final, LONGEST=30 s.
- Partials: _WholeUtterance re-decodes the growing audio with a CPU
  budget (1/3 rule) and fires on_partial(text) LIVE while you talk.
- Mic revive: localdive Listener re-opens the device when it stops
  delivering (unplug/sleep) instead of dying quietly.

Contract (kept from the previous spec so cat.py needs no rewrite):
- make_listener(cfg, on_text, on_state=None, on_partial=None,
  on_level=None) builds the stack; returns None (never raises) when
  sherpa-onnx/sounddevice are missing or the mic cannot open.
  on_level(loudness) fires per audio block (v11: the island VU meter).
- MicListener.start() -> bool, stop() idempotent, .muted settable
  (property) — mute drops audio before the VAD, unmute resumes.
- on_text(text) fires per final sentence; on_state(True/False) on speech
  start/stop; on_partial(text) live while talking. Errors never kill the
  listener and never raise into the UI.
"""

from __future__ import annotations


def make_listener(
    cfg,
    on_text,
    on_state=None,
    on_partial=None,
    on_level=None,
    device: int | str | None = None,
    progress=None,
):
    """Build the voice stack (VAD + STT + Sentences + Listener) or None.

    Downloads the models on first use (whisper-tiny ~116 MB, silero
    ~643 KB) into ~/.cache/dexiwa/models — localdive's registry and
    installer, unchanged. Never raises; failure returns None.
    """
    try:
        from ..voice.listener import EchoFilter, Listener, Sentences
        from ..voice.models import DEFAULT_STT, DEFAULT_VAD, ensure_models
        from ..voice.stt import load_stt
        from ..voice.vad import SpeechDetector
    except Exception as e:  # sherpa_onnx / numpy missing: voice is optional
        print(f"[mic] voice stack unavailable: {e}")
        return None

    stt_key = str(getattr(cfg, "stt_model", "") or "").strip()
    # Accept both the registry key ("stt-whisper-base") and the old
    # faster-whisper size names ("small"/"base") from old config.json.
    legacy = {"tiny": "stt-whisper-tiny", "base": "stt-whisper-base",
              "small": "stt-whisper-base", "medium": "stt-whisper-base",
              "sense": "stt-sense-voice", "sense-voice": "stt-sense-voice",
              "moonshine": "stt-moonshine-tiny-en"}
    stt_key = legacy.get(stt_key.lower(), stt_key) if stt_key.lower() in legacy else stt_key
    if not stt_key.startswith("stt-"):
        stt_key = DEFAULT_STT
    language = str(getattr(cfg, "stt_language", "") or "").strip()
    # v6: "" (auto-detect) is remapped to "en". Live failure 2026-12-25:
    # whisper language auto-detect on noise/short bursts produced Korean and
    # Indonesian hallucinations, and the brain answered in that language.
    # Pinning to English kills the cross-language replies; multilingual
    # users set stt_language to "auto" explicitly (or a specific code).
    if language == "":
        language = "en"
        print("[mic] stt_language not set — pinning to 'en' (set 'auto' in "
              "config.json for language auto-detection)")

    try:
        if progress is not None:
            progress("voice", 0, None)
        paths = ensure_models([stt_key, DEFAULT_VAD], progress=progress)
        # opensky's verified CPU setup (docs/benchmarks/whisper.md: "four
        # CPU threads"): 4 threads decode ~3-4x faster than the single
        # thread the stack ran before — live complaint 2026-12-25 "slow
        # local model results".
        threads = max(1, min(4, __import__("os").cpu_count() or 1))
        stt = load_stt(
            stt_key, num_threads=threads, language=language,
            pad_silence=float(getattr(cfg, "stt_pad_silence", 0.2)),
            hallucination_guard=bool(
                getattr(cfg, "stt_hallucination_guard", True)),
        )
        # v11 knobs (vad.py docstring explains each number's live failure)
        detector = SpeechDetector(
            paths[DEFAULT_VAD],
            threshold=float(getattr(cfg, "stt_vad_threshold", 0.42)),
            min_silence_duration=float(getattr(cfg, "stt_min_silence", 0.3)),
            min_speech_duration=float(getattr(cfg, "stt_min_speech", 0.1)),
        )
    except Exception as e:
        print(f"[mic] voice models unavailable: {e}")
        return None

    # warm the ears with one silence decode (opensky app/whisper.js
    # warm-with-silence pattern): the first REAL utterance must not pay
    # the ONNX session init + first-run cost (live complaint: the first
    # sentence after launch always felt dead-slow).
    try:
        import numpy as _np

        warm = _np.zeros(int(0.3 * 16_000), dtype=_np.float32)
        stt.transcribe(warm, 16_000)
    except Exception:
        pass  # warming is best-effort; never blocks the mic

    speaking = {"open": False}

    def _on_event(kind, value):
        if kind == "final":
            text = str(value or "").strip()
            if text and on_text is not None:
                try:
                    on_text(text)
                except Exception:
                    pass
            if speaking["open"]:
                speaking["open"] = False
                if on_state is not None:
                    try:
                        on_state(False)
                    except Exception:
                        pass
        elif kind == "start":
            speaking["open"] = True
            if on_state is not None:
                try:
                    on_state(True)
                except Exception:
                    pass
        elif kind == "partial":
            if on_partial is not None:
                try:
                    on_partial(str(value or ""))
                except Exception:
                    pass
        elif kind == "level":
            if on_level is not None:
                try:
                    on_level(float(value))
                except Exception:
                    pass
        elif kind == "microphone" and value:
            print(f"[mic] device trouble: {value}")

    try:
        sentences = Sentences(stt, detector, _on_event)
        listener = Listener(sentences, _on_event, EchoFilter(), device=device)
    except Exception as e:
        print(f"[mic] cannot open microphone: {e}")
        return None
    return MicListener(listener, _on_event, speaking)


class MicListener:
    """Facade cat.py talks to: start/stop/muted, hiding the localdive loop."""

    def __init__(self, listener, on_event, speaking):
        self._listener = listener
        self._on_event = on_event
        self._speaking = speaking
        self._muted = False

    def start(self) -> bool:
        return True  # the localdive Listener already opened the mic in make_listener

    def stop(self) -> None:
        try:
            self._listener.close()
        except Exception:
            pass

    @property
    def muted(self) -> bool:
        return self._muted

    @muted.setter
    def muted(self, value: bool) -> None:
        self._muted = bool(value)
        try:
            self._listener.mute(self._muted)
        except Exception:
            pass

    def hold(self, active: bool) -> None:
        """Push-to-talk hook (localdive): begin/end a sentence on a key."""
        try:
            self._listener.hold(active)
        except Exception:
            pass


def warm_stt(cfg) -> bool:
    """Deprecated stub kept for import compatibility: the real warm-up now
    happens inside make_listener right after the recognizer is built (one
    0.3 s silence decode — opensky's warm-with-silence pattern)."""
    return True
