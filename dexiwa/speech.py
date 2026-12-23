"""STT (faster-whisper) and TTS (piper) for DEXIWA.

Importantly: NO audio libraries are imported at module top — importing
faster_whisper is expensive (~2s, loads ctranslate2) and piper may not be
installed in test envs. Everything is lazy + injectable.

Contract (spec, checked by tests/test_speech.py):
- vad_split(pcm16, rate) -> list of (start_ms, end_ms) speech segments using
  a simple energy threshold with hangover; pure function, testable with
  synthetic silence+burst buffers.
- Transcriber(model_size).transcribe(wav_path) -> {"text": str} using
  faster-whisper; missing faster_whisper raises TranscriberUnavailable.
  The actual model load happens lazily on first transcribe.
- PiperTTS(voice_path).speak(text) -> synthesizes to /tmp/dexiwa_tts.wav via
  `piper --model <voice> --output_file <wav>` (argv list, no shell string);
  returns {"ok": True, "path": wav}; piper missing -> {"ok": False,
  "error": "piper_not_installed"}. speak() strips markdown-ish symbols.
"""

from __future__ import annotations

import array
from pathlib import Path
from typing import Callable

# Energy threshold as fraction of full scale; below = silence.
VAD_ENERGY = 0.02
# ms of silence allowed before a segment closes.
VAD_HANGOVER_MS = 600
# ms of speech needed before a segment opens.
VAD_MIN_SPEECH_MS = 80


class TranscriberUnavailable(Exception):
    pass


def vad_split(pcm16: bytes, rate: int = 16000) -> list[tuple[int, int]]:
    """Return (start_ms, end_ms) segments of an int16 mono PCM buffer."""
    samples = array.array("h")
    samples.frombytes(pcm16[: len(pcm16) - len(pcm16) % 2])
    n = len(samples)
    if n == 0:
        return []
    win = max(1, rate // 100)  # 10ms frames
    frames: list[float] = []
    for i in range(0, n, win):
        chunk = samples[i : i + win]
        rms = (sum(s * s for s in chunk) / len(chunk)) ** 0.5 if chunk else 0.0
        frames.append(rms / 32768.0)
    ms_per_frame = 1000 * win / rate
    segs: list[tuple[int, int]] = []
    start = None
    silent = 0
    for idx, energy in enumerate(frames):
        loud = energy >= VAD_ENERGY
        if loud and start is None:
            start = idx * ms_per_frame
            silent = 0
        elif start is not None:
            if loud:
                silent = 0
            else:
                silent += ms_per_frame
                if silent >= VAD_HANGOVER_MS:
                    end = idx * ms_per_frame - silent
                    if end - start >= VAD_MIN_SPEECH_MS:
                        segs.append((int(start), int(end)))
                    start = None
                    silent = 0
    if start is not None:
        end = len(frames) * ms_per_frame
        if end - start >= VAD_MIN_SPEECH_MS:
            segs.append((int(start), int(end)))
    return segs


class Transcriber:
    def __init__(self, model_size: str = "small", compute: str = "int8"):
        self.model_size = model_size
        self.compute = compute
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise TranscriberUnavailable(
                "faster-whisper is not installed (pip install faster-whisper)"
            ) from e
        self._model = WhisperModel(self.model_size, compute_type=self.compute)

    def transcribe(self, wav_path: str) -> dict:
        self._ensure_model()
        segments, info = self._model.transcribe(wav_path, beam_size=1, vad_filter=True)
        text = " ".join(s.text.strip() for s in segments).strip()
        return {"text": text, "language": info.language}


class PiperTTS:
    """Piper TTS.

    Verified invocation (piper1-gpl docs/CLI.md, probed 2026-12):
    - pip package: python3 -m piper_tts -m <voice> -f <wav> -- '<text>'
    - binary release: text via STDIN, short flags -m <voice> -f <wav>
    We try the pip module form first, then the binary form.
    Runner protocol: runner(cmd, stdin_text="") -> (code, stdout, stderr).
    """

    def __init__(self, voice: str = "", runner: Callable | None = None):
        self.voice = voice
        self.runner = runner or _subprocess_run

    def _commands(self, text: str, out: str) -> list[tuple[list, str]]:
        # (cmd, stdin_text) pairs: text as trailing arg, or via stdin for binary
        return [
            (["python3", "-m", "piper_tts", "-m", self.voice, "-f", out, "--", text], ""),
            (["piper", "-m", self.voice, "-f", out], text),
        ]

    def speak(self, text: str) -> dict:
        clean = (
            text.replace("*", "").replace("#", "").replace("`", "")
            .replace("(", " ").replace(")", " ")
        )
        clean = " ".join(clean.split())  # collapse markdown leftover whitespace
        if not clean:
            return {"ok": False, "error": "nothing_to_say"}
        out = "/tmp/dexiwa_tts.wav"
        last_err = "piper_not_installed"
        for cmd, stdin_text in self._commands(text=clean, out=out):
            code, so, se = self.runner(cmd, stdin_text)
            if code == 0 and Path(out).is_file():
                return {"ok": True, "path": out}
            last_err = se.strip()[:120] or f"exit {code}"
        return {"ok": False, "error": f"piper failed: {last_err}"}


def _subprocess_run(cmd: list, stdin_text: str = "") -> tuple[int, str, str]:
    import subprocess

    try:
        r = subprocess.run(
            cmd,
            input=stdin_text or None,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return r.returncode, r.stdout, r.stderr
    except FileNotFoundError:
        return 127, "", "not found"
