"""DEXIWA voice: the localdive sherpa-onnx pipeline.

TRANSPLANTED from localdive (https://github.com/EschatiaLabs/localdive,
Apache-2.0), src/localdive/voice/{vad,stt,audio,listener,models}.py.

Why this replaces dexiwa's old sounddevice->energy-VAD->faster-whisper
stack (the cuBLAS crash-loop of the 2026-12-24/25 live logs):
- faster-whisper loads CUDA/cuBLAS through CTranslate2; a broken GPU stack
  crashed EVERY transcription in-process and dexiwa had to circuit-break.
  sherpa-onnx runs on pure CPU ONNX — no cuBLAS anywhere (localdive is
  proof: their voice stack is CPU-only by design).
- Silero VAD (a real model, 643 KB) segments speech far better than the
  fixed-energy threshold the old mic.py used.
- Real-time partials are built in: _WholeUtterance re-decodes the growing
  audio with a CPU budget ("a slow computer shows fewer partial texts and
  spends at most a third of its time here" — localdive voice/stt.py).
"""
