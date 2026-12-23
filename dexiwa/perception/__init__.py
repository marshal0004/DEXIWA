"""Speech and vision for DEXIWA.

STT: faster-whisper (local). TTS: piper (local). Vision: Ollama moondream
with the 4GB-VRAM swap trick (verified from Ollama docs): unload brain via
empty-messages + keep_alive=0 (done_reason="unload"), then load vision model.

All I/O goes through injectable interfaces so the whole module is testable
without a mic, speakers or GPU.
"""

from ..speech import Transcriber, PiperTTS, vad_split
from .vision import VisionLoop, look_prompt

__all__ = ["Transcriber", "PiperTTS", "vad_split", "VisionLoop", "look_prompt"]
