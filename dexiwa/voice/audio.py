"""Microphone through sounddevice (PortAudio).

TRANSPLANTED from localdive src/localdive/voice/audio.py (Apache-2.0),
Microphone + the device-resolution helpers dexiwa needs. The AudioPlayer
stays in localdive — dexiwa keeps its piper/aplay speak pipeline.

sounddevice opens PortAudio when it is imported, which fails without an
audio server (headless machines, CI, SSH). It is imported when audio is
needed, so importing dexiwa never touches the audio hardware. Every
failure is an AudioError that says what went wrong.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Literal

import numpy as np

SAMPLE_RATE = 16_000
BLOCK = 512

_devices = threading.RLock()
"""Held while a device opens or the list of devices is read again."""


class AudioError(RuntimeError):
    """Audio I/O is unavailable on this machine."""


class SilentMicrophone(AudioError):
    """A microphone capture contains only zero samples."""


def _portaudio() -> ModuleType:
    try:
        import sounddevice
    except ImportError as exc:
        raise AudioError(
            "audio is unavailable: sounddevice is not installed. "
            "Install it with: pip install sounddevice (and pacman -S portaudio)"
        ) from exc
    except Exception as exc:  # no PortAudio library or no audio server
        raise AudioError(f"audio is unavailable: {exc}") from exc
    return sounddevice


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    inputs: int
    outputs: int
    sample_rate: float
    host_api: str = "unknown"
    default_input: bool = False


def refresh_devices() -> None:
    """See devices that were plugged in since the start. PortAudio lists them only once."""
    with _devices:
        pa = _portaudio()
        pa._terminate()
        pa._initialize()


def list_devices() -> list[Device]:
    """Every input and output PortAudio can see."""
    pa = _portaudio()
    try:
        devices = pa.query_devices()
        host_apis = pa.query_hostapis()
        default_input = pa.default.device[0]
    except Exception as exc:
        raise AudioError(f"audio is unavailable: {exc}") from exc
    return [
        Device(
            index=index,
            name=str(info["name"]),
            inputs=int(info["max_input_channels"]),
            outputs=int(info["max_output_channels"]),
            sample_rate=float(info["default_samplerate"]),
            host_api=str(host_apis[info["hostapi"]]["name"]),
            default_input=index == default_input,
        )
        for index, info in enumerate(devices)
    ]


_HOST_API_PRIORITY: tuple[str, ...] = (
    "windows wasapi",
    "core audio",
    "pipewire",
    "pulseaudio",
    "alsa",
    "windows directsound",
    "mme",
)


def _host_api_rank(host_api: str) -> int:
    name = host_api.strip().lower()
    try:
        return _HOST_API_PRIORITY.index(name)
    except ValueError:
        return len(_HOST_API_PRIORITY)


def resolve_device(
    device: int | str | None, *, kind: Literal["input", "output"]
) -> int | str | None:
    """Resolve a configured device name across host APIs without guessing between devices."""
    if device is None or isinstance(device, int):
        return device
    needle = device.strip().lower()
    if not needle:
        return None
    try:
        candidates = [
            item
            for item in list_devices()
            if (item.inputs > 0 if kind == "input" else item.outputs > 0)
        ]
    except AudioError:
        return device
    if not candidates:
        return device

    def pick(matches: list[Device]) -> int:
        best = min(
            matches,
            key=lambda item: (
                _host_api_rank(item.host_api),
                not (kind == "input" and item.default_input),
                item.index,
            ),
        )
        return best.index

    explicit = [item for item in candidates if f"{item.name}, {item.host_api}".lower() == needle]
    if len(explicit) == 1:
        return explicit[0].index

    exact = [item for item in candidates if item.name.lower() == needle]
    if exact:
        return pick(exact)

    partial = [
        item
        for item in candidates
        if needle in item.name.lower() or needle in f"{item.name}, {item.host_api}".lower()
    ]
    if partial and len({item.name.lower() for item in partial}) == 1:
        return pick(partial)

    return device


def measure_latency(device: int | str | None = None) -> float:
    """Round-trip milliseconds of a short capture, for dexiwa --check."""
    pa = _portaudio()
    resolved = resolve_device(device, kind="input")
    started = __import__("time").monotonic()
    try:
        samples = pa.rec(800, samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=resolved)
        pa.wait()
    except Exception as exc:
        raise AudioError(f"audio is unavailable: {exc}") from exc
    if not np.any(samples):
        raise SilentMicrophone("The microphone recorded only silence.")
    return (__import__("time").monotonic() - started) * 1000.0


class Microphone:
    """Hands mono float32 blocks at 16 kHz to ``on_block`` while it is open.

    ``on_block`` runs on the audio thread and must return at once.
    """

    def __init__(
        self, on_block: Callable[[np.ndarray], None], device: int | str | None = None
    ) -> None:
        self.on_block = on_block
        self.device = device
        self._stream: object | None = None

    def open(self) -> None:
        with _devices:
            if self._stream is not None:
                return
            try:
                resolved = resolve_device(self.device, kind="input")
                self._stream = _portaudio().InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    blocksize=BLOCK,
                    device=resolved,
                    callback=self._on_data,
                )
                self._stream.start()
            except Exception as exc:
                self.close()
                raise AudioError(str(exc)) from exc

    def close(self) -> None:
        with _devices:
            stream, self._stream = self._stream, None
            if stream is not None:
                stream.close()

    def _on_data(self, indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        self.on_block(np.array(indata[:, 0], dtype=np.float32))
