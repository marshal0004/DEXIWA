"""Registry of sherpa-onnx models and a cached download helper.

TRANSPLANTED from localdive src/localdive/voice/models.py (Apache-2.0),
trimmed to the STT/VAD entries dexiwa needs. Sizes and SHA-256 values come
from the GitHub release assets. Models land in the dexiwa cache, one
directory per registry key, and nothing is downloaded without the caller
asking for it. httpx is replaced by urllib (same flow, no new dependency).
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import threading
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

Kind = Literal["stt", "vad"]

Progress = Callable[[str, int, int | None], None]
"""Called with (key, bytes so far, total bytes or None)."""

_ARCHIVE_SUFFIX = ".tar.bz2"
_CHUNK = 64 * 1024
_PROGRESS_INTERVAL = 0.1


class ModelError(RuntimeError):
    """A model is unknown, unreachable, damaged or failed to unpack."""


class ChecksumError(ModelError):
    """The downloaded bytes do not match the published SHA-256."""


@dataclass(frozen=True)
class ModelInfo:
    key: str
    kind: Kind
    name: str
    url: str
    size: int
    sha256: str | None
    license: str
    languages: str = ""
    engine: str = ""


_MODELS = (
    ModelInfo(
        key="stt-whisper-tiny",
        kind="stt",
        name="Whisper tiny, 99 languages, int8",
        url=f"{RELEASE}/asr-models/sherpa-onnx-whisper-tiny.tar.bz2",
        size=116_204_861,
        sha256="c46116994e539aa165266d96b325252728429c12535eb9d8b6a2b10f129e66b1",
        license="MIT",
        languages="multilingual",
        engine="whisper",
    ),
    ModelInfo(
        key="stt-whisper-base",
        kind="stt",
        name="Whisper base, 99 languages, int8",
        url=f"{RELEASE}/asr-models/sherpa-onnx-whisper-base.tar.bz2",
        size=207_557_382,
        sha256="911b2083efd7c0dca2ac3b358b75222660dc09fb716d64fbfc417ba6c99ff3de",
        license="MIT",
        languages="multilingual",
        engine="whisper",
    ),
    ModelInfo(
        key="stt-sense-voice",
        kind="stt",
        name="SenseVoice small, Chinese, English, Japanese, Korean and Cantonese, int8",
        url=f"{RELEASE}/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        size=163_002_883,
        sha256="7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e",
        license="Custom, see the FunAudioLLM/SenseVoiceSmall model card",
        languages="zh en ja ko yue",
        engine="sense_voice",
    ),
    ModelInfo(
        key="stt-moonshine-tiny-en",
        kind="stt",
        name="Moonshine tiny, English, quantized",
        url=f"{RELEASE}/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2",
        size=29_858_559,
        sha256="9ec31b342d8fa3240c3b81b8f82e1cf7e3ac467c93ca5a999b741d5887164f8d",
        license="MIT",
        languages="en",
        engine="moonshine_v2",
    ),
    ModelInfo(
        key="vad-silero",
        kind="vad",
        name="Silero VAD",
        url=f"{RELEASE}/asr-models/silero_vad.onnx",
        size=643_854,
        sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        license="MIT",
    ),
)

MODELS: dict[str, ModelInfo] = {info.key: info for info in _MODELS}

# opensky's verified default STT class (docs/benchmarks/whisper.md: they
# run whisper.cpp multilingual BASE — 8/12 languages matched, vs tiny's
# smaller vocabulary; Hindi needs the bigger model). whisper-base int8
# (207 MB) decodes a short command in well under a second on 4 CPU threads.
DEFAULT_STT = "stt-whisper-base"
DEFAULT_STT_ACCURATE = "stt-whisper-base"
DEFAULT_STT_MULTILINGUAL = "stt-sense-voice"
DEFAULT_STT_ENGLISH = "stt-moonshine-tiny-en"
DEFAULT_VAD = "vad-silero"

_lock = threading.RLock()


def get(key: str) -> ModelInfo:
    try:
        return MODELS[key]
    except KeyError as exc:
        raise ModelError(f"unknown model {key!r}") from exc


def cache_root() -> Path:
    base = Path.home() / ".cache" / "dexiwa" / "models"
    base.mkdir(parents=True, exist_ok=True)
    return base


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _file_name(url: str) -> str:
    name = Path(urlparse(url).path).name
    if not name:
        raise ModelError(f"cannot derive a file name from {url}")
    return name


def _is_archive(info: ModelInfo) -> bool:
    return info.url.endswith(_ARCHIVE_SUFFIX)


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def _recorded_digest(path: Path) -> str | None:
    marker = _sidecar(path)
    if not marker.is_file():
        return None
    return marker.read_text(encoding="utf-8").strip() or None


def _single_child(dest: Path) -> Path:
    entries = [p for p in dest.iterdir() if p.name != ".complete"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return dest


def _digest_matches(info: ModelInfo, recorded: str | None) -> bool:
    if recorded is None:
        return False
    return info.sha256 is None or recorded == info.sha256


def model_path(key: str, *, cache: Path | None = None) -> Path | None:
    """Where an installed model lives, or None when it is not installed."""
    info = get(key)
    root = Path(cache) if cache is not None else cache_root()
    if _is_archive(info):
        dest = root / info.key
        marker = dest / ".complete"
        if not marker.is_file():
            return None
        recorded = marker.read_text(encoding="utf-8").strip()
        if not _digest_matches(info, recorded):
            return None
        return _single_child(dest)
    file = root / "downloads" / _file_name(info.url)
    if not file.is_file() or not _digest_matches(info, _recorded_digest(file)):
        return None
    return file


def missing(keys: Iterable[str], *, cache: Path | None = None) -> list[ModelInfo]:
    """Registry entries that ``keys`` need and that are not installed yet."""
    pending: list[ModelInfo] = []
    for key in keys:
        info = get(key)
        if model_path(key, cache=cache) is None and info not in pending:
            pending.append(info)
    return pending


def _download(info: ModelInfo, dest: Path, progress: Progress | None) -> None:
    import time

    tmp = dest.with_name(dest.name + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    started = time.monotonic()
    try:
        request = urllib.request.Request(info.url, headers={"User-Agent": "dexiwa"})
        with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as fh:
            total: int | None = None
            header = response.headers.get("Content-Length")
            if header:
                with __import__("contextlib").suppress(ValueError):
                    total = int(header)
            done = 0
            for chunk in iter(lambda: response.read(_CHUNK), b""):
                if not chunk:
                    break
                fh.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress is not None and time.monotonic() - started > _PROGRESS_INTERVAL:
                    progress(info.key, done, total)
                    started = time.monotonic()
        if info.sha256 is not None and digest.hexdigest() != info.sha256:
            raise ChecksumError(f"{info.key}: SHA-256 mismatch")
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if progress is not None:
        progress(info.key, info.size, info.size)


def _extract(info: ModelInfo, archive: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tar:
        # Safe extraction: only relative members, no absolute/.. paths.
        for member in tar.getmembers():
            name = member.name
            if name.startswith("/") or ".." in Path(name).parts:
                raise ModelError(f"{info.key}: unsafe archive member {name!r}")
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # python < 3.11.4: no filter kwarg
            tar.extractall(dest)


def ensure_model(
    key: str,
    *,
    cache: Path | None = None,
    progress: Progress | None = None,
) -> Path:
    """Install one model and return the path to its files."""
    return ensure_models([key], cache=cache, progress=progress)[key]


def ensure_models(
    keys: list[str],
    *,
    cache: Path | None = None,
    progress: Progress | None = None,
) -> dict[str, Path]:
    """Install several models at once and return their paths."""
    with _lock:
        root = Path(cache) if cache is not None else cache_root()
        paths: dict[str, Path] = {}
        for key in keys:
            info = get(key)
            if _is_archive(info):
                dest = root / info.key
                if model_path(key, cache=root) is None:
                    archive = root / "downloads" / _file_name(info.url)
                    if not archive.is_file() or not _digest_matches(info, _recorded_digest(archive)):
                        _download(info, archive, progress)
                    _extract(info, archive, dest)
                    (dest / ".complete").write_text(info.sha256 or "", encoding="utf-8")
                paths[key] = _single_child(dest)
            else:
                file = root / "downloads" / _file_name(info.url)
                if not file.is_file() or not _digest_matches(info, _recorded_digest(file)):
                    _download(info, file, progress)
                    _sidecar(file).write_text(info.sha256 or "", encoding="utf-8")
                paths[key] = file
        return paths
