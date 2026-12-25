"""Screenshot capture: mss -> PIL, with the localdive downscale contract.

TRANSPLANTED from localdive src/localdive/perception/screen.py (Apache-2.0),
Linux-relevant parts kept verbatim: downscale() (LANCZOS to max_side),
png_bytes (compress_level=1: fast), png_base64(), and MSSScreen with the
Shot{origin, scale, display_scale} coordinate contract. Windows/macOS DPI
helpers are dropped (dexiwa is Linux).

Speed facts behind the constants (reference repos):
- LANCZOS + max_side 1280 is localdive's proven vision pre-scale.
- JPEG q85 for the chat brain, PNG only for grounding (DeskDive
  brain/media.rs: JPEG q85 for the model path).
- mss is the C-fast grabber both localdive and NOCA's legacy path use.
"""

from __future__ import annotations

import base64
import math
import os
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from io import BytesIO
from typing import Any

from PIL import Image

from .interfaces import Shot

_STANDARD_DPI = 96.0


def downscale(image: Image.Image, max_side: int = 1280) -> tuple[Image.Image, float]:
    if max_side < 1:
        raise ValueError("max_side must be positive")
    largest = max(image.size)
    factor = min(1.0, max_side / largest)
    if factor == 1.0:
        return image.copy(), factor
    size = tuple(max(1, round(side * factor)) for side in image.size)
    return image.resize(size, Image.Resampling.LANCZOS), factor


def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def png_base64(image: Image.Image) -> str:
    return base64.b64encode(png_bytes(image)).decode("ascii")


def jpeg_base64(image: Image.Image, quality: int = 85, max_bytes: int = 256 * 1024) -> tuple[str, int]:
    """DeskDive's brain image path (src/models/brain/media.rs:82-114):
    JPEG q85, shrunk by a quarter each time it exceeds max_bytes."""
    rgb = image.convert("RGB")
    for _ in range(6):
        buffer = BytesIO()
        rgb.save(buffer, format="JPEG", quality=quality)
        data = buffer.getvalue()
        if len(data) <= max_bytes:
            return base64.b64encode(data).decode("ascii"), len(data)
        size = (max(1, rgb.width * 3 // 4), max(1, rgb.height * 3 // 4))
        rgb = rgb.resize(size, Image.Resampling.TRIANGLE)
    return base64.b64encode(data).decode("ascii"), len(data)


def _cursor_position() -> tuple[int, int]:
    from pynput.mouse import Controller

    x, y = Controller().position
    return round(x), round(y)


def _open_mss() -> Any:
    import mss

    factory = getattr(mss, "MSS", None) or mss.mss
    return factory()


def _read_x11_resources() -> str | None:
    if not os.environ.get("DISPLAY"):
        return None
    try:
        from Xlib import Xatom, display  # type: ignore[import-untyped]

        conn = display.Display()
        try:
            prop = conn.screen().root.get_full_property(Xatom.RESOURCE_MANAGER, Xatom.STRING)
        finally:
            conn.close()
        if prop is None or not prop.value:
            return ""
        raw = prop.value
        return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["xrdb", "-query"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _parse_xft_dpi(resources: str) -> float | None:
    dpi: float | None = None
    for line in resources.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("!"):
            continue
        key, sep, value = stripped.partition(":")
        if not sep:
            continue
        if key.strip() in {"Xft.dpi", "*Xft.dpi", "*.Xft.dpi"}:
            with suppress(ValueError):
                parsed = float(value.strip())
                if math.isfinite(parsed) and parsed > 0:
                    dpi = parsed
    return dpi


def _env_display_scale() -> float | None:
    for name in ("GDK_SCALE", "QT_SCALE_FACTOR"):
        raw = os.environ.get(name)
        if not raw:
            continue
        with suppress(ValueError):
            parsed = float(raw.strip())
            if math.isfinite(parsed) and parsed > 1.0:
                return parsed
    return None


def _x11_display_scale() -> float:
    resources = _read_x11_resources()
    if resources:
        dpi = _parse_xft_dpi(resources)
        if dpi is not None:
            scale = dpi / _STANDARD_DPI
            if math.isfinite(scale) and scale > 1.0:
                return scale
    env_scale = _env_display_scale()
    if env_scale is not None:
        return env_scale
    return 1.0


class MSSScreen:
    def __init__(
        self,
        backend: Any | None = None,
        cursor: Callable[[], tuple[int, int]] | None = None,
        monitor: int | None = None,
    ) -> None:
        if monitor is not None and monitor < 1:
            raise ValueError("Monitor must be >= 1")
        self._backend = backend
        self._cursor = cursor or _cursor_position
        self.pinned_monitor: int | None = monitor
        self._x11_scale: float | None = None
        # Fail fast on a machine with no capture at all (mss raises), so the
        # lazy singleton in platform/__init__ can return None.
        self.backend  # noqa: B018  (touch: open mss now)

    @property
    def backend(self) -> Any:
        if self._backend is None:
            self._backend = _open_mss()
        return self._backend

    @contextmanager
    def _session(self) -> Iterator[Any]:
        if self._backend is not None:
            yield self._backend
            return
        with _open_mss() as backend:
            yield backend

    def capture(self, monitor: int | None = None) -> Shot:
        with self._session() as backend:
            monitors = backend.monitors
            if monitor is not None:
                selected = monitor
            elif self.pinned_monitor is not None:
                selected = self.pinned_monitor
            else:
                selected = self._monitor_under_cursor(monitors)
            return self._shot(backend, monitors, selected)

    def capture_at(self, place: tuple[int, int]) -> Shot:
        """Capture the monitor that contains a point, in one session."""
        with self._session() as backend:
            monitors = backend.monitors
            if self.pinned_monitor is not None:
                selected = self.pinned_monitor
            else:
                selected = self._monitor_at(place, monitors)
                if selected is None:
                    selected = self._monitor_under_cursor(monitors)
            return self._shot(backend, monitors, selected)

    def _shot(
        self, backend: Any, monitors: list[dict[str, int]], selected: int
    ) -> Shot:
        if len(monitors) < 2:
            raise RuntimeError("No monitor is available for capture")
        if selected < 1 or selected >= len(monitors):
            raise ValueError(f"Monitor must be between 1 and {len(monitors) - 1}")
        area = monitors[selected]
        captured = backend.grab(area)
        image = Image.frombytes(
            "RGB",
            (captured.width, captured.height),
            captured.rgb,
        )
        scale = captured.width / area["width"]
        origin = (round(area["left"] * scale), round(area["top"] * scale))
        display_scale = self._resolve_display_scale(area, scale)
        return Shot(
            image=image,
            monitor=selected,
            origin=origin,
            scale=scale,
            display_scale=display_scale,
        )

    def _resolve_display_scale(self, area: dict[str, int], scale: float) -> float:
        if scale > 1.0:
            return max(1.0, float(scale))
        if self._x11_scale is None:
            self._x11_scale = _x11_display_scale()
        return self._x11_scale

    def monitor_at(self, place: tuple[int, int]) -> int | None:
        """The monitor that contains a point on the desktop, or None when there are no monitors."""
        with self._session() as backend:
            return self._monitor_at(place, backend.monitors)

    @staticmethod
    def _monitor_at(place: tuple[int, int], monitors: list[dict[str, int]]) -> int | None:
        if len(monitors) < 2:
            return None
        x, y = place
        for index, area in enumerate(monitors[1:], start=1):
            if (
                area["left"] <= x < area["left"] + area["width"]
                and area["top"] <= y < area["top"] + area["height"]
            ):
                return index
        return None

    def _monitor_under_cursor(self, monitors: list[dict[str, int]]) -> int:
        try:
            x, y = self._cursor()
        except Exception:
            return 1
        for index, area in enumerate(monitors[1:], start=1):
            if (
                area["left"] <= x < area["left"] + area["width"]
                and area["top"] <= y < area["top"] + area["height"]
            ):
                return index
        return 1
