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
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from io import BytesIO
from typing import Any

from PIL import Image

from .interfaces import Shot

_STANDARD_DPI = 96.0

#: Luma standard deviation under this = a blank (black) frame. Real desktops
#: have text edges, window borders and color variety; an XWayland root with
#: no mapped X clients grabs as pure black. Live failure 2026-12-25: the cat
#: described the screen as "completely blank/black" because mss on Wayland
#: grabbed a black frame and the vision loop trusted it.
BLANK_STDDEV = 0.5


def is_blank(image: Image.Image, threshold: float = BLANK_STDDEV) -> bool:
    """True when the picture carries no information (all-black / all-white).

    A cheap, allocation-free probe: sample the 8-bit luma of every 4th pixel
    and take the standard deviation. A locked screen, a sleeping display or a
    compositor grab that failed all read near-constant.
    """
    if image.width < 2 or image.height < 2:
        return True
    small = image.convert("L")
    step = max(1, (small.width * small.height) // 4096)
    data = small.tobytes()
    stride = small.width
    count = 0
    total = 0.0
    total2 = 0.0
    for y in range(0, small.height, 2):
        row = y * stride
        for x in range(0, small.width, step):
            v = data[row + x]
            count += 1
            total += v
            total2 += v * v
    if count < 16:
        return True
    mean = total / count
    variance = total2 / count - mean * mean
    return math.sqrt(max(0.0, variance)) < threshold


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


def _run_capture(argv: list[str], timeout: float = 8.0) -> tuple[int, str, str]:
    try:
        done = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, check=False
        )
        return done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"{argv[0]}: timed out after {timeout}s"
    except OSError as exc:
        return 127, "", f"{argv[0]}: {exc}"


#: Wayland compositor capture cascade, in the order opensky documents for the
#: three Linux desktops (docs/linux.md): grim on wlroots (sway, Hyprland —
#: the user's compositor), gnome-screenshot on GNOME, spectacle -b -n on KDE.
#: Each tool writes the whole compositor output (all outputs composited for
#: grim), which is exactly the coordinate space ydotool mousemove --absolute
#: and wtype address, so the Shot contract is origin=(0,0), scale=1.0.
WAYLAND_TOOLS: tuple[tuple[str, Callable[[str], list[str]]], ...] = (
    ("grim", lambda path: ["grim", path]),
    ("gnome-screenshot", lambda path: ["gnome-screenshot", "-f", path]),
    ("spectacle", lambda path: ["spectacle", "-b", "-n", "-o", path]),
)


#: GNOME Shell's own screenshot D-Bus API -- exactly what gnome-screenshot
#: calls internally (gnome-screenshot/src/screenshot-utils, GNOME 3.10+).
#: Works on EVERY GNOME Wayland session with ZERO extra packages: gdbus
#: ships with glib, which GNOME always installs. grim cannot work on GNOME
#: (the live 2026-12-27 failure: "compositor doesn't support the screen
#: capture protocol"), and gnome-screenshot/spectacle are optional packages
#: nobody had installed. The method returns (success, filename_used) as
#: gdbus stdout "(true, '/path')" -- the shell may write to its own path.
GNOME_SHELL_SHOT = [
    "gdbus", "call", "--session",
    "--dest", "org.gnome.Shell.Screenshot",
    "--object-path", "/org/gnome/Shell/Screenshot",
    "--method", "org.gnome.Shell.Screenshot.Screenshot",
    # args: include_cursor=true flash=false filename
]


def _gnome_shell_capture(runner, which, path) -> tuple[bool, str | None, str]:
    """Try GNOME Shell's D-Bus screenshot; (ok, image_path, error).

    Never raises; pure stdlib. On non-GNOME sessions org.gnome.Shell is
    absent and gdbus exits non-zero quickly (the cascade just moves on)."""
    if which("gdbus") is None:
        return False, None, "gdbus not installed"
    code, out, err = runner(GNOME_SHELL_SHOT + ["true", "false", path], 12.0)
    if code != 0:
        return False, None, (err or out or "gdbus call failed").strip()[:80]
    m = re.search(r"true,\s*'(/[^']+)'", out or "")
    used = m.group(1) if m else path
    if used and os.path.exists(used) and os.path.getsize(used) > 0:
        return True, used, ""
    return False, None, f"no image (stdout: {(out or '').strip()[:60]})"


class WaylandScreen:
    """Screenshot capture through the compositor's own tools.

    mss under XWayland cannot see native Wayland windows (it grabs the
    XWayland root — often a black frame), so on a Wayland session the capture
    MUST go through the compositor. This is the same route every reference
    project takes (opensky docs/linux.md: GNOME on Wayland via the portal's
    tools; the Steelman dexter client uses the xdg-desktop-portal ScreenCast
    path). grim/spectacle/gnome-screenshot are the shell-level equivalents
    with no portal permission dance and no D-Bus response waiting.

    Contract: identical to MSSScreen — capture()/capture_at() return a Shot
    with origin=(0, 0), scale=1.0 (compositor coordinates, the same space
    ydotool injects into), monitor always 1 (the whole compositor layout).
    """

    def __init__(
        self,
        runner: Callable[[list[str], float], tuple[int, str, str]] | None = None,
        which: Callable[[str], str | None] | None = None,
        mss_fallback: Callable[[], "MSSScreen | None"] | None = None,
    ) -> None:
        self._runner = runner or _run_capture
        self._which = which or shutil.which
        self._mss_fallback = mss_fallback
        self._method: str | None = None  # first tool that produced a frame

    def _available(self) -> list[tuple[str, Callable[[str], list[str]]]]:
        return [
            (name, build)
            for name, build in WAYLAND_TOOLS
            if self._which(name) is not None
        ]

    def capture(self, monitor: int | None = None) -> Shot:
        return self._capture()

    def capture_at(self, place: tuple[int, int]) -> Shot:
        return self._capture()

    def monitor_at(self, place: tuple[int, int]) -> int | None:
        return 1

    def _capture(self) -> Shot:
        ordered = self._available()
        if self._method:
            ordered = [t for t in ordered if t[0] == self._method] + [
                t for t in ordered if t[0] != self._method
            ]
        errors: list[str] = []
        for name, build in ordered:
            fd, path = tempfile.mkstemp(suffix=".png", prefix="dexiwa-shot-")
            os.close(fd)
            try:
                code, out, err = self._runner(build(path), 10.0)
                if code == 0 and os.path.exists(path) and os.path.getsize(path) > 0:
                    try:
                        image = Image.open(path)
                        image.load()
                    except Exception:
                        errors.append(f"{name}: unreadable PNG")
                        continue
                    image = image.convert("RGB")
                    self._method = name
                    return Shot(
                        image=image, monitor=1, origin=(0, 0), scale=1.0,
                        display_scale=_env_display_scale() or 1.0,
                    )
                errors.append(f"{name}: {(err or out).strip()[:60]} or exit {code}")
            finally:
                with suppress(OSError):
                    os.unlink(path)
        # v8: GNOME Shell's own D-Bus API (gdbus, zero packages) -- the
        # capture path for GNOME sessions where grim cannot work at all
        # (2026-12-27 live failure: "compositor doesn't support the screen
        # capture protocol" + gnome-screenshot/spectacle not installed).
        if self._method != "gnome-shell":
            fd2, path2 = tempfile.mkstemp(suffix=".png", prefix="dexiwa-shot-")
            os.close(fd2)
            try:
                ok, used, gnome_err = _gnome_shell_capture(
                    self._runner, self._which, path2
                )
                if ok and used:
                    try:
                        image = Image.open(used)
                        image.load()
                    except Exception:
                        errors.append("gnome-shell: unreadable PNG")
                    else:
                        image = image.convert("RGB")
                        self._method = "gnome-shell"
                        return Shot(
                            image=image, monitor=1, origin=(0, 0), scale=1.0,
                            display_scale=_env_display_scale() or 1.0,
                        )
                else:
                    errors.append(f"gnome-shell: {gnome_err}")
            finally:
                with suppress(OSError):
                    os.unlink(path2)
                if used and used != path2:
                    with suppress(OSError):
                        os.unlink(used)
        # last resort: the XWayland grab (X clients only) is still better than
        # nothing when no compositor tool is installed
        if self._mss_fallback is not None:
            mss = self._mss_fallback()
            if mss is not None:
                try:
                    shot = mss.capture()
                except Exception as exc:
                    errors.append(f"mss: {exc}")
                    shot = None
                if shot is not None and not is_blank(shot.image):
                    self._method = "mss"
                    return shot
                if shot is not None:
                    errors.append("mss: blank frame")
        raise RuntimeError(
            "no Wayland capture worked — tried: " + "; ".join(errors or ["nothing installed"])
            + ". Install one of: grim (Hyprland/sway), gnome-screenshot (GNOME),"
            " spectacle (KDE), or gdbus on GNOME (org.gnome.Shell.Screenshot)"
        )


def _cursor_position() -> tuple[int, int]:
    from pynput.mouse import Controller

    x, y = Controller().position
    return round(x), round(y)


def _default_portal():
    """The shared portal singleton (portal_input.portal); None when the
    GNOME portal is not supported on this box."""
    try:
        from .portal_input import portal
    except ImportError:
        return None
    return portal()


class PortalScreen:
    """F1 (2026-12-28 live failure: "the cat is blind on your desktop" --
    grim/gnome-screenshot/spectacle/mss ALL dead on GNOME Wayland):
    the eyes on the xdg-desktop-portal ScreenCast stream.

    The working capture existed all along -- PortalInputBackend.frame()
    (portal_input.py:459) returns the newest BGRA frame from the SAME
    portal session the hands use -- but only the Dexter VLA loop consumed
    it; WaylandScreen and the screenshot tool never asked. Every reference
    repo with a GNOME Wayland path captures through this exact route
    (trycua/cua portal_screencast.rs + video.rs "latest-frame" cache;
    DeskDive portal.rs Consumer; both opendives; opensky -- whose helper
    is already vendored here as gnome_portal.py).

    Donor glue:
    - BGRA -> PIL: localdive perception/screen.py:286
      ``Image.frombytes("RGB", size, bgra, "raw", "BGRX")`` (the helper
      already strips row stride -- portal_input._read_stdout validates
      ``nbytes == width * height * 4``).
    - origin/scale: the monitor bounds from the portal are LOGICAL
      compositor pixels, the frame is PHYSICAL, so
      ``scale = frame_width / bounds_width`` and clicks mapped back
      through Shot.place() land exactly (trycua Frame/pack_rows space
      doctrine; opensky gnome-portal.py ``self.scaled``).
    - blank guard: is_blank() still applies (a locked screen reads
      near-constant -- MSSScreen/WaylandScreen contract).

    Contract: identical to MSSScreen/WaylandScreen -- capture() returns
    a Shot in the units of the mouse. One helper process, one consent,
    one restore token, shared with the actuator and the Dexter loop
    (portal() singleton); helper death is not fatal -- the next request
    respawns it with the persisted token.
    """

    def __init__(self, portal_factory=None) -> None:
        # injectable for tests: portal_factory() -> backend with
        # .frame() -> (w, h, BGRA) and .bounds -> {x, y, width, height}
        self._portal_factory = portal_factory or _default_portal
        self._portal = None

    def _backend(self):
        if self._portal is None:
            self._portal = self._portal_factory()
        return self._portal

    def capture(self, monitor: int | None = None) -> Shot:
        backend = self._backend()
        if backend is None:
            raise RuntimeError(
                "portal screen: no GNOME portal backend (not GNOME Wayland, "
                "or python3-gi missing)"
            )
        w, h, bgra = backend.frame()
        if len(bgra) != w * h * 4:
            raise RuntimeError(
                f"portal frame size mismatch: {len(bgra)} bytes for {w}x{h}"
            )
        # localdive mss donor (perception/screen.py:282-288): one-pass BGRX
        image = Image.frombytes("RGB", (w, h), bgra, "raw", "BGRX")
        if is_blank(image):
            raise RuntimeError(
                "portal frame is blank (locked screen or sleeping display)"
            )
        bounds = backend.bounds or {}
        lw = int(bounds.get("width") or 0)
        lh = int(bounds.get("height") or 0)
        scale = (w / lw) if lw > 0 else 1.0
        if lh > 0 and abs(scale - (h / lh)) > 0.01:
            raise RuntimeError(
                f"portal frame {w}x{h} does not match monitor {lw}x{lh}"
            )
        # the Shot contract (localdive MSSScreen._shot): origin is the
        # monitor's desktop position in CAPTURED pixels -- place() divides
        # (origin + share * size) by scale to land in mouse units
        origin = (
            round(int(bounds.get("x") or 0) * scale),
            round(int(bounds.get("y") or 0) * scale),
        )
        return Shot(
            image=image,
            monitor=1,
            origin=origin,
            scale=scale,
            display_scale=max(1.0, float(scale)),
        )

    def capture_at(self, place: tuple[int, int]) -> Shot:
        return self.capture()

    def monitor_at(self, place: tuple[int, int]) -> int | None:
        return 1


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
