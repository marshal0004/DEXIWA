"""Shot, Point and Window — the coordinate contract (localdive transplant).

From localdive src/localdive/interfaces.py (Apache-2.0). The Shot contract
is what keeps VLM clicks on target: origin (desktop px of the capture's
top-left), scale (captured px per desktop px on HiDPI) and display_scale.
Every grounding answer is mapped back through these numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from PIL import Image


@dataclass(frozen=True)
class Shot:
    """One captured picture of a monitor, in the units of the mouse.

    image: the picture. monitor: which one it is. origin: the desktop point
    of its top-left corner, in mouse units. scale: captured pixels per mouse
    unit (HiDPI). display_scale: what the desktop thinks its scaling is.
    """

    image: Image.Image
    monitor: int
    origin: tuple[int, int]
    scale: float = 1.0
    display_scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.image, Image.Image):
            raise TypeError("shot.image must be a PIL Image")


@dataclass(frozen=True)
class Point:
    """A point on the desktop, in the units of the mouse."""

    x: int
    y: int
    found: bool = True
    box: tuple[int, int, int, int] | None = None
    note: str = ""

    def __bool__(self) -> bool:
        return self.found


@dataclass(frozen=True)
class Window:
    """One application window on the desktop."""

    id: int = 0
    title: str = ""
    app: str = ""
    pid: int = 0
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    focused: bool = False
