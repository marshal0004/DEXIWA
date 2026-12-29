"""Grounding: ask the vision model where something is, read its answer.

TRANSPLANTED from localdive src/localdive/grounding/deixis.py and
grounding/answer.py (Apache-2.0), the pieces dexiwa's find-and-click
needs. The deixis prompt + 0-1000 grid + not_found refusal is the proven
contract for small local VLMs (localdive runs it against Ollama
qwen2.5-vl; NOCA's compatibility.py independently picked the same
coordinate_scale=1000 for the qwen family).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .platform.interfaces import Point, Shot

NOT_FOUND = "The vision model does not see it on the screen."

_NUMBER = r"-?\d+(?:\.\d+)?"
_NUMBERS = rf"{_NUMBER}(?:\s*[,\s]\s*{_NUMBER}){{1,3}}"
_X_AND_Y = re.compile(
    rf"\bx[\"']?\s*[:=]\s*[\"']?({_NUMBER})[\"']?[\s,;]*(?:and\s+)?[\"']?\by[\"']?\s*[:=]\s*[\"']?({_NUMBER})",
    re.IGNORECASE,
)
_GROUP = re.compile(rf"[\[(>]\s*({_NUMBERS})\s*[\])<]")
_TAGGED = re.compile(rf"(?:<[^>]*>|[\[(\s])*({_NUMBERS})(?:<[^>]*>|[\])\s])*")
_REFUSAL = re.compile(
    r"\bnot[ _]?(?:found|visible|present)\b(?![\"']?\s*[:=]\s*false)|\bfound[\"']?\s*[:=]\s*false",
    re.IGNORECASE,
)
_Y_FIRST = "box_2d"  # Gemini and Gemma write [y1, x1, y2, x2]

POINT_SCHEMA = {
    "properties": {
        "x": {
            "description": "X coordinate as integer in [0, 1000]",
            "maximum": 1000,
            "minimum": 0,
            "title": "X",
            "type": "integer",
        },
        "y": {
            "description": "Y coordinate as integer in [0, 1000]",
            "maximum": 1000,
            "minimum": 0,
            "title": "Y",
            "type": "integer",
        },
    },
    "required": ["x", "y"],
    "title": "VisualLocalizerOutput",
    "type": "object",
}
NOT_FOUND_SCHEMA = {
    "properties": {"not_found": {"const": True, "title": "Not Found", "type": "boolean"}},
    "required": ["not_found"],
    "title": "NotFound",
    "type": "object",
}


def build_deixis_prompt(target: str, refusal: bool = True) -> str:
    line = (
        ' * If the target is not visible on the screen, output {"not_found": true} instead.\n'
        if refusal
        else ""
    )
    schema = {"anyOf": [POINT_SCHEMA, NOT_FOUND_SCHEMA]} if refusal else POINT_SCHEMA
    return (
        "Localize an element on the GUI image according to the provided target and "
        "output a click position.\n"
        f" * You must output a valid JSON following the format: {schema}\n"
        f"{line}"
        f" Your target is:\n{target}"
    )


def read_answer(text: str) -> list[float] | None:
    """Return [x, y] or [x1, y1, x2, y2] as written, [] for a refusal, None without a position."""
    text = text.rsplit("```", 1)[-1]
    start = text.find("{")
    while start >= 0:
        try:
            value, length = json.JSONDecoder().raw_decode(text[start:])
        except ValueError:
            length = 1
        else:
            found = _read(value)
            if found is not None:
                return found
        start = text.find("{", start + length)
    if pairs := _X_AND_Y.findall(text):
        values = [float(value) for value in pairs[-1]]
        if all(math.isfinite(value) for value in values):
            return values
    if groups := [group for group in _GROUP.findall(text) if group != "0, 1000"]:
        return _numbers(groups[-1])
    if match := _TAGGED.fullmatch(text):
        return _numbers(match[1])
    return [] if _REFUSAL.search(text) else None


def _numbers(text: str) -> list[float] | None:
    values = [float(value) for value in re.findall(_NUMBER, text)]
    if len(values) not in {2, 4} or not all(math.isfinite(value) for value in values):
        return None
    return values


def _read(value: Any) -> list[float] | None:
    if isinstance(value, str):
        match = _TAGGED.fullmatch(value)
        return _numbers(match[1]) if match else None
    if isinstance(value, list):
        if len(value) in {2, 4}:
            parsed_items = [_number(item) for item in value]
            if all(item is not None for item in parsed_items):
                return [item for item in parsed_items if item is not None]
        return next((found for item in value if (found := _read(item)) is not None), None)
    if not isinstance(value, dict):
        return None
    if value.get("not_found") is True or value.get("found") is False:
        return []
    for names in (("x1", "y1", "x2", "y2"), ("x", "y")):
        corner = [_number(value.get(name)) for name in names]
        if None not in corner:
            return [number for number in corner if number is not None]
    for name, item in value.items():
        found = _read(item)
        if found is not None:
            if name == _Y_FIRST and len(found) == 4:
                return [found[1], found[0], found[3], found[2]]
            return found
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, str) and re.fullmatch(_NUMBER, value.strip()):
        parsed = float(value)
    elif isinstance(value, bool) or not isinstance(value, int | float):
        return None
    else:
        parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def point_from(text: str, shot: Shot, model_size: tuple[int, int]) -> Point:
    """Map an answer on a 0 to 1000 grid, in pixels of the sent image, or as fractions."""
    values = read_answer(text)
    if values is None:
        return no_position(text, shot)
    if not values or min(values) < 0:
        return Point(*shot.origin, found=False, note=NOT_FOUND)
    if max(values) <= 1 and any(value % 1 for value in values):
        unit = (1.0, 1.0)
    elif max(values) <= 1000:
        unit = (1000.0, 1000.0)
    else:
        unit = (float(model_size[0]), float(model_size[1]))
    if not all(math.isfinite(size) for size in unit):
        return no_position(text, shot)
    shares = [value / unit[index % 2] for index, value in enumerate(values)]
    return place(shares, shot) if max(shares) <= 1 else no_position(text, shot)


def place(shares: list[float], shot: Shot) -> Point:
    """Turn shares of the image, as a point or two corners, into a point on the desktop."""
    size = shot.image.size
    desktop = [
        (shot.origin[index % 2] + share * size[index % 2]) / shot.scale
        for index, share in enumerate(shares)
    ]
    if len(desktop) == 2:
        return Point(round(desktop[0]), round(desktop[1]))
    left, right = sorted(desktop[::2])
    top, bottom = sorted(desktop[1::2])
    box = (round(left), round(top), round(right - left), round(bottom - top))
    return Point(round((left + right) / 2), round((top + bottom) / 2), box=box)


def no_position(text: str, shot: Shot) -> Point:
    shown = " ".join(text.split())[:120] or "nothing"
    return Point(*shot.origin, found=False, note=f"The vision model gave no position: {shown}")
