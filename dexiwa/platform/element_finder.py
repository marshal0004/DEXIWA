"""v27 — the deterministic resolver: a Reading vs the AT-SPI element list.

DONORS:
- localdive (Apache-2.0) src/localdive/agent/finder.py:423-441 `_chosen`:
  "if reading.ordinal: rows = sorted(found, key=lambda e:
  (round(e.center[1] / 12), e.center[0])); index = reading.ordinal - 1
  if reading.ordinal > 0 else len(rows) - 1" -- the ROW-MAJOR geometric
  indexing that answers "the 4th video in the right column" without any
  model. Plus finder.py:265-296's cascade doctrine: exact name -> fuzzy
  name -> the eyes (the VLA); dexiwa's uitars_click IS the eyes.
- browser-use (MIT) ax.py:644-651: the numbered element list the model
  reads is PAGE-ORDERED, so ordinals ride the list; here the AT-SPI walk
  order + geometry play the same role. NOCA (Apache-2.0)
  controllers/docs/computer.md: "search returns ranked matches" -- the
  ranked-name-match half below.

THE 2027-01-03 ROOT CAUSE it fixes: the brain sent uitars_click('2nd in
1st row') / ('the 4th video in the right side column') / ('that specific
video name as Maan panu - i Met her again') and the VLA clicked A video,
not THE video -- a 2B VLA cannot count rows or read 9-px titles. The
AT-SPI tree already carries every link's name and rectangle; this module
picks the exact element, then the click rides the EXISTING a11y lane
(AtspiHands.click: DoAction first, coordinates after).

resolve(target: str, elements) -> (element, how) | (None, why)

Matching ladder per element label (localdive likeness, compact):
    1. exact folded equality
    2. token containment: every name token appears in the label
       (order-free -- video titles differ from spoken order)
    3. folded substring either way
    4. difflib ratio >= 0.62 (the fuzzy shoulder)
Filters apply before the ladder: kind -> role set, region -> geometric
half/third of the element set's bounding box, row -> y-clustering with
the median element height as the row pitch (localdive's 12-px rounding is
the grid constant; a real grid uses its own pitch).
The ordinal picks from the MATCHED candidates sorted row-major; negative
counts from the end ("the last one").
A name that matches nothing, with positional anchors present, retries as
a pure positional pick (kind+region+row/ordinal) -- "play the 4th one in
the right column" never had a name to match.

Purity: stdlib + difflib only. Works on ANY objects with left/top/width/
height/role/name-or-label attributes (the atspi.Element duck); fully
headless-testable.
"""

from __future__ import annotations

import difflib
import statistics

from .targets import Reading, fold, parse

#: kind -> roles worth clicking for that kind (atspi.py's fixed English
#: roles). A kind word is a HINT, not a hard wall: the role set widens to
#: "any labeled element" when the kind is empty.
_KIND_ROLES = {
    "video": {"link", "listitem", "cell", "tab", "image", "treeitem",
               "row"},
    "link": {"link", "listitem", "tab", "cell", "treeitem", "row"},
    "button": {"button", "menuitem", "toggle button"},
    "edit": {"edit", "text"},
    "tab": {"tab"},
    "image": {"image", "link"},
    "menuitem": {"menuitem", "listitem"},
}

#: tokens never required for token containment (they decorate targets).
_STOP = {"the", "a", "an", "of", "on", "in", "at", "to", "for", "with",
         "and", "or", "that", "this", "specific", "exact", "present",
         "one", "youtube", "video", "song"}

_ROW_GRID = 12  # localdive's row-major rounding constant (finder.py:427)


def _center(el) -> tuple[float, float]:
    return (float(el.left) + float(el.width) / 2.0,
            float(el.top) + float(el.height) / 2.0)


def _label(el) -> str:
    return str(getattr(el, "label", None)
              or getattr(el, "name", "")
              or getattr(el, "value", "") or "")


def _tokens(text: str) -> list[str]:
    return [t for t in fold(text).split() if len(t) >= 2 and t not in _STOP]


def _score(name_tokens: list[str], name_plain: str, label: str,
           label_plain: str) -> int | None:
    """0 (exact) .. 3 (fuzzy); None = no match. The localdive ladder."""
    if not name_plain:
        return None
    if name_plain == label_plain:
        return 0
    if name_tokens and all(t in label_plain.split() for t in name_tokens):
        return 1
    if name_plain in label_plain or label_plain in name_plain:
        return 2
    ratio = difflib.SequenceMatcher(None, name_plain, label_plain).ratio()
    if ratio >= 0.62:
        return 3
    return None


def _region_keeps(el, region: str, box: tuple[float, float, float, float]
                 ) -> bool:
    x0, y0, x1, y1 = box
    cx, cy = _center(el)
    span_x, span_y = (x1 - x0) or 1.0, (y1 - y0) or 1.0
    fx, fy = (cx - x0) / span_x, (cy - y0) / span_y
    if region == "right":
        return fx >= 0.55
    if region == "left":
        return fx <= 0.45
    if region == "top":
        return fy <= 0.40
    if region == "bottom":
        return fy >= 0.60
    if region == "middle":
        return 0.35 <= fx <= 0.65
    return True


def _rows(els: list, pitch: float):
    """Cluster by y (localdive's row-major banding, pitch from the data)."""
    ordered = sorted(els, key=_center)
    rows: list[list] = []
    last_y = None
    for el in ordered:
        y = _center(el)[1]
        if last_y is None or y - last_y > pitch:
            rows.append([el])
        else:
            rows[-1].append(el)
        last_y = y
    return rows


def _row_pitch(els: list) -> float:
    heights = [max(8.0, float(getattr(el, "height", 0) or 0)) for el in els]
    try:
        return max(24.0, statistics.median(heights) * 1.25)
    except statistics.StatisticsError:
        return 48.0


def _pick_ordinal(candidates: list, ordinal: int) -> object | None:
    """localdive finder.py:430-435: row-major sort, then the ordinal."""
    if not candidates or not ordinal:
        return None
    ordered = sorted(
        candidates,
        key=lambda e: (round(_center(e)[1] / _ROW_GRID), _center(e)[0]))
    index = ordinal - 1 if ordinal > 0 else len(ordered) + ordinal
    if 0 <= index < len(ordered):
        return ordered[index]
    return None


def _bbox(els: list) -> tuple[float, float, float, float]:
    xs0 = [float(e.left) for e in els]
    ys0 = [float(e.top) for e in els]
    xs1 = [float(e.left) + float(e.width) for e in els]
    ys1 = [float(e.top) + float(e.height) for e in els]
    return min(xs0), min(ys0), max(xs1), max(ys1)


def _role_of(el) -> str:
    return fold(str(getattr(el, "role", "") or ""))


def _filter_pool(elements: list, reading: Reading) -> list:
    """The labeled elements, kind-role-filtered when the kind is known."""
    pool = [el for el in elements if _label(el).strip()]
    if reading.kind and reading.kind in _KIND_ROLES:
        roles = _KIND_ROLES[reading.kind]
        strict = [el for el in pool if _role_of(el) in roles]
        if strict:
            return strict
        return pool  # the kind's roles are empty here: keep all labeled
    return pool


def _apply_place(candidates: list, reading: Reading):
    """Region + row filters over the current candidate set."""
    if reading.region and len(candidates) >= 2:
        box = _bbox(candidates)
        candidates = [el for el in candidates
                      if _region_keeps(el, reading.region, box)]
    if reading.row and len(candidates) >= 2:
        rows = _rows(candidates, _row_pitch(candidates))
        index = reading.row - 1 if reading.row > 0 else len(rows) + reading.row
        if 0 <= index < len(rows):
            candidates = rows[index]
    return candidates


def resolve(target: str, elements: list) -> tuple[object | None, str]:
    """Parse + match + pick. -> (element, how) or (None, why)."""

    if not elements:
        return None, "no elements"
    reading = parse(target)
    pool = _filter_pool(elements, reading)
    if not pool:
        return None, "no labeled elements"

    how_bits = [f"target={reading.name or reading.kind or 'anything'!r}"]
    if reading.ordinal:
        how_bits.append(f"ordinal={reading.ordinal}")
    if reading.region:
        how_bits.append(f"region={reading.region}")
    if reading.row:
        how_bits.append(f"row={reading.row}")

    # -- pass 1: name matching (when there is a name to match) --
    name_plain = fold(reading.name)
    name_tokens = _tokens(reading.name)
    if name_tokens or name_plain:
        best: tuple[int, object] | None = None
        for el in pool:
            label = _label(el)
            score = _score(name_tokens, name_plain, label, fold(label))
            if score is not None:
                if best is None or score < best[0]:
                    best = (score, el)
        if best is not None:
            candidates = [best[1]]
            how_bits.append(f"name-match={best[0]}")
        else:
            candidates = []
    else:
        candidates = list(pool)

    # -- positional filters on whatever the name match left --
    if candidates:
        filtered = _apply_place(candidates, reading)
        if filtered:
            candidates = filtered

    # -- pass 2 (name matched nothing / positional-only): pure pick --
    if not candidates and (reading.kind or reading.region or reading.row
                           or reading.ordinal):
        positional = _apply_place(list(pool), reading)
        if positional and (reading.ordinal or reading.row or len(positional) == 1):
            candidates = positional
            how_bits.append("positional")

    picked = None
    if len(candidates) == 1:
        picked = candidates[0]
    elif len(candidates) > 1:
        picked = _pick_ordinal(candidates, reading.ordinal or 1)
        if picked is None:
            picked = candidates[0]
        if reading.ordinal:
            how_bits.append("row-major")
        else:
            how_bits.append("first-of-several")

    if picked is None:
        return None, "no match (" + ", ".join(how_bits) + ")"
    label = _label(picked)
    shown = label[:60] + ("..." if len(label) > 60 else "")
    how = f"element '{shown}' ({_role_of(picked) or 'element'}, " + \
        ", ".join(how_bits) + ")"
    return picked, how
