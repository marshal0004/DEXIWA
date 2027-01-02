"""v27 — the target language: "4th video in the right column" parsed.

DONOR (Apache-2.0, EschatiaLabs/localdive): src/localdive/agent/targets.py
188-215 `_ORDINALS` (word -> number, "first":1 ... "last":-1 "bottom":-1),
289-349 `readings()` (split name/kind/place, leading ordinal), 361-367
`sides()`, 396-409 `normal()`. The 2027-01-03 live failures the donor
solves, verbatim user lines:

    "i told to click on some video with name it play random one" -> name
    "when i told to play 4th one on a column it play 2nd one"    -> ordinal
    "ok now play the video in 2nd in 1st row"                     -> row

THE LAW (the 2027-01-03 root cause): a 2B VLA is coordinate-exact but
SEMANTICALLY weak -- it cannot reliably count elements or read small text
(NOCA/browser-use/DeskDive all delegate ordinal selection to an ordered
element list; localdive is the only repo with the natural-language
resolution). dexiwa already HAS the ordered list -- the AT-SPI tree -- so
this module turns the user's words into (name, kind, ordinal, region,
row) that element_finder.resolve() answers deterministically, with NO
model in the path.

Parse order (localdive readings(), compact):
    1. "named|called|name as X" forms (the live phrasing) -- X is the name
    2. lift REGION phrases ("in the right column", "at the top") anywhere
    3. lift ROW references ("in 1st row", "the first row") anywhere
    4. cut the name at the first place preposition ("video in the ...")
    5. split the trailing KIND word ("button", "searchbar", "video")
    6. read a leading ORDINAL ("4th", "second", "last")

    parse("the 4th video in the right column") -> Reading("", "video", 4, "right")
    parse("2nd in 1st row")                     -> Reading("", "", 2, row=1)
    parse("that specific video name as Maan panu - I Met her again")
        -> Reading("maan panu i met her again")
    parse("the searchbar")                      -> Reading("", "edit")

Purity: stdlib only, never raises -- an unparseable target is a Reading
with the raw folded text as the name, and the finder's token matching
still gets a chance at it.
"""

from __future__ import annotations

import re
import unicodedata

# localdive _ORDINALS, English core verbatim (targets.py:188-215).
_ORDINALS = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
    "last": -1, "final": -1, "bottom": -1, "top": 1,
}
_ORDINAL_TOKEN = re.compile(
    r"^([1-9][0-9]?)\s*(?:st|nd|rd|th)$", re.IGNORECASE)

#: kind words -- what the thing IS; a role hint for the finder.
_KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("edit", ("search box", "searchbox", "search bar", "searchbar",
              "address bar", "addressbar", "omnibox", "url bar", "urlbar",
              "text box", "textbox", "input field", "field", "input",
              "entry", "search field")),
    ("video", ("video", "song", "track", "clip", "thumbnail",
               "result", "video thumbnail")),
    ("button", ("button", "btn")),
    ("link", ("link", "hyperlink", "item")),
    ("tab", ("tab",)),
    ("image", ("image", "picture", "photo", "icon", "avatar")),
    ("menuitem", ("menu item", "option")),
)

#: region phrases, longest first inside each region.
_REGION_PHRASES = (
    ("right", ("right-hand column", "right hand column", "right column",
               "right side", "right panel", "right-hand side",
               "on the right", "at the right", "to the right", "right")),
    ("left", ("left-hand column", "left hand column", "left column",
              "left side", "left panel", "left-hand side",
              "on the left", "at the left", "to the left", "left")),
    ("top", ("at the top", "topmost", "upper", "top bar", "top")),
    ("bottom", ("at the bottom", "lower", "bottom")),
    ("middle", ("in the middle", "in the center", "in the centre",
                "middle", "center", "centre")),
)
_ROW_RX = re.compile(
    r"\b(?:([1-9][0-9]?)\s*(?:st|nd|rd|th)|(first|second|third|fourth|"
    r"fifth|last|bottom|top))\s+row\b", re.IGNORECASE)

#: "the video named X" / "that specific video name as X" (the live shapes)
_NAMED_RX = re.compile(
    r"\b(?:named|called|name\s+as|with\s+name|entitled|titled)\s+"
    r"(?P<name>.+)$", re.IGNORECASE)

_ARTICLE = re.compile(r"^(?:the|an?|this|that|these|those)\s+(?=\S)",
                      re.IGNORECASE)
_POLITE = re.compile(
    r"^(?:please|now|just|then|also|specific|exact|particular|play|open|"
    r"click|go\s+to)\s+", re.IGNORECASE)
_PLACE = re.compile(
    r"\s+(?:in|on|at|from|inside|within|under|below|above|beside|near|"
    r"next to|close to|of|for)\s+", re.IGNORECASE)
_TRAILING_PREP = re.compile(
    r"\s*(?:\s+(?:in|on|at|of|from|for))?\s*$", re.IGNORECASE)


def fold(text: str) -> str:
    """localdive `normal`'s base: accents/punct stripped, casefolded."""
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9 ]+", " ", text.casefold()).strip()


def _strip_lead(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = _ARTICLE.sub("", text)
        text = _POLITE.sub("", text)
    return text.strip(" ,.;:-")


def _ordinal_of(word: str) -> int | None:
    if word in _ORDINALS:
        return _ORDINALS[word]
    m = _ORDINAL_TOKEN.match(word)
    if m:
        return int(m.group(1))
    return None


def _lift_region(text: str) -> tuple[str, str]:
    """Pull a region phrase out; -> (region, text-without-it)."""
    for region, phrases in _REGION_PHRASES:
        for phrase in phrases:
            rx = re.compile(re.escape(phrase), re.IGNORECASE)
            hit = rx.search(text)
            if hit:
                cut = text[:hit.start()] + " " + text[hit.end():]
                return region, " ".join(cut.split())
    return "", text


def _lift_row(text: str) -> tuple[int, str]:
    """Pull a row reference out; -> (row, text-without-it). row: 1-based,
    negative counts from the end ("last row" -> -1)."""
    m = _ROW_RX.search(text)
    if not m:
        return 0, text
    token = fold(m.group(1) or m.group(2) or "")
    row = _ORDINALS.get(token, 0)
    if m.group(1):
        row = int(m.group(1))
    cut = text[:m.start()] + " " + text[m.end():]
    return row, " ".join(cut.split())


def _head_before_place(text: str) -> str:
    """The name head: text up to the first place preposition, with any
    TRAILING preposition dropped ("2nd in" -> "2nd")."""
    m = _PLACE.search(text)
    head = (text[:m.start()].strip() if m else text.strip())
    return re.sub(r"\s+(?:in|on|at|of|from|for|to)\s*$", "", head).strip()


def _split_kind(text: str) -> tuple[str, str]:
    """"Back button" -> ("back", "button"); "searchbar" -> ("", "edit").

    localdive split_kind compact: the kind can lead or trail; the name is
    the other part; whole-text kind -> empty name."""
    plain = fold(text)
    if not plain:
        return "", ""
    best = (plain, "")
    for kind, words in _KINDS:
        for w in words:
            token = fold(w)
            if plain == token:
                if len(best[0]) > 0:
                    best = ("", kind)
                continue
            if token in plain:
                if plain.endswith(token):
                    name = plain[: len(plain) - len(token)].strip()
                elif plain.startswith(token + " "):
                    name = plain[len(token) + 1:].strip()
                else:
                    name = plain.replace(token, " ", 1).strip()
                if name and len(name) < len(best[0]):
                    best = (name, kind)
    return best


class Reading:
    """One parsed way to click: what, which of it, and where."""

    __slots__ = ("name", "kind", "ordinal", "region", "row", "raw")

    def __init__(self, name: str, kind: str = "", ordinal: int = 0,
                 region: str = "", row: int = 0, raw: str = ""):
        self.name = str(name or "").strip()
        self.kind = str(kind or "")
        self.ordinal = int(ordinal or 0)
        self.region = str(region or "")
        self.row = int(row or 0)
        self.raw = str(raw or "")

    def __repr__(self) -> str:  # tests read this
        return (f"Reading(name={self.name!r}, kind={self.kind!r}, "
                f"ordinal={self.ordinal}, region={self.region!r}, "
                f"row={self.row})")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Reading):
            return NotImplemented
        return (self.name == other.name and self.kind == other.kind
                and self.ordinal == other.ordinal
                and self.region == other.region and self.row == other.row)


def _leading_ordinal(plain: str) -> tuple[int, str]:
    """localdive readings() step: a leading "4th"/"second" before the name."""
    words = plain.split()
    if not words:
        return 0, plain
    od = _ordinal_of(words[0])
    if od is not None:
        return od, " ".join(words[1:])
    return 0, plain


def _parse_inner(text: str) -> Reading:
    region, text = _lift_region(text)
    row, text = _lift_row(text)
    head = _head_before_place(text)
    head = _strip_lead(head)
    name, kind = _split_kind(head)
    ordinal, name = _leading_ordinal(name)
    if not name and not ordinal:
        # a bare positional reference ("the video in 2nd in 1st row"): the
        # ordinal can sit after a place word -- lift the first ordinal
        # token from the whole remainder (localdive reads only leading
        # ordinals; this covers the live phrasing).
        for word in fold(text).split():
            od = _ordinal_of(word)
            if od is not None:
                ordinal = od
                break
    return Reading(name, kind, ordinal, region, row)


def parse(target: str) -> Reading:
    """The one entry point. Never raises; unparsed -> raw name reading."""
    raw = str(target or "")
    try:
        text = _strip_lead(raw)
        if not text:
            return Reading("", raw=raw)
        m = _NAMED_RX.search(text)
        if m:
            inner = _strip_lead(m.group("name"))
            reading = _parse_inner(inner)
            # the named form IS the name; no region/row games inside it
            return Reading(reading.name, reading.kind, 0, "", 0, raw)
        reading = _parse_inner(text)
        reading.raw = raw
        return reading
    except Exception:
        return Reading(fold(_strip_lead(raw)), raw=raw)
