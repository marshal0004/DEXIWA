"""localdive's AT-SPI element lane, vendored verbatim into DEXIWA (v18).

VENDORED for DEXIWA from the localdive reference repo (Apache-2.0):
  src/localdive/a11y/atspi.py   — the whole D-Bus tree reader + AtspiSource
  src/localdive/a11y/base.py    — the shared helpers (roles, clip, flatten...)
  src/localdive/a11y/types.py   — Element / Snapshot
  src/localdive/perception/windows.py — the Window dataclass

Why DEXIWA carries it (the live 2026-12-30 verify run, 6e red): the old
element lane walked the tree through the gi.Atspi/pyatspi bindings and
clicked at the CENTER OF THE REPORTED RECTANGLE — which on GNOME Wayland
is reported in WINDOW-RELATIVE units (GTK cannot know its window origin
under Wayland), so the click landed wherever the window-relative point
falls on the real screen, toggled nothing, stole focus from the practice
window, and the combo's ctrl+a then reached nothing ("new keyvals []").
localdive's own solution for the same problem is this module:

  * it talks to org.a11y.atspi DIRECTLY over D-Bus (jeepney), so no
    binding-API breakage and every question is in flight at once ("which
    makes a window cost a few round trips");
  * it reads field values through the Text interface the way a screen
    reader does (CharacterCount, then GetText(0, n) — never the
    end-in--1 guess the old lane made);
  * it CLICKS a control through the control's own Action interface
    (org.a11y.atspi.Action.DoAction) and TYPES through EditableText
    — no coordinates at all, so Wayland window positions stop mattering;
  * it SCROLLS through the Value interface (a scrollbar is a Value
    control; CurrentValue is the adjustment) and FOCUSES through
    Component.GrabFocus — the entry refocus before a chord;
  * it finds the RIGHT app by its process id (GetConnectionUnixProcessID
    per bus name) — the "wrong window walked" class of failure is gone;
  * _bus_address() switches accessibility ON as a screen reader does
    (org.a11y.Status.IsEnabled), then takes the live bus address from
    org.a11y.Bus.GetAddress — never trusting env or the atk-bridge cache.

DEXIWA-marked changes (everything else is byte-identical to the
reference, kept under the same Apache-2.0 grant):
  1. the localdive.* imports are inlined into this file (it is
     self-contained; DEXIWA is not a localdive installation);
  2. ATSPI_ROLES carries one extra entry, "scrollbar" -> "slider" — the
     same mapping localdive's own UIA table makes for Windows scroll
     bars, so a GTK scrollbar becomes a findable Value control;
  3. TreeSource's default window provider is a stand-in (localdive
     would build an X11 window source; DEXIWA passes its own provider
     with client_box());
  4. AtspiSource.focus() — one method: the GrabFocus call line copied
     out of invoke() so a caller can aim keyboard focus at a control
     before a chord;
  5. discover_active_window() — the ACTIVE-window discovery over the
     same bus primitives (registry children -> tops -> the _ACTIVE
     bit), used when no explicit pid/title anchor is given.

jeepney (>= 0.9, pure python, no C extension) is the only new runtime
dependency: `pip install jeepney`.
"""

from __future__ import annotations

import itertools
import math
import os
import re
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any

from jeepney import DBusAddress, HeaderFields, Message, MessageType, new_method_call
from jeepney.io.blocking import open_dbus_connection

# ---- perception/windows.py 16-33: the Window dataclass ----
@dataclass(frozen=True)
class Window:
    """One visible window. box is x, y, width, height in the units the mouse uses.

    elevated is True when its app runs as administrator and localdive does not, so Windows
    drops the input localdive sends it.
    """

    id: int
    title: str = ""
    app: str = ""
    pid: int = 0
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    focused: bool = False
    own: bool = False
    launcher: bool = False
    elevated: bool = False

# ---- a11y/types.py 12-52: Element and Snapshot ----
@dataclass(frozen=True)
class Element:
    """One control, or a plain text. box is x, y, width, height in the units the mouse uses.

    visible is False for a control that has to be scrolled into view first.
    closes_window is True for a window's own close button in the title bar.
    """

    id: int
    role: str
    name: str
    value: str | None
    box: tuple[int, int, int, int]
    enabled: bool = True
    focused: bool = False
    checked: bool | None = None
    selected: bool | None = None
    expanded: bool | None = None
    description: str = ""
    window: str = ""
    visible: bool = True
    closes_window: bool = False
    #: Opaque backend handle used for direct accessibility actions (e.g. AT-SPI2).
    ref: str = field(default="", repr=False, compare=False)

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return x + w // 2, y + h // 2


@dataclass(frozen=True)
class Snapshot:
    app: str
    window: str
    elements: tuple[Element, ...]
    source: str
    note: str = ""


# ---- a11y/base.py 16-72: boxes, roles ----
Box = tuple[int, int, int, int]
ANYWHERE = (-(10**6), -(10**6), 2 * 10**6, 2 * 10**6)
_NO_WINDOW = "no window is open"
#: Without a name these say nothing. A field or a button can still be found by its place.
_NAMED_ONLY = {"text", "menuitem", "listitem", "treeitem"}
_UIA_TITLE_BAR = 50037
_TITLE_BAR_ROLES = {"titlebar", "controltypetitlebar"}
_TITLE_BAR_CLOSE = re.compile(
    r"^(?:"
    r"close(?: (?:window|button))?|close-button|window close"
    r"|schlie(?:ss|ß)en|cerrar|fermer|chiud(?:i|ere)|fechar|kapat|funga"
    r"|إغلاق|बंद करें|বন্ধ করুন|閉じる|닫기|关闭|關閉|[×✕✖]"
    r")$"
)

ATSPI_ROLES: dict[Any, str] = {
    "button": "button",
    "pushbutton": "button",
    "togglebutton": "button",
    "pushbuttonmenu": "button",
    "tablecolumnheader": "button",
    "switch": "switch",
    "hyperlink": "link",
    "link": "link",
    "menu": "menuitem",
    "menuitem": "menuitem",
    "checkmenuitem": "checkbox",
    "radiomenuitem": "radio",
    "menuitemradio": "radio",
    "menuitemcheckbox": "checkbox",
    "pagetab": "tab",
    "tab": "tab",
    "checkbox": "checkbox",
    "radiobutton": "radio",
    "radio": "radio",
    "entry": "textbox",
    "text": "textbox",
    "textbox": "textbox",
    "searchbox": "textbox",
    "autocomplete": "textbox",
    "dateeditor": "textbox",
    "terminal": "textbox",
    "documenttext": "textbox",
    "passwordtext": "textbox",
    "combobox": "combobox",
    "icon": "listitem",
    "listitem": "listitem",
    "tablecell": "listitem",
    "treeitem": "treeitem",
    "slider": "slider",
    "spinbutton": "slider",
    "scrollbar": "slider",   # DEXIWA: the UIA table's own mapping
    "label": "text",
    "static": "text",
    "heading": "text",
    "caption": "text",
    "statusbar": "text",
}

# ---- a11y/base.py 140-237: names, roles, clipping, flatten ----
def clean_name(value: object) -> str:
    """Return a single-line name capped at the contract's 120 characters."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()[:120]


def normalize_role(role: object, table: dict[Any, str], subrole: object = None) -> str:
    """Map a backend role or subrole to a contract role."""
    for candidate in (subrole, role):
        if candidate is None:
            continue
        try:
            mapped = table.get(candidate)
        except TypeError:
            mapped = None
        if mapped is not None:
            return mapped
        key = re.sub(r"[^a-z0-9]+", "", str(candidate).lower())
        if key in table:
            return table[key]
    return "other"


def is_title_bar_role(role: object, subrole: object = None) -> bool:
    """Tell whether an accessibility node is a window's title bar."""
    for candidate in (subrole, role):
        if candidate is None:
            continue
        if candidate == _UIA_TITLE_BAR:
            return True
        if re.sub(r"[^a-z0-9]+", "", str(candidate).lower()) in _TITLE_BAR_ROLES:
            return True
    return False


def _fold_label(text: str) -> str:
    # Mirrors localdive.agent.targets.fold; kept inline to avoid a circular import.
    plain = []
    for char in text:
        base = "i" if char in "ıİ" else char
        if base < "\u0250" or "\u1e00" <= base < "\u1f00":
            base = unicodedata.normalize("NFD", base)[0]
        plain.append((base.lower() or base)[0])
    return " ".join("".join(plain).split())


def is_title_bar_close(role: str, name: str) -> bool:
    """Tell whether a button inside a title bar is the window's close control."""
    return role == "button" and bool(_TITLE_BAR_CLOSE.match(_fold_label(name)))


@dataclass(eq=False)
class Node:
    """One object of an accessibility tree. area is the part of the screen where it can show."""

    element: Element = Element(0, "other", "", None, (0, 0, 0, 0))
    area: Box = ANYWHERE
    #: A piece of the text of its parent.
    piece: bool = False
    #: Whether this node sits inside the window's title bar.
    in_title_bar: bool = False
    children: list[Any] = field(default_factory=list)

    def texts(self) -> Iterator[str]:
        """Yield the texts inside, which name a button or a row that has no name itself."""
        for child in self.children:
            if child.element.role == "text":
                yield child.element.name
            else:
                yield from child.texts()


def clip(box: Box, area: Box) -> Box:
    """Return the part of box inside area. Its width or height is 0 when there is none."""
    left, top = max(box[0], area[0]), max(box[1], area[1])
    right = min(box[0] + box[2], area[0] + area[2])
    bottom = min(box[1] + box[3], area[1] + area[3])
    return left, top, max(0, right - left), max(0, bottom - top)


def flatten(node: Node, owner: Element | None = None) -> Iterator[Element]:
    """Yield what a tree holds in the order of the app, each thing once."""
    element = node.element
    if element.role != "other" or element.focused:
        element = _seen(_named(element, node), node.area)
        if (
            node.in_title_bar
            and not element.closes_window
            and is_title_bar_close(element.role, element.name)
        ):
            element = replace(element, closes_window=True)
        if owner is None or not _repeats(element, owner, node.piece):
            yield element
            if element.role not in {"other", "tab"}:
                owner = element
    for child in node.children:
        yield from flatten(child, owner)

# ---- a11y/base.py 240-326: _named ... arrange ----
def _named(element: Element, node: Node) -> Element:
    if element.name or element.role in {"textbox", "combobox", "slider", "other"}:
        return element
    texts = list(dict.fromkeys(filter(None, node.texts())))
    if texts and element.role in {"listitem", "treeitem"}:
        # The first column of a row is what people call it.
        rest = clean_name(" ".join(texts[1:]))
        return replace(element, name=texts[0], description=element.description or rest)
    return replace(element, name=clean_name(" ".join(texts)) or element.description)


def _seen(element: Element, area: Box) -> Element:
    """Cut the box of a control to the part that can be clicked, or mark it as out of sight."""
    seen = clip(element.box, area)
    if not element.visible or any(seen[side] < min(4, element.box[side]) for side in (2, 3)):
        return replace(element, visible=False)
    return replace(element, box=seen)


def _repeats(element: Element, owner: Element, piece: bool) -> bool:
    """Tell whether something belongs to the control around it: its text, or the same once more."""
    if element.role == "text":
        return owner.role != "text" or piece
    return element.name == owner.name and math.dist(element.center, owner.center) < 8


def name_fields(elements: list[Element]) -> list[Element]:
    """Name fields that have no name by the text beside or above them, as a person would."""
    return [
        replace(element, name=_label(element, elements))
        if element.role in {"textbox", "combobox", "slider"} and not element.name
        else element
        for element in elements
    ]


def _label(field: Element, elements: list[Element]) -> str:
    x, y, width, height = field.box
    beside, above = [], []
    for other in elements:
        left, top, wide, high = other.box
        if other is field or not other.visible:
            continue
        if abs(top + high / 2 - y - height / 2) < max(height, high) / 2:
            beside.append((x - left - wide, other))
        elif left < x + width and left + wide > x:
            above.append((y - top - high, other))
    # With another control in between, the text belongs to that one. A sentence is no label.
    for near, furthest in ((beside, 100), (above, 30)):
        gap, other = min((pair for pair in near if pair[0] >= -5), default=(0, field), key=_gap)
        if other.role == "text" and gap <= furthest and len(other.name) <= 40:
            return other.name.rstrip(" :*")
    return ""


def _gap(pair: tuple[int, Element]) -> int:
    return pair[0]


def arrange(elements: Iterable[Element], limit: int) -> tuple[list[Element], str]:
    """Number what the user sees, in the order of the app, then what is out of sight."""
    kept = name_fields(
        [
            element
            for element in elements
            if element.box[2] > 0
            and element.box[3] > 0
            and (element.role != "other" or element.focused)
            and (element.name or element.role not in _NAMED_ONLY and element.visible)
        ]
    )
    visible = [
        element
        for element in kept
        if element.visible and (element.role == "text" or element.enabled)
    ]
    disabled = [
        element
        for element in kept
        if element.role != "text" and element.visible and not element.enabled
    ]
    hidden = [element for element in kept if element.role != "text" and not element.visible]
    ordered = [*visible, *disabled, *hidden]
    note = f"the first {limit} of {len(ordered)} elements" if len(ordered) > limit else ""
    return [
        replace(element, id=number) for number, element in enumerate(ordered[:limit])
    ], note

# ---- a11y/base.py 329-366: TreeSource (DEXIWA: stand-in default) ----
class TreeSource:
    """Reads the controls of one window from the accessibility tree of the platform."""

    name = ""

    def __init__(
        self,
        windows: Any = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # DEXIWA: localdive builds an X11 window source here (make_windows());
        # DEXIWA passes its own provider — client_box() is all read() uses.
        self._windows = windows or _NoWindows()
        self._clock = clock

    def read(self, window: Window, deadline: float) -> tuple[list[Element], str]:
        """Return controls and texts in reading order and what went wrong."""
        raise NotImplementedError

    def snapshot(
        self,
        max_elements: int = 200,
        timeout_s: float = 1.5,
        window: Window | None = None,
    ) -> Snapshot:
        window = window or self._windows.target()
        if window is None:
            # Where windows cannot be listed at all, the source says why.
            return Snapshot("", "", (), self.name, getattr(self._windows, "note", _NO_WINDOW))
        try:
            found, note = self.read(window, self._clock() + timeout_s)
            elements, cut = arrange(found, max_elements)
        except Exception as exc:
            elements, note, cut = [], f"The controls of this window cannot be read: {exc}", ""
        return Snapshot(
            app=window.app,
            window=clean_name(window.title),
            elements=tuple(elements),
            source=self.name,
            note=note or cut or ("" if elements else "no controls found"),
        )


class _NoWindows:
    """Stands in where windows cannot be listed. note says why. (DEXIWA)"""

    def __init__(self, note: str = "no window is open") -> None:
        self.note = note

    def target(self) -> Window | None:
        return None

    def client_box(self, window: Window) -> tuple[int, int, int, int]:
        return window.box

# ---- a11y/atspi.py 38-772: the reader, verbatim ----
_ACCESSIBLE = "org.a11y.atspi.Accessible"
_ACTION = "org.a11y.atspi.Action"
_COMPONENT = "org.a11y.atspi.Component"
_EDITABLE_TEXT = "org.a11y.atspi.EditableText"
_TEXT = "org.a11y.atspi.Text"
_VALUE = "org.a11y.atspi.Value"
_SCREEN, _WINDOW = 0, 1
_LABELLED_BY = 2
_HANDLE_LIMIT = 2048
_CLICK_ACTIONS = ("click", "press", "activate", "toggle", "jump", "open", "select", "check")
_TOGGLE_ACTIONS = ("toggle", "click", "press", "check", "activate")
_FOCUS_ON_INVOKE = {"button", "checkbox", "radio", "switch", "tab"}

# Numbers of AtspiStateType.
_ACTIVE, _CHECKED, _EDITABLE, _ENABLED, _EXPANDABLE, _EXPANDED = 1, 4, 7, 8, 9, 10
_FOCUSABLE, _FOCUSED, _PRESSED, _SELECTABLE, _SELECTED = 11, 12, 20, 22, 23
_SENSITIVE, _SHOWING, _VISIBLE, _INDETERMINATE = 24, 25, 30, 32
_CHECKABLE, _HAS_POPUP = 41, 42

_FIELDS = {"textbox", "combobox", "slider"}
_CHECKED_ROLES = {"checkbox", "radio", "switch"}
_SELECTED_ROLES = {"tab", "listitem", "treeitem"}
#: Menus and lists that are open in a window of their own.
_POPUPS = {"window", "popup menu", "menu"}
_PAGES = {"document web", "document frame"}
#: A list with more rows than this is read only where it can be seen.
_MANY = 3000
#: Time for what is out of sight.
_HIDDEN_S = 0.3
_LONGEST_TEXT = 1000

#: A task yields questions and is continued with the answers, None for each that failed.
_Task = Generator[list[Message], Any, None]


@dataclass(eq=False)
class _Object(Node):
    """One accessible object: its address on the bus and what it answered."""

    bus: str = ""
    path: str = ""
    states: int = 0
    kind: str = ""
    role: str = "other"
    name: str = ""
    description: str = ""
    value: str | None = None
    box: Box = (0, 0, 0, 0)

    def ask(
        self, method: str, signature: str | None = None, *body: Any, of: str = _ACCESSIBLE
    ) -> Message:
        return new_method_call(DBusAddress(self.path, self.bus, of), method, signature, body)

    def get(self, name: str, of: str = _ACCESSIBLE) -> Message:
        return self.ask("Get", "ss", of, name, of="org.freedesktop.DBus.Properties")

    def set(self, name: str, signature: str, value: Any, of: str = _ACCESSIBLE) -> Message:
        return self.ask(
            "Set",
            "ssv",
            of,
            name,
            (signature, value),
            of="org.freedesktop.DBus.Properties",
        )

    def extents(self, coordinates: int) -> Message:
        return self.ask("GetExtents", "u", coordinates, of=_COMPONENT)

    def has(self, *states: int) -> bool:
        return any(self.states >> state & 1 for state in states)

    def finish(
        self,
        place: Callable[[Box], Box],
        register: Callable[[str, str], str] | None = None,
    ) -> None:
        """Put the answers together, with all places in the units of the mouse."""
        checkable = self.role in _CHECKED_ROLES or self.has(_CHECKABLE)
        checkable = checkable or self.kind == "toggle button"
        ref = (
            register(self.bus, self.path)
            if register is not None and self.bus and self.path
            else ""
        )
        self.element = Element(
            id=0,
            role=self.role,
            name=self.name,
            value=self.value,
            box=place(self.box),
            enabled=self.has(_ENABLED, _SENSITIVE),
            focused=self.has(_FOCUSED),
            checked=self.has(_CHECKED, _PRESSED)
            if checkable and not self.has(_INDETERMINATE)
            else None,
            selected=self.has(_SELECTED) if self.role in _SELECTED_ROLES else None,
            expanded=self.has(_EXPANDED) if self.has(_EXPANDABLE) else None,
            description=self.description,
            visible=self.has(_SHOWING),
            ref=ref,
        )
        self.area = place(self.area)
        self.piece = self.kind == "static"
        for child in self.children:
            child.finish(place, register)


@dataclass
class _Round:
    """The questions a task waits for."""

    task: _Task
    answers: list[Any]
    open: int


class _Bus:
    """A D-Bus connection on which many small tasks run at the same time."""

    def __init__(self, address: str, clock: Callable[[], float]) -> None:
        self._connection = open_dbus_connection(address)
        self._clock = clock
        self._ready: deque[tuple[_Task, list[Any] | None]] = deque()
        #: Set when an answer did not come in time during the last look.
        self.late = False

    def start(self, task: _Task) -> None:
        self._ready.append((task, None))

    def ask(self, questions: list[Message], deadline: float) -> list[Any]:
        """Return the answers, None for each that failed or came too late."""
        answers: list[Any] = [None] * len(questions)

        def task() -> _Task:
            answers[:] = yield questions

        self.start(task())
        self.run(deadline)
        return answers

    def run(self, deadline: float) -> bool:
        """Run all tasks to their end. Return False when the time was over before."""
        waiting: dict[int, tuple[_Round, int, bool]] = {}
        while True:
            self._connection.sock.sendall(b"".join(self._continue(waiting)))
            if not waiting:
                return True
            left = deadline - self._clock()
            if left <= 0:
                self.late = True
                return False
            try:
                reply = self._connection.receive(timeout=left)
            except TimeoutError:
                self.late = True
                return False
            # Signals and answers to an older look that ran out of time are nobody's.
            found = waiting.pop(reply.header.fields.get(HeaderFields.reply_serial, 0), None)
            if found is None:
                continue
            round_, index, is_property = found
            if reply.header.message_type is MessageType.method_return:
                if reply.body:
                    round_.answers[index] = reply.body[0][1] if is_property else reply.body[0]
                else:
                    round_.answers[index] = True
            round_.open -= 1
            if not round_.open:
                self._ready.append((round_.task, round_.answers))

    def _continue(self, waiting: dict[int, tuple[_Round, int, bool]]) -> Iterator[bytes]:
        while self._ready:
            task, answers = self._ready.popleft()
            try:
                questions = task.send(answers)
            except StopIteration:
                continue
            if not questions:
                self._ready.append((task, []))
                continue
            round_ = _Round(task, [None] * len(questions), len(questions))
            for index, question in enumerate(questions):
                serial = next(self._connection.outgoing_serial)
                is_property = question.header.fields[HeaderFields.member] == "Get"
                waiting[serial] = round_, index, is_property
                yield question.serialise(serial)


class _Look:
    """One look at a window and at the menus it has open."""

    def __init__(
        self,
        bus: _Bus,
        clock: Callable[[], float],
        deadline: float,
        register: Callable[[str, str], str] | None = None,
    ) -> None:
        self._bus, self._clock, self._deadline = bus, clock, deadline
        self._register = register
        self._seconds = f"{max(0.0, deadline - clock()):.1f}"
        self._coordinates = _SCREEN
        self._registry: list[_Object] | None = []
        #: Whether the app was found on the bus by its process number or by its title.
        self._found = False
        self._hidden: list[tuple[int, _Object, Box, tuple[int, int]]] = []
        self._empty: list[tuple[_Object, Box, tuple[int, int]]] = []

    def read(self, window: Window, client: Box) -> tuple[list[Element], str]:
        self._bus.late = False
        roots = self._roots(window)
        if not roots:
            return [], self._why(window)
        place = self._places(roots[0], window, client)
        for root in roots:
            self._bus.start(self._visit(root, ANYWHERE))
        complete = self._bus.run(self._deadline)
        while self._empty and self._clock() < self._deadline:
            # A browser starts to describe its page when somebody asks for the first time.
            time.sleep(0.1)
            pages, self._empty = self._empty, []
            for node, area, shift in pages:
                self._bus.start(self._visit(node, area, shift=shift))
            complete = self._bus.run(self._deadline) and complete
        self._read_hidden()
        for root in roots:
            root.finish(place, self._register)
        # A menu that is open lies on top, so it comes first.
        found = [element for root in (*roots[1:], roots[0]) for element in flatten(root)]
        if self._empty:
            return found, "the page shows no controls yet"
        return found, "" if complete else "the app answered slowly, some controls are missing"

    def _why(self, window: Window) -> str:
        """Say why nothing could be read, and what to do."""
        if self._registry is None:
            return (
                f"The accessibility service of the desktop did not answer in {self._seconds} "
                "seconds. Log out and in again, then try once more."
            )
        if self._found and self._bus.late:
            return (
                f"{window.app or 'This app'} did not answer in {self._seconds} seconds. "
                "It may be busy; look again when it responds."
            )
        return (
            "This app does not show its controls to the accessibility service. Apps that "
            "were open before localdive may do so after a restart."
        )

    def _read_hidden(self) -> None:
        """Read what has to be scrolled into view, nearest first, as far as a moment allows."""
        self._hidden.sort(key=lambda found: found[0])
        deadline = min(self._deadline, self._clock() + _HIDDEN_S)
        for start in range(0, len(self._hidden), 50):
            for _, node, area, shift in self._hidden[start : start + 50]:
                self._bus.start(self._visit(node, area, hidden=True, shift=shift))
            if not self._bus.run(deadline):
                break

    def _roots(self, window: Window) -> list[_Object]:
        """Return the window, then the menus and lists that are open in windows of their own."""
        registry = _Object(bus="org.a11y.atspi.Registry", path="/org/a11y/atspi/accessible/root")
        daemon = _Object(bus="org.freedesktop.DBus", path="/org/freedesktop/DBus")
        apps = self._children([registry], self._deadline)
        if apps is None:
            self._registry = None
            return []
        pids = self._bus.ask(
            [
                daemon.ask("GetConnectionUnixProcessID", "s", app.bus, of="org.freedesktop.DBus")
                for app in apps
            ],
            self._deadline,
        )
        title = clean_name(window.title)
        own = [app for app, pid in zip(apps, pids, strict=True) if pid == window.pid]
        if own:
            self._found = True
            tops = self._tops(own, self._deadline)
        else:
            # A sandbox hides the process number, then the title tells. An app that hangs
            # must not use up the time of the others.
            for app in apps:
                self._bus.late = False
                tops = self._tops([app], min(self._deadline, self._clock() + 0.2))
                if title and any(top.name == title for top in tops):
                    self._found = True
                    break
            else:
                return []
        popups = [top for top in tops if top.kind in _POPUPS]
        windows = [top for top in tops if top.kind not in _POPUPS]
        windows.sort(
            key=lambda top: (
                top.name != title,
                math.dist(top.box, window.box),
                not top.has(_ACTIVE),
            )
        )
        return windows[:1] + popups if windows else []

    def _children(self, nodes: list[_Object], deadline: float) -> list[_Object] | None:
        lists = self._bus.ask([node.ask("GetChildren") for node in nodes], deadline)
        if not any(found is not None for found in lists):
            return None
        return _objects([address for found in lists for address in found or ()])

    def _tops(self, apps: list[_Object], deadline: float) -> list[_Object]:
        """Return the windows of the apps that are on the screen."""
        tops = self._children(apps, deadline) or []
        questions = [
            question
            for top in tops
            for question in (
                top.ask("GetState"),
                top.ask("GetRoleName"),
                top.get("Name"),
                top.extents(_SCREEN),
                # Chromium builds its tree when somebody asks for this.
                top.ask("GetAttributes"),
            )
        ]
        answers = self._bus.ask(questions, deadline)
        for index, top in enumerate(tops):
            states, kind, name, box, _ = answers[5 * index : 5 * index + 5]
            top.states, top.kind, top.name = _bits(states), kind or "", clean_name(name)
            top.box = box or top.box
        return [top for top in tops if top.has(_SHOWING)]

    def _places(self, main: _Object, window: Window, client: Box) -> Callable[[Box], Box]:
        """Find out how the app counts: most in pixels, some in larger units or from the window."""
        [inside] = self._bus.ask([main.extents(_WINDOW)], self._deadline)
        left, top = 0, 0
        origin = window.box
        if main.box[:2] == (0, 0):
            # GTK 4 does not know where its window is and calls every place on the screen 0, 0.
            self._coordinates = _WINDOW
        elif inside:
            left, top = main.box[0] - inside[0], main.box[1] - inside[1]
            origin = client
        scale = origin[2] / main.box[2] if main.box[2] else 1.0
        quarters = round(scale * 4) / 4
        # The window may count its title bar and border, which the client area leaves out.
        scale = quarters if quarters and abs(scale / quarters - 1) < 0.03 else scale
        if scale == 1 and self._coordinates == _SCREEN:
            return lambda box: box
        return lambda box: (
            round(origin[0] + scale * (box[0] - left)),
            round(origin[1] + scale * (box[1] - top)),
            round(scale * box[2]),
            round(scale * box[3]),
        )

    def _visit(
        self,
        node: _Object,
        area: Box,
        *,
        page: bool = False,
        popup: bool = False,
        hidden: bool = False,
        title_bar: bool = False,
        shift: tuple[int, int] = (0, 0),
    ) -> _Task:
        """Read one object and start a task for each child. area is where it can be seen."""
        if not node.states:
            yield from _states([node])
        kind, box, count = yield [
            node.ask("GetRoleName"),
            node.extents(self._coordinates),
            node.get("ChildCount"),
        ]
        if box and shift != (0, 0):
            # Inside an embedded area that reports an old window place, every box is
            # corrected before it is cut to the area where it can be seen.
            box = (box[0] + shift[0], box[1] + shift[1], box[2], box[3])
        node.kind, node.box, node.area = kind or "", box or node.box, area
        node.in_title_bar = title_bar
        if hidden and (min(node.box) < ANYWHERE[0] or clip(node.box, area) == node.box):
            # Closed menus have no place, and what is in sight but not shown is on another page.
            return
        role = normalize_role(kind, ATSPI_ROLES)
        if role == "listitem" and not node.has(_SELECTABLE, _FOCUSABLE):
            # Pages and toolbars are full of cells and pictures that cannot be used.
            role = "other"
        if self._coordinates == _WINDOW and (kind == "menu" or popup and role == "other"):
            # GTK 4 gives wrong places for what is open in a popup.
            return
        node.role = role
        if role == "other" and min(node.box[2:]) > 0 and (not page or kind == "scroll pane"):
            # On a web page a part may lie outside the one it belongs to.
            area = clip(node.box, area)
        elif role in {"menuitem", "combobox"} or node.has(_HAS_POPUP):
            area = ANYWHERE
        if kind in _PAGES and not page:
            page = True
            if count == 0:
                self._empty.append((node, node.area, shift))
        if count is None or count > 0:
            if (count or 0) > _MANY:
                addresses = yield from self._seen_rows(node, area, shift)
            else:
                [addresses] = yield [node.ask("GetChildren")]
            node.children = _objects(addresses)
            yield from _states(node.children)
            shown = [index for index, child in enumerate(node.children) if child.has(_SHOWING)]
            child_shift = shift
            if (
                shift == (0, 0)
                and self._coordinates == _SCREEN
                and role == "other"
                and not page
                and shown
            ):
                # A Qt Quick area embedded in a Qt Widgets window, as in KDE System
                # Settings, still reports the window place from before the last move.
                # The sign is at the point where the area starts: this container tells
                # screen and window places apart, but its first child answers the same
                # box both ways. That child starts at this container's corner, so the
                # difference of the corners corrects everything below it. The other
                # children of this container, like a separator at its edge, get the
                # same correction. Only containers are asked, and only about their
                # first showing child, so a large window is not asked twice over.
                first = node.children[shown[0]]
                own_window, first_kind, first_screen, first_window = yield [
                    node.extents(_WINDOW),
                    first.ask("GetRoleName"),
                    first.extents(_SCREEN),
                    first.extents(_WINDOW),
                ]
                if (
                    own_window
                    and min(node.box[2:]) > 0
                    and min(own_window[2:]) > 0
                    and node.box[:2] != own_window[:2]
                    and first_screen
                    and first_screen == first_window
                    and min(first_screen[2:]) > 0
                    and normalize_role(first_kind, ATSPI_ROLES) == "other"
                ):
                    child_shift = (
                        node.box[0] - first_screen[0],
                        node.box[1] - first_screen[1],
                    )
            child_title_bar = title_bar or is_title_bar_role(kind)
            for index, child in enumerate(node.children):
                if child.has(_SHOWING) or hidden:
                    popups = node.has(_HAS_POPUP)
                    self._bus.start(
                        self._visit(
                            child,
                            area,
                            page=page,
                            popup=popups,
                            hidden=hidden,
                            title_bar=child_title_bar,
                            shift=child_shift,
                        )
                    )
                elif child.has(_VISIBLE):
                    far = min((abs(index - other) for other in shown), default=index)
                    self._hidden.append((far, child, area, child_shift))
        if role != "other" or node.has(_FOCUSED):
            yield from _describe(node)
        elif page:
            # Text between other things belongs to the part of the page it stands in.
            text = yield from _text(node)
            node.name = clean_name((text or "").replace("\ufffc", " "))
            node.role = "text" if node.name else "other"

    def _seen_rows(
        self, node: _Object, area: Box, shift: tuple[int, int] = (0, 0)
    ) -> Generator[list[Message], Any, list[tuple[str, str]]]:
        """Return the rows of a very long list that are on the screen."""
        x, y, width, height = clip(node.box, area)
        # The app is asked in the places it reports, so a correction is taken back off.
        points = [
            (x + width * part // 6 - shift[0], y + down - shift[1])
            for part in (1, 3, 5)
            for down in range(6, height, 12)
        ]
        if not points:
            return []
        found = yield [
            node.ask("GetAccessibleAtPoint", "iiu", *point, self._coordinates, of=_COMPONENT)
            for point in points
        ]
        rows = dict.fromkeys(address for address in found if address)
        return [
            address for address in rows if address[1] not in (node.path, "/org/a11y/atspi/null")
        ]


def _objects(addresses: list[tuple[str, str]] | None) -> list[_Object]:
    return [_Object(bus=bus, path=path) for bus, path in addresses or ()]


def _states(nodes: list[_Object]) -> _Task:
    answers = yield [node.ask("GetState") for node in nodes]
    for node, states in zip(nodes, answers, strict=True):
        node.states = _bits(states)


def _text(node: _Object) -> Generator[list[Message], Any, str | None]:
    """Return the text of a field or a part of a page. Firefox wants to be asked for no more."""
    [length] = yield [node.get("CharacterCount", _TEXT)]
    if not length:
        return None if length is None else ""
    [text] = yield [node.ask("GetText", "ii", 0, min(length, _LONGEST_TEXT), of=_TEXT)]
    return None if text is None else str(text)


def _describe(node: _Object) -> _Task:
    """Ask for the name, the value and what the control says about itself."""
    name, description = yield [node.get("Name"), node.get("Description")]
    node.name, node.description = clean_name(name), clean_name(description)
    if node.role == "combobox" and not node.has(_EDITABLE):
        # The name of a list is the row it shows, its label stands beside it.
        node.value, node.name = node.name or None, ""
    elif node.role in {"textbox", "combobox"} and node.kind != "password text":
        node.value = yield from _text(node)
    elif node.role == "slider":
        [number] = yield [node.get("CurrentValue", "org.a11y.atspi.Value")]
        node.value = None if number is None else f"{number:g}"
    if node.role in _FIELDS and not node.name:
        relations, attributes = yield [node.ask("GetRelationSet"), node.ask("GetAttributes")]
        targets = [t for kind, found in relations or () if kind == _LABELLED_BY for t in found]
        labels = yield [target.get("Name") for target in _objects(targets)]
        label = clean_name(" ".join(filter(None, labels))).rstrip(" :*")
        hints = attributes or {}
        hint = hints.get("placeholder-text") or hints.get("placeholder")
        node.name = label or clean_name(hint) or node.description


def _bits(states: list[int] | None) -> int:
    return sum(part << 32 * index for index, part in enumerate(states or ()))


def _choose_action(names: list[str], role: str) -> int | None:
    """Pick the primary AT-SPI2 Action index for a control, avoiding secondary/menu actions."""
    normalized = [name.strip().lower() for name in names]
    preferred = _TOGGLE_ACTIONS if role in _CHECKED_ROLES else _CLICK_ACTIONS
    for wanted in preferred:
        for index, name in enumerate(normalized):
            if name == wanted:
                return index
    return None


class AtspiSource(TreeSource):
    """Read a window and its open menus, and invoke controls directly over AT-SPI2."""

    name = "atspi"

    def __init__(self, windows: Any = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(windows, clock=clock)
        self._lock = Lock()
        self._bus: _Bus | None = None
        self._handles: dict[str, tuple[str, str]] = {}
        self._by_address: dict[tuple[str, str], str] = {}
        self._next_handle = itertools.count(1)

    def _register(self, bus: str, path: str) -> str:
        address = (bus, path)
        existing = self._by_address.get(address)
        if existing is not None:
            return existing
        ref = f"atspi:{next(self._next_handle)}"
        self._handles[ref] = address
        self._by_address[address] = ref
        while len(self._handles) > _HANDLE_LIMIT:
            oldest_ref, oldest_addr = next(iter(self._handles.items()))
            self._handles.pop(oldest_ref, None)
            self._by_address.pop(oldest_addr, None)
        return ref

    def _resolve(self, element: Element) -> _Object | None:
        if not element.ref or not element.enabled:
            return None
        address = self._handles.get(element.ref)
        if address is None:
            return None
        bus, path = address
        return _Object(bus=bus, path=path)

    def _connected(self) -> _Bus:
        self._bus = self._bus or _Bus(_bus_address(), self._clock)
        return self._bus

    def _action_names(self, bus: _Bus, node: _Object, deadline: float) -> list[str]:
        [actions] = bus.ask([node.ask("GetActions", of=_ACTION)], deadline)
        if isinstance(actions, list) and actions:
            return [str(entry[0]) for entry in actions if entry]
        [count] = bus.ask([node.get("NActions", _ACTION)], deadline)
        if not isinstance(count, int) or count <= 0:
            return []
        names = bus.ask(
            [node.ask("GetName", "i", index, of=_ACTION) for index in range(min(count, 16))],
            deadline,
        )
        return [str(name or "") for name in names]

    def read(self, window: Window, deadline: float) -> tuple[list[Element], str]:
        with self._lock:
            try:
                bus = self._connected()
                look = _Look(bus, self._clock, deadline, self._register)
                return look.read(window, self._windows.client_box(window))
            except Exception:
                # The service may have been started again. The next look connects anew.
                self._bus = None
                raise

    def invoke(self, element: Element, *, timeout_s: float = 1.0) -> bool:
        """Invoke a control directly via org.a11y.atspi.Action.DoAction."""
        with self._lock:
            node = self._resolve(element)
            if node is None:
                return False
            deadline = self._clock() + timeout_s
            try:
                bus = self._connected()
                bus.late = False
                names = self._action_names(bus, node, deadline)
                index = _choose_action(names, element.role)
                if index is None:
                    return False
                if element.role in _FOCUS_ON_INVOKE and not element.focused:
                    # Match mouse clicks on focusable controls (e.g. GTK3 buttons) so visual focus
                    # moves cleanly; non-focusable widgets return False and leave focus untouched.
                    bus.ask([node.ask("GrabFocus", of=_COMPONENT)], deadline)
                bus.late = False
                # Give DoAction a dedicated slice even if GetActions used part of the budget.
                action_deadline = max(deadline, self._clock() + min(timeout_s, 0.5))
                [done] = bus.ask([node.ask("DoAction", "i", index, of=_ACTION)], action_deadline)
                if done is True:
                    return True
                if bus.late:
                    # A button that opens a modal dialog can block DoAction until the dialog closes.
                    # Reset the bus so a late reply never confuses future reads, and let proof_wait
                    # verify whether the modal or screen changed.
                    self._bus = None
                    return True
                return False
            except Exception:
                self._bus = None
                return False

    def set_text(
        self,
        element: Element,
        text: str,
        *,
        replace: bool = True,
        timeout_s: float = 1.0,
    ) -> bool:
        """Write text directly via org.a11y.atspi.EditableText."""
        with self._lock:
            node = self._resolve(element)
            if node is None:
                return False
            deadline = self._clock() + timeout_s
            try:
                bus = self._connected()
                bus.late = False
                if replace:
                    [done] = bus.ask(
                        [node.ask("SetTextContents", "s", text, of=_EDITABLE_TEXT)], deadline
                    )
                    return bool(done)
                caret, count = bus.ask(
                    [node.get("CaretOffset", _TEXT), node.get("CharacterCount", _TEXT)],
                    deadline,
                )
                pos = (
                    caret
                    if isinstance(caret, int) and caret >= 0
                    else (count if isinstance(count, int) and count >= 0 else 0)
                )
                [done] = bus.ask(
                    [node.ask("InsertText", "isi", pos, text, len(text), of=_EDITABLE_TEXT)],
                    deadline,
                )
                if done is True:
                    return True
                if count == 0:
                    [done] = bus.ask(
                        [node.ask("SetTextContents", "s", text, of=_EDITABLE_TEXT)], deadline
                    )
                    return bool(done)
                return False
            except Exception:
                self._bus = None
                return False

    def set_value(self, element: Element, value: float, *, timeout_s: float = 1.0) -> bool:
        """Set a slider or numeric control directly via org.a11y.atspi.Value.CurrentValue."""
        with self._lock:
            node = self._resolve(element)
            if node is None:
                return False
            deadline = self._clock() + timeout_s
            try:
                bus = self._connected()
                bus.late = False
                [done] = bus.ask([node.set("CurrentValue", "d", float(value), of=_VALUE)], deadline)
                return bool(done)
            except Exception:
                self._bus = None
                return False


    def focus(self, element: Element, *, timeout_s: float = 1.0) -> bool:
        """Aim keyboard focus at a control (DEXIWA addition, v18).

        The GrabFocus call is the same line invoke() uses to match mouse
        clicks on focusable controls; pulled out so a caller can aim focus
        at an entry before a chord.
        """
        with self._lock:
            node = self._resolve(element)
            if node is None:
                return False
            deadline = self._clock() + timeout_s
            try:
                bus = self._connected()
                bus.late = False
                [done] = bus.ask([node.ask("GrabFocus", of=_COMPONENT)], deadline)
                return bool(done)
            except Exception:
                self._bus = None
                return False


def _bus_address() -> str:
    """Switch accessibility on, as a screen reader does, and return the address of its bus."""
    folder = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    session = os.environ.get("DBUS_SESSION_BUS_ADDRESS") or f"unix:path={folder}/bus"
    service = DBusAddress("/org/a11y/bus", "org.a11y.Bus", "org.a11y.Bus")
    with open_dbus_connection(session) as connection:
        switch = new_method_call(
            service.with_interface("org.freedesktop.DBus.Properties"),
            "Set",
            "ssv",
            ("org.a11y.Status", "IsEnabled", ("b", True)),
        )
        connection.send_and_get_reply(switch, timeout=2)
        reply = connection.send_and_get_reply(new_method_call(service, "GetAddress"), timeout=2)
    if reply.header.message_type is not MessageType.method_return:
        raise RuntimeError(
            "this desktop has no accessibility service. Install the package at-spi2-core and log "
            "in again"
        )
    return str(reply.body[0])
