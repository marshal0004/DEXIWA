"""The element hands: AT-SPI says where a control IS, the actuator touches it.

TRANSPLANTED doctrine from RustamovAkrom/JARVIS core/screenact.py +
core/screenview.py (MIT), the element-not-coordinate law:

    A click lands on an ELEMENT, not on a coordinate a model made up.

A language model asked "where is the send button" answers with two numbers
guessed from a downscaled screenshot. When the guess is off by forty pixels
it does not fail — it clicks whatever is forty pixels away, reports success,
and there is no undo for a click. The accessibility tree already knows the
exact rectangle of every named control; this module reads that tree and
drives the EXISTING actuator ladder (portal RemoteDesktop -> ydotool ->
XTEST) to the center of the rectangle the OS reported. No model needed.

What it refuses to do, and why refusing is the feature (JARVIS, verbatim
doctrine):
  * a disabled control (clicking one does nothing, the agent then believes
    it did something),
  * a control that is not SHOWING on screen (it needs scrolling into view
    first; clicking where it "would be" hits whatever is actually there),
  * a control with no real area,
  * TYPING into a field the operating system marks as secret (AT-SPI
    STATE_PROTECTED / role "password text"). Not because a label said
    "password" — labels can lie — but because the platform itself flagged
    it. This one is unconditional: no parameter turns it off.

Every result is an observation, not an intention: ``ok`` means the input was
DELIVERED to the reported rectangle, not that the app did what you hoped.

Linux/GNOME specifics (trycua/cua reads the same org.a11y D-Bus tree in
libs/cua-driver/rust/crates/platform-linux/src/a11y.rs via zbus; we read it
through pyatspi / gi.Atspi). Nothing here needs root, a daemon, or a
compositor extension. Two binding conventions are supported through
per-call duck sniffing:
  * pyatspi (pyatspi2):  Registry.getDesktop(0), node.getRoleName(),
    node.getState().contains(pyatspi.STATE_SHOWING), camelCase;
  * gi.repository.Atspi: Atspi.get_desktop(0), node.get_role_name(),
    node.get_state_set().contains(Atspi.StateType.SHOWING), snake_case.
One of the two imports on any GNOME box with at-spi2-core + python3-gi
(Arch: both are pulled in by GNOME). If neither imports, available() is
False and the tools answer honestly — the vision lane stays the fallback.

Purity (dexiwa discipline): importing this module needs ONLY the stdlib;
the bindings are imported lazily inside _real_bus(). Every dependency is
injectable (bus=, actuator=, clock=) so the whole walk, the matching and
the refusals are pinned headlessly in tests/test_atspi_hands.py — the fake
bus speaks the pyatspi convention, exercising exactly the code path the
real binding takes.

Budgets (JARVIS screenview values, verbatim): an accessibility scan of a
browser can take many seconds, so every walk is bounded three ways —
clock, element count, tree depth — because any one of them alone has a
case that defeats it.
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

#: JARVIS core/screenview.py budgets (transplanted verbatim).
SCAN_BUDGET_S = 1.2   # wall clock for one tree walk
MAX_ELEMENTS = 900    # hard ceiling on what one view carries
MAX_DEPTH = 28        # a control worth clicking is never deeper
#: how many close candidates a failed find reports back to the brain.
MAX_HINTS = 6

# ---------------------------------------------------------------------------
# fold() — JARVIS core/appidentity.py, transplanted.
# "Café", "CAFE" and "cafe" all land on "cafe"; "Ünlü" matches "unlu".
# ---------------------------------------------------------------------------
_PUNCT = re.compile(r"[^0-9a-zA-Z]+")


def fold(text: str) -> str:
    """A name reduced to what two spellings of it have in common."""
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return _PUNCT.sub("", text).casefold()


# ---------------------------------------------------------------------------
# Role vocabulary — JARVIS _ATSPI_ROLES, transplanted. Fixed ENGLISH roles
# we define; each platform's role identifiers map onto them. The model sees
# these, whatever language the user's desktop displays in.
# ---------------------------------------------------------------------------
ROLE_BUTTON = "button"
ROLE_LINK = "link"
ROLE_EDIT = "edit"
ROLE_TEXT = "text"
ROLE_CHECKBOX = "checkbox"
ROLE_RADIO = "radio"
ROLE_COMBOBOX = "combobox"
ROLE_LIST = "list"
ROLE_LISTITEM = "listitem"
ROLE_MENU = "menu"
ROLE_MENUITEM = "menuitem"
ROLE_TAB = "tab"
ROLE_SLIDER = "slider"
ROLE_IMAGE = "image"
ROLE_TABLE = "table"
ROLE_ROW = "row"
ROLE_CELL = "cell"
ROLE_TREE = "tree"
ROLE_TREEITEM = "treeitem"
ROLE_TOOLBAR = "toolbar"
ROLE_GROUP = "group"
ROLE_SCROLLBAR = "scrollbar"
ROLE_PROGRESS = "progress"
ROLE_WINDOW = "window"
ROLE_DIALOG = "dialog"
ROLE_OTHER = "other"

ATSPI_ROLES = {
    "push button": ROLE_BUTTON,
    "toggle button": ROLE_BUTTON,
    "link": ROLE_LINK,
    "entry": ROLE_EDIT,
    "text": ROLE_EDIT,
    "password text": ROLE_EDIT,
    "label": ROLE_TEXT,
    "static": ROLE_TEXT,
    "heading": ROLE_TEXT,
    "check box": ROLE_CHECKBOX,
    "check menu item": ROLE_CHECKBOX,
    "radio button": ROLE_RADIO,
    "radio menu item": ROLE_RADIO,
    "combo box": ROLE_COMBOBOX,
    "list": ROLE_LIST,
    "list box": ROLE_LIST,
    "list item": ROLE_LISTITEM,
    "menu": ROLE_MENU,
    "menu bar": ROLE_MENU,
    "menu item": ROLE_MENUITEM,
    "page tab list": ROLE_LIST,
    "page tab": ROLE_TAB,
    "slider": ROLE_SLIDER,
    "spin button": ROLE_SLIDER,
    "image": ROLE_IMAGE,
    "icon": ROLE_IMAGE,
    "table": ROLE_TABLE,
    "table row": ROLE_ROW,
    "table cell": ROLE_CELL,
    "tree": ROLE_TREE,
    "tree table": ROLE_TREE,
    "tree item": ROLE_TREEITEM,
    "tool bar": ROLE_TOOLBAR,
    "panel": ROLE_GROUP,
    "filler": ROLE_GROUP,
    "scroll pane": ROLE_GROUP,
    "scroll bar": ROLE_SCROLLBAR,
    "progress bar": ROLE_PROGRESS,
    "frame": ROLE_WINDOW,
    "window": ROLE_WINDOW,
    "dialog": ROLE_DIALOG,
    "alert": ROLE_DIALOG,
}

#: Roles worth clicking (JARVIS INTERACTABLE, same membership).
INTERACTABLE = frozenset({
    ROLE_BUTTON, ROLE_LINK, ROLE_EDIT, ROLE_CHECKBOX, ROLE_RADIO,
    ROLE_COMBOBOX, ROLE_LISTITEM, ROLE_MENUITEM, ROLE_TAB, ROLE_SLIDER,
    ROLE_TREEITEM, ROLE_CELL, ROLE_ROW,
})


@dataclass
class Element:
    """One control, in logical desktop coordinates (JARVIS Element)."""

    id: int
    role: str
    name: str = ""
    value: str = ""
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0
    enabled: bool = True
    focused: bool = False
    showing: bool = True
    protected: bool = False
    depth: int = 0

    @property
    def center(self) -> tuple[int, int]:
        return self.left + self.width // 2, self.top + self.height // 2

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def label(self) -> str:
        """What this element would be called out loud (never a placeholder)."""
        return self.name or self.value

    def to_dict(self) -> dict:
        """Compact for the brain: empty fields dropped, never sent as ''."""
        d: dict[str, Any] = {"id": self.id, "role": self.role}
        if self.name:
            d["name"] = self.name
        if self.value:
            d["value"] = self.value[:80]
        if not self.enabled:
            d["disabled"] = True
        if not self.showing:
            d["hidden"] = True
        return d

    def describe(self) -> str:
        base = f"#{self.id} {self.role}"
        name = self.name or self.value
        if name:
            base += f" {str(name)[:60]!r}"
        if not self.enabled:
            base += " (disabled)"
        if not self.showing:
            base += " (not showing)"
        return base


@dataclass
class View:
    """The active window reduced to a bounded element list (JARVIS View)."""

    app: str = ""
    elements: list[Element] = field(default_factory=list)
    truncated: bool = False

    def to_lines(self, limit: int = 120) -> list[str]:
        """Compact serialization for the model: `#id role 'name'`."""
        lines = []
        for el in self.elements[:limit]:
            line = f"#{el.id} {el.role}"
            name = el.name or el.value
            if name:
                line += f" {str(name)[:60]!r}"
            if not el.enabled:
                line += " disabled"
            lines.append(line)
        rest = len(self.elements) - limit
        if rest > 0:
            lines.append(f"... ({rest} more; narrow with a name or role)")
        return lines


class Refused(RuntimeError):
    """The element hands refused the act, and why (the feature, not a bug)."""

    def __init__(self, reason: str, element: Optional[Element] = None):
        super().__init__(reason)
        self.reason = reason
        self.element = element


class NotFound(LookupError):
    def __init__(self, query: str, hints: list[str]):
        super().__init__(f"no element matches {query!r}")
        self.query = query
        self.hints = hints


# ---------------------------------------------------------------------------
# The duck-sniffing accessors. Work on BOTH bindings and on fakes that
# implement either convention; every call is wrapped, none may raise.
# ---------------------------------------------------------------------------

def _call(obj: Any, *names: str) -> Any:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                return None
    return None


def _role_name(node: Any) -> str:
    return str(_call(node, "get_role_name", "getRoleName") or "").strip().lower()


def _node_name(node: Any) -> str:
    return str(_call(node, "get_name", "getName") or "")


def _child_count(node: Any) -> int:
    v = _call(node, "get_child_count", "getChildCount")
    if v is None:
        try:
            v = getattr(node, "childCount", 0)
        except Exception:
            v = 0
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _child(node: Any, index: int) -> Any:
    for name in ("get_child_at_index", "getChildAtIndex"):
        fn = getattr(node, name, None)
        if callable(fn):
            try:
                return fn(index)
            except Exception:
                return None
    return None


def _state_set(node: Any) -> Any:
    return _call(node, "get_state_set", "getState")


def _state_contains(node: Any, *names: str) -> bool:
    """True when the state set contains any of the state names given.

    State constants differ per binding (pyatspi.STATE_SHOWING int vs
    Atspi.StateType.SHOWING enum), so membership is decided by calling
    contains() with every constant candidate OR by reading the set's state
    names — whichever works on the object we actually got.
    """
    ss = _state_set(node)
    if ss is None:
        return False
    for name in names:
        for module in _BINDING_MODULES:
            const = getattr(module, name, None)
            contains = getattr(ss, "contains", None)
            if const is not None and callable(contains):
                try:
                    if contains(const):
                        return True
                except Exception:
                    pass
    # fallback: read the states off the set and compare names
    states = _call(ss, "get_states", "getStates")
    if states:
        wanted = {n.lower().replace("_", "") for n in names}
        for state in states:
            text = str(state).lower().replace("_", "").replace(".", "")
            for w in wanted:
                if text.endswith(w):
                    return True
    return False


def _extents(node: Any) -> tuple[int, int, int, int]:
    """(x, y, w, h) in DESKTOP coordinates, from either binding's shape."""
    rect = None
    query_component = getattr(node, "queryComponent", None)
    get_extents = getattr(node, "get_extents", None)
    coords = _DESKTOP_COORDS()
    try:
        if callable(get_extents):
            rect = get_extents(coords)
        elif callable(query_component):
            comp = query_component()
            rect = comp.getExtents(coords) if comp is not None else None
    except Exception:
        rect = None
    if rect is None:
        return 0, 0, 0, 0

    def _attr(obj: Any, *names: str) -> int:
        for name in names:
            v = getattr(obj, name, None)
            if v is None:
                continue
            try:
                return int(v)
            except (TypeError, ValueError):
                continue
        return 0

    return (
        _attr(rect, "x"), _attr(rect, "y"),
        _attr(rect, "width"), _attr(rect, "height"),
    )


def _DESKTOP_COORDS() -> Any:
    for module in _BINDING_MODULES:
        const = getattr(module, "DESKTOP_COORDS", None)
        if const is not None:
            return const
        coord = getattr(module, "CoordType", None)
        desk = getattr(coord, "DESKTOP", None) if coord is not None else None
        if desk is not None:
            return desk
    return 0


def _value(node: Any) -> str:
    """The field's current text, best-effort across bindings."""
    query_text = getattr(node, "queryText", None)
    if callable(query_text):
        try:
            text = query_text()
            if text is not None and hasattr(text, "getText"):
                out = text.getText(0, -1)
                if isinstance(out, str):
                    return out
        except Exception:
            pass
    get_text = getattr(node, "get_text", None)
    if callable(get_text):
        try:
            out = get_text(0, -1)
            if isinstance(out, str):
                return out
        except Exception:
            pass
    return ""


#: binding modules resolved lazily by _real_bus(); [] on a headless box.
_BINDING_MODULES: list[Any] = []
_BINDING_TRIED = False


def drop_dead_atspi_env() -> bool:
    """v16 (live 2026-12-29, the user's Arch box): a login session can
    outlive the registry it named. GNOME exports AT_SPI_BUS_ADDRESS at
    login; when at-spi-bus-launcher restarts, the socket moves and every
    new client (our element lane, a freshly spawned GTK app) fails with
    ``AT-SPI: Unable to open bus connection ... No such file or
    directory`` and NEVER registers -- the a11y tree then shows no
    elements from the app we need. A dead address is dropped once so
    the C lib re-queries org.a11y.Bus over DBus (the live address).
    Returns True when the env was repaired."""
    addr = os.environ.get("AT_SPI_BUS_ADDRESS") or ""
    if not addr or "unix:path=" not in addr:
        return False
    path = addr.split("unix:path=", 1)[1].split(",", 1)[0]
    if path and not os.path.exists(path):
        os.environ.pop("AT_SPI_BUS_ADDRESS", None)
        return True
    return False


def _try_bindings() -> list[Any]:
    """Import pyatspi and/or gi.Atspi once; [] when neither is present."""
    global _BINDING_TRIED, _BINDING_MODULES
    if _BINDING_TRIED:
        return _BINDING_MODULES
    _BINDING_TRIED = True
    modules: list[Any] = []
    try:  # pyatspi (pyatspi2) — the classic binding
        import pyatspi  # type: ignore

        modules.append(pyatspi)
    except Exception:
        pass
    try:  # gi Atspi — ships with at-spi2-core + python3-gi (GNOME default)
        import gi  # type: ignore

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi  # type: ignore

        modules.append(Atspi)
    except Exception:
        pass
    _BINDING_MODULES = modules
    return modules


def binding_available() -> bool:
    """True when pyatspi or gi.Atspi imports in THIS python process.

    v13 registration gate (the v12.4 UI-TARS island law applied to the
    element hands): the tools are registered ONLY when the binding is
    importable by the python that runs dexiwa. The live failure this kills
    (2026-12-28): dexiwa ran under pyenv 3.11.9 while python-gobject was
    installed for the SYSTEM python (3.13) — `gi` is a C extension, ABI-
    incompatible across versions, so the import failed there while
    succeeding for /usr/bin/python3. The dead read_elements/click_element/
    type_into_element tools still sat in the brain's schema (tools=29),
    their descriptions told the 2B model to PREFER them, and the "click the
    search box" turn walked straight into
    `FAIL: element_hands_unavailable: ... pacman -S python3-gi` — advice
    for a human, useless to the model mid-turn. Gating registration means
    a box without the binding never offers the dead tools at all.
    """
    return bool(_try_bindings())


_STATE_ENABLED = ("STATE_ENABLED",)
_STATE_SENSITIVE = ("STATE_SENSITIVE",)
_STATE_FOCUSED = ("STATE_FOCUSED",)
_STATE_ACTIVE = ("STATE_ACTIVE",)
_STATE_SHOWING = ("STATE_SHOWING",)
_STATE_PROTECTED = ("STATE_PROTECTED",)


class _Bus:
    """The real accessibility bus: whichever binding imported."""

    def __init__(self, binding: Any) -> None:
        self._binding = binding

    def desktop(self) -> Any:
        fn = getattr(self._binding, "get_desktop", None) or getattr(
            self._binding, "getDesktop", None
        )
        if callable(fn):
            try:
                return fn(0)
            except Exception:
                return None
        return None

    def binding_name(self) -> str:
        return getattr(self._binding, "__name__", str(self._binding))


def _real_bus() -> Optional[_Bus]:
    drop_dead_atspi_env()   # v16: a stale socket address masquerades as "no bus"
    modules = _try_bindings()
    if not modules:
        return None
    bus = _Bus(modules[0])
    if bus.desktop() is None:
        return None
    return bus


# ---------------------------------------------------------------------------
# The hands.
# ---------------------------------------------------------------------------

class AtspiHands:
    """Element-not-coordinate actuation through the shared actuator ladder."""

    def __init__(self, actuator: Any, bus: Any = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._actuator = actuator
        self._bus = bus  # None: resolve the real bus lazily on first look()
        self._clock = clock
        self._view: Optional[View] = None

    # ---------- availability ----------

    @staticmethod
    def available() -> bool:
        """True when a binding imports AND the desktop answers."""
        return _real_bus() is not None

    # ---------- perception (JARVIS screenview.look) ----------

    def look(self) -> View:
        """Walk the ACTIVE window's tree, bounded by clock/count/depth."""
        bus = self._resolve_bus()
        if bus is None:
            raise Refused(
                "atspi_unavailable: no accessibility binding (pyatspi / gi "
                "Atspi). Install at-spi2-core + python3-gi and enable "
                "accessibility: gsettings set org.gnome.desktop.interface "
                "toolkit-accessibility true, then restart the app."
            )
        desktop = bus.desktop()
        root, app_name = self._active_window(desktop)
        deadline = self._clock() + SCAN_BUDGET_S
        elements: list[Element] = []
        truncated = False
        if root is not None:
            self._walk(root, elements, deadline, self._clock)
            truncated = len(elements) >= MAX_ELEMENTS
        if not elements:
            raise Refused(
                "the active window exposes no elements (some apps publish "
                "their tree only after a restart with accessibility on)"
            )
        self._view = View(app=app_name, elements=elements, truncated=truncated)
        return self._view

    def _resolve_bus(self):
        if self._bus is not None:
            return self._bus
        bus = _real_bus()
        self._bus = bus
        return bus

    def _active_window(self, desktop: Any) -> tuple[Any, str]:
        """(root-to-walk, app name): the ACTIVE window if any, else the
        first app's first window, else the first app itself."""
        apps = []
        for i in range(_child_count(desktop)):
            child = _child(desktop, i)
            if child is not None:
                apps.append(child)
        fallback = None
        for app in apps:
            app_name = _node_name(app) or _role_name(app)
            for j in range(_child_count(app)):
                win = _child(app, j)
                if win is None:
                    continue
                if _state_contains(win, *_STATE_ACTIVE):
                    return win, app_name
                if fallback is None:
                    fallback = win
            if fallback is None:
                fallback = app  # an app can BE the tree (single window)
        if fallback is None:
            return None, ""
        return fallback, _node_name(fallback) or _role_name(fallback)

    def _walk(self, node: Any, out: list[Element], deadline: float,
              clock: Callable[[], float], depth: int = 0) -> None:
        if node is None or depth > MAX_DEPTH:
            return
        if len(out) >= MAX_ELEMENTS or clock() > deadline:
            return
        role_raw = _role_name(node)
        role = ATSPI_ROLES.get(role_raw, ROLE_OTHER)
        name = _node_name(node)
        # windows/dialogs usually carry no label — keep them only when
        # named, to save the element budget for clickable things.
        if role not in (ROLE_WINDOW, ROLE_DIALOG, ROLE_MENU) or name:
            left, top, width, height = _extents(node)
            if width > 0 and height > 0:
                out.append(Element(
                    id=len(out), role=role, name=name, value=_value(node),
                    left=left, top=top, width=width, height=height,
                    enabled=_state_contains(node, *_STATE_ENABLED)
                    or _state_contains(node, *_STATE_SENSITIVE),
                    focused=_state_contains(node, *_STATE_FOCUSED),
                    showing=_state_contains(node, *_STATE_SHOWING),
                    protected=_state_contains(node, *_STATE_PROTECTED)
                    or role_raw == "password text",
                    depth=depth,
                ))
        for i in range(_child_count(node)):
            if len(out) >= MAX_ELEMENTS or clock() > deadline:
                return
            self._walk(_child(node, i), out, deadline, clock, depth + 1)

    # ---------- matching (JARVIS screenact find, fold-based) ----------

    def find(self, query: str, role: str = "", nth: int = 1) -> Element:
        """The nth (1-based) element matching query by folded label
        (exact > prefix > substring) and optional folded role filter."""
        view = self._view if self._view is not None else self.look()
        q = fold(query)
        role_f = fold(role or "")
        exact: list[Element] = []
        prefix: list[Element] = []
        inside: list[Element] = []
        for el in view.elements:
            if role_f and fold(el.role) != role_f \
                    and not self._role_alias(role_f, el.role):
                continue
            label = fold(el.label)
            if not label:
                continue
            if label == q:
                exact.append(el)
            elif label.startswith(q):
                prefix.append(el)
            elif q in label:
                inside.append(el)
        ordered = exact + prefix + inside
        if not ordered:
            hints = self._hints(view)
            raise NotFound(query, hints)
        if nth < 1:
            nth = 1
        if nth > len(ordered):
            raise NotFound(
                query,
                [el.describe() for el in ordered[:MAX_HINTS]]
                + [f"(only {len(ordered)} match)"],
            )
        return ordered[nth - 1]

    @staticmethod
    def _role_alias(asked: str, actual: str) -> bool:
        """`role='textbox'` finds an edit; people say textbox/search box."""
        alias = {
            "textbox": ROLE_EDIT, "text": ROLE_EDIT, "searchbox": ROLE_EDIT,
            "input": ROLE_EDIT, "field": ROLE_EDIT,
            "btn": ROLE_BUTTON, "link": ROLE_LINK, "checkbox": ROLE_CHECKBOX,
            "radio": ROLE_RADIO, "dropdown": ROLE_COMBOBOX,
            "select": ROLE_COMBOBOX, "menu": ROLE_MENUITEM,
            "tab": ROLE_TAB, "list": ROLE_LIST, "item": ROLE_LISTITEM,
        }
        return alias.get(asked) == actual

    @staticmethod
    def _hints(view: View) -> list[str]:
        interactable = [el for el in view.elements if el.role in INTERACTABLE]
        return [el.describe() for el in interactable[:MAX_HINTS]]

    # ---------- actuation (JARVIS screenact, refusals first) ----------

    def _check(self, el: Element, typing: bool) -> None:
        if not el.enabled:
            raise Refused("control_is_disabled (clicking it would do nothing)",
                          el)
        if not el.showing:
            raise Refused("control_not_showing (scroll it into view first)",
                          el)
        if el.area <= 0:
            raise Refused("control_has_no_area", el)
        if typing and el.protected:
            # The platform itself flagged the field as secret. Unconditional.
            raise Refused(
                "protected_field: the OS marks this field secret; typing "
                "into it is refused (JARVIS screenact law)", el)

    def click(self, name: str, role: str = "", nth: int = 1) -> dict:
        el = self.find(name, role=role, nth=nth)
        self._check(el, typing=False)
        cx, cy = el.center
        if self._actuator is None:
            raise Refused("no actuator (input backend unavailable)", el)
        self._actuator.click(cx, cy)
        return {"ok": True, "element": el.to_dict(), "x": cx, "y": cy,
                "via": getattr(getattr(self._actuator, "backend", None),
                               "name", "xtest")}

    def type_into(self, name: str, text: str, role: str = "",
                  nth: int = 1, submit: bool = False) -> dict:
        el = self.find(name, role=role, nth=nth)
        self._check(el, typing=True)
        if not str(text):
            raise Refused("nothing_to_type", el)
        cx, cy = el.center
        if self._actuator is None:
            raise Refused("no actuator (input backend unavailable)", el)
        self._actuator.click(cx, cy)   # focus the field first
        self._actuator.type_text(str(text))
        if submit:
            self._actuator.press_keys(["enter"])
        return {"ok": True, "element": el.to_dict(), "typed_chars": len(text),
                "x": cx, "y": cy,
                "via": getattr(getattr(self._actuator, "backend", None),
                               "name", "xtest")}


#: shared instance cache (probe result cached; a restart re-probes)
_SHARED: Optional[AtspiHands] = None
_SHARED_TRIED = False


def hands() -> Optional[AtspiHands]:
    """The process-wide element hands, or None when AT-SPI is unusable.

    Uses the SAME actuator singleton as the desktop tools (portal first,
    then ydotool, then XTEST) — one consent, one daemon, one ladder.
    """
    global _SHARED, _SHARED_TRIED
    if _SHARED_TRIED:
        return _SHARED
    _SHARED_TRIED = True
    try:
        from . import actuator as get_actuator

        _SHARED = AtspiHands(actuator=get_actuator())
        if not _SHARED.available():
            _SHARED = None
    except Exception:
        _SHARED = None
    return _SHARED
