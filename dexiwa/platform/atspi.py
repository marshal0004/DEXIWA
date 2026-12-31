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

import atexit
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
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
# v18: localdive's D-Bus element lane (dexiwa/platform/localdive_atspi.py,
# vendored verbatim). It speaks org.a11y.atspi directly over D-Bus, so it
# reads values the way a screen reader does and CLICKS through the control's
# own Action interface (DoAction) instead of the reported rectangle — which
# on GNOME Wayland is window-relative anyway (GTK cannot know its window
# origin), the live 2026-12-30 6e root cause. Lazily imported; None when
# jeepney (its only dependency) is missing.
# ---------------------------------------------------------------------------

_LANE_MODULE: Any = None
_LANE_MODULE_TRIED = False


def _lane_module() -> Any:
    """The vendored localdive module, or None when jeepney is missing."""
    global _LANE_MODULE_TRIED, _LANE_MODULE
    if _LANE_MODULE_TRIED:
        return _LANE_MODULE
    _LANE_MODULE_TRIED = True
    try:
        from . import localdive_atspi as _ld

        _LANE_MODULE = _ld
    except Exception:
        _LANE_MODULE = None
    return _LANE_MODULE


# ---------------------------------------------------------------------------
# v19: the accessibility lifecycle (mimik #245/#275, copied semantics).
#
# The vendored lane's own _bus_address() flips org.a11y.Status.IsEnabled
# on, as a screen reader does (localdive is a short-lived CLI, where that
# is fine). at-spi PERSISTS that flip in the toolkit-accessibility key of
# org.gnome.desktop.interface, and a desktop where the cat left it on is
# a changed desktop (mimik #245, measured: +20% PSS on a Chromium browser
# with a listener, and every Qt app loads its at-spi bridge). For the cat
# itself that bridge is a startup hazard: Qt's AtSpiAdaptor::
# registerApplication() does a BLOCKING reply.waitForFinished() (Qt source,
# qtbase src/gui/accessible/linux/atspiadaptor.cpp: "TODO: make this
# async"), so a wedged or dead at-spi bus makes a PyQt app hang before its
# first window -- the live "my cat is not appearing" report, the same
# stack cua's driver hit (trycua/cua#4894: Qt applications hang at launch
# in QAtSpiDBusConnection::connectA11yBus).
#
# mimik's #275 lifecycle, verbatim in substance:
#   * switch_on:  flip ONLY when IsEnabled reads False, and write a marker
#     file (the crash record that we -- not a screen-reader user -- flipped
#     it); a state we did not flip is never touched;
#   * restore:   with our marker present, put IsEnabled back OFF unless a
#     screen reader appeared meanwhile (ScreenReaderEnabled), and clear the
#     marker; without the marker, do nothing at all;
#   * the marker survives a kill: the next dexiwa start heals the leftover
#     before Qt reads the state (cat.py run_gui / main.py main).
# The switch happens BEFORE the vendored read (run.py and the lane factory
# order it that way), so the vendored module's own unconditional flip never
# lands unrecorded.
# ---------------------------------------------------------------------------

#: the crash record: "dexiwa flipped accessibility on and owes a restore".
_A11Y_MARKER = Path(
    os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")) \
    / "dexiwa" / "a11y-on.marker"
#: True once atexit(a11y_restore) is registered (the production path only).
_A11Y_RESTORE_HOOKED = False


def _a11y_connect() -> Any:
    """A jeepney connection to the SESSION bus, or None (never raises)."""
    ld = _lane_module()
    if ld is None:
        return None
    folder = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    session = os.environ.get("DBUS_SESSION_BUS_ADDRESS") \
        or f"unix:path={folder}/bus"
    try:
        return ld.open_dbus_connection(session)
    except Exception:
        return None


def _a11y_status(bus: Any, name: str) -> Optional[bool]:
    """Get an org.a11y.Status property (mimik's status()); None when the
    answer cannot be read -- the caller then touches nothing."""
    ld = _lane_module()
    if bus is None or ld is None:
        return None
    props = ld.DBusAddress("/org/a11y/bus", "org.a11y.Bus").with_interface(
        "org.freedesktop.DBus.Properties")
    try:
        reply = bus.send_and_get_reply(
            ld.new_method_call(props, "Get", "ss",
                               ("org.a11y.Status", name)),
            timeout=2)
    except Exception:
        return None
    if reply.header.message_type is not ld.MessageType.method_return:
        return None
    variant = reply.body[0] if reply.body else None
    if isinstance(variant, tuple) and len(variant) == 2:
        return bool(variant[1])
    return None


def _a11y_set(bus: Any, on: bool) -> bool:
    """Set IsEnabled (the exact call the vendored _bus_address() makes)."""
    ld = _lane_module()
    if bus is None or ld is None:
        return False
    props = ld.DBusAddress("/org/a11y/bus", "org.a11y.Bus").with_interface(
        "org.freedesktop.DBus.Properties")
    try:
        reply = bus.send_and_get_reply(
            ld.new_method_call(props, "Set", "ssv",
                               ("org.a11y.Status", "IsEnabled",
                                ("b", bool(on)))),
            timeout=2)
    except Exception:
        return False
    return reply.header.message_type is ld.MessageType.method_return


def a11y_switch_on(marker: "Path | None" = None,
                   connect: "Callable[[], Any] | None" = None) -> bool:
    """Flip org.a11y.Status.IsEnabled on ONLY when it reads False (mimik
    #275 switch_on). Writes the marker file (the crash record) and registers
    the atexit restore once. Returns True when the desktop is accessibility-
    on BECAUSE OF US; a screen-reader user's True is never touched."""
    global _A11Y_RESTORE_HOOKED
    marker = Path(marker) if marker is not None else _A11Y_MARKER
    if marker.exists():
        return True                      # already on by an earlier dexiwa run
    bus = _a11y_connect() if connect is None else connect()
    if bus is None:
        return False
    try:
        if _a11y_status(bus, "IsEnabled") is not False:
            return False   # someone else's state (or unreadable): never touch
        if not _a11y_set(bus, True):
            return False
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("", encoding="utf-8")   # the crash record
        except OSError:
            pass
        if not _A11Y_RESTORE_HOOKED and connect is None:
            _A11Y_RESTORE_HOOKED = True
            atexit.register(a11y_restore)
        return True
    finally:
        closer = getattr(bus, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass


def a11y_restore(marker: "Path | None" = None,
                 connect: "Callable[[], Any] | None" = None) -> bool:
    """Put IsEnabled back OFF when OUR marker says we flipped it (mimik
    #275 switch_back): a screen reader that appeared meanwhile keeps the
    bus on; without our marker nothing is touched. Returns True when a
    leftover was healed."""
    marker = Path(marker) if marker is not None else _A11Y_MARKER
    if not marker.exists():
        return False          # we did not flip it -- nothing to restore
    bus = _a11y_connect() if connect is None else connect()
    if bus is None:
        return False          # the marker stays: the next start retries
    try:
        # a screen reader keeps the bus on (mimik's guard, verbatim)
        if _a11y_status(bus, "ScreenReaderEnabled") is not True:
            _a11y_set(bus, False)
        try:
            marker.unlink()
        except OSError:
            pass
        return True
    finally:
        closer = getattr(bus, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass


#: DEXIWA role words (the brain's vocabulary, ROLE_* above) onto the
#: localdive role names the vendored reader emits (a11y/types.py ROLES).
_LANE_ROLE_WORDS = {
    "edit": "textbox", "textbox": "textbox", "searchbox": "textbox",
    "input": "textbox", "field": "textbox",
    "checkbox": "checkbox", "check": "checkbox",
    "radio": "radio",
    "slider": "slider", "scrollbar": "slider", "scroll": "slider",
    "button": "button", "btn": "button",
    "text": "text", "label": "text",
    "combobox": "combobox", "dropdown": "combobox", "select": "combobox",
    "listitem": "listitem", "item": "listitem",
    "treeitem": "treeitem", "tab": "tab", "link": "link",
    "menuitem": "menuitem", "switch": "switch",
}


class Lane:
    """localdive's direct D-Bus element lane pinned to ONE window (v18).

    The production element lane the scene driver (tests/desktop/run.py) and
    the element tools prefer on GNOME Wayland: Action.DoAction clicks,
    EditableText typing, Value scrolling (a scrollbar is a Value control;
    CurrentValue is the adjustment) and Component.GrabFocus — no
    coordinates anywhere, so the unknowable Wayland window origin stops
    mattering. `find` speaks DEXIWA's role vocabulary; everything else is
    the vendored AtspiSource's own method, verbatim.
    """

    def __init__(self, source: Any, window: Any,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._source = source
        self._window = window
        self._clock = clock
        self._elements: list[Any] = []
        self._note = ""
        self._read_at = -1e9

    # ---------- reading (their read(); one pipelined pass) ----------

    def read(self, timeout_s: float = 1.5, force: bool = False) -> list[Any]:
        """The window's elements (localdive Element dataclasses), cached 0.3 s."""
        if not force and self._elements \
                and self._clock() - self._read_at < 0.3:
            return self._elements
        try:
            found, note = self._source.read(
                self._window, self._clock() + timeout_s)
            if found:
                self._elements, self._note = list(found), note
                self._read_at = self._clock()
            else:
                self._note = note or "no controls found"
        except Exception as exc:
            # v19: the reference's OWN pattern (TreeSource.snapshot): the
            # reason lands in the note, never in a swallowed silence -- the
            # v18 `except Exception: pass` here is what let a dead bus print
            # "needs jeepney" while jeepney was importable.
            self._note = f"The controls of this window cannot be read: {exc}"
        return self._elements

    @property
    def note(self) -> str:
        return self._note

    # ---------- matching (DEXIWA's fold vocabulary) ----------

    def find(self, query: str, role: str = "", nth: int = 1) -> Any:
        """The nth element matching the folded query/role (exact > prefix >
        substring), or — with an EMPTY query — the nth element of the role
        (the nameless scrollbar/entry case). None when not there."""
        self.read()
        q = fold(query or "")
        wanted = ""
        if role:
            key = fold(role)
            wanted = _LANE_ROLE_WORDS.get(key, key)
        exact: list[Any] = []
        prefix: list[Any] = []
        inside: list[Any] = []
        by_role: list[Any] = []
        for el in self._elements:
            if wanted and fold(getattr(el, "role", "")) != wanted:
                continue
            label = fold(str(getattr(el, "name", "") or ""))
            if not q:
                if label or wanted:
                    by_role.append(el)
                continue
            if not label:
                label = fold(str(getattr(el, "value", "") or ""))
            if not label:
                continue
            if label == q:
                exact.append(el)
            elif label.startswith(q):
                prefix.append(el)
            elif q in label:
                inside.append(el)
        if q:
            ordered = exact + prefix + inside
        else:
            ordered = by_role
        if not ordered:
            return None
        if nth < 1:
            nth = 1
        if nth > len(ordered):
            return None
        return ordered[nth - 1]

    # ---------- actuation (the vendored AtspiSource methods) ----------

    def invoke(self, element: Any) -> bool:
        """Click the control through Action.DoAction (their invoke)."""
        return bool(self._source.invoke(element))

    def set_text(self, element: Any, text: str) -> bool:
        """Type through EditableText (their set_text)."""
        return bool(self._source.set_text(element, text))

    def set_value(self, element: Any, value: float) -> bool:
        """Scroll a Value control (their set_value on the scrollbar)."""
        return bool(self._source.set_value(element, value))

    def focus(self, element: Any) -> bool:
        """Aim keyboard focus (Component.GrabFocus)."""
        return bool(self._source.focus(element))


class _BoxWindows:
    """The minimal window provider their read() needs: client_box()."""

    def __init__(self, window: Any) -> None:
        self.window = window

    def target(self) -> Any:
        return self.window

    def client_box(self, window: Any) -> tuple[int, int, int, int]:
        return window.box


def _default_lane_factory() -> Optional[Lane]:
    """The production lane factory hands() builds (v18): localdive's
    ACTIVE-window lane when jeepney imports, else None. Injectable so the
    unit tests pin the lane-first paths.

    v19: the ACTIVE window comes from the SAME gi walk the old lane uses
    (AtspiHands._active_window, live since v13) -- the v18 glue called
    ld.discover_active_window(), a function that NEVER EXISTED in the
    vendored module (AttributeError, swallowed: the app's lane was dead
    code and click_element silently always fell back to coordinates).
    The a11y switch happens FIRST, so the vendored read's own IsEnabled
    flip is always preceded by the marker that a11y_restore() needs
    (mimik #275 -- the order is the whole fix)."""
    if _lane_module() is None:
        return None
    try:
        a11y_switch_on()          # the marker BEFORE the vendored flip
        return AtspiHands(actuator=None).lane()
    except Exception:
        return None


class AtspiHands:
    """Element-not-coordinate actuation through the shared actuator ladder."""

    def __init__(self, actuator: Any, bus: Any = None,
                 clock: Callable[[], float] = time.monotonic,
                 lane_factory: Callable[[], Any] | None = None) -> None:
        self._actuator = actuator
        self._bus = bus  # None: resolve the real bus lazily on first look()
        self._clock = clock
        self._view: Optional[View] = None
        # v18: localdive's D-Bus lane (DoAction/SetText/SetValue/GrabFocus).
        # None in the unit tests (their fakes pin the old paths); the
        # production singleton passes _default_lane_factory.
        self._lane_factory = lane_factory
        self._lane: Optional[Lane] = None
        # v19: WHY the last lane() failed -- the honest skip the scene
        # driver prints instead of the v18 "needs jeepney" guess.
        self.lane_note = ""

    def lane(self, pid: int = 0, title: str = "",
             box: tuple[int, int, int, int] | None = None) -> Optional[Lane]:
        """localdive's D-Bus element lane for ONE window (v18).

        With pid/title the walk is PINNED to that app (their _roots matches
        apps by GetConnectionUnixProcessID — the wrong-window failure
        class is gone); without an anchor the ACTIVE window comes from the
        old lane's own gi walk (v19 — the v18 glue here called
        ld.discover_active_window(), which never existed in the vendored
        module). None when the lane is unavailable, and lane_note says
        WHY (v19: jeepney missing, bus silent, tree unpublished — the
        caller's skip then prints the reason instead of guessing).
        """
        self.lane_note = ""
        ld = _lane_module()
        if ld is None:
            self.lane_note = ("the vendored localdive lane module is "
                              "unavailable (pip install jeepney)")
            return None
        try:
            if pid or title:
                window = ld.Window(
                    id=0, title=title or "", pid=int(pid or 0),
                    box=box or (0, 0, 0, 0), focused=True)
            else:
                # v19: the REAL active-window discovery — the same gi walk
                # the old lane's look() uses (live since v13), feeding the
                # vendored walk its window (title + extents).
                bus = self._resolve_bus()
                node, _app = (self._active_window(bus.desktop())
                              if bus is not None else (None, ""))
                if node is None:
                    self.lane_note = ("no active window to pin the lane to "
                                      "(the AT-SPI binding sees none)")
                    return None
                window = ld.Window(
                    id=0, title=(_node_name(node) or ""),
                    pid=0, box=_extents(node), focused=True)
            lane = Lane(ld.AtspiSource(windows=_BoxWindows(window),
                                       clock=self._clock), window,
                        clock=self._clock)
            # honest construction: a lane that cannot read the window's
            # tree (bus silent, jeepney's bus address unreachable, the
            # app never published) is NO lane — the old lanes then carry
            # on (and the scene driver honestly skips on GNOME Wayland);
            # v19 records the REASON for that skip in lane_note.
            if lane.read():
                return lane
            self.lane_note = lane.note or "the window's tree is not published"
            return None
        except Exception as exc:
            self.lane_note = f"lane construction failed: {exc}"
            return None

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
        # v18: localdive's DoAction lane first — the Wayland-proof production
        # click (no coordinates, so the window-relative rectangle problem and
        # the focus-stealing pointer click disappear). The old coordinate
        # lane stays for the boxes the lane cannot serve.
        lane = self._lane_or_none()
        if lane is not None:
            el = lane.find(name, role=role, nth=nth)
            if el is not None:
                try:
                    if lane.invoke(el):
                        return {"ok": True,
                                "element": {"role": el.role, "name": el.name},
                                "via": "a11y-action",
                                "lane": "localdive-dbus"}
                except Exception:
                    pass  # the coordinate lane below
        el = self.find(name, role=role, nth=nth)
        self._check(el, typing=False)
        cx, cy = el.center
        if self._actuator is None:
            raise Refused("no actuator (input backend unavailable)", el)
        self._actuator.click(cx, cy)
        return {"ok": True, "element": el.to_dict(), "x": cx, "y": cy,
                "via": getattr(getattr(self._actuator, "backend", None),
                               "name", "xtest")}

    def _lane_or_none(self) -> Optional[Lane]:
        """The lazily-built ACTIVE-window lane, or None."""
        if self._lane_factory is None:
            return None
        if self._lane is None:
            try:
                self._lane = self._lane_factory()
            except Exception:
                self._lane = None
        return self._lane

    def type_into(self, name: str, text: str, role: str = "",
                  nth: int = 1, submit: bool = False) -> dict:
        # v18: localdive's EditableText lane first (SetTextContents — the
        # field's own interface, no coordinates); the old click+type lane
        # after it.
        lane = self._lane_or_none()
        if lane is not None:
            el = lane.find(name, role=role, nth=nth)
            if el is not None:
                try:
                    if str(text) and lane.set_text(el, str(text)):
                        if submit:
                            self._actuator.press_keys(["enter"])
                        return {"ok": True,
                                "element": {"role": el.role, "name": el.name},
                                "typed_chars": len(text),
                                "via": "a11y-editabletext",
                                "lane": "localdive-dbus"}
                except Exception:
                    pass  # the coordinate lane below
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

        _SHARED = AtspiHands(actuator=get_actuator(),
                             lane_factory=_default_lane_factory)
        if not _SHARED.available():
            _SHARED = None
    except Exception:
        _SHARED = None
    return _SHARED
