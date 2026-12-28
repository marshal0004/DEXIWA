"""The element tools: read/click/type UI controls BY NAME, not by coordinate.

Why these tools exist (v11): DEXIWA could already click coordinates — the
vision lane guesses them from a screenshot, and a guess off by forty pixels
clicks the wrong thing while reporting success. The OS accessibility tree
knows the exact rectangle of every named control. These tools read that
tree (platform/atspi.py) and drive the same actuator ladder every other
input tool uses. No model, no GPU, no guessing.

The brain-facing descriptions deliberately steer the model AWAY from the
coordinate tools: "prefer click_element over click" — the DeskDive
doctrine (LINUX.md "delivery_mode:foreground must never be auto-selected"
applied to clicks: a guess must never be auto-selected over a fact).

Contract (tests/test_element_gate.py + tests/test_atspi_hands.py):
- register_atspi_tools(registry) registers the three tools ONLY when
  atspi.binding_available() is True; otherwise it registers NOTHING,
  prints one [tools] line with the exact enabling recipe and returns
  False (the v12.4 UI-TARS island register/return discipline).
- Each tool: {"ok": True, ...} on success; {"ok": False, "error": ...}
  otherwise — never raises. Refusals (disabled/hidden/protected fields)
  and not-found (with close candidates) are reported as errors with the
  reason, exactly the JARVIS screenact discipline: an honest failure,
  never a silent no-op.
- Runtime unavailability (binding imports but the bus is dead mid-turn)
  answers with a MODEL-actionable error steering to uitars_click — never
  'install packages', which a model cannot do mid-turn.

v13 — THE ISLAND LAW (the 2026-12-28 live failure): registration is GATED
on platform.atspi.binding_available(), exactly like the v12.4 UI-TARS
island: a binding this python cannot import means the tools are NOT in
the schema at all. The live bug: dexiwa ran under pyenv 3.11.9 while
python-gobject was installed for the SYSTEM python — `gi` is a C
extension, ABI-incompatible across versions, so it imported for
/usr/bin/python3 but not for the cat, the dead tools still sat in the
schema with "PREFER this" descriptions, and the "click the search box"
turn burned 18.8 s walking into element_hands_unavailable while the
working uitars_click lane sat unused.
"""

from __future__ import annotations


def register_atspi_tools(registry) -> bool:
    from ..platform import atspi as atspi_mod

    if not atspi_mod.binding_available():
        # The island law (v13): a dead backend must not appear in the
        # schema. Registering unavailable element tools makes the 2B
        # brain PREFER them (their descriptions say so) and then fail.
        print(
            "[tools] element hands OFF — no AT-SPI binding in THIS python "
            "(pyatspi / gi.Atspi unimportable here); read_elements / "
            "click_element / type_into_element stay UNREGISTERED, the "
            "brain will use uitars_click for clicks. To enable: under "
            "pyenv/venv run `pip install PyGObject` (needs sudo pacman -S "
            "gobject-introspection glib2-devel), or run dexiwa with "
            "/usr/bin/python3; then `gsettings set "
            "org.gnome.desktop.interface toolkit-accessibility true` and "
            "RESTART the apps (Firefox publishes its tree on next launch)."
        )
        return False

    def _hands():
        return atspi_mod.hands()

    def _unavailable() -> dict:
        # Runtime path (binding imports, the bus is not answering — e.g.
        # toolkit-accessibility off). The error must be ACTIONABLE BY THE
        # MODEL: steer to the vision hand; never tell a 2B model to run
        # pacman mid-turn (the v11 wording did exactly that).
        return {
            "ok": False,
            "error": "element_hands_unavailable: the accessibility bus "
                     "is not answering in this session — do NOT retry this "
                     "tool this turn. Use uitars_click for clicking by "
                     "description, or click + type_text with real "
                     "coordinates.",
            "action": "call uitars_click instead",
        }

    def _guard(fn):
        def run(ctx, args):
            h = _hands()
            if h is None:
                return _unavailable()
            try:
                return fn(h, args)
            except atspi_mod.NotFound as e:
                hints = "; ".join(e.hints[:6]) if e.hints else "no labeled controls"
                return {"ok": False,
                        "error": f"no_element: {e.query!r} — closest: {hints}",
                        "action": "call read_elements, then retry with an exact name"}
            except atspi_mod.Refused as e:
                return {"ok": False, "error": f"refused: {e.reason}",
                        "element": (e.element.to_dict()
                                    if e.element is not None else None)}
            except Exception as e:  # never raise out of dispatch
                return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return run

    def read_elements(_h, args):
        view = _h.look()
        query = str(args.get("query") or "").strip()
        lines = view.to_lines()
        if query:
            # narrow by folded substring, keep the id order
            from ..platform.atspi import fold
            q = fold(query)
            lines = [ln for ln in lines if q in fold(ln)] or lines
        return {"ok": True, "app": view.app, "elements": lines[:120],
                "truncated": view.truncated,
                "how": "click_element(name) / type_into_element(name, text) with these ids"}

    registry.register(
        "read_elements",
        "Read the ACTIVE window's controls with their EXACT names and roles, "
        "from the OS accessibility tree (no screenshot, no coordinate "
        "guessing). Returns '#id role name' lines. ALWAYS call this before "
        "click_element or type_into_element. Optional 'query' filters by name.",
        {"type": "object", "properties": {
            "query": {"type": "string",
                      "description": "optional folded-substring filter, e.g. "
                                     "'search' or 'send'"},
        }, "additionalProperties": False},
        _guard(read_elements),
    )

    def click_element(_h, args):
        return _h.click(str(args["name"]),
                        role=str(args.get("role") or ""),
                        nth=int(args.get("nth") or 1))

    registry.register(
        "click_element",
        "Click a NAMED control (button/link/tab/item) in the active window by "
        "its exact accessibility name — the OS reports the rectangle, "
        "nothing is guessed. PREFER this over click(x, y): read_elements "
        "first, then use its exact name. 'role' narrows (button, edit, tab, "
        "link); 'nth' picks the 2nd/3rd same-named control.",
        {"type": "object",
         "required": ["name"],
         "properties": {
             "name": {"type": "string",
                      "description": "exact or leading part of the control's name, "
                                     "e.g. 'Search with Google' or just 'Search'"},
             "role": {"type": "string",
                      "description": "optional role filter: button, edit, "
                                     "link, tab, checkbox, item, menu"},
             "nth": {"type": "integer", "minimum": 1, "default": 1},
         }, "additionalProperties": False},
        _guard(click_element),
    )

    def type_into_element(_h, args):
        return _h.type_into(
            str(args["name"]), str(args["text"]),
            role=str(args.get("role") or ""),
            nth=int(args.get("nth") or 1),
            submit=bool(args.get("submit", False)))

    registry.register(
        "type_into_element",
        "Click a NAMED input field, then type text into it (exact rectangle "
        "from the OS accessibility tree). submit=true presses Enter after. "
        "PREFER this over click(x,y)+type_text. Refuses fields the OS marks "
        "secret (passwords) — that refusal is by design.",
        {"type": "object",
         "required": ["name", "text"],
         "properties": {
             "name": {"type": "string",
                      "description": "the field's exact name from read_elements, "
                                     "e.g. 'Search with Google' or 'Email'"},
             "text": {"type": "string", "description": "the text to type"},
             "role": {"type": "string",
                      "description": "optional role filter (edit, textbox, "
                                     "searchbox...)"},
             "nth": {"type": "integer", "minimum": 1, "default": 1},
             "submit": {"type": "boolean", "default": False,
                        "description": "press Enter after typing (search "
                                        "boxes, chat lines)"},
         }, "additionalProperties": False},
        _guard(type_into_element),
    )
    return True
