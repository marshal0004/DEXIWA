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

Contract (tests/test_atspi_hands.py + tests/test_tools_all.py):
- register_atspi_tools(registry) registers read_elements, click_element,
  type_into_element — on EVERY machine, headless included (honest errors
  beat tools that appear and disappear between test boxes).
- Each tool: {"ok": True, ...} on success; {"ok": False, "error": ...}
  otherwise — never raises. Refusals (disabled/hidden/protected fields)
  and not-found (with close candidates) are reported as errors with the
  reason, exactly the JARVIS screenact discipline: an honest failure,
  never a silent no-op.
- On machines without AT-SPI the error says how to enable it and names
  the fallback lane (vision click).
"""

from __future__ import annotations


def register_atspi_tools(registry) -> None:
    from ..platform import atspi as atspi_mod

    def _hands():
        return atspi_mod.hands()

    def _unavailable() -> dict:
        return {
            "ok": False,
            "error": "element_hands_unavailable: no accessibility binding. "
                     "Install at-spi2-core + python3-gi (Arch: pacman -S "
                     "at-spi2-core python3-gi) and enable "
                     "gsettings set org.gnome.desktop.interface "
                     "toolkit-accessibility true, then RESTART the app; "
                     "meanwhile use the vision lane (screenshot + look_and_click).",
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
