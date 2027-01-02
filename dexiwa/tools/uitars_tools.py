"""The UI-TARS tools: the ONE brain-facing door of the VLA island, v27 the
hybrid hand.

v12.4 (2026-12-28). DeskDive's isolation law (src/models/motor/grounding/
mod.rs:413: "Native grounding tags describe one point. No action enters
the Brain tool protocol") applied to dexiwa: the brain (qwen3.5:2b) sees
exactly ONE tool -- uitars_click(target, button, count, near_cursor) --
and it only ever gets back

    {"ok": True, "clicked": [x, y], "target": ..., "via": "element"|"uitars"}

or a clean one-line error. No VLA internals (endpoints, prompts, parse
notes, image sizes) ever enter the tool protocol or the chat history.

v27 -- THE FINDER CASCADE (the 2027-01-03 root cause: "i told to click on
some video with name it play random one; play 4th one on a column it play
2nd"). localdive's cascade doctrine (agent/finder.py:265-296): "A control
is looked for by its exact name, then by the eyes" -- the a11y tree IS
the exact name; the VLA IS the eyes. The live log shows the brain sending
uitars_click('the 4th video in the right side column') and the VLA
clicking SOME video: a 2B VLA cannot count rows or read 9-px titles
(NOCA/browser-use/DeskDive all give the model a NUMBERED element list
instead; localdive resolves the ordinal geometrically). So the click
cascade INSIDE this one tool is now:

    1. ELEMENT lane: parse the target (targets.py: "4th", "right
       column", "name as X"), resolve it against the ACTIVE window's
       AT-SPI list (element_finder.py: token/fuzzy name match, region/row
       geometry, row-major ordinal -- localdive finder.py:423-441), then
       click through the EXISTING AtspiHands.click (DoAction first,
       coordinates after). Deterministic, no model, no pixels.
    2. VLA lane (the eyes): the v26 UI-TARS-2B grounding, unchanged --
       full prompt, evidence, coordinate cascade, glide.

The brain's tool schema does not change (the island law holds); only the
result gains "via": "element" when lane 1 hit. A tree-less active window
(< 6 labeled elements -- Firefox started before the a11y flip) skips the
lane for 30 s at a time and answers through the VLA as before.

Registration is gated by the llama-server health probe
(platform.uitars.uitars_available): a down/unstarted server means the
tool is NOT registered at all -- zero schema tokens for the brain,
zero error surface for every other lane (the island law).
"""

from __future__ import annotations

from ..platform.uitars import UITarsError, UITarsHand, uitars_available
from .registry import ToolContext

CLICK_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {
            "type": "string",
            "minLength": 2,
            "maxLength": 120,
            "description": "What to click, in words ('the YouTube search "
            "box', 'the 4th video in the right column', 'the video named "
            "Maan Panu', 'the refresh button').",
        },
        "button": {"type": "string", "enum": ["left", "right"]},
        "count": {"type": "integer", "minimum": 1, "maximum": 3},
        "near_cursor": {
            "type": "boolean",
            "description": "True for follow-up clicks on things next to "
            "where the pointer already is ('the button right next to it') "
            "-- the VLA then looks at a small region around the cursor, "
            "which is faster and more accurate.",
        },
    },
    "required": ["target"],
    "additionalProperties": False,
}


def _make_uitars_click(hand: UITarsHand, cfg=None):
    from ..platform import selfmask

    # v27 knobs: the element lane is on unless config says otherwise.
    element_lane_on = bool(getattr(cfg, "element_lane", True))
    # a tree-less ACTIVE window parks the lane for 30 s (the walk is not
    # free; a tree-less window cannot answer, and the next ask is likely
    # the same window until focus changes).
    park_until: list[float] = [0.0]

    def _element_lane_click(target: str, count: int) -> dict | None:
        """Lane 1: deterministic AT-SPI resolution; None = not ours.

        Never raises; every failure falls back to the VLA lane.
        """
        import time as _time

        if not element_lane_on:
            return None
        if _time.monotonic() < park_until[0]:
            return None
        try:
            from ..platform import atspi as atspi_mod
            from ..platform import element_finder

            if not atspi_mod.binding_available():
                return None  # no pyatspi/gi in THIS python (the v13 law)
            h = atspi_mod.hands()
            if h is None:
                return None  # bus dead right now
            view = h.look()
            elements = list(getattr(view, "elements", []) or [])
            if len(elements) < 6:
                # tree-less: apps started BEFORE the a11y flip publish
                # nothing (the preflight message: restart them once).
                park_until[0] = _time.monotonic() + 30.0
                return None
            el, how = element_finder.resolve(target, elements)
            if el is None:
                return None
            # nth among SAME-LABEL same-role elements so the existing
            # AtspiHands.click finds exactly THIS element
            try:
                label = str(getattr(el, "label", None)
                            or getattr(el, "name", "") or "")
                same = [e for e in elements
                        if str(getattr(e, "label", None)
                               or getattr(e, "name", "") or "") == label
                        and str(getattr(e, "role", "")) ==
                        str(getattr(el, "role", ""))]
                nth = same.index(el) + 1 if el in same else 1
            except Exception:
                nth = 1
            res = h.click(label, role=str(getattr(el, "role", "") or ""),
                          nth=nth)
            if isinstance(res, dict) and res.get("ok"):
                try:
                    cx, cy = el.center
                    res["clicked"] = [int(cx), int(cy)]
                except Exception:
                    pass
                res["target"] = target
                res["how"] = how
                # the island contract: the tool's lane word is "element";
                # the underlying click lane (a11y-action / xtest) rides
                # alongside so the ledger and the user can see both
                inner = str(res.pop("via", "") or "")
                res["via"] = "element"
                if inner and inner != "element":
                    res["element_lane"] = inner
            return res
        except Exception:
            return None  # any lane failure -> the VLA answers

    def uitars_click(ctx: ToolContext, args: dict) -> dict:
        target = str(args.get("target", "") or "").strip()
        if not target:
            return {"ok": False, "error": "invalid_args: empty target"}
        button = str(args.get("button", "left") or "left").lower()
        if button not in {"left", "right"}:
            return {"ok": False, "error": f"invalid_args: unknown button {button}"}
        count = int(args.get("count", 1) or 1)
        if count < 1 or count > 3:
            return {"ok": False, "error": "invalid_args: count must be 1..3"}
        near_cursor = bool(args.get("near_cursor", False))
        alive = (getattr(ctx, "state", None) or {}).get("alive")
        # T3: follow-up clicks crop around the cursor (the Dexter trick)
        roi = hand.cursor() if near_cursor else None
        # v25 SELF-MASK (the 2027-01-02 root cause): the cat + island are
        # hidden for the whole ask-look-click, so (a) the VLA cannot ground
        # onto DEXIWA's own face and (b) the churn reading describes the
        # REAL desktop. jiwa hides its own always-on-top bar for the same
        # class of interference (app/main.js share()).
        # v25 FRESH (freefall "Screen stream, change-gated" + jiwa
        # "Recheck after each change of window, page or focus"): the frame
        # is captured only after the screen has been STILL.
        with selfmask.hidden():
            # v26 RECHECK (jiwa "Recheck after each change of window, page
            # or focus"): one probe frame before, one after the settle.
            from ..platform import recheck as _recheck

            before = None
            if _recheck.enabled():
                before = _recheck.probe_frame()
            try:
                fresh = _fresh_for_grounding()
            except Exception:
                fresh = {}

            # -- v27 lane 1: the deterministic element resolution --
            el_res = _element_lane_click(target, count)
            if el_res is not None and el_res.get("ok"):
                out = el_res
                out.update(fresh)
                try:
                    from ..platform.settle import settle_after_action

                    out.update(settle_after_action())
                except Exception:
                    out.update({"settle": "off"})
                if not _recheck.enabled():
                    out.update({"recheck": "off"})
                elif before is not None:
                    out.update(_recheck.recheck_fields(
                        before, _recheck.probe_frame()))
                else:
                    out.update({"recheck": "unknown"})
                return out  # the island contract: clean fields only

            # -- v27 lane 2: the eyes (the v26 VLA path, unchanged) --
            try:
                point = hand.locate(target, roi_center=roi)
            except UITarsError as exc:
                return {"ok": False, "error": f"uitars: {exc}"}
            if not point.found:
                return {"ok": False, "error": f"not_found: {point.note or target}"}
            try:
                hand.click(point.x, point.y, button=button, count=count,
                           check=alive)
            except UITarsError as exc:
                return {"ok": False, "error": f"uitars: {exc}"}
            # the island contract: only clean coordinates leave the island
            out = {"ok": True, "clicked": [point.x, point.y], "target": target,
                   "via": "uitars"}
            out.update(fresh)
            # v14: the post-action settle loop (cua user_activity port) — the
            # clicked thing (menu, page, dialog) animates in after the click.
            try:
                from ..platform.settle import settle_after_action

                out.update(settle_after_action())
            except Exception:
                out.update({"settle": "off"})
            # v26: the effect verdict + the ask's evidence path
            if not _recheck.enabled():
                out.update({"recheck": "off"})
            elif before is not None:
                out.update(_recheck.recheck_fields(
                    before, _recheck.probe_frame()))
            else:
                out.update({"recheck": "unknown"})
            if getattr(hand, "last_evidence", None):
                out["evidence"] = hand.last_evidence
        return out

    return uitars_click


def _fresh_for_grounding() -> dict:
    try:
        from ..platform.settle import fresh_for_grounding
        return fresh_for_grounding()
    except Exception:
        return {}


def register_uitars_tools(registry, cfg) -> None:
    """Register uitars_click -- but ONLY when the llama-server answers.

    cfg: the Config (or any object with uitars_* fields). Empty
    uitars_url = the island stays completely unregistered (zero cost).
    """
    url = str(getattr(cfg, "uitars_url", "") or "").strip()
    if not url:
        return
    if not uitars_available(url):
        print(
            f"[tools] UI-TARS island OFF — llama-server not answering at "
            f"{url}; uitars_click stays unregistered (start llama-server "
            "before dexiwa to enable the pixel-accurate hand; every other "
            "tool is unaffected)"
        )
        return
    hand = UITarsHand(
        url,
        model=str(getattr(cfg, "uitars_model", "ui-tars-2b") or "ui-tars-2b"),
        width=int(getattr(cfg, "uitars_width", 1344) or 1344),
        height=int(getattr(cfg, "uitars_height", 756) or 756),
        roi_px=int(getattr(cfg, "uitars_roi_px", 952) or 952),
        max_tokens=int(getattr(cfg, "uitars_max_tokens", 48) or 48),
        timeout=float(getattr(cfg, "uitars_timeout_s", 20.0) or 20.0),
        # v12.4.1: mirror the llama-server flags --image-min/max-tokens;
        # the no-resize window is derived from these (see platform/uitars)
        min_image_tokens=int(getattr(cfg, "uitars_min_image_tokens", 1024) or 1024),
        max_image_tokens=int(getattr(cfg, "uitars_max_image_tokens", 1536) or 1536),
        # v26: the evidence law -- every ask leaves its frame + raw reply
        evidence=bool(getattr(cfg, "uitars_evidence", True)),
        evidence_dir=str(getattr(cfg, "uitars_evidence_dir", "") or ""),
    )
    # v25: publish the live hand for look_and_click (tools/desktop.py) —
    # image ACTION routes to the VLA, never through the qwen planner.
    from ..platform import uitars as _uitars

    _uitars.SHARED_HAND = hand
    registry.register(
        "uitars_click",
        "Click a visible button/link/element by DESCRIPTION — two lanes "
        "in one tool: (1) the accessibility tree resolves NAMED or "
        "POSITIONAL targets exactly ('the video named Maan Panu', 'the 4th "
        "video in the right column', 'the searchbar') with no guessing; "
        "(2) the UI-TARS vision hand grounds anything you can SEE. Prefer "
        "this tool for ALL clicks. For controls you know BY NAME from "
        "read_elements, click_element also works.",
        CLICK_SCHEMA,
        _make_uitars_click(hand, cfg),
    )
