"""The UI-TARS tools: the ONE brain-facing door of the VLA island.

v12.4 (2026-12-28). DeskDive's isolation law (src/models/motor/grounding/
mod.rs:413: "Native grounding tags describe one point. No action enters
the Brain tool protocol") applied to dexiwa: the brain (qwen3.5:2b)
sees exactly ONE tool -- uitars_click(target, button, count,
near_cursor) -- and it only ever gets back

    {"ok": True, "clicked": [x, y], "target": ..., "via": "uitars"}

or a clean one-line error. No VLA internals (endpoints, prompts, parse
notes, image sizes) ever enter the tool protocol or the chat history.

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
            "box', 'the refresh button').",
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


def _make_uitars_click(hand: UITarsHand):
    from ..platform import selfmask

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
        # onto DEXIWA's own face (both live "searchbar" answers landed in
        # the avatar's band) and (b) the churn reading below finally
        # describes the REAL desktop. jiwa hides its own always-on-top bar
        # for the same class of interference (app/main.js share()).
        # v25 FRESH (freefall "Screen stream, change-gated, timestamped" +
        # jiwa "Recheck after each change of window, page or focus"): the
        # frame is captured only after the screen has been STILL — never
        # mid-animation. Hidden while the cat animates itself every 40 ms,
        # this converges in ~0.8 s instead of burning the 8 s cua bound.
        with selfmask.hidden():
            # v26 RECHECK (jiwa "Recheck after each change of window, page
            # or focus" -- the deterministic half): one probe frame before
            # the ask, one after the settle; a no-change verdict is the
            # honest "zero result" signal the live 2027-01-02 log hid
            # behind ok:True. Capture INSIDE the mask so the cat reappearing
            # can never fake a "changed" verdict.
            from ..platform import recheck as _recheck

            before = None
            if _recheck.enabled():
                before = _recheck.probe_frame()
            try:
                fresh = _fresh_for_grounding()
            except Exception:
                fresh = {}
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
            # Still inside the self-mask: the churn it reads is the app's own
            # response, not our own animation. Never raises; the island
            # contract keeps its one-line surface.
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
        "Click a visible button/link/element by DESCRIPTION using the "
        "UI-TARS vision-action hand — it looks at the live screen and "
        "clicks the exact pixel (smooth human-like glide). The most "
        "precise click for elements you can SEE on a screenshot. For "
        "controls you know BY NAME prefer click_element; for coordinate "
        "guessing use nothing (this tool sees for you).",
        CLICK_SCHEMA,
        _make_uitars_click(hand),
    )
