"""The Dexter tools: model-facing front door of the Dexter-1-0.8B hands.

Plumbing (v9): the brain (qwen3.5:2b) calls dexter_click/dexter_act with
WHAT to do; the instruction goes to the v106 worker (DeskDive protocol,
platform/dexter.py); the returned pointer trajectory is applied through
the SAME portal backend the actuator uses (or the actuator's own backend
as fallback). Screenshots come from the portal stream when it is up, else
from the WaylandScreen/MSS capture layer.

Instruction grammar is DeskDive's motor/dexter/mod.rs instruction():
- "Click {target} with the {button} button {count} time(s)"
- "Move the pointer to {target}"
- "Drag {from} to {to}"
- "Scroll by {delta} at {target}"
- "Locate {target}"
so the VLA sees exactly the phrasings it was served in the reference.
"""

from __future__ import annotations

import time

from ..convo import get_convo
from ..tools.registry import ToolContext

#: default budget mirrors the Config fields (platform/dexter takes overrides)
_DEFAULT_URL = "ws://127.0.0.1:8765/ws"
_DEFAULT_MAX_SECONDS = 30.0
_DEFAULT_MAX_ACTIONS = 60


def _settings(ctx: ToolContext) -> dict:
    state = getattr(ctx, "state", None) or {}
    return {
        "url": str(state.get("dexter_url") or _DEFAULT_URL),
        "max_seconds": float(state.get("dexter_max_seconds") or _DEFAULT_MAX_SECONDS),
        "max_actions": int(state.get("dexter_max_actions") or _DEFAULT_MAX_ACTIONS),
        # v10: Bearer key for a remote/hosted Dexter server ("" = local)
        "key": str(state.get("dexter_key") or ""),
    }


def _frame_and_hands(ctx: ToolContext):
    """(frame_source, apply) wired to the portal when possible.

    Returns None (and the caller answers a clean error) when neither the
    portal backend nor an actuator backend exists — a headless box.
    """
    from .. import platform as _pf

    portal = None
    try:
        portal = _pf.portal_backend()
    except Exception:
        portal = None
    backend = None
    act = None
    if portal is not None:
        backend = portal
    else:
        try:
            act = _pf.actuator()
        except Exception:
            act = None
        if act is not None:
            backend = getattr(act, "backend", None)
    if backend is None:
        return None

    # ---- the frame source: portal stream first, capture layer fallback ----
    if portal is not None:

        def frame_source():
            w, h, bgra = portal.frame()
            bounds = portal.bounds or {}
            view = {
                "x": int(bounds.get("x", 0)),
                "y": int(bounds.get("y", 0)),
                "w": int(w),
                "h": int(h),
            }
            return w, h, bgra, view

    else:
        screen = None
        try:
            screen = _pf.screen()
        except Exception:
            screen = None
        if screen is None:
            return None

        def frame_source():
            shot = screen.capture()
            image = shot.image
            rgb = image.convert("RGB")
            view = {
                "x": int(shot.origin[0]),
                "y": int(shot.origin[1]),
                "w": int(image.width),
                "h": int(image.height),
            }
            return image.width, image.height, rgb.tobytes(), view

    # ---- the logical rect for normalized->desktop mapping ----
    def _logical_rect():
        if portal is not None and portal.bounds:
            b = portal.bounds
            return int(b.get("x", 0)), int(b.get("y", 0)), \
                int(b.get("width", 0) or 1), int(b.get("height", 0) or 1)
        # fallback path: the capture's own origin + size is the best guess
        w, h, _frame, view = frame_source()
        return view["x"], view["y"], w, h

    # ---- the action applier: edges only, through the input backend ----
    pressed = {"left": False, "right": False}

    def apply(state: dict, hz: float) -> None:
        ox, oy, lw, lh = _logical_rect()
        x = ox + float(state["x"]) * lw
        y = oy + float(state["y"]) * lh
        backend.move_to(int(round(x)), int(round(y)))
        for button in ("left", "right"):
            down = bool(state.get(button))
            if down and not pressed[button]:
                backend.mouse_down(button)
                pressed[button] = True
            elif not down and pressed[button]:
                backend.mouse_up(button)
                pressed[button] = False
        ticks = int(state.get("scroll", 0) or 0)
        if ticks:
            # Dexter's positive wheel = scroll DOWN; dexiwa's dy>0 = UP
            backend.scroll_by(0, -ticks)
        time.sleep(max(0.0, 1.0 / hz - 0.004))

    return frame_source, apply


def _run_drive(ctx: ToolContext, instruction: str,
               release_target: int | None = None,
               release_button: str = "left") -> dict:
    """One Dexter drive with the ctx's budget + liveness."""
    from ..platform.dexter import DexterError, DexterHands

    settings = _settings(ctx)
    wired = _frame_and_hands(ctx)
    if wired is None:
        return {
            "ok": False,
            "error": "no input backend: neither the GNOME portal nor an "
                     "actuator is available on this machine",
        }
    frame_source, apply = wired
    alive = (getattr(ctx, "state", None) or {}).get("alive")
    hands = DexterHands(
        settings["url"],
        max_seconds=settings["max_seconds"],
        max_actions=settings["max_actions"],
        key=settings.get("key") or "",
    )
    try:
        result = hands.drive(instruction, frame_source, apply,
                             should_stop=alive,
                             release_target=release_target,
                             release_button=release_button)
        if result.get("ok"):
            get_convo().think(
                f"dexter: {result.get('status')} after "
                f"{result.get('actions')} bursts "
                f"({result.get('inference_ms', 0):.0f}ms last inference)"
            )
        return result
    except DexterError as exc:
        return {
            "ok": False,
            "error": f"dexter: {exc}",
        }


def dexter_click(ctx: ToolContext, args: dict) -> dict:
    """DeskDive's click instruction grammar, verbatim."""
    target = str(args.get("target", "")).strip()
    if not target:
        return {"ok": False, "error": "invalid_args: empty target"}
    button = str(args.get("button", "left") or "left").lower()
    count = int(args.get("count", 1) or 1)
    if count < 1 or count > 3:
        return {"ok": False, "error": "invalid_args: count must be 1..3"}
    if button not in {"left", "right", "middle"}:
        return {"ok": False, "error": f"invalid_args: unknown button {button}"}
    if button == "middle":
        return {
            "ok": False,
            "error": "dexter has no middle-button trajectory; use left/right",
        }
    text = f"Click {target} with the {button} button {count} time(s)"
    result = _run_drive(ctx, text,
                        release_target=count, release_button=button)
    result.setdefault("instruction", text)
    return result


def dexter_act(ctx: ToolContext, args: dict) -> dict:
    """Free-form Dexter instruction ("Move the pointer to the address bar",
    "Drag the file to the trash", "Scroll by 5 at the bottom of the page")."""
    instruction = str(args.get("instruction", "")).strip()
    if not instruction:
        return {"ok": False, "error": "invalid_args: empty instruction"}
    return _run_drive(ctx, instruction)


CLICK_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {
            "type": "string",
            "minLength": 2,
            "maxLength": 120,
            "description": "What to click, in words ('the YouTube search box').",
        },
        "button": {"type": "string", "enum": ["left", "right"]},
        "count": {"type": "integer", "minimum": 1, "maximum": 3},
    },
    "required": ["target"],
    "additionalProperties": False,
}

ACT_SCHEMA = {
    "type": "object",
    "properties": {
        "instruction": {
            "type": "string",
            "minLength": 4,
            "maxLength": 200,
            "description": "One Dexter instruction: 'Move the pointer to X', "
            "'Drag A to B', 'Scroll by N at X', 'Locate X'.",
        },
    },
    "required": ["instruction"],
    "additionalProperties": False,
}


def register_dexter_tools(registry, dexter_url: str = _DEFAULT_URL) -> None:
    """Register the Dexter tools. Always registered when a URL is given:
    when the worker is down the tools answer a clear error and the brain
    falls back to look_and_click — no silent capability lying."""
    if not dexter_url:
        return
    registry.register(
        "dexter_click",
        "Click something on screen by DESCRIPTION using the Dexter "
        "vision-action model — it looks at the live screen and steers the "
        "pointer to the right pixel. Prefer this over click(x, y) whenever "
        "you do not have exact coordinates.",
        CLICK_SCHEMA,
        dexter_click,
    )
    registry.register(
        "dexter_act",
        "Run one Dexter pointer instruction on the live screen: "
        "'Move the pointer to ...', 'Drag ... to ...', 'Scroll by N at ...', "
        "'Locate ...'. Use for precise hover/drag/scroll by description.",
        ACT_SCHEMA,
        dexter_act,
    )
