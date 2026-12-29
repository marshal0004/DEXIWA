"""The two users of the ported cua user_activity loop (v14, gap A).

POST-ACTION SETTLE — the reason this module exists. The four-gap list:
"no post-action settle loop — port cua's user_activity.decide (3s
input-idle, 150ms re-probe, 8s bound) or multi-step clicks race window
animations". After a verb tool acts, the desktop is still churning: the
menu animating in, the app window mapping, the popup sliding. The next
step's click lands where the pixel was BEFORE the animation. The settle
loop reads the shared monitor's churn (GNOME only sends a frame when
something changed) through the exact ported `wait_until_idle`, with cua's
shipped Policy: 3 s quiet, a 150 ms re-read right before reporting,
bounded at 8 s. It never fails the action — the action already happened;
a desktop still churning at the bound is reported honestly
(settle="busy") so the brain knows the state is not quiet yet.

PRE-ACTION GUARD — cua's own use, exposed for background flashes: wait
until the PERSON is idle (opensky's reading already excludes the events
we post), bounded, and return the retryable user_busy refusal when the
person kept using the desktop. Not wired into the foreground verb tools
(the user's own voice command IS the user's hand), but available and
unit-tested for the island's future background actions.

Kill switch: DEXIWA_SETTLE=off disables both (the settle field says
"off"). Everything here never raises: a probe that cannot read (no
portal, X11, headless, helper dead) reads Activity.IDLE, and the loop
then reports idle — the same honest-degradation the rest of the platform
layer practices.
"""

from __future__ import annotations

import os

from .user_activity import Activity, Idle, Policy, busy_refusal, wait_until_idle

#: The env that turns the settle machinery off (latency kill switch).
ENV = "DEXIWA_SETTLE"


def settle_enabled(env: dict | None = None) -> bool:
    value = (env if env is not None else os.environ).get(ENV, "")
    return str(value).strip().lower() not in {"off", "0", "no", "false"}


def _portal_live():
    """The shared portal backend, but ONLY once sharing has started.

    Starting the helper lazily here could pop the one-time consent dialog
    from inside a settle probe — never acceptable. The settle loop runs
    after an action that already went through the same backend; if
    sharing never started (subprocess fallback paths), there is no churn
    reading, so the probe reads idle.
    """
    try:
        from .portal_input import portal

        backend = portal()
        if backend is None or backend.bounds is None:
            return None
        return backend
    except Exception:
        return None


def person_probe() -> Activity:
    """The person's input state, our own events excluded (opensky)."""
    backend = _portal_live()
    if backend is None:
        return Activity.IDLE
    try:
        return backend.activity()
    except Exception:
        return Activity.IDLE


def churn_probe() -> Activity:
    """The shared monitor's churn: time since the screen last changed."""
    backend = _portal_live()
    if backend is None:
        return Activity.IDLE
    try:
        return backend.screen_activity()
    except Exception:
        return Activity.IDLE


def settle_after_action(doing: str = "the action",
                        policy: Policy | None = None) -> dict:
    """Run after a verb tool's action succeeded. Never raises.

    Returns fields for the tool result: {"settle": "idle"|"busy"|"off",
    "settle_ms": int}. "busy" is NOT a refusal — the action already
    happened; it is the honest report that the desktop was still
    changing when the bound ended (a playing video does this forever),
    so the brain treats the state as not-yet-quiet.
    """
    if not settle_enabled():
        return {"settle": "off"}
    used = policy if policy is not None else Policy.DEFAULT
    outcome = wait_until_idle(used, churn_probe)
    waited_ms = int(round(outcome.waited * 1000))
    if isinstance(outcome, Idle):
        return {"settle": "idle", "settle_ms": waited_ms}
    return {
        "settle": "busy",
        "settle_ms": waited_ms,
        "note": (
            "the desktop kept changing for the whole "
            f"{int(used.bound * 1000)} ms bound (animation, video, or a "
            "person using it); the state may not be quiet yet"
        ),
    }


def await_user_idle(doing: str, policy: Policy | None = None) -> dict | None:
    """cua's original use: defer until the person is idle before acting.

    Returns None when it is safe to act now; otherwise the retryable
    user_busy refusal dict (busy_refusal, the exact port) for the caller
    to surface. Run BEFORE a background action that flashes a window.
    """
    if not settle_enabled():
        return None
    used = policy if policy is not None else Policy.DEFAULT
    outcome = wait_until_idle(used, person_probe)
    if isinstance(outcome, Idle):
        return None
    return busy_refusal(doing, outcome.waited, used)
