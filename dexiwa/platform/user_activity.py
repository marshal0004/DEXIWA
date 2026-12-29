"""Defer an action that would flash a window until the user is idle.

PORTED FROM trycua/cua
libs/cua-driver/rust/crates/cua-driver-core/src/user_activity.rs
(MIT, (c) 2026 Cua AI, Inc.) — the exact module, translated to Python:
the same thresholds, the same decision, the same bounded wait, the same
result, and the same tests (ported to tests/test_user_activity.py).

The Rust docstring, verbatim in substance:

Some background actions cannot avoid showing the target's window above
the user's for a frame or two. That is acceptable only when it cannot
interrupt the user. So the action first waits, for a short bounded time,
until the user has stopped using the mouse and keyboard, reads the input
state once more right before acting, and goes ahead then. It is never
refused for that: if the user is still busy when the bound ends, the call
returns the retryable `user_busy` result and sends nothing, and the agent
tries again.

This module holds the platform-neutral part: the thresholds, the
decision, the bounded wait and the result. The adapter only reads the
user's input state (Activity) from its OS. Events the driver itself posts
are not the user's; whether an adapter's reading excludes them is the
adapter's contract — DEXIWA's adapter is the vendored opensky Activity
(dexiwa/platform/gnome_portal.py): GNOME reports how long ago any input
arrived INCLUDING input we sent, and opensky marks "the person did it"
only when the newest input is later than our own. The screen-churn
reading ("screen", same helper) drives the POST-action settle loop in
dexiwa/platform/settle.py (v14 gap A): after a click the monitor keeps
producing frames while window animations run, and the next step races
them unless the tool waits for the screen to go quiet.

Usage (POST-action settle — the v14 wiring in tools/desktop.py):

    from dexiwa.platform.settle import settle_after_action
    out = {"ok": True, ...}
    out.update(settle_after_action("click"))   # settle: idle|busy|off

Usage (PRE-action guard — cua's original use, for background flashes):

    from dexiwa.platform.settle import await_user_idle
    refusal = await_user_idle("pressing [2] AXMenuButton \"Create\"")
    if refusal is not None:
        return refusal            # {"code": "user_busy", "effect": "refused",
                                  #  "retry": "Retry when the user is idle."}
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "IDLE_THRESHOLD", "POINTER_THRESHOLD", "SETTLE", "WAIT_BOUND", "POLL",
    "Activity", "Policy", "Step", "decide", "wait_until_idle",
    "busy_refusal", "Idle", "Busy",
]

#: How long the user must have been without a button, key, modifier or
#: scroll event before a flash may happen. Three seconds, not one: the repo's
#: own "the user may have just done this" window (USER_SWITCH_WINDOW_S, 1 s)
#: is enough to tell that a hand is on the keyboard, but a typist composing a
#: sentence pauses longer than a second between bursts, and a flash then lands
#: in the middle of the sentence. Three seconds is also the span chat apps use
#: to decide that someone has stopped typing (a convention, not something
#: measured here). The no-model gesture control keeps its user "mid-gesture"
#: for 3 s after the last key, and a single idle check at one second let the
#: press through while that user was still in the gesture.
IDLE_THRESHOLD = 3.0

#: How long the pointer must have been still. A pointer that has just moved
#: means a hand on the mouse, and typing or a click usually follows it; ordinary
#: pointer motion is not a gesture to wait out for seconds, so this is much
#: shorter than IDLE_THRESHOLD.
POINTER_THRESHOLD = 0.5

#: After the first idle reading, wait this long and read again right before the
#: press. A user who starts to type or reach for the mouse in that moment is
#: caught by the second reading instead of by the flash.
SETTLE = 0.15

#: How long a call waits for the user to go idle: a typing burst of a few
#: seconds plus IDLE_THRESHOLD fits, and it stays under the 12 s an input
#: call waits for the desktop lane (STALE_LANE_WAIT), so a call never
#: outlasts the budget of the call behind it. A user still busy after it is
#: told so and the agent retries.
WAIT_BOUND = 8.0

#: How often the wait re-reads the user's input state.
POLL = 0.05


#: What an adapter reads of the user's input.
@dataclass(frozen=True)
class Activity:
    #: A mouse button is physically down (a drag or a long press in progress).
    button_held: bool = False
    #: Seconds since the most recent real input event (button, key, modifier,
    #: scroll), or None when the OS reports none.
    since_last_input: float | None = None
    #: Seconds since the pointer last moved, or None when the OS reports none.
    since_pointer_motion: float | None = None


#: cua: `Activity::IDLE` — the reading of a machine that reports nothing
#: (headless, X11 without the portal, a test box): not busy.
Activity.IDLE = Activity(button_held=False, since_last_input=None,
                         since_pointer_motion=None)


#: The thresholds in force. Policy.DEFAULT is what ships; the type exists
#: so the wait can be exercised with short durations (cua's own test
#: doctrine — tests/test_user_activity.py::quick()).
@dataclass(frozen=True)
class Policy:
    idle_threshold: float = IDLE_THRESHOLD
    pointer_threshold: float = POINTER_THRESHOLD
    settle: float = SETTLE
    bound: float = WAIT_BOUND
    poll: float = POLL


#: What ships (cua Policy::DEFAULT).
Policy.DEFAULT = Policy()


#: What to do next, given one reading and how long the call has waited.
class Step(Enum):
    #: The user is idle: do the action now.
    PROCEED = "proceed"
    #: The user is busy and the bound has not passed: read again later.
    WAIT = "wait"
    #: The user is still busy at the end of the bound: return user_busy.
    GIVE_UP = "give_up"


#: How a wait ended (cua's enum variants as two frozen dataclasses).
@dataclass(frozen=True)
class Idle:
    waited: float


@dataclass(frozen=True)
class Busy:
    waited: float


#: The whole decision, with no clock and no OS in it.
def decide(activity: Activity, waited: float, policy: Policy) -> Step:
    busy = (
        activity.button_held
        or (
            activity.since_last_input is not None
            and activity.since_last_input < policy.idle_threshold
        )
        or (
            activity.since_pointer_motion is not None
            and activity.since_pointer_motion < policy.pointer_threshold
        )
    )
    if not busy:
        return Step.PROCEED
    return Step.GIVE_UP if waited >= policy.bound else Step.WAIT


#: Read the user's input until it is idle or the bound passes. Blocking.
#: `probe` reads the OS; it is called at least twice on the way to Idle:
#: once to find the user idle and once more Policy.settle later, right
#: before the caller acts, so a user who starts in between is seen.
def wait_until_idle(policy: Policy, probe: Callable[[], Activity]):
    started = time.monotonic()
    while True:
        waited = time.monotonic() - started
        step = decide(probe(), waited, policy)
        if step is Step.GIVE_UP:
            return Busy(waited)
        if step is Step.WAIT:
            time.sleep(policy.poll)
            continue
        # PROCEED
        time.sleep(policy.settle)
        waited = time.monotonic() - started
        step = decide(probe(), waited, policy)
        if step is Step.PROCEED:
            return Idle(waited)
        if step is Step.GIVE_UP:
            return Busy(waited)
        time.sleep(policy.poll)


#: The retryable refusal for a user who stayed busy. `doing` names the
#: action ("pressing [2] AXMenuButton \"Create\""). cua's Refusal fields:
#: code=user_busy, effect=refused, and the retry hint the tests assert on.
def busy_refusal(doing: str, waited: float, policy: Policy) -> dict:
    return {
        "ok": False,
        "code": "user_busy",
        "effect": "refused",
        "error": (
            f"the user kept using the mouse or keyboard for "
            f"{int(waited * 1000)} ms, so {doing} was put off "
            f"(idle={policy.idle_threshold}s pointer={policy.pointer_threshold}s "
            f"settle={policy.settle}s bound={policy.bound}s poll={policy.poll}s)"
        ),
        "retry": "Retry when the user is idle.",
    }
