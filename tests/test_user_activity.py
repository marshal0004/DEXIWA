"""The cua user_activity port, tested exactly as cua tests it.

Every test below is a line-for-line port of the #[test] blocks in
trycua/cua libs/cua-driver/rust/crates/cua-driver-core/src/user_activity.rs
(MIT) — same names, same assertions, same doctrine — plus the DEXIWA
adapters: the probe mapping (opensky pointer reply -> Activity), the
post-action settle loop (settle_after_action), the pre-action guard
(await_user_idle), and the verb-tool wiring in tools/desktop.py.
"""

from __future__ import annotations

import time

from dexiwa.platform.user_activity import (
    Activity,
    Policy,
    Step,
    busy_refusal,
    decide,
    wait_until_idle,
)
from .test_tools_all import make_ctx  # the suite's own ToolContext fake

P = Policy.DEFAULT


def since(ms: float) -> Activity:
    return Activity(since_last_input=ms / 1000)


def pointer(ms: float) -> Activity:
    return Activity(since_pointer_motion=ms / 1000)


def held_button() -> Activity:
    return Activity(button_held=True)


def quick() -> Policy:
    return Policy(idle_threshold=0.02, pointer_threshold=0.01,
                  settle=0.015, bound=0.2, poll=0.005)


# ---- cua's tests, ported line for line ----

def test_a_held_button_is_busy_however_old_the_last_event_is():
    held = Activity(button_held=True, since_last_input=60.0,
                    since_pointer_motion=None)
    assert decide(held, 0.0, P) is Step.WAIT
    assert decide(held, P.bound, P) is Step.GIVE_UP


def test_input_younger_than_the_threshold_is_busy_and_older_is_idle():
    assert decide(since(2999), 0.0, P) is Step.WAIT
    assert decide(since(3000), 0.0, P) is Step.PROCEED
    assert decide(Activity.IDLE, 0.0, P) is Step.PROCEED


def test_a_pointer_that_just_moved_is_busy_for_a_shorter_time_than_a_key():
    assert decide(pointer(499), 0.0, P) is Step.WAIT
    assert decide(pointer(500), 0.0, P) is Step.PROCEED
    # Motion 1 s ago is not a reason to wait, though a key 1 s ago is.
    assert decide(pointer(1000), 0.0, P) is Step.PROCEED
    assert decide(since(1000), 0.0, P) is Step.WAIT


def test_the_bound_gives_up_only_while_the_user_is_busy():
    just_inside = P.bound - 0.001
    assert decide(since(0), just_inside, P) is Step.WAIT
    assert decide(since(0), P.bound, P) is Step.GIVE_UP
    # An idle user proceeds even after the bound: never refuse an idle user.
    assert decide(since(60_000), P.bound * 2, P) is Step.PROCEED


def test_the_shipped_thresholds_are_the_evidenced_ones():
    # Room for a burst of typing plus the idle threshold, inside the 12 s
    # an input call waits for the desktop lane.
    assert P.bound > P.idle_threshold + P.settle
    assert P.bound < 12.0


def test_an_idle_user_is_read_twice_around_the_settle_and_then_goes_ahead():
    reads = 0
    started = time.monotonic()

    def probe() -> Activity:
        nonlocal reads
        reads += 1
        return Activity.IDLE

    outcome = wait_until_idle(quick(), probe)
    assert reads == 2, "the second reading is right before the press"
    assert time.monotonic() - started >= quick().settle
    assert outcome.waited >= quick().settle  # Outcome::Idle


def test_a_user_who_starts_during_the_settle_is_caught_by_the_second_reading():
    reads = 0

    def probe() -> Activity:
        nonlocal reads
        reads += 1
        # Idle at first, typing by the second reading, idle again later.
        return held_button() if reads == 2 else Activity.IDLE

    outcome = wait_until_idle(quick(), probe)
    assert reads == 4, "idle, busy, idle, idle"
    assert outcome.waited >= 0  # Outcome::Idle


def test_the_wait_proceeds_once_the_user_goes_idle():
    reads = 0

    def probe() -> Activity:
        nonlocal reads
        reads += 1
        return held_button() if reads < 4 else Activity.IDLE

    outcome = wait_until_idle(quick(), probe)
    assert reads == 5, "three busy readings, then idle and its recheck"
    assert outcome.waited >= 0.03  # Outcome::Idle


def test_a_user_who_stays_busy_ends_the_wait_at_the_bound():
    outcome = wait_until_idle(quick(), held_button)
    assert 0.0 <= outcome.waited  # Outcome::Busy
    assert outcome.waited >= quick().bound
    assert outcome.waited < quick().bound + 0.15


def test_the_busy_result_is_the_distinct_retryable_code():
    result = busy_refusal("pressing it", 8.012, P)
    assert result["code"] == "user_busy"
    assert result["effect"] == "refused"
    assert "Retry when the user is idle" in result["retry"]


# ---- the DEXIWA adapters ----

def test_portal_backend_maps_the_pointer_reply_to_activity(monkeypatch):
    """opensky's pointer reply -> Activity: the person's input, ours excluded."""
    from dexiwa.platform import portal_input, user_activity

    backend = portal_input.PortalInputBackend.__new__(
        portal_input.PortalInputBackend)
    monkeypatch.setattr(
        backend, "_request",
        lambda op, values=None, timeout=None: {
            "x": 10, "y": 20, "active": False,
            "input": 0.7, "motion": 2.5, "screen": 0.1,
        } if op == "pointer" else {})
    person = backend.activity()
    assert person.since_last_input == 0.7
    assert person.since_pointer_motion == 2.5
    assert person.button_held is False
    churn = backend.screen_activity()
    assert churn.since_last_input == 0.1
    assert churn.since_pointer_motion is None
    # missing fields (a helper before v14) degrade to honest None readings
    monkeypatch.setattr(
        backend, "_request",
        lambda op, values=None, timeout=None: {"x": 0, "y": 0, "active": False}
        if op == "pointer" else {})
    person = backend.activity()
    assert person.since_last_input is None
    assert person.since_pointer_motion is None


def test_settle_after_action_reports_idle_busy_and_off(monkeypatch):
    from dexiwa.platform import settle

    monkeypatch.setenv("DEXIWA_SETTLE", "on")
    monkeypatch.setattr(settle, "churn_probe", lambda: Activity.IDLE)
    out = settle.settle_after_action("click", policy=quick())
    assert out["settle"] == "idle"
    assert out["settle_ms"] >= 15  # the settle re-read actually slept

    monkeypatch.setattr(settle, "churn_probe", held_button)
    out = settle.settle_after_action("click", policy=quick())
    assert out["settle"] == "busy"
    assert out["settle_ms"] >= 200  # waited the whole bound
    assert "kept changing" in out["note"]

    monkeypatch.setenv("DEXIWA_SETTLE", "off")
    assert settle.settle_after_action("click") == {"settle": "off"}
    assert settle.settle_enabled() is False


def test_await_user_idle_is_none_when_idle_and_refusal_when_busy(monkeypatch):
    from dexiwa.platform import settle

    monkeypatch.setenv("DEXIWA_SETTLE", "on")
    monkeypatch.setattr(settle, "person_probe", lambda: Activity.IDLE)
    assert settle.await_user_idle("pressing it", policy=quick()) is None

    monkeypatch.setattr(settle, "person_probe", held_button)
    refusal = settle.await_user_idle("pressing it", policy=quick())
    assert refusal is not None
    assert refusal["code"] == "user_busy"
    assert refusal["effect"] == "refused"
    assert "Retry when the user is idle" in refusal["retry"]


def test_probes_read_idle_without_a_live_portal(monkeypatch):
    """No live portal (headless/X11/test box): honest IDLE, never a raise."""
    from dexiwa.platform import settle

    monkeypatch.setattr(settle, "_portal_live", lambda: None)
    assert settle.person_probe() == Activity.IDLE
    assert settle.churn_probe() == Activity.IDLE


def test_verb_tools_report_the_settle(monkeypatch):
    """The v14 wiring: every verb tool's result carries the settle fields."""
    from dexiwa.tools import desktop

    class FakeAct:
        backend = type("B", (), {"name": "fake"})()

        def click(self, x, y, button="left", double=False):
            return None

    ctx = make_ctx()
    monkeypatch.setenv("DEXIWA_SETTLE", "on")
    monkeypatch.setattr(desktop, "_platform",
                        lambda: type("PF", (), {"actuator": staticmethod(lambda: FakeAct())})())
    from dexiwa.platform import settle

    monkeypatch.setattr(settle, "churn_probe", lambda: Activity.IDLE)
    out = desktop.click(ctx, {"x": 5, "y": 6})
    assert out["ok"] is True
    assert out["settle"] == "idle"
    # the injected probe reads idle, so wait_until_idle pays the DEFAULT
    # policy's settle sleep (150ms) and its re-read — cua's exact cadence.
    assert out["settle_ms"] >= 140


def test_verb_tools_skip_the_settle_when_disabled(monkeypatch):
    from dexiwa.tools import desktop

    class FakeAct:
        backend = type("B", (), {"name": "fake"})()

        def click(self, x, y, button="left", double=False):
            return None

    ctx = make_ctx()
    monkeypatch.setenv("DEXIWA_SETTLE", "off")
    monkeypatch.setattr(desktop, "_platform",
                        lambda: type("PF", (), {"actuator": staticmethod(lambda: FakeAct())})())
    out = desktop.click(ctx, {"x": 5, "y": 6})
    assert out["ok"] is True
    assert out["settle"] == "off"
