"""v19: the accessibility lifecycle glue — mimik #275's switch_on /
switch_back semantics, pinned hermetically (a fake session-bus connection
that speaks the exact jeepney calls the real switch makes; the marker file
is a tmp_path so the tests never touch a real desktop).

Why this exists (the live 2026-12-31 reports): the v18 lane's vendored
_bus_address() flips org.a11y.Status.IsEnabled=true and never restores it;
at-spi persists that flip in toolkit-accessibility, so every later Qt app
(the cat itself) loads its at-spi bridge and can BLOCK at startup in
AtSpiAdaptor::registerApplication (waitForFinished, qtbase source) against
a dead bus — "my cat is not appearing". mimik #245 measured the same class
of damage for Electron/Gecko memory; their #275 fix is the lifecycle
copied here.
"""

from jeepney import HeaderFields, new_error, new_method_return

from dexiwa.platform import atspi


class SessionBus:
    """The fake session bus: records every Get/Set on org.a11y.Status."""

    def __init__(self, enabled=False, screen_reader=False,
                 fail_get=False, fail_set=False):
        self.enabled = enabled
        self.screen_reader = screen_reader
        self.fail_get = fail_get
        self.fail_set = fail_set
        self.calls = []          # ("Get"/"Set", name, value)
        self.closed = 0

    def send_and_get_reply(self, message, timeout=0):
        member = message.header.fields[HeaderFields.member]
        if member == "Get":
            name = message.body[1]
            self.calls.append(("Get", name, None))
            if self.fail_get:
                return new_error(message, "org.freedesktop.DBus.Error.Failed", "no answer")
            value = self.screen_reader if name == "ScreenReaderEnabled" \
                else self.enabled
            return new_method_return(message, "v", (("b", value),))
        if member == "Set":
            _, name, value = message.body
            self.calls.append(("Set", name, value))
            if self.fail_set:
                return new_error(message, "org.freedesktop.DBus.Error.Failed", "no")
            if name == "IsEnabled":
                self.enabled = value[1]
            return new_method_return(message, None, ())
        raise AssertionError(f"unexpected call: {member}")

    def close(self):
        self.closed += 1


def _switch(bus, marker):
    return atspi.a11y_switch_on(marker=marker, connect=lambda: bus)


def _restore(bus, marker):
    return atspi.a11y_restore(marker=marker, connect=lambda: bus)


def test_switch_on_flips_only_an_off_desktop_and_records_the_marker(tmp_path):
    bus, marker = SessionBus(enabled=False), tmp_path / "a11y-on.marker"

    assert _switch(bus, marker) is True

    assert bus.calls == [("Get", "IsEnabled", None), ("Set", "IsEnabled", ("b", True))]
    assert bus.enabled is True            # the desktop saw the flip
    assert marker.exists()                # the crash record (mimik's marker)


def test_switch_on_never_touches_someone_elses_on_state(tmp_path):
    # a screen-reader user (or a lab box with a11y on): NOT ours to flip
    bus, marker = SessionBus(enabled=True), tmp_path / "a11y-on.marker"

    assert _switch(bus, marker) is False

    assert bus.calls == [("Get", "IsEnabled", None)]   # looked, never touched
    assert not marker.exists()                          # no debt recorded


def test_switch_on_leaves_an_unreadable_state_alone(tmp_path):
    bus, marker = SessionBus(fail_get=True), tmp_path / "a11y-on.marker"

    assert _switch(bus, marker) is False

    assert bus.calls == [("Get", "IsEnabled", None)]
    assert bus.enabled is False and not marker.exists()


def test_switch_on_is_idempotent_while_the_marker_stands(tmp_path):
    bus, marker = SessionBus(enabled=True), tmp_path / "a11y-on.marker"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("", encoding="utf-8")   # an earlier run flipped it

    assert _switch(bus, marker) is True        # already on by us

    assert bus.calls == []                     # no bus traffic at all


def test_restore_puts_the_flag_back_off_and_clears_the_marker(tmp_path):
    bus, marker = SessionBus(enabled=True), tmp_path / "a11y-on.marker"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("", encoding="utf-8")   # we flipped it earlier

    assert _restore(bus, marker) is True

    assert ("Set", "IsEnabled", ("b", False)) in bus.calls
    assert bus.enabled is False
    assert not marker.exists()                 # the debt is paid


def test_restore_keeps_the_bus_on_for_a_screen_reader(tmp_path):
    # mimik's guard: a screen reader that appeared meanwhile keeps the bus
    bus, marker = SessionBus(enabled=True, screen_reader=True), \
        tmp_path / "a11y-on.marker"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("", encoding="utf-8")

    assert _restore(bus, marker) is True

    sets = [call for call in bus.calls if call[0] == "Set"]
    assert sets == []                         # never turned it OFF
    assert not marker.exists()


def test_restore_without_our_marker_is_a_noop(tmp_path):
    # someone else's ON state: no marker, no bus call, no change
    bus, marker = SessionBus(enabled=True), tmp_path / "a11y-on.marker"

    assert _restore(bus, marker) is False

    assert bus.calls == []


def test_restore_keeps_the_marker_when_the_bus_cannot_be_reached(tmp_path):
    # the crashed-run retry path: the marker survives for the next start
    marker = tmp_path / "a11y-on.marker"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("", encoding="utf-8")

    assert atspi.a11y_restore(marker=marker, connect=lambda: None) is False

    assert marker.exists()                    # still owed; healed next start


def test_the_lane_read_failure_lands_in_the_note_not_a_silence():
    # localdive's own TreeSource.snapshot pattern (v19): the exception goes
    # INTO the note — the v18 `except Exception: pass` here is what let a
    # dead bus print "needs jeepney" while jeepney was importable.
    class Boom:
        def read(self, window, deadline):
            raise ValueError("no bus")

    lane = atspi.Lane(Boom(), object())

    assert lane.read() == []
    assert lane.note == "The controls of this window cannot be read: no bus"


def test_the_empty_lane_read_carries_the_source_note():
    class Empty:
        def read(self, window, deadline):
            return [], "This app does not show its controls to the accessibility service."

    lane = atspi.Lane(Empty(), object())

    assert lane.read() == []
    assert lane.note == ("This app does not show its controls to the "
                         "accessibility service.")


def test_hands_lane_note_names_the_real_reason(monkeypatch):
    # the honest skip the scene driver prints: hand.lane() records WHY it
    # returned None — the bus answer here dies inside the vendored read.
    from dexiwa.platform import localdive_atspi as ld

    def dead(*args):
        raise ImportError("no bus")

    monkeypatch.setattr(ld, "open_dbus_connection", dead)
    monkeypatch.setattr(ld, "_bus_address", dead)
    hands = atspi.AtspiHands(actuator=FakeActuator())

    assert hands.lane(pid=4242, title="x") is None

    assert "cannot be read" in hands.lane_note
    assert "no bus" in hands.lane_note


def test_hands_lane_note_names_a_missing_dependency(monkeypatch):
    monkeypatch.setattr(atspi, "_LANE_MODULE_TRIED", True)
    monkeypatch.setattr(atspi, "_LANE_MODULE", None)
    hands = atspi.AtspiHands(actuator=FakeActuator())

    assert hands.lane(pid=1, title="x") is None

    assert "jeepney" in hands.lane_note


class FakeActuator:      # the same fake the atspi-hands tests carry
    backend = type("B", (), {"name": "fake"})()
