"""Contract tests for create_tray (Module 5): the tray must be optional.

Regression for the user's startup error on Wayland without a
StatusNotifierWatcher:
  QDBusTrayIcon encountered a D-Bus error:
  QDBusError("org.freedesktop.DBus.Error.ServiceUnknown", "The name is not activatable")

Fake Qt classes are injected, so these run headless with no PyQt6 installed.
"""

import pytest

from dexiwa.cat import create_tray


class FakeSignal:
    def __init__(self):
        self.targets = []

    def connect(self, fn):
        self.targets.append(fn)

    def fire(self):
        for fn in self.targets:
            fn()


class FakeAction:
    def __init__(self, text):
        self.text = text
        self.triggered = FakeSignal()


class FakeMenu:
    def __init__(self):
        self.actions = []

    def addAction(self, text):
        a = FakeAction(text)
        self.actions.append(a)
        return a


class FakeTray:
    available = True
    constructed = 0
    fail_in_ctor = False

    def __init__(self, icon):
        FakeTray.constructed += 1
        if FakeTray.fail_in_ctor:
            raise RuntimeError("boom from qt backend")
        self.icon = icon
        self.menu = None
        self.tooltip = None
        self.show_calls = 0

    @staticmethod
    def isSystemTrayAvailable():
        return FakeTray.available

    def setContextMenu(self, menu):
        self.menu = menu

    def setToolTip(self, tip):
        self.tooltip = tip

    def show(self):
        self.show_calls += 1


class FakeApp:
    def __init__(self):
        self.quit_calls = 0

    def quit(self):
        self.quit_calls += 1


class FakeWindow:
    def __init__(self):
        self.calls = []

    def show(self):
        self.calls.append("show")


@pytest.fixture(autouse=True)
def _reset_fake_tray():
    FakeTray.available = True
    FakeTray.constructed = 0
    FakeTray.fail_in_ctor = False


class TestCreateTray:
    def test_returns_tray_when_available(self):
        app, win = FakeApp(), FakeWindow()
        tray = create_tray(app, win, "ICON", FakeTray, FakeMenu)
        assert isinstance(tray, FakeTray)
        assert tray.icon == "ICON"
        assert tray.tooltip == "DEXIWA — local desktop cat"
        assert tray.show_calls == 1

    def test_quit_action_wired_to_app_quit(self):
        app, win = FakeApp(), FakeWindow()
        tray = create_tray(app, win, "ICON", FakeTray, FakeMenu)
        quit_actions = [a for a in tray.menu.actions if a.text == "Quit DEXIWA"]
        assert len(quit_actions) == 1
        quit_actions[0].triggered.fire()
        assert app.quit_calls == 1

    def test_returns_none_when_tray_unavailable_and_never_constructs(self):
        FakeTray.available = False
        app, win = FakeApp(), FakeWindow()
        tray = create_tray(app, win, "ICON", FakeTray, FakeMenu)
        assert tray is None
        assert FakeTray.constructed == 0

    def test_swallows_qt_exception(self):
        FakeTray.fail_in_ctor = True
        app, win = FakeApp(), FakeWindow()
        assert create_tray(app, win, "ICON", FakeTray, FakeMenu) is None

    def test_frame_window_untouched(self):
        app, win = FakeApp(), FakeWindow()
        create_tray(app, win, "ICON", FakeTray, FakeMenu)
        FakeTray.available = False
        create_tray(app, win, "ICON", FakeTray, FakeMenu)
        assert win.calls == []
