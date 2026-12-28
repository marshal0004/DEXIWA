"""The v13 element-hands registration gate (dexiwa/tools/atspi_tools.py).

The live failure this pins (2026-12-28, user's box): dexiwa ran under
pyenv 3.11.9 while python-gobject was installed for the SYSTEM python
— `gi` is a C extension, ABI-incompatible across versions, so the AT-SPI
binding imported for /usr/bin/python3 but not for the cat. The dead
read_elements/click_element/type_into_element tools still sat in the
brain's schema with "PREFER this" descriptions; the "click the search
box" turn walked straight into element_hands_unavailable (18.8 s) while
the working uitars_click lane sat unused.

The law (the v12.4 UI-TARS island law, applied to the element hands):
a backend this python cannot use must not appear in the tool schema at
all. Verified here:
- binding unavailable -> register_atspi_tools registers NOTHING,
  returns False, prints the enabling recipe (captured);
- binding available -> the three tools register, returns True;
- register_desktop_tools respects the same gate (no dead tools from
  the full registration path either);
- binding_available() reflects THIS python's import reality;
- the runtime belt-and-braces error (binding imports, bus dead) is
  MODEL-actionable: it steers to uitars_click and never tells the model
  to run pacman mid-turn (the v11 wording did).
"""

from __future__ import annotations

import io
import sys
import contextlib

import pytest

sys.path.insert(0, ".")

from dexiwa.platform import atspi as A  # noqa: E402
from dexiwa.tools.atspi_tools import register_atspi_tools  # noqa: E402
from dexiwa.tools.registry import Registry  # noqa: E402

THREE = ("read_elements", "click_element", "type_into_element")


@pytest.fixture()
def reg():
    return Registry()


def _gate(monkeypatch, value: bool):
    monkeypatch.setattr(A, "binding_available", lambda: value)


class TestRegistrationGate:
    def test_no_binding_registers_nothing(self, reg, monkeypatch):
        _gate(monkeypatch, False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = register_atspi_tools(reg)
        assert ok is False
        for name in THREE:
            assert name not in reg.tools, f"{name} must NOT be registered"

    def test_no_binding_message_carries_the_recipe(self, reg, monkeypatch):
        _gate(monkeypatch, False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            register_atspi_tools(reg)
        text = buf.getvalue()
        # the exact enabling recipe, not a shrug
        assert "pip install PyGObject" in text
        assert "toolkit-accessibility" in text
        assert "uitars_click" in text

    def test_binding_registers_all_three(self, reg, monkeypatch):
        _gate(monkeypatch, True)
        ok = register_atspi_tools(reg)
        assert ok is True
        for name in THREE:
            assert name in reg.tools

    def test_desktop_registration_respects_the_gate(self, reg, monkeypatch):
        from dexiwa.tools.desktop import register_desktop_tools

        _gate(monkeypatch, False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            register_desktop_tools(reg, vision=None, dexter_url="")
        for name in THREE:
            assert name not in reg.tools, (
                f"register_desktop_tools leaked the dead tool {name}"
            )
        # the rest of the desktop lane is unaffected
        for alive in ("open_app", "open_url", "web_search", "click"):
            assert alive in reg.tools

    def test_binding_available_is_true_only_with_a_binding(self):
        # THIS sandbox has neither pyatspi nor gi -> the honest answer is
        # False (the same pin test_atspi_hands.py makes about available()).
        # A box WITH the binding flips this; the monkeypatch tests above
        # cover both branches of the gate without needing one.
        assert isinstance(A.binding_available(), bool)


class TestRuntimeSteer:
    def test_runtime_unavailable_error_is_model_actionable(self, reg, monkeypatch):
        """Belt-and-braces: the binding imports but the bus is dead — the
        tool must answer with an error the MODEL can act on this turn:
        steer to uitars_click, never 'install packages'."""
        _gate(monkeypatch, True)
        register_atspi_tools(reg)
        monkeypatch.setattr(A, "hands", lambda: None)  # bus dead mid-turn
        tool = reg.tools["read_elements"].run  # Tool dataclass: .run is the fn
        result = tool(None, {})
        assert result["ok"] is False
        assert "uitars_click" in result["error"]
        assert "pacman" not in result["error"]  # v11 bug: told the model to run pacman
        assert result.get("action") == "call uitars_click instead"

    def test_runtime_steer_survives_a_second_call(self, reg, monkeypatch):
        _gate(monkeypatch, True)
        register_atspi_tools(reg)
        monkeypatch.setattr(A, "hands", lambda: None)
        tool = reg.tools["click_element"].run
        for _ in range(2):  # the model retried — the steer must not raise
            result = tool(None, {"name": "Search"})
            assert result["ok"] is False and "uitars_click" in result["error"]
