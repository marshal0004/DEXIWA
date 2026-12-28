"""v6 live fixes — Wayland eyes/hands, whisper decode caps, language pin,
echo guard. Every test pins a root cause from the 2026-12-25 live log:

1. mss on Wayland grabbed a BLACK frame -> the cat said "the screen is
   completely blank" -> vision blind -> could not search in Firefox.
   Pinned: is_blank() detects the black frame; WaylandScreen captures via
   grim/gnome-screenshot/spectacle with the Shot contract (origin (0,0),
   scale 1.0) so grounding clicks land; platform.screen() picks it on
   WAYLAND_DISPLAY sessions.
2. Typing into native Wayland apps vanished (XTEST reaches XWayland only)
   -> "opens firefox but stuck, can't do any search or type". Pinned:
   YdotoolBackend (uinput) chosen by make_actuator() on Wayland when the
   ydotoold socket is up; exact CLI contracts from the ydotool source.
3. whisper decode token-limit warnings + partial truncation. Pinned:
   _apply_decode_caps sets max_tokens_per_second/max_context_tokens on
   every stream before decode_stream.
4. Korean/Indonesian hallucinated replies: whisper language auto-detect on
   noise/echo. Pinned: "" language remaps to "en" in make_listener; the
   echo guard mutes the mic while the cat talks.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from PIL import Image

act_mod = importlib.import_module("dexiwa.platform.actuator")
screen_mod = importlib.import_module("dexiwa.platform.screen")
from dexiwa.platform.wayland_input import (
    EVDEV_CODES,
    YdotoolBackend,
    ydotool_available,
    ydotool_sockets,
)
from dexiwa.voice import stt


# ---- 1. the blank-frame detector ------------------------------------------


def test_is_blank_flags_a_black_frame():
    assert screen_mod.is_blank(Image.new("RGB", (400, 300), (0, 0, 0)))


def test_is_blank_flags_a_white_frame():
    assert screen_mod.is_blank(Image.new("RGB", (400, 300), (255, 255, 255)))


def test_is_blank_passes_a_real_desktop_like_picture():
    image = Image.new("RGB", (400, 300), (20, 20, 30))
    for x in range(0, 400, 40):
        for y in range(0, 300, 30):
            image.putpixel((x, y), (200, 240, 200))
    assert not screen_mod.is_blank(image)


def test_is_blank_passes_a_text_like_picture():
    image = Image.new("RGB", (320, 240), (250, 250, 250))
    for x in range(0, 320, 7):
        for y in range(0, 240, 7):
            image.putpixel((x, y), (10, 10, 10))
    assert not screen_mod.is_blank(image)


# ---- 2. WaylandScreen: compositor capture with the Shot contract -----------


class _FakeRunner:
    """Capture 'command' fake: tools mapped to a nonzero code fail; the
    others get a real PNG written."""

    def __init__(self, tool: str, image: Image.Image, code: int = 0, codes: dict | None = None):
        self.tool, self.image = tool, image
        self.codes = dict(codes or {})
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], timeout: float) -> tuple[int, str, str]:
        self.calls.append(list(argv))
        if (code := self.codes.get(argv[0], 0)) != 0:
            return code, "", f"{argv[0]} failed"
        self.image.save(argv[-1], "PNG")
        return 0, "", ""


def _desk_image() -> Image.Image:
    image = Image.new("RGB", (640, 400), (25, 25, 35))
    for x in range(0, 640, 50):
        for y in range(0, 400, 40):
            image.putpixel((x, y), (200, 220, 255))
    return image


def test_wayland_screen_uses_grim_and_keeps_the_shot_contract():
    runner = _FakeRunner("grim", _desk_image())
    which = lambda name: "/usr/bin/grim" if name == "grim" else None
    screen = screen_mod.WaylandScreen(runner=runner, which=which)
    shot = screen.capture()
    assert runner.calls[0][0] == "grim"
    assert shot.origin == (0, 0)
    assert shot.scale == 1.0
    assert shot.monitor == 1
    assert shot.image.size == (640, 400)


def test_wayland_screen_falls_to_the_next_tool_when_grim_fails():
    runner = _FakeRunner("grim", _desk_image(), codes={"grim": 1})
    which = lambda name: {
        "grim": "/usr/bin/grim", "gnome-screenshot": "/usr/bin/gnome-screenshot",
        "spectacle": None,
    }.get(name)
    screen = screen_mod.WaylandScreen(runner=runner, which=which)
    shot = screen.capture()
    tools = [call[0] for call in runner.calls]
    assert tools == ["grim", "gnome-screenshot"]  # grim failed, next won
    assert shot is not None and shot.origin == (0, 0)


def test_wayland_screen_raises_with_the_install_hint_when_nothing_works():
    runner = _FakeRunner("grim", _desk_image(), codes={"grim": 1, "gnome-screenshot": 1})
    which = lambda name: "/bin/grim" if name == "grim" else None
    screen = screen_mod.WaylandScreen(runner=runner, which=which, mss_fallback=lambda: None)
    with pytest.raises(RuntimeError, match="grim"):
        screen.capture()


def test_wayland_screen_skips_a_blank_mss_fallback():
    """The old bug: mss succeeds with a black frame on Wayland and wins."""
    runner = _FakeRunner("grim", _desk_image(), codes={"grim": 1})
    which = lambda name: "/bin/grim" if name == "grim" else None

    class _BlackMss:
        def capture(self):
            return screen_mod.Shot(
                image=Image.new("RGB", (640, 400), (0, 0, 0)),
                monitor=1, origin=(0, 0), scale=1.0,
            )

    screen = screen_mod.WaylandScreen(
        runner=runner, which=which, mss_fallback=lambda: _BlackMss()
    )
    with pytest.raises(RuntimeError, match="blank"):
        screen.capture()


def test_platform_screen_prefers_the_portal_on_wayland(monkeypatch):
    """v12.4.2 hermetic rewrite of the env-leaky v6 test. The old test
    monkeypatched WaylandScreen but left the REAL portal_supported() in
    place: on the 2026-12-28 GNOME live box portal_supported() is True,
    screen() built PortalScreen, and the isinstance(WaylandScreen) assert
    FAILED -- the same test passed headless only because portal_supported()
    was False there. The F1 law under test: on Wayland the PORTAL
    ScreenCast stream wins whenever the portal is supported."""
    monkeypatch.setattr(screen_mod.os, "environ", {"WAYLAND_DISPLAY": "wayland-0"})

    class _FakePortalScreen:
        def __init__(self, *args, **kwargs):
            pass

    def _must_not_build(*args, **kwargs):
        raise AssertionError("WaylandScreen must not be built when the portal is up")

    import dexiwa.platform as pf

    monkeypatch.setattr(pf, "PortalScreen", _FakePortalScreen)
    monkeypatch.setattr(pf, "portal_supported", lambda: True)
    monkeypatch.setattr(pf, "WaylandScreen", _must_not_build)
    monkeypatch.setattr(pf, "_SCREEN", pf._UNSET)
    got = pf.screen()
    assert isinstance(got, _FakePortalScreen)


def test_platform_screen_falls_back_to_wayland_tools_without_a_portal(monkeypatch):
    """The rest of the v6 law, kept hermetic: no portal -> the compositor
    tool cascade (WaylandScreen) with the mss fallback wired in."""
    monkeypatch.setattr(screen_mod.os, "environ", {"WAYLAND_DISPLAY": "wayland-0"})
    made = {}

    class _FakeWaylandScreen:
        def __init__(self, mss_fallback=None):
            made["fallback"] = mss_fallback

    import dexiwa.platform as pf

    monkeypatch.setattr(pf, "portal_supported", lambda: False)
    monkeypatch.setattr(pf, "WaylandScreen", _FakeWaylandScreen)
    monkeypatch.setattr(pf, "_SCREEN", pf._UNSET)
    got = pf.screen()
    assert isinstance(got, _FakeWaylandScreen)
    assert made["fallback"] is pf._new_mss_screen


def test_platform_screen_is_none_when_the_portal_dies_at_birth(monkeypatch):
    """A portal that raises during construction must not crash screen();
    eyes=None is the contract (callers fall back), never an exception."""
    monkeypatch.setattr(screen_mod.os, "environ", {"WAYLAND_DISPLAY": "wayland-0"})

    class _BrokenPortalScreen:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("portal exploded")

    import dexiwa.platform as pf

    monkeypatch.setattr(pf, "PortalScreen", _BrokenPortalScreen)
    monkeypatch.setattr(pf, "portal_supported", lambda: True)
    monkeypatch.setattr(pf, "_SCREEN", pf._UNSET)
    assert pf.screen() is None


def test_platform_screen_keeps_mss_on_x11(monkeypatch):
    import os as _os

    if not _os.environ.get("DISPLAY"):
        pytest.skip("no X server in this environment")
    monkeypatch.setattr(screen_mod.os, "environ", {"DISPLAY": ":0"})
    import dexiwa.platform as pf

    monkeypatch.setattr(pf, "_SCREEN", pf._UNSET)
    try:
        got = pf.screen()
        assert isinstance(got, screen_mod.MSSScreen)
    finally:
        monkeypatch.setattr(pf, "_SCREEN", pf._UNSET)


# ---- 3. YdotoolBackend: exact CLI contracts from the ydotool source ------


class _Recorder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> None:
        self.calls.append(list(argv))


def test_ydotool_backend_move_uses_absolute_mousemove():
    rec = _Recorder()
    backend = YdotoolBackend(runner=rec)
    backend.move_to(430, 8)
    assert rec.calls[-1] == ["ydotool", "mousemove", "-a", "-x", "430", "-y", "8"]
    assert backend.position() == (430, 8)


def test_ydotool_backend_button_down_up_and_scroll():
    rec = _Recorder()
    backend = YdotoolBackend(runner=rec)
    backend.mouse_down("left")
    assert rec.calls[-1] == ["ydotool", "click", "0x40"]
    backend.mouse_up("right")
    assert rec.calls[-1] == ["ydotool", "click", "0x81"]
    backend.mouse_down("middle")
    assert rec.calls[-1] == ["ydotool", "click", "0x42"]
    backend.scroll_by(0, -1)
    assert rec.calls[-1] == ["ydotool", "mousemove", "-w", "-x", "0", "-y", "-1"]
    backend.scroll_by(2, 0)
    assert rec.calls[-1] == ["ydotool", "mousemove", "-w", "-x", "2", "-y", "0"]


def test_ydotool_backend_key_events_use_evdev_codes():
    rec = _Recorder()
    backend = YdotoolBackend(runner=rec)
    backend.key_down("enter")
    assert rec.calls[-1] == ["ydotool", "key", "28:1"]
    backend.key_up("enter")
    assert rec.calls[-1] == ["ydotool", "key", "28:0"]
    backend.type_character("a")
    assert rec.calls[-1] == ["ydotool", "key", "30:1", "30:0"]
    backend.type_character("A")  # capital: shift + letter, per the key tool docs
    assert rec.calls[-1] == ["ydotool", "key", "42:1", "30:1", "30:0", "42:0"]


def test_ydotool_backend_type_string_is_one_invocation():
    rec = _Recorder()
    backend = YdotoolBackend(runner=rec)
    backend.type_string("youtube.com")
    assert rec.calls == [["ydotool", "type", "--", "youtube.com"]]
    backend.type_string("two\nlines")
    flat = [c for c in rec.calls if c[1:3] == ["type", "--"]]
    keys = [c for c in rec.calls if c[1] == "key"]
    assert flat[1] == ["ydotool", "type", "--", "two"]
    assert flat[2] == ["ydotool", "type", "--", "lines"]
    assert keys.count(["ydotool", "key", "28:1"]) == 1
    assert keys.count(["ydotool", "key", "28:0"]) == 1


def test_ydotool_key_map_covers_the_actuator_spelling_table():
    # the names actuator.py KEY_NAMES normalizes to, after _name()
    for name in ("ctrl", "alt", "shift", "win", "enter", "esc", "tab", "space",
                 "backspace", "delete", "insert", "page_up", "page_down", "up",
                 "down", "left", "right", "home", "caps_lock", "print_screen",
                 "f5", "f12", "menu"):
        assert name in EVDEV_CODES, name
    for ch in "qwertyuiopasdfghjklzxcvbnm0123456789-=[];',./`\\":
        assert ch in EVDEV_CODES, ch


def test_ydotool_available_requires_binary_wayland_and_socket():
    which = lambda name: "/usr/bin/ydotool" if name == "ydotool" else None
    exists = lambda path: path.endswith(".ydotool_socket")
    env = {"WAYLAND_DISPLAY": "wayland-0", "XDG_RUNTIME_DIR": "/run/user/1000"}
    assert ydotool_available(env, which, exists) is True
    env_x11 = {"DISPLAY": ":0"}
    assert ydotool_available(env_x11, which, exists) is False
    no_socket = lambda path: False
    assert ydotool_available(env, which, no_socket) is False
    assert ydotool_available(env, lambda n: None, exists) is False


def test_ydotool_sockets_follow_the_client_order():
    # v9: /run/ydotool-socket (ydotool >= 1.0 + the Arch ydotool.service
    # default) is checked FIRST after $YDOTOOL_SOCKET — it was missing, so
    # ydotool_available() went False on the live Arch box and every click
    # vanished into the XTEST fallback.
    env = {"YDOTOOL_SOCKET": "/custom/sock", "XDG_RUNTIME_DIR": "/run/user/1000"}
    assert ydotool_sockets(env) == [
        "/custom/sock", "/run/ydotool-socket",
        "/run/user/1000/.ydotool_socket", "/tmp/.ydotool_socket",
    ]
    assert ydotool_sockets({})[0] == "/run/ydotool-socket"


def test_make_actuator_prefers_ydotool_on_wayland(monkeypatch):
    # v9 made the GNOME portal the TOP priority in make_actuator() (portal
    # -> ydotool -> XTEST, the reference-repo consensus). This v6 contract
    # pins the ydotool-vs-XTEST choice, so the portal must be isolated away
    # — on a GNOME Wayland box with python3-gi and a persisted consent
    # token (the live machine), _portal_backend() correctly returns the
    # portal backend and would otherwise win here (live 2026-12-27 failure).
    monkeypatch.setattr(act_mod, "_portal_backend", lambda: None)
    monkeypatch.setattr(act_mod.os, "environ", {"WAYLAND_DISPLAY": "wayland-0"})
    monkeypatch.setattr(
        act_mod, "_wayland_uinput_backend", lambda: YdotoolBackend(runner=_Recorder())
    )
    act = act_mod.make_actuator()
    assert isinstance(act.backend, YdotoolBackend)
    assert act.backend.name == "ydotool"
    monkeypatch.setattr(
        act_mod, "_wayland_uinput_backend", lambda: None
    )
    # x11 path: pynput may still be constructable in-process here
    act2 = act_mod.make_actuator()
    assert act2 is None or not isinstance(act2.backend, YdotoolBackend)


def test_make_actuator_prefers_portal_when_available(monkeypatch):
    """The v9 contract the live box actually exercises: the portal wins.

    On GNOME Wayland the portal RemoteDesktop path injects without
    hijacking the cursor, so portal -> ydotool -> XTEST is the deliberate
    order (dexiwa.platform.actuator.make_actuator docstring). Pinned here
    so the two eras never collide again: portal first when it can be
    built, ydotool first when it cannot (the test above).
    """

    class _FakePortal:
        name = "portal"

    monkeypatch.setattr(act_mod, "_portal_backend", lambda: _FakePortal())
    monkeypatch.setattr(
        act_mod, "_wayland_uinput_backend",
        lambda: YdotoolBackend(runner=_Recorder()),
    )
    act = act_mod.make_actuator()
    assert act is not None
    assert act.backend.name == "portal"


def test_actuator_type_text_uses_the_fast_path(monkeypatch):
    from dexiwa.platform.actuator import PynputActuator, StopFlag

    rec = _Recorder()
    backend = YdotoolBackend(runner=rec)
    act = PynputActuator(backend=backend, stop=StopFlag())
    act.type_text("open firefox and search for youtube.com")
    assert rec.calls == [
        ["ydotool", "type", "--", "open firefox and search for youtube.com"],
    ]


def test_actuator_click_through_the_ydotool_backend(monkeypatch):
    """click() must route move + button down + button up through the backend
    (nothing stays pressed — the localdive _holding contract)."""
    from dexiwa.platform.actuator import PynputActuator, StopFlag

    rec = _Recorder()
    backend = YdotoolBackend(runner=rec)
    act = PynputActuator(backend=backend, stop=StopFlag(), cursor_speed=0.0)
    act.click(100, 200)
    assert ["ydotool", "mousemove", "-a", "-x", "100", "-y", "200"] in rec.calls
    assert ["ydotool", "click", "0x40"] in rec.calls  # left down
    assert ["ydotool", "click", "0x80"] in rec.calls  # left up


# ---- 4. whisper decode caps ----------------------------------------------


class _FakeStream:
    def __init__(self):
        self.options: dict[str, str] = {}
        self.result = type("R", (), {"text": ""})()

    def set_option(self, key: str, value: str) -> None:
        self.options[key] = value

    def accept_waveform(self, rate: int, samples: np.ndarray) -> None:
        pass


def test_stt_sets_decode_caps_on_every_stream():
    stream = _FakeStream()
    stt._apply_decode_caps(stream)
    assert stream.options["max_tokens_per_second"] == str(stt.MAX_TOKENS_PER_SECOND)
    assert stream.options["max_context_tokens"] == str(stt.MAX_CONTEXT_TOKENS)
    assert stt.MAX_TOKENS_PER_SECOND >= 10  # above the 6/s default that truncated


def test_stt_decode_caps_are_absent_safely_on_old_sherpa():
    stream = object()  # no set_option at all
    stt._apply_decode_caps(stream)  # must not raise


class _FakeRecognizer:
    def __init__(self, text="open firefox and search for youtube.com"):
        self.text = text
        self.streams: list[_FakeStream] = []

    def create_stream(self):
        stream = _FakeStream()
        self.streams.append(stream)
        return stream

    def decode_stream(self, stream):
        for key, value in stream.options.items():
            assert key in ("max_tokens_per_second", "max_context_tokens")


def test_sherpa_stt_transcribe_applies_caps_before_decode():
    class _Rec(_FakeRecognizer):
        def decode_stream(self, stream):
            assert stream.options.get("max_tokens_per_second"), "caps not set"
    recognizer = stt.SherpaSTT(_Rec())
    out = recognizer.transcribe(np.zeros(1600, dtype=np.float32), 16000)
    assert out == "" or isinstance(out, str)


# ---- 5. language pin: "" -> "en" (Korean/Indonesian hallucination fix) ----


def test_mic_remaps_empty_language_to_english():
    """mic.py's own rule: an unset language pins to 'en' (the hallucination
    fix), a specific language passes through untouched."""
    from dexiwa.perception import mic

    src = open(mic.__file__, encoding="utf-8").read()
    assert 'language == ""' in src and 'language = "en"' in src
    # the shipped default stays auto-capable only through an explicit "auto"
    from dexiwa.voice.stt import whisper_language

    assert whisper_language("en") == "en"


def test_whisper_language_auto_is_preserved_for_explicit_auto():
    # mic.py maps only "" -> "en"; "auto" stays auto-detect for multilingual users
    from dexiwa.voice.stt import whisper_language

    assert whisper_language("auto") == ""
    assert whisper_language("") == ""
    assert whisper_language("en") == "en"


# ---- 6. echo guard ---------------------------------------------------------


def test_speak_pipeline_mutes_mic_during_playback_and_restores_after():
    from dexiwa import speech as speech_mod
    from dexiwa.main import speak_pipeline

    cfg = type("C", (), {"tts_voice": ""})()
    original = speech_mod.ensure_piper_voice
    speech_mod.ensure_piper_voice = lambda *a, **k: "/fake/voice.onnx"
    original_piper = speech_mod.PiperTTS
    events: list[tuple[str, object]] = []

    class _FakePiper:
        def __init__(self, model):
            pass

        def speak(self, text):
            events.append(("speak", text))
            return {"ok": True, "path": "/tmp/fake.wav"}

    speech_mod.PiperTTS = _FakePiper
    speech_mod.ECHO_TAIL_S = 0.0
    speech_mod.pick_player = lambda: "aplay-fake"
    try:
        played = {}

        class _FakePlayer:
            def __init__(self, path):
                played["path"] = path

        import subprocess as _sp

        real_popen = _sp.Popen
        _sp.Popen = lambda cmd, **kw: _FakePlayer(cmd[-1])
        try:
            speak = speak_pipeline(cfg, blocking=True)
            mutes: list[bool] = []

            class _FakeMic:
                muted = False

                # the MicListener property setter records transitions
            mic = _FakeMic()

            class _MicListener:
                def __init__(self, mic):
                    self._muted = False

                @property
                def muted(self):
                    return self._muted

                @muted.setter
                def muted(self, value):
                    mutes.append(bool(value))
                    self._muted = value

            listener = _MicListener(mic)
            speak.set_mic(listener)
            speak("hi boss!")
            assert mutes == [True, False]  # muted during playback, restored after
        finally:
            _sp.Popen = real_popen
    finally:
        speech_mod.ensure_piper_voice = original
        speech_mod.PiperTTS = original_piper