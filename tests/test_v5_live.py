"""Contract tests for the 2026-12-25 v5 live fixes (offline, pure logic).

Root causes these pin (live log 2026-12-25, screenshot):
1. The cat FROZE after its first spoken line: busy was read off the island
   lane, which sticks at "speaking" forever → ambient behaviors and strolls
   permanently disabled. cat_busy() must be the truth: explicit lane flags
   + the bubble window.
2. Nothing could be positioned: Qt on the Wayland QPA cannot self-move, so
   the island parked mid-screen and the cat never strolled. The reference
   apps (Electron) render through XWayland — prefer_xcb_platform() must
   pick xcb whenever DISPLAY exists.
3. The cat never talked: piper has NO voice on disk and does not
   auto-download. ensure_piper_voice() must install the pinned voice and
   PiperTTS must resolve the model path.
4. The ears ran whisper-tiny on ONE thread with no warm-up: the default is
   whisper-base (opensky's verified class).
"""

from pathlib import Path

import pytest

from dexiwa.cat import cat_busy, prefer_xcb_platform, spawn_point
from dexiwa.config import Config
from dexiwa.island import island_point
from dexiwa.speech import (
    PIPER_VOICE,
    PIPER_VOICE_FILES,
    PiperTTS,
    ensure_piper_voice,
    pick_player,
)
from dexiwa.voice.models import DEFAULT_STT


class TestPlatformChoice:
    def test_x11_display_forces_xcb(self):
        assert prefer_xcb_platform(":0", "wayland-0", None) == "xcb"

    def test_xwayland_display_forces_xcb(self):
        # the user's session: WAYLAND_DISPLAY set AND XWayland DISPLAY set
        assert prefer_xcb_platform(":1", "wayland-1", None) == "xcb"

    def test_pure_wayland_keeps_wayland(self):
        assert prefer_xcb_platform(None, "wayland-0", None) == "wayland"

    def test_never_overrides_a_forced_platform(self):
        assert prefer_xcb_platform(":0", None, "wayland") is None
        assert prefer_xcb_platform(":0", None, "minimal") is None

    def test_headless_returns_none(self):
        assert prefer_xcb_platform(None, None, None) is None


class TestSpawnPoint:
    def test_bottom_center_of_the_screen(self):
        x, y = spawn_point(1920, 1080, 200, 230)
        assert x == (1920 - 200) // 2
        assert y == 1080 - 230 - 28

    def test_clamps_on_small_screens(self):
        x, y = spawn_point(300, 300, 200, 230)
        assert x == 50
        assert y == 42  # 300-230-28

    def test_never_negative(self):
        assert spawn_point(100, 100, 200, 230) == (0, 0)


class TestIslandPoint:
    def test_top_center_anchor_opensky_pattern(self):
        x, y = island_point(0, 0, 1920, 420)
        assert x == (1920 - 420) // 2
        assert y == 8  # opensky: top = area.y + 7

    def test_work_area_offset(self):
        # GNOME top bar eats 32px: the island must anchor INSIDE work area
        x, y = island_point(0, 32, 1920, 420)
        assert y == 40
        assert x == 750


class TestCatBusy:
    """The freeze fix: the island lane must NEVER gate life again."""

    def test_all_lanes_off_means_free(self):
        assert cat_busy(False, False, 0.0, 100.0) is False

    def test_listening_keeps_cat_busy(self):
        assert cat_busy(True, False, 0.0, 100.0) is True

    def test_thinking_keeps_cat_busy(self):
        assert cat_busy(False, True, 0.0, 100.0) is True

    def test_bubble_window_keeps_cat_busy(self):
        assert cat_busy(False, False, 110.0, 100.0) is True

    def test_speaking_lane_does_NOT_keep_cat_busy_once_bubble_expired(self):
        # THE live failure: lane stuck at "speaking" forever. busy must be
        # False once the bubble window is over, so ambient life resumes.
        assert cat_busy(False, False, 90.0, 100.0) is False

    def test_bubble_expiry_releases_even_with_flags_off(self):
        now = 100.0
        assert cat_busy(False, False, now - 0.001, now) is False
        assert cat_busy(False, False, now + 5.0, now) is True


class TestPiperVoice:
    def test_curated_voice_files_are_pinned(self):
        assert PIPER_VOICE == "en_US-amy-medium"
        for suffix, (size, sha) in PIPER_VOICE_FILES.items():
            assert size > 0 and len(sha) == 64 and sha == sha.lower()

    def test_ensure_downloads_both_files_once(self, tmp_path):
        fetched = []

        def fake_fetch(url, dest, progress, key):
            fetched.append((url, dest))
            dest.write_bytes(b"voice-bytes")  # hash check is skipped: only
            # called when the file is absent — the digest gate below re-adds
            # the sidecar, so fake bytes are accepted by design here

        def fake_digest(path):
            return PIPER_VOICE_FILES[path.suffix][1]  # pretend intact

        out = ensure_piper_voice(cache=tmp_path, fetch=fake_fetch,
                                 digest_of=fake_digest)
        assert out == tmp_path / f"{PIPER_VOICE}.onnx"
        assert len(fetched) == 2  # .onnx + .onnx.json
        urls = [u for u, _ in fetched]
        assert all(u.endswith(f"{PIPER_VOICE}.onnx")
                   or u.endswith(f"{PIPER_VOICE}.onnx.json") for u in urls)
        # both sidecars written: a second call must NOT hit the network
        fetched.clear()
        ensure_piper_voice(cache=tmp_path, fetch=fake_fetch, digest_of=fake_digest)
        assert fetched == []

    def test_ensure_refuses_unknown_voices(self):
        with pytest.raises(ValueError):
            ensure_piper_voice("some-random-voice")

    def test_piper_resolves_existing_path_as_is(self, tmp_path):
        vf = tmp_path / "my.onnx"
        vf.write_bytes(b"x")
        tts = PiperTTS(str(vf), runner=lambda c, s="": (1, "", "nope"))
        assert tts._model_path() == str(vf)

    def test_piper_curated_name_resolves_through_ensure(self, tmp_path):
        def offline_ensure(name, cache=None, **kw):
            # fails while the voice is missing, succeeds once present —
            # mirrors ensure_piper_voice without touching the network
            onnx = (cache or tmp_path) / f"{name}.onnx"
            if not onnx.is_file():
                raise FileNotFoundError(f"voice not installed: {onnx}")
            return onnx

        tts = PiperTTS(PIPER_VOICE, runner=lambda c, s="": (1, "", "nope"),
                       voice_dir=tmp_path, ensure=offline_ensure)
        with pytest.raises(FileNotFoundError):  # not on disk yet: loud fail
            tts._model_path()
        (tmp_path / f"{PIPER_VOICE}.onnx").write_bytes(b"v")
        assert tts._model_path() == str(tmp_path / f"{PIPER_VOICE}.onnx")

    def test_piper_unknown_name_passes_through(self):
        tts = PiperTTS("en_US-lessac-medium", runner=lambda c, s="": (1, "", ""))
        assert tts._model_path() == "en_US-lessac-medium"

    def test_pick_player_prefers_alsa_then_pipewire_chain(self, monkeypatch):
        import shutil

        order = []

        def fake_which(name):
            order.append(name)
            return "/usr/bin/aplay" if name == "aplay" else None

        monkeypatch.setattr(shutil, "which", fake_which)
        assert pick_player() == "aplay"

        order.clear()

        def fake_which2(name):
            order.append(name)
            return {  # no aplay, no paplay: PipeWire native wins
                "aplay": None, "paplay": None, "pw-play": "/usr/bin/pw-play"
            }.get(name)

        monkeypatch.setattr(shutil, "which", fake_which2)
        assert pick_player() == "pw-play"


class TestSttDefaults:
    def test_default_stt_is_whisper_base(self):
        # opensky's verified class (docs/benchmarks/whisper.md) — was tiny
        assert DEFAULT_STT == "stt-whisper-base"

    def test_config_default_is_whisper_base(self):
        assert Config().stt_model == "stt-whisper-base"

    def test_vision_and_text_route_to_the_same_hybrid_model(self):
        cfg = Config()
        assert cfg.brain_model == "qwen3.5:4b"
        assert cfg.vision_model == "qwen3.5:4b"


class TestModelsPathHelpers:
    def test_missing_reports_only_uninstalled(self):
        from dexiwa.voice.models import missing

        cache = Path("/nonexistent-dexiwa-cache")
        # both STT entries + VAD are "missing" in an empty cache
        keys = missing(["stt-whisper-base", "vad-silero"], cache=cache)
        assert [i.key for i in keys] == ["stt-whisper-base", "vad-silero"]
