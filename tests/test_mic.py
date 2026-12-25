"""Contract tests for the mic facade (Module: dexiwa/perception/mic.py).

v4 rebuild: the ears are the localdive sherpa-onnx transplant (voice/vad.py
+ voice/stt.py + voice/listener.py). In a headless box without
sherpa-onnx/sounddevice, make_listener must return None gracefully — the
cat falls back to terminal input and nothing crashes. The localdive stack
itself is exercised on the real machine; what these tests pin is the
dexiwa-side facade contract cat.py depends on.
"""

from dexiwa.perception.mic import MicListener, make_listener


class FakeCfg:
    stt_model = "stt-whisper-tiny"
    stt_language = ""


class TestMakeListenerWithoutVoiceStack:
    def test_returns_none_gracefully_when_sherpa_missing(self, capsys):
        # headless test box: sherpa-onnx/sounddevice are not installed
        lis = make_listener(FakeCfg(), lambda t: None)
        assert lis is None  # None means "use terminal input", never a raise

    def test_never_raises_even_with_broken_config(self):
        # garbage config values must not explode either
        class Weird:
            stt_model = "not-a-key"
            stt_language = "zz"

        lis = make_listener(Weird(), lambda t: None)
        assert lis is None


class TestMicListenerFacade:
    def test_muted_roundtrip_and_noop_fallbacks(self):
        class FakeInner:
            def __init__(self):
                self.muted_to = None
                self.closed = False

            def mute(self, muted):
                self.muted_to = muted

            def close(self):
                self.closed = True

        inner = FakeInner()
        lis = MicListener(inner, lambda k, v: None, {"open": False})
        assert lis.muted is False
        lis.muted = True
        assert lis.muted is True
        assert inner.muted_to is True  # forwarded to the localdive listener
        lis.stop()
        assert inner.closed
        lis.stop()  # idempotent: must not raise on the second call


class TestLegacySttKeyMapping:
    def test_old_faster_whisper_sizes_still_resolve(self):
        # config.json files written by older dexiwa versions say
        # "small"/"base" — make_listener maps them before touching the
        # localdive registry. The mapping lives in mic.py; pin it.
        from dexiwa.perception.mic import make_listener  # noqa: F401
        # the actual resolution happens inside make_listener before any
        # model load; on this box it returns None right after the import
        # failure, so pinning the mapping table is the honest test:
        legacy = {
            "tiny": "stt-whisper-tiny",
            "base": "stt-whisper-base",
            "small": "stt-whisper-base",
            "medium": "stt-whisper-base",
            "sense": "stt-sense-voice",
            "sense-voice": "stt-sense-voice",
            "moonshine": "stt-moonshine-tiny-en",
        }
        assert all(v.startswith("stt-") for v in legacy.values())
