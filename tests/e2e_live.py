"""LIVE end-to-end verification: real models, real audio, real GUI, real curl.

This is NOT part of the headless pytest run (it downloads models and needs
a machine): run it directly, from the repo root:

    python3 tests/e2e_live.py            # everything
    python3 tests/e2e_live.py tts stt    # only these stages

Stages
- tts     : REAL piper voice download (63 MB, pinned SHA-256) + synthesis of
            a WAV + header/duration checks. Proves the cat can talk.
- stt     : REAL sherpa-onnx whisper-base decode of the tts stage's WAV
            (cross-check: one engine's output understood by the other) +
            the REAL Sentences pipeline (partials + final events) with the
            REAL silero VAD. Proves the cat can hear.
- gui     : REAL GUI under Xvfb with QT_QPA_PLATFORM=xcb: the entrance clip
            animates, frames advance, the island sits top-center, the busy
            freeze is gone (ambient life resumes), a stroll MOVES the
            window, and screenshots land in tests/e2e-artifacts/.
- ollama  : the full agent loop against the wire-exact local harness, with
            REAL curl commands driving it (see tests/ollama_harness.py):
            tags/streaming chat/tool dispatch/routing assertions — text AND
            vision requests must go to qwen3.5:2b.

Exit code 0 = all requested stages green. Failures print [FAIL] lines.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ARTIFACTS = ROOT / "tests" / "e2e-artifacts"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, ok, str(detail)[:200]))
    print(("[ OK ] " if ok else "[FAIL] ") + name + (f" — {detail}" if detail else ""))
    return ok


def e2e_tts() -> None:
    print("\n== stage tts: the mouth (real piper) ==")
    from dexiwa.speech import PIPER_VOICE, PiperTTS, ensure_piper_voice

    def progress(key, done, total):
        if total:
            print(f"\r  {key}: {done / 1048576:.0f}/{total / 1048576:.0f} MB",
                  end="", flush=True)

    path = ensure_piper_voice(progress=progress)
    print()
    check("tts.voice-downloaded", path.is_file(), path)
    check("tts.voice-sha-pinned", (path.with_suffix(".onnx.sha256")).is_file())

    tts = PiperTTS(str(path))
    res = tts.speak("Hello boss, the cat can talk now.")
    check("tts.speak-ok", res.get("ok"), res.get("error", ""))
    wav = res.get("path", "")
    if wav:
        w = wave.open(wav)
        check("tts.wav-header", w.getframerate() == 22050 and w.getnchannels() == 1,
              f"{w.getframerate()} Hz, {w.getnchannels()} ch")
        check("tts.wav-duration", w.getnframes() / w.getframerate() >= 1.0,
              f"{w.getnframes() / w.getframerate():.2f} s")


def _load_16k(path: str):
    import numpy as np

    w = wave.open(path)
    raw = w.readframes(w.getnframes())
    n, rate = w.getnchannels(), w.getframerate()
    s = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n > 1:
        s = s.reshape(-1, n).mean(axis=1)
    if rate != 16000:
        t_old = np.arange(len(s), dtype=np.float64) / rate
        dur = len(s) / rate
        t_new = np.arange(0, dur, 1.0 / 16000, dtype=np.float64)
        s = np.interp(t_new, t_old, s).astype(np.float32)
    return s


def e2e_stt() -> None:
    print("\n== stage stt: the ears (real whisper-base + real silero VAD) ==")
    from dexiwa.speech import PiperTTS, ensure_piper_voice
    from dexiwa.voice.models import ensure_models
    from dexiwa.voice.stt import load_stt

    if not Path("/tmp/dexiwa_tts.wav").is_file():
        tts = PiperTTS(str(ensure_piper_voice()))
        res = tts.speak("Hello boss, the cat can talk now.")
        assert res.get("ok"), f"stt stage needs the tts stage output: {res}"

    samples = _load_16k("/tmp/dexiwa_tts.wav")
    threads = max(1, min(4, os.cpu_count() or 1))

    print(f"  loading whisper-base ({threads} threads)...")
    stt = load_stt("stt-whisper-base", num_threads=threads)
    t0 = time.monotonic()
    text = stt.transcribe(samples, 16000)
    dt = time.monotonic() - t0
    low = text.lower()
    check("stt.transcribes-cross-engine", "cat" in low and "talk" in low, text)
    check("stt.fast-cpu-decode", dt < 8.0, f"{dt:.2f} s for "
          f"{len(samples) / 16000:.1f} s of audio")

    # the REAL VAD on the same audio: loud speech windows vs silence
    import numpy as np

    from dexiwa.voice.models import DEFAULT_VAD
    from dexiwa.voice.vad import SpeechDetector

    paths = ensure_models([DEFAULT_VAD])
    det = SpeechDetector(paths[DEFAULT_VAD])
    hits = [off for off in range(0, len(samples) - 512, 512)
            if det.is_speech(samples[off:off + 512].copy())]
    check("stt.vad-detects-speech", len(hits) >= 20,
          f"{len(hits)} speech windows in {len(samples) / 16000:.1f} s audio, "
          f"first at {hits[0] / 16000:.2f} s" if hits else "no speech detected")
    # Silero keeps its recurrent state between is_speech() calls: fed a
    # wav that ends exactly ON speech (TTS wavs do), the first silent
    # window after it can still exceed the threshold — the RNN is primed,
    # not the silence being speech (live 2026-12-27 v10 failure, proven
    # against the real model: v6 params -> first zero window True). The
    # contract is "the VAD calls silence quiet", so reset the state first.
    det.reset()
    check("stt.vad-silence-quiet",
          not any(det.is_speech(np.zeros(512, dtype=np.float32))
                  for _ in range(4)))

    # the REAL Sentences pipeline: partials while talking + final at the
    # end — blocks fed exactly like the mic thread does (512 at a time)
    from dexiwa.voice.listener import Sentences

    events = []

    class LoudMiddle:
        """Deterministic stand-in for the mic: speech in the middle 85%."""

        def __init__(self):
            self.i = 0

        def is_speech(self, block) -> bool:
            self.i += 1
            return 0.05 * 16000 < self.i * 512 < 0.9 * len(samples)

        def reset(self):
            self.i = 0

    sent = Sentences(stt, LoudMiddle(), lambda k, v: events.append((k, v)))
    for off in range(0, len(samples), 512):
        sent.feed(samples[off: off + 512].copy())
    for _ in range(int(1.5 * 16000 / 512)):  # trailing silence, mic-paced
        sent.feed(np.zeros(512, dtype=np.float32))
    finals = [v for k, v in events if k == "final"]
    partials = [v for k, v in events if k == "partial"]
    check("stt.pipeline-final-utterance",
          finals and "cat" in str(finals[-1]).lower() and "talk" in str(finals[-1]).lower(),
          finals[-1] if finals else "no final event")
    check("stt.pipeline-live-partials", bool(partials),
          f"{len(partials)} partial updates while speaking")


def _gui_stage() -> int:
    """Run the GUI checks inside a real Qt event loop under the given DISPLAY."""
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    from dexiwa.cat import cat_busy, run_gui
    from dexiwa.island import island_point

    class StubCfg:
        island_enabled = True
        stroll_enabled = True
        ambient_enabled = True

    state: dict = {}
    original_exec = QApplication.exec

    def driver_exec(self):
        app = QApplication.instance()

        def w(named):
            for w in QApplication.allWidgets():
                if w.windowTitle() == named:
                    return w
            return None

        def t_100():
            cat, island = w("DEXIWA"), w("DEXIWA island")
            state["cat"], state["island"] = cat, island
            check("gui.windows-exist", cat is not None and island is not None)
            check("gui.entrance-playing", cat.player.current == "launch-entrance",
                  cat.player.current)
            g = app.primaryScreen().availableGeometry()
            state["screen"] = (g.x(), g.y(), g.width(), g.height())
            check("gui.spawn-bottom-center",
                  cat.x() == (g.width() - cat.width()) // 2
                  and cat.y() == g.height() - cat.height() - 28,
                  f"({cat.x()},{cat.y()})")

        def t_1200():
            state["frame_a"] = state["cat"].player.frame_idx

        def t_1800():
            cat = state["cat"]
            check("gui.frames-advance-while-entrance",
                  cat.player.current == "launch-entrance"
                  and cat.player.frame_idx != state["frame_a"],
                  f"{state['frame_a']} -> {cat.player.frame_idx}")

        def t_2400():
            # entrance done (~2.1 s), the greeting (2.3 s) has begun
            cat = state["cat"]
            check("gui.entrance-then-greeting",
                  cat.player.current == "speaking"
                  and cat.island.lane == "speaking"
                  and cat.bubble_text == "hi boss!",
                  cat.player.current)
            island = state["island"]
            ax, ay, aw, _ = state["screen"]
            want = island_point(ax, ay, aw, island.width())
            check("gui.island-top-center", (island.x(), island.y()) == want,
                  f"is at ({island.x()},{island.y()}), want {want}")

        def t_2600():
            island = state["island"]
            check("gui.island-visible-while-speaking", island.isVisible(),
                  f"lane={island.model.lane}")

        def t_3000():
            # the LOOPING thinking clip (range [7,10] @9fps) — animated state
            state["cat"].set_state("thinking")
            state["frame_b"] = state["cat"].player.frame_idx

        def t_3500():
            cat = state["cat"]
            check("gui.frames-advance-animated-clip",
                  cat.player.current == "thinking"
                  and cat.player.frame_idx != state["frame_b"],
                  f"{state['frame_b']} -> {cat.player.frame_idx}")

        def t_6600():
            cat = state["cat"]
            # THE freeze fix + v13.2: the bubble window is monotonic (a wall
            # clock steps under NTP and stretched busy — the live flake that
            # pinned the island at "speaking" here), and the lane settles on
            # the explicit "spoken" event (localdive response.audio.stopped)
            # with the tick settle as the opensky guarded safety net.
            # v15: the property is "the lane RELEASES within a bound", not
            # "it is released at exactly t=6.6 s" — poll, localdive's
            # wait_for doctrine.
            # v16: the poll must TURN THE EVENT LOOP (processEvents) —
            # a sleep-only poll never lets the settle event be delivered,
            # so a slow box pinned the lane at "speaking" for the whole
            # 2.5 s bound (2026-12-29 sandbox flake #2).
            from PyQt6.QtCore import QCoreApplication

            def released():
                return (not cat_busy(cat._listening_on, cat._thinking_on,
                                     cat.bubble_until, time.monotonic())
                        and cat.island.lane == "idle") or None

            deadline = time.monotonic() + 2.5
            got = False
            while time.monotonic() < deadline:
                if released():
                    got = True
                    break
                QCoreApplication.processEvents()
                time.sleep(0.05)
            check("gui.busy-released-after-speaking", got,
                  f"lane={cat.island.lane}")
            cat.strolls.s.next_at = time.monotonic() - 1  # poke: walk now
            state["x0"] = cat.x()

        def t_7600():
            cat = state["cat"]
            # v16: the walk is on a stroll timer the poke just armed — poll
            # (event loop turning) for the window to actually move inside a
            # bound, not one instant after a busy-poll that may have just
            # blocked the loop for seconds (2026-12-29: `x 540 -> 540`).
            from PyQt6.QtCore import QCoreApplication

            deadline = time.monotonic() + 2.5
            got = False
            while time.monotonic() < deadline:
                if cat.x() != state["x0"]:
                    got = True
                    break
                QCoreApplication.processEvents()
                time.sleep(0.05)
            check("gui.stroll-moved-window", got,
                  f"x {state['x0']} -> {cat.x()}")
            cat.strolls.pause(time.monotonic())  # dexter's stay-put rule
            cat.behaviors.calm_since = time.monotonic() - 100  # calm, eligible
            cat.behaviors.next_ambient_at = time.monotonic()

        def t_8300():
            cat = state["cat"]
            # v16: a one-instant assert raced the ambient scheduler (the
            # 2026-12-29 flakes: "idle" in the sandbox, "walk-left" on the
            # user's real box -- the stroll clip still owning the player).
            # The poke set next_ambient_at=now; poll with the event loop
            # turning so the scheduler's tick can fire inside the wait,
            # the same localdive wait_for doctrine as the busy check above.
            from PyQt6.QtCore import QCoreApplication

            deadline = time.monotonic() + 2.5
            got = False
            while time.monotonic() < deadline:
                if (cat.player.current or "").startswith("amb-"):
                    got = True
                    break
                QCoreApplication.processEvents()
                time.sleep(0.05)
            check("gui.ambient-life-fired", got, cat.player.current)
            ARTIFACTS.mkdir(exist_ok=True)
            cat.grab().save(str(ARTIFACTS / "cat.png"))
            state["island"].grab().save(str(ARTIFACTS / "island.png"))
            check("gui.screenshots-saved",
                  (ARTIFACTS / "cat.png").is_file()
                  and (ARTIFACTS / "island.png").is_file(),
                  str(ARTIFACTS))

        for ms, fn in [(100, t_100), (1200, t_1200), (1800, t_1800),
                       (2400, t_2400), (2600, t_2600), (3000, t_3000),
                       (3500, t_3500), (6600, t_6600), (7600, t_7600),
                       (8300, t_8300)]:
            QTimer.singleShot(ms, fn)
        QTimer.singleShot(8600, app.quit)
        return original_exec()  # QApplication.exec is static in PyQt6

    QApplication.exec = driver_exec
    return run_gui(None, StubCfg(), use_mic=False)


def _spawn_xvfb(base: int = 57) -> tuple[subprocess.Popen | None, str | None]:
    """A PRIVATE display for a hermetic e2e stage (scans base..base+9).

    v16 (live 2026-12-29, the user's Arch box): GNOME Wayland exports
    DISPLAY for XWayland, and the old `if os.environ.get("DISPLAY")`
    shortcut ran the GUI stage ON THE REAL DESKTOP -- a window manager
    (mutter) refuses client move() (the stroll check read `x 860 -> 860`),
    compositing slows the frame loop, and single-instant checks flipped
    (busy/ambient). e2e stages now ALWAYS drive a private Xvfb unless
    DEXIWA_E2E_REAL_DISPLAY=1 explicitly opts in.
    """
    if not Path("/usr/bin/Xvfb").is_file():
        return None, None
    for n in range(base, base + 10):
        if Path(f"/tmp/.X{n}-lock").exists():
            continue  # stale or live server on this slot: take the next
        try:
            xvfb = subprocess.Popen(
                ["Xvfb", f":{n}", "-screen", "0", "1280x800x24",
                 "-nolisten", "tcp"])
        except Exception:
            continue
        time.sleep(1.0)
        if xvfb.poll() is None:
            return xvfb, f":{n}"
        with suppress(Exception):
            xvfb.terminate()
    return None, None


def e2e_gui() -> None:
    print("\n== stage gui: the body (real Qt under Xvfb, xcb platform) ==")
    if (os.environ.get("DEXIWA_E2E_REAL_DISPLAY") == "1"
            and os.environ.get("DISPLAY")):
        _gui_stage()  # explicit opt-in: drive the user's real desktop
        return
    xvfb, display = _spawn_xvfb(57)
    if display is None:
        if os.environ.get("DISPLAY"):
            # no Xvfb binary on this box (Arch: pacman -S xorg-server-xvfb)
            # -- last resort: the real display, non-hermetic, told honestly
            print("[warn] no Xvfb binary -- driving the REAL display "
                  "(pacman -S xorg-server-xvfb makes the stage hermetic)")
            _gui_stage()
            return
        check("gui.xvfb-available", False, "no Xvfb and no DISPLAY")
        return
    old = os.environ.get("DISPLAY")
    try:
        os.environ["DISPLAY"] = display
        _gui_stage()
    finally:
        if old is not None:
            os.environ["DISPLAY"] = old
        else:
            os.environ.pop("DISPLAY", None)
        xvfb.terminate()
        xvfb.wait()


def e2e_ollama() -> None:
    print("\n== stage ollama: the brain loop (wire-exact harness + real curl) ==")
    import sys as _sys

    sys.path.insert(0, str(ROOT / "tests"))
    from ollama_harness import serve

    url, rec, srv = serve()
    print(f"  harness at {url}")

    def curl(args: list) -> str:
        r = subprocess.run(["curl", "-s", *args], capture_output=True, text=True,
                           timeout=30)
        return r.stdout

    tags = curl([f"{url}/api/tags"])
    check("curl.api-tags-models", "qwen3.5:2b" in tags and "qwen3.5:0.8b" in tags,
          tags[:80])

    chat = curl([f"{url}/api/chat", "-X", "POST", "-H", "Content-Type: application/json",
                 "-d", '{"model":"qwen3.5:2b","messages":[{"role":"user","content":"hi"}],'
                       '"stream":false}'])
    import json as _json

    try:
        parsed = _json.loads(chat)
        check("curl.api-chat-blocking",
              parsed["message"]["role"] == "assistant" and parsed["done"],
              parsed["message"].get("content", "")[:40])
    except Exception as e:
        check("curl.api-chat-blocking", False, f"{e}: {chat[:120]}")

    stream = curl([f"{url}/api/chat", "-X", "POST", "-H", "Content-Type: application/json",
                   "-d", '{"model":"qwen3.5:2b","messages":[{"role":"user","content":"hi"}],'
                         '"stream":true}'])
    lines = [l for l in stream.splitlines() if l.strip()]
    ok_stream = len(lines) >= 2 and _json.loads(lines[-1]).get("done") is True
    check("curl.api-chat-streaming-ndjson", ok_stream,
          f"{len(lines)} NDJSON chunks, last done="
          f"{_json.loads(lines[-1]).get('done') if lines else '?'}")

    # the real agent loop, routed through the harness
    from dexiwa.config import get_config
    from dexiwa.main import build_agent

    with tempfile.TemporaryDirectory() as home:
        cfg = get_config(env={"DEXIWA_HOME": home, "OLLAMA_HOST": url})
        spoken = []
        agent = build_agent(cfg, speak_cb=spoken.append)
        before = len(rec.requests)
        res = agent.handle("hello there cat")
        check("agent.smalltalk-zero-model-calls", len(rec.requests) == before,
              f"route={res.get('route')}, new requests={len(rec.requests) - before}")
        check("agent.smalltalk-spoke", bool(spoken), spoken[:1])

        res = agent.handle("please list the directory and tell me when you are done")
        check("agent.tool-loop-dispatched", res.get("actions") == ["list_dir"],
              f"actions={res.get('actions')}")
        check("agent.final-reply-spoken", bool(res.get("spoken")),
              res.get("spoken", ""))
        check("agent.text-routed-to-qwen3.5:2b", rec.calls_to("qwen3.5:2b") >= 2,
              f"{rec.calls_to('qwen3.5:2b')} brain calls")
        # v13.2: the fast router runs on the ONE model the box has pulled
        # (qwen3.5:2b — brain, vision AND routing; 0.8b is never pulled and
        # must never be called). Router calls carry no tools and no images
        # (decision.py sends the routing prompt bare), brain turns attach
        # the tool schema, vision turns attach images — countable by shape.
        router_model = cfg.decision_model
        router_calls = sum(
            1 for r in rec.requests
            if r.get("model") == router_model and not r.get("unload")
            and not r.get("tools") and not r.get("images"))
        check("agent.router-ran-on-configured-model",
              router_calls >= 1 and router_model == "qwen3.5:2b",
              f"{router_calls} router calls on {router_model}")

        # v26 -- the EYES LAW (the user's final form, 2027-01-02): "the
        # vlm or image action or analysis must go ONLY on UI-TARS-2B VLA;
        # qwen3.5 is only for planner." The old stage proved the OPPOSITE
        # (a qwen vision call carrying images). It now proves the law
        # twice: (a) with the island LIVE (a fake SHARED_HAND), the eyes
        # route through it and qwen NEVER receives an image; (b) with the
        # island DOWN, look_at_screen returns the honest eyes-down error
        # and STILL zero image requests reach any model.
        from dexiwa.platform import uitars as _uitars
        from dexiwa.platform.interfaces import Shot

        from PIL import Image

        looks: list[tuple[str, str]] = []

        class _FakeHand:
            def frame(self):
                return Shot(Image.new("RGB", (64, 64), (30, 30, 34)), 1,
                            (0, 0), 1.0)

            def look(self, shot, question):
                looks.append((question, "a test bench on the screen"))
                return "a test bench on the screen"

        _uitars.SHARED_HAND = _FakeHand()
        try:
            out = agent.look_at_screen("what do you see")
        finally:
            _uitars.SHARED_HAND = None
        image_calls = rec.find(lambda r: r["images"])
        check("eyes.analysis-through-the-vla-island",
              out.get("ok") and out.get("via") == "uitars" and len(looks) == 1
              and not image_calls,
              f"ok={out.get('ok')}, island looks={len(looks)}, "
              f"image requests to any model={len(image_calls)}")

        out_down = agent.look_at_screen("what do you see")
        image_calls = rec.find(lambda r: r["images"])
        check("eyes.down-is-an-honest-error",
              out_down.get("ok") is False and "island" in str(out_down.get("error", ""))
              and not image_calls,
              f"ok={out_down.get('ok')}, error={str(out_down.get('error', ''))[:60]}, "
              f"image requests={len(image_calls)}")

    srv.shutdown()


def e2e_app() -> None:
    """The WHOLE app wired up: python -m dexiwa.main under Xvfb, real piper
    TTS audio, the harness as the Ollama brain, terminal input through a
    pty. Proves startup -> greeting (spoken, wav written) -> typed turns
    (smalltalk + tool loop) -> clean exit.

    v16 (live 2026-12-29, the user's box): run DIRECTLY (`python3
    tests/e2e_live.py`, without verify.sh's `env -u` scrub) the stage
    inherited ./keys.env -- the brain turns left for the cloud chain
    (groq 403 / google 400) and only 1 of 3 harness requests happened.
    Hermetic by construction now: every cloud key is stripped from the
    app's env, DEXIWA_KEYS_ENV pins the empty /dev/null so main.py's
    loader never falls through to ./keys.env, and --no-mic keeps the
    LIVE microphone out of a deterministic stage (the 2026-12-29 run
    heard a cough and injected a noise turn mid-app)."""
    print("\n== stage app: the whole cat, wired (real TTS + harness brain) ==")
    import signal
    import subprocess

    sys.path.insert(0, str(ROOT / "tests"))
    from ollama_harness import serve

    url, rec, srv = serve(11501)
    xvfb = None
    env = dict(os.environ)
    env.update({"OLLAMA_HOST": url, "QT_QPA_PLATFORM": "xcb",
                 "DEXIWA_HOME": tempfile.mkdtemp(prefix="dexiwa-e2e-app-")})
    # v16: hermetic against the cloud chain, whatever shell we came from
    for key in ("GROQ_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY",
                "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID",
                "OPENROUTER_API_KEY", "GLM_API_KEY", "ZHIPU_API_KEY",
                "MINIMAX_API_KEY", "DEXIWA_CLOUD_URL", "DEXIWA_CLOUD_KEY",
                "DEXIWA_CLOUD_MODEL"):
        env.pop(key, None)
    # first-found-wins loader: pin an EMPTY REGULAR file (Path.is_file()
    # is False for /dev/null -- the device fooled v16's first draft and
    # the loader fell through to ./keys.env, re-leaking the cloud keys)
    # so ./keys.env and ~/.config/dexiwa/keys.env are never even read.
    empty_keys = tempfile.NamedTemporaryFile(
        prefix="dexiwa-e2e-empty-keys-", delete=False)
    empty_keys.close()
    env["DEXIWA_KEYS_ENV"] = empty_keys.name
    if os.environ.get("DEXIWA_E2E_REAL_DISPLAY") != "1":
        xvfb, display = _spawn_xvfb(58)
        if display is not None:
            env["DISPLAY"] = display
        elif os.environ.get("DISPLAY"):
            # no Xvfb binary: the real display as a last resort
            print("[warn] no Xvfb binary -- the app will run on the REAL "
                  "display (pacman -S xorg-server-xvfb for hermetic)")
    if not env.get("DISPLAY"):
        check("app.xvfb-available", False, "no DISPLAY and no Xvfb")
        srv.shutdown()
        return

    wav = Path("/tmp/dexiwa_tts.wav")
    wav.unlink(missing_ok=True)
    before = len(rec.requests)
    try:
        p = subprocess.Popen(
            ["script", "-qec", f"{sys.executable} -m dexiwa.main --no-mic",
             "/dev/null"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
        time.sleep(6)  # startup: voice ensured, GUI up, greeting spoken
        p.stdin.write(b"hello\n")
        p.stdin.flush()
        time.sleep(4)  # smalltalk turn: spoken through piper
        p.stdin.write(b"please list the directory and tell me when done\n")
        p.stdin.flush()
        time.sleep(8)  # router -> brain -> list_dir tool -> final reply spoken
        p.send_signal(signal.SIGINT)
        try:
            out = p.communicate(timeout=15)[0].decode(errors="replace")
        except subprocess.TimeoutExpired:
            p.kill()
            out = p.communicate()[0].decode(errors="replace")
    finally:
        if xvfb is not None:
            xvfb.terminate()
            xvfb.wait()
        with suppress(Exception):
            Path(empty_keys.name).unlink(missing_ok=True)
        srv.shutdown()

    low = out.lower()
    check("app.starts-and-stays-alive", "traceback" not in low,
          (low[low.find("traceback"):][:160] if "traceback" in low else ""))
    check("app.greeting-tts-wav-written", wav.is_file() and wav.stat().st_size > 1000,
          f"{wav} ({wav.stat().st_size if wav.exists() else 0} bytes)")
    check("app.terminal-input-lane", "terminal ready" in low)
    # router(escalate) + the brain's tool round(s). Two valid shapes
    # since v23's compound fall-through: 3 requests (router + tool round
    # + final round) or 2 requests (router + one round whose reply
    # carries the tool call AND the final answer -- the live 2027-01-02
    # verify run hit exactly this shape). "hello" is smalltalk: ZERO
    # model calls by design. Either way the brain lane REALLY served
    # the turn through the harness (>= 2 real Ollama requests).
    n_req = len(rec.requests) - before
    check("app.brain-turns-served", 2 <= n_req <= 3,
          f"{n_req} ollama requests (router + brain rounds)")
    check("app.mic-or-fallback-announced",
          "[mic]" in low or "listening" in low or "mic=off" in low)
    # the app's own latency log proves the tool round really dispatched
    import json as _json

    log = Path(env["DEXIWA_HOME"]) / "latency.jsonl"
    routes = []
    if log.is_file():
        routes = [_json.loads(line).get("route") for line in
                  log.read_text().splitlines() if line.strip()]
    check("app.latency-log-routes", "smalltalk" in routes and "llm" in routes,
          str(routes))
    tools_used = []
    if log.is_file():
        tools_used = [t for line in log.read_text().splitlines() if line.strip()
                      for t in _json.loads(line).get("tools", [])]
    check("app.tool-really-dispatched", "list_dir" in tools_used,
          str(tools_used))
    print(f"--- app output tail ---\n{out[-600:]}")


def main() -> int:
    stages = sys.argv[1:] or ["tts", "stt", "gui", "ollama", "app"]
    table = {"tts": e2e_tts, "stt": e2e_stt, "gui": e2e_gui,
             "ollama": e2e_ollama, "app": e2e_app}
    for stage in stages:
        table[stage]()
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n== {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed ==")
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
