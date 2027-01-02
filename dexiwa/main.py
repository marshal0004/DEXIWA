"""DEXIWA entrypoint: assemble agent + cat + mic loop.

Usage:
  dexiwa                  # GUI cat + microphone (terminal input if mic dead)
  dexiwa --no-mic          # GUI cat, terminal input only
  dexiwa --headless       # no GUI; type into terminal
  dexiwa --check          # environment self-check (ollama, tools, models)

The mic loop (sounddevice -> energy VAD -> faster-whisper -> agent) runs on
a worker thread and is started in GUI mode whenever the microphone opens;
otherwise it falls back to reading terminal input (if stdin is a tty). The core
is unchanged and stays testable without audio hardware.
"""

from __future__ import annotations

import os
import sys

from .agent import Agent
from .brain_router import BrainRouter, providers_from_env
from .cat import has_display
from .config import get_config, load_keys_env
from .convo import get_convo, init_convo
from .memory import Memory
from .ollama_client import OllamaClient, OllamaError
from .perception.vision import VisionLoop
from .tools.desktop import register_desktop_tools
from .tools.shell import register_shell_tools
from .tools.system import register_system_tools
from .tools.vision_tool import register_vision_tool


def detect_backend() -> str:
    import os

    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "headless"


def build_agent(cfg, speak_cb=None, confirm=None, status_cb=None,
                 fast_client=None):
    """Assemble the full agent. Pure wiring; safe to call headless."""
    # v8: the watchdog budget from config (cfg.brain_timeout_s, default 90)
    local = OllamaClient(cfg.ollama_url,
                          timeout=float(getattr(cfg, "brain_timeout_s", 90.0)))
    # v10: the cloud brain — free API providers with automatic failover
    # (Groq / Google AI Studio / Cloudflare Workers AI / OpenRouter / GLM /
    # MiniMax / any OpenAI-compatible endpoint), local Ollama as the LAST
    # resort. No API key in the env or keys.env -> the chain is empty and
    # the plain v9 local client is used, byte-for-byte the old behavior.
    cloud, use_local = providers_from_env(
        dict(os.environ),
        order=str(getattr(cfg, "brain_providers", "") or ""))
    if cloud:
        # v13: the free-tier guard's daily counters persist here so a
        # restart never resets the day ("dont cross limit at any how").
        import pathlib

        state_path = str(pathlib.Path(cfg.data_dir) / "brain_budget.json")
        client = BrainRouter(
            cloud, local=local if use_local else None,
            timeout=float(getattr(cfg, "brain_timeout_s", 90.0)),
            state_path=state_path,
            # v25 (the user's law, 2027-01-02): qwen3.5 is the PLANNER —
            # it never sees images. Image action = UI-TARS; image
            # analysis = the cloud vision line. cfg.local_vision restores
            # the old local-eyes fallback for fully-offline setups.
            local_vision=bool(getattr(cfg, "local_vision", False)),
            hard_down_s=float(getattr(cfg, "brain_hard_down_s", 6 * 3600.0)),
            # v27: the tool-result rounds plan on the local qwen3.5
            # first (the latency law -- [route] llm 28-40 s every live
            # turn); the final user-facing answer stays on the chain.
            local_tool_rounds=bool(getattr(
                cfg, "brain_local_tool_rounds", True)))
        print(f"[brain] cloud mode: {client.describe()}"
              + ("" if use_local else " (local ollama EXCLUDED)"))
        if not use_local:
            print("[brain] local fallback disabled by brain_providers order")
    else:
        client = local
    # v10: a remote/hosted Dexter server (wss://) needs its Bearer key;
    # DEXTER_API_KEY in the env wins over the config file field.
    if not str(getattr(cfg, "dexter_key", "") or "").strip():
        cfg.dexter_key = (os.environ.get("DEXTER_API_KEY") or "").strip()
    from .tools.registry import Registry

    registry = Registry()
    # v12.2: VisionLoop shares the brain's num_ctx (image tokens eat the
    # same context window; localdive _payload pattern).
    vision = VisionLoop(client, cfg.brain_model, cfg.vision_model,
                        num_ctx=int(getattr(cfg, "num_ctx", 8192) or 8192))
    # v9: dexter_url empty = the Dexter tools stay unregistered; the config
    # default is ws://127.0.0.1:8765/ws (the DeskDive worker's address).
    register_desktop_tools(
        registry, vision=vision,
        dexter_url=str(getattr(cfg, "dexter_url", "") or ""),
    )
    register_system_tools(registry)
    register_shell_tools(registry)
    # v12.4: the UI-TARS-2B VLA island -- registered ONLY when the
    # llama-server answers the health probe, so a missing/down server
    # costs the brain NOTHING (no schema, no error surface; the island
    # law: it can never break another lane). Start llama-server BEFORE
    # dexiwa to enable the pixel-accurate hand.
    try:
        from .tools.uitars_tools import register_uitars_tools
        register_uitars_tools(registry, cfg)
    except Exception as e:  # the cat must still boot without the island
        print(f"[tools] UI-TARS island unavailable: {e}")
    memory = Memory(cfg.memory_path)
    tts = None  # piper invoked by the caller-provided speak pipeline

    def _default_confirm(question: str) -> bool:
        answer = input(f"\n[confirm] {question} [y/N] ").strip().lower() == "y"
        get_convo().confirm(question, answer)
        return answer

    confirm = confirm or _default_confirm
    agent = Agent(cfg, client, registry, memory, tts, vision, confirm,
                  speak_cb=speak_cb, status_cb=status_cb,
                  # v13.1 F2: routing/slots stay on the LOCAL client even
                  # when the brain is the cloud chain (never spend quota on
                  # router calls; the fast lane survives cloud failover).
                  fast_client=fast_client if fast_client is not None else local)
    agent.set_backend(detect_backend())
    register_vision_tool(registry, agent)
    return agent


def speak_pipeline(cfg, blocking: bool = False):
    """Return a speak(text) that runs piper then plays via aplay/paplay.

    blocking=False (default): playback runs on a daemon thread so the
    agent loop NEVER waits for audio to finish — the cat keeps hearing
    while it meows (root cause 5 in PERFORMANCE.md).

    2026-12-25 v5: the piper VOICE is ensured on disk first (piper does NOT
    auto-download voices — live failure "Unable to find voice", the cat
    never talked). The voice lands in ~/.cache/dexiwa/models/piper with
    SHA-256 verification, 63 MB one-time; failures degrade to terminal
    print with a clear reason instead of silence.

    2026-12-25 v6: ECHO GUARD. Without AEC the microphone hears the cat's
    own voice; silero VAD opens a sentence on it and whisper hallucinates
    (live failure: Korean/Indonesian replies the cat gave to its own
    sounds). speak.set_mic(mic) wires the live listener in; while audio
    plays (plus ECHO_TAIL_S after) the mic stays muted, then the previous
    state is restored."""
    from .speech import ECHO_TAIL_S, PIPER_VOICE, PiperTTS, ensure_piper_voice, pick_player
    from .convo import get_convo

    def _progress(key, done, total):
        if total:
            print(f"\r[voice] downloading {key}: "
                  f"{done / 1048576:.0f}/{total / 1048576:.0f} MB",
                  end="", flush=True)
        else:
            print(f"\r[voice] downloading {key} ...", end="", flush=True)

    voice = str(getattr(cfg, "tts_voice", "") or "").strip()
    try:
        # voice: existing .onnx path -> used as-is; name -> ensured in cache
        from pathlib import Path as _Path

        if voice and _Path(voice).is_file():
            model = voice
        else:
            model = str(ensure_piper_voice(voice or PIPER_VOICE,
                                           progress=_progress))
            print(f"\n[voice] piper voice ready: {model}")
    except Exception as e:
        print(f"\n[voice] TTS degraded (no voice): {e}")
        model = voice or PIPER_VOICE  # piper may still find it by name

    tts = PiperTTS(model)
    player = pick_player()
    if player is None:
        print("[voice] no audio player found (aplay/paplay/pw-play/ffplay)")

    mic_box = {"mic": None}

    def _set_mic(mic) -> None:
        """Wire the live mic in so playback can mute it (echo guard)."""
        mic_box["mic"] = mic

    def _play(path: str):
        import subprocess
        import time as _t

        mic = mic_box["mic"]
        was_muted = bool(mic.muted) if mic is not None else None
        if mic is not None and not mic.muted:
            mic.muted = True
            get_convo().mic("muted (echo guard) while the cat talks")
        try:
            try:
                subprocess.Popen([player, path]).wait()
            except Exception:
                pass
            if ECHO_TAIL_S > 0:
                _t.sleep(ECHO_TAIL_S)
        finally:
            # a user-initiated mute survives; otherwise hearing resumes
            if mic is not None and not was_muted:
                mic.muted = False
                get_convo().mic("unmuted after playback")

    def speak(text: str):
        res = tts.speak(text)
        if not res.get("ok") or player is None:
            print(f"[dexiwa says] {text}")  # graceful fallback: text to terminal
            return
        if blocking:
            _play(res["path"])
        else:
            import threading

            threading.Thread(target=_play, args=(res["path"],), daemon=True).start()

    speak.set_mic = _set_mic  # type: ignore[attr-defined]
    return speak


def _module_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def run_check(cfg) -> int:
    """Environment self-check; exit 0 = ready."""
    import shutil

    from .speech import pick_player  # noqa: F401  (used in the player check)

    # v22: the preflight REPORT (dry -- --check never spawns servers)
    try:
        from .preflight import run_preflight

        report = run_preflight(cfg, spawn=False, quiet=True)
        for section in ("uitars", "a11y", "brain", "portal", "ydotool"):
            if section in report:
                value = report[section]
                text = value[1] if isinstance(value, tuple) else value
                print(f"[preflight] {section}: {text}")
    except Exception as exc:  # noqa: BLE001 - the check never crashes
        print(f"[preflight] report failed: {exc}")

    client = OllamaClient(cfg.ollama_url)
    ok = True
    print("== DEXIWA environment check ==")
    # ---- v10: the cloud brain (free API providers with failover) ----
    cloud, use_local = providers_from_env(
        dict(os.environ),
        order=str(getattr(cfg, "brain_providers", "") or ""))
    cloud_ok = False
    if cloud:
        import pathlib

        router = BrainRouter(
            cloud, local=None,
            timeout=min(30.0, float(getattr(cfg, "brain_timeout_s", 90.0))),
            state_path=str(pathlib.Path(cfg.data_dir) / "brain_budget.json"),
            hard_down_s=float(getattr(cfg, "brain_hard_down_s", 6 * 3600.0)))
        print(f"[ok] cloud brain: {router.describe()}")
        print(f"     vision line: {router.vision_line()}")
        caps = [f"{p.name}: " + ("rpm/rpd guarded" if p.budget else "uncapped")
                for p in cloud]
        print(f"     free-tier guard: {'; '.join(caps)}")
        try:
            # v13.1 F3: 512 (was 8) — gpt-oss spends a chunk of the budget
            # on internal reasoning BEFORE the answer; num_predict=8 cut the
            # probe off mid-think and the --check reported a cloud brain
            # that was actually alive as dead.
            msg = router.chat(
                "check", [{"role": "user", "content": "Reply with exactly one word: ok"}],
                options={"num_predict": 512})
            print(f"[ok] cloud brain replied: {str(msg.get('content', ''))[:40]}")
            cloud_ok = True
        except OllamaError as e:
            print(f"[!!] every cloud provider failed: {str(e)[:160]}")
            ok = False
    else:
        print("[info] cloud brain OFF (no API key in env or keys.env) — local ollama only")
    if client.is_alive():
        print(f"[ok] Ollama at {cfg.ollama_url}")
        try:
            models = client.list_models()
            print(f"     models: {', '.join(models) or '(none!)'}")
            if cfg.brain_model not in models and not cloud_ok:
                print(f"[!!] brain model '{cfg.brain_model}' NOT pulled (ollama pull {cfg.brain_model})")
                ok = False
            elif cfg.brain_model not in models:
                print(f"[info] local model '{cfg.brain_model}' absent — cloud brain is the planner,"
                      f" local is only the offline fallback")
            if cfg.vision_model not in models and not any(p.vision_model for p in cloud):
                print(f"[warn] vision model '{cfg.vision_model}' missing and no cloud vision model —"
                      f" the eyes will fail (ollama pull {cfg.vision_model}")
        except OllamaError as e:
            print(f"[!!] tags failed: {e}")
            ok = False
    elif cloud_ok:
        print(f"[info] Ollama not reachable at {cfg.ollama_url} — fine in cloud mode")
    else:
        print(f"[!!] Ollama NOT reachable at {cfg.ollama_url} (start it: ollama serve)")
        ok = False
    for tool, why in [
        ("piper", "TTS voice"),
        ("sherpa-onnx", "STT+VAD (pip package, CPU-only)"),
        ("sounddevice", "microphone capture (pip package)"),
        ("python-xlib", "in-process X11 input/windows (pip package)"),
        ("pynput", "in-process input backend (pip package)"),
        ("mss", "fast screenshots (pip package)"),
        ("grim", "compositor screenshots on Wayland (Hyprland/sway)"),
        ("ydotool", "keyboard/mouse into native Wayland apps (needs ydotoold)"),
        ("scrot", "screenshots fallback (X11)"),
        ("aplay/paplay/pw-play/ffplay", "audio playback for the voice"),
    ]:
        if tool in ("sherpa-onnx", "sounddevice", "python-xlib", "pynput", "mss"):
            present = _module_available({
                "sherpa-onnx": "sherpa_onnx",
                "sounddevice": "sounddevice",
                "python-xlib": "Xlib",
                "pynput": "pynput",
                "mss": "mss",
            }[tool])
        elif tool == "aplay/paplay/pw-play/ffplay":
            present = pick_player() is not None
        else:
            present = shutil.which(tool) is not None
        mark = "ok" if present else "missing"
        print(f"[{mark}] {tool} ({why})")
    backend = detect_backend()
    print(f"[info] session backend: {backend}")
    if backend == "wayland":
        # v12.4.3: the grim/ydotool advice is for compositors WITHOUT the
        # GNOME portal. On GNOME Wayland the portal IS the eyes+hands --
        # the 2026-12-28 --check told the user to install grim while the
        # very next lines proved the portal capture live.
        try:
            from .platform.portal_input import portal_supported

            portal_ok = portal_supported()
        except Exception:
            portal_ok = False
        if portal_ok:
            print("[info] Wayland: eyes+hands run through the GNOME portal "
                  "(ScreenCast + RemoteDesktop); grim/ydotool NOT needed")
        else:
            print("[info] Wayland: the eyes need grim, the hands need ydotool:")
            print("       sudo pacman -S grim ydotool && systemctl --user enable --now ydotoold")
    # ---- v11: the element hands (AT-SPI) + the echo/STT hygiene ----
    try:
        from .platform import atspi as _atspi

        if _atspi.AtspiHands.available():
            print("[ok] element hands: AT-SPI binding live "
                  "(read_elements / click_element / type_into_element)")
        else:
            print("[info] element hands OFF — the AT-SPI binding does not "
                  "import in THIS python. On Arch: sudo pacman -S "
                  "at-spi2-core python-gobject (system python only); under "
                  "pyenv/venv the system gi is INVISIBLE — run instead: "
                  "pip install PyGObject (needs sudo pacman -S "
                  "gobject-introspection glib2-devel). Then gsettings set "
                  "org.gnome.desktop.interface toolkit-accessibility true "
                  "and restart the apps. Clicks meanwhile: uitars_click.")
    except Exception:
        pass
    print(f"[info] echo guard: {'on' if getattr(cfg, 'echo_guard', True) else 'off'}; "
          f"VAD threshold {getattr(cfg, 'stt_vad_threshold', 0.42)} "
          f"(stt_* knobs in config.json tune the ears)")
    from . import platform
    act = platform.actuator() if platform is not None else None
    if act is not None:
        name = getattr(getattr(act, "backend", None), "name", "xtest")
        print(f"[ok] actuator live via {name} (in-process input control)")
    scr = platform.screen() if platform is not None else None
    if scr is not None:
        # F4 (2026-12-28): a check that never exercises the real path is a
        # green lie -- the v12.3 env check only CONSTRUCTED the screen
        # class and printed "[ok] capture live via WaylandScreen" while
        # every real capture was dead (grim: no wlr-screencopy on GNOME;
        # gnome-screenshot/spectacle not installed; mss: blank XWayland
        # root). DONOR: localdive tests/desktop/run.py -- verify the REAL
        # effect, never the constructor. Capture ONE frame and prove it
        # carries information.
        try:
            shot = scr.capture()
            from .platform.screen import is_blank
            if is_blank(shot.image):
                print(f"[!!] capture via {type(scr).__name__} returned a "
                      "BLANK frame (locked screen?)")
                ok = False
            else:
                print(f"[ok] capture live via {type(scr).__name__} — a REAL "
                      f"frame: {shot.image.width}x{shot.image.height}, "
                      f"origin={shot.origin}, scale={shot.scale:.2f}")
        except Exception as e:
            print(f"[!!] capture FAILED via {type(scr).__name__}: {e}")
            ok = False
    else:
        print("[!!] no capture backend available on this machine")
        ok = False
    # v12.4: the UI-TARS island -- report its state honestly too (a
    # configured-but-dead llama-server is a warning, not a failure: the
    # island unregisters itself and the cat keeps its other hands)
    uitars_url = str(getattr(cfg, "uitars_url", "") or "").strip()
    if uitars_url:
        try:
            from .platform.uitars import uitars_available
            if uitars_available(uitars_url):
                print(f"[ok] UI-TARS VLA island: llama-server answering at "
                      f"{uitars_url}")
            else:
                print(f"[info] UI-TARS island OFF — llama-server not "
                      f"answering at {uitars_url} (uitars_click stays "
                      "unregistered; the other hands are unaffected)")
        except Exception as e:
            print(f"[info] UI-TARS island probe failed: {e}")
    print("== done ==")
    return 0 if ok else 1


def run_terminal(agent) -> int:
    print("DEXIWA headless. Type requests (empty line = quit, 'reset' = clear memory).")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            return 0
        if line == "reset":
            agent.reset()
            print("history cleared")
            continue
        get_convo().you(line, "typed")
        res = agent.handle(line)
        get_convo().cat(res["spoken"])
        print(f"dexiwa> {res['spoken']}")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # v13: keys.env -> os.environ BEFORE anything reads the env (config,
    # build_agent, --check). Exported vars always win over the file.
    loaded_keys = load_keys_env()
    cfg = get_config()
    # v19: heal an accessibility leftover at entry (mimik #275's crash
    # recovery): a killed element-lane run can leave
    # org.a11y.Status.IsEnabled=true behind, and every later Qt app (this
    # cat included) then loads its at-spi bridge and can block at startup.
    # Cheap no-op without our marker; never touches a screen-reader user's
    # state. run_gui repeats it before Qt for direct callers.
    try:
        from .platform.atspi import a11y_restore

        a11y_restore()
    except Exception:
        pass
    if "--check" in argv:
        return run_check(cfg)
    # v22: the preflight -- every backend the hands need, started WITH the
    # cat (the user's law: mic or --no-mic, never a manual pre-step). The
    # 2027-01-01 live run had eyes but no hands because nobody started
    # llama-server; now it is discovery + spawn + health-wait, in the
    # background, before the tools register. --no-preflight escapes.
    if "--no-preflight" not in argv \
            and getattr(cfg, "preflight_enabled", True):
        from .preflight import run_preflight

        run_preflight(cfg)
    headless = "--headless" in argv or not has_display()
    # v7: the conversation log — everything the cat hears/thinks/does/says,
    # to conversation.txt in the current directory AND (for the previously
    # invisible events) the terminal.
    convo = init_convo(cfg)
    if loaded_keys:
        for key_file in loaded_keys:
            convo.sys(f"brain keys loaded from {key_file} (gitignored; env vars still win)")
    _cloud, _ = providers_from_env(
        dict(os.environ),
        order=str(getattr(cfg, "brain_providers", "") or ""))
    cloud_note = ("on (" + ", ".join(p.name for p in _cloud) + ")") if _cloud else "off"
    convo.sys(
        f"dexiwa starting: backend={detect_backend()} brain={cfg.brain_model} "
        f"cloud={cloud_note} "
        f"mic={'off' if '--no-mic' in argv else 'on'} "
        f"headless={headless}"
    )
    speak = speak_pipeline(cfg)

    def status(msg: str):
        print(f"\r{msg}", flush=True)

    agent = build_agent(cfg, speak_cb=speak, status_cb=status)

    if headless:
        return run_terminal(agent)

    from .cat import run_gui

    return run_gui(agent, cfg, use_mic="--no-mic" not in argv)


if __name__ == "__main__":
    raise SystemExit(main())
