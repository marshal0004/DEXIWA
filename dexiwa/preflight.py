"""The preflight: start every backend the hands need, before the cat wakes.

v22 (2027-01-01). THE LIVE LAW (the user's words): "when we run the main
dexiwa, with mic or no mic, it must automatically run those commands in
the background". The 2026-12-31/2027-01-01 live run proved the cost of
the old way: `[tools] UI-TARS island OFF — llama-server not answering`
-- the cat started with EYES (portal capture worked, look_at_screen
described the screen) but NO HANDS (uitars_click never registered), and
the brain walked into the dead AT-SPI lane for Firefox instead. The
server nobody started was the whole difference between "nothing works"
and the pixel-accurate hand that had already passed Levels 1-3.

What it starts (idempotent, never with sudo, never fatal -- the island
law: a failed preflight line degrades ONE lane, it never blocks the cat):

1. THE VLA HAND -- llama-server with the UI-TARS-2B GGUF + mmproj:
   discovery order: config paths (uitars_llama_bin / uitars_model_file /
   uitars_mmproj_file) > ~/llama/*/llama-server (newest mtime) > PATH;
   models from ~/models/ui-tars/*.gguf (mmproj*.gguf vs the rest).
   Spawned DETACHED (start_new_session, log to <data_dir>/logs/
   uitars-server.log) with the exact flags the v12.4.1 no-resize window
   requires (--image-min/max-tokens mirrored from the config), then
   health-polled until it answers /v1/models.

2. THE ELEMENT HANDS' BUS -- a11y_switch_on() (the v19 mimik #275
   lifecycle: flips ONLY an-off desktop, marker file, atexit restore;
   a screen-reader user's on-state is never touched). Apps started
   BEFORE the flip publish no tree -- the report says so honestly.

3. REPORTS (starts nothing): the ollama brain, the portal consent,
   ydotoold (only needed off-portal).

Escape hatches: --no-preflight on the command line, or
preflight_enabled=False in config.json. `python3 -m dexiwa.preflight`
runs the same flow standalone; `--dry` reports without spawning.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from .platform.uitars import uitars_available


def _log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(f"[preflight] {msg}", flush=True)


def _http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


# ------------------------------------------------------------------ the VLA hand


def discover_llama_bin(cfg, home: Path | None = None) -> str | None:
    """The llama-server binary: config path > newest ~/llama/*/llama-server
    > PATH. None when nothing runnable exists (the caller reports)."""
    configured = str(getattr(cfg, "uitars_llama_bin", "") or "").strip()
    if configured:
        path = Path(os.path.expanduser(configured))
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        return None  # configured but missing: an honest miss, not a glob
    home = Path(home) if home is not None else Path.home()
    candidates = [
        p for p in home.glob("llama*/**/llama-server")
        if p.is_file() and os.access(p, os.X_OK)
    ]
    if candidates:
        return str(max(candidates, key=lambda p: p.stat().st_mtime))
    return shutil.which("llama-server")


def discover_ui_tars_models(cfg, home: Path | None = None
                            ) -> tuple[str | None, str | None]:
    """(model.gguf, mmproj.gguf): config paths first, then
    ~/models/ui-tars/*.gguf (mmproj*.gguf is the projector, any other
    UI-TARS gguf is the model)."""
    home = Path(home) if home is not None else Path.home()
    model = mmproj = None
    configured_m = str(getattr(cfg, "uitars_model_file", "") or "").strip()
    configured_p = str(getattr(cfg, "uitars_mmproj_file", "") or "").strip()
    if configured_m:
        p = Path(os.path.expanduser(configured_m))
        model = str(p) if p.is_file() else None
    if configured_p:
        p = Path(os.path.expanduser(configured_p))
        mmproj = str(p) if p.is_file() else None
    if model is None or mmproj is None:
        ggufs = sorted(
            {p for p in (home / "models" / "ui-tars").glob("*.gguf")
             if p.is_file()}
        )
        for g in ggufs:
            if g.name.lower().startswith("mmproj"):
                mmproj = mmproj or str(g)
            else:
                model = model or str(g)
    return model, mmproj


def uitars_server_argv(cfg, llama_bin: str, model: str, mmproj: str
                       ) -> list[str]:
    """The exact llama-server command line (pure; tested):
    host/port parsed from uitars_url, the model alias the island probes
    with, and the #16842 no-resize window mirrored from the config."""
    parts = urlsplit(str(cfg.uitars_url or "http://127.0.0.1:8080/v1"))
    host = parts.hostname or "127.0.0.1"
    port = parts.port or 8080
    argv = [
        llama_bin,
        "-m", model,
        "--mmproj", mmproj,
        "--host", host,
        "--port", str(port),
        "--alias", str(getattr(cfg, "uitars_model", "ui-tars-2b")),
        "--image-min-tokens", str(getattr(cfg, "uitars_min_image_tokens", 1024)),
        "--image-max-tokens", str(getattr(cfg, "uitars_max_image_tokens", 1536)),
    ]
    extra = str(getattr(cfg, "uitars_server_extra_args", "") or "").strip()
    if extra:
        import shlex

        argv.extend(shlex.split(extra))
    return argv


def _vram_warning() -> str | None:
    """A soft heads-up when the card clearly cannot hold the ~2.5GB
    server next to what is already there. Informational only."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=False,
        )
        if done.returncode != 0 or not done.stdout.strip():
            return None
        free = int(done.stdout.strip().splitlines()[0])
        if free < 2600:
            return (f"only {free} MiB VRAM free -- the server needs ~2.5GB; "
                    "close GPU apps or let ollama spill to CPU")
    except Exception:
        pass
    return None


def ensure_uitars_server(cfg, *, spawn: bool = True, quiet: bool = False,
                         timeout_s: float | None = None,
                         popen=subprocess.Popen,
                         home: Path | None = None) -> tuple[bool, str]:
    """Idempotent: (True, note) when /v1/models answers when we return.
    Never raises -- the island law: a dead server degrades ONE tool."""
    url = str(getattr(cfg, "uitars_url", "") or "").strip()
    if not url:
        return False, "island disabled (uitars_url empty)"
    if uitars_available(url):
        return True, f"llama-server already answering at {url}"
    if not spawn:
        return False, f"llama-server NOT answering at {url} (dry run)"
    llama_bin = discover_llama_bin(cfg, home=home)
    model, mmproj = discover_ui_tars_models(cfg, home=home)
    if not llama_bin:
        return False, ("llama-server binary not found -- set uitars_llama_bin "
                       "in ~/.local/share/dexiwa/config.json "
                       "(e.g. ~/llama/llama-b13368/llama-server)")
    if not model or not mmproj:
        return False, ("UI-TARS gguf/mmproj not found -- set "
                       "uitars_model_file / uitars_mmproj_file in config.json "
                       "(expected under ~/models/ui-tars/)")
    warn = _vram_warning()
    if warn:
        _log(f"note: {warn}", quiet)
    argv = uitars_server_argv(cfg, llama_bin, model, mmproj)
    log_dir = Path(cfg.data_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "uitars-server.log"
    _log(f"starting llama-server (UI-TARS-2B VLA hand)... "
         f"log: {log_path}", quiet)
    try:
        with open(log_path, "ab") as log:
            proc = popen(argv, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, cwd=str(log_dir))
    except OSError as exc:
        return False, f"could not start llama-server: {exc}"
    budget = float(timeout_s if timeout_s is not None
                   else getattr(cfg, "uitars_start_timeout_s", 150.0))
    began = time.monotonic()
    while time.monotonic() - began < budget:
        if uitars_available(url, timeout=2.5):
            took = time.monotonic() - began
            _log(f"llama-server ready in {took:.0f}s "
                 f"(pid {proc.pid}) -- the VLA hand is armed", quiet)
            return True, f"started (pid {proc.pid}, {took:.0f}s)"
        if proc.poll() is not None:  # it died -- show why
            tail = ""
            try:
                tail = log_path.read_text(errors="replace")[-400:].strip()
            except OSError:
                pass
            return False, (f"llama-server exited immediately "
                           f"(code {getattr(proc, 'returncode', '?')}); "
                           f"log tail: {tail}")
        time.sleep(0.5)
    return False, (f"llama-server did not answer within {budget:.0f}s "
                   f"-- see {log_path}")


# ------------------------------------------------- the element hands' bus


def ensure_a11y(cfg, *, flip: bool = True, quiet: bool = False) -> str:
    """The v19 lifecycle through the same door the element lane uses.
    Returns a one-line status; never raises."""
    if not (flip and getattr(cfg, "preflight_a11y", True)):
        return "left alone (preflight_a11y=false)"
    try:
        from .platform.atspi import a11y_switch_on
    except Exception as exc:  # pragma: no cover - exotic installs
        return f"unavailable ({exc})"
    try:
        if a11y_switch_on():
            _log("a11y bus ON (we flipped it; restored at exit). Apps "
                 "started BEFORE now publish no tree -- restart Firefox "
                 "once and read_elements sees it", quiet)
            return "switched on (restore at exit)"
        return "already on or owned by a screen reader (untouched)"
    except Exception as exc:  # noqa: BLE001 - the report never crashes the cat
        return f"unavailable ({exc})"


# ------------------------------------------------------------- the reports


def _report_brain(cfg, quiet: bool) -> str:
    url = str(getattr(cfg, "ollama_url", "") or "").rstrip("/")
    if _http_ok(f"{url}/api/tags"):
        return f"ollama answering at {url}"
    return f"ollama NOT answering at {url} (the brain falls to cloud/local)"


def _report_portal(cfg, quiet: bool) -> str:
    try:
        from .platform.portal_input import portal_supported
    except Exception:  # pragma: no cover
        return "portal module unavailable"
    if portal_supported():
        token = Path(cfg.data_dir) / "portal_restore_token"
        state = "consent persisted" if token.is_file() \
            else "first use shows the one-time GNOME dialog"
        return f"portal eyes+hands supported ({state})"
    return "portal not supported here (not GNOME Wayland?)"


def _report_ydotool(quiet: bool) -> str:
    if shutil.which("ydotool") is None:
        return "ydotool not installed (only needed off-portal)"
    for sock in ("/run/ydotool-socket",
                 os.path.expanduser("~/.ydotool_socket"),
                 os.path.join(os.environ.get("XDG_RUNTIME_DIR", ""),
                              ".ydotool_socket")):
        if sock and os.path.exists(sock):
            return "ydotool daemon socket present"
    try:
        done = subprocess.run(["pgrep", "-x", "ydotoold"],
                              capture_output=True, timeout=2, check=False)
        if done.returncode == 0:
            return "ydotoold running"
    except Exception:
        pass
    return "ydotool installed but daemon down (portal path is primary)"


def run_preflight(cfg, *, spawn: bool = True, quiet: bool = False) -> dict:
    """The whole preflight. spawn=False (--check / --dry): report only."""
    report: dict = {}
    if not getattr(cfg, "preflight_enabled", True):
        _log("disabled (preflight_enabled=false)", quiet)
        return {"skipped": True}
    ok, note = ensure_uitars_server(cfg, spawn=spawn, quiet=quiet)
    report["uitars"] = (ok, note)
    _log(f"UI-TARS VLA hand: {note}", quiet)
    report["a11y"] = ensure_a11y(cfg, flip=spawn, quiet=quiet)
    _log(f"element-hands bus: {report['a11y']}", quiet)
    report["brain"] = _report_brain(cfg, quiet)
    _log(f"brain: {report['brain']}", quiet)
    report["portal"] = _report_portal(cfg, quiet)
    _log(f"eyes+hands: {report['portal']}", quiet)
    report["ydotool"] = _report_ydotool(quiet)
    _log(f"input fallback: {report['ydotool']}", quiet)
    return report


def main(argv: list[str] | None = None) -> int:
    argv = list(argv if argv is not None else [])
    from .config import get_config

    cfg = get_config()
    spawn = "--dry" not in argv
    report = run_preflight(cfg, spawn=spawn)
    if not report.get("skipped"):
        ok = bool(report.get("uitars", (False, ""))[0])
        print("preflight: " + ("READY" if ok else
                               "partial (see lines above; the cat still runs)"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
