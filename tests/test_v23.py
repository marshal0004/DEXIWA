"""v23 — three live bugs from the 2027-01-01 session, pinned.

THE LIVE LOG (the user's box, running v22):
1. "open firefox and search for arch linux wallpaper" -> [route] decision
   on open_app ONLY -> the search half silently dropped ("it can only
   open apps"). THE THIRD session in a row with this exact shape: the
   small router acts on verb #1 and returns; prompts never stopped it.
2. "click the search box" -> groq "stream failed: stream watchdog" -> the
   turn burned up to a 90 s stall before failover, and 60 s later groq
   was retried again on the NEXT turn. groq's edge WAF (error 1010) is a
   per-IP ban: it does not heal in 60 s. It must park for hours.
3. The user's own law: "commands that need to be run before the main
   dexiwa running like llama server ... accessibility and ydotool or any
   other commands must be run automatically" -- v22 started llama-server
   and the a11y bus; ollama serve and ydotoold were still REPORT-only.

The fixes under test (all deterministic, offline):
- decision.is_compound_request: the chained sentences from the three live
  sessions escalate; non-compound requests keep the fast lane;
- BrainRouter._fail: 403/401/watchdog-class reasons park the provider for
  hours (config brain_hard_down_s); 429-class keeps the 60 s cooldown;
  hard_down_s=0 preserves the old behavior exactly;
- preflight.ensure_ollama_brain / ensure_ydotoold: spawn when down,
  idempotent when up, honest when the binary/permissions are missing.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from dexiwa.decision import is_compound_request
from dexiwa.brain_router import BrainRouter, CloudProvider


# ------------------------------------------------- 1. the compound rule

@pytest.mark.parametrize("text", [
    "open firefox and search for arch linux wallpaper",     # 2027-01-01
    "open firefox then search in searchbar youtube.com",    # 2026-12-31
    "open firefox then type youtube",                       # 2026-12-31
    "open chrome and search youtube",                       # RC-2 lineage
    "open firefox and click the search box",
    "click the search box and type hello",
    "open notepad and type a poem",                         # chained: plan
    "create a new hello.txt file here and open it",
    "scroll down and then click the next link",
    "open firefox and search for arch linux wallpaper and pause",
])
def test_compound_requests_escalate(text):
    assert is_compound_request(text) is True


@pytest.mark.parametrize("text", [
    "open firefox",                     # the single verb the fast lane owns
    "open firefox and youtube",         # "youtube" is not a verb: no plan
    "what is my battery",
    "set volume to 30",
    "battery and volume status",        # two nouns, zero verbs: not chained
    "hello",
    "open the app store",
    "",
    "meow",
])
def test_non_compound_stay_fast(text):
    assert is_compound_request(text) is False


def test_compound_rule_never_raises():
    assert is_compound_request(None) is False
    assert is_compound_request(12345) is False


def test_decide_escalates_compound_before_any_model_call(monkeypatch):
    """The rule fires BEFORE the router model is ever woken (the whole
    point: no prompt hope, and no wasted 0.5B call on a chained plan)."""
    from dexiwa.decision import DecisionRouter

    class Boom:
        def chat(self, *a, **k):
            raise AssertionError("the model must never be called")

    router = DecisionRouter(Boom(), "tiny", _registry(), enabled=True)
    out = router.decide("open firefox then search for arch linux wallpaper")
    assert out["route"] == "escalate"
    assert out["reason"] == "compound_request_brain_loop"
    assert out["needs"] == ["llm"]


def _registry():
    from dexiwa.tools.registry import Registry

    reg = Registry()
    try:
        from dexiwa.tools.system import register_system_tools

        register_system_tools(reg)
    except Exception:
        pass
    return reg


# ------------------------------------------------- 2. the hard-down rule

def _provider(name="groq"):
    return CloudProvider(
        name=name, base="https://api.groq.com/openai/v1", key="k",
        model="m", vision_model="")


def _router(**kw):
    return BrainRouter([_provider()], local=None, **kw)


def test_waf_403_parks_for_hours():
    r = _router()
    before = time.monotonic()
    r._fail(r.providers[0], "HTTP 403: error code: 1010")
    parked = r.providers[0].down_until - before
    assert parked > 5 * 3600, parked


def test_stream_watchdog_parks_for_hours():
    """The exact live string: 'stream failed: stream watchdog'."""
    r = _router()
    before = time.monotonic()
    r._fail(r.providers[0], "stream failed: stream watchdog")
    assert r.providers[0].down_until - before > 5 * 3600


def test_soft_429_keeps_the_short_cooldown():
    r = _router(cooldown_s=60.0)
    r._fail(r.providers[0], "HTTP 429: rate limited", cooldown_s=42.0)
    before = time.monotonic()
    assert r.providers[0].down_until - before <= 45.0


def test_chain_skips_a_hard_downed_provider():
    r = _router()
    r._fail(r.providers[0], "HTTP 403: error code: 1010")
    # images=True also skips nothing vision-capable anyway; plain call:
    assert r._chain(False) == []          # only provider is parked


def test_hard_down_disabled_keeps_old_behavior():
    r = _router(hard_down_s=0)
    before = time.monotonic()
    r._fail(r.providers[0], "HTTP 403: error code: 1010")
    assert r.providers[0].down_until - before <= 65.0


def test_explicit_hint_does_not_shorten_a_hard_park():
    """A hard failure parks for hours even when a hint is offered: groq's
    403 carries no useful Retry-After, and honoring a small hint on a WAF
    ban would resurrect the dead weight the rule exists to kill."""
    r = _router()
    r._fail(r.providers[0], "HTTP 403: banned", cooldown_s=120.0)
    before = time.monotonic()
    assert r.providers[0].down_until - before > 5 * 3600


# ------------------------------------------------- 3. the preflight growth

class _Cfg:
    """The exact config surface the new ensure_* functions read."""

    def __init__(self, tmp_path: Path):
        self.ollama_url = "http://127.0.0.1:11117"
        self.data_dir = str(tmp_path)
        self.preflight_ollama = True
        self.preflight_ydotoold = True
        self.ollama_start_timeout_s = 3.0


class _Popen:
    """Fake Popen: records argv, never dies, socket appears instantly."""

    def __init__(self, argv, **kw):
        self.argv = list(argv)
        self.pid = 4242
        _Popen.last = self

    def poll(self):
        return None


def test_ensure_ollama_brain_spawns_when_down(tmp_path, monkeypatch):
    from dexiwa import preflight as pf

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(pf, "_http_ok", lambda url, timeout=2.0: False)
    monkeypatch.setattr(pf, "discover_ollama_bin",
                        lambda home=None: "/usr/bin/ollama")
    ok, note = pf.ensure_ollama_brain(
        cfg, spawn=True, quiet=True, popen=_Popen, timeout_s=0.2,
        home=tmp_path)
    # the fake _http_ok stays False -> the poll times out, BUT the spawn
    # itself must have happened with the exact argv
    assert ok is False
    assert _Popen.last.argv == ["/usr/bin/ollama", "serve"]
    assert (tmp_path / "logs" / "ollama.log").exists()


def test_ensure_ollama_brain_poll_turns_ok(tmp_path, monkeypatch):
    from dexiwa import preflight as pf

    cfg = _Cfg(tmp_path)
    state = {"up": False}
    monkeypatch.setattr(pf, "discover_ollama_bin",
                        lambda home=None: "/usr/bin/ollama")

    def fake_ok(url, timeout=2.0):
        return state["up"]

    monkeypatch.setattr(pf, "_http_ok", fake_ok)
    calls = {"n": 0}

    class _PopenTurnsOk(_Popen):
        def poll(self):
            calls["n"] += 1
            if calls["n"] >= 2:
                state["up"] = True
            return None

    ok, note = pf.ensure_ollama_brain(
        cfg, spawn=True, quiet=True, popen=_PopenTurnsOk, timeout_s=5.0,
        home=tmp_path)
    assert ok is True
    assert "pid 4242" in note


def test_ensure_ollama_brain_idempotent_when_up(tmp_path, monkeypatch):
    from dexiwa import preflight as pf

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(pf, "_http_ok", lambda url, timeout=2.0: True)
    ok, note = pf.ensure_ollama_brain(cfg, spawn=True, quiet=True)
    assert ok is True
    assert "already answering" in note


def test_ensure_ollama_brain_honest_without_binary(tmp_path, monkeypatch):
    from dexiwa import preflight as pf

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(pf, "_http_ok", lambda url, timeout=2.0: False)
    monkeypatch.setattr(pf, "discover_ollama_bin", lambda home=None: None)
    ok, note = pf.ensure_ollama_brain(cfg, spawn=True, quiet=True)
    assert ok is False
    assert "no binary" in note


def test_discover_ollama_bin_prefers_path(monkeypatch, tmp_path):
    from dexiwa import preflight as pf

    monkeypatch.setattr(pf.shutil, "which", lambda n: "/usr/bin/ollama")
    assert pf.discover_ollama_bin(home=tmp_path) == "/usr/bin/ollama"
    monkeypatch.setattr(pf.shutil, "which", lambda n: None)
    fake = tmp_path / ".local" / "bin" / "ollama"
    fake.parent.mkdir(parents=True)
    fake.write_bytes(b"")
    fake.chmod(0o755)
    assert pf.discover_ollama_bin(home=tmp_path) == str(fake)


def test_ensure_ydotoold_spawns_with_the_checked_socket(
        tmp_path, monkeypatch):
    from dexiwa import preflight as pf

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(pf.shutil, "which",
                        lambda n: "/usr/bin/ydotoold" if n == "ydotoold"
                        else None)
    monkeypatch.setattr(pf.os.path, "exists", lambda p: str(p) == "GONE")
    monkeypatch.setattr(pf.subprocess, "run", lambda *a, **k: type(
        "R", (), {"returncode": 1})())
    created = {"path": None}

    class _PopenSock(_Popen):
        def __init__(self, argv, **kw):
            super().__init__(argv, **kw)
            created["path"] = "SOCKET"

    # os.path.exists is monkeypatched to False; patch the settle loop's
    # check instead by making exists true only for our socket AFTER spawn
    monkeypatch.setattr(pf.os.path, "exists",
                        lambda p: created["path"] == "SOCKET"
                        and "ydotool_socket" in str(p))
    ok, note = pf.ensure_ydotoold(
        cfg, spawn=True, quiet=True, popen=_PopenSock,
        env={"XDG_RUNTIME_DIR": str(tmp_path)})
    assert ok is True
    assert str(tmp_path) in _Popen.last.argv[-1]
    assert _Popen.last.argv[-2] == "--socket-path"


def test_ensure_ydotoold_idempotent_when_socket_present(
        tmp_path, monkeypatch):
    from dexiwa import preflight as pf

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(pf.shutil, "which", lambda n: "/usr/bin/ydotool")
    monkeypatch.setattr(pf.os.path, "exists",
                        lambda p: str(p) == "/run/ydotool-socket")
    ok, note = pf.ensure_ydotoold(cfg, spawn=True, quiet=True)
    assert ok is True
    assert "socket present" in note


def test_run_preflight_starts_all_backends(tmp_path, monkeypatch):
    from dexiwa import preflight as pf

    cfg = _Cfg(tmp_path)
    monkeypatch.setattr(pf, "ensure_uitars_server",
                        lambda *a, **k: (True, "already answering"))
    monkeypatch.setattr(pf, "ensure_ollama_brain",
                        lambda c, **k: (True, "ollama started"))
    monkeypatch.setattr(pf, "ensure_ydotoold",
                       lambda c, **k: (True, "ydotoold started"))
    monkeypatch.setattr(pf, "ensure_a11y", lambda *a, **k: "switched on")
    monkeypatch.setattr(pf, "_report_portal", lambda *a, **k: "portal ok")
    report = pf.run_preflight(cfg, spawn=True, quiet=True)
    assert report["brain"] == "ollama started"
    assert report["ydotool"] == "ydotoold started"
    assert report["a11y"] == "switched on"
    assert report["uitars"] == (True, "already answering")
