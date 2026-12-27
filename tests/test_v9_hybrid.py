"""Contract tests for the v9 hybrid rebuild (2026-12-27).

The hybrid, each piece ported from the best reference repo:
1. EARS: freefall src/freefall/audio/utterance.py clean_transcript —
   "(coughing)"/"[BLANK_AUDIO]"/"♪" die before any lane; dictated
   brackets ("search for (2024) revenue") survive; stop words cancel.
2. SEARCH: benson resolveDirectSearchURL templates + jiwa search()
   utterance shapes -> tools/websearch.py + the fastpath rule — the
   "always just opens youtube in chrome" bug.
3. HANDS: the GNOME portal backend (vendored opensky gnome-portal.py
   client side) — JSON+bytes framing against a real helper subprocess;
   /run/ydotool-socket first-checked (the Arch live root cause).
4. DEXTER: platform/dexter.py — the v106 binary MessagePack protocol
   against a REAL loopback websocket server (DeskDive engine/dexter
   contract): handshake, view, warmup, session, instruction, obs with
   JPEG bin payloads, actions bursts with play thresholds, session_end,
   and the warm-socket reuse.
5. CONFIG: qwen3.5:2b brain (the user's swap), dexter_url, web_browser.
"""

import json
import sys
import threading
import time

import pytest

from dexiwa.config import Config, get_config

# ------------------------------------------------------------------ ears --

from dexiwa.voice.utterance import clean_transcript, is_stop


class TestCleanTranscript:
    def test_noise_only_transcripts_die(self):
        assert clean_transcript("(coughing)") == ""
        assert clean_transcript("(crashing)") == ""
        assert clean_transcript("[BLANK_AUDIO]") == ""
        assert clean_transcript("♪") == ""
        assert clean_transcript("[ Silence ]") == ""
        assert clean_transcript("") == ""

    def test_noise_strips_from_real_speech(self):
        assert clean_transcript("hello (coughing) world") == "hello world"
        assert clean_transcript("(coughing) open firefox") == "open firefox"

    def test_dictated_brackets_survive(self):
        # the freefall rule: a word in brackets the user actually SAID
        assert clean_transcript("search for (2024) revenue") == "search for (2024) revenue"
        assert clean_transcript("translate (hello)") == "translate (hello)"

    def test_whitespace_collapsed(self):
        assert clean_transcript("  search   the    web  ") == "search the web"

    def test_unknown_bracket_words_kept(self):
        # not in the tag list = kept (conservative: dropping is worse)
        assert "(elephant) roar" == clean_transcript("(elephant) roar")


class TestIsStop:
    @pytest.mark.parametrize("phrase", ["stop", "Stop.", "stop, stop", "arrête", "停止", "hey dexiwa stop"])
    def test_stop_words(self, phrase):
        assert is_stop(phrase) is True

    @pytest.mark.parametrize("phrase", ["stop the timer", "search stop motion", "open stopforum.org"])
    def test_non_stop_phrases(self, phrase):
        assert is_stop(phrase) is False

    def test_cleared_throat_stop(self):
        assert is_stop("(clears throat) Stop.") is True


class TestAgentNoiseGate:
    def _agent(self, script, tmp_path):
        from dexiwa.agent import Agent
        from dexiwa.ollama_client import OllamaClient
        from dexiwa.memory import Memory
        from dexiwa.tools.registry import Registry

        class FakeOllama:
            def __init__(self):
                self.calls = []

            def __call__(self, url, body):
                self.calls.append((url, body))
                return {"message": {"role": "assistant", "content": "meow"}, "done": True}

        class FakeStream:
            def __init__(self, fake):
                self.fake = fake

            def __call__(self, url, body):
                self.fake.calls.append((url, body))
                yield {"message": {"role": "assistant", "content": "meow"}, "done": True}

        fake = FakeOllama()
        client = OllamaClient("http://127.0.0.1:11434", request=fake,
                              stream_request=FakeStream(fake))
        cfg = get_config(env={"DEXIWA_HOME": str(tmp_path)})
        registry = Registry()
        spoke = []
        return Agent(cfg, client, registry, Memory(str(tmp_path / "m.json")),
                     tts=None, vision=None, confirm=lambda q: True,
                     speak_cb=spoke.append), fake, spoke

    def test_noise_never_reaches_the_brain(self, tmp_path):
        agent, fake, spoke = self._agent([], tmp_path)
        result = agent.handle("(coughing)")
        assert result["route"] == "noise"
        assert result["spoken"] == ""
        assert fake.calls == []  # zero model calls paid
        assert spoke == []

    def test_cleaned_text_reaches_the_brain(self, tmp_path):
        agent, fake, spoke = self._agent([], tmp_path)
        agent.handle("hello (coughing) world")
        assert fake.calls  # the brain answered real words


# ---------------------------------------------------------------- search --

from dexiwa.tools.websearch import ENGINES, parse_search


class TestParseSearch:
    def test_plain_search(self):
        hit = parse_search("search arch linux")
        assert hit["engine"] == "google"
        assert hit["query"] == "arch linux"
        assert hit["url"] == "https://www.google.com/search?q=arch+linux"

    def test_reversed_engine(self):
        hit = parse_search("search lofi beats on youtube")
        assert hit["engine"] == "youtube"
        assert hit["query"] == "lofi beats"
        assert hit["url"].startswith("https://www.youtube.com/results?search_query=lofi+beats")

    def test_engine_first(self):
        assert parse_search("google rust book")["engine"] == "google"
        assert parse_search("youtube cat videos")["engine"] == "youtube"
        assert parse_search("ddg privacy tools")["engine"] == "duckduckgo"

    def test_benson_prefix_shape(self):
        hit = parse_search("go to google and search for arch linux")
        assert hit["engine"] == "google"
        assert hit["query"] == "arch linux"

    def test_look_up(self):
        assert parse_search("look up pacman hooks")["query"] == "pacman hooks"

    def test_not_a_search(self):
        assert parse_search("open firefox") is None
        assert parse_search("") is None
        assert parse_search("hello") is None

    def test_encoding_is_safe(self):
        hit = parse_search("search a & b = c")
        assert hit["url"].endswith("a+%26+b+%3D+c")
        assert "&" not in hit["url"].split("?q=")[1]  # no raw & = # ? in query

    def test_trailing_politeness(self):
        assert parse_search("search arch linux please")["query"] == "arch linux"


class TestFastpathSearchRule:
    def test_search_routes_to_web_search_instantly(self):
        from dexiwa.fastpath import match

        hit = match("search arch linux on google")
        assert hit is not None and hit["tool"] == "web_search"
        # v12.3 (localdive donor, commands.py:796 _search): the grammar
        # passes the CLEAN query; the verb never rides inside it. The
        # engine still parses from the tail ("X on google").
        assert hit["args"]["query"] == "arch linux on google"
        assert "engine" not in hit["args"]
        hit = match("google pacman hooks")
        assert hit is not None and hit["tool"] == "web_search"
        # engine-first shapes carry the engine in its own slot
        assert hit["args"] == {"query": "pacman hooks", "engine": "google"}
        hit = match("youtube lofi")
        assert hit is not None and hit["tool"] == "web_search"
        assert hit["args"] == {"query": "lofi", "engine": "youtube"}

    def test_search_verb_never_leaks_into_the_query(self):
        from dexiwa.fastpath import match

        # live 2026-12-27: the tool log showed
        # web_search({'query': 'search youtube in firefox now'})
        hit = match("search youtube in firefox now")
        assert hit is not None and hit["tool"] == "web_search"
        assert not hit["args"]["query"].startswith("search")
        assert hit["args"]["query"] == "youtube in firefox now"
        # politeness/trailer stripping still happens downstream
        hit = match("search for arch linux wallpapers please")
        assert hit["args"]["query"] == "arch linux wallpapers please"
        hit = match("look up pacman hooks")
        assert hit["args"]["query"] == "pacman hooks"
        hit = match("ddg privacy tools")
        assert hit["args"] == {"query": "privacy tools", "engine": "duckduckgo"}

    def test_fastpath_args_still_land_the_right_engine_url(self, monkeypatch):
        from dexiwa.fastpath import match
        from dexiwa.tools.websearch import ENGINES, web_search

        opened = []

        def fake_open(ctx, args):
            opened.append(args)
            return {"ok": True, "url": args["url"], "browser": args.get("browser", "")}

        monkeypatch.setattr("dexiwa.tools.desktop.open_url", fake_open)

        class Ctx:
            state = {}

        # end-to-end: fastpath args -> web_search() -> engine URL. The verb
        # split must not lose the engine or the search terms.
        for text, engine, terms in (
            ("search arch linux on google", "google", "arch linux"),
            ("google pacman hooks", "google", "pacman hooks"),
            ("youtube lofi", "youtube", "lofi"),
            ("search youtube in firefox now", "youtube", "in firefox"),
            ("search lofi beats on youtube", "youtube", "lofi beats"),
        ):
            hit = match(text)
            assert hit is not None, text
            res = web_search(Ctx(), dict(hit["args"]))
            assert res.get("ok"), (text, res)
            assert res["engine"] == engine, text
            assert res["query"] == terms, text
            assert res["url"] == ENGINES[engine] + terms.replace(" ", "+"), text
        assert len(opened) == 5

    def test_multi_step_search_escalates_to_the_brain(self):
        from dexiwa.fastpath import match

        # "open chrome and search youtube" is a plan, not a lane hit
        assert match("open chrome and search youtube") is None


class TestWebSearchTool:
    def test_opens_engine_url_in_named_browser(self, monkeypatch):
        opened = []

        def fake_open(ctx, args):
            opened.append(args)
            return {"ok": True, "url": args["url"], "browser": args.get("browser", "")}

        monkeypatch.setattr("dexiwa.tools.desktop.open_url", fake_open)

        from dexiwa.tools.websearch import web_search

        class Ctx:
            state = {"web_browser": "firefox"}
            run = staticmethod(lambda cmd: (0, "", ""))
            spawn = None
            confirm = staticmethod(lambda q: True)
            backend = "wayland"

        res = web_search(Ctx(), {"query": "arch linux on google"})
        assert res["ok"] is True
        assert res["engine"] == "google"
        assert res["query"] == "arch linux"
        assert opened[0]["url"] == "https://www.google.com/search?q=arch+linux"
        assert opened[0]["browser"] == "firefox"  # the RIGHT browser, not chromium

    def test_unnamed_browser_uses_configured_default(self, monkeypatch):
        opened = []
        monkeypatch.setattr(
            "dexiwa.tools.desktop.open_url",
            lambda ctx, args: opened.append(args) or {"ok": True, "url": args["url"]},
        )
        from dexiwa.tools.websearch import web_search

        class Ctx:
            state = {"web_browser": ""}  # "" -> xdg-open default
            run = staticmethod(lambda cmd: (0, "", ""))
            spawn = None
            confirm = staticmethod(lambda q: True)
            backend = "wayland"

        res = web_search(Ctx(), {"query": "pacman hooks"})
        assert res["ok"] is True
        assert "browser" not in opened[0] or opened[0].get("browser") in (None, "")

    def test_registered_with_schema(self):
        from dexiwa.tools.desktop import register_desktop_tools
        from dexiwa.tools.registry import Registry

        reg = Registry()
        register_desktop_tools(reg)
        assert "web_search" in reg.tools
        assert "query" in reg.tools["web_search"].schema["properties"]


# ----------------------------------------------------------------- hands --

class TestYdotoolSocketList:
    def test_run_ydotool_socket_first_checked(self):
        from dexiwa.platform.wayland_input import ydotool_sockets

        sockets = ydotool_sockets({"YDOTOOL_SOCKET": "/custom.sock"})
        assert sockets[0] == "/custom.sock"  # explicit env always wins
        sockets = ydotool_sockets({})
        assert sockets[0] == "/run/ydotool-socket"  # ydotool >= 1.0 (Arch)

    def test_portal_env_and_keysyms(self):
        from dexiwa.platform.portal_input import KEYSYMS, is_gnome_wayland

        assert KEYSYMS["ctrl"] == 0xFFE3
        assert KEYSYMS["enter"] == 0xFF0D
        assert KEYSYMS["win"] == 0xFFEB
        assert KEYSYMS["f5"] == 0xFFC2
        assert is_gnome_wayland({
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_CURRENT_DESKTOP": "GNOME",
        }) is True
        assert is_gnome_wayland({
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_CURRENT_DESKTOP": "Hyprland",
        }) is False


FAKE_HELPER = r"""
import json, sys
out = sys.stdout.buffer
log = open(sys.argv[1], "a")
out.write(b'{"event": "ready"}\n'); out.flush()
for line in sys.stdin:
    msg = json.loads(line)
    rid, op = msg["id"], msg["op"]
    log.write(json.dumps(msg) + "\n"); log.flush()
    if op == "start":
        reply = {"id": rid, "monitor": {"positioned": True, "x": 0, "y": 0,
                                        "width": 1280, "height": 800}}
    elif op == "frame":
        payload = b"\x00\x00\xff\xff" * 2  # 2x1 BGRA = 8 bytes
        reply = {"id": rid, "width": 2, "height": 1, "bytes": len(payload)}
        out.write(json.dumps(reply).encode() + b"\n")
        out.write(payload); out.flush()
        continue
    elif op == "pointer":
        reply = {"id": rid, "x": 11, "y": 22, "active": False}
    elif op == "typable":
        reply = {"id": rid, "error": "The active keyboard layout can't type this text."}
    else:
        reply = {"id": rid}
    out.write(json.dumps(reply).encode() + b"\n"); out.flush()
"""


class TestPortalClientFraming:
    """The opensky helper protocol against a real subprocess."""

    @pytest.fixture()
    def portal(self, tmp_path):
        helper = tmp_path / "fake_helper.py"
        helper.write_text(FAKE_HELPER)
        log = tmp_path / "ops.jsonl"
        from dexiwa.platform.portal_input import PortalInputBackend

        backend = PortalInputBackend(
            python=sys.executable,
            env={"HOME": str(tmp_path)},
            token_path=str(tmp_path / "token.txt"),
            helper=str(helper) + " " + str(log),  # helper + log path argv hack
        )
        # the fake helper takes the log path as argv[1]; patch spawn args
        backend._helper = str(helper)
        backend._log_path = str(log)
        original_spawn = backend._spawn

        def spawn_with_log():
            import subprocess as sp

            env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
            backend._ready.clear()
            backend._dead.clear()
            backend._problem = ""
            backend._proc = sp.Popen(
                [sys.executable, "-I", "-B", str(helper), str(log)],
                env=env, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE,
            )
            backend._reader = threading.Thread(
                target=backend._read_stdout, name="t-portal", daemon=True)
            backend._reader.start()
            threading.Thread(
                target=backend._drain_stderr, name="t-portal-err", daemon=True
            ).start()

        backend._spawn = spawn_with_log
        yield backend, log
        backend.close()

    def test_start_monitor_bounds(self, portal):
        backend, _log = portal
        reply = backend._request("start", {})
        assert backend.bounds == {
            "positioned": True, "x": 0, "y": 0, "width": 1280, "height": 800,
        }

    def test_frame_returns_raw_bytes(self, portal):
        backend, _log = portal
        backend._request("start", {})
        w, h, payload = backend.frame()
        assert (w, h) == (2, 1)
        assert payload == b"\x00\x00\xff\xff" * 2

    def test_pointer(self, portal):
        backend, _log = portal
        backend._request("start", {})
        assert backend.position() == (11, 22)

    def test_input_ops_reach_the_helper(self, portal):
        backend, log = portal
        backend._request("start", {})
        backend.move_to(5, 6)
        backend.mouse_down("left")
        backend.mouse_up("left")
        backend.scroll_by(0, 3)      # dy>0 = up -> portal steps -3
        backend.key_down("ctrl")
        backend.key_up("ctrl")
        backend.type_string("hi")
        time.sleep(0.3)
        ops = [json.loads(line) for line in log.read_text().splitlines()]
        kinds = [(o["op"], o) for o in ops]
        by_op = {}
        for _k, o in kinds:
            by_op.setdefault(o["op"], []).append(o)
        assert by_op["move"][0]["x"] == 5 and by_op["move"][0]["y"] == 6
        assert by_op["button"][0] == {"id": by_op["button"][0]["id"], "op": "button",
                                      "button": "left", "state": 1}
        assert by_op["scroll"][0]["steps"] == -3 and by_op["scroll"][0]["axis"] == 0
        assert by_op["keyevent"][0]["code"] == 0xFFE3
        assert by_op["keyevent"][0]["state"] == 1
        assert by_op["type"][0]["text"] == "hi"

    def test_error_reply_raises_portal_error(self, portal):
        from dexiwa.platform.portal_input import PortalError

        backend, _log = portal
        backend._request("start", {})
        with pytest.raises(PortalError):
            backend._request("typable", {"text": "snowman-\u2603"})


# ---------------------------------------------------------------- dexter --

def _v106_server_config():
    return {
        "type": "server_config",
        "protocol_version": 106,
        "model": "Dexter-1-0.8B",
        "control_hz": 30,
        "image_schedule": {"request_stride": 1, "image_on_every_capture": True},
        "play": {"button_threshold": 0.5, "scroll_threshold": 0.5,
                 "scroll_gain": 2.0, "cursor_deadzone": 0.01},
        "combine": {"name": "play_steps"},
    }


class FakeDexterWorker:
    """A real loopback v106 worker (websockets.sync + msgpack)."""

    def __init__(self):
        self.received = []
        self.instruction = None
        self.bursts_sent = 0
        self.server = None
        self.thread = None
        self.url = None

    def start(self):
        import msgpack
        from websockets.sync.server import serve

        outer = self

        def handler(ws):
            for message in ws:
                obj = msgpack.unpackb(message, raw=False)
                outer.received.append(obj)
                kind = obj.get("type")
                if kind == "config":
                    ws.send(msgpack.packb(_v106_server_config(), use_bin_type=True))
                elif kind == "view":
                    ws.send(msgpack.packb(
                        {"type": "view_set", "capture": obj["display"]},
                        use_bin_type=True))
                elif kind == "warmup":
                    assert isinstance(obj["frame"], bytes)  # JPEG as bin
                    ws.send(msgpack.packb({"type": "warmup_done"}, use_bin_type=True))
                elif kind == "session_begin":
                    ws.send(msgpack.packb(
                        {"type": "session_ready", "session_id": obj["session_id"]},
                        use_bin_type=True))
                elif kind == "instruction":
                    outer.instruction = obj["text"]
                elif kind == "obs":
                    assert isinstance(obj["frame"], bytes)
                    assert len(obj["state"]) == 5
                    ws.send(msgpack.packb({
                        "type": "obs_ack", "session_id": obj["session_id"],
                        "frame_id": obj["frame_id"],
                        "observation_id": obj.get("observation_id"),
                    }, use_bin_type=True))
                    if obj.get("request"):
                        outer.bursts_sent += 1
                        complete = outer.bursts_sent >= 2
                        read = obj["frame_id"]
                        rows = [
                            [0.40, 0.50, 0.0, 0.0, 0.0],
                            [0.42, 0.50, 1.0, 0.0, 0.0],   # left down
                            [0.42, 0.50, 0.0, 0.0, 0.0],   # left up (a click)
                            [0.42, 0.50, 0.0, 0.0, 1.0],   # scroll tick
                        ]
                        ws.send(msgpack.packb({
                            "type": "actions",
                            "session_id": obj["session_id"],
                            "old_frame_id": None,
                            "read_frame_id": read,
                            "first_frame_id": read + 2,
                            "observation_id": obj.get("observation_id"),
                            "rows": rows,
                            "inference_ms": 45.0,
                            "step_status": "complete" if complete else None,
                            "cache": {"frame_hits": 0, "frame_misses": 2,
                                      "global_hit": False, "fovea_hit": False},
                        }, use_bin_type=True))
                elif kind == "session_end":
                    ws.send(msgpack.packb(
                        {"type": "session_ended", "session_id": obj["session_id"]},
                        use_bin_type=True))
                    # the real worker keeps the socket open between sessions
                    # (warm reuse); no return here

        self.server = serve(handler, "127.0.0.1", 0)
        port = self.server.socket.getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}/ws"
        self.thread = threading.Thread(target=self.server.serve_forever,
                                        daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if self.server:
            self.server.shutdown()
        if self.thread:
            self.thread.join(timeout=2)


class TestDexterProtocol:
    @pytest.fixture()
    def worker(self):
        w = FakeDexterWorker().start()
        yield w
        w.stop()

    @staticmethod
    def _frame_source():
        # 100x50 BGRA frame, view rect at the desktop origin
        w, h = 100, 50
        bgra = b"\x80\x60\x40\xff" * (w * h)
        view = {"x": 0, "y": 0, "w": w, "h": h}
        return lambda: (w, h, bgra, view)

    def test_full_drive_completes(self, worker):
        from dexiwa.platform.dexter import DexterHands, drop_warm

        applied = []

        def apply(state, hz):
            applied.append(dict(state))

        hands = DexterHands(worker.url, max_seconds=10, max_actions=10)
        result = hands.drive(
            "Click the search box with the left button 1 time(s)",
            self._frame_source(), apply,
        )
        assert result["ok"] is True
        assert result["status"] == "completed"
        assert result["actions"] == 2
        assert worker.instruction == "Click the search box with the left button 1 time(s)"
        # two bursts x 4 rows each were applied
        assert len(applied) == 8
        lefts = [s["left"] for s in applied]
        assert lefts == [False, True, False, False, False, True, False, False]
        # normalized 0.40/0.50/0.42 survived against the logical rect
        xs = [s["x"] for s in applied]
        assert any(abs(x - 0.42) < 1e-9 for x in xs)
        # the wheel tick scrolled (s=1.0, gain 2.0 -> 2 ticks, applied once)
        scrolls = [s["scroll"] for s in applied]
        assert 2 in scrolls
        # the wire saw the real protocol pieces
        kinds = [o["type"] for o in worker.received]
        for needed in ("config", "view", "warmup", "session_begin",
                       "instruction", "obs", "session_end"):
            assert needed in kinds, needed
        assert kinds.count("obs") >= 2
        # warm socket cached for the next drive
        from dexiwa.platform.dexter import _WARM
        assert worker.url in _WARM
        drop_warm(worker.url)

    def test_release_target_stops_after_one_click(self, worker):
        # DeskDive's releases==count break: one full down-up pair ends the
        # drive even when the worker would keep bursting
        from dexiwa.platform.dexter import DexterHands, drop_warm

        applied = []
        hands = DexterHands(worker.url, max_seconds=10, max_actions=10)
        result = hands.drive(
            "Click the search box with the left button 1 time(s)",
            self._frame_source(), lambda s, hz: applied.append(dict(s)),
            release_target=1, release_button="left",
        )
        assert result["ok"] is True
        assert result["status"] == "completed"
        assert result["actions"] == 1  # stopped after the FIRST burst
        lefts = [s["left"] for s in applied]
        assert lefts == [False, True, False, False]  # exactly one click
        drop_warm(worker.url)

    def test_warm_socket_is_reused(self, worker):
        from dexiwa.platform import dexter as dex

        applied = []
        hands = dex.DexterHands(worker.url, max_seconds=10, max_actions=10)
        first = hands.drive("Locate the file menu", self._frame_source(),
                            lambda s, hz: applied.append(dict(s)))
        assert first["ok"]
        configs_before = [o for o in worker.received if o["type"] == "config"]
        second = dex.DexterHands(worker.url, max_seconds=10, max_actions=10).drive(
            "Move the pointer to the address bar", self._frame_source(),
            lambda s, hz: applied.append(dict(s)))
        assert second["ok"]
        configs_after = [o for o in worker.received if o["type"] == "config"]
        assert len(configs_after) == len(configs_before)  # ONE handshake for both
        assert worker.instruction == "Move the pointer to the address bar"
        dex.drop_warm(worker.url)

    def test_target_not_found(self, worker):
        from dexiwa.platform.dexter import DexterHands

        # patch the worker to answer 'impossible' on the first burst
        original_bursts = worker.bursts_sent

        def handler_override(ws):
            pass  # (the fixture's handler stays; we drive with a small budget)

        hands = DexterHands(worker.url, max_seconds=5, max_actions=1)
        # max_actions=1 -> the loop stops after one burst with max_actions
        result = hands.drive("Click the moon", self._frame_source(),
                            lambda s, hz: None)
        assert result["ok"] is False
        assert result["status"] == "max_actions"
        from dexiwa.platform.dexter import drop_warm

        drop_warm(worker.url)

    def test_unreachable_worker_raises_dexter_error(self):
        from dexiwa.platform.dexter import DexterError, DexterHands

        hands = DexterHands("ws://127.0.0.1:1/ws", max_seconds=2)
        with pytest.raises(DexterError):
            hands.drive("Click the void", self._frame_source(), lambda s, hz: None)

    def test_actions_validation_rejects_bad_timing(self):
        from dexiwa.platform.dexter import DexterError, Pointer

        pointer = Pointer({"button_threshold": 0.5, "scroll_threshold": 0.5,
                           "scroll_gain": 1.0, "cursor_deadzone": 0.0})
        with pytest.raises(DexterError):
            pointer.burst({"rows": [[0, 0, 0, 0, 0]] * 4,
                           "first_frame_id": 1, "read_frame_id": 1})  # first<=read
        with pytest.raises(DexterError):
            pointer.burst({"rows": [[0, 0, 0, 0, 0]] * 3,   # not 4 rows
                           "first_frame_id": 3, "read_frame_id": 1})


class TestDexterTools:
    def test_click_instruction_grammar(self, monkeypatch, tmp_path):
        from dexiwa.tools import dexter as dtools

        calls = []

        def fake_run_drive(ctx, instruction, **_kwargs):
            calls.append(instruction)
            return {"ok": True, "status": "completed", "actions": 2}

        monkeypatch.setattr(dtools, "_run_drive", fake_run_drive)

        class Ctx:
            state = {"dexter_url": "ws://127.0.0.1:8765/ws"}
            run = staticmethod(lambda cmd: (0, "", ""))
            spawn = None
            confirm = staticmethod(lambda q: True)
            backend = "wayland"

        res = dtools.dexter_click(Ctx(), {"target": "the search box"})
        assert res["ok"] is True
        assert calls == ["Click the search box with the left button 1 time(s)"]

        res = dtools.dexter_click(Ctx(), {"target": "the link", "count": 2})
        assert calls[-1] == "Click the link with the left button 2 time(s)"

        res = dtools.dexter_act(Ctx(), {"instruction": "Drag the file to the trash"})
        assert calls[-1] == "Drag the file to the trash"

    def test_registered_when_url_given(self):
        from dexiwa.tools.desktop import register_desktop_tools
        from dexiwa.tools.registry import Registry

        reg = Registry()
        register_desktop_tools(reg, dexter_url="ws://127.0.0.1:8765/ws")
        assert "dexter_click" in reg.tools and "dexter_act" in reg.tools
        reg2 = Registry()
        register_desktop_tools(reg2)  # no URL -> hands stay unregistered
        assert "dexter_click" not in reg2.tools


# ---------------------------------------------------------------- config --

class TestConfigV9:
    def test_brain_is_the_2b_planner(self):
        cfg = Config()
        assert cfg.brain_model == "qwen3.5:2b"
        assert cfg.vision_model == "qwen3.5:2b"

    def test_dexter_and_browser_defaults(self):
        cfg = Config()
        assert cfg.dexter_url == "ws://127.0.0.1:8765/ws"
        assert cfg.dexter_max_seconds == 30.0
        assert cfg.web_browser == "firefox"

    def test_config_roundtrip_keeps_v9_fields(self, tmp_path):
        cfg = get_config(env={"DEXIWA_HOME": str(tmp_path)})
        cfg.dexter_url = "ws://127.0.0.1:9999/ws"
        text = cfg.to_json()
        from dexiwa.config import Config as C

        back = C.from_json(text)
        assert back.dexter_url == "ws://127.0.0.1:9999/ws"
