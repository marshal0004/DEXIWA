"""run-003 (v12.4) contract tests.

Every fix pins the donor contract it transplanted:
- F1 PortalScreen: the portal ScreenCast frame is THE screen on GNOME
  Wayland (localdive BGRX decode; trycua/opensky origin+scale doctrine);
  the screenshot tool reports the platform chain's error (no swallowing).
- F2 web_search query hygiene: jiwa's shaped trailing replace-chain.
- F3 file tools: NOCA's working-directory-first resolution ladder.
- F5 agent loop: localdive failed_calls + NOCA steering/budget -- a dead
  tool is never re-fed to the model until max rounds.
- UI-TARS island: T1-T4 (localdive uitars.py donors verbatim; DeskDive
  glide constants; the isolation law).
- v12.4.2: the 0-1000 coordinate cascade (live-proven 2026-12-28 -- the
  served model answered y=912 on a 756-px frame, impossible as a pixel),
  the timings.prompt_n clip warning, and hermetic portal-selection
  tests (the stale v6 test only passed headless by accident).
"""

import time

import pytest
from PIL import Image

from dexiwa.platform.interfaces import Shot
from dexiwa.platform.uitars import (
    UITarsError,
    UITarsHand,
    build_uitars_prompt,
    close_up,
    glide,
    parse_uitars,
    smart_resize,
)


# ---------------------------------------------------------------- F1


def _gradient_bgra(w: int, h: int) -> bytes:
    """A NON-blank BGRA frame (is_blank needs luma variance)."""
    out = bytearray()
    for y in range(h):
        for x in range(w):
            out += bytes(((x * 7) % 256, (y * 5) % 256, 128, 255))  # B G R A
    return bytes(out)


class FakePortal:
    def __init__(self, w=64, h=32, logical=(50, 25), origin=(10, 20)):
        self.bounds = {"x": origin[0], "y": origin[1],
                       "width": logical[0], "height": logical[1]}
        self._w, self._h = w, h

    def frame(self):
        return self._w, self._h, _gradient_bgra(self._w, self._h)


class TestPortalScreen:
    def test_capture_shot_contract(self):
        from dexiwa.platform.screen import PortalScreen

        # physical 64x32 frame of a 32x16 logical monitor (HiDPI scale 2)
        portal = FakePortal(w=64, h=32, logical=(32, 16), origin=(10, 20))
        scr = PortalScreen(portal_factory=lambda: portal)
        shot = scr.capture()
        # BGRX decode of a real frame (localdive perception/screen.py:286)
        assert shot.image.size == (64, 32)
        assert shot.image.getpixel((0, 0))[0] == 128  # R from BGRA(128,0,0,255)
        assert shot.image.getpixel((0, 0))[1] == 0    # G
        # the Shot contract (localdive MSSScreen._shot): origin is the
        # monitor position in CAPTURED pixels; scale = physical / logical
        assert shot.origin == (20, 40)
        assert shot.scale == pytest.approx(2.0)
        # a grounding share maps back to the right desktop pixel:
        # desktop = (origin + share * size) / scale
        from dexiwa.grounding import place

        point = place([0.5, 0.5], shot)
        assert point.x == 10 + 16   # monitor x + half the logical width
        assert point.y == 20 + 8    # monitor y + half the logical height

    def test_blank_frame_is_an_error(self):
        from dexiwa.platform.screen import PortalScreen

        class Blank(FakePortal):
            def frame(self):
                w, h = 8, 8
                return w, h, bytes(w * h * 4)  # all black

        scr = PortalScreen(portal_factory=lambda: Blank())
        with pytest.raises(RuntimeError, match="blank"):
            scr.capture()

    def test_no_backend_is_an_error(self):
        from dexiwa.platform.screen import PortalScreen

        scr = PortalScreen(portal_factory=lambda: None)
        with pytest.raises(RuntimeError, match="no GNOME portal backend"):
            scr.capture()

    def test_screenshot_tool_never_swallows_the_platform_error(self, monkeypatch):
        # F1: the old tool discarded the platform chain's error and only
        # reported its own subprocess cascade; both are now in the message
        from dexiwa.tools import desktop

        monkeypatch.setattr(
            desktop, "_shot_from_platform",
            lambda ctx: {"ok": False, "error": "capture failed: portal said no"},
        )

        def runner(cmd):
            return (1, "", f"{cmd[0]}: not here")

        from dexiwa.tools.registry import ToolContext

        ctx = ToolContext(run=runner, confirm=lambda q: True, backend="wayland")
        res = desktop.screenshot(ctx, {})
        assert res["ok"] is False
        assert "platform: capture failed: portal said no" in res["error"]
        assert "grim: not here" in res["error"]

    def test_screenshot_succeeds_through_the_wired_portal_screen(self, monkeypatch):
        # the END-TO-END F1 wiring: platform.screen() returns the
        # PortalScreen on GNOME Wayland and the screenshot tool captures
        # through it in ONE chain -- look_at_screen/look_and_click live
        from dexiwa import platform as _pf
        from dexiwa.platform.screen import PortalScreen
        from dexiwa.tools import desktop
        from dexiwa.tools.registry import ToolContext

        portal = FakePortal(w=64, h=32, logical=(32, 16), origin=(10, 20))
        monkeypatch.setattr(_pf, "_SCREEN",
                            PortalScreen(portal_factory=lambda: portal))
        ctx = ToolContext(run=lambda c: (127, "", "no"),
                          confirm=lambda q: True, backend="wayland")
        res = desktop.screenshot(ctx, {})
        assert res["ok"], res
        assert res["method"] == "PortalScreen"
        shot = ctx.state.get("last_shot")
        assert shot is not None
        assert shot.origin == (20, 40) and shot.scale == pytest.approx(2.0)
        assert ctx.state.get("last_screenshot")  # the JPEG for the VLM


# ---------------------------------------------------------------- F2


class TestQueryHygiene:
    def test_live_failure_is_cleaned(self):
        from dexiwa.tools.websearch import _clean_query

        # the exact 2026-12-28 live failure
        assert _clean_query(
            "arch linux wallpapers firefox browser") == "arch linux wallpapers"

    def test_connector_form_is_cleaned(self):
        from dexiwa.tools.websearch import _clean_query

        assert _clean_query("arch linux wallpapers in firefox") == "arch linux wallpapers"
        assert _clean_query("news on chrome") == "news"
        assert _clean_query("open the settings with the firefox browser") == \
            "open the settings with the"  # multi-word cluster stripped

    def test_real_queries_survive(self):
        from dexiwa.tools.websearch import _clean_query

        # a single trailing app word is often the SUBJECT, not context
        assert _clean_query("firefox extensions") == "firefox extensions"
        assert _clean_query("extensions for firefox") == "extensions for firefox"
        assert _clean_query("best browser") == "best browser"
        # mid-query words are never touched (shaped strips only)
        assert _clean_query("firefox vs chrome 2026") == "firefox vs chrome 2026"

    def test_web_search_tool_reports_the_cleaning(self, monkeypatch):
        from dexiwa.tools import websearch

        opened = []

        def fake_open(ctx, args):
            opened.append(args)
            return {"ok": True, "url": args["url"]}

        monkeypatch.setattr("dexiwa.tools.desktop.open_url", fake_open)

        class Ctx:
            state = {"web_browser": "firefox"}

        res = websearch.web_search(
            Ctx(), {"query": "arch linux wallpapers firefox browser",
                    "engine": "google"})
        assert res["ok"], res
        assert res["query"] == "arch linux wallpapers"
        assert res["cleaned_from"] == "arch linux wallpapers firefox browser"
        assert "firefox" not in opened[0]["url"]
        # the engine URL is the clean query
        assert opened[0]["url"].endswith("arch+linux+wallpapers")


# ---------------------------------------------------------------- F3


class TestPathResolution:
    def test_relative_resolves_against_workdir_first(self, tmp_path, monkeypatch):
        from dexiwa.tools import system

        workdir = tmp_path / "app"
        workdir.mkdir()
        (workdir / "SETUP.md").write_text("# setup")
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(system, "WORKDIR", workdir)
        monkeypatch.setattr(system, "HOME", home)

        p = system._tool_path("SETUP.md")
        assert p == (workdir / "SETUP.md").resolve()

    def test_home_fallback_when_not_in_workdir(self, tmp_path, monkeypatch):
        from dexiwa.tools import system

        workdir = tmp_path / "app"
        workdir.mkdir()
        home = tmp_path / "home"
        home.mkdir()
        (home / "notes.txt").write_text("x")
        monkeypatch.setattr(system, "WORKDIR", workdir)
        monkeypatch.setattr(system, "HOME", home)

        assert system._tool_path("notes.txt") == (home / "notes.txt").resolve()

    def test_missing_keeps_old_error_semantics(self, tmp_path, monkeypatch):
        from dexiwa.tools import system

        monkeypatch.setattr(system, "WORKDIR", tmp_path / "app")
        monkeypatch.setattr(system, "HOME", tmp_path / "home")
        (tmp_path / "app").mkdir(exist_ok=True)
        (tmp_path / "home").mkdir(exist_ok=True)

        assert system._tool_path("nope.md") == (tmp_path / "home" / "nope.md").resolve()

    def test_workdir_is_an_allowed_root(self, tmp_path, monkeypatch):
        from dexiwa.tools import system

        monkeypatch.setattr(system, "WORKDIR", tmp_path / "elsewhere")
        monkeypatch.setattr(system, "HOME", tmp_path / "home")
        assert system._inside_allowed(tmp_path / "elsewhere" / "x.txt") is True
        assert system._inside_allowed(tmp_path / "home" / "x.txt") is True
        assert system._inside_allowed(tmp_path / "outside" / "x.txt") is False

    def test_read_file_finds_the_app_directory_file(self, tmp_path, monkeypatch):
        # THE live failure: SETUP.md sat next to the app, the model was
        # told file_not_found because the tool looked at ~/SETUP.md
        from dexiwa.tools import system
        from dexiwa.tools.registry import Registry, ToolContext

        (tmp_path / "SETUP.md").write_text("install me")
        monkeypatch.setattr(system, "WORKDIR", tmp_path)
        monkeypatch.setattr(system, "HOME", tmp_path / "home")
        (tmp_path / "home").mkdir()

        r = Registry()
        system.register_system_tools(r)
        ctx = ToolContext(run=lambda c: (127, "", "no"), confirm=lambda q: True)
        res = r.dispatch(ctx, "read_file", {"path": "SETUP.md"})
        assert res["ok"], res
        assert res["content"] == "install me"


# ---------------------------------------------------------------- F5


def _f5_agent(script, budget=3, rounds=6):
    import tempfile

    from dexiwa.agent import Agent
    from dexiwa.config import get_config
    from dexiwa.ollama_client import OllamaClient
    from dexiwa.tools.registry import Registry
    from dexiwa.tools.system import register_system_tools

    cfg = get_config(env={"DEXIWA_HOME": tempfile.mkdtemp(prefix="dxf5-")})
    cfg.max_tool_rounds = rounds
    cfg.decision_model = ""
    cfg.tool_failure_budget = budget

    class Fake:
        def __init__(self, script):
            self.script = list(script)
            self.calls = []

        def __call__(self, url, body):
            self.calls.append((url, body))
            msg = self.script.pop(0)
            return {"message": msg, "done": True, "done_reason": "stop"}

        def __call_stream__(self, url, body):
            msg = self.script.pop(0)
            yield {"message": msg, "done": True, "done_reason": "stop"}

    fake = Fake(script)
    client = OllamaClient("http://x", request=fake)
    registry = Registry()
    register_system_tools(registry)

    class Mem:
        def get(self, q):
            return []

    class TTS:
        def speak(self, text):
            return {"ok": True}

    spoken = []

    class VisionStub:
        def look(self, b64, q):
            return {"ok": True, "description": "a screen"}

    agent = Agent(cfg, client, registry, Mem(), TTS(), VisionStub(),
                  lambda q: True, speak_cb=spoken.append)
    return agent, fake, spoken


def _call(name, **args):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": args}}]}


class TestDeadToolGuard:
    def test_identical_failed_call_is_never_redispatched(self):
        # the SAME (tool, args) pair fails, the 2B model re-issues it, the
        # loop must NOT run it again (localdive :527-547)
        agent, fake, spoken = _f5_agent([
            _call("read_file", path="/definitely/missing-a.txt"),
            _call("read_file", path="/definitely/missing-a.txt"),
            {"role": "assistant", "content": "I could not read that file."},
        ])
        dispatches = []
        real = agent._dispatch

        def counting(name, args):
            dispatches.append(name)
            return real(name, args)

        agent._dispatch = counting
        res = agent.handle("read the file")
        assert res["spoken"] == "I could not read that file."
        assert dispatches.count("read_file") == 1  # never re-run
        # the model was TOLD the call already failed
        already = [m for m in agent.history
                   if m.get("role") == "tool" and "already failed" in m["content"]]
        assert already, agent.history
        # localdive steering note before the second think
        notes = [m for m in agent.history
                 if m.get("role") == "user" and "already failed" in m["content"]]
        assert notes, agent.history

    def test_failure_budget_ends_the_turn_with_an_honest_report(self, tmp_path, monkeypatch):
        # three DISTINCT failing calls exhaust the budget: the turn ends
        # immediately with what failed, not the max-rounds apology
        from dexiwa.tools import system

        monkeypatch.setattr(system, "WORKDIR", tmp_path / "app")
        monkeypatch.setattr(system, "HOME", tmp_path / "home")
        (tmp_path / "app").mkdir()
        (tmp_path / "home").mkdir()
        agent, fake, spoken = _f5_agent([
            _call("read_file", path="missing-a.txt"),
            _call("read_file", path="missing-b.txt"),
            _call("read_file", path="missing-c.txt"),
            _call("read_file", path="missing-d.txt"),  # must NOT be reached
        ], budget=3, rounds=6)
        res = agent.handle("read all the files")
        assert "could not finish" in res["spoken"]
        assert "missing-a.txt" in res["spoken"]
        assert fake.script  # the 4th scripted reply was never consumed
        # localdive :445-452: before rounds 2 and 3 the model was TOLD
        # which calls had already failed
        notes = [m for m in agent.history
                 if m.get("role") == "user" and "already failed" in m["content"]]
        assert len(notes) == 2, [m.get("content", "")[:60] for m in agent.history]

    def test_successful_loops_are_untouched(self):
        # a tool that SUCCEEDS every round still runs to max rounds with
        # the classic apology (the guard only fires on failures)
        agent, fake, spoken = _f5_agent([_call("battery_status")] * 10,
                                        rounds=3)
        res = agent.handle("check the battery over and over")
        assert res["actions"] == ["battery_status"] * 3
        assert "too long" in res["spoken"]


# ---------------------------------------------------------------- VLA (T1-T4)


class TestUITarsPrompt:
    def test_the_official_v26_template_verbatim(self):
        # v26: OSWorld mm_agents/prompts.py UITARS_USR_PROMPT_NOTHOUGHT,
        # VERBATIM (the official UI-TARS harness prompt). The v12.4
        # click(point='<point>x1 y1</point>') spelling was the QWEN2.5-VL
        # format, off-distribution for UI-TARS-2B.
        from dexiwa.platform.uitars import OFFICIAL_UITARS_PROMPT

        built = build_uitars_prompt("the search box")
        assert built == OFFICIAL_UITARS_PROMPT.replace(
            "{instruction}", "the search box")
        # the trained action spelling, present and spelled exactly
        assert ("click(start_box='<|box_start|>(x1,y1)<|box_end|>')"
                in built)
        # System-1: no Thought section anywhere (T1)
        assert "Thought" not in build_uitars_prompt("x")
        # the full action space is in the prompt (in-distribution input)
        assert "type(content='')" in built
        assert "call_user()" in built
        # the instruction lands last, unmodified (ScreenSpot noun
        # phrases are in-distribution; no imperative rewriting)
        assert built.endswith("## User Instruction\nthe search box\n")


class TestSmartResize:
    def test_localdive_pinned_values(self):
        # localdive tests/test_grounding.py:109-119 pin
        assert smart_resize(500, 1000) == (504, 1008)
        # the old T2 frame: 960x540 snaps to the 28-px grid
        assert smart_resize(540, 960) == (532, 952)

    def test_the_v1241_frame_is_28_safe_and_window_sized(self):
        # v12.4.1 T2 frame: 1344x756 is already on the 28-grid (identity),
        # 1296 image tokens -- above the 1024-token grounding floor of
        # llama.cpp #16842 and inside the no-resize window
        # [1024*784, 1536*784] = [802816, 1204224] px
        assert smart_resize(756, 1344) == (756, 1344)
        w, h = smart_resize(756, 1344)
        assert 1024 <= (w * h) // 784 <= 1536

    def test_the_v1241_roi_is_28_safe_and_window_sized(self):
        # v12.4.1 T3 crop: 952x952 (28|34), 1156 image tokens, in-window
        assert smart_resize(952, 952) == (952, 952)
        w, h = smart_resize(952, 952)
        assert 1024 <= (w * h) // 784 <= 1536


class TestParseUITars:
    def _shot(self):
        # localdive's pinned geometry: 2000x1000 image on the monitor at
        # (1920, 0); the model was sent a 1000x500 version
        return Shot(Image.new("RGB", (2000, 1000)), 2, (1920, 0), 1.0)

    def test_start_box_spelling(self):
        # v12.4.2: the CENTER of any frame is (500, 500) on the 0-1000
        # grid -> the desktop center (2920, 500) of the pinned geometry
        point = parse_uitars("Action: click(start_box='(500,500)')",
                             self._shot(), (1000, 500))
        assert (point.x, point.y) == (2920, 500)

    def test_point_tag_spelling(self):
        point = parse_uitars("Action: click(point='<point>500 500</point>')",
                             self._shot(), (1000, 500))
        assert (point.x, point.y) == (2920, 500)

    def test_thought_line_is_stripped(self):
        # T1 backstop: even if a Thought sneaks in, the LAST Action: wins
        point = parse_uitars(
            "Thought: The box is centered.\nAction: click(start_box='(500,500)')",
            self._shot(), (1000, 500))
        assert (point.x, point.y) == (2920, 500)

    def test_stop_token_truncated_output_still_parses(self):
        # T1: the server stops at the trailing '\') -- the tuple's own
        # closer survives, so the coordinate is still readable
        point = parse_uitars("Action: click(start_box='(500,500)",
                             self._shot(), (1000, 500))
        assert (point.x, point.y) == (2920, 500)

    def test_the_live_2026_12_28_answer_parses_on_the_1000_grid(self):
        # THE live failure: the served model answered
        # click(start_box='(316,912) -- stop-trimmed, no Action: -- on a
        # 1344x756 frame (scale 0.7 of a 1920x1080 desktop). y=912 is
        # impossible as a pixel of a 756-px image, so the v12.4.1
        # pixel-only parser rejected it ("gave no position"). On the
        # 0-1000 grid it is the desktop point (607, 985).
        point = parse_uitars("click(start_box='(316,912)",
                             Shot(Image.new("RGB", (1344, 756)), 1, (0, 0), 0.7),
                             (1344, 756))
        assert point.found is True
        assert (point.x, point.y) == (607, 985)

    def test_values_over_1000_are_absolute_pixels_of_the_sent_frame(self):
        # the UI-TARS-1.5 spelling (bytedance README_coordinates.md):
        # pixels of the smart-resized image we sent -- 1344x756 is
        # already on the 28-grid, so (1200, 600) is (0.893, 0.794) of it
        point = parse_uitars("Action: click(start_box='(1200,600)')",
                             Shot(Image.new("RGB", (1344, 756)), 1, (0, 0), 0.7),
                             (1344, 756))
        assert point.found is True
        assert (point.x, point.y) == (1714, 857)

    def test_decimal_fractions_are_shares(self):
        point = parse_uitars("Action: click(start_box='(0.5, 0.5)')",
                             Shot(Image.new("RGB", (800, 600)), 1, (0, 0), 1.0),
                             (800, 600))
        assert (point.x, point.y) == (400, 300)

    def test_no_position_is_found_false(self):
        point = parse_uitars("Action: wait()", self._shot(), (1000, 500))
        assert point.found is False
        assert point.note


class TestROICrop:
    def test_the_dexter_trick_offset_addback(self):
        # T3: crop around the cursor; the crop's origin carries the offset
        # so place() adds it back for free (localdive close_up donor)
        image = Image.new("RGB", (100, 100))
        for x in range(100):
            for y in range(100):
                image.putpixel((x, y), (x % 256, y % 256, 60))
        shot = Shot(image, 1, (1000, 500), 1.0)
        crop = close_up(shot, (1050, 550), 40)
        assert crop is not None
        assert crop.image.size == (40, 40)
        assert crop.origin == (1030, 530)
        # the model points at the crop's center -> the original cursor spot
        from dexiwa.grounding import place

        point = place([0.5, 0.5], crop)
        assert (point.x, point.y) == (1050, 550)

    def test_roi_on_a_hidpi_portal_shot(self):
        # the real F1 geometry: physical frame at scale 2, origin in
        # captured pixels -- the crop math must survive scale != 1
        image = Image.new("RGB", (200, 100))
        for x in range(200):
            for y in range(100):
                image.putpixel((x, y), ((x * 3) % 256, (y * 5) % 256, 77))
        # monitor at desktop (10, 20), logical 100x50, physical 200x100
        shot = Shot(image, 1, (20, 40), 2.0)
        crop = close_up(shot, (40, 35), 40)
        assert crop is not None
        # cursor at desktop (40, 35) -> image px (80-20, 70-40) = (60, 30);
        # 40px box (physical) around it, clamped
        assert crop.image.size == (40, 40)
        from dexiwa.grounding import place

        point = place([0.5, 0.5], crop)
        assert (point.x, point.y) == (40, 35)  # offset add-back, exact

    def test_the_box_slides_whole_at_the_edges(self):
        # v12.4.1: an edge-clamped crop would be smaller than size_px,
        # fall outside the server's no-resize window, and get resized by
        # llama-server (breaking the parser). The box must SLIDE and stay
        # EXACTLY size_px x size_px, cursor at the corner included.
        image = Image.new("RGB", (200, 200), (10, 90, 160))
        shot = Shot(image, 1, (0, 0), 1.0)
        crop = close_up(shot, (10, 10), 100)  # cursor at the top-left corner
        assert crop is not None
        assert crop.image.size == (100, 100)  # WHOLE, not a 60x60 clamp
        assert crop.origin == (0, 0)
        crop2 = close_up(shot, (195, 195), 100)  # bottom-right corner
        assert crop2.image.size == (100, 100)
        assert crop2.origin == (100, 100)

    def test_none_when_the_frame_cannot_hold_the_box(self):
        # a frame smaller than the box: no crop (the caller falls back to
        # the full screen) -- never a resized-by-the-server partial crop
        image = Image.new("RGB", (80, 80), (0, 0, 0))
        shot = Shot(image, 1, (0, 0), 1.0)
        assert close_up(shot, (40, 40), 100) is None


class TestGlide:
    def _backend(self, start=(0, 0)):
        moves = []
        state = {"pos": start}

        class B:
            name = "fake"

            def position(self):
                return state["pos"]

            def move_to(self, x, y):
                moves.append((x, y))
                state["pos"] = (x, y)

        return B(), moves

    def test_eased_glide_lands_exactly(self):
        # T4: DeskDive driver.rs Standard pacing -- 90ms + 0.2*dist clamped
        # to [90, 220] ms, ease-out (fast start, decelerating), exact arrival
        backend, moves = self._backend((0, 0))
        began = time.monotonic()
        glide(backend, (300, 0))
        assert time.monotonic() - began < 1.0
        assert moves, "the glide must move"
        assert moves[-1] == (300, 0)  # exact arrival
        assert all(m[0] <= 300 for m in moves)
        # ease-out 1-(1-t)^2: step sizes DECREASE toward the target
        steps = [b[0] - a[0] for a, b in zip(moves, moves[1:])]
        assert steps and all(s2 <= s1 + 1 for s1, s2 in zip(steps, steps[1:])), steps

    def test_long_distance_clamps_to_220ms(self):
        backend, moves = self._backend((0, 0))
        began = time.monotonic()
        glide(backend, (2000, 0))
        elapsed = time.monotonic() - began
        # duration clamps to 220ms; allow scheduling slack
        assert 0.15 < elapsed < 1.5
        assert moves[-1] == (2000, 0)

    def test_no_move_when_already_there(self):
        backend, moves = self._backend((42, 24))
        glide(backend, (42, 24))
        assert moves == []


class _RecordingHands:
    """Actuator stand-in: records glide-level moves and final clicks."""

    def __init__(self, start=(0, 0)):
        self.moves = []
        self.clicks = []
        self._pos = start
        self.backend = self

    def position(self):
        return self._pos

    def move_to(self, x, y):
        self.moves.append((x, y))
        self._pos = (x, y)

    def click(self, x, y, button="left", double=False):
        self.clicks.append((x, y, button))


def _fake_http(content):
    bodies = []

    def http(body):
        bodies.append(body)
        return {"choices": [{"message": {"content": content}}]}

    return http, bodies


def _frame(w=1920, h=1080):
    image = Image.new("RGB", (w, h))
    for x in range(0, w, 8):
        for y in range(0, h, 8):
            for dx in range(8):
                for dy in range(8):
                    if x + dx < w and y + dy < h:
                        image.putpixel((x + dx, y + dy), ((x // 8) % 256, (y // 8) % 256, 90))
    return Shot(image, 1, (0, 0), 1.0)


class TestUITarsHand:
    def test_locate_full_screen_t2_rescale(self):
        # T2 (v12.4.2): the 1920x1080 frame lands EXACTLY on the 1344x756
        # fit (1296 image tokens, inside the no-resize window); the model
        # answers the center on the 0-1000 grid ((500,500) for ANY frame
        # size), and the answer maps back to the 1920x1080 desktop
        # through the Shot contract
        http, bodies = _fake_http("Action: click(start_box='(500,500)')")
        frame = _frame()
        hand = UITarsHand("http://x", frame_source=lambda: frame, http=http)
        point = hand.locate("the center of the screen")
        assert point.found, point.note
        assert (point.x, point.y) == (960, 540)
        # the sent image IS the 1344x756 fit, inside the window
        sent = bodies[0]["messages"][0]["content"][0]["image_url"]["url"]
        assert sent.startswith("data:image/jpeg;base64,")
        # T1: the request carries the System-1 sampling contract
        # (v26: 48 -- the official action spelling is 14-20 tokens)
        body = bodies[0]
        assert body["max_tokens"] == 48
        assert body["stop"] == ["')"]
        assert body["temperature"] == 0
        # v12.4.3: full processing every call -- a KV cache hit on a
        # repeated frame reports prompt_n ~ 7 and would trip the clip
        # detector (live 2026-12-28: cached canvas 7, fresh frame 1384)
        assert body["cache_prompt"] is False
        content = body["messages"][0]["content"]
        assert content[0]["type"] == "image_url"  # image first
        assert content[1]["text"] == build_uitars_prompt("the center of the screen")

    def test_fit_sends_the_exact_window_safe_frame(self):
        # the image on the wire must be 1344x756 for a 16:9 1920x1080
        # capture, and its 28-grid pixel count must sit inside
        # [802816, 1204224] so llama-server passes it through untouched
        import base64
        import io as _io

        from PIL import Image as _Image

        http, bodies = _fake_http("Action: click(start_box='(500,500)')")
        hand = UITarsHand("http://x", frame_source=lambda: _frame(), http=http)
        hand.locate("the center")
        raw = bodies[0]["messages"][0]["content"][0]["image_url"]["url"]
        payload = base64.b64decode(raw.split(",", 1)[1])
        sent = _Image.open(_io.BytesIO(payload))
        assert sent.size == (1344, 756)
        h, w = smart_resize(sent.size[1], sent.size[0])
        assert 802816 <= w * h <= 1204224

    def test_fit_preserves_aspect_for_non_16_9(self):
        # place() maps BOTH axes through the one scale: a stretched fit
        # would displace every click on a 16:10 display. The center of a
        # 1920x1200 frame must map to desktop (960, 600), not (960, 540).
        frame = _frame(1920, 1200)
        # the model answers the center on the 0-1000 grid -- size-free
        http, bodies = _fake_http("Action: click(start_box='(500,500)')")
        hand = UITarsHand("http://x", frame_source=lambda: frame, http=http)
        point = hand.locate("the center")
        assert point.found, point.note
        assert (point.x, point.y) == (960, 600)

    def test_fit_leaves_an_in_window_frame_untouched(self):
        # a 1366x768 capture is already inside the no-resize window
        # (1372x756 on the 28-grid = 1037232 px): send it AS IS -- no
        # resize, no quality loss, still 1325 image tokens
        frame = _frame(1366, 768)
        http, bodies = _fake_http("Action: click(start_box='(500,500)')")
        hand = UITarsHand("http://x", frame_source=lambda: frame, http=http)
        point = hand.locate("the center")
        assert point.found, point.note
        assert (point.x, point.y) == (683, 384)  # the center of 1366x768
        # the sent image is the ORIGINAL size (no _fit resize happened)
        import base64
        import io as _io

        from PIL import Image as _Image

        raw = bodies[0]["messages"][0]["content"][0]["image_url"]["url"]
        payload = base64.b64decode(raw.split(",", 1)[1])
        assert _Image.open(_io.BytesIO(payload)).size == (1366, 768)

    def test_locate_roi_first_then_full_screen_fallback(self):
        # T3: a not-found on the cursor crop falls back to the full screen
        # (localdive's looks cascade). The 952x952 crop slides whole around
        # the center cursor of a 1920x1080 frame and stays in-window.
        answers = iter([
            {"choices": [{"message": {"content": "Action: wait()"}}]},
            {"choices": [{"message": {"content": "Action: click(start_box='(500,500)')"}}]},
        ])
        bodies = []

        def http(body):
            bodies.append(body)
            return next(answers)

        frame = _frame()
        hand = UITarsHand("http://x", frame_source=lambda: frame, http=http)
        point = hand.locate("the button next to the cursor",
                            roi_center=(960, 540))
        assert point.found, point.note
        assert (point.x, point.y) == (960, 540)
        assert len(bodies) == 2  # crop first, full screen second

    def test_roi_look_is_skipped_when_outside_the_window(self):
        # v12.4.1: a custom roi_px whose crop falls outside the no-resize
        # window would be resized by the server (broken parser math) --
        # the island skips the crop and goes straight to the full screen
        http, bodies = _fake_http("Action: click(start_box='(500,500)')")
        frame = _frame()
        hand = UITarsHand("http://x", frame_source=lambda: frame, http=http,
                          roi_px=56)  # 56x56 = 3136 px, far below the window
        point = hand.locate("the button next to it", roi_center=(960, 540))
        assert point.found, point.note
        assert len(bodies) == 1  # ONLY the full screen was sent

    def test_click_glides_then_presses(self):
        http, _ = _fake_http("Action: click(start_box='(500,500)')")
        frame = _frame()
        hands = _RecordingHands(start=(0, 0))
        hand = UITarsHand("http://x", frame_source=lambda: frame,
                          http=http, hands=hands)
        point = hand.locate("the center")
        hand.click(point.x, point.y)
        # T4: one glide (several eased move_to ticks) then ONE click press
        assert len(hands.clicks) == 1
        assert hands.clicks[0][:2] == (960, 540)
        assert len(hands.moves) >= 2  # eased curve, not a single jump

    def test_transport_failure_is_a_clean_uinars_error(self):
        def boom(body):
            raise UITarsError("llama-server unreachable: nope")

        hand = UITarsHand("http://x", frame_source=lambda: _frame(), http=boom)
        with pytest.raises(UITarsError, match="unreachable"):
            hand.locate("anything")


class TestClipWarning:
    """v12.4.2: llama-server's reply carries timings.prompt_n; when it is
    below the frame's own image tokens the server is RESIZING frames down
    (llama.cpp #16842 starvation). The hand says it ONCE, with the fix."""

    def _hand(self, http):
        return UITarsHand("http://x", frame_source=lambda: _frame(), http=http)

    def test_warns_once_when_prompt_tokens_are_below_the_frame(self, capsys):
        def http(body):
            return {"choices": [{"message": {
                        "content": "Action: click(start_box='(500,500)')"}}],
                    "timings": {"prompt_n": 592}}  # 512 image + ~80 text

        hand = self._hand(http)
        assert hand.locate("the center").found
        out = capsys.readouterr().out
        assert "[uitars]" in out
        assert "--image-min-tokens 1024" in out
        hand.locate("the center again")
        assert capsys.readouterr().out.count("[uitars]") == 0  # once only

    def test_silent_when_the_server_passes_the_frame_through(self, capsys):
        def http(body):
            return {"choices": [{"message": {
                        "content": "Action: click(start_box='(500,500)')"}}],
                    "timings": {"prompt_n": 1376}}  # 1296 image + text

        hand = self._hand(http)
        assert hand.locate("the center").found
        assert "[uitars]" not in capsys.readouterr().out

    def test_silent_when_the_server_omits_timings(self, capsys):
        http, _ = _fake_http("Action: click(start_box='(500,500)')")
        hand = self._hand(http)
        assert hand.locate("the center").found
        assert "[uitars]" not in capsys.readouterr().out

    def test_a_repeated_frame_is_a_cache_hit_not_a_clip(self, capsys):
        # v12.4.3 live finding: llama-server's prompt cache serves a
        # REPEATED image from KV and reports prompt_n ~ 7 -- the v12.4.2
        # detector read that as #16842 clipping. A repeated frame must
        # stay silent; only a NEW frame with shrunken tokens warns.
        frame = _frame()  # the SAME frame for both looks

        def http(body):
            return {"choices": [{"message": {
                        "content": "Action: click(start_box='(500,500)')"}}],
                    "timings": {"prompt_n": 1376}}  # fresh: full encode

        hand = UITarsHand("http://x", frame_source=lambda: frame, http=http)
        assert hand.locate("the center").found
        assert "[uitars]" not in capsys.readouterr().out

        def http_cached(body):
            return {"choices": [{"message": {
                        "content": "Action: click(start_box='(500,500)')"}}],
                    "timings": {"prompt_n": 7}}  # KV hit on the same image

        hand._http = http_cached
        assert hand.locate("the center again").found
        assert "[uitars]" not in capsys.readouterr().out  # cache, not clip

    def test_a_new_frame_with_shrunken_tokens_still_warns(self, capsys):
        # the guard must not swallow the REAL signal: a DIFFERENT frame
        # encoded into far fewer tokens than it carries = true resizing
        answers = iter([1376, 592])
        # genuinely different pixels (same-size frames would be identical
        # _frame output, and the guard would rightly call a repeat a cache)
        frames = iter([_frame(1920, 1080), _frame(1366, 768)])

        def http(body):
            return {"choices": [{"message": {
                        "content": "Action: click(start_box='(500,500)')"}}],
                    "timings": {"prompt_n": next(answers)}}

        hand = UITarsHand("http://x", frame_source=lambda: next(frames),
                          http=http)
        assert hand.locate("the center").found  # full encode, silent
        assert "[uitars]" not in capsys.readouterr().out
        assert hand.locate("the corner").found  # new frame, 592 tokens
        out = capsys.readouterr().out
        assert "[uitars]" in out and "--image-min-tokens 1024" in out



class TestIslandDoor:
    def test_register_only_when_the_server_answers(self, monkeypatch):
        from dexiwa.tools import uitars_tools
        from dexiwa.tools.registry import Registry

        class Cfg:
            uitars_url = "http://127.0.0.1:8080/v1"
            uitars_model = "ui-tars-2b"
            uitars_width = 1344
            uitars_height = 756
            uitars_roi_px = 952
            uitars_max_tokens = 18
            uitars_timeout_s = 5.0
            uitars_min_image_tokens = 1024
            uitars_max_image_tokens = 1536

        class FakeHand:
            def __init__(self, *a, **k):
                pass

            def cursor(self):
                return (100, 100)

            def locate(self, target, roi_center=None):
                from dexiwa.platform.interfaces import Point

                return Point(640, 360)

            def click(self, x, y, button="left", count=1, check=None):
                self.clicked = (x, y, button, count)

        shared = FakeHand()
        monkeypatch.setattr(uitars_tools, "uitars_available", lambda url: True)
        monkeypatch.setattr(uitars_tools, "UITarsHand", lambda *a, **k: shared)

        r = Registry()
        uitars_tools.register_uitars_tools(r, Cfg())
        assert "uitars_click" in r.tools

        from dexiwa.tools.registry import ToolContext

        ctx = ToolContext(run=lambda c: (127, "", "no"), confirm=lambda q: True)
        res = r.dispatch(ctx, "uitars_click",
                         {"target": "the blue button", "near_cursor": True})
        # the island contract: ONLY clean coordinates leave the island
        assert res["ok"], res
        assert res["clicked"] == [640, 360]
        assert res["via"] == "uitars"
        assert shared.clicked == (640, 360, "left", 1)

        # server down -> NOT registered at all (zero error surface)
        monkeypatch.setattr(uitars_tools, "uitars_available", lambda url: False)
        r2 = Registry()
        uitars_tools.register_uitars_tools(r2, Cfg())
        assert "uitars_click" not in r2.tools

        # empty url -> completely unregistered
        class NoCfg:
            uitars_url = ""

        r3 = Registry()
        uitars_tools.register_uitars_tools(r3, NoCfg())
        assert "uitars_click" not in r3.tools

    def test_health_probe_is_false_when_nothing_listens(self):
        from dexiwa.platform.uitars import uitars_available

        assert uitars_available("http://127.0.0.1:59999") is False
        assert uitars_available("") is False
