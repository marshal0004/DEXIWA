"""v26 — the official prompt, the evidence, the recheck, the eyes law.

The four laws this file pins (each traced to its source, not guessed):

1. THE OFFICIAL PROMPT (the live root cause fix). The v12.4 grounding
   prompt spelled the action space click(point='<point>x1 y1</point>') --
   the QWEN2.5-VL format. UI-TARS-2B was SFT-trained on
   click(start_box='<|box_start|>(x1,y1)<|box_end|>') (OSWorld
   mm_agents/prompts.py UITARS_USR_PROMPT_NOTHOUGHT, the harness
   bytedance/UI-TARS itself points at). v26 sends the official template
   verbatim; the parser already cascades over every spelling.

2. THE EVIDENCE LAW (the user's "I give logs again and again" loop): every
   grounding ask writes the exact fitted frame + the raw reply to disk.

3. THE RECHECK LAW (jiwa "Recheck after each change of window, page or
   focus"): a before/after probe pair; a no-change verdict is the honest
   "zero result" the live 2027-01-02 log hid behind ok:True + a success
   meow.

4. THE EYES LAW (the user's model law, final form): image analysis goes
   through the UI-TARS island; a down island is an honest error; qwen
   never sees a pixel.
"""

from __future__ import annotations

import re

from PIL import Image

from dexiwa.grounding import read_answer
from dexiwa.platform.interfaces import Shot
from dexiwa.platform.uitars import (
    OFFICIAL_UITARS_PROMPT,
    UITarsHand,
    build_uitars_prompt,
    parse_uitars,
)


# ------------------------------- 1. the official prompt ---------------


class TestTheOfficialPrompt:
    def test_official_template_verbatim_shape(self):
        # byte-for-byte the OSWorld UITARS_USR_PROMPT_NOTHOUGHT shape:
        # one header line, fenced Output Format, the FULL action space,
        # User Instruction last with the {instruction} hole
        assert OFFICIAL_UITARS_PROMPT.startswith(
            "You are a GUI agent. You are given a task and your action "
            "history, with screenshots. You need to perform the next "
            "action to complete the task. \n## Output Format\n```\n"
        )
        assert "## Action Space\n" in OFFICIAL_UITARS_PROMPT
        assert "{instruction}" in OFFICIAL_UITARS_PROMPT

    def test_the_trained_click_spelling_is_in_the_prompt(self):
        # the SFT spelling, exactly -- NOT the qwen2.5-vl <point> format
        built = build_uitars_prompt("the searchbar")
        assert "click(start_box='<|box_start|>(x1,y1)<|box_end|>')" in built
        assert "<point>" not in built
        assert "point='" not in built

    def test_the_full_action_space_is_in_the_prompt(self):
        # in-distribution input: the model saw the whole list in training
        built = build_uitars_prompt("x")
        for verb in ("left_double", "right_single", "drag", "hotkey",
                    "type(content='')", "scroll", "wait()", "finished",
                    "call_user"):
            assert verb in built, verb
        # System-1: no Thought section anywhere
        assert "Thought" not in built

    def test_the_instruction_lands_untouched(self):
        # ScreenSpot noun phrases are in-distribution; no rewriting
        built = build_uitars_prompt("the search bar in the top left")
        assert built.endswith(
            "## User Instruction\nthe search bar in the top left\n")
        assert built.count("the search bar in the top left") == 1

    def test_a_target_with_braces_is_not_a_format_hazard(self):
        # .replace, not .format: a target containing braces stays literal
        weird = build_uitars_prompt("the {braced} target")
        assert "{braced}" in weird and "{instruction}" not in weird


# ------------------------------- parse: the official spellings ---------


def _shot(w=1000, h=600):
    return Shot(Image.new("RGB", (w, h), (40, 40, 44)), 1, (0, 0), 1.0)


class TestParseOfficialAnswers:
    def test_box_tag_spelling(self):
        # the trained spelling (with the <|box_start|> tags intact)
        raw = ("Action: click(start_box='<|box_start|>(316,912)"
               "<|box_end|>')")
        shot = _shot()
        point = parse_uitars(raw, shot, shot.image.size)
        assert point.found is True
        assert point.x == round(316 / 1000 * 1000)   # 316
        assert point.y == round(912 / 1000 * 600)   # 547.2 -> 547

    def test_bare_spelling_the_live_shape(self):
        # what the model emitted live 2026-12-28 (llama-server strips
        # the special tokens) -- still the grid reading
        raw = "Action: click(start_box='(316,912)')"
        shot = _shot()
        point = parse_uitars(raw, shot, shot.image.size)
        assert point.found is True
        assert (point.x, point.y) == (316, 547)

    def test_thought_prefixed_answer_still_reads(self):
        # the glue stop-token-less server case: one Thought line first
        raw = ("Thought: I should click the searchbar.\n"
               "Action: click(start_box='(500,100)')")
        shot = _shot()
        point = parse_uitars(raw, shot, shot.image.size)
        assert point.found is True and point.x == 500

    def test_absolute_pixel_spelling_still_cascades(self):
        # UI-TARS-1.5 style: pixels of the SENT frame -- a value over
        # 1000 on the T2 frame (1344x756) reads as pixels, not grid
        raw = "Action: click(start_box='(1200,700)')"
        shot = _shot(1344, 756)
        point = parse_uitars(raw, shot, shot.image.size)
        assert point.found is True
        assert (point.x, point.y) == (1200, 700)

    def test_read_answer_box_tags_directly(self):
        assert read_answer(
            "click(start_box='<|box_start|>(316,912)<|box_end|>')") \
            == [316.0, 912.0]


# ------------------------------- 2. the evidence law -------------------


class TestEvidence:
    def _hand(self, tmp_path, raw):
        shot = _shot()

        def http(body):
            return {"choices": [{"message": {"content": raw}}],
                    "timings": {"prompt_n": 1384}}

        hand = UITarsHand("http://x", frame_source=lambda: shot, http=http,
                          evidence=True, evidence_dir=str(tmp_path))
        return hand

    def test_every_ask_writes_frame_and_raw_reply(self, tmp_path, capsys):
        hand = self._hand(tmp_path, "Action: click(start_box='(316,912)')")
        point = hand.locate("the searchbar")
        assert point.found is True
        out = capsys.readouterr().out
        assert "[uitars] evidence #1:" in out
        png = hand.last_evidence
        assert png and png.endswith(".png")
        files = sorted(p.name for p in tmp_path.iterdir())
        assert len(files) == 2                     # the .png and the .txt
        from pathlib import Path

        txt = tmp_path / (Path(png).name[:-4] + ".txt")
        blob = txt.read_text()
        assert "the searchbar" in blob
        assert "click(start_box='(316,912)')" in blob
        assert "prompt_n: 1384" in blob
        assert "--- prompt sent ---" in blob
        assert "--- raw reply ---" in blob

    def test_two_asks_never_collide(self, tmp_path):
        hand = self._hand(tmp_path, "Action: click(start_box='(10,10)')")
        hand.locate("a")
        first = hand.last_evidence
        hand.locate("b")
        assert hand.last_evidence != first
        assert len(list(tmp_path.iterdir())) == 4

    def test_off_by_default_and_failures_swallowed(self, tmp_path):
        # hermetic default for direct constructors; a broken dir never
        # breaks the ask itself
        shot = _shot()

        def http(body):
            return {"choices": [{"message": {"content": "x(1,2)"}}]}

        hand = UITarsHand("http://x", frame_source=lambda: shot, http=http)
        assert hand.evidence is False
        hand.evidence, hand.evidence_dir = True, "/proc/definitely/not/writable"
        hand.locate("t")                           # no crash, no evidence
        assert hand.last_evidence is None

    def test_safe_target_names(self, tmp_path):
        hand = self._hand(tmp_path, "Action: click(start_box='(1,2)')")
        hand.locate("the /// searchbar?")
        png = hand.last_evidence
        assert "/" not in png.split("/")[-1]
        assert not re.search(r"[^A-Za-z0-9._-]", png.split("/")[-1])


# ------------------------------- 3. the recheck law --------------------


class TestRecheck:
    def test_identical_frames_are_no_change(self):
        from dexiwa.platform import recheck

        a = Image.new("RGB", (640, 360), (100, 100, 100))
        b = Image.new("RGB", (640, 360), (100, 100, 100))
        verdict = recheck.changed(a, b)
        assert verdict["changed"] is False and verdict["diff_pct"] == 0.0

    def test_navigation_scale_change_is_changed(self):
        from dexiwa.platform import recheck

        a = Image.new("RGB", (640, 360), (100, 100, 100))
        b = Image.new("RGB", (640, 360), (10, 10, 10))
        verdict = recheck.changed(a, b)
        assert verdict["changed"] is True and verdict["diff_pct"] > 50

    def test_a_blinking_caret_stays_under_the_threshold(self):
        # the calibration law: a caret alone must NOT read as "changed"
        from dexiwa.platform import recheck

        a = Image.new("RGB", (1920, 1080), (100, 100, 100))
        b = a.copy()
        for y in range(500, 520):                  # a 2x20 caret
            for x in range(958, 960):
                b.putpixel((x, y), (0, 0, 0))
        verdict = recheck.changed(a, b)
        assert verdict["changed"] is False

    def test_none_probes_report_unknown(self):
        from dexiwa.platform import recheck

        verdict = recheck.changed(None, None)
        assert verdict["changed"] is None
        fields = recheck.recheck_fields(None, None)
        assert fields["recheck"] == "unknown"

    def test_the_no_change_note_names_the_honest_failure(self):
        from dexiwa.platform import recheck

        a = Image.new("RGB", (640, 360), (5, 5, 5))
        fields = recheck.recheck_fields(a, a.copy())
        assert fields["recheck"] == "no-change"
        assert "did not visibly change" in fields["note"]
        assert "the click may have missed" in fields["note"]

    def test_the_kill_switch(self, monkeypatch):
        import os

        from dexiwa.platform import recheck

        monkeypatch.setenv(recheck.ENV, "off")
        assert recheck.enabled() is False
        monkeypatch.setenv(recheck.ENV, "1")
        assert recheck.enabled() is True
        monkeypatch.delenv(recheck.ENV, raising=False)
        assert recheck.enabled(os.environ.copy() | {recheck.ENV: "off"}) \
            is False

    def test_probe_frame_reads_the_live_screen(self, monkeypatch):
        from dexiwa.platform import recheck

        import dexiwa.platform as _pf

        class _Scr:
            def capture(self):
                return _shot(1920, 1080)

        monkeypatch.setattr(_pf, "screen", lambda: _Scr())
        probe = recheck.probe_frame()
        assert probe is not None and probe.size == (320, 180)

    def test_probe_frame_is_none_without_a_backend(self, monkeypatch):
        from dexiwa.platform import recheck

        import dexiwa.platform as _pf

        monkeypatch.setattr(_pf, "screen", lambda: None)
        assert recheck.probe_frame() is None


# ------------------------------- 4. the eyes law -----------------------


class TestTheEyesLaw:
    def test_look_at_screen_routes_through_the_island(self, monkeypatch):
        import dexiwa.platform.uitars as uitars_mod
        from dexiwa.agent import Agent

        seen = {}

        class _Hand:
            def frame(self):
                seen["frame"] = True
                return _shot()

            def look(self, shot, question):
                seen["question"] = question
                return "a terminal and a browser window"

        monkeypatch.setattr(uitars_mod, "SHARED_HAND", _Hand())
        out = Agent.look_at_screen(object(), "what do you see")
        assert out == {"ok": True,
                      "description": "a terminal and a browser window",
                      "via": "uitars"}
        assert seen["frame"] is True and seen["question"] == "what do you see"

    def test_a_down_island_is_an_honest_error(self, monkeypatch):
        import dexiwa.platform.uitars as uitars_mod
        from dexiwa.agent import Agent

        monkeypatch.setattr(uitars_mod, "SHARED_HAND", None)
        out = Agent.look_at_screen(object(), "what do you see")
        assert out["ok"] is False
        assert "eyes are down" in out["error"]
        assert "llama-server" in out["error"]

    def test_an_empty_reply_is_an_honest_error(self, monkeypatch):
        import dexiwa.platform.uitars as uitars_mod
        from dexiwa.agent import Agent

        class _Hand:
            def frame(self):
                return _shot()

            def look(self, shot, question):
                return "   "

        monkeypatch.setattr(uitars_mod, "SHARED_HAND", _Hand())
        out = Agent.look_at_screen(object(), "what do you see")
        assert out["ok"] is False
        assert "replied with nothing" in out["error"]

    def test_the_island_transport_failure_is_clean(self, monkeypatch):
        import dexiwa.platform.uitars as uitars_mod
        from dexiwa.agent import Agent

        class _Hand:
            def frame(self):
                return _shot()

            def look(self, shot, question):
                raise uitars_mod.UITarsError("llama-server unreachable: x")

        monkeypatch.setattr(uitars_mod, "SHARED_HAND", _Hand())
        out = Agent.look_at_screen(object(), "what do you see")
        assert out["ok"] is False and out["error"].startswith("eyes:")

    def test_config_arms_the_island_evidence(self):
        from dexiwa.config import get_config

        cfg = get_config()
        assert getattr(cfg, "uitars_evidence", False) is True
        assert "dexiwa/ground" in getattr(cfg, "uitars_evidence_dir", "")
        assert getattr(cfg, "uitars_max_tokens", 18) >= 48
        assert getattr(cfg, "recheck_enabled", False) is True


# ------------------- the hands lane says the honest thing ---------------


class TestTheSequenceRecheck:
    def _agent(self):
        from dexiwa.agent import Agent
        from dexiwa.tools.registry import Registry

        class _Cfg:
            max_tool_rounds = 1
            tool_failure_budget = 1
            brain_model = "m"
            vision_model = "m"
            num_ctx = 8192

        reg = Registry()

        reg.register("uitars_click", "d", {"type": "object"},
                     lambda ctx, args: {"ok": True})
        reg.register("type_text", "d", {"type": "object"},
                     lambda ctx, args: {"ok": True})
        reg.register("press_key", "d", {"type": "object"},
                     lambda ctx, args: {"ok": True})
        agent = Agent(_Cfg(), None, reg, None, None, object(), None,
                      lambda t: None)
        agent.status_cb = lambda m: None
        return agent

    def test_no_change_spoken_honestly(self, monkeypatch, capsys):
        import dexiwa.platform.recheck as recheck

        frame = Image.new("RGB", (640, 360), (7, 7, 7))
        monkeypatch.setattr(recheck, "probe_frame", lambda: frame)
        res = self._agent().handle(
            "now click on the searchbar and type youtube.com")
        assert res["route"] == "hands"
        assert "the screen did not change" in res["spoken"]
        assert "evidence" in res["spoken"]
        out = capsys.readouterr().out
        assert "[hands] recheck: no-change" in out

    def test_a_real_effect_keeps_the_plain_success(self, monkeypatch,
                                                   capsys):
        import dexiwa.platform.recheck as recheck

        frames = iter([Image.new("RGB", (640, 360), (7, 7, 7)),
                       Image.new("RGB", (640, 360), (250, 250, 250))])
        monkeypatch.setattr(recheck, "probe_frame", lambda: next(frames))
        res = self._agent().handle(
            "now click on the searchbar and type youtube.com")
        assert res["route"] == "hands"
        assert "did not change" not in res["spoken"]
        assert res["spoken"].endswith(", meow!")
        out = capsys.readouterr().out
        assert "[hands] recheck: changed" in out

    def test_the_recheck_kill_switch_restores_the_old_line(self,
                                                           monkeypatch):
        import dexiwa.platform.recheck as recheck

        monkeypatch.setenv(recheck.ENV, "off")
        res = self._agent().handle(
            "now click on the searchbar and type youtube.com")
        assert res["route"] == "hands"
        assert res["spoken"].endswith(", meow!")
        assert "did not change" not in res["spoken"]


# ------------------- uitars_click reports the verdict ------------------


class TestClickRecheck:
    def test_click_carries_the_verdict_and_the_evidence(self, monkeypatch):
        import dexiwa.tools.uitars_tools as ut
        from dexiwa.platform import recheck
        from dexiwa.platform.interfaces import Point

        class _Hand:
            last_evidence = "/tmp/fake-evidence.png"
            masked = []

            def locate(self, target, roi_center=None):
                return Point(500, 400)

            def click(self, x, y, button="left", count=1, check=None):
                pass

        monkeypatch.setattr(recheck, "probe_frame",
                            lambda: Image.new("L", (320, 180), 10))
        monkeypatch.setattr(ut, "_fresh_for_grounding",
                            lambda: {"fresh": "quiet", "fresh_ms": 1})
        monkeypatch.setattr("dexiwa.platform.settle.settle_after_action",
                            lambda *a, **k: {"settle": "idle",
                                             "settle_ms": 1})

        class _Ctx:
            state = {}

        out = ut._make_uitars_click(_Hand())(_Ctx(), {"target": "the bar"})
        assert out["ok"] is True
        assert out["recheck"] == "no-change"
        assert "did not visibly change" in out["note"]
        assert out["evidence"] == "/tmp/fake-evidence.png"

    def test_click_changed_verdict_has_no_note(self, monkeypatch):
        import dexiwa.tools.uitars_tools as ut
        from dexiwa.platform import recheck
        from dexiwa.platform.interfaces import Point

        class _Hand:
            last_evidence = None

            def locate(self, target, roi_center=None):
                return Point(1, 2)

            def click(self, x, y, button="left", count=1, check=None):
                pass

        frames = iter([Image.new("L", (320, 180), 0),
                       Image.new("L", (320, 180), 255)])
        monkeypatch.setattr(recheck, "probe_frame", lambda: next(frames))
        monkeypatch.setattr(ut, "_fresh_for_grounding", lambda: {})
        monkeypatch.setattr("dexiwa.platform.settle.settle_after_action",
                            lambda *a, **k: {"settle": "idle",
                                             "settle_ms": 1})

        class _Ctx:
            state = {}

        out = ut._make_uitars_click(_Hand())(_Ctx(), {"target": "the bar"})
        assert out["ok"] is True
        assert out["recheck"] == "changed"
        assert "note" not in out or "did not visibly change" not in out.get("note", "")

    def test_no_capture_backend_is_unknown_not_a_failure(self, monkeypatch):
        import dexiwa.tools.uitars_tools as ut
        from dexiwa.platform import recheck
        from dexiwa.platform.interfaces import Point

        class _Hand:
            last_evidence = None

            def locate(self, target, roi_center=None):
                return Point(1, 2)

            def click(self, x, y, button="left", count=1, check=None):
                pass

        monkeypatch.setattr(recheck, "probe_frame", lambda: None)
        monkeypatch.setattr(ut, "_fresh_for_grounding", lambda: {})
        monkeypatch.setattr("dexiwa.platform.settle.settle_after_action",
                            lambda *a, **k: {"settle": "idle",
                                             "settle_ms": 1})

        class _Ctx:
            state = {}

        out = ut._make_uitars_click(_Hand())(_Ctx(), {"target": "the bar"})
        assert out["ok"] is True and out["recheck"] == "unknown"
