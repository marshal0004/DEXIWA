"""Tests for the real-Dexter sprite player (Module 5 contracts).

Pure PIL/logic tests — no Qt, no display. The real webp assets are present
in the repo (extracted from the user's dexter-code), so decoding is verified
against ground truth frame counts recorded in the manifest.
"""

import pytest

from dexiwa.cat import AnimPlayer, ClipBook, SpriteBook, state_to_clip

BOOK = ClipBook.load()
SPRITES = SpriteBook.load()


class TestClipBook:
    def test_loads_real_manifest(self):
        assert len(BOOK.clips) >= 35
        assert len(BOOK.sprites) >= 20

    def test_core_state_clips_exist(self):
        for clip in (
            "idle", "armed", "listening", "listening-in", "listening-out",
            "thinking", "thinking-in", "thinking-out", "speaking",
            "walk-left", "walk-right", "drag-left", "drag-right",
            "sleep-down", "asleep-idle", "sit-down", "sit-idle",
            "portal-in", "portal-out", "react-success", "react-idea",
            "react-confused", "react-sad", "react-error",
            "amb-coffee", "amb-reading", "launch-entrance",
        ):
            assert BOOK.has(clip), f"missing clip {clip}"

    def test_clip_definitions(self):
        idle = BOOK.clip("idle")
        assert idle["source"] == "dex-waiting"
        assert idle["mode"] == "loop"
        assert idle["fps"] >= 1
        walk = BOOK.clip("walk-left")
        assert walk["source"] == "dex-walking"
        assert walk["facing"] == "left"
        think = BOOK.clip("thinking")
        assert think["range"][0] <= think["range"][1]

    def test_unknown_clip_raises(self):
        with pytest.raises(KeyError):
            BOOK.clip("no-such-clip")

    def test_every_clip_source_sprite_exists(self):
        for name, c in BOOK.clips.items():
            assert c["source"] in BOOK.sprites, f"{name} -> missing {c['source']}"
            assert SPRITES.source(c["source"]).path.is_file()


class TestSpriteBook:
    def test_decode_real_frames(self):
        # dex-waiting is the idle sprite; must decode to RGBA PIL images
        src = SPRITES.source("dex-waiting")
        im = src.frame(0)
        assert im.size[0] > 0
        assert im.mode == "RGBA"

    def test_frame_wraparound(self):
        src = SPRITES.source("dex-waiting")
        src.ensure()
        assert src.n >= 1
        again = src.frame(src.n)  # wraps to 0
        assert again.size == src.frames[0].size

    def test_missing_sprite_raises(self):
        with pytest.raises(FileNotFoundError):
            SPRITES.frame("not-a-sprite", 0)

    def test_ranges_within_frame_counts(self):
        for name, c in BOOK.clips.items():
            if "range" in c:
                info = BOOK.sprites[c["source"]]
                lo, hi = c["range"]
                assert 0 <= lo <= hi < info["frames"], (
                    f"{name}: range {c['range']} vs {info['frames']} frames"
                )


class TestAnimPlayer:
    def test_play_and_loop(self):
        p = AnimPlayer(BOOK)
        p.play("idle")
        lo, hi = BOOK.clip("idle").get("range", [0, 0])
        assert p.frame()[2] == lo
        seen = set()
        for _ in range(20):
            p.tick()
            seen.add(p.frame()[2])
        assert len(seen) >= 1
        assert not p.done  # loops never finish

    def test_once_clip_finishes(self):
        p = AnimPlayer(BOOK)
        p.play("listening-in")  # once, range [0,5]
        for _ in range(30):
            p.tick()
            if p.done:
                break
        assert p.done
        assert p.frame()[2] == BOOK.clip("listening-in")["range"][1]

    def test_play_unknown_raises(self):
        p = AnimPlayer(BOOK)
        with pytest.raises(KeyError):
            p.play("garbage")

    def test_replay_same_clip_restarts_if_done(self):
        p = AnimPlayer(BOOK)
        p.play("listening-in")
        for _ in range(30):
            p.tick()
        assert p.done
        p.play("listening-in")  # restart after done
        assert p.frame_idx == 0 and not p.done

    def test_fps_from_definition(self):
        p = AnimPlayer(BOOK)
        p.play("walk-left")
        assert p.fps() == BOOK.clip("walk-left")["fps"]


class TestStateMapping:
    def test_every_state_maps_to_real_clip(self):
        import dexiwa.cat as cat

        for state in cat.STATE_CLIPS:
            clip = state_to_clip(state)
            assert BOOK.has(clip), f"{state} -> {clip} missing"

    def test_state_clips_exact_pairs(self):
        """Contract: each agent state maps to its SPECIFIC Dexter clip.

        Weak "maps to some clip" checks survived a mutation that pointed
        'thinking' at 'idle' (Phase 5 mutation gate, 2026-12-23). This
        pins the full exact mapping — any substitution must fail here.
        """
        import dexiwa.cat as cat

        expected = {
            "idle": "idle", "armed": "armed",
            "listening": "listening", "listening_in": "listening-in",
            "listening_out": "listening-out",
            "thinking": "thinking", "thinking_in": "thinking-in",
            "thinking_out": "thinking-out", "speaking": "speaking",
            "walk_left": "walk-left", "walk_right": "walk-right",
            "drag_left": "drag-left", "drag_right": "drag-right",
            "sleep": "asleep-idle", "sleep_down": "sleep-down",
            "sleep_up": "sleep-up", "sit_down": "sit-down",
            "sit_idle": "sit-idle", "stand_up": "stand-up",
            "portal_in": "portal-in", "portal_out": "portal-out",
            "drop": "drop", "thumbs_up": "react-success",
            "idea": "react-idea", "confused": "react-confused",
            "sad": "react-sad", "angry": "react-error",
            "coffee": "amb-coffee", "reading": "amb-reading",
            "glasses": "amb-glasses", "phone": "amb-phone",
            "clipboard": "amb-clipboard", "hero": "launch-entrance",
            "siu": "react-siu", "six_seven": "react-six-seven",
        }
        assert cat.STATE_CLIPS == expected, (
            "state->clip mapping drifted from the Dexter contract"
        )

    def test_unknown_state_raises(self):
        with pytest.raises(KeyError):
            state_to_clip("flying")

    def test_agent_core_states_covered(self):
        for s in ("idle", "listening_in", "thinking", "speaking",
                  "walk_left", "sleep", "drag_left"):
            state_to_clip(s)
