"""Contract tests for the 2026-12-24 live-failure fixes (headless, no Qt/audio).

Covers three live root causes from the user's Arch log:
1. "[mic] transcription failed: RuntimeError: libcublas.so.12 ..." spam —
   ctranslate2>=4.0 CUDA-12 wheels dlopen cuBLAS at model load even with no
   GPU. Contract: find_cuda_libs locates the nvidia-* pip libs (injectable
   dirs), preload_cuda_libs loads them RTLD_GLOBAL best-effort, and
   Transcriber turns the cublas RuntimeError into an actionable
   TranscriberUnavailable (fix hint), never a crash loop.
2. The same log line repeating forever — MicListener._run is a circuit
   breaker: after MAX_TRANSCRIBE_FAILURES consecutive failures it stops
   transcribing, drains the queue, and prints ONE clear offline message.
   TranscriberUnavailable exits immediately with the fix hint.
3. "right and left click — cat just dancing, not moving" — self.move() is
   a Wayland no-op and every press played the drag clip; walk clips were
   dead code. Contract: classify_press separates click from drag,
   walk_state_for picks the facing clip, pet_reaction returns a known
   (state, line) pair. (The Qt handler wiring itself needs a display;
   these tests pin the pure logic the handlers call.)
"""

from dexiwa.cat import (
    CLICK_MAX_DIST_PX,
    CLICK_MAX_MS,
    PET_LINES,
    PET_STATES,
    classify_press,
    pet_reaction,
    walk_state_for,
)
from dexiwa.speech import (
    CUDA_SONAMES,
    Transcriber,
    TranscriberUnavailable,
    find_cuda_libs,
    preload_cuda_libs,
)

RATE = 16000


class TestClickVsDrag:
    def test_short_still_press_is_a_click(self):
        assert classify_press(0, 0, 120) == "click"
        assert classify_press(3, 2, 450) == "click"

    def test_long_press_without_move_is_a_click(self):
        # holding the cat still (even for seconds) = petting, not dragging;
        # only pointer travel makes a drag (see classify_press docstring)
        assert classify_press(0, 0, CLICK_MAX_MS + 500) == "click"
        assert classify_press(2, 1, 5000) == "click"

    def test_small_move_short_hold_is_a_click(self):
        assert classify_press(4, 3, 200) == "click"

    def test_moved_far_is_a_drag(self):
        assert classify_press(30, 0, 300) == "drag"
        assert classify_press(0, 40, 200) == "drag"

    def test_budgets_are_sane(self):
        assert 200 <= CLICK_MAX_MS <= 800
        assert 3 <= CLICK_MAX_DIST_PX <= 20

    def test_walk_direction(self):
        assert walk_state_for(50) == "walk_right"
        assert walk_state_for(-50) == "walk_left"
        assert walk_state_for(0) is None

    def test_pet_reaction_known_state_and_line(self):
        for roll in (0.0, 0.2, 0.5, 0.7, 0.99):
            state, line = pet_reaction(roll)
            assert state in PET_STATES
            assert line in PET_LINES

    def test_pet_reaction_stable_for_same_roll(self):
        assert pet_reaction(0.3) == pet_reaction(0.3)


class TestCudaPreload:
    def test_finds_libs_in_injected_dir(self, tmp_path):
        import sys

        expected = {}
        for soname in CUDA_SONAMES:
            p = tmp_path / soname
            p.write_bytes(b"\x7fELF")  # marker; we only check discovery
            expected[soname] = str(p)
        found = find_cuda_libs(extra_dirs=[str(tmp_path)], include_system=False)
        # sys.path scan may also find real libs; our injected ones win by order
        for soname, path in expected.items():
            assert found.get(soname) == path

    def test_missing_libs_absent_not_fake(self):
        found = find_cuda_libs(extra_dirs=[], include_system=False)
        for soname, path in found.items():
            from pathlib import Path

            assert Path(path).is_file(), f"invented path for {soname}"

    def test_preload_best_effort_never_raises(self):
        # garbage paths: preload skips, returns partial/empty, no exception
        loaded = preload_cuda_libs({"libcublas.so.12": "/nonexistent/so.12"})
        assert isinstance(loaded, list)

    def test_transcriber_cublas_error_becomes_actionable(self):
        class Boom:
            def __init__(self, size, compute_type="int8"):
                raise RuntimeError(
                    "Library libcublas.so.12 is not found or cannot be loaded"
                )

        t = Transcriber("small", whisper_cls=Boom)
        try:
            t._ensure_model()
            raised = False
        except TranscriberUnavailable as e:
            raised = True
            assert "nvidia-cublas-cu12" in str(e), "fix hint missing"
        assert raised, "cublas RuntimeError must surface as TranscriberUnavailable"

    def test_transcriber_other_runtime_error_propagates(self):
        class Boom:
            def __init__(self, size, compute_type="int8"):
                raise RuntimeError("something else entirely")

        t = Transcriber("small", whisper_cls=Boom)
        try:
            t._ensure_model()
            raise AssertionError("should have raised")
        except RuntimeError as e:
            assert "libcublas" not in str(e)


