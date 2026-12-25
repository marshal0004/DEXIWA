"""Turns the microphone into the sentences of the user.

TRANSPLANTED from localdive src/localdive/voice/listener.py (Apache-2.0).
The EchoFilter is replaced by a no-op pass-through (dexiwa's TTS plays
through aplay in a separate process, so the mic-minus-reference AEC of
localdive is out of scope here; the hook point stays).
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from .audio import SAMPLE_RATE, AudioError, Microphone, refresh_devices
from .stt import Utterance

BEFORE = 0.5
"""Seconds from before the first detected sound that belong to a sentence."""
BEFORE_KEY = 0.3
"""The same for push to talk: people start to speak while they press the key."""
AFTER_KEY = 0.25
"""Seconds that are still heard after the talk key is released."""
PAUSE = 0.35
"""Silence that ends a sentence which is known to be complete, such as "stop"."""
LONG_PAUSE = 0.8
"""Silence that ends every other sentence."""
LONGEST = 30.0
"""A longer sentence is cut."""
_DEVICE_TIMEOUT = 2.0

OnEvent = Callable[[str, Any], None]


class EchoFilter:
    """No-op stand-in for localdive's mic-minus-reference AEC."""

    def reference(self, size: int) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    def clean(self, block: np.ndarray, reference: np.ndarray) -> list[np.ndarray]:
        return [block]


class Detector(Protocol):
    def is_speech(self, block: np.ndarray) -> bool: ...

    def reset(self) -> None: ...


class Recognizer(Protocol):
    def begin(self) -> Utterance: ...


class Sentences:
    """Cuts a stream of audio blocks into sentences and reports them with ``on_event``:

    ``level`` (loudness of a block), ``start`` (loudness, somebody speaks), ``partial`` (text so
    far) and ``final`` (text, empty when it was noise). All times are measured in audio, so a
    busy computer cuts a sentence at the same place as a fast one.
    """

    def __init__(
        self,
        recognizer: Recognizer,
        detector: Detector,
        on_event: OnEvent,
        *,
        hands_free: bool = True,
        complete: Callable[[str], bool] = lambda text: False,
    ) -> None:
        self._recognizer = recognizer
        self._detector = detector
        self._on_event = on_event
        self._hands_free = hands_free
        self._complete = complete
        self._before: deque[np.ndarray] = deque()
        self._held = False
        self._utterance: Utterance | None = None
        self._partial = ""
        self._text: str | None = None
        self._quiet = 0.0
        self._length = 0.0

    def feed(self, block: np.ndarray) -> None:
        loudness = _rms(block)
        self._on_event("level", loudness)
        speech = self._detector.is_speech(block)
        if self._utterance is None:
            self._before.append(block)
            _keep(self._before, BEFORE)
            if self._hands_free and speech:
                self._begin()
            return
        self._listen(block)
        seconds = block.size / SAMPLE_RATE
        self._length += seconds
        if self._length >= LONGEST:
            self._end()
        elif self._held:
            self._quiet = 0.0
        elif not self._hands_free:
            self._quiet += seconds
            if self._quiet >= AFTER_KEY:
                self._end()
        elif speech:
            self._quiet, self._text = 0.0, None
        else:
            self._quiet += seconds
            if self._text is None and self._quiet >= PAUSE:
                self._text = self._utterance.text()
                if self._complete(self._text):
                    self._end()
            elif self._quiet >= LONG_PAUSE:
                self._end()

    def hold(self, active: bool) -> None:
        """The talk key went down or up."""
        self._held = active
        if active and self._utterance is None:
            _keep(self._before, BEFORE_KEY)
            self._begin()

    def reset(self) -> None:
        """Forget what was heard, for example because the microphone was muted."""
        self._held = False
        self._utterance = None
        self._before.clear()
        self._detector.reset()

    def _begin(self) -> None:
        self._utterance = self._recognizer.begin()
        self._partial, self._text = "", None
        self._quiet = self._length = 0.0
        before = list(self._before)
        self._before.clear()
        self._on_event("start", max((_rms(block) for block in before), default=0.0))
        for block in before:
            self._listen(block)

    def _listen(self, block: np.ndarray) -> None:
        assert self._utterance is not None
        text = self._utterance.feed(block)
        if text and text != self._partial:
            self._partial = text
            self._on_event("partial", text)

    def _end(self) -> None:
        assert self._utterance is not None
        text = self._utterance.text() if self._text is None else self._text
        self._utterance = None
        self._on_event("final", text)


class Listener:
    """Runs Sentences on the microphone, on a thread of its own.

    ``on_event`` is called on that thread. Besides the events of Sentences it gets
    ``microphone`` with the reason when the device stops, and with "" when it is back.
    """

    def __init__(
        self,
        sentences: Sentences,
        on_event: OnEvent,
        echo: EchoFilter,
        *,
        device: int | str | None = None,
    ) -> None:
        self._sentences = sentences
        self._on_event = on_event
        self._echo = echo
        self._inbox: queue.SimpleQueue[
            Callable[[], None] | tuple[np.ndarray, np.ndarray] | None
        ] = queue.SimpleQueue()
        self._microphone = Microphone(self._on_block, device)
        self._muted = False
        self._waited = False
        self._lost = False
        self._microphone.open()
        self._thread = threading.Thread(target=self._run, name="dexiwa-listener", daemon=True)
        self._thread.start()

    def hold(self, active: bool) -> None:
        """Push to talk: the key went down or up."""
        self._inbox.put(lambda: self._sentences.hold(active))

    def mute(self, muted: bool) -> None:
        """Close the microphone, or open it again."""
        self._inbox.put(lambda: self._mute(muted))

    def close(self) -> None:
        self._microphone.close()
        self._inbox.put(None)

    def _on_block(self, block: np.ndarray) -> None:
        self._inbox.put((block, self._echo.reference(block.size)))

    def _mute(self, muted: bool) -> None:
        self._muted = muted
        self._sentences.reset()
        if muted:
            self._microphone.close()
        else:
            self._revive()

    def _run(self) -> None:
        while True:
            try:
                item = self._inbox.get(timeout=_DEVICE_TIMEOUT)
            except queue.Empty:
                if not self._muted:
                    self._revive()
                continue
            if item is None:
                return
            if callable(item):
                item()
            elif not self._muted:
                self._waited = False
                if self._lost:
                    self._lost = False
                    self._on_event("microphone", "")
                for block in self._echo.clean(*item):
                    self._sentences.feed(block)

    def _revive(self) -> None:
        """No sound arrives: the device was unplugged or the computer slept. Open it again."""
        reason = "it delivers no sound" if self._waited else ""
        self._waited = True
        self._microphone.close()
        try:
            refresh_devices()
            self._microphone.open()
        except AudioError as error:
            reason = str(error)
        if reason and not self._lost:
            self._lost = True
            self._on_event("microphone", reason)


def _rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(block))))


def _keep(blocks: deque[np.ndarray], seconds: float) -> None:
    """Drop the oldest blocks until at most ``seconds`` of audio are left."""
    total = sum(block.size for block in blocks)
    while blocks and total - blocks[0].size >= seconds * SAMPLE_RATE:
        total -= blocks.popleft().size
