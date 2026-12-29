"""The self-echo guard: the cat must not hear its own voice.

TRANSPLANTED doctrine from RustamovAkrom/JARVIS core/echo.py + main.py
(2026-12-27): "streaming the microphone during the tail gap is how an
assistant hears its own last sentence and answers itself."

DEXIWA already has the v6 blanket mute (speech.py ECHO_TAIL_S: while the
piper wav plays + 0.3 s, the mic stays muted). The guard here is the SECOND
layer for everything the blanket cannot cover, all seen live:

  * synthesis latency — piper renders the wav BEFORE playback starts, so
    there is a window where the cat is 'about to speak' with the mic open;
  * queue lag — a sentence's audio can land in the listener's block queue
    just before the mute window opens, decode AFTER it, and arrive as a
    final transcript of the cat's own words;
  * a second playback overlapping the first (ambient sounds, greeting
    racing a reply) — the mute window tracks only one playback;
  * loudspeakers + short tail — the room keeps talking after 0.3 s.

JARVIS solves this acoustically (band energies subtracted from the mic
signal, a learned echo gain). DEXIWA's TTS plays in a subprocess (aplay) —
the reference audio never flows through Python — so the acoustic path is
out of reach. The DOMAIN we CAN guard is text: the cat knows exactly what
it just said. A transcript that is (mostly) a repetition of the cat's own
recent words inside a short window after speech is echo, not a user turn.

The two rules, both deliberately cheap and pure:

  1. TIMING: only transcripts that arrive within ECHO_WINDOW_S of the
     cat finishing a sentence are candidates (default 8 s — generous,
     covering queue lag + long tails; a human replying that fast is
     exactly the interrupt we keep, which is why rule 2 decides, not time).
  2. CONTENT: the same folded WORDS as the cat just said. Exact sequence
     always drops; containment (how much of the transcript is the cat's
     own words) at ECHO_CONTAINMENT drops fragments the mic caught of a
     tail, mirroring JARVIS's "echo cancels almost completely, a second
     voice cannot be cancelled by ours" — "close firefox now" after
     "firefox is open now" is 2/3 the cat's words and stays a user turn.

What is deliberately NOT done: no fuzzy filtering outside the window (the
user may quote the cat later — that must pass), no dropping of transcripts
that contain the spoken text plus a new instruction ("dexiwa open firefox"
right after the cat said "firefox is open" must go through — the +word
margin keeps it). Both edges are pinned in tests/test_echo_guard.py.

Contract (pure, headless, injectable clock):
- EchoGuard(clock=...) with note_spoken(text, t) and allow(text, t) -> bool.
- allow() NEVER drops a transcript with no spoken history or after the
  window; exact echo always drops; containment-dense fragments drop;
  transcripts with ECHO_NEW_WORD_MARGIN+ new words always pass.
- folded() comparison (JARVIS appidentity.fold rule, word-wise) so
  case/accents never keep an echo alive.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

#: seconds after speech during which echo-similarity is checked
ECHO_WINDOW_S = 8.0
#: CONTAINMENT (transcript-words inside the spoken line) at which a
#: transcript counts as the cat's own echo fragment: Jaccard fails here —
#: it punishes the transcript for words the cat ADDED ("close firefox
#: now" vs "firefox is open now" scores 0.33 Jaccard but 0.67 containment,
#: and must pass); containment only asks: how much of what you said is
#: just the cat's own words. 0.8: "firefox for you" after "opening
#: firefox for you now boss" is 3/3 -> echo; "close firefox now" is 2/3 -> a
#: user turn.
ECHO_CONTAINMENT = 0.80
#: words of margin: a transcript with this many NEW words beyond the
#: spoken text is a user adding an instruction, never echo
ECHO_NEW_WORD_MARGIN = 2

_PUNCT = re.compile(r"[^0-9a-zA-Z]+")


def _fold(text: str) -> str:
    """JARVIS appidentity.fold: decompose, drop marks, keep letters/digits."""
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return _PUNCT.sub("", text).casefold()


def _words(text: str) -> list[str]:
    """Folded words of a sentence (fold() itself is for NAMES — it strips
    spaces; sentences need their words kept apart)."""
    out = []
    for word in str(text or "").split():
        word = unicodedata.normalize("NFKD", word)
        word = "".join(ch for ch in word if not unicodedata.combining(ch))
        word = _PUNCT.sub("", word).casefold()
        if word:
            out.append(word)
    return out


def similarity(a: str, b: str) -> float:
    """Word-level Jaccard overlap of two texts (1.0 = same word set)."""
    wa, wb = set(_words(a)), set(_words(b))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


class EchoGuard:
    """Drop the cat's own words coming back through the mic."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock
        #: list of (folded_text, words, t) — the cat's recent lines
        self._spoken: list[tuple[str, list[str], float]] = []

    # -- the speak pipeline calls this BEFORE audio starts (and also for
    # -- terminal-only replies: text counts even when no audio played)
    def note_spoken(self, text: str, t: float | None = None) -> None:
        t = self._now() if t is None else float(t)
        words = _words(text)
        if not words:
            return
        self._spoken.append((" ".join(words), words, t))
        # keep only what can still be inside the window
        self._spoken = [s for s in self._spoken
                        if self._now() - s[2] <= ECHO_WINDOW_S]

    def allow(self, text: str, t: float | None = None) -> bool:
        """True = a real user turn; False = the cat's echo (drop it)."""
        t = self._now() if t is None else float(t)
        words = _words(text)
        if not words or not self._spoken:
            return True
        for spoken, spoken_words, said_at in self._spoken:
            age = t - said_at
            if age < 0 or age > ECHO_WINDOW_S:
                continue
            # exact echo (same folded words, same order): always drop
            if words == spoken_words:
                return False
            # the user quoting AND adding an instruction: never echo
            if len(words) - len(spoken_words) >= ECHO_NEW_WORD_MARGIN:
                continue
            # the transcript is clearly shorter than the spoken line: the
            # mic caught a fragment — echo when what you said is ~all the
            # cat's own words (containment, not Jaccard: see ECHO_CONTAINMENT)
            overlap = len(set(words) & set(spoken_words))
            if overlap / len(words) >= ECHO_CONTAINMENT:
                return False
        return True

    def _now(self) -> float:
        import time

        return self._clock() if self._clock is not None else time.time()

    # -- so the convo log can show the drops (v7 discipline: what the cat
    # -- hears, including what it refused to hear)
    def reason(self, text: str, t: float | None = None) -> str:
        return f"echo guard dropped: {str(text)[:60]!r} (own voice)"
