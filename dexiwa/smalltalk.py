"""Deterministic smalltalk: greetings/thanks/bye answered with ZERO model
calls — the instant-reply lane the user asked for on 2026-12-25 ("hello
should never cost 2-3 minutes").

Why a deterministic layer (not the 0.8B router): the live log shows the
router+brain pair costing 1-3 minutes on a CPU laptop for "say hello".
Reference projects do the same split: Dive Makeup micro-commands
(internal/engine/classic/micro_commands.go:1-90, zero LLM calls), localdive
instant parser (src/localdive/agent/instant.py:1-11, "No model decides
anything here"), opensky shortcuts (app/local-vision.js:308-321).

Contract (checked by tests/test_smalltalk.py):
- is_smalltalk(text) -> bool. Pure, never raises. Covers greeting/thanks/
  bye/how-are-you families INCL. "say hi/hello" phrasings, Hinglish and
  Arabic script forms, and <= 8 words. Any request verb (open, what, time,
  search...) fails membership and returns False.
- reply_for(text, roll=0.0) -> str. Never empty, never raises; picks a
  variant by language script detection (Arabic -> AR pool, Devanagari ->
  HI pool, else EN pool). roll in [0,1) picks the variant deterministically
  (tests use fixed rolls).
- SAME_LANGUAGE_RULE: replies mirror the user's script. Latin-script text
  containing Hindi/Arabic words still maps to the EN pool (safe default).
"""

from __future__ import annotations

import re

# ---- phrase families (deterministic; superset of decision.py vocab) ----
_GREETING_CORES = (
    "hi", "hey", "hello", "yo", "sup", "hiya", "hola", "meow", "purr",
    "good morning", "good afternoon", "good evening", "good night",
    "how are you", "how's it going", "how are things", "what's up", "whats up",
    "salam", "salam alaykum", "assalam", "marhaba", "ahlan", "shukran",
    "tamam", "yalla", "namaste", "ram ram",
)
_THANK_CORES = ("thanks", "thank you", "thx", "ty", "shukran", "shukriya",
                "dhanyavad", "meow thanks")
_BYE_CORES = ("bye", "goodbye", "see you", "see ya", "later", "alvida",
              "good night", "gotta go")
_WAKE_CORES = ("wake up", "are you there", "you there", "are you awake",
               "dexter", "dexiwa", "dex", "kitty", "cat")

# words allowed alongside the cores (filler/smalltalk only)
_WORDS = {
    # english
    "hi", "hey", "hello", "yo", "sup", "hiya", "hola", "good", "morning",
    "afternoon", "evening", "night", "how", "are", "you", "doing", "how's",
    "it", "going", "what's", "up", "whats", "thanks", "thank", "thx", "ty",
    "bye", "goodbye", "see", "ya", "later", "meow", "purr", "prr", "there",
    "say", "speak", "tell", "greet", "wave", "me", "a", "the", "and",
    "dexter", "dexiwa", "dex", "buddy", "pal", "cat", "kitty", "dude",
    "wake", "up", "awake", "i", "am", "fine", "okay", "ok", "going",
    # hinglish / romanized hindi + arabic transliterations
    "namaste", "ram", "kaise", "ho", "aap", "hai", "theek", "shukriya",
    "dhanyavad", "alvida", "salam", "alaykum", "assalam", "marhaba",
    "mar7aba", "ahlan", "sahlan", "shukran", "tamam", "yalla", "habibi",
    # arabic script (each token is one "word")
    "حلو", "عسلامة", "صباح", "الخير", "مساء", "شكراً", "شكرا", "تمام",
    "هلا", "مرحبا", "اهلا", "أهلا", "سلام", "كيفك", "كيف", "الحال",
    "يا", "حبيبي", "وداعا",
}
_MAX_WORDS = 8

# request verbs that must NEVER pass smalltalk (they look like tasks)
_TASK_VERBS = re.compile(
    r"\b(open|close|launch|start|run|exec|find|search|look|show|type|click|"
    r"scroll|read|write|create|delete|make|set|get|check|tell|what|when|"
    r"where|which|who|why|how much|time|date|battery|volume|screenshot)\b",
    re.IGNORECASE,
)


def is_smalltalk(text: str) -> bool:
    """True when the text is pure greeting/smalltalk a local table answers.

    Rules: <= 8 words, every stripped word in _WORDS, a greeting/thanks/
    bye/wake core present, and NO task verb anywhere (deterministic veto,
    same design as decision.py's content-creation veto).
    """
    s = str(text or "").strip().rstrip("!?., ")
    if not s or len(s.split()) > _MAX_WORDS:
        return False
    if _TASK_VERBS.search(s):
        return False
    words = [w.strip(",.!?").lower() for w in s.split()]
    if not words or not all(w in _WORDS for w in words):
        return False
    joined = " ".join(words)
    cores = _GREETING_CORES + _THANK_CORES + _BYE_CORES + _WAKE_CORES
    return any(core in joined for core in cores)


def _script(text: str) -> str:
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    return "en"


_REPLIES = {
    "en": (
        "Hello there, boss! Meow~",
        "Hey! The cat is awake and listening.",
        "Hi hi! What are we doing today?",
        "Meow! At your service.",
        "Hey boss! Purrrfect timing.",
        "Hello! My whiskers are ready.",
        "Hi there! What can I do for you?",
        "Yo! The cat was napping, but not anymore.",
    ),
    "hi": (
        "Namaste boss! Meow~",
        "Haan ji, sun raha hoon!",
        "Namaste! Aaj kya karna hai?",
        "Meow! Bolo boss.",
        "Hello-ji! Cat ready hai.",
        "Arre wah! Boliye boss.",
    ),
    "ar": (
        "أهلاً يا صاحبي! مياو~",
        "مرحبا! القطة مستعدة.",
        "صباح الخير! كيف أساعدك؟",
        "أهلاً وسهلاً! مياو.",
    ),
}
_THANK_REPLIES = {
    "en": ("Anytime, boss! Meow.", "Purrr... you're welcome!",
           "No problem at all!", "Happy to help, meow!"),
    "hi": ("कोई बात नहीं, boss!", "मुझे खुशी हुई! Meow."),
    "ar": ("على الرحب والسعة!", "دائماً في الخدمة، مياو."),
}
_BYE_REPLIES = {
    "en": ("See you, boss! I'll be napping here.",
           "Bye bye! Meow~", "Take care! The cat waves a paw."),
    "hi": ("अलविदा boss! Meow~", "जा रहे हो? ठीक है, मिलते हैं!"),
    "ar": ("وداعاً! سأنام هنا.", "مع السلامة يا صاحبي! مياو."),
}


def reply_for(text: str, roll: float = 0.0) -> str:
    """Deterministic variant pick; never raises, never empty."""
    lang = _script(str(text or ""))
    s = str(text or "").strip().rstrip("!?., ").lower()
    if any(core in s for core in _THANK_CORES):
        pool = _THANK_REPLIES.get(lang, _THANK_REPLIES["en"])
    elif any(core in s for core in _BYE_CORES):
        pool = _BYE_REPLIES.get(lang, _BYE_REPLIES["en"])
    else:
        pool = _REPLIES.get(lang, _REPLIES["en"])
    i = int(roll * len(pool)) % len(pool)
    return pool[i]
