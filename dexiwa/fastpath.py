"""M1 — Instant command grammar: common commands with ZERO model calls.

Freefall steal: a tiny parser catches the most common desktop commands and
executes them in ~1ms, so the 4B brain never spins up for "scroll down".

Contract (spec, checked by tests/test_fastpath.py):
- match(text) returns {"tool", "args", "spoken"} for a known command, or
  None when nothing matches. It NEVER raises and NEVER invents a tool that
  is not in the rule table.
- Only safe, non-dangerous tools appear here (open_app, press_key, scroll,
  type_text, volume_set, volume_get, battery_status, clipboard_read,
  list_windows, screenshot). Dangerous work always goes to the LLM path.
- The result is dispatched through Registry.dispatch, so the guardrail
  still applies even on the instant path.
- spoken_for(tool, result) renders the deterministic cat reply for a
  dispatch result (used by both the instant path and the decision path).
"""

from __future__ import annotations

import re

# Deterministic spoken replies per tool (cat voice, no model involved).
SPOKEN: dict[str, str] = {
    "open_app": "Opening {app}, meow!",
    "open_url": "Opening {url}, meow!",
    "web_search": "Searching {engine} for {query}, meow!",
    "scroll": "Scrolled, meow!",
    "press_key": "Pressed {combo}, meow!",
    "type_text": "Typed it, meow!",
    "volume_set": "Volume set to {volume} percent, meow!",
    "volume_get": "The volume is {volume} percent.",
    "battery_status": "Battery is at {percent} percent, {status}.",
    "clipboard_read": "The clipboard says: {clip}",
    "list_windows": "You have {count} windows open, meow!",
    "screenshot": "Screenshot taken, meow!",
}

_MODIFIERS = {"ctrl", "alt", "shift", "super", "meta"}
_BARE_KEYS = {"esc", "enter", "tab", "space", "delete", "backspace", "home", "end"}
_SCROLL_STEP = 5  # notches per "scroll down"


def _combo_args(raw: str) -> dict | None:
    """Validate a key combo like ctrl+shift+t; None when untrusted."""
    parts = [p.strip() for p in raw.strip().split("+")]
    if not parts or any(not p or not re.fullmatch(r"[a-z0-9]{1,12}", p) for p in parts):
        return None
    for p in parts:
        if p not in _MODIFIERS and p not in _BARE_KEYS and p in ("rm", "sudo"):
            return None
    if len(parts) > 3:
        return None
    return {"combo": "+".join(parts)}


def _volume_args(m: re.Match) -> dict | None:
    v = m.group("v")
    if v is None or not v.isdigit():
        return None
    return {"percent": min(100, int(v))}


def _scroll_args(m: re.Match) -> dict | None:
    n = m.group("n")
    times = min(int(n), 20) if n else 1
    if m.string.startswith("scroll up"):
        return {"dy": -_SCROLL_STEP * times}
    return {"dy": _SCROLL_STEP * times}


def _search_args(m: re.Match) -> dict | None:
    """Clean query + explicit engine for the web_search tool.

    localdive donor (src/localdive/agent/commands.py:796 _search): the
    grammar hands the tool the CLEAN query text and the engine in its own
    slot -- the instruction verb NEVER rides inside the query. Live
    failure (2026-12-27): fastpath passed the full utterance, so the tool
    log showed web_search({'query': 'search youtube in firefox now'}) --
    the "search" verb leaked into the search terms. Engine verbs
    ("google X", "youtube X") become the explicit `engine` arg the
    web_search schema already defines; bare verbs ("search", "look up")
    are simply dropped. Reversed ("X on youtube") and politeness
    ("please", "now") shapes are still parsed downstream by
    websearch.parse_search.
    """
    from .tools.websearch import _ENGINE_WORDS

    verb = m.group("verb").lower()
    args: dict = {"query": m.group("q").strip()}
    if verb in _ENGINE_WORDS:
        args["engine"] = _ENGINE_WORDS[verb]
    return args


def _open_args(m: re.Match) -> dict | None:
    app = m.group("app").strip().rstrip(".!? ")
    if not app:
        return None
    # 2026-12-25 (RC-2, live failure "open chrome and search youtube"):
    # the old rule swallowed the WHOLE phrase as the app name, failed to
    # resolve it, and (worse) returned instantly with "That failed, meow."
    # Multi-step requests ("X and search Y", "X then Y") are NOT an app
    # name: refuse the instant lane and let the brain plan it properly.
    for marker in (" and ", " then ", " after ", " search ", " find ",
                  " look ", " with ", " in ", " for "):
        if marker in f" {app} ":
            return None
    return {"app": app}


# (compiled regex, tool name, args builder). First match wins.
_RULES: list[tuple[re.Pattern, str, object]] = [
    # URL rule BEFORE open_app: "open youtube.com" must not become an app
    # lookup (live log: "open chrome and search youtube.com" class bugs).
    (re.compile(
        r"^open (?P<url>(?:https?://)?[a-z0-9][a-z0-9.-]*\.[a-z]{2,}(?:/\S*)?)$"
    ), "open_url", lambda m: {"url": m.group("url")}),
    # v9: the search lane (jiwa search() + benson templates, see
    # tools/websearch.py). "search X", "search X on google", "google X",
    # "youtube X" build a real engine URL and open the RIGHT browser —
    # the live failure was "search ..." falling to open_url(youtube.com)
    # in the default (wrong) browser.
    # v12.3 (localdive donor, agent/commands.py:796 _search): the verb is
    # CAPTURED and dropped (or becomes the explicit `engine` arg for
    # engine-first shapes) instead of riding inside the query — the live
    # log showed web_search({'query': 'search youtube in firefox now'}).
    (re.compile(
        r"^(?P<verb>search(?: for)?|look up|google|youtube|ddg|duckduckgo|bing)"
        r" (?P<q>.{2,200})$"
    ), "web_search", _search_args),
    (re.compile(r"^open (?P<app>[a-z0-9][a-z0-9 ._+-]{0,30})$"), "open_app", _open_args),
    (re.compile(r"^scroll (up|down)(?: (?P<n>\d{1,2}))?$"), "scroll", _scroll_args),
    (re.compile(r"^next tab$"), "press_key", lambda m: {"combo": "ctrl+tab"}),
    (re.compile(r"^previous tab$"), "press_key", lambda m: {"combo": "ctrl+shift+tab"}),
    (re.compile(r"^press (?P<combo>[a-z0-9 +]{1,24})$"), "press_key",
     lambda m: _combo_args(m.group("combo"))),
    (re.compile(r"^type (?P<text>.{1,200})$"), "type_text", lambda m: {"text": m.group("text")}),
    (re.compile(r"^(?:set )?volume(?: to)? (?P<v>\d{1,3})$"), "volume_set", _volume_args),
    (re.compile(r"^(?:what(?:'s| is)? (?:my |the )?|how's (?:my |the )?)?volume\??$"), "volume_get", lambda m: {}),
    # battery phrasing family: bare/check/what's/what is/how much variants.
    # Live failure (2026-12-24): "what is my battery" matched nothing and fell
    # to the 4B brain -> think-mode -> 30-40s stall + both models resident.
    (re.compile(
        r"^(?:check |what(?:'s| is)? (?:my |the )?|how(?:'s| is)? (?:my |the )?)?"
        r"battery(?: status| level| percent(?:age)?| life)?\??$"
    ), "battery_status", lambda m: {}),
    (re.compile(r"^how much battery (?:do i have|is left|is remaining|remaining)\??$"), "battery_status", lambda m: {}),
    (re.compile(r"^(?:read |what(?:'s| is) (?:on )?the )?clipboard\??$"), "clipboard_read", lambda m: {}),
    (re.compile(r"^list (?:open )?windows$"), "list_windows", lambda m: {}),
    (re.compile(r"^(?:take a )?screenshot$"), "screenshot", lambda m: {}),
]


def match(text: str) -> dict | None:
    """Return {"tool", "args", "spoken"} or None. Never raises."""
    try:
        t = " ".join(str(text or "").lower().split())
    except Exception:
        return None
    if not t or len(t) > 250:
        return None
    for rx, tool, args_fn in _RULES:
        m = rx.match(t)
        if m is None:
            continue
        args = args_fn(m)
        if args is None:
            return None  # matched shape but untrusted payload: refuse, no model skip
        return {"tool": tool, "args": args, "spoken": _spoken_template(tool, args)}
    return None


class _SafeDict(dict):
    def __missing__(self, k):
        return "{" + k + "}"


def _spoken_template(tool: str, args: dict) -> str:
    """Fill the spoken template from args; unknown placeholders stay literal."""
    d = _SafeDict(args)
    if "percent" in args:  # volume_set args say percent, template says volume
        d.setdefault("volume", args["percent"])
    try:
        return SPOKEN[tool].format_map(d)
    except Exception:
        return SPOKEN.get(tool, "Done, meow!")


def spoken_for(tool: str, result: dict) -> str:
    """Deterministic reply for a dispatch result; short and safe for TTS."""
    if not result.get("ok"):
        # failures (guardrail blocks, denied, errors) are NEVER dressed up
        # as success: the cat must say it failed.
        return "That failed, meow."
    template = SPOKEN.get(tool)
    if not template:
        return "Done, meow!" if result.get("ok") else "That failed, meow."
    fields = dict(result)
    if "content" in fields:  # clipboard text: truncate for speech
        fields["clip"] = str(fields["content"])[:100]
    try:
        return template.format(**{k: v for k, v in fields.items() if "{" + k + "}" in template})
    except Exception:
        return "Done, meow!" if result.get("ok") else "That failed, meow."


class FastGrammar:
    """Injectable facade so Agent tests can pass a stub or disable it."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def match(self, text: str) -> dict | None:
        if not self.enabled:
            return None
        return match(text)
