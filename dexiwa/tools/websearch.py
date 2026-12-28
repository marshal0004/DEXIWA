"""The search lane: "search X" becomes a real search-engine URL, opened in
the browser the user actually uses.

HYBRID (v9) of two reference repos, ported to Python:
- kenveroworks/benson Sources/Jarvis/Brain/JarvisOrchestrator.swift
  `resolveDirectSearchURL` (MIT): the engine template table
  (google/youtube/amazon/github/reddit/wikipedia) with percent-encoding
  that strips `&=+#?` from the query, and length caps.
- AryaBandhu/jiwa app/jiwa-commands.js `search()` (MIT): the utterance
  shapes — engine-first ("google arch linux"), reversed ("search X on
  youtube"), follow-up prefixes stripped, "search for X".

WHY (2026-12-27 live log): "search X" turns were reaching open_url with a
bare youtube.com — the cat "always just opens youtube in chrome". No
reference repo builds search URLs (they drive the browser on screen
instead), so this module is DEXIWA's own lane built from benson's tables
and jiwa's parser, opening the URL through open_url's browser targeting
(browser="firefox" never lands in Chromium again).

Contract (checked by tests/test_v9_hybrid.py):
- parse_search(text) -> {"engine", "query", "url"} or None; never raises.
- web_search(ctx, args) -> {"ok": True, "engine", "query", "url",
  "browser"} via open_url's browser resolution, or the open_url error.
"""

from __future__ import annotations

import re
from urllib.parse import quote_plus

#: Engine templates (benson resolveDirectSearchURL, the web set).
ENGINES: dict[str, str] = {
    "google": "https://www.google.com/search?q=",
    "duckduckgo": "https://duckduckgo.com/?q=",
    "youtube": "https://www.youtube.com/results?search_query=",
    "amazon": "https://www.amazon.com/s?k=",
    "github": "https://github.com/search?q=",
    "reddit": "https://www.reddit.com/search/?q=",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search=",
    "bing": "https://www.bing.com/search?q=",
}

#: Spoken engine spellings -> canonical engine key.
_ENGINE_WORDS = {
    "google": "google",
    "googl": "google",
    "duckduckgo": "duckduckgo",
    "ddg": "duckduckgo",
    "duck duck go": "duckduckgo",
    "youtube": "youtube",
    "yt": "youtube",
    "amazon": "amazon",
    "github": "github",
    "reddit": "reddit",
    "wikipedia": "wikipedia",
    "wiki": "wikipedia",
    "bing": "bing",
}

_ENGINE_RE = "|".join(re.escape(w) for w in sorted(_ENGINE_WORDS, key=len, reverse=True))

#: Utterance shapes (jiwa search() + benson templates), first match wins.
_PATTERNS = [
    # "search X on google" / "search X on youtube" (jiwa: reversed form)
    re.compile(r"^search (.+?) on (" + _ENGINE_RE + r")$", re.IGNORECASE),
    # bare engine suffix: "arch linux on google" (the brain/fastpath often
    # strips the leading verb before the query reaches the tool)
    re.compile(r"^(.{3,}?) on (" + _ENGINE_RE + r")$", re.IGNORECASE),
    # "go to google and search for X" (benson: prefix form)
    re.compile(r"^go to (" + _ENGINE_RE + r") and search for (.+)$", re.IGNORECASE),
    # engine-first: "google arch linux", "youtube lofi beats", "ddg rust docs"
    re.compile(r"^(" + _ENGINE_RE + r") (?:for )?(.+)$", re.IGNORECASE),
    # plain: "search X", "search for X", "look up X"
    re.compile(r"^(?:search(?: for)?|look up|look up on) (.+)$", re.IGNORECASE),
]

#: Trailing politeness/verbs people glue onto a search ask (jiwa's kholo/
#: chalao family, English side).
_TRAILERS = re.compile(
    r"\s*(?:please|now|quickly|for me|meow)[.!?]*$", re.IGNORECASE
)

#: F2 (2026-12-28 live failure: the llm lane called web_search(query=
#: "arch linux wallpapers firefox browser") while planning "open firefox
#: and search for arch linux wallpapers" -- Google then searched for the
#: browser, not the wallpapers). DONOR: AryaBandhu/jiwa app/jiwa-commands.js
#: :85-107 -- the instruction words and the WHERE-it-runs words are never
#: part of the search payload; the strips are SHAPED (trailing replace
#: chain applied until stable), never a global word delete, so real
#: queries keep their subject words ("firefox extensions" survives).
#: A trailing context cluster is stripped only when it is
#: (a) a connector + app word ("... in firefox"), or
#: (b) TWO OR MORE app words in a row ("... firefox browser" -- the live
#:     failure's double tail),
#: because a single bare trailing app word is often the SUBJECT of a real
#: query ("extensions for firefox", "best browser").
_APP_WORDS = (
    r"(?:mozilla )?firefox|google chrome|chrome|chromium|brave|edge|opera|"
    r"safari|browser|web browser|window|tab|app|application"
)
_CONNECTORS = r"(?:in|on|at|with|using|via|inside)"
_CONTEXT_TAIL = re.compile(
    rf"(?:\s+{_CONNECTORS}\s+(?:{_APP_WORDS})\b"
    rf"|\s+(?:{_APP_WORDS})\b\s*(?:\s+(?:{_APP_WORDS})\b\s*)+)"
    rf"[.!?]*\s*$",
    re.IGNORECASE,
)
#: A connector left dangling by a strip ("... on firefox browser" ->
#: "... on"). Only applied AFTER a real app-cluster strip, so a genuine
#: "turn notifications on" query is never touched.
_DANGLING_TAIL = re.compile(rf"\s+{_CONNECTORS}\s*[.!?]*$", re.IGNORECASE)

_MAX_QUERY = 200


def _strip_context(q: str) -> tuple[str, list[str]]:
    """jiwa's trailing replace-chain: strip context clusters until stable.

    Returns (clean_query, stripped_fragments) -- the fragments are for
    honest reporting (what the tool removed, visible to the model).
    """
    stripped: list[str] = []
    while True:
        new = _CONTEXT_TAIL.sub("", q)
        if new == q:
            break
        stripped.append(q[len(new):].strip(" .,!?'\""))
        q = new
        dangling = _DANGLING_TAIL.sub("", q)
        if dangling != q:
            q = dangling
    return q.strip(), [s for s in stripped if s]


def _clean_query(q: str) -> str:
    raw = _TRAILERS.sub("", str(q or "").strip())
    raw = raw.strip().strip(".,!?\"'").strip()
    cleaned, _stripped = _strip_context(raw)
    if cleaned:
        return cleaned[:_MAX_QUERY]
    # The query was ONLY context words ("firefox"): keep the raw text so
    # the caller reports a real error instead of silently searching for
    # an empty string (jiwa :108 returns its "query" sentinel instead of
    # an empty search).
    return raw[:_MAX_QUERY]


def parse_search(text: str, default_engine: str = "google") -> dict | None:
    """A search intent in `text`, or None when it is not one. Never raises."""
    try:
        t = " ".join(str(text or "").split()).strip()
        if len(t) < 5 or len(t) > 240:
            return None
        engine = None
        query = None
        for pattern in _PATTERNS:
            m = pattern.match(t)
            if m is None:
                continue
            groups = m.groups()
            if pattern is _PATTERNS[0]:            # search X on ENGINE
                query, spoken = groups[0], groups[1]
                engine = _ENGINE_WORDS.get(spoken.lower(), default_engine)
            elif pattern is _PATTERNS[1]:            # X on ENGINE (bare)
                query, spoken = groups[0], groups[1]
                engine = _ENGINE_WORDS.get(spoken.lower(), default_engine)
            elif pattern is _PATTERNS[2]:          # go to ENGINE and search for X
                spoken, query = groups[0], groups[1]
                engine = _ENGINE_WORDS.get(spoken.lower(), default_engine)
                query = _clean_query(query)
            elif pattern is _PATTERNS[3]:          # ENGINE X (engine-first)
                spoken, query = groups[0], groups[1]
                engine = _ENGINE_WORDS.get(spoken.lower(), default_engine)
                query = _clean_query(query)
            else:                                   # search X / look up X
                query = groups[0]
                engine = default_engine
            query = _clean_query(query or "")
            if query:
                break
        if not query:
            return None
        # benson: percent-encode with & = + # ? removed from the allowed set
        encoded = quote_plus(query)
        url = ENGINES.get(engine or default_engine, ENGINES["google"]) + encoded
        return {"engine": engine or default_engine, "query": query, "url": url}
    except Exception:
        return None


def web_search(ctx, args: dict) -> dict:
    """The model- and grammar-facing tool: build the search URL, open it in
    the RIGHT browser (open_url's resolution), report what happened."""
    query = str(args.get("query", "") or "").strip()
    engine = str(args.get("engine", "") or "").strip().lower()
    browser = str(args.get("browser", "") or "").strip()
    if not browser:
        browser = str((ctx.state or {}).get("web_browser", "") or "")
    if not query:
        return {"ok": False, "error": "invalid_args: empty search query"}
    parsed = parse_search(query, default_engine=engine or "google")
    if parsed is None:
        if not engine or engine not in ENGINES:
            engine = engine or "google"
        cleaned = _clean_query(query)
        parsed = {
            "engine": engine,
            "query": cleaned,
            "url": ENGINES[engine] + quote_plus(cleaned),
        }
    elif engine and engine in ENGINES:
        # explicit engine argument beats the phrase's own engine
        parsed = {
            "engine": engine,
            "query": parsed["query"],
            "url": ENGINES[engine] + quote_plus(parsed["query"]),
        }
    if not parsed["query"]:
        return {"ok": False, "error": "invalid_args: query cleaned to nothing"}
    # open through open_url so browser targeting + spawn semantics are ONE
    # code path (never a second, divergent browser launcher)
    from .desktop import open_url

    result = open_url(ctx, {"url": parsed["url"], **({"browser": browser} if browser else {})})
    if result.get("ok"):
        result = dict(result)
        result["engine"] = parsed["engine"]
        result["query"] = parsed["query"]
        # F2 honesty: when the tool layer cleaned the model's query, say so
        if parsed["query"].strip().lower() != query.strip().lower():
            result["cleaned_from"] = query.strip()[:_MAX_QUERY]
    return result


SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "minLength": 2,
            "maxLength": 200,
            "description": "ONLY the words to search for (e.g. \"arch "
            "linux wallpapers\") -- NEVER the browser or app name (that "
            "goes in the 'browser' argument). May name an engine (\"arch "
            "linux on google\") — the engine is parsed out.",
        },
        "engine": {
            "type": "string",
            "enum": ["google", "duckduckgo", "youtube", "amazon", "github",
                      "reddit", "wikipedia", "bing"],
        },
        "browser": {
            "type": "string",
            "minLength": 2,
            "maxLength": 32,
            "description": "Named browser (firefox, chromium...); omit to "
            "use the configured web browser.",
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}
