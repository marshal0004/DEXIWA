"""M0c (v24) — the hands lane: pure ground-control sequences, zero brain.

THE LIVE LAW (the user, three sessions in a row, final form 2027-01-01):

    "now click on the searchbar and type youtube.com"

...must not depend on ANY model being reachable. In the 2027-01-01 log the
cloud chain was down exactly when the user needed ground control (groq WAF,
google 400, cloudflare empty stream) and the local 2B fallback flailed for
169 s: dexter_click({}) with no args, read_elements on a tree-less Firefox,
and finally type_text("Hello! How can I help you today?") -- it typed its
own greeting into the window. The hands exist (UI-TARS VLA on llama-server,
portal keys, ydotool); only the ROUTING starved them.

THE PATTERN (read from the reference repos, 2027-01-02, not guessed):

- freefall  clients/core/src/runner.rs:336-343: "instant commands ('scroll
  down', 'type hi') need no model, and the brain runs them without a key".
  The decider/planner split exists so the big model never blocks trivial
  hand work; dexiwa's fastpath (M1) already does singles, this lane does
  SEQUENCES.
- autumn    src/brain.rs:64: AT_ONCE -- the first step of a plan runs
  immediately, deterministically; small models get a reduced vocabulary,
  and ground verbs are never left waiting on the cloud.
- jiwa      app/commands.js:522-645 validate(): a step list is checked
  BEFORE any input is sent; an invalid batch never executes partially
  unvalidated -- dexiwa's lane validates the WHOLE sentence first: if any
  segment is not a pure hands verb the lane declines (None) and the brain
  plans it, exactly as before.

Contract (spec, checked by tests/test_v24.py):
- parse_hands_steps(text) -> list of step dicts, or None. NEVER raises.
- A step is {"tool": str, "args": dict, "say": str, "past": str} where
  `say`/`past` are the imperative/summarizing forms used for the status
  line and the spoken summary ("clicked the searchbar").
- The lane accepts ONLY sequences where EVERY segment is a hands verb
  (click / type-enter / press-hit / scroll / open). Anything else --
  questions, searches, content, "and find out ..." -- returns None so the
  request escalates to the decision router / brain unchanged (v23 law:
  compound non-hands requests are the brain's multi-round plan).
- A SINGLE step is accepted only for click (the fastpath owns the other
  singles: "type X", "scroll down", "press enter", "open firefox" already
  run there in ~1 ms). Click needs the eyes, so it rides this lane.
- Single-tool steps reuse the fastpath's own validators (_combo_args,
  _open_args marker refusal) -- the same code path the instant lane
  proved live, never a parallel grammar.
"""

from __future__ import annotations

import re

from .fastpath import _combo_args, _open_args
from .decision import _COMPOUND_SPLIT

# Segment-leading politeness/sequencing words. Stripped BEFORE matching so
# "then type youtube.com" (after an " and " split) parses as "type ...".
_POLITE = re.compile(
    r"^(?:now|then|please|next|also|after\s+that|and)\s+",
    re.IGNORECASE)

_CLICK = re.compile(
    r"^click\s+(?:on\s+|at\s+|in\s+|into\s+|to\s+)?(?P<target>.{2,120})$",
    re.IGNORECASE)
_TYPE = re.compile(
    r"^(?:type|enter)\s+(?P<text>.{1,200})$",
    re.IGNORECASE)
_PRESS = re.compile(r"^(?:press|hit)\s+(?P<combo>[a-z0-9 +]{1,24})$",
                    re.IGNORECASE)
_SCROLL = re.compile(r"^scroll\s+(?P<dir>up|down)(?:\s+(?P<n>\d{1,2}))?$",
                     re.IGNORECASE)
_OPEN = re.compile(r"^open\s+(?P<app>[a-z0-9][a-z0-9 ._+-]{0,30})$",
                   re.IGNORECASE)

_SCROLL_STEP = 5  # notches per "scroll down" (fastpath parity)

# The one tool of this lane that needs the VLA island; when llama-server is
# down the step dispatches as unknown_tool and agent.handle RC-2 escalates
# to the brain with the failure note (the same fall-through law as v23).
HANDS_TOOLS = {"uitars_click", "type_text", "press_key", "scroll", "open_app"}


def _strip_polite(segment: str) -> str:
    prev = None
    s = segment.strip()
    while prev != s:
        prev = s
        s = _POLITE.sub("", s).strip()
    return s.rstrip(",.!?;:")


def _click_step(m: re.Match) -> dict | None:
    target = m.group("target").strip().strip('"')
    if not target:
        return None
    return {
        "tool": "uitars_click",
        "args": {"target": target},
        "say": f"click {target}",
        "past": f"clicked {target}",
    }


def _type_step(m: re.Match) -> dict | None:
    text = m.group("text").strip()
    # drop a trailing "into/in <somewhere>" place clause -- the click step
    # (or the current focus) decides WHERE; the text is WHAT to type.
    text = re.sub(r"\s+(?:into|in)\s+(?:the\s+)?[a-z0-9 .'-]{2,40}$",
                  "", text, flags=re.IGNORECASE).strip().strip('"')
    if not text:
        return None
    shown = text if len(text) <= 48 else text[:45] + "..."
    return {
        "tool": "type_text",
        "args": {"text": text},
        "say": f"type {shown}",
        "past": f"typed {shown}",
    }


def _press_step(m: re.Match) -> dict | None:
    args = _combo_args(m.group("combo"))
    if args is None:
        return None  # untrusted combo: refuse the lane, brain decides
    return {
        "tool": "press_key",
        "args": args,
        "say": f"press {args['combo']}",
        "past": f"pressed {args['combo']}",
    }


def _scroll_step(m: re.Match) -> dict | None:
    dy = _SCROLL_STEP * (int(m.group("n") or 1))
    if m.group("dir").lower() == "up":
        dy = -dy
    return {
        "tool": "scroll",
        "args": {"dy": dy},
        "say": f"scroll {m.group('dir').lower()}",
        "past": f"scrolled {m.group('dir').lower()}",
    }


def _open_step(m: re.Match) -> dict | None:
    args = _open_args(m)
    if args is None:
        return None  # marker-poisoned "app name": refuse, brain plans it
    app = args["app"]
    return {
        "tool": "open_app",
        "args": args,
        "say": f"open {app}",
        "past": f"opened {app}",
    }


_MATCHERS = (
    (_CLICK, _click_step),
    (_TYPE, _type_step),
    (_PRESS, _press_step),
    (_SCROLL, _scroll_step),
    (_OPEN, _open_step),
)


def _one_step(segment: str) -> dict | None:
    s = _strip_polite(segment)
    if not s:
        return None
    for rx, build in _MATCHERS:
        m = rx.match(s)
        if m is not None:
            return build(m)
    return None


def parse_hands_steps(text: str) -> list[dict] | None:
    """The whole-sentence hands parser. None = not a pure hands request.

    Splits on the v23 compound markers (decision._COMPOUND_SPLIT), parses
    every segment; all-hands -> the step list (>= 1), else None. A lone
    non-click hands step returns None (the fastpath owns that lane and
    already answers it in ~1 ms -- no duplicated surface).
    """
    try:
        t = str(text or "").strip()
        if not t or len(t) > 250:
            return None
        segments = [s for s in _COMPOUND_SPLIT.split(t) if s and s.strip()]
        if not segments:
            return None
        steps = []
        for seg in segments:
            step = _one_step(seg)
            if step is None:
                return None
            steps.append(step)
        if len(steps) == 1 and steps[0]["tool"] != "uitars_click":
            return None
        return _append_submit(steps)
    except Exception:
        return None


#: v25 — the submission law (jiwa app/controls/cost.js:220: `action ===
#: "type" && /[\r\n]/.test(step.text)` — a typed line break RUNS the thing
#: typed before it). A deterministic hands sequence types into a SEARCH
#: BAR exactly when the user expects the query to run: "click the
#: searchbar and type youtube.com" that never submits LOOKS broken even
#: when the click and the typing landed perfectly (the 2027-01-02 "5%"
#: verdict: text sits in the box, nothing loads). The lane therefore
#: appends the press-enter step when a type step follows a click on a
#: search/address bar; jiwa's planner does the same with the newline.
_SEARCHBAR = re.compile(
    r"\b(?:search|address|url|omnibox)\s*(?:bar|box)\b"
    r"|\bsearch\s*field\b|\bomnibox\b",
    re.IGNORECASE)


def _append_submit(steps: list[dict]) -> list[dict]:
    """Type-into-a-searchbar submits: append the enter step (jiwa's law)."""
    for i in range(1, len(steps)):
        click, after = steps[i - 1], steps[i]
        if (click.get("tool") == "uitars_click"
                and after.get("tool") == "type_text"
                and _SEARCHBAR.search(
                    str((click.get("args") or {}).get("target", "")))):
            steps.insert(i + 1, {
                "tool": "press_key",
                "args": {"combo": "enter"},
                "say": "press enter",
                "past": "pressed enter to run it",
            })
            break
    return steps
