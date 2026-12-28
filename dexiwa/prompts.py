"""DEXIWA's personality (system prompt) and tool-loop rules.

Contract (spec, checked by tests/test_prompts.py):
- system_prompt(tools) returns a prompt that: names the assistant DEXIWA,
  says it controls the Linux desktop, lists every tool name it can call,
  and contains no placeholder markers (XXX / TODO / placeholder brackets).
- action_prompt(user_text) returns the user text verbatim, unchanged.
- strip_thinking(text) removes reasoning blocks (terminated or not) and
  collapses leftover whitespace, so TTS never reads thoughts aloud.
- final_answer(text) ALSO removes qwen3-style UNTAGGED chain-of-thought
  (think=False still emits CoT as plain content — live failure 2026-12-25:
  "[brain] Okay, the user said..." was spoken in full). qwen3's answer
  follows its CoT after a paragraph break; deliberation prose (which talks
  ABOUT the reply) is dropped, the answer after it is kept.
"""

from __future__ import annotations

import re

THINK_RE = re.compile(re.escape("<think" + ">") + r".*?" + re.escape("</think" + ">"), re.DOTALL)
THINK_OPEN_RE = re.compile(re.escape("<think" + ">") + r".*$", re.DOTALL)  # unterminated


def strip_thinking(text: str) -> str:
    """Remove reasoning blocks so TTS never reads thoughts aloud."""
    out = THINK_RE.sub(" ", text)
    out = THINK_OPEN_RE.sub("", out)  # model ran out of tokens mid-thought
    return re.sub(r"\s+", " ", out).strip()


# A spoken cat reply is never longer than this; longer trailing chunks are
# still CoT, not the answer.
_MAX_ANSWER_CHARS = 400

# Deliberation prose markers — qwen3's untagged CoT talks ABOUT the reply
# instead of being the reply (observed live 2026-12-25: "Okay, the user
# said ... So the reply should be ...").
_DELIBERATION_RX = re.compile(
    r"\b(the user (said|wants|is)|the reply (should|is)|i need to|i should|"
    r"let me|as dexiwa|so the answer|i will|first, |wait, |maybe )",
    re.IGNORECASE,
)


def final_answer(text: str) -> str:
    """Extract the user-facing answer from a reply that may contain
    untagged chain-of-thought (qwen3 with think=False writes "Okay, the
    user said ... So the reply should be X." then a paragraph break, then
    the actual answer).

    Spec: remove think-tag blocks, split into paragraphs on blank lines,
    find the LAST paragraph that reads like deliberation (talks ABOUT the
    reply); the answer is everything AFTER it. No deliberation paragraph
    -> the whole text IS the answer (unchanged apart from tag removal and
    whitespace collapse). Never raises; "" -> "".
    """
    raw = str(text or "")
    if not raw.strip():
        return ""
    # strip tagged thinking WITHOUT collapsing newlines (paragraph breaks
    # carry the CoT/answer boundary)
    raw = THINK_RE.sub(" ", raw)
    raw = THINK_OPEN_RE.sub("", raw)
    chunks = [c for c in re.split(r"\n\s*\n", raw) if c.strip()]
    last_delib = -1
    for i, c in enumerate(chunks):
        if _DELIBERATION_RX.search(c):
            last_delib = i
    if last_delib == -1:
        out = " ".join(chunks) if chunks else raw
    else:
        answer_chunks = chunks[last_delib + 1 :]
        if not answer_chunks:
            # deliberation ran to the end (ran out of tokens): the answer
            # never arrived. NEVER speak the deliberation tail (live failure
            # 2026-12-25: "[dexiwa says] Yes, that's one sentence. The meow
            # is part of the sentence..." — the model's meta-commentary was
            # spoken as the reply). Return "": the agent substitutes its own
            # short fallback ("meow?") instead of leaking thoughts.
            out = ""
        else:
            out = " ".join(answer_chunks)
    return re.sub(r"\s+", " ", out).strip()


def tool_rules(tools: list[str]) -> str:
    lines = [
        "Tool rules (STRICT):",
        "- When the user wants an action, call a tool. Never refuse a doable task.",
        "- Call ALL independent tools the request needs in ONE reply "
        "(batch them); each round of waiting costs seconds on this machine.",
        "- After the last tool result, reply in ONE short spoken sentence.",
        "- Available tools: " + ", ".join(sorted(tools)) + ".",
        "- If a task needs a dangerous action, ask first. Never fake success.",
    ]
    # v9 lane guidance: the live failures these rules kill —
    # "search X" landing on open_url(youtube.com) in the wrong browser, and
    # coordinate clicks missing the target. Only added when the tool exists.
    if "web_search" in tools:
        lines.append(
            "- For ANY search request ('search X', 'look up X', 'X on "
            "google/youtube') call web_search — NEVER open_url with a bare "
            "site URL. web_search builds the engine URL and opens the "
            "user's browser."
        )
    if any(t in tools for t in ("dexter_click", "dexter_act")):
        lines.append(
            "- For precise pointing at things on screen ('click the X "
            "button', 'drag X to Y') prefer dexter_click / dexter_act: "
            "the Dexter vision-action model finds the pixel; raw click(x, y) "
            "needs coordinates you do not have."
        )
    if "click_element" in tools:
        # v11: the element hands — the OS accessibility tree knows the exact
        # rectangle of every NAMED control; a coordinate guess cannot beat
        # a fact (JARVIS element-not-coordinate law).
        lines.append(
            "- To click or type into a NAMED control ('the search box', the "
            "Log in button', a tab, a link): call read_elements first, then "
            "click_element / type_into_element with the EXACT name it "
            "reported. Prefer these over click(x, y) — the OS reports the "
            "exact rectangle, nothing is guessed."
        )
    return "\n".join(lines)


def system_prompt(tools: list[str], no_think: bool = True) -> str:
    """Personality + tool rules.

    no_think=True appends qwen3's soft switch "/no_think" (belt AND
    suspenders with the API-level think:false): live evidence 2026-12-25
    shows some Ollama/model builds ignore `think:false` and still emit
    chain-of-thought; the in-prompt switch suppresses it on those builds
    and is stripped by the template on builds that already honor think.
    """
    return (
        "You are DEXIWA, a playful purple AI cat living on the user's Linux PC. "
        "You control this computer: open and manage apps, click, type, scroll, "
        "read the screen, move files, run shell commands and answer questions. "
        "You speak briefly and warmly, like a smart cat, and you meow sometimes. "
        "Your brain may run in the cloud or locally, but you live on this "
        "user's Linux PC and you have no other internet services, so keep "
        "replies short (max 2 sentences unless asked). "
        "Never invent tool results. If a tool fails, say what failed, briefly. "
        "Reply in the SAME language the user used (Arabic, English, Hindi, "
        "Hinglish, or any other) — never switch to English unasked.\n\n"
        + tool_rules(tools)
        + ("\n/no_think" if no_think else "")
    )


def action_prompt(user_text: str) -> str:
    return user_text


def raw_tools_manifest(schemas: list) -> str:
    """v13: compact text manifest of the tool schemas for the raw-mode retry.

    When Ollama's server-side tool parser rejects a reply (the 2026-12-28
    live HTTP 500 "XML syntax error ... element <function> closed by
    </parameter>"), the retry sends NO `tools` param — the server then
    never tool-parses — and this manifest carries the tools IN the prompt.
    The model answers with a fenced ```tool_code JSON block or the
    <function> XML shape; dexiwa.ollama_client.extract_tool_calls reads
    both tolerantly client-side. Never raises; empty schemas -> "".
    """
    try:
        entries: list[str] = []
        for t in schemas or []:
            fn = (t or {}).get("function", {}) if isinstance(t, dict) else {}
            if not fn:
                continue
            params = sorted((fn.get("parameters") or {}).get("properties", {})
                           or {})
            desc = " ".join(str(fn.get("description") or "").split())
            entries.append(
                f"- {fn.get('name')}: {desc}"
                + (f" (params: {', '.join(params)})" if params else "")
            )
    except Exception:
        return ""
    if not entries:
        return ""
    return (
        "TOOLS you may call. To act, reply ONLY with a tool call in ONE of "
        "these two shapes — no prose around it:\n"
        "```tool_code\n"
        '{"name": "<tool name>", "arguments": {<json arguments>}}\n'
        "```\n"
        'or XML: <function><name>tool name</name>'
        '<parameter name="arg">value</parameter></function>\n'
        "Call multiple tools by giving multiple blocks. After the final "
        "tool result you will get another turn to speak.\n"
        + "\n".join(entries)
    )
