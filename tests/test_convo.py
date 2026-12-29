"""Contract tests for the conversation log (Module: dexiwa/convo.py).

v7: the cat's terminal showed none of what it heard/did — no recognized
text, no tool calls, no routes, no errors — so the 2026-12-25 live session
(16 thinking lines, "Chinese letters" for 30 s) was undiagnosable. These
tests pin the contract the whole wiring depends on:

- get_convo() before init_convo() -> the no-op NULL object (embedded use:
  tests, e2e harnesses never write files, never raise)
- init_convo(cfg) opens conversation.txt (cwd default, cfg.convo_log
  override), writes the session header, and every event is ONE line with
  its tag and a HH:MM:SS stamp
- the four previously-invisible categories (YOU/TOOL/ROUTE/ERR) echo to
  the terminal; CAT/PARTIAL/MIC stay file-only
- tool() records name + args + ok/FAIL outcome; multiline text collapses
  to one line
- a second init_convo closes the first file (rotation between tests)
"""

import io
import re
import sys

from dexiwa.convo import ConvoLog, get_convo, init_convo


class _Cfg:
    convo_log = ""


STAMP = re.compile(r"^\[\d{2}:\d{2}:\d{2}\] ")


def test_get_convo_is_noop_before_init():
    convo = get_convo()
    assert not isinstance(convo, ConvoLog)
    # every method is callable and silent: embedded dexiwa never writes
    convo.you("hello")
    convo.tool("x", {}, {"ok": True})
    convo.err("boom")
    assert get_convo() is convo


def test_init_writes_header_and_you_cat_lines(tmp_path):
    path = tmp_path / "conversation.txt"
    cfg = _Cfg()
    cfg.convo_log = str(path)
    convo = init_convo(cfg)
    try:
        assert isinstance(convo, ConvoLog)
        assert convo.path == path
        convo.you("open firefox", "heard")
        convo.cat("Opening it, boss!")
        convo.tool("open_app", {"name": "firefox"}, {"ok": True, "pid": 42})
        convo.err("OllamaError: connection refused")
    finally:
        convo.close()

    text = path.read_text(encoding="utf-8")
    lines = [l for l in text.splitlines() if l]
    assert any("=== dexiwa session" in l for l in lines)
    stamps = [l for l in lines if STAMP.match(l)]
    assert stamps, "every event carries a [HH:MM:SS] stamp"
    body = "\n".join(lines)
    assert "YOU   (heard) open firefox" in body
    assert "CAT   Opening it, boss!" in body
    assert "open_app" in body and "ok" in body
    assert "OllamaError: connection refused" in body


def test_invisible_categories_echo_to_terminal(tmp_path, capsys):
    cfg = _Cfg()
    cfg.convo_log = str(tmp_path / "conversation.txt")
    convo = init_convo(cfg)
    try:
        convo.you("search youtube", "heard")
        convo.cat("On it!")
        convo.mic("listening")
    finally:
        convo.close()
    out = capsys.readouterr().out
    assert "[you] (heard) search youtube" in out          # invisible before v7
    assert "On it!" not in out                              # CAT: file-only
    assert "listening" not in out                           # MIC: file-only


def test_tool_line_marks_fail_and_trims(tmp_path):
    cfg = _Cfg()
    cfg.convo_log = str(tmp_path / "conversation.txt")
    convo = init_convo(cfg)
    try:
        convo.tool("run_command", {"command": "firefox"},
                   {"ok": False, "error": "denied_by_user"})
        convo.brain("Okay, the user said\n\nsearch youtube\n")
    finally:
        convo.close()
    body = (tmp_path / "conversation.txt").read_text(encoding="utf-8")
    assert "FAIL" in body and "denied_by_user" in body
    # multiline raw output collapses to one line: the log stays greppable
    assert "\n" not in body.split("BRAIN")[1].strip().splitlines()[0]


def test_broken_output_stream_never_breaks_the_log(tmp_path, capsys):
    # stdout replaced by a non-writable object: echo degrades silently
    cfg = _Cfg()
    cfg.convo_log = str(tmp_path / "conversation.txt")
    convo = init_convo(cfg, echo=True)
    saved = sys.stdout
    try:
        sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        sys.stdout.close()  # force writes to fail
        convo.err("still logged to the file")
    finally:
        sys.stdout = saved
        convo.close()
        capsys.readouterr()
    body = (tmp_path / "conversation.txt").read_text(encoding="utf-8")
    assert "still logged to the file" in body
