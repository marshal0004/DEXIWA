# TROUBLESHOOTING — when DEXIWA misbehaves on YOUR machine

Read this when something goes wrong in your local run. Every section:
symptom → likely cause → exact fix → what evidence to send me if it persists.

---

## 0. First: reproduce and capture evidence

Before anything else, run one command and keep its output:

```bash
python -m dexiwa.main --check 2>&1 | tee check.txt
```

Then find what actually happened in the per-request log:

```bash
cat ~/.local/share/dexiwa/latency.jsonl | tail -5
```

Every line has `route` (instant/decision/llm/error), `ok`, the five latency
clocks in ms (`wake/routed/model_first/acted/spoken`) and the tools used.
That single line usually tells you which tier failed.

---

## 1. "My brain is not answering right now. Is Ollama running?"

- **Cause**: Ollama is down, or the URL is wrong.
- **Fix**: `ollama serve` (or `systemctl --user start ollama`), then
  `curl -s http://127.0.0.1:11434/api/tags` must return JSON.
- Remote Ollama? `export OLLAMA_HOST=http://<ip>:11434` before starting.
- If it still fails after a *fast* lane action (scroll/open worked but chat
  didn't): expected behavior in one edge case — see §5.

## 2. Decision lane never fires (everything goes to the big brain)

Check `~/.local/share/dexiwa/config.json`:

```json
{ "decision_model": "your-small-model-tag" }
```

- Missing/empty → the router is disabled by design; instant grammar still
  works. This is the #1 cause.
- Model name typo → `python -m dexiwa.main --check` lists what you actually
  pulled; the tag must match exactly.
- Decision model answers garbage JSON → the router escalates *safely*; look
  for `"reason": "unparseable_decision"` — your model can't follow the JSON
  instruction. Try a better-behaved small model or raise nothing, just report.

## 3. Decision lane mis-routes (acts on the wrong thing)

The safety net is already in place: dangerous tools (`run_command`,
`write_file`, `close_window`) can NEVER be fast-pathed, and every fast
action still passes the destructive-pattern guardrail. So a mis-route is
annoying, not dangerous.

- **Tune**: raise `"decision_threshold"` (0.75 default → try 0.85). Fewer
  direct actions, more escalations to the 4B brain, better accuracy.
- **Report**: send me the request text + the `latency.jsonl` line + what the
  cat said. I will tighten the router prompt.

## 4. Everything feels slow / VRAM thrashing

Look at the clocks in `latency.jsonl`:

- Large `model_first_ms` on route=llm → normal on 4GB: the brain loads into
  VRAM. First request after boot pays this; later ones shouldn't.
- Large `model_first_ms` on EVERY request → your models are being evicted
  between requests. Check that you did not set `decision_model` to a huge
  model; it should be 0.4–0.8B class.
- route=decision should be fast. If it isn't, your decision model is too
  big — that defeats its purpose.
- Vision (moondream) requests are inherently slow (~10-30s with the swap).

## 5. Fast lane action failed ("That failed, meow.")

The action ran through the real tool stack and the tool honestly failed:

- X11: needs `xdotool`, `wmctrl`, `scrot` installed (`--check` shows them).
- Wayland: needs `ydotool` **and** the `ydotoold` daemon running
  (`sudo systemctl enable --now ydotool`); screenshots need `grim`.
- Headless/SSH session with no display: mouse/keyboard tools cannot work —
  expected, not a bug.
- If the spoken reply was a failure but you expected success, check the tool
  exists at the path above, then send me: the exact command, your session
  type (`echo $XDG_SESSION_TYPE`), and the latency line.

## 6. Guardrail blocked something you actually wanted

The cat will say it failed when the guardrail blocks `rm -rf`, `sudo`,
piped downloads etc. This is by design and cannot be talked around by any
model. For file deletions prefer the `write_file`/`list_dir`/`read_file`
tools (home-dir only), or run the command yourself.

## 7. Audio issues (mic/TTS)

- Mic: `sounddevice` needs PulseAudio/PipeWire running; check
  `arecord -l` lists a device.
- STT: `pip install faster-whisper` (the `--check` line shows it).
- TTS: `piper` must be installed or `python3 -m piper_tts` importable;
  otherwise the cat falls back to printing to the terminal (by design).

## 8. The tests (sanity of the install)

```bash
python -m pytest tests/ -q     # must be 157 passed
python3 scripts/mutation_gate.py  # must catch 5/5 mutants, then green
```

If either fails after your local edits, `git stash` your changes and re-run
to see whether the breakage is yours or upstream's.

## 8b. Startup prints a D-Bus tray error (Wayland / GNOME)

```
QDBusTrayIcon encountered a D-Bus error:
QDBusError("org.freedesktop.DBus.Error.ServiceUnknown", "The name is not activatable")
```

**Root cause:** not a DEXIWA bug in the brain or the cat — your desktop has
no system tray. Qt's tray icon uses the StatusNotifierItem protocol, which
needs a session-bus service named `org.kde.StatusNotifierWatcher`. GNOME
(without the AppIndicator extension), and most minimal Wayland compositors,
do not run one, so the D-Bus name "is not activatable". The warning came
from Qt, not from a crash.

**What DEXIWA does now:** it asks Qt `isSystemTrayAvailable()` first and
skips the tray entirely when the answer is no (printing one
`[info] no system tray ...` line instead of the DBus error). The cat window
itself is unaffected.

**How to quit without a tray:** right-click the cat → *Quit DEXIWA*, or
press Ctrl+C in the terminal it was started from.

**If you want the tray icon anyway:** install a StatusNotifierWatcher —
on GNOME the *AppIndicator and KStatusNotifierItem Support* extension; on
KDE Plasma it is built in.

## 9. What to send me when reporting an issue

1. The `check.txt` output from §0.
2. The relevant `latency.jsonl` line(s).
3. The exact text you said/typed and what the cat replied.
4. `git rev-parse HEAD` (which commit you're on).
5. GPU/RAM: `ollama ps` right after the failing request.

With those five things I can usually pinpoint the tier, the model, and the
tool that failed without guessing.
