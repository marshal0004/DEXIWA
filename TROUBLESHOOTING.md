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

## 4b. "What is my battery" froze the app / RAM jumped / no answer for 30-40s

Live failure signature (2026-12-24, CPU-only laptop):

1. RAM climbs to ~89% right after the question.
2. No reply for 30-40 seconds; the app looks hung; Ctrl+C shows a traceback
   ending in `urllib ... readline` (that is just the interrupt surfacing
   through the blocking HTTP read — nothing crashed).

Root cause chain, all three at once:

- The instant grammar missed the phrasing ("what is my battery" was not in
  the rule table), so the request left the zero-model lane.
- The 0.8B decision router (1.3 GB) loaded, was unsure, and escalated.
- The 4B brain (2.5 GB) loaded next **with `think_for_actions: true`** and
  `keep_alive: "30m"`, so BOTH models sat in RAM while the brain produced a
  long thinking block before answering. On CPU that is easily 30-40s of
  silent generation. The 600s HTTP timeout means it was never hung — just
  quiet.

Fixes already in the code (this failure is what they came from):

- The grammar now covers the battery/volume phrase families
  (`what is my battery`, `how much battery is left`, `battery level`, ...),
  so these never reach a model at all.
- Lane transitions now print a status line the moment they happen:
  `[fast] asking qwen3.5:0.8b ...` / `[brain] answering with qwen3:4b
  (no thinking) ...`. If you ever see `[brain]` on a battery-style
  question again, the phrasing fell through the grammar — report it as
  a bug.
- The 4B brain is ALWAYS called with `think: false` — a hard rule in
  code, not a config option (`think_for_actions` is deprecated and
  ignored). No more 30-40s thinking blocks on CPU, ever.
- `brain_keep_alive: "5m"` (was 30m) — Ollama frees the brain's RAM
  25 minutes sooner. On very tight RAM set `"1m"`.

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

- **The cat cannot hear me (GUI mode)**: check the startup line —
  `[mic] listening — just talk to the cat` means the mic opened. If you
  instead see `[mic] sounddevice not available`, run
  `pip install sounddevice` (PipeWire/PulseAudio must be running). If the
  line shows an open failure, test the device with `arecord -l` and check
  it is not muted/occupied by another app.
- **Mic is on but nothing happens**: the energy VAD needs you to PAUSE for
  ~0.6s after speaking to close the segment. Speak up — very quiet mics
  below the energy threshold are treated as silence. First transcription
  also takes a while (faster-whisper model load).
- **Everything typed works but voice does not**: run
  `python -m dexiwa.main --no-mic` and type in the terminal; if typing
  works, the problem is purely audio, not the brain.
- STT: `pip install faster-whisper` (the `--check` line shows it).
- TTS: `piper` must be installed or `python3 -m piper_tts` importable;
  otherwise the cat falls back to printing to the terminal (by design).

## 7b. The eyes and the hands on Wayland (v6)

On Wayland the cat NEEDS two system packages it cannot work without:

```bash
sudo pacman -S grim ydotool
```

- `grim` — compositor screenshots. Without it the cat is BLIND on Wayland:
  the old mss grab sees only XWayland and returns a black frame (the
  "the screen is completely blank" live failure). Verify:
  `grim /tmp/t.png && ls -la /tmp/t.png`.

- `ydotool` — keyboard/mouse INTO native Wayland apps (Firefox and every
  GNOME app). XTEST reaches XWayland windows only; ydotool injects through
  uinput at kernel level and lands in every window. It needs its daemon
  (the socket lands at `$XDG_RUNTIME_DIR/.ydotool_socket`, ydotool's own
  default):

```bash
systemctl --user enable --now ydotoold
```

If your package has no `ydotoold` unit (Arch once shipped none), set it up
by hand once:

```bash
# 1. uinput permission (one time)
sudo groupadd -r uinput
sudo usermod -aG uinput $USER
echo 'KERNEL=="uinput", MODE="0660", GROUP="uinput", OPTIONS+="static_node=uinput"' \
  | sudo tee /etc/udev/rules.d/80-uinput.rules
sudo udevadm control --reload-rules && sudo udevadm trigger

# 2. log out and back in (group membership), then start the daemon
ydotoold &          # or make your own systemd unit for autostart
```

Verify: `pgrep ydotoold` shows a PID, `ls $XDG_RUNTIME_DIR/.ydotool_socket`
exists, and `python -m dexiwa.main --check` prints
`[ok] actuator live via ydotool`. Without the daemon, `ydotool` fails with
a socket error — the cat's `click`/`type`/`move mouse` tools will report
failure.

## 8. The tests (sanity of the install)

```bash
python -m pytest tests/ -q     # must be 168 passed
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

## 10. conversation.txt — the full transcript (v7)

Everything the cat hears, thinks, runs and says is now logged to
`conversation.txt` in the directory you started dexiwa from, one line per
event, and the previously invisible events also show in the terminal:

- `[you] (heard) ...` / `[you] (typed) ...` — what the cat received
  (heard = microphone, typed = terminal; PART lines are the live partials)
- `[tool] name(args) -> ok/FAIL: outcome` — every command it executed
- `[route] lane ms, tools=...` — which lane answered and how long
- `[err] ...` — anything that failed
- CAT (what was spoken), BRAIN (the model's raw reply), MIC (echo-guard
  mutes), CONFIRM (y/n answers), AMBI (idle behaviors) are file-only.

When something misbehaves, close dexiwa and send the last session from
`conversation.txt` (from `=== dexiwa session` to `=== session closed`) —
that single block answers "was it the mic, the model, or the hands?"
without any guesswork. The file is gitignored; delete it any time.

## 11. v8 fixes from the 2026-12-27 conversation.txt

- **"launch failed: process exited immediately (code 0)"** — that was a
  FALSE failure: the launcher handed the request to the already-running
  instance (localdive `_launch` semantics). rc 0 = success now.
- **URLs opened in the wrong browser** — open_url used xdg-open, which
  goes to the DEFAULT browser. It now takes `browser="firefox"`; the brain
  passes it whenever you name a browser.
- **"the screen is completely blank" on GNOME** — grim cannot capture on
  GNOME at all. The cat now calls GNOME Shell's own screenshot API via
  gdbus (zero new packages) before falling back.
- **The cat answered coughs with 4B turns** — "(coughing)", "Ah", "IP",
  "7" are noise, silently ignored now (zero model calls).
- **Eternal "thinking ..." holding the busy lane** — every brain call is
  bounded by a 90 s watchdog (cfg.brain_timeout_s); a stalled/slow
  stream becomes an apology, not a frozen cat.

## 12. v11 fixes — the ears, the echo, the element hands

- **"the STT writes wrong words / misses the first word"** — three stacked
  causes, all fixed by the v11 defaults (SETUP.md 4b table): Silero VAD
  threshold 0.5 clipped quiet onsets (first word hallucinated → now 0.42),
  min-silence 0.1 cut mid-syllable (→ 0.3), and clipped onsets decoded
  without padding (→ 0.2 s silence each end). Tune `stt_vad_threshold`
  between 0.35 (quiet talker) and 0.6 (noisy room) in config.json.
- **"the cat answers itself / talks to nobody"** — the mic was hearing the
  cat's own TTS after the mute window (queue lag, overlapping playback,
  long speaker tails). The v11 self-echo guard (echo_guard: true) drops
  any transcript that is the same folded words as what the cat just said
  within 8 s — exact repetition always, fragments at >=0.8 containment.
  A transcript with 2+ new words always passes ("now close firefox boss"
  after "firefox is open" is YOU). Drops appear in conversation.txt as
  "echo guard: dropped own-voice transcript".
- **"click_element says no_element / atspi_unavailable"** — enable
  accessibility on the box: `sudo pacman -S at-spi2-core python3-gi`,
  `gsettings set org.gnome.desktop.interface toolkit-accessibility true`,
  then RESTART the app you're controlling (Firefox publishes its tree on
  next launch). Until then the vision lane (screenshot + click) keeps
  working — the element hands are an upgrade, not a dependency.
- **"type_into_element says refused: protected_field"** — that is the
  design: the OS marks password/secret fields and the cat will not type
  into them, unconditionally (JARVIS screenact law). Type it yourself.
- **"the island meter doesn't move"** — the VU meter only animates while
  the listening lane is live (your voice, mic on_level events). --no-mic
  sessions have no level events, so no meter; everything else still shows.

## 13. v14 — the settle loop, the injection proof (real-e2e gap A)

- **"every click/type/open feels ~3 s slower"** — that is the v14
  post-action settle loop doing its job (trycua/cua `user_activity.rs`,
  ported verbatim to `dexiwa/platform/user_activity.py`): after a verb
  tool acts, the tool does not report success until the shared monitor
  has been QUIET for 3 s (with the 150 ms re-read, bounded at 8 s) —
  cua's exact numbers. The wait is the point: multi-step clicks used to
  race window animations (open Firefox, click the hamburger menu → the
  menu was still animating in; the click missed). With a playing video
  or a person actively using the desktop the screen never goes quiet, so
  the loop honestly reports `settle: busy` at the 8 s bound instead of
  lying. Tool results now carry `"settle": "idle"|"busy", "settle_ms"`.
  If you want the old fire-and-forget behavior back:
  `DEXIWA_SETTLE=off dexiwa` (or the same env var in the unit tests).
- **"verify 6c says no-consent / no-focus / no-reach"** — 6c is new: the
  injection-hop proof. A REAL GTK window (`harness/injection_sink.py`,
  the localdive practice-app doctrine: it writes its true state to a
  file after every event) gets focused, the cat types a unique proof
  string through the PRODUCTION portal actuator, runs the settle loop
  live, and reads the sink's state back. `no-consent`: run dexiwa once,
  Allow the one-time dialog, re-verify. `no-focus`: the window never got
  keyboard focus and the AT-SPI fallback couldn't click the entry (see
  §12's accessibility setup). `no-reach`: injection went through but the
  window received nothing — that one is real, report it.
- **"the mouse still feels like it fights me while I type"** — the
  settle loop's churn reading already treats a person's activity as busy
  (the shared screen changes when you use it). The pre-action user-idle
  guard (cua's original use, `dexiwa/platform/settle.py::await_user_idle`)
  is ported and unit-tested for the island's future background actions,
  but is deliberately NOT wired into foreground verb tools: your voice
  command IS your hand, and the cat must not wait 3 s for you to stop
  typing before obeying "click there".

## 13. v16 fixes — the 2026-12-29 verify run (cloud, at-spi, e2e)

Symptoms and their fixes, from the live `34/40` run:

1. **`[brain] groq failed: HTTP 403: error code 1010`** — Cloudflare
   bans your ISP/IP for groq.com before auth. Not a DEXIWA bug; the
   v10 chain fails over to google automatically. Change network (VPN /
   hotspot) if you want groq back, or keep google first.
2. **`[brain] google failed: HTTP 400 INVALID_ARGUMENT` on the round
   AFTER a tool ran** — the replayed tool history lacked OpenAI's
   required `tool_call.id` / `role:"tool".tool_call_id` pairing and
   carried Ollama-only fields (`tool_name`). v16's
   `_sanitize_openai_history` now normalizes the full round-trip
   (ids synthesized + paired in order, `type:"function"`, strict
   message keys, string tool content) — pull and the second round
   goes through.
3. **`AT-SPI: Unable to open bus connection ... No such file or
   directory` + the scene driver's `no element matches 'Enable sync'`**
   — your login session exported an `AT_SPI_BUS_ADDRESS` that points
   at a socket from a PREVIOUS at-spi registry (it restarted; the env
   var never updates). Two v16 repairs: the live app and the scene
   driver both drop a dead address and re-query `org.a11y.Bus` over
   DBus before connecting, and the scene driver's click step now falls
   back to the VLA pixel lane (UI-TARS grounding + portal click) when
   the element lane still can't see the target — keep llama-server up
   for that lane. Manual check: `busctl --user call org.a11y.Bus
   /org/a11y/bus org.a11y.Bus GetAddress`.
4. **e2e gui fails (`busy`, `stroll`, `ambient`) only when run from
   your real desktop** — GNOME Wayland exports `DISPLAY` for XWayland,
   and the old GUI stage reused it: mutter refuses client `move()`
   (the stroll read `x 860 -> 860`) and compositing jitter flips the
   timing checks. The stage now ALWAYS drives a private Xvfb
   (`DEXIWA_E2E_REAL_DISPLAY=1` opts into the real display), and the
   busy/stroll/ambient checks poll with the event loop turning
   instead of asserting at one instant.
5. **e2e app stage counts wrong brain turns / heard coughs** — running
   `python3 tests/e2e_live.py` by hand loaded `./keys.env` and the app
   left for the cloud (only 1 of 3 harness requests) while the LIVE
   microphone injected a noise turn. The stage is hermetic by
   construction now: cloud keys stripped, an empty regular file pinned
   as `DEXIWA_KEYS_ENV` (a `/dev/null` pin was silently skipped — not a
   regular file!), and `--no-mic` for the app subprocess.
6. **the confirm probe core-dumps after printing its ok verdict** — a
   daemon thread still owned stdin at interpreter shutdown; the probe
   now leaves via `os._exit(0)` once the verdict line is out.

## 14. v17 fixes — the 2026-12-30 verify run (39/40, scene driver, 5b)

Symptoms and their fixes, from the live `39/40 + 6e scroll/combo` run:

1. **e2e `app.mic-or-fallback-announced` FAIL** — the app ran with
   `--no-mic` and said NOTHING about it: the `mic=off` banner rides in
   `convo.sys()`, and SYS is file-only (`_ECHO_TAGS` is
   YOU/TOOL/ROUTE/ERR — the terminal never shows it). The OFF case now
   announces its own lane on the terminal
   (`[mic] mic=off — terminal input only`), exactly like the
   on/unavailable cases; the e2e check greps `[mic]`/`listening`/
   `mic=off` and now passes.
2. **verify 5b `HTTP 500 XML syntax error ... element <function>
   closed by </parameter>`** — qwen3.5:2b mis-nests its own XML tool
   call and Ollama's SERVER-side Go parser refuses the whole request.
   The agent has had the v13 raw-mode retry for exactly this since
   2026-12-28 (no `tools` on the wire, the manifest rides in the
   system prompt, tolerant client-side extraction) — but verify 5b did
   the request WITHOUT the retry, so the probe died on the model's
   output instead of judging the payload. 5b now runs the same
   production retry: a tool-parse 500 is answered on the raw lane and
   reported `ok ... raw-mode retry lane`; HTTP 400 (real context
   overflow) still fails the check with the num_ctx hint.
3. **6e scroll `vadjustment 0.0 -> 0.0: the list never moved`** — the
   driver aimed the wheel at the "window center" computed from the
   practice app's configure-event x/y — which GTK3 on Wayland reports
   as (0,0). The computed point landed wherever (w/2, h/2) falls on
   the REAL screen (over the radios), so the wheel scrolled nothing.
   The driver now takes the LIST's own rectangle from the AT-SPI tree
   (`item XX` rows, else the tree/table/list element, else geometry
   fallback) — the registry's desktop coordinates are ground truth.
4. **6e combo `new keyvals []: ctrl+a did not land`** — the click step
   (a real pointer click, element and pixel lane alike) leaves
   keyboard focus on the CHECKBOX, and ctrl+a reached the window but
   not the entry. The practice app's state now reports `entry_focus`
   (the true-state doctrine — read live at every event write), and the
   driver sends ONE shift+tab (checkbox -> entry is the adjacent focus
   link) before the chord. No shift+tab is ever sent when the entry
   kept focus.
5. **6e click flaky via `pixel@(219,14)`** — the practice app STILL
   warned `Unable to open bus connection ... at-spi2-328D13/socket`
   after v16's env drop, because the atk-bridge's `~/.cache/at-spi/
   bus_<display>` cache survives registry restarts and re-sends fresh
   apps to the dead socket. The driver now globs
   `$XDG_RUNTIME_DIR/at-spi2-*/socket`, CONNECT-TESTS each candidate
   (a dead file refuses; a missing dir cannot connect; only the live
   registry accepts) and pins the winner as `AT_SPI_BUS_ADDRESS` — an
   explicit env var wins over the cache, covering both the driver's
   own libatspi and the spawned child. The tree then publishes and the
   element lane does the click by name; the VLA pixel lane stays as
   fallback.
6. **6e verdict protocol** — run.py printed per-step details to
   stdout BEFORE the verdict, so verify 6e's `case "$scene_probe" in
   ok*` could never match even a green run (and the v16 drop notice
   would have broken it too). stdout is now protocol-pure: the verdict
   line first; every diagnostic (pin notice, per-step details) goes to
   stderr, which verify.sh already discards.

## 15. v18 fixes — the 2026-12-30 verify run (6e click/scroll/combo, the
element lane root cause)

Symptoms and their fixes, from the live `6e fail` run (click
`sync=False`, scroll `vadjustment 0.0 -> 0.0`, combo `new keyvals []`):

1. **ROOT CAUSE, verified against every symptom** — the old element
   hands walked the tree through the gi.Atspi/pyatspi bindings and
   clicked at the CENTER OF THE REPORTED RECTANGLE. On GNOME Wayland
   a GTK app cannot know its window origin (the compositor never tells
   it), so the atk-bridge reports every rectangle in WINDOW-RELATIVE
   units with the topleft at (0,0) — localdive's own source says it
   outright: "GTK 4 does not know where its window is and calls every
   place on the screen 0, 0" (same class of failure for GTK3). The
   consequences line up one to one with the three red steps:
   - the coordinate click landed wherever a window-relative point
     falls on the real screen, toggled nothing (`sync=False`) and
     STOLE FOCUS from the practice window — so the chord that followed
     reached no window at all (`new keyvals []`: not even 'a'
     arrived);
   - the wheel at the "list rectangle" — the same window-relative
     units — scrolled whatever really stands there (`vadjustment
     0.0 -> 0.0`);
   - the same binding walk read the entry's value through a camelCase
     `queryText()` guess that the gi binding does not expose, so the
     witness read `seen=''` even when the entry HAD the proof text.
2. **THE FIX — localdive's own production code, vendored verbatim**
   (`dexiwa/platform/localdive_atspi.py`, from the reference repo's
   `src/localdive/a11y/atspi.py` + its base/types/windows helpers,
   Apache-2.0, byte-identical apart from the five marked changes in
   its header). It talks to `org.a11y.atspi` DIRECTLY over D-Bus
   (jeepney), so there is no binding-API surface to get wrong, every
   question is in flight at once, and the four verbs become
   coordinate-FREE:
   - **CLICK**: `org.a11y.atspi.Action.DoAction` on the checkbox —
     the control's own interface toggles it without any pointer
     event, so nothing steals focus and the entry text stays
     untouched (the localdive others-untouched doctrine still
     holds);
   - **SCROLL**: the scrollbar's `org.a11y.atspi.Value` interface —
     `CurrentValue` IS the adjustment, setting it moves the
     vadjustment deterministically (one entry in the vendored role
     table maps GTK scroll bars onto the slider/Value path, the same
     mapping localdive's own UIA table makes for Windows scroll
     bars);
   - **COMBO**: `Component.GrabFocus` on the entry before the chord —
     deterministic refocus, no shift+tab guessing (the v17 walk stays
     as the fallback when the lane is unavailable);
   - **WITNESS**: the entry's value through the Text interface the
     way a screen reader reads it (`CharacterCount` then
     `GetText(0, n)`) — the `seen=''` class of failure is gone.
   The lane is PINNED to the practice app's pid (their `_roots`
   matches apps by `GetConnectionUnixProcessID`), so the walk is on
   the right tree by construction — the "wrong window walked" class
   is gone too.
3. **jeepney is the only new dependency** (pure python, no C
   extension): `pip install jeepney` (or `sudo pacman -S
   python-jeepney`). verify 2c now checks it; without it 6e honestly
   prints `not-ready (the v18 element lane needs ... pip install
   jeepney)` on GNOME Wayland instead of running the known-broken
   coordinate lanes — install and rerun.
4. **the brain tools got the same lane** — `click_element` now
   prefers DoAction and `type_into_element` prefers EditableText
   (`SetTextContents`) with the old coordinate paths as fallbacks, so
   the live "click the Enable sync checkbox" turn works on GNOME
   Wayland for the same reason 6e does.
5. **the vendored module is pinned by the reference's own tests** —
   `tests/test_localdive_atspi.py` is localdive's fake-bus harness
   (real jeepney D-Bus wire, fake accessibility bus) vendored with
   the module; 15 tests prove the reader, the pid matching, the
   coordinate projection, `invoke`, `set_text` and `set_value` —
   the exact code 6e drives on the live desktop.

## 16. v19 fixes — the 2026-12-31 live reports (the cat not appearing;
6e `not-ready` while jeepney WAS importable)

Symptoms and their fixes, from the live b861be6 run (all green except
6e, plus "my cat is not appearing"):

1. **the cat not appearing — ROOT CAUSE, reference-verified** — the v18
   lane's vendored `_bus_address()` flips `org.a11y.Status.IsEnabled`
   true as a screen reader does, and NOTHING ever flipped it back (the
   reference that code came from is a short-lived CLI; dexiwa is a
   desktop app). at-spi PERSISTS that flip in the
   `toolkit-accessibility` key of `org.gnome.desktop.interface`
   (documented in the same class by mimik #245: it survives quitting,
   logging out, even uninstalling). Every later Qt app then loads its
   at-spi bridge at QApplication construction — and Qt's
   `AtSpiAdaptor::registerApplication()` does a BLOCKING
   `reply.waitForFinished()` (qtbase source, "TODO: make this async"),
   so a wedged or dead at-spi bus makes a PyQt app hang before its
   first window: the cat never appears, with no Python traceback. The
   same hang class hit cua's driver (trycua/cua#4894: "Qt applications
   hang at launch ... QAtSpiDBusConnection::connectA11yBus").
2. **THE FIX — mimik #275's lifecycle, copied verbatim in substance**
   (`dexiwa/platform/atspi.py`: `a11y_switch_on` / `a11y_restore`):
   - switch on ONLY when `IsEnabled` reads False, and write a marker
     file (`~/.cache/dexiwa/a11y-on.marker`) — the crash record that
     WE flipped it, not a screen-reader user;
   - restore on exit (the scene driver's finally + atexit; a screen
     reader that appeared meanwhile keeps the bus on);
   - the marker survives a kill: the cat's `run_gui` and `main` heal
     the leftover BEFORE Qt reads the state — the crashed-run recovery
     mimik ships.
   `tests/test_a11y_switch.py` (12 tests) pins every branch hermetically.
3. **6e `not-ready (needs jeepney)` while jeepney WAS importable** —
   two real defects hid behind that lying message:
   - `Lane.read()` swallowed every exception (`except Exception: pass`),
     so a dead bus read returned `[]` and the skip GUESSED "jeepney".
     v19 copies localdive's own `TreeSource.snapshot` pattern: the
     exception lands in the note ("The controls of this window cannot
     be read: ..."), `AtspiHands.lane_note` carries it out, and the
     skip prints the REAL reason (`needs jeepney` is reserved for the
     one case it is actually true);
   - the flip race: the switch happened AFTER the practice app spawned
     (inside the lane's first read), so a registry restart stranding
     the app on the pre-flip socket left its tree unpublished and the
     lane read empty. v19 switches accessibility on BEFORE the socket
     pin and BEFORE the app spawns, then RE-pins the live socket so
     the app, the driver and the lane all land on the same post-flip
     bus; the lane build also gets 6 s of patience (the practice app's
     own `wait_for` doctrine) for the bridge's asynchronous
     registration.
4. **the app's active-window lane was dead code** — the v18 glue called
   `ld.discover_active_window()`, a function that NEVER EXISTED in the
   vendored module (AttributeError, swallowed: `click_element` always
   silently fell back to coordinates in the live cat). v19 routes the
   no-anchor lane through the old lane's own `_active_window` gi walk
   (live since v13) and pins the hand-off in
   `tests/test_atspi_hands.py` (the lane builds, the factory switches
   a11y BEFORE the vendored flip — the order is the whole fix).
5. **the desktop hygiene rule the lane now follows** — after any
   dexiwa run the desktop looks the same as before it: `IsEnabled`
   restored, marker cleared. If a killed run ever leaves the flag on
   anyway, the next `python3 -m dexiwa` heals it before Qt reads it
   (or one manual `gsettings set org.gnome.desktop.interface
   toolkit-accessibility false` — only when NO screen reader is in
   use).

## 17. v20 fixes — the 2026-12-31 live reports (6e's empty tree, the
orphan socket; the full end-to-end proof on a real at-spi stack)

The two live reports after pulling v19 (both on a healthy-looking
box: verify ALL GREEN, 734 unit tests, 40/40 e2e, the AT-SPI bus
answering):

1. **6e still skipped** with the honest note `This app does not show
   its controls to the accessibility service` — even after
   `gsettings set org.gnome.desktop.interface toolkit-accessibility
   true` (which changed nothing: it was already on).
2. **the user asked about the one `s` in the unit-test line** — that
   is `tests/test_atspi_hands.py::TestPurity::test_imports_with_no_
   bindings`, a CONTRACT test for headless boxes that by design
   skips on a box that HAS the a11y bindings. 734 passed, 1 skipped
   is the healthy state; it is not a failure.

### The root cause (proven, not guessed)

A sandbox reproduction was built from the REAL distro pieces —
`at-spi-bus-launcher`, its private `dbus-daemon`, `at-spi2-registryd`,
Xvfb, dconf — driving the repo's own lane code against the real
practice app. On a healthy stack the v19 lane reads the app's full
tree (20 elements: textbox/checkbox/radios/list/button) in ONE pass:
**the code was right all along; the box's bus state was not.**

The at-spi2 source (`bus/at-spi-bus-launcher.c`) explains how a box
gets there: every accessibility flip can move the a11y bus, and a
launcher that dies without its graceful exit path (SIGKILL, a crash,
a systemd unit restart) leaves its `dbus-daemon` child ALIVE on an
old socket — an **ORPHAN bus**: it still ACCEPTS connections (the
v17 connect-test passes!), it even runs its own registry — but it is
NOT the bus the current launcher answers `GetAddress` for. The v19
pin globbed the runtime dir (`at-spi2-*/socket`, newest mtime, the
connect test), so on a box with such an orphan the practice app could
be pinned onto the orphan while the vendored lane read the CURRENT
launcher's bus: two buses, `elements=0`, and the lane reports the
app "does not show its controls" although the app is running and
publishing — to the wrong bus. Reproduced on the real stack: same
message, byte for byte; then the v20 pin reads 20 elements on the
SAME box with the orphan still present.

### The fix (the exact call the vendored lane makes)

`live_atspi_bus_address()` now asks **`org.a11y.Bus.GetAddress` on
the session bus FIRST** — the launcher's OWN answer, the exact call
the vendored `localdive_atspi._bus_address()` makes (down to the
three-argument `DBusAddress`: without the interface in the message
GDBus answers `UnknownMethod "Object does not exist at path"`),
connect-tests it, and only falls back to the glob (which now also
covers the modern `$XDG_RUNTIME_DIR/at-spi/bus[_DISPLAY]` socket
layout of at-spi2 >= 2.56 alongside the classic at-spi2-XXXX one).
App, lane and launcher then land on ONE bus by construction — the
orphan can still accept connections all it wants; nobody asks it
anymore. Pinned in `tests/test_scene_driver.py`
(TestLiveAtspiBusAddressV20: the launcher's answer beats a newer
orphan, a dead answer falls back, the glob survives, the new layout
is covered, garbage answers never become pins).

### The one-time cleanup for an already-poisoned box

The v19 marker discipline covers every flip DEXIWA makes from now
on; it cannot know who flipped the flag in the v18 era. If the box
still misbehaves after pulling v20, clean the old state once:

```sh
gsettings set org.gnome.desktop.interface toolkit-accessibility false
rm -rf ~/.cache/at-spi          # the atk-bridge's stale bus cache
systemctl --user restart at-spi-dbus-bus.service   # or log out/in
```

Afterwards: the cat starts fast (no Qt bridge at startup → no
`registerApplication` block), and 6e pins from GetAddress.

## 18. v21 fix — `python3 -m dexiwa` (the 2026-12-31 live report, right
after the ALL-GREEN verify)

The report: verify 40/40 ALL GREEN, then
`python3 -m dexiwa` died with "No module named dexiwa.__main__; 'dexiwa'
is a package and cannot be directly executed". Section 16 above had
already promised this exact command as the healing command for the
toolkit-accessibility flag — the package just never had a
`__main__.py`. The fix: `dexiwa/__main__.py` forwards to
`dexiwa.main:main` (the same function the console script and
`python3 -m dexiwa.main` use). Pinned in
`tests/test_entrypoint_alias.py` (import has no side effects; the
alias is the console-script target; a fresh interpreter resolves it).

## 19. v23 — the compound plan, the WAF park, the full preflight (the
2027-01-01 live log, the third session of the same three shapes)

The log: "open firefox and search for arch linux wallpaper" -> [route]
decision on open_app ONLY (the search half dropped — the small router
acts on verb #1 and returns; prompts never stopped it); "click the
search box" -> groq "stream failed: stream watchdog" (the edge WAF that
403'd with error 1010 now holds the stream open, so every turn burned
the 90 s watchdog before the failover, and groq was retried again 60 s
later); and the user's law, verbatim: "commands that need to be run
before the main dexiwa running like llama server, accessibility and
ydotool or any other commands must be run automatically."

1. **The compound rule** (`dexiwa/decision.py`): a request that chains
   >= 2 imperative segments (" and " / " then ") is a PLAN, and plans
   are the brain's multi-round tool loop — deterministically escalated
   BEFORE the router model is even woken (reason
   `compound_request_brain_loop`; vision stays in needs when the
   request mentions seeing). freefall's decider/planner split says the
   same thing: their DECIDER answers bounded questions and their
   PLANNER emits one command per line; the decider is never allowed to
   swallow a sequence.
2. **The hard-down park** (`dexiwa/brain_router.py`): a WAF ban (HTTP
   403/401, "error code: 1010") or a stalled stream parks the provider
   for 6 HOURS (`brain_hard_down_s` in config; 0 = the old 60 s), not
   60 s — per-IP bans do not heal on a minute scale. A 429 keeps the
   short cooldown.
3. **The completed preflight** (`dexiwa/preflight.py`): `ollama serve`
   and `ydotoold --socket-path $XDG_RUNTIME_DIR/.ydotool_socket` now
   start exactly like llama-server does — spawned detached, log under
   <data_dir>/logs/, health-polled, idempotent, never sudo, never
   fatal (preflight_ollama / preflight_ydotoold escape in config).
   The a11y report now NAMES Firefox when it was running from before
   the flip (its tree is invisible until it is restarted once).
4. **The manual equivalent** (still works, now optional):
   llama-server, ollama serve, ydotoold, the a11y bus — all started by
   the preflight; see README's Run section.

## 20. v24 — the hands lane, the honest google round (the 2027-01-01
log: "still you can see dexiwa cant type, cant find, can scroll, can
use mouse or cant click nothing is working")

The log: "now click on the searchbar and type youtube.com" -> [route]
llm (max rounds) **169685 ms**, with every cloud provider failing at
exactly the wrong moment (groq free-tier window / WAF, google 400,
cloudflare empty stream) and the LOCAL 2B fallback flailing:
`dexter_click({})` with NO arguments, `read_elements` against a Firefox
that publishes no AT-SPI tree (started before the bus flip), and the
insult on top: the 2B typed **its own greeting** into the window —
`type_text("Hello! How can I help you today?")`. The reference reading
(freefall, autumn, jiwa, opensky — cloned and read 2027-01-02, not
guessed) settled the architecture questions:

- freefall: "instant commands ('scroll down', 'type hi') need no
  model"; every malformed command is a `bad_command: <reason>` RESULT
  fed back to the model — never a dead end.
- autumn: the first step of a plan runs AT_ONCE; a small local model is
  never left waiting behind the cloud.
- jiwa: the whole step batch is validated BEFORE any input; a text-JSON
  reply is refused outright.
- none of them use AT-SPI as the primary lane for browsers at all — the
  eyes (screenshot -> grounding model) are; dexiwa's VLA hand
  (UI-TARS-2B on llama-server) was armed the whole time.

1. **The hands lane** (`dexiwa/hands_lane.py`, Layer 0c in
   `agent.handle`): a request whose EVERY segment is a ground verb
   (click / type-enter / press-hit / scroll / open) runs the sequence
   directly — click via `uitars_click` (the VLA eyes+hand), the rest
   via the portal keys — **zero model calls on the critical path**.
   "now click on the searchbar and type youtube.com" is now a ~5 s
   click+type, no cloud, no AT-SPI tree, no 2B. A non-hands segment
   ("... and search for X") declines the lane (None) and the request
   escalates exactly as v23 said; a failing hands step RC-2 escalates
   to the brain naming what already ran.
2. **The google structure fix** (`dexiwa/brain_router.py`
   `_sanitize_openai_history`): the 400 "Please ensure that function
   call turn comes immediately after a user turn or after a function
   response" had two code causes: (a) the history window could START
   mid-round (`history[-max_history_turns:]`, the ctx trim) — the
   window is now re-based to the first user turn (leading system
   survives; `agent._trim_history_to_budget` snaps the same way); (b)
   the 2B's echo reply carries content AND tool_calls in ONE assistant
   turn, which Gemini cannot map — for google the text of a mixed turn
   is dropped on the wire (the history keeps it for the local replay).
   And every UNSIGNED call of a multi-call turn now carries the
   documented dummy signature (v22 stamped only call #1).
3. **The typing-echo veto** (`dexiwa/agent.py`): a typing tool whose
   text is the model's own reply — and not text the user asked for —
   is refused deterministically; the veto lands as a tool message that
   tells the model why. The keyboard is never the model's megaphone.
4. **bad_command hints** (`dexiwa/agent.py`): an `invalid_args` failure
   now names the tool's required fields ("this tool needs: target") —
   freefall's law: the executor teaches, the model recovers.

## 21. v25 — the self-mask, the submit law, the model law (the
2027-01-02 log: "still dexiwa is only working 5%")

The log: `uitars_click({'target': 'the searchbar'})` reported
`ok: clicked [689, 1017]` then `[607, 735]` — coordinates in the cat's
own bottom band, not the Firefox search box — followed by
`settle: busy, settle_ms: 8002` on EVERY verb, and typing that went
nowhere visible. Three separate root causes, all DEXIWA's own, all
fixed with the reference repos' laws (jiwa cloned and read 2027-01-03,
not guessed):

1. **The cat was IN the grounding frame.** The avatar (always-on-top,
   strolls the lower half, 40 ms animation) and the island are inside
   every screenshot the VLA grounds. The same pipeline is 11 px-accurate
   on a clean frame (verify 6d: circle=11px square=6px), so the model
   was not broken — it was looking at a screen whose most salient
   "searchbar-looking" interactive thing was the cat's own face. jiwa's
   answer (app/main.js share(): "The bar stays above other windows, so
   it would cover GNOME's dialog" -> `bar.hide()`): the assistant's own
   overlay never gets to interfere. **Fix:** the whole hands sequence
   runs self-masked (`dexiwa/platform/selfmask.py`) — the cat + island
   hide through the UI thread for look-click-type-settle, then reappear.
   `selfmask_enabled: false` in `config.json` turns it off.
2. **The cat's own animation poisoned the settle clock.** The churn
   probe reads "seconds since the screen last changed"; a 40 ms self
   repaint means that is always ~0.1 s, so the cua doctrine (3 s quiet,
   8 s bound) NEVER converged — 16 s of the 19.6 s turn was settle, not
   acting. **Fix:** hands steps settle on their own short policy
   (0.8 s quiet, 2.5 s bound, `dexiwa/platform/settle.py`), and they
   settle while the cat is hidden, so the reading is the REAL desktop.
   A fresh-frame wait (0.8 s of stillness, bounded 2 s) also runs BEFORE
   each grounding, so the VLA never grounds a mid-animation frame
   (freefall's change-gated screen stream law).
3. **Nothing submitted.** "click the searchbar and type youtube.com"
   left the text sitting in the box — Enter was never pressed, so even
   a perfect click+type LOOKED broken. **Fix (jiwa cost.js:220, the
   newline-runs-the-command law):** a type step that follows a click on
   a search/address/url bar gets the press-enter step appended
   deterministically (`dexiwa/hands_lane.py`).

And the **model law** (the user's own words: "the vlm or image action or
analysis must go only on UI-TARS-2B VLA; the qwen model is only for
planner"): `local_vision` now defaults to FALSE — the local qwen3.5
planner never receives an image even as a fallback. Image action =
UI-TARS (uitars_click, and look_and_click routes through the live VLA
hand); image analysis = the cloud vision line (gemini → cloudflare).
Fully-offline setups set `"local_vision": true` in `config.json` to
restore the old local eyes.

**What you should see on a `now click on the searchbar and type
youtube.com` turn now:** the cat and island disappear for ~2-4 s (that
is the self-mask), the click lands on the real search box, the text
types, Enter presses, the page loads, the cat reappears and says
"clicked the searchbar, typed youtube.com and pressed enter to run it,
meow!". If the click STILL lands wrong after this, send the
`conversation.txt` turn plus `verify.sh` section 6d output — with the
cat out of the frame, that is a model/serving issue (llama-server
template or quant), not a routing one, and the next step is trying the
FP16/BF16 gguf or a different UI-TARS build.

## v26 — the official prompt, the evidence, the recheck (the 2027-01-02 "still zero result" report)

The v25 self-mask held up (the fresh probe read `quiet`), but the click
coordinates were still garbage ([689,994] then [378,594] for a Firefox
address bar that lives at y≈100). The real defect was found by comparing
the shipped prompt against the OFFICIAL UI-TARS harness (OSWorld
`mm_agents/prompts.py`, the one bytedance/UI-TARS points at):

- **the prompt was off-distribution.** dexiwa asked for
  `click(point='<point>x1 y1</point>')` — the **Qwen2.5-VL** spelling.
  UI-TARS-2B was SFT-trained on
  `click(start_box='<|box_start|>(x1,y1)<|box_end|>')` (0-1000 grid,
  confirmed: OSWorld's parser divides by factor=1000). A model handed
  the wrong action space degenerates — the live answers were bare
  `click(start_box='(x,y)')` shapes landing nowhere. **Fix:** the official
  `UITARS_USR_PROMPT_NOTHOUGHT` template verbatim, `max_tokens` 18 → 48
  (the official action is 14-20 tokens).
- **no evidence.** Every ask now writes the exact fitted frame + the raw
  reply to `~/.cache/dexiwa/ground/<time>-<target>.png` (+ `.txt`). Run
  `python3 harness/live_uitars_probe.py` and open the newest files to SEE
  what the model was shown. `"uitars_evidence": false` in config.json
  disables it.
- **no recheck.** The tools said ok and the cat meowed success while the
  screen never changed. Now: a probe frame before/after the sequence; a
  no-change verdict is SPOKEN ("... — but the screen did not change,
  boss: the click may have missed"), logged (`[hands] recheck: no-change
  (0.03% of the screen moved)`), and carried in the tool result
  (`"recheck": "no-change"`). `DEXIWA_RECHECK=off` disables it.
- **the eyes law, finished.** `look_at_screen` (image ANALYSIS) routes
  through the UI-TARS island; a down island is an honest error, qwen
  never sees a pixel, and the qwen-vision fallback in `look_and_click`
  is gone. verify.sh section 6 now proves the eyes THROUGH the island
  (`harness/live_uitars_probe.py look`), and 6d gained the
  browser-mockup scene (address bar at the top + a big centered search
  box — the exact live trap; both must land within 60 px, the address
  bar inside the top band).

**If 6d reports `off_target ... browser[...]`:** the official prompt is
still failing on browser-like UI — paste that line PLUS the newest two
files from `~/.cache/dexiwa/ground/` and the diagnosis is mechanical
(we see exactly what the model saw and what it answered). Also confirm
the mmproj your llama-server loads is the UI-TARS-2B one from
`~/models/ui-tars/` (a Qwen2.5-VL mmproj against the 2B model is a real
mismatch that breaks real-screen grounding while still passing simple
shape tests).

## v27 — the finder cascade, the action ledger, the latency law (the 2027-01-03 "wrong video / no memory / slow" report)

The v26 pipeline proved correct (the 6d grid errors were 13 px and 5 px),
yet the live session still clicked the WRONG video ("i told to click on
some video with name it play random one", "when i told to play 4th one
on a column it play 2nd one"), forgot its own actions ("dexiwa dont have
any memmory as it dont kwow its last action what it open"), and burned
20-40 s per llm turn. Three different root causes — researched across
the cloned reference repos (localdive, NOCA, browser-use, DeskDive, cua,
OpenManus, OSWorld, bytedance/UI-TARS) and fixed with their code:

- **A 2B VLA cannot count or read 9-px text — by design.** NOCA,
  browser-use, DeskDive and cua ALL hand the model a numbered element
  list instead of trusting vision ordinals; localdive is the only repo
  with the natural-language resolution (`_ORDINALS` + row-major
  `(round(y/12), x)` indexing). **Fix:** `uitars_click` gained lane 1 —
  `dexiwa/platform/targets.py` parses "4th / right column / 1st row /
  named X", `element_finder.py` resolves it against the ACTIVE window's
  AT-SPI list (token-subset + fuzzy + region + row + ordinal), and the
  click rides the existing a11y lane. The VLA is lane 2, exactly as in
  v26. `"via": "element"` in the tool result says lane 1 answered; the
  `how` field names the exact element clicked. If Firefox was started
  BEFORE the cat, its tree is empty — restart Firefox once (the preflight
  prints this), otherwise the lane parks 30 s and the VLA answers (same
  behavior as v26, honest fallback).
- **No action memory.** Every tool dispatch now lands in
  `~/.local/share/dexiwa/actions.jsonl` and a bounded recap + "current
  state" line enters every brain round's system prompt (localdive
  history.py + NOCA ledger.py doctrine). Check the file after a session;
  it is the cat's own diary of what it opened/clicked/typed.
- **The 20-40 s turns had three stacked causes.** (1) Groq free-tier RPM
  exhausted -> every planning round paid the google/cloudflare failover;
  now tool-result rounds plan on the LOCAL qwen3.5 and only the final
  user-facing answer rides the chain (`"brain_local_tool_rounds":
  false` restores it). (2) Google 400 "Please ensure that function call
  turn comes immediately after a user turn or after a function
  response" -> provider down 60 s; the router now synthesizes responses
  for calls the caller never answered, so a replay is never rejected.
  (3) settle/fresh bounds burned ~7 s per hands turn on autoplaying
  pages; bounds are 1.6 s / 1.2 s now (the recheck probe still proves
  the effect).

**If a click still lands on the wrong element:** look at the tool
result — `"via": "element"` + `how` means the tree resolved it (if the
HOW names the wrong element, run `read_elements` on that window and
check the tree's names); `"via": "uitars"` means the tree could not
answer (empty tree or no match) and the VLA guessed — see the evidence
pair under `~/.cache/dexiwa/ground/`. The 6d probe now grades the
browser scene by RECTANGLE containment: a click inside the element is a
pass even when far from its center; `err=` stays in the line as info.
