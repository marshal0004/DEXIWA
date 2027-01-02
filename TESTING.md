# TESTING.md — the full DEXIWA test guide

Everything on this page is something you can run **on your own box**
(Arch + GNOME Wayland, RTX 2050, qwen3.5:2b + UI-TARS-2B). It covers the
whole ladder the reference apps (jiwa, localdive, opensky, DeskDive,
freefall) demo: **hear → think → talk → type → click → scroll → see →
confirm → full computer control.**

The one rule this repo lives by (localdive's tests/desktop doctrine,
quoted in verify.sh): **verify the real effect, never the constructor.**
Every check below exercises a real model, a real window, or a real
event — nothing passes just because it exists.

---

## 0. The one-command verdict (2–5 minutes)

```bash
bash verify.sh
```

What it proves, section by section (exit 0 = `ALL GREEN`):

| Section | Proves | Needs |
|---|---|---|
| 0 | cloud brain key loads + a real reply from the winner provider | one API key (optional) |
| 1 | lint clean | — |
| 2 | all ~670 headless unit tests (the ONE skip is a contract: `test_imports_with_no_bindings` checks the headless-box behavior and by design skips on a box that HAS the a11y bindings — 734 passed, 1 skipped is the healthy state on your Arch box) | — |
| 2b/2c | the eyes + the element hands really exist on this session | portal consent / at-spi2-core |
| 3 | `--check` captures a REAL frame, not a constructor | portal or grim |
| 4–6 | real Ollama: qwen3.5:2b the PLANNER brain answers text with the REAL brain payload (v26: the eyes live on the UI-TARS island — section 6/6d prove them, qwen never sees a pixel) | `ollama serve` |
| 6 | **the eyes**: image analysis through the VLA island — a real frame in, a description back (v26 model law) | llama-server on :8080 + a real screen |
| 6c | **the injection hop**: a portal keypress lands in a REAL GTK window | portal consent (one-time) |
| 6d | **UI-TARS-2B**: pixel-accurate click self-test (two targets, ≤60 px) + the browser mockup graded by RECTANGLE containment (v27: a click inside the address bar / search box is a pass; center distance stays in the line as info) | llama-server on :8080 |
| 6e | **the scene driver**: type+click+scroll+combo on a real practice window, verified by the app's TRUE state + before/after AT-SPI diff | AT-SPI on |
| 6f | **the island confirm loop**: the ask shows on the pill, YES chip clicked, agent worker unblocked | offscreen Qt (always runs) |
| 7 | voice files on disk (piper + whisper-base) | — |
| 8 | live e2e: TTS + STT + GUI + agent loop + the whole app | first run downloads models |

Every section that can't run on your machine says so honestly
(`[..] skip`), never fake-passes, and any real failure prints `[!!]`
with the exact fix line.

---

## 1. One-time setup (5 minutes, once)

1. **The portal consent (eyes + hands):** launch dexiwa and trigger any
   click once — GNOME shows ONE dialog ("Allow"). Allow it; the restore
   token is saved at `~/.local/share/dexiwa/portal_restore_token` and
   the dialog never appears again.
2. **The element hands (AT-SPI):**
   ```bash
   sudo pacman -S at-spi2-core python-gobject
   gsettings set org.gnome.desktop.interface toolkit-accessibility true
   ```
   then RESTART the apps you want the cat to control (Firefox publishes
   its tree on next launch). verify.sh 2c confirms the bus answers.
3. **The VLA hand (UI-TARS-2B)** — start llama-server BEFORE dexiwa:
   ```bash
   llama-server -m UI-TARS-2B-Q4_K_M.gguf --mmproj mmproj-Qwen2.5-VL...
        --port 8080 --image-min-tokens 1024 --image-max-tokens 1536
   ```
   (the min/max token flags are the llama.cpp #16842 law; verify.sh 6d
   fails with `clipped` if you forget them).
4. `ollama pull qwen3.5:2b` (brain + eyes + router in one model — the
   ONLY local model you need).

---

## 2. The daily driver: talk to the cat (2 minutes)

```bash
python -m dexiwa.main        # or: --no-mic for terminal-input mode
```

Watch the **island (the pill at the top of the screen)** — it is your
live test instrument, five lanes, one look:

| Island shows | Meaning |
|---|---|
| amber **LISTENING** + dancing wave + VU meter | your voice, live |
| periwinkle **THINKING** + pulsing dots | brain streaming |
| green **ON IT** + spinner/progress % | a tool is running |
| purple **SAYING** + equalizer + the reply | the cat talks |
| **CONFIRM?** + YES/NO chips + draining bar | a dangerous action asks |

Say: **"hello cat"** → island LISTENING → THINKING → SAYING with the
reply, the cat lip-syncs, piper speaks, the bubble shows the line.
Everything you said appears on the pill the instant the ears decode it
(live partials while you're still talking).

---

## 3. Full computer control — the jiwa/localdive/openSky test scripts

These are the exact phrases to SAY (or type at `you>`). For each: what
runs, what the island shows, and what PROVES it worked. Test them in
order — each one builds on the last.

### 3.1 Typing into a real window (the injection hop)

Open gedit (or any app with a text box), click into the text area, then:

> "type the weather is great today and press enter"

- **What runs:** `type_text` → portal RemoteDesktop keyboard → the
  REAL window receives every key.
- **Proves:** the words appear in gedit, exactly. The island shows
  ON IT while typing.
- **Automated twin:** verify.sh 6c types a unique proof string into a
  real GTK window and reads the window's true state back.

### 3.2 Keyboard control (keys, combos)

> "press control plus a" · "press enter" · "press alt plus tab"

- **What runs:** `press_key` (single keys, combos, page-down, f5...).
- **Proves:** ctrl+a selects the text you typed in 3.1 (visible
  highlight), alt+tab switches windows.

### 3.3 Clicking (three hands — say any of these)

> "click the Enable sync checkbox"            ← AT-SPI element hand
> "click the File menu"                        ← AT-SPI element hand
> "look and click the wifi icon on the top bar" ← vision + UI-TARS

- **What runs:** `click_element` (reads the app's accessibility tree,
  clicks by NAME — never blind coordinates), or `uitars_click`
  (screenshot → UI-TARS-2B grounds the pixel → portal mouse).
- **Proves:** the checkbox toggles, the menu opens. The island shows
  ON IT (green arc).
- **Automated twin:** verify.sh 6e clicks a real checkbox in the
  practice window and the app's TRUE state records the toggle — plus a
  before/after AT-SPI tree diff (nothing else may change). v18: the
  click goes through localdive's D-Bus element lane
  (`dexiwa/platform/localdive_atspi.py`, vendored verbatim —
  `Action.DoAction` on the control's own interface, NO coordinates)
  with the coordinate lane and the VLA pixel lane as fallbacks. On
  GNOME Wayland the reported rectangle is WINDOW-RELATIVE (GTK cannot
  know its window origin), so a coordinate click can hit whatever that
  point is over on the real screen — DoAction cannot.

### 3.4 Scrolling

> "scroll down" · "scroll up ten" · "scroll in the files list"

- **What runs:** `scroll` → portal pointer wheel events at the point.
- **Proves:** any long page/list moves. Multi-step sequences are safe:
  after every action the v14 settle loop (cua's user_activity port)
  waits for the desktop to stop churning (3 s idle, 150 ms re-probe,
  8 s bound) before the next step — window animations can't race it.
- **Automated twin:** 6e scrolls a 12-row list and requires the
  vadjustment value to actually move. v18: the scroll goes through the
  list's own SCROLLBAR over the same D-Bus element lane
  (`Value.CurrentValue` IS the adjustment — no coordinates); the wheel
  at the tree's rectangle stays as the fallback. On Wayland the wheel's
  aim inherits the window-origin problem above, so the element lane is
  the honest path there.

### 3.5 Seeing (the eyes, verbal)

> "what do you see on my screen?" · "read the window titles"

- **What runs:** `screenshot` → portal ScreenCast frame → qwen3.5:2b
  vision (or gemini in cloud mode) → text answer, spoken back.
- **Proves:** it names what is really on screen (the app you opened in
  3.1). In cloud mode vision routes to gemini.

### 3.6 Apps, windows, clipboard, volume, files

> "open firefox" · "list the windows" · "switch to the editor window"
> "move the window to the left" · "close the window"        ← asks CONFIRM
> "set the volume to forty percent" · "what's my battery?"
> "read the clipboard" · "write hello to the clipboard"
> "list my home directory" · "read the file notes.txt"

Each one dispatches the matching tool; the island's green ON IT arc is
your live proof the tool loop is running, and the spoken reply
summarizes the result.

### 3.7 The safety gate (Session C — the island confirm)

> "delete the file /tmp/junk.txt"        (a dangerous tool)

- **What runs:** the island flips to **CONFIRM?** — the question, a YES
  and a NO chip, and a draining time bar (30 s). Answer it THREE ways,
  test them all:
  1. **click** the YES/NO chip on the pill;
  2. **say** "yes" / "no" (or type `y` in the terminal — same lane);
  3. **say nothing** → after the drain the safe default NO wins.
- **Proves:** dangerous tools (`shell_exec`, `run_command`,
  `close_window`, `write_file`) never run without you; the gate is ON
  THE ISLAND, not buried in a terminal.
- **Automated twin:** verify.sh 6f runs the whole loop (ask shown →
  chip clicked → worker unblocked) against the real widget stack.

### 3.8 Full-computer-control combo (the jiwa demo)

> "open firefox, type dexiwa in the search bar and press enter"

- **What runs:** the whole chain: open_app → (settle) → type_text →
  press_key, multi-step, with the settle loop between steps.
- **Proves:** Firefox opens, the search box fills, the results load —
  exactly what the reference apps demo. Then try:
  > "look and click the first result"

  which chains the eyes (UI-TARS-2B) onto the typing chain.

---

## 4. The automated proofs (when you don't want to talk)

```bash
# the whole chain (uses your real Ollama + models):
bash verify.sh

# or run the new live proofs individually:
python3 harness/live_injection_probe.py    # 6c: a portal keypress lands in a real window
python3 tests/desktop/run.py --keep         # 6e: type+click+scroll+combo on a real practice window
python3 harness/live_confirm_probe.py       # 6f: the island confirm loop
python3 harness/live_uitars_probe.py selftest  # 6d: UI-TARS pixel-accurate clicks
python3 tests/e2e_live.py                   # 8: TTS + STT + GUI + agent loop + whole app
python3 -m pytest tests/ -q                 # 2: ~670 headless unit tests
```

The scene driver (6e) is localdive's tests/desktop/run.py doctrine as a
DEXIWA equivalent: a REAL practice window whose TRUE state is written
to a file after every event — so a pass means the state is right,
nothing else was touched, and the production paths did it.

---

## 5. If something fails (the honest table)

| Symptom | Fix |
|---|---|
| 2c: AT-SPI not importable | `sudo pacman -S at-spi2-core python-gobject` + the gsettings line + restart apps (under venv also `pip install PyGObject`) |
| 2c: jeepney not importable | `pip install jeepney` (or `sudo pacman -S python-jeepney`) — the v18 element lane's only dependency; without it 6e honestly skips on GNOME Wayland instead of proving the click/scroll/combo steps |
| 3/2b: no capture backend | allow the one-time portal dialog (section 1.1) |
| 4/5/6: Ollama not reachable | `ollama serve` + `ollama pull qwen3.5:2b` |
| 6d unreachable | start llama-server (with the 1024/1536 image-token flags) |
| 6d clipped | llama-server IS resizing frames — restart with `--image-min-tokens 1024 --image-max-tokens 1536` |
| 6c/6e no-consent / no-atspi | one-time setup sections 1.1 / 1.2 |
| clicks land nowhere on a native app | the app must be started AFTER toolkit-accessibility went on |
| voice sounds late | first-run downloads (63 MB piper + 207 MB whisper); later runs are instant |
| `DEXIWA_SETTLE=off` | the settle-loop kill switch if you ever need raw latency |
| `[brain] groq failed: HTTP 403 error code 1010` | Cloudflare is blocking your IP for groq.com — not a DEXIWA bug; the chain fails over to google automatically. Use another network/VPN for groq, or leave google first |
| google 400 INVALID_ARGUMENT after a tool round | fixed in v16 (the replayed tool history now carries tool_call ids/ids pairing + strict OpenAI fields); `git pull` if you still see it |
| `AT-SPI: Unable to open bus connection ... No such file or directory` | v16 dropped a dead login-session AT_SPI_BUS_ADDRESS; v17 goes further — the scene driver pins the practice app to the connect-tested live at-spi socket (the atk-bridge's ~/.cache/at-spi cache survives registry restarts and can still send fresh apps to a dead socket; an explicit AT_SPI_BUS_ADDRESS wins over the cache). If it persists after a pull: re-login, or `busctl --user call org.a11y.Bus /org/a11y/bus org.a11y.Bus GetAddress` to confirm the live registry |
| 6e `fail (element lane: ...; pixel lane: llama-server down)` | the element lane missed AND the VLA pixel lane had no llama-server: start llama-server (section 1) and rerun; the scene then clicks through UI-TARS grounding |
| 6e `scroll ... the list never moved` / `combo ... new keyvals []` / the click toggled nothing | fixed in v18 — the steps now run through localdive's D-Bus element lane (`Action.DoAction` click, scrollbar `Value` scroll, `GrabFocus` entry refocus before the ctrl+a chord — no coordinates anywhere, so the Wayland window-origin problem and the focus-stealing click are gone); `git pull`, `pip install jeepney`, rerun |
| 6e `not-ready (the v18 element lane needs ... pip install jeepney)` | one command: `pip install jeepney` (or `sudo pacman -S python-jeepney`), then rerun verify — on GNOME Wayland the old coordinate lanes are proven broken (the 2026-12-30 run), so without the lane the scene honestly skips |
| 6e `not-ready (the v18 element lane could not read the practice window: This app does not show its controls to the accessibility service. ...)` | fixed in v20 — the v19 pin globbed the runtime dir for an at-spi2 socket and an ORPHAN socket (a dbus-daemon from an earlier launcher generation that survived its launcher: it still ACCEPTS connections, so the connect-test passed, but it is not the bus the launcher answers for) could win the mtime race: the practice app published its tree on the orphan while the lane read the launcher's current bus — two buses, `elements=0`, that exact note (reproduced on a real at-spi stack in the sandbox: same message, then the fix flips it back to a 20-element read on the same box). v20 asks `org.a11y.Bus.GetAddress` — the launcher's OWN answer, the exact call the vendored lane makes — FIRST, connect-tested, with the glob only as a fallback, so app+lane+launcher land on ONE bus by construction. `git pull` and rerun; if it STILL says the same note after the pull, the box itself is wedged — run the one-time cleanup row below |
| the cat does not appear (no window, no traceback) | fixed in v19 — the v18 lane flipped `org.a11y.Status.IsEnabled` on and never restored it; at-spi persists that in `toolkit-accessibility` and Qt then loads its at-spi bridge at startup, where `AtSpiAdaptor::registerApplication` BLOCKS against a dead bus (qtbase source; the same hang cua's driver hit in trycua/cua#4894). v19 records the flip with a marker file, restores it on every exit, and heals a leftover BEFORE Qt reads the state at the cat's next start. After `git pull`: just launch the cat again. If it still hangs (only when you ALSO run a real screen reader): `gsettings set org.gnome.desktop.interface toolkit-accessibility false` is the manual override |
| one-time cleanup for a box the v18-era flips already poisoned (a11y on, no marker, orphan sockets from old launcher generations) | do all three, once: (1) `gsettings set org.gnome.desktop.interface toolkit-accessibility false` (2) `rm -rf ~/.cache/at-spi` (the atk-bridge's bus cache can still name a dead socket) (3) `systemctl --user restart at-spi-dbus-bus.service` — or simply log out and back in. Afterwards the cat starts fast again (no Qt bridge at startup) and 6e pins from GetAddress |
| 5b `XML syntax error ... element <function> closed by </parameter>` | not a context failure — qwen3.5 mis-nests its own XML tool call and Ollama's server-side parser 500s the whole request. v17 makes verify 5b run the agent's own v13 raw-mode retry (no `tools` on the wire, manifest in the system prompt) so the check judges the payload by the raw lane's answer |
| e2e gui/app stages on your real desktop | they always drive a PRIVATE Xvfb now (hermetic); set `DEXIWA_E2E_REAL_DISPLAY=1` only if you deliberately want the real display |
| "[warn] no Xvfb binary" in the e2e stages | `sudo pacman -S xorg-server-xvfb` (tiny) — without it the stages fall back to your real display and the timing checks can flake |

---

## 6. What "done" looks like

`bash verify.sh` ends with `== ALL GREEN ==` and you have personally,
by voice, in one session: typed into gedit (3.1), ctrl+a'd it (3.2),
toggled a checkbox by name and clicked a pixel via the VLA (3.3),
scrolled a list (3.4), had the screen described back to you (3.5),
opened/switched/closed windows with confirmations on the island
(3.6/3.7), and run the open-type-search-click chain (3.8) — the same
capability set jiwa, localdive, openSky and freefall demo, with the
island telling you which lane is live the whole time.
