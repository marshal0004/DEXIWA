# SETUP — getting DEXIWA running on your Arch box

## 1. System packages (pacman)

```bash
sudo pacman -S --needed portaudio python-pyqt6 ffmpeg xorg-server xorg-xinit
# XWayland is part of the normal desktop install (xorg-xwayland);
# DEXIWA runs its windows on it, exactly like the Electron reference apps
```

## 2. Python packages (in the venv/pyenv you run dexiwa from)

```bash
pip install sherpa-onnx sounddevice numpy python-xlib pynput mss pillow \
            piper-tts pytest pyflakes jeepney   # jeepney: the v18 D-Bus element
                                          # lane (6e click/scroll/combo)
```

## 3. The brain — cloud (v10, 0 GB) or local (v9)

### 3a. Cloud brain with failover — 0 GB disk, recommended on this box

Get one or more FREE API keys and put them in **`keys.env`** (the file is
gitignored — your keys never enter the repo/git history). Two supported
locations, first found wins: `./keys.env` next to where you run dexiwa, or
`~/.config/dexiwa/keys.env`. You can also plain `export` them — an exported
env var always beats the file.

```bash
cp keys.env.example keys.env     # then edit: paste YOUR keys after each =
python3 -m dexiwa.main --check   # the cloud section must say [ok]
```

The startup line then shows the chain, e.g.
`brain keys loaded from ./keys.env ... cloud=on (groq, google, cloudflare, minimax)`.

| Provider | Key env(s) | Where to get it | Default model | Free tier |
| --- | --- | --- | --- | --- |
| Groq | `GROQ_API_KEY` | console.groq.com → API Keys | `openai/gpt-oss-20b` | 10 RPM / 100 RPD / 8K TPM / 200K TPD |
| Google AI Studio | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | aistudio.google.com → Get API key | `gemini-2.0-flash` (SEES images — the eyes) | per-project quotas (~15 RPM flash) |
| Cloudflare Workers AI | `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | dash.cloudflare.com → Compute & AI → Workers AI → Use REST API → Create API Token (also copy the 32-char Account ID on that page) | `@cf/openai/gpt-oss-20b` (native tool calls, verified live 2026-12-28) | 10,000 Neurons/day, hard stop |
| OpenRouter | `OPENROUTER_API_KEY` | openrouter.ai/keys | `deepseek/deepseek-chat-v3-0324:free` | 20 RPM / 50 req/day |
| GLM | `GLM_API_KEY` or `ZHIPU_API_KEY` | open.bigmodel.cn | `glm-4-flash` | free flash tier |
| MiniMax | `MINIMAX_API_KEY` | platform.minimaxi.chat | `MiniMax-M4` | PREPAID — needs balance, else HTTP 402 (skipped by failover) |
| any OpenAI-compatible | `DEXIWA_CLOUD_URL` + `_KEY` + `_MODEL` | yours | yours | yours |

**The free-tier guard (v13, "dont cross limit at any how"):** the router
counts requests and tokens per provider — Groq 8 RPM / 90 RPD / 6K TPM /
150K TPD caps (20-25% under your plan limits), Cloudflare's EXACT
`usage.neurons` per reply with a 9,000/day stop, OpenRouter 15 RPM / 45 RPD
— and skips a provider for exactly as long as its window needs to reopen
(the next provider answers; the print says `free-tier window full`).
Daily counters persist in `~/.local/share/dexiwa/brain_budget.json`, so a
restart never resets the day. Failover is sticky: the provider that last
answered is tried first; a provider that errors/429s/answers-empty is
cooled down 60 s and the next one answers; the local Ollama stays the
OFFLINE last resort. In cloud mode you can reclaim the local brain disk:

```bash
ollama rm qwen3.5:2b   # optional: -3 GB; keep it if you want offline fallback
```

Model ids are env-overridable (`GROQ_MODEL`, `GOOGLE_MODEL`,
`CLOUDFLARE_MODEL`, ... plus `*_VISION_MODEL` for image-capable variants);
provider priority via the `brain_providers` field in
`~/.local/share/dexiwa/config.json` (e.g. `"groq,google,local"`).
Keys are env/keys.env-only — never written to any committed file.

**Security:** keys you paste in chat or share anywhere are burned — rotate
them at the provider console when in doubt. `keys.env` is gitignored; if
you ever `git add -f keys.env`, rotate every key in it immediately.

### 3b. Local-only brain (the v9 default; works offline)

```bash
ollama pull qwen3.5:2b    # chat + VLM in one set of weights (required)
ollama pull qwen3.5:0.8b   # tiny fast router (recommended; keeps replies snappy)
ollama serve               # or enable the systemd service
```

## 4. First run — what downloads, what you should SEE

### 4a. The element hands (v13, optional but recommended — 0 GB)

Two install routes — pick the one matching the python that runs dexiwa:

```bash
# A) dexiwa runs under pyenv/venv (your case: pyenv 3.11.9):
sudo pacman -S --needed gobject-introspection glib2-devel   # build deps, once
pip install PyGObject                                        # gi for THIS python

# B) dexiwa runs with the system python (/usr/bin/python3):
sudo pacman -S at-spi2-core python-gobject

gsettings set org.gnome.desktop.interface toolkit-accessibility true
```

then RESTART the apps you want the cat to control (Firefox publishes its
accessibility tree on next launch). The brain can then click/type controls
BY NAME (`read_elements` → `click_element('Search')`) with the exact
rectangles the OS reports — no coordinate guessing, no model.

Why the separate route: `gi` is a compiled C extension — the system
`python-gobject` only works for the system python. Under pyenv it is
invisible no matter what pacman installs. Since v13 the element tools are
registered ONLY when the binding imports in the running python (the island
law: a dead tool never enters the brain's schema); without it, clicks go
to `uitars_click` (the vision hand) and nothing else changes.

### 4b. The ears — tuning the accuracy (v11 defaults are the fix)

| knob (config.json) | default | what it fixes |
| --- | --- | --- |
| `stt_vad_threshold` | 0.42 | 0.5 clipped quiet onsets → first word hallucinated |
| `stt_min_silence` | 0.3 | 0.1 cut words mid-syllable |
| `stt_min_speech` | 0.1 | 0.06 opened sentences on keyboard clicks |
| `stt_pad_silence` | 0.2 | clipped onsets hallucinate; silence pads the decode |
| `stt_hallucination_guard` | true | drops "Thank you." phantoms on noise blips |
| `stt_language` | "en" | set "hi" for Hindi, "auto" for mixed speech |

Louder room / mic picks up fans: raise `stt_vad_threshold` to 0.5–0.6.
Still missing words at low volume: lower to 0.35. If the cat answers its
own voice, that is what `echo_guard: true` (default) now catches.

```bash
python -m dexiwa.main
```

One-time downloads (~270 MB total, progress is printed):

| Model | Size | Where |
| --- | --- | --- |
| whisper-base int8 (STT — opensky's verified default) | 207 MB | ~/.cache/dexiwa/models |
| silero VAD (speech detection) | 0.6 MB | ~/.cache/dexiwa/models |
| piper voice en_US-amy-medium (TTS) | 63 MB | ~/.cache/dexiwa/models/piper |

A healthy v5 launch looks like this, in order:

1. the cat **enters through the portal** (launch-entrance clip, ~2 s),
2. says **"hi boss!"** — speech bubble AND real audio (piper),
3. the **status island sits at the TOP-CENTER** of your screen (opensky's bar anchor),
4. ~25-40 s later the cat starts living: coffee, reading, phone, glasses, sitting, sleeping (ambient behaviors),
5. every few minutes it **walks across the screen** (strolls) and back,
6. talk to it — the island shows your words LIVE while you speak (whisper partials) and the cat answers out loud,
7. type in the same terminal as a fallback (`you> `) — the mic and the keyboard both work.

## 5. Verify everything (the curl + E2E chain)

```bash
bash verify.sh
```

Runs, in order: pyflakes, the 316 headless unit tests, the environment
self-check, REAL curl checks against your Ollama (tags, text chat, VISION
chat with a generated image — all through qwen3.5:2b), the voice/STT model
files, and the live E2E suite (`tests/e2e_live.py`: real piper synthesis,
real whisper-base transcription, real GUI under Xvfb with the entrance /
island / stroll / ambient checks, the full agent loop, and the whole app
wired end-to-end). Ends with `== ALL GREEN ==` when everything passes.

## 6. Known-benign lines

| Line | Meaning |
| --- | --- |
| `[info] no system tray on this desktop` | GNOME/waybar without an SNI applet — quit from the cat's right-click menu instead. |
| sherpa-onnx `Warning: the decode stopped at the token limit` | whisper's short-chunk partial cap while you are STILL mid-sentence; the full sentence decodes complete (verified by the E2E). |
| `[mic] device trouble …` then back | the mic was unplugged/re-plugged; the listener re-opens itself. |

For anything else: `TROUBLESHOOTING.md`.
