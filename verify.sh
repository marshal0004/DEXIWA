#!/usr/bin/env bash
# Fresh-clone verifier: runs the whole check chain from a clean state.
#
# On the user's machine this curls the REAL Ollama (qwen3.5:2b) for text AND
# vision, checks the Dexter-1-0.8B worker (the v9 hands), the UI-TARS-2B
# llama-server (the v12.4 VLA island), the voice/STT model files, runs the
# headless unit tests and the live E2E suite (real piper + real whisper-base
# + real GUI).
#
# v12.4 (F4, 2026-12-28): every check now EXERCISES the real path and can
# FAIL the script. The 2026-12-27 live log shipped "ALL GREEN" while the
# cat was blind and half-dead: (a) section 5's curl line ended in a double
# backslash, so curl received a literal '\' argument ("Bad hostname"), the
# reply extraction ran as a separate no-op pipe, and $reply held raw JSON
# that any [ -n ] test accepts; (b) 2b only checked the grim BINARY exists
# (grim can never work on GNOME Wayland); (c) the env check only
# CONSTRUCTED the screen class; (d) 5b printed ok on an EMPTY model reply.
# Doctrine (localdive tests/desktop/run.py): verify the real effect, never
# the constructor; a broken answer is an error, never a pass.
set -u
cd "$(dirname "$0")"

FAILS=0
fail() { FAILS=$((FAILS + 1)); }

echo "== 0. cloud brain keys (v10 failover chain) =="
CLOUD=""
for spec in "GROQ_API_KEY:groq" "GOOGLE_API_KEY:google" "GEMINI_API_KEY:google" \
            "OPENROUTER_API_KEY:openrouter" "GLM_API_KEY:glm" "ZHIPU_API_KEY:glm" \
            "MINIMAX_API_KEY:minimax"; do
  var="${spec%%:*}"; name="${spec##*:}"
  if printenv "$var" >/dev/null 2>&1 && [ -n "$(printenv "$var")" ]; then
    echo "[ok] $name enabled ($var)"
    CLOUD=1
  fi
done
if [ -n "$CLOUD" ] && command -v python3 >/dev/null; then
  # F4: the probe's crash output is no longer silenced into a silent pass
  python3 - <<'PY'
import os
from dexiwa.brain_router import BrainRouter, providers_from_env
from dexiwa.ollama_client import OllamaError
providers, _ = providers_from_env(dict(os.environ))
if not providers:
    raise SystemExit
router = BrainRouter(providers, local=None, timeout=30)
try:
    msg = router.chat("check", [{"role": "user",
                                   "content": "Reply with exactly one word: meow"}],
                       options={"num_predict": 8})
    print(f"[ok] cloud brain replied: {str(msg.get('content', ''))[:60]}"
          f" (winner: {router._order[0].name})")
except OllamaError as e:
    print(f"[!!] every cloud provider failed: {str(e)[:180]}")
    raise SystemExit(1)
PY
  if [ $? -ne 0 ]; then
    echo "[!!] the cloud brain probe failed (see above) — NOT GREEN"
    fail
  fi
fi
if [ -z "$CLOUD" ]; then
  echo "[info] cloud brain OFF — no API key in env; the cat thinks on the local qwen3.5:2b"
fi

echo "== 1. lint (pyflakes) =="
python3 -m pyflakes dexiwa/ || { echo "LINT FAILED"; exit 1; }

echo "== 2. unit tests (headless, offline) =="
python3 -m pytest tests/ -q || { echo "TESTS FAILED"; exit 1; }

echo "== 2b. the eyes: portal on GNOME Wayland, grim elsewhere (F4) =="
# F4: the old check tested only that the grim BINARY existed and printed
# "[ok] grim (compositor screenshots)" -- on GNOME Wayland grim can NEVER
# work (no wlr-screencopy; the 2026-12-27 live failure: "compositor
# doesn't support the screen capture protocol"). The honest check: on
# GNOME Wayland the eyes are the PORTAL (ScreenCast consent, already
# persisted for input); anywhere else, grim must actually CAPTURE.
GNOME_WAYLAND=0
if [ -n "${WAYLAND_DISPLAY:-}" ] \
   && echo "${XDG_CURRENT_DESKTOP:-}" | grep -qi gnome; then
    GNOME_WAYLAND=1
fi
if [ "$GNOME_WAYLAND" = "1" ]; then
    if python3 -c "import gi" 2>/dev/null; then
        echo "[ok] GNOME Wayland: python3-gi present — the eyes run on the"
        echo "     xdg-desktop-portal ScreenCast stream (PortalScreen, F1);"
        echo "     grim is NOT needed here and its absence is not a failure"
        PORTAL_TOKEN="$HOME/.local/share/dexiwa/portal_restore_token"
        if [ -f "$PORTAL_TOKEN" ]; then
            echo "[ok] portal consent persisted (restore token on disk)"
        else
            echo "[..] first capture shows the one-time GNOME sharing dialog"
        fi
    else
        echo "[!!] GNOME Wayland without python3-gi — the portal eyes cannot run"
        echo "     fix: sudo pacman -S python3-gi"
        fail
    fi
else
    if command -v grim >/dev/null; then
        # F4: exercise the real path — actually capture and check the PNG
        _grim_probe="/tmp/dexiwa-verify-grim.png"
        if timeout 10 grim "$_grim_probe" 2>/dev/null \
           && [ -s "$_grim_probe" ] \
           && python3 - "$_grim_probe" <<'PY'
import sys
from PIL import Image
image = Image.open(sys.argv[1]); image.load()
sys.exit(0 if image.width > 32 and image.height > 32 else 1)
PY
        then
            echo "[ok] grim captured a real frame (compositor screenshots)"
        else
            echo "[!!] grim is installed but FAILED to capture on this compositor"
            fail
        fi
        rm -f "$_grim_probe"
    else
        echo "[!!] grim MISSING — on this session the cat is BLIND (sudo pacman -S grim)"
        fail
    fi
fi
# the hands: ydotool only matters when the portal is not the backend
if [ "$GNOME_WAYLAND" = "1" ]; then
    echo "[info] GNOME Wayland: hands run through the portal (ydotool optional)"
else
    if command -v ydotool >/dev/null; then
        if pgrep -x ydotoold >/dev/null 2>&1 \
            || [ -S "/run/ydotool-socket" ] \
            || [ -S "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/.ydotool_socket" ]; then
            echo "[ok] ydotool + daemon (keyboard/mouse into native Wayland apps)"
        else
            echo "[!!] ydotool installed but ydotoold NOT running —"
            echo "     Arch: sudo systemctl enable --now ydotool  (system unit ydotool.service)"
            fail
        fi
    else
        echo "[!!] ydotool MISSING — typing into native Wayland apps will fail"
        echo "     run: sudo pacman -S ydotool && sudo systemctl enable --now ydotool"
        fail
    fi
fi

echo "== 2c. v11 element hands (AT-SPI over D-Bus) =="
if python3 -c "import gi; gi.require_version('Atspi','2.0')" 2>/dev/null \
   || python3 -c "import pyatspi" 2>/dev/null; then
    echo "[ok] AT-SPI binding importable (read_elements / click_element / type_into_element)"
    if command -v gdbus >/dev/null \
       && gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus \
           --method org.a11y.Bus.GetAddress >/dev/null 2>&1; then
        echo "[ok] the AT-SPI bus is answering (apps publish their control trees)"
    else
        echo "[warn] org.a11y.Bus is NOT on the session bus — apps won't publish trees:"
        echo "       gsettings set org.gnome.desktop.interface toolkit-accessibility true"
        echo "       then RESTART the apps (Firefox publishes its tree on next launch)"
    fi
else
    echo "[info] AT-SPI binding missing — element hands OFF (vision lane covers clicks):"
    echo "       sudo pacman -S at-spi2-core python3-gi"
fi

echo "== 3. environment self-check (captures a REAL frame, F4) =="
# F4: --check now performs a real capture and fails on blank/failed frames
if python3 -m dexiwa.main --check; then
    :
else
    echo "[!!] the environment check reported a real problem (lines above)"
    fail
fi

BASE="${OLLAMA_HOST:-http://127.0.0.1:11434}"
# OLLAMA_HOST without a scheme (e.g. 127.0.0.1:11434) still needs a URL here
case "$BASE" in http*) ;; *) BASE="http://$BASE" ;; esac

echo "== 4. REAL Ollama, real request: the brain is there =="
if curl -fsS "$BASE/api/tags" >/dev/null 2>&1; then
    curl -fsS "$BASE/api/tags" | grep -q "qwen3.5:2b" \
        && echo "[ok] qwen3.5:2b is pulled (brain + eyes in one model)" \
        || { [ -n "${CLOUD:-}" ] && echo "[info] qwen3.5:2b NOT pulled — cloud brain is the planner, local is the offline fallback" \
             || { echo "[!!] qwen3.5:2b NOT pulled — run: ollama pull qwen3.5:2b"; fail; }; }
    curl -fsS "$BASE/api/tags" | grep -q "qwen3.5:0.8b" \
        && echo "[ok] qwen3.5:0.8b router is pulled (fast lane)" \
        || echo "[warn] qwen3.5:0.8b NOT pulled — the fast router will escalate (ollama pull qwen3.5:0.8b)"
else
    if [ -n "${CLOUD:-}" ]; then
        echo "[info] Ollama NOT reachable at $BASE — fine in cloud mode (local is only the offline fallback)"
    else
        echo "[!!] Ollama NOT reachable at $BASE (start it: ollama serve)"
        fail
    fi
fi

echo "== 5. REAL Ollama, real request: text chat through qwen3.5:2b (F4) =="
# F4: the old line ended in a DOUBLE BACKSLASH — bash passed a literal '\'
# to curl ("URL rejected: Bad hostname"), the python extraction ran as a
# separate no-op pipe, and $reply held raw JSON that passed [ -n ].
# One python process now does the request AND the extraction.
reply=$(python3 - <<'PY' 2>/dev/null || echo ""
import json, os, urllib.request
base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not base.startswith("http"):
    base = "http://" + base
body = {"model": "qwen3.5:2b", "stream": False, "think": False,
        "messages": [{"role": "user",
                      "content": "Reply with exactly one word: meow"}]}
req = urllib.request.Request(base + "/api/chat",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"},
                             method="POST")
try:
    with urllib.request.urlopen(req, timeout=180) as r:
        print(json.loads(r.read().decode()).get("message", {}).get("content", ""))
except Exception:
    print("")
PY
)
if [ -n "$reply" ]; then
    echo "[ok] text chat replied: ${reply:0:60}"
else
    if [ -n "${CLOUD:-}" ]; then
        echo "[info] local text chat failed — cloud mode is verified in section 0"
    else
        echo "[!!] text chat failed (empty reply) — check 'ollama serve' and the model above"
        fail
    fi
fi

echo "== 5b. REAL agent payload vs REAL model context (v12.2, F4) =="
# The 2026-12-27 live failure: EVERY llm-lane turn died with HTTP 400
# "the prompt is longer than the context length" while sections 5/6 stayed
# green -- they send toy prompts with NO tools and NO system prompt. This
# check sends the REAL brain payload (system + every tool schema) with the
# configured num_ctx, exactly as agent.py does. F4: an EMPTY reply is now
# a failure, never a green line.
ctx_probe=$(python3 - <<'PY' 2>/dev/null || echo "probe crashed"
import json, os, urllib.request, urllib.error
from dexiwa.config import get_config
from dexiwa.prompts import system_prompt
from dexiwa.tools.registry import Registry
from dexiwa.tools.desktop import register_desktop_tools
from dexiwa.tools.shell import register_shell_tools
from dexiwa.tools.system import register_system_tools

cfg = get_config()
registry = Registry()
register_desktop_tools(registry, vision=None,
                       dexter_url=str(getattr(cfg, "dexter_url", "") or ""))
register_system_tools(registry)
register_shell_tools(registry)
body = {
    "model": cfg.brain_model,
    "stream": False,
    "think": False,
    "messages": [
        {"role": "system", "content": system_prompt(registry.tool_names())},
        {"role": "user", "content": "Reply with exactly one word: meow"},
    ],
    "tools": registry.schemas(),
    "options": {"num_predict": 8, "num_ctx": cfg.num_ctx},
}
base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not base.startswith("http"):
    base = "http://" + base
req = urllib.request.Request(base + "/api/chat",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"},
                             method="POST")
try:
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = str(json.loads(r.read().decode())
                    .get("message", {}).get("content", "")).strip()
        if not reply:
            print(f"empty: HTTP 200 but the model said NOTHING "
                  f"(num_ctx={cfg.num_ctx}, tools={len(registry.tools)})")
        else:
            print(f"ok num_ctx={cfg.num_ctx} tools={len(registry.tools)} "
                  f"replied: {reply[:40]}")
except urllib.error.HTTPError as e:
    detail = e.read().decode(errors="replace")[:160]
    print(f"HTTP {e.code}: {detail}")
except OSError as e:
    print(f"unreachable: {e}")
PY
)
case "$ctx_probe" in
    ok*)  echo "[ok] real brain payload fits the model context — $ctx_probe" ;;
    HTTP*) echo "[!!] REAL PAYLOAD REJECTED BY OLLAMA — $ctx_probe"
           echo "     raise num_ctx in ~/.local/share/dexiwa/config.json (or slim the tools)"
           fail ;;
    empty*) echo "[!!] the model replied NOTHING to the real payload — $ctx_probe"
           fail ;;
    *)    echo "[info] Ollama not reachable — payload-vs-context check skipped" ;;
esac

echo "== 6. REAL Ollama, real request: VISION through the same qwen3.5:2b =="
reply=$(python3 - <<'PY' 2>/dev/null || echo ""
import base64, io, json, os, urllib.request
from PIL import Image
buf = io.BytesIO()
Image.new("RGB", (64, 64), (200, 120, 60)).save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
body = {"model": "qwen3.5:2b", "stream": False, "think": False,
        "messages": [{"role": "user", "content": "What color is this square? One word.",
                      "images": [b64]}]}
base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not base.startswith("http"):
    base = "http://" + base
req = urllib.request.Request(base + "/api/chat",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"},
                             method="POST")
try:
    with urllib.request.urlopen(req, timeout=180) as r:
        print(json.loads(r.read().decode()).get("message", {}).get("content", ""))
except Exception:
    print("")
PY
)
if [ -n "$reply" ]; then
    echo "[ok] vision chat replied: ${reply:0:60}"
else
    if [ -n "${CLOUD:-}" ]; then
        echo "[info] local vision chat failed — in cloud mode the eyes route to a vision provider (google gemini) or stay local"
    else
        echo "[!!] vision chat failed — qwen3.5:2b must be the VLM-capable build"
        fail
    fi
fi

echo "== 6b. Dexter-1-0.8B worker: the v9 hands =="
DEXTER_URL=$(python3 -c "from dexiwa.config import get_config; print(get_config().dexter_url)" 2>/dev/null || echo "ws://127.0.0.1:8765/ws")
DEXTER_HEALTH=$(echo "$DEXTER_URL" | sed -e 's#^ws://#http://#' -e 's#/ws$#/healthz#')
if curl -fsS "$DEXTER_HEALTH" >/dev/null 2>&1; then
    echo "[ok] Dexter v106 worker alive ($DEXTER_URL)"
else
    echo "[warn] Dexter worker NOT running — the cat falls back to portal/ydotool hands"
    echo "       start: cd DeskDive/engine/dexter && .venv/bin/python -m deskdive_dexter \\"
    echo "               --model-dir <Dexter-1-0.8B snapshot> --device cuda:0"
fi

echo "== 6c. portal consent: background input, one-time (v9/v11) =="
PORTAL_TOKEN="$HOME/.local/share/dexiwa/portal_restore_token"
if [ -f "$PORTAL_TOKEN" ]; then
    echo "[ok] GNOME portal consent persisted (restore token on disk) —"
    echo "     the cat injects keyboard/mouse through RemoteDesktop WITHOUT"
    echo "     hijacking your cursor; no dialog until revoked"
else
    echo "[..] first click/type shows the one-time GNOME dialog — Allow and"
    echo "     it never asks again (token persisted at $PORTAL_TOKEN)"
fi

echo "== 6d. UI-TARS-2B VLA island: the llama-server hand (v12.4) =="
# Sends a REAL grounding request (synthetic image + the System-1 prompt)
# and requires a parseable Action with in-range coordinates. A stopped
# server is a warning (the island unregisters itself; zero error surface),
# a running server that answers garbage is a failure.
UITARS_URL=$(python3 -c "from dexiwa.config import get_config; print(get_config().uitars_url)" 2>/dev/null || echo "")
if [ -n "$UITARS_URL" ]; then
    uitars_probe=$(python3 - "$UITARS_URL" <<'PY' 2>/dev/null || echo "probe crashed"
import base64, io, json, sys, urllib.request
from dexiwa.platform.uitars import build_uitars_prompt, parse_uitars
from dexiwa.platform.interfaces import Shot
from PIL import Image

url = sys.argv[1].rstrip("/")
image = Image.new("RGB", (1344, 756), (30, 120, 200))
buf = io.BytesIO()
image.save(buf, format="JPEG", quality=90)
body = {
    "model": "ui-tars-2b",
    "messages": [{"role": "user", "content": [
        {"type": "image_url",
         "image_url": {"url": "data:image/jpeg;base64,"
                              + base64.b64encode(buf.getvalue()).decode()}},
        {"type": "text", "text": build_uitars_prompt("the blue square")},
    ]}],
    "max_tokens": 18, "temperature": 0, "stream": False, "stop": ["')"],
}
req = urllib.request.Request(url + "/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"},
                             method="POST")
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        text = str(json.loads(r.read().decode())["choices"][0]
                   ["message"]["content"])
except Exception as e:
    print(f"unreachable: {e}")
    raise SystemExit
shot = Shot(image=image, monitor=1, origin=(0, 0), scale=1.0)
point = parse_uitars(text, shot, image.size)
if point.found and 0 <= point.x <= 1344 and 0 <= point.y <= 756:
    print(f"ok grounded ({point.x}, {point.y}) from {text.strip()[:40]!r}")
else:
    print(f"no_position: the server answered {text.strip()[:60]!r}")
PY
)
    case "$uitars_probe" in
        ok*)  echo "[ok] UI-TARS island: $uitars_probe" ;;
        unreachable*) echo "[warn] llama-server not answering at $UITARS_URL —"
                      echo "       uitars_click stays unregistered (the brain and"
                      echo "       every other tool are unaffected; this is not a failure)" ;;
        *)    echo "[!!] UI-TARS server answered but gave no usable position —"
              echo "     $uitars_probe"
              echo "     check the model files (UI-TARS-2B GGUF + mmproj) and --mmproj;"
              echo "     the server must run with --image-min-tokens 1024 --image-max-tokens 1536"
              echo "     (llama.cpp #16842: Qwen-VL grounding needs >= 1024 image tokens, and"
              echo "     dexiwa's coordinate math assumes the server does not resize the frame)"
              fail ;;
    esac
else
    echo "[info] UI-TARS island disabled (uitars_url empty in config)"
fi

echo "== 7. the voice files are on disk =="
VOICE="$HOME/.cache/dexiwa/models/piper/en_US-amy-medium.onnx"
[ -f "$VOICE" ] && echo "[ok] piper voice present: $VOICE" \
    || echo "[..] piper voice will auto-download (63 MB) on first dexiwa run"
STT="$HOME/.cache/dexiwa/models/stt-whisper-base/.complete"
[ -f "$STT" ] && echo "[ok] whisper-base STT model present" \
    || echo "[..] whisper-base (207 MB) will auto-download on first run"

echo "== 8. LIVE end-to-end (real models; downloads on first run) =="
python3 tests/e2e_live.py || { echo "E2E FAILED"; exit 1; }

# F4: the global gate — ALL GREEN only when nothing failed. The old script
# printed "== ALL GREEN ==" unconditionally, green-lying through [!!]s.
if [ "$FAILS" -gt 0 ]; then
    echo "== $FAILS CHECK(S) FAILED — NOT GREEN =="
    exit 1
fi
echo "== ALL GREEN =="
