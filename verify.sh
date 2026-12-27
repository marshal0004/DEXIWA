#!/usr/bin/env bash
# Fresh-clone verifier: runs the whole check chain from a clean state.
#
# On the user's machine this curls the REAL Ollama (qwen3.5:2b) for text AND
# vision, checks the Dexter-1-0.8B worker (the v9 hands), the voice/STT model files, runs the headless unit tests and
# the live E2E suite (real piper + real whisper-base + real GUI).
set -u
cd "$(dirname "$0")"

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
  python3 - <<'PY' 2>/dev/null || true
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
PY
fi
if [ -z "$CLOUD" ]; then
  echo "[info] cloud brain OFF — no API key in env; the cat thinks on the local qwen3.5:2b"
fi

echo "== 1. lint (pyflakes) =="
python3 -m pyflakes dexiwa/ || { echo "LINT FAILED"; exit 1; }

echo "== 2. unit tests (headless, offline) =="
python3 -m pytest tests/ -q || { echo "TESTS FAILED"; exit 1; }

echo "== 2b. Wayland eyes/hands (v6) =="
command -v grim >/dev/null && echo "[ok] grim (compositor screenshots)" \
    || echo "[!!] grim MISSING — on Wayland the cat is BLIND (sudo pacman -S grim)"
if command -v ydotool >/dev/null; then
    if pgrep -x ydotoold >/dev/null 2>&1 \
        || [ -S "/run/ydotool-socket" ] \
        || [ -S "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/.ydotool_socket" ]; then
        echo "[ok] ydotool + daemon (keyboard/mouse into native Wayland apps)"
    else
        echo "[!!] ydotool installed but ydotoold NOT running —"
        echo "     Arch: sudo systemctl enable --now ydotool  (system unit ydotool.service)"
    fi
else
    echo "[!!] ydotool MISSING — typing into native Wayland apps will fail"
    echo "     run: sudo pacman -S ydotool && sudo systemctl enable --now ydotool"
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

echo "== 3. environment self-check =="
python3 -m dexiwa.main --check || echo "(check reported missing tools — look at the lines above)"

BASE="${OLLAMA_HOST:-http://127.0.0.1:11434}"
# OLLAMA_HOST without a scheme (e.g. 127.0.0.1:11434) still needs a URL here
case "$BASE" in http*) ;; *) BASE="http://$BASE" ;; esac

echo "== 4. REAL Ollama, real curl: the brain is there =="
if curl -fsS "$BASE/api/tags" >/dev/null 2>&1; then
    curl -fsS "$BASE/api/tags" | grep -q "qwen3.5:2b" \
        && echo "[ok] qwen3.5:2b is pulled (brain + eyes in one model)" \
        || { [ -n "${CLOUD:-}" ] && echo "[info] qwen3.5:2b NOT pulled — cloud brain is the planner, local is the offline fallback" \
             || echo "[!!] qwen3.5:2b NOT pulled — run: ollama pull qwen3.5:2b"; }
    curl -fsS "$BASE/api/tags" | grep -q "qwen3.5:0.8b" \
        && echo "[ok] qwen3.5:0.8b router is pulled (fast lane)" \
        || echo "[warn] qwen3.5:0.8b NOT pulled — the fast router will escalate (ollama pull qwen3.5:0.8b)"
else
    if [ -n "${CLOUD:-}" ]; then
        echo "[info] Ollama NOT reachable at $BASE — fine in cloud mode (local is only the offline fallback)"
    else
        echo "[!!] Ollama NOT reachable at $BASE (start it: ollama serve)"
    fi
fi

echo "== 5. REAL Ollama, real curl: text chat through qwen3.5:2b =="
reply=$(curl -fsS "$BASE/api/chat" -H 'Content-Type: application/json' -d \
  '{"model":"qwen3.5:2b","messages":[{"role":"user","content":"Reply with exactly one word: meow"}],"stream":false,"think":false}' \\
  2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("message",{}).get("content",""))' 2>/dev/null || true)
if [ -n "$reply" ]; then
    echo "[ok] text chat replied: ${reply:0:60}"
elif [ -n "${CLOUD:-}" ]; then
    echo "[info] local text chat skipped/failed — cloud mode is verified in section 0"
else
    echo "[!!] text chat failed — check 'ollama serve' and the model above"
fi

echo "== 5b. REAL agent payload vs REAL model context (v12.2) =="
# The 2026-12-27 live failure: EVERY llm-lane turn died with HTTP 400
# "the prompt is longer than the context length" while sections 5/6 stayed
# green -- they send toy prompts with NO tools and NO system prompt. This
# check sends the REAL brain payload (system + every tool schema) with the
# configured num_ctx, exactly as agent.py does.
ctx_probe=$(python3 - <<'PY' 2>/dev/null || true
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
                    .get("message", {}).get("content", ""))[:40]
        print(f"ok num_ctx={cfg.num_ctx} tools={len(registry.tools)} "
              f"replied: {reply}")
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
           echo "     raise num_ctx in ~/.local/share/dexiwa/config.json (or slim the tools)" ;;
    *)    echo "[info] Ollama not reachable — payload-vs-context check skipped" ;;
esac

echo "== 6. REAL Ollama, real curl: VISION through the same qwen3.5:2b =="
reply=$(python3 - <<'PY' 2>/dev/null || true
import base64, io, json, subprocess, os, sys
from PIL import Image
buf = io.BytesIO()
Image.new("RGB", (64, 64), (200, 120, 60)).save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
body = json.dumps({"model": "qwen3.5:2b", "stream": False, "think": False,
                   "messages": [{"role": "user", "content": "What color is this square? One word.",
                                  "images": [b64]}]})
base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not base.startswith("http"):
    base = "http://" + base
r = subprocess.run(["curl", "-fsS", base + "/api/chat", "-H",
                   "Content-Type: application/json", "-d", body],
                  capture_output=True, text=True, timeout=180)
print(json.loads(r.stdout)["message"]["content"])
PY
)
if [ -n "$reply" ]; then
    echo "[ok] vision chat replied: ${reply:0:60}"
elif [ -n "${CLOUD:-}" ]; then
    echo "[info] local vision chat skipped/failed — in cloud mode the eyes route to a vision provider (google gemini) or stay local"
else
    echo "[!!] vision chat failed — qwen3.5:2b must be the VLM-capable build"
fi

echo "== 6b. Dexter-1-0.8B worker: the v9 hands =="
if curl -fsS http://127.0.0.1:8765/healthz >/dev/null 2>&1; then
    echo "[ok] Dexter v106 worker alive (ws://127.0.0.1:8765/ws)"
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

echo "== 7. the voice files are on disk =="
VOICE="$HOME/.cache/dexiwa/models/piper/en_US-amy-medium.onnx"
[ -f "$VOICE" ] && echo "[ok] piper voice present: $VOICE" \
    || echo "[..] piper voice will auto-download (63 MB) on first dexiwa run"
STT="$HOME/.cache/dexiwa/models/stt-whisper-base/.complete"
[ -f "$STT" ] && echo "[ok] whisper-base STT model present" \
    || echo "[..] whisper-base (207 MB) will auto-download on first run"

echo "== 8. LIVE end-to-end (real models; downloads on first run) =="
python3 tests/e2e_live.py || { echo "E2E FAILED"; exit 1; }

echo "== ALL GREEN =="
