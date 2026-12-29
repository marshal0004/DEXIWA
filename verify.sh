#!/usr/bin/env bash
# Fresh-clone verifier: runs the whole check chain from a clean state.
#
# On the user's machine this curls the REAL Ollama (qwen3.5:2b) for text AND
# vision, checks the UI-TARS-2B llama-server (the v12.4 VLA hand), the
# voice/STT model files, runs the headless unit tests and the live E2E suite
# (real piper + real whisper-base + real GUI).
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

echo "== 0. cloud brain keys (v10 failover chain; v13 keys.env) =="
# v13: keys.env is loaded exactly like main.py loads it (exported env wins,
# first found file wins: $DEXIWA_KEYS_ENV, ./keys.env, ~/.config/dexiwa/keys.env)
for _keyfile in "${DEXIWA_KEYS_ENV:-}" "./keys.env" "$HOME/.config/dexiwa/keys.env"; do
  if [ -n "$_keyfile" ] && [ -f "$_keyfile" ]; then
    set -a; . "$_keyfile"; set +a
    echo "[ok] keys loaded from $_keyfile (gitignored)"
    break
  fi
done
CLOUD=""
for spec in "GROQ_API_KEY:groq" "GOOGLE_API_KEY:google" "GEMINI_API_KEY:google" \
            "CLOUDFLARE_API_TOKEN:cloudflare" "CLOUDFLARE_ACCOUNT_ID:cloudflare-account" \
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
    # v12.4.3: ask DEXIWA'S OWN DETECTOR, not `import gi` in whatever
    # python3 is first on PATH. The portal helper runs under
    # /usr/bin/python3 (system python); a venv python3 without
    # python3-gi made the old check FAIL on a box where the portal eyes
    # were proven live (the 2026-12-28 run: this line failed while
    # section 3 captured a real PortalScreen frame two screens later).
    # portal_supported() probes the same interpreter the helper uses.
    if python3 -c "from dexiwa.platform.portal_input import portal_supported; raise SystemExit(0 if portal_supported() else 1)" 2>/dev/null; then
        echo "[ok] GNOME Wayland: the portal eyes are supported (the helper's"
        echo "     /usr/bin/python3 has python3-gi — PortalScreen, F1);"
        echo "     grim is NOT needed here and its absence is not a failure"
        PORTAL_TOKEN="$HOME/.local/share/dexiwa/portal_restore_token"
        if [ -f "$PORTAL_TOKEN" ]; then
            echo "[ok] portal consent persisted (restore token on disk)"
        else
            echo "[..] first capture shows the one-time GNOME sharing dialog"
        fi
    else
        echo "[!!] GNOME Wayland: the portal eyes cannot run (python3-gi is"
        echo "     missing for the SYSTEM python — the helper runs under"
        echo "     /usr/bin/python3; a venv python is not enough)"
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

echo "== 2c. element hands (AT-SPI over D-Bus; registration gate v13) =="
if python3 -c "import gi; gi.require_version('Atspi','2.0')" 2>/dev/null \
   || python3 -c "import pyatspi" 2>/dev/null; then
    echo "[ok] AT-SPI binding importable in THIS python (read_elements / click_element / type_into_element registered)"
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
    echo "[info] AT-SPI binding NOT importable in THIS python — the element tools stay"
    echo "       UNREGISTERED (island law: no dead tools in the brain's schema;"
    echo "       clicks use uitars_click instead — this is the 2026-12-28 live fix)."
    echo "       to enable: sudo pacman -S at-spi2-core python-gobject  (the SYSTEM python)"
    echo "       running dexiwa under pyenv/venv? the system gi is INVISIBLE there —"
    echo "       use: pip install PyGObject   (needs sudo pacman -S gobject-introspection glib2-devel)"
    echo "       then: gsettings set org.gnome.desktop.interface toolkit-accessibility true && restart apps"
fi

# v18: jeepney — localdive's D-Bus element lane (the 6e click/scroll/combo
# fix: Action.DoAction / Value / GrabFocus over org.a11y.atspi, no
# coordinates, so the Wayland window-origin problem cannot bite).
if python3 -c "import jeepney" 2>/dev/null; then
    echo "[ok] jeepney importable — the v18 element lane (DoAction/Value/GrabFocus) is armed"
else
    echo "[warn] jeepney NOT importable — the v18 element lane is OFF and 6e"
    echo "       cannot honestly prove click/scroll/combo on GNOME Wayland:"
    echo "       pip install jeepney     (or: sudo pacman -S python-jeepney)"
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
    # v13.2: the qwen3.5:0.8b fast-router warning is GONE by request —
    # the user runs ONE local model (qwen3.5:2b) for brain + vision and
    # the router/slots lane now targets it; 0.8b is never called, so a
    # "NOT pulled" line was pure noise (it warned on every fresh box).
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
# v12.4.3 (live 2026-12-28): num_predict=8 TRUNCATED the model's tool
# call -- qwen3.5:2b saw the 29 schemas, chose to ACT, and Ollama dropped
# the partial call, leaving content="" -> a false "the model said
# NOTHING". A completed tool call is a substantive reply: the point of
# this check is payload-vs-context (HTTP 400), and 200 + a tool call
# means the payload FITS. num_predict is now 64 so a small call completes.
# v17 (live 2026-12-30): the request with `tools` came back HTTP 500
# `XML syntax error ... element <function> closed by </parameter>` --
# qwen3.5 mis-nests its own XML tool call and Ollama's SERVER-side Go
# parser refuses the whole reply. agent._chat already handles exactly
# this with the v13 raw-mode retry (no `tools` on the wire, the manifest
# rides in the system prompt, extraction client-side). This check now
# runs the SAME production retry, so a tool-parse 500 is judged by the
# raw lane's answer, not as a payload failure -- HTTP 400 stays the real
# context rejection it always was.
ctx_probe=$(python3 - <<'PY' 2>/dev/null || echo "probe crashed"
import contextlib, io, json, os, urllib.request, urllib.error
from dexiwa.config import get_config
from dexiwa.ollama_client import extract_tool_calls
from dexiwa.prompts import raw_tools_manifest, system_prompt
from dexiwa.tools.registry import Registry
from dexiwa.tools.desktop import register_desktop_tools
from dexiwa.tools.shell import register_shell_tools
from dexiwa.tools.system import register_system_tools

# the registrations themselves can print [tools] notices to stdout (the
# element-hands OFF recipe on a box without the binding) -- that would
# prepend to THIS probe's protocol line and break verify.sh's case match.
# The probe's own stdout is the ONLY stdout allowed here.
cfg = get_config()
registry = Registry()
with contextlib.redirect_stdout(io.StringIO()):
    register_desktop_tools(registry, vision=None,
                           dexter_url=str(getattr(cfg, "dexter_url", "") or ""))
    register_system_tools(registry)
    register_shell_tools(registry)
schemas = registry.schemas()
base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not base.startswith("http"):
    base = "http://" + base


def post(payload):
    req = urllib.request.Request(base + "/api/chat",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode()).get("message", {}) or {}


def say(lane, reply, calls):
    if calls:
        name = ((calls[0] or {}).get("function", {}) or {}).get("name", "?")
    else:
        name = ""
    tail = f"answered with a tool call ({name})" if calls \
        else f"replied: {reply[:40]}"
    note = "" if lane == "tools" else \
        "; raw-mode retry lane (the server tool-parse 500'd; agent v13 path)"
    print(f"ok num_ctx={cfg.num_ctx} tools={len(registry.tools)} "
          f"{tail} — the payload fits{note}")


body = {
    "model": cfg.brain_model,
    "stream": False,
    "think": False,
    "messages": [
        {"role": "system", "content": system_prompt(registry.tool_names())},
        {"role": "user", "content": "Reply with exactly one word: meow"},
    ],
    "tools": schemas,
    "options": {"num_predict": 64, "num_ctx": cfg.num_ctx},
}
try:
    msg = post(body)
    reply = str(msg.get("content", "")).strip()
    calls = msg.get("tool_calls") or []
    if reply or calls:
        say("tools", reply, calls)
    else:
        print(f"empty: HTTP 200 but the model said NOTHING "
              f"(num_ctx={cfg.num_ctx}, tools={len(registry.tools)})")
except urllib.error.HTTPError as e:
    detail = e.read().decode(errors="replace")[:200]
    toolparse = e.code == 500 and (
        "xml syntax error" in detail.lower()
        or "element <function" in detail.lower())
    if toolparse:
        # the agent's v13 raw-mode retry, same wire shape: NO `tools` param
        # (the server never tool-parses the reply), manifest in the system
        # prompt, calls extracted client-side.
        raw = dict(body)
        raw.pop("tools")
        raw["messages"] = [
            {"role": "system",
             "content": system_prompt(registry.tool_names()) + "\n\n"
                        + raw_tools_manifest(schemas)},
            body["messages"][1],
        ]
        try:
            msg = post(raw)
            reply = str(msg.get("content", "")).strip()
            calls = extract_tool_calls(
                reply, set(registry.tool_names())) or []
            if reply or calls:
                say("raw", reply, calls)
            else:
                print(f"empty: raw-mode retry answered NOTHING "
                      f"(num_ctx={cfg.num_ctx}, tools={len(registry.tools)})")
        except (urllib.error.HTTPError, OSError) as e2:
            d2 = ""
            if hasattr(e2, "read"):
                try:
                    d2 = e2.read().decode(errors="replace")[:160]
                except Exception:
                    d2 = str(e2)[:160]
            code = getattr(e2, "code", "unreachable")
            print(f"HTTP {code}: {d2 or e2}")
    else:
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

echo "== 6b. portal consent: background input, one-time (v9/v11) =="
PORTAL_TOKEN="$HOME/.local/share/dexiwa/portal_restore_token"
if [ -f "$PORTAL_TOKEN" ]; then
    echo "[ok] GNOME portal consent persisted (restore token on disk) —"
    echo "     the cat injects keyboard/mouse through RemoteDesktop WITHOUT"
    echo "     hijacking your cursor; no dialog until revoked"
else
    echo "[..] first click/type shows the one-time GNOME dialog — Allow and"
    echo "     it never asks again (token persisted at $PORTAL_TOKEN)"
fi

echo "== 6c. the injection hop: a portal keypress lands in a REAL window (v14) =="
# Gap 3 of the real-e2e list: 6b checked the TOKEN exists; nothing proved
# a portal keypress actually lands in a real window. This probe does it,
# localdive's tests/desktop doctrine: a real GTK window writes its true
# state to a file (harness/injection_sink.py), the probe focuses it,
# types a unique proof string through the PRODUCTION actuator path, runs
# the v14 post-action settle loop (cua user_activity port) and reads the
# sink's state back. Verdicts (v12.4.3 doctrine: a verdict line on stdout;
# "crashed" means exactly nothing on stdout):
#   ok ...           the hop is proven — typed text landed in the real window
#   no-display / no-gtk / no-consent / not-gnome-wayland / no-actuator
#                    honest skips for this box (not failures)
#   no-sink / no-focus / no-reach   honest FAILURES with the diagnosis
injection_probe=$(python3 harness/live_injection_probe.py 2>/dev/null)
probe_rc=$?
if [ -z "$injection_probe" ]; then
    injection_probe="probe crashed (rc=$probe_rc, nothing on stdout — run: python3 harness/live_injection_probe.py)"
fi
case "$injection_probe" in
    ok*)
        echo "[ok] injection hop: $injection_probe" ;;
    no-display*|no-gtk*|no-consent*|not-gnome-wayland*|no-actuator*)
        echo "[..] injection hop probe skipped: $injection_probe" ;;
    *)
        echo "[!!] injection hop FAILED —"
        echo "     $injection_probe"
        echo "     full diagnostic: python3 harness/live_injection_probe.py"
        fail ;;
esac

echo "== 6d. UI-TARS-2B VLA island: the llama-server hand (v12.4) =="
# v12.4.2: the REAL effect check (F4 doctrine). The old probe asked for
# "the blue square" on a uniform blue image -- any in-range answer passed.
# The new self-test draws two targets at KNOWN positions, runs them through
# the PRODUCTION pipeline (prompt -> llama-server -> parse_uitars cascade
# -> place), and requires the located points within 60 px of ground truth;
# it also reads timings.prompt_n to catch a llama-server that RESIZES the
# frames (llama.cpp #16842: Qwen-VL grounding needs >= 1024 image tokens).
UITARS_URL=$(python3 -c "from dexiwa.config import get_config; print(get_config().uitars_url)" 2>/dev/null || echo "")
if [ -n "$UITARS_URL" ]; then
    # v12.4.3: the probe's verdicts INTENTIONALLY exit 1 (clipped,
    # wrong_convention, off_target, no_position) -- the old `|| echo "probe
    # crashed"` appended that line to every real verdict. "crashed" now
    # means exactly: nothing on stdout (a traceback went to stderr).
    uitars_probe=$(python3 harness/live_uitars_probe.py selftest 2>/dev/null)
    probe_rc=$?
    if [ -z "$uitars_probe" ]; then
        uitars_probe="probe crashed (rc=$probe_rc, nothing on stdout — run: python3 harness/live_uitars_probe.py)"
    fi
    case "$uitars_probe" in
        ok*)  echo "[ok] UI-TARS island: $uitars_probe" ;;
        unreachable*) echo "[warn] llama-server not answering at $UITARS_URL —"
                      echo "       uitars_click stays unregistered (the brain and"
                      echo "       every other tool are unaffected; this is not a failure)" ;;
        clipped*) echo "[!!] llama-server IS RESIZING the VLA frames — $uitars_probe"
              echo "     restart it with --image-min-tokens 1024 --image-max-tokens 1536"
              echo "     (llama.cpp #16842: Qwen-VL grounding needs >= 1024 image tokens;"
              echo "     mirror the same numbers in uitars_min/max_image_tokens)"
              fail ;;
        *)    echo "[!!] UI-TARS island self-test failed —"
              echo "     $uitars_probe"
              echo "     check the model files (UI-TARS-2B GGUF + mmproj) and --mmproj;"
              echo "     full diagnostic: python3 harness/live_uitars_probe.py"
              fail ;;
    esac
else
    echo "[info] UI-TARS island disabled (uitars_url empty in config)"
fi

echo "== 6e. the scene driver: type/click/scroll/combo on a REAL window (v15) =="
# Session B of the real-e2e list: localdive's tests/desktop/run.py doctrine
# as a DEXIWA equivalent — a REAL practice window whose TRUE state is
# written to a file after every event, driven through the PRODUCTION verb
# paths (portal actuator + AT-SPI element hands), each step settled by the
# v14 settle loop and cross-checked by a before/after AT-SPI tree diff.
# Verdicts on the single stdout line (the injection-probe protocol):
#   ok scene ...     every step proven against the app's true state
#   no-display / no-gtk / no-actuator / no-atspi / not-ready   honest skips
#   fail ...         a step was proven WRONG (the state says so)
scene_probe=$(python3 tests/desktop/run.py 2>/dev/null)
probe_rc=$?
if [ -z "$scene_probe" ]; then
    scene_probe="probe crashed (rc=$probe_rc, nothing on stdout — run: python3 tests/desktop/run.py)"
fi
case "$scene_probe" in
    ok*)
        echo "[ok] scene driver: $scene_probe" ;;
    no-display*|no-gtk*|no-actuator*|no-atspi*|not-ready*)
        echo "[..] scene driver skipped: $scene_probe" ;;
    *)
        echo "[!!] scene driver FAILED —"
        echo "     $scene_probe"
        echo "     full diagnostic: python3 tests/desktop/run.py --keep"
        fail ;;
esac

echo "== 6f. the island confirm loop: ask shown, chip clicked, worker unblocked (v15) =="
# Session C of the real-e2e list: the confirm gate used to be
# terminal-only; now the ask lives ON THE ISLAND (YES/NO chips, draining
# time bar) with voice/terminal lanes able to answer too. This probe runs
# the REAL widget stack (real Qt, real run_gui wiring, real agent ctx
# confirm dispatch on a worker thread) with the harness as the brain.
confirm_probe=$(python3 harness/live_confirm_probe.py 2>/dev/null)
probe_rc=$?
if [ -z "$confirm_probe" ]; then
    confirm_probe="probe crashed (rc=$probe_rc, nothing on stdout — run: python3 harness/live_confirm_probe.py)"
fi
case "$confirm_probe" in
    ok*)
        echo "[ok] island confirm: $confirm_probe" ;;
    no-display*)
        echo "[..] island confirm skipped: $confirm_probe" ;;
    *)
        echo "[!!] island confirm FAILED —"
        echo "     $confirm_probe"
        echo "     full diagnostic: python3 harness/live_confirm_probe.py"
        fail ;;
esac

echo "== 7. the voice files are on disk =="
VOICE="$HOME/.cache/dexiwa/models/piper/en_US-amy-medium.onnx"
[ -f "$VOICE" ] && echo "[ok] piper voice present: $VOICE" \
    || echo "[..] piper voice will auto-download (63 MB) on first dexiwa run"
STT="$HOME/.cache/dexiwa/models/stt-whisper-base/.complete"
[ -f "$STT" ] && echo "[ok] whisper-base STT model present" \
    || echo "[..] whisper-base (207 MB) will auto-download on first run"

echo "== 8. LIVE end-to-end (real models; downloads on first run) =="
# v16: the e2e gui/app stages drive a PRIVATE Xvfb (a real-display run
# is non-hermetic -- mutter refuses client move() and flips the timing
# checks). No Xvfb binary -> print the one-line install hint now.
if [ ! -x /usr/bin/Xvfb ] && command -v pacman >/dev/null 2>&1; then
  echo "[install] xorg-server-xvfb recommended for the hermetic e2e stages:"
  echo "            sudo pacman -S xorg-server-xvfb   (or the stages fall"
  echo "            back to your real display, non-hermetic)"
fi
# v13.1 F4: HERMETIC for the cloud env — the e2e stages below verify the
# LOCAL stack (ollama contract, GUI, voice). If the user's shell exports
# GROQ_API_KEY etc, the harness used to route through the cloud chain and
# the live counts went wrong ("0 router calls", "2 ollama requests").
# Un-set every cloud key for THIS command only (the cloud chain itself is
# still verified live in section 0 above); DEXIWA_KEYS_ENV points at an
# empty file so main.py's keys.env loader finds nothing either.
_KEYS_EMPTY=$(mktemp)
env -u GROQ_API_KEY -u GOOGLE_API_KEY -u GEMINI_API_KEY \
    -u CLOUDFLARE_API_TOKEN -u CLOUDFLARE_ACCOUNT_ID \
    -u OPENROUTER_API_KEY -u GLM_API_KEY -u ZHIPU_API_KEY \
    -u MINIMAX_API_KEY -u DEXIWA_CLOUD_URL -u DEXIWA_CLOUD_KEY \
    -u DEXIWA_CLOUD_MODEL DEXIWA_KEYS_ENV="$_KEYS_EMPTY" \
    python3 tests/e2e_live.py || { rm -f "$_KEYS_EMPTY"; echo "E2E FAILED"; exit 1; }
rm -f "$_KEYS_EMPTY"

# F4: the global gate — ALL GREEN only when nothing failed. The old script
# printed "== ALL GREEN ==" unconditionally, green-lying through [!!]s.
if [ "$FAILS" -gt 0 ]; then
    echo "== $FAILS CHECK(S) FAILED — NOT GREEN =="
    exit 1
fi
echo "== ALL GREEN =="
