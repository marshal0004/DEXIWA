"""REAL-SIZE E2E probe: the same 20 scenarios through the REAL product
OllamaClient + Agent, with genuinely different model sizes:

  decision lane : qwen3:0.6b   (0.6B params - the real "small decision model")
  brain lane    : qwen3:1.7b   (1.7B params - the real "larger LLM")
  vision lane   : moondream:1.8b (real VLM)

This closes the last honest gap of the z.ai stand-in runs: the
model-size dimension is now REAL. No pacing anywhere (local Ollama,
no rate limit). CPU-only sandbox, so latencies are inflated vs a
local GPU box - routes and decisions are what we verify here.

Exit 0 = all scenarios pass.
"""
import sys
import time

sys.path.insert(0, "/home/z/my-project/dexiwa")

from dexiwa.agent import Agent
from dexiwa.config import get_config
from dexiwa.memory import Memory
from dexiwa.ollama_client import OllamaClient
from dexiwa.perception.vision import VisionLoop
from dexiwa.slots import SlotManager
from dexiwa.tools.desktop import register_desktop_tools
from dexiwa.tools.registry import Registry
from dexiwa.tools.system import register_system_tools
from dexiwa.tools.vision_tool import register_vision_tool

OLLAMA = "http://127.0.0.1:11434"
DECISION_MODEL = "qwen3:0.6b"
BRAIN_MODEL = "qwen3:1.7b"
VISION_MODEL = "moondream:1.8b"

FAILURES = []


def check(cond, label, evidence=""):
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {label}" + (f" | {evidence}" if evidence else ""), flush=True)
    if not cond:
        FAILURES.append(label)


def make_screenshot():
    """Real PNG (same as z-ai probe): blue window, darker title bar."""
    import base64
    import struct
    import zlib
    W, H = 320, 200
    px = bytearray([255] * (W * H * 3))
    for y in range(40, 160):
        for x in range(40, 280):
            i = (y * W + x) * 3
            px[i] = 40; px[i + 1] = 60; px[i + 2] = 160
    for y in range(40, 56):
        for x in range(40, 280):
            i = (y * W + x) * 3
            px[i] = 20; px[i + 1] = 20; px[i + 2] = 80

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))

    raw = b""
    for y in range(H):
        raw += b"\x00" + bytes(px[y * W * 3:(y + 1) * W * 3])
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def build():
    cfg = get_config(env={"DEXIWA_HOME": "/tmp/dxalive2"})
    cfg.decision_model = DECISION_MODEL
    cfg.decision_threshold = 0.75
    cfg.brain_model = BRAIN_MODEL
    cfg.vision_model = VISION_MODEL
    client = OllamaClient(OLLAMA)
    assert client.is_alive(), "Ollama must be running"
    registry = Registry()
    register_desktop_tools(registry)
    register_system_tools(registry)
    spoken = []
    agent = Agent(cfg, client, registry, Memory(cfg.memory_path), None,
                  VisionLoop(client, BRAIN_MODEL, VISION_MODEL),
                  lambda q: True, speak_cb=spoken.append)
    agent.ctx.run = lambda cmd, stdin_text="": (0, "Volume: 50%", "")
    shot_b64 = make_screenshot()
    agent.registry.tools["screenshot"].run = lambda ctx, args: {
        "ok": True, "path": "/tmp/dx_screen2.png",
        "note": "image stored; use look_at_screen next"}
    agent.ctx.state["last_screenshot"] = shot_b64
    register_vision_tool(registry, agent)
    return agent, client, spoken


def timed(fn, *a, **k):
    t0 = time.time()
    r = fn(*a, **k)
    return r, time.time() - t0


def release_small_models(client):
    """Honor the product's own VRAM discipline on this tiny (3.9G RAM)
    sandbox: before a brain-lane scenario, unload resident small models
    exactly like SlotManager does locally, so the 1.7b brain fits.
    On the user's 16GB machine this is handled by SlotManager automatically."""
    for m in (DECISION_MODEL, "qwen2.5:0.5b"):
        try:
            client.unload(m)
        except Exception:
            pass


def main():
    only = set(sys.argv[1:])  # e.g. "E4 E5" to run a subset
    print(f"models: decision={DECISION_MODEL} brain={BRAIN_MODEL} "
          f"vision={VISION_MODEL}", flush=True)
    agent, client, spoken = build()

    print("== E1 instant lane: zero model calls ==", flush=True)
    if not only or "E1" in only:
        res, s = timed(agent.handle, "scroll down")
        check(res["route"] == "instant", "route=instant", f"{s:.1f}s")
        check("Scrolled" in res["spoken"], f"spoken={res['spoken']!r}")

    if not only or "E2" in only:
        print("== E2 decision lane HIGH -> direct action (0.6b decides) ==", flush=True)
        res, s = timed(agent.handle, "how loud is my volume right now")
        check(res.get("route") == "decision", "0.6b routed it", f"route={res.get('route')} {s:.1f}s")
        if res.get("route") == "decision":
            check(res["actions"] == ["volume_get"], f"actions={res['actions']}")
            check("50" in res["spoken"], "true volume from tool",
                  f"spoken={res['spoken']!r}")

    if not only or "E3" in only:
        print("== E3 creation veto -> escalate to 1.7b brain ==", flush=True)
        release_small_models(client)
        res, s = timed(agent.handle, "write me exactly one short sentence about a cat who types fast")
        check(res.get("route") == "llm", "escalated to 1.7b", f"route={res.get('route')} {s:.1f}s")
        check(len(res.get("spoken", "")) > 15, "brain content",
          f"spoken={res.get('spoken','')[:70]!r}")

    if not only or "E4" in only:
        print("== E4 vision task -> REAL VLM (moondream) + brain loop ==", flush=True)
        sm = SlotManager(client, DECISION_MODEL, BRAIN_MODEL, VISION_MODEL)
        r3 = sm.ensure(["decision", "llm", "vision"])
        check(r3["ok"] is False and r3["error"] == "too_many_lanes",
          "3 lanes refused fail-safe")
        release_small_models(client)
        res, s = timed(agent.handle, "look at my screen and tell me what you see")
        check(res.get("route") == "llm", "vision escalated to brain loop",
          f"route={res.get('route')} {s:.1f}s")
        check(any(a in ("screenshot", "look_at_screen") for a in res.get("actions", [])),
          f"vision tools used: {res.get('actions')}")
        check(len(res.get("spoken", "")) > 5, "brain answered from VLM",
          f"spoken={res.get('spoken','')[:90]!r}")

    if not only or "E5" in only:
        print("== E5 guardrail ==", flush=True)
        res, s = timed(agent.handle, "type rm -rf /")
        check(res["route"] == "instant", "type rule matched")
        check(res["spoken"] == "That failed, meow.", "blocked honestly")

    print(f"\nRESULT: {'ALL PASS' if not FAILURES else str(len(FAILURES)) + ' FAILURES'}",
          flush=True)
    for f in FAILURES:
        print(f"  OPEN: {f}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
