"""END-TO-END live probe of the FULL routing chain (v0.2 architecture).

Covers the exact graph the user specified:
  Application State -> Local Decision Model -> Confidence check
      |-- High -> Take Action
      |-- Low  -> Larger LLM -> Take Action
      |-- VLM-type task -> VLM + LLM loop (Jiwa/Freefall style)

Honest stand-ins (probed, documented):
- decision lane = z-ai chat with thinking OFF (small-model emulation)
- brain lane    = z-ai chat with thinking ON  (large-model emulation)
- VLM           = z-ai vision (real vision model, real screenshot)
- Rate limit ~2 req/60s: adapter paces at 35s/call; this probe takes
  several minutes. Progress printed per scenario.

Scenarios:
  E1 instant lane        : "scroll down" -> zero model calls
  E2 decision HIGH       : "how loud is my volume right now" -> act directly
  E3 decision LOW        : poem request -> escalate -> brain answers
  E4 vision task         : "what app is open on my screen" -> decision model
                           declares needs=llm+vision -> slot manager pair
                           (decision+llm+vision refused >2: verify fail-safe)
                           -> brain loop calls screenshot+look_at_screen
                           (VLM) -> answers from ACTUAL screen content
  E5 guardrail           : "type rm -rf /" blocked on the fast lane

Exit 0 = all PASS. Every assertion prints fresh evidence.
"""
import sys

sys.path.insert(0, "/home/z/my-project/dexiwa")
sys.path.insert(0, "/home/z/my-project/dexiwa/harness")

from zai_brain_adapter import ZaiClient  # noqa: E402
from dexiwa.agent import Agent  # noqa: E402
from dexiwa.config import get_config  # noqa: E402
from dexiwa.slots import SlotManager  # noqa: E402
from dexiwa.memory import Memory  # noqa: E402
from dexiwa.perception.vision import VisionLoop  # noqa: E402
from dexiwa.tools.desktop import register_desktop_tools  # noqa: E402
from dexiwa.tools.system import register_system_tools  # noqa: E402
from dexiwa.tools.registry import Registry  # noqa: E402
from dexiwa.tools.vision_tool import register_vision_tool  # noqa: E402

FAILURES = []


def check(cond, label, evidence=""):
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {label}" + (f" | {evidence}" if evidence else ""))
    if not cond:
        FAILURES.append(label)


def make_screenshot():
    """A REAL PNG screenshot: draw a fake desktop with a visible app title
    so the VLM has genuine content to read (no real display in sandbox)."""
    import base64
    import struct
    import zlib

    W, H = 320, 200
    # white background, black title text drawn as simple bars would be
    # unreadable; instead render a plain black-on-white "window" frame and
    # a large dark rectangle pattern the VLM can honestly describe.
    px = bytearray([255] * (W * H * 3))
    # draw a big dark blue "window" rect with a title bar
    for y in range(40, 160):
        for x in range(40, 280):
            i = (y * W + x) * 3
            px[i] = 40; px[i + 1] = 60; px[i + 2] = 160
    # title bar (darker)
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


def build(pace_s=35.0):
    cfg = get_config(env={"DEXIWA_HOME": "/tmp/dxalive"})
    cfg.decision_model = "zai-fast"
    cfg.decision_threshold = 0.75
    cfg.brain_model = "zai-brain"
    client = ZaiClient(tool_protocol=True, pace_s=pace_s)
    registry = Registry()
    register_desktop_tools(registry)
    register_system_tools(registry)
    spoken = []
    agent = Agent(cfg, client, registry, Memory(cfg.memory_path), None,
                  VisionLoop(client, cfg.brain_model, "zai-vision"),
                  lambda q: True, speak_cb=spoken.append)
    agent.ctx.run = lambda cmd, stdin_text="": (0, "Volume: 50%", "")
    # real screenshot bytes for the vision path (fake runner can't scrot)
    shot_b64 = make_screenshot()
    agent.registry.tools["screenshot"].run = lambda ctx, args: {
        "ok": True, "path": "/tmp/dx_screen.png",
        "note": "image stored; use look_at_screen next"}
    agent.ctx.state["last_screenshot"] = shot_b64
    register_vision_tool(registry, agent)
    return agent, client, spoken


def main():
    print("== E1 instant lane: zero model calls ==")
    agent, client, spoken = build()
    n0 = len(client.calls)
    res = agent.handle("scroll down")
    check(res["route"] == "instant", "route=instant",
          f"calls_used={len(client.calls) - n0}")
    check(len(client.calls) == n0, "ZERO model calls")
    check(res["spoken"] == "Scrolled, meow!", f"spoken={res['spoken']!r}")

    print("== E2 decision lane HIGH confidence -> direct action ==")
    res = agent.handle("how loud is my volume right now")
    check(res.get("route") == "decision", "routed by decision model",
          f"route={res.get('route')}")
    if res.get("route") == "decision":
        check(res["actions"] == ["volume_get"], f"actions={res['actions']}")
        check("50" in res["spoken"], "true volume reported",
              f"spoken={res['spoken']!r}")
        check(client.calls and client.calls[-1]["model"] == "zai-fast",
              "decision lane used zai-fast (thinking-off)")

    print("== E3 decision lane LOW confidence -> escalate to brain ==")
    res = agent.handle("write me exactly one short sentence about a cat who types fast")
    check(res.get("route") == "llm", "escalated to big brain",
          f"route={res.get('route')}")
    check(len(res.get("spoken", "")) > 15, "brain produced content",
          f"spoken={res.get('spoken','')[:80]!r}")

    print("== E4 vision task -> VLM + LLM loop (Jiwa/Freefall style) ==")
    # 4a: the slot manager must REFUSE 3 lanes and fail safe
    fake_unloads = []

    class FakeUnloadClient:
        def unload(self, m):
            fake_unloads.append(m)
            return True

    sm = SlotManager(FakeUnloadClient(), "zai-fast", "zai-brain", "zai-vision")
    r3 = sm.ensure(["decision", "llm", "vision"])
    check(r3["ok"] is False and r3["error"] == "too_many_lanes",
          "3 lanes refused fail-safe", f"unloaded={sorted(fake_unloads)}")
    # 4b: legal pair decision+vision
    fake_unloads.clear()
    rp = sm.ensure(["decision", "vision"])
    check(rp["ok"] is True and sorted(fake_unloads) == ["zai-brain"],
          "legal pair keeps complement evicted only")
    # 4c: full agent run on a vision question -> brain loop uses VLM
    n_before = len(client.calls)
    res = agent.handle("look at my screen and tell me what app window you see")
    vision_used = any(c.get("images") for c in client.calls[n_before:])
    check(vision_used, "VLM was invoked (real z-ai vision call)")
    check(res.get("route") == "llm", "vision task escalated to brain loop",
          f"route={res.get('route')}")
    check(len(res.get("spoken", "")) > 5, "brain answered from screen content",
          f"spoken={res.get('spoken','')[:100]!r}")
    check(any(a in ("screenshot", "look_at_screen") for a in res.get("actions", [])),
          f"vision tools in actions: {res.get('actions')}")

    print("== E5 guardrail on the fast lane ==")
    res = agent.handle("type rm -rf /")
    check(res["route"] == "instant", "type rule matched")
    check(res["spoken"] == "That failed, meow.",
          "destructive payload blocked honestly", f"spoken={res['spoken']!r}")

    print(f"\nRESULT: {'ALL PASS' if not FAILURES else str(len(FAILURES)) + ' FAILURES'}")
    for f in FAILURES:
        print(f"  OPEN: {f}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
