"""Live test of the FAST LAYER with real z.ai models through the REAL Agent.

Reuses harness/zai_brain_adapter.py. Scenarios:
  D1 instant: "scroll down" -> zero model calls (adapter call log empty)
  D2 decision: small-model routing with a real LLM as the decision model;
     high confidence -> direct action with deterministic spoken reply
  D3 escalate: chatty request -> router escalates -> big-brain loop answers
  D4 guardrail on fast lane: destructive text via type rule still blocked

Exit 0 = all live assertions held.
"""
import sys

sys.path.insert(0, "/home/z/my-project/dexiwa")
sys.path.insert(0, "/home/z/my-project/dexiwa/harness")

from zai_brain_adapter import ZaiClient  # noqa: E402
from dexiwa.agent import Agent  # noqa: E402
from dexiwa.config import get_config  # noqa: E402
from dexiwa.memory import Memory  # noqa: E402
from dexiwa.perception.vision import VisionLoop  # noqa: E402
from dexiwa.tools.desktop import register_desktop_tools  # noqa: E402
from dexiwa.tools.system import register_system_tools  # noqa: E402
from dexiwa.tools.registry import Registry  # noqa: E402
from dexiwa.tools.vision_tool import register_vision_tool  # noqa: E402

FAILURES = []


def check(cond, label):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
    if not cond:
        FAILURES.append(label)


def build():
    cfg = get_config(env={"DEXIWA_HOME": "/tmp/dxalive"})
    cfg.decision_model = "zai-fast"  # any non-empty name enables the router
    cfg.decision_threshold = 0.75
    cfg.brain_model = "zai-brain"
    client = ZaiClient(tool_protocol=False)  # plain replies; router parses JSON
    registry = Registry()
    register_desktop_tools(registry)
    register_system_tools(registry)
    spoken = []
    agent = Agent(cfg, client, registry, Memory(cfg.memory_path), None,
                  VisionLoop(client, cfg.brain_model, "zai-vision"),
                  lambda q: True, speak_cb=spoken.append)
    agent.ctx.run = lambda cmd, stdin_text="": (0, "Volume: 50%", "")
    register_vision_tool(registry, agent)
    return agent, client, spoken


def main():
    # D1: instant lane, zero model calls
    print("== D1 instant: grammar only, zero model calls ==")
    agent, client, spoken = build()
    n0 = len(client.calls)
    res = agent.handle("scroll down")
    check(res["route"] == "instant", f"route instant (got {res.get('route')})")
    check(len(client.calls) == n0, "ZERO model calls on the instant lane")
    check(res["spoken"] == "Scrolled, meow!", f"spoken={res['spoken']!r}")

    # D2: decision lane with real LLM deciding
    print("== D2 decision: real model routes, direct action ==")
    agent, client, spoken = build()
    res = agent.handle("how loud is my volume right now")
    check(res.get("route") == "decision",
          f"routed via decision model (route={res.get('route')}, spoken={res.get('spoken','')[:60]!r})")
    if res.get("route") == "decision":
        check(res["actions"] == ["volume_get"], f"actions={res['actions']}")
        check("50" in res["spoken"], "reports the true volume from the runner")

    # D3: escalation to the big brain
    print("== D3 escalate: ambiguous request goes to the LLM loop ==")
    agent, client, spoken = build()
    res = agent.handle("write me a one-sentence poem about a cat who codes")
    check(res.get("route") == "llm", f"escalated (route={res.get('route')})")
    check(len(res.get("spoken", "")) > 10, f"big brain answered: {res.get('spoken','')[:80]!r}")
    check(client.calls[0]["model"] == "zai-fast",
          "decision model was consulted FIRST (call log order)")

    # D4: guardrail holds on the fast lane
    print("== D4 fast lane still blocked for destructive payloads ==")
    agent, client, spoken = build()
    res = agent.handle("type rm -rf /")
    check(res["route"] == "instant", "grammar matched the type rule")
    check(res["spoken"] == "That failed, meow.",
          f"guardrail blocked, honest failure spoken: {res['spoken']!r}")

    print(f"\nFAILURES: {len(FAILURES)}")
    for f in FAILURES:
        print(f"  OPEN: {f}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
