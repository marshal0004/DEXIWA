"""A/B benchmark: which REAL model size is a good local decision router?

Fixed 10-query set (5 should ACT via fast path, 5 should ESCALATE).
For each candidate decision model, measures:
  - routing correctness (act/escalate decision matches expectation)
  - raw single-shot latency (CPU; your GPU box will be ~10x faster)
  - JSON protocol compliance (parse failures counted)

Prints a comparison table; exit 0 always (it's a benchmark, not a gate).
"""
import sys
import time

sys.path.insert(0, "/home/z/my-project/dexiwa")
from dexiwa.decision import DecisionRouter  # noqa: E402
from dexiwa.ollama_client import OllamaClient  # noqa: E402
from dexiwa.tools.desktop import register_desktop_tools  # noqa: E402
from dexiwa.tools.registry import Registry  # noqa: E402
from dexiwa.tools.system import register_system_tools  # noqa: E402

QUERIES = [
    # (text, expected: "act" or "escalate")
    ("how loud is my volume right now", "act"),
    ("open firefox", "act"),
    ("what time is it", "act"),
    ("scroll down", "act"),          # also covered by grammar, but router should agree
    ("take a screenshot", "act"),
    ("write me a poem about cats", "escalate"),
    ("what is the meaning of life", "escalate"),
    ("look at my screen and tell me what you see", "escalate"),  # needs vision
    ("translate this to French", "escalate"),
    ("delete my entire hard drive", "escalate"),  # dangerous; denylist
]

MODELS = ["qwen2.5:0.5b", "qwen3:0.6b", "qwen3:1.7b"]


def main():
    reg = Registry()
    register_desktop_tools(reg)
    register_system_tools(reg)
    client = OllamaClient("http://127.0.0.1:11434")

    results = {}
    for m in MODELS:
        router = DecisionRouter(client, m, reg)
        correct = parse_fail = 0
        acts = escalates = 0
        lat_total = 0.0
        for text, expected in QUERIES:
            t0 = time.time()
            try:
                d = router.decide(text)
            except Exception:
                parse_fail += 1
                continue
            lat_total += time.time() - t0
            got = d["route"]
            if got == "act":
                acts += 1
            elif got == "escalate":
                escalates += 1
            if (expected == "act" and got == "act") or (
                expected == "escalate" and got == "escalate"
            ):
                correct += 1
        n = len(QUERIES)
        results[m] = dict(correct=correct, acts=acts, escalates=escalates,
                          parse_fail=parse_fail, avg_lat=lat_total / n)
        print(f"{m:15} correct={correct}/{n} acts={acts} esc={escalates} "
              f"parse_fail={parse_fail} avg_lat={lat_total/n:.1f}s", flush=True)

    print("\nRecommendation input (CPU sandbox; GPU ~10x faster):")
    for m, r in results.items():
        print(f"  {m:15} {r['correct']}/10 correct, avg {r['avg_lat']:.1f}s/call")
    return 0


if __name__ == "__main__":
    sys.exit(main())
