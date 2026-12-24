"""Mutation gate: inject one deliberate bug per new module, expect the
suite to FAIL for each (a green suite under mutation = the tests are fake).
Reverts each mutation after checking. Exit 0 only if every mutant is caught.
"""
import shutil
import subprocess
import sys

MUTATIONS = [
    # (file, old, new, label)
    ("dexiwa/fastpath.py",
     'return {"dy": _SCROLL_STEP * times}',
     'return {"dy": -_SCROLL_STEP * times}',
     "M1 scroll direction flipped"),
    ("dexiwa/decision.py",
     'if tool in _ACT_DENYLIST:',
     'if False and tool in _ACT_DENYLIST:',
     "M2 denylist check disabled"),
    ("dexiwa/slots.py",
     'if len(wanted) > 2:',
     'if len(wanted) >= 2:',
     "M3 legal pairs refused"),
    ("dexiwa/latency.py",
     'line[f"{name}_ms"] = round((clocks[name] - clocks[prev]) * 1000, 1)',
     'line[f"{name}_ms"] = round((clocks[name] - clocks[prev]) * 10, 1)',
     "M4 latency clock scale broken"),
    ("dexiwa/agent.py",
     'hit = self.grammar.match(text)\n            if hit is not None:',
     'hit = None\n            if hit is not None:',
     "M5 grammar layer bypassed"),
]


def run_suite():
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"],
                       capture_output=True, text=True)
    return r.returncode, r.stdout


def main():
    all_caught = True
    for path, old, new, label in MUTATIONS:
        shutil.copy(path, path + ".bak")
        src = open(path).read()
        if old not in src:
            print(f"[SKIP-CFG] anchor missing for {label}")
            shutil.copy(path + ".bak", path)
            all_caught = False
            continue
        open(path, "w").write(src.replace(old, new, 1))
        code, out = run_suite()
        caught = code != 0
        print(f"[{'CAUGHT' if caught else 'SURVIVED'}] {label}")
        if not caught:
            print(out[-400:])
            all_caught = False
        shutil.copy(path + ".bak", path)
    # final: suite must be green again after reverts
    code, out = run_suite()
    print(f"post-revert suite: {'GREEN' if code == 0 else 'RED'}")
    sys.exit(0 if all_caught and code == 0 else 1)


if __name__ == "__main__":
    main()
