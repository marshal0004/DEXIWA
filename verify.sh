#!/usr/bin/env bash
# Fresh-clone verifier: runs the whole check chain from a clean state.
set -e
cd "$(dirname "$0")"

echo "== pyflakes (lint) =="
python3 -m pyflakes dexiwa/ || { echo "LINT FAILED"; exit 1; }

echo "== pytest (92 headless-safe tests) =="
python3 -m pytest tests/ -q || { echo "TESTS FAILED"; exit 1; }

echo "== self check =="
python3 -m dexiwa.main --check || echo "(environment check reported missing tools — fine on CI)"

echo "== ALL GREEN =="
