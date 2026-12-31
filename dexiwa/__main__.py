"""``python3 -m dexiwa`` — the alias the docs already promised.

TROUBLESHOOTING.md section 16 tells the user "the next ``python3 -m dexiwa``
heals it", but the package had no ``__main__.py``, so Python refused:
"No module named dexiwa.__main__; 'dexiwa' is a package and cannot be
directly executed". This shim forwards to the real entrypoint in
``dexiwa/main.py`` (the same function pyproject's console script
``dexiwa`` points at). Importing this module has no side effects —
``main()`` only runs when the module is executed as ``__main__``.

Usage (identical to ``python3 -m dexiwa.main``):
    python3 -m dexiwa            # GUI cat + microphone
    python3 -m dexiwa --no-mic    # GUI cat, terminal input
    python3 -m dexiwa --headless  # no GUI; type into the terminal
    python3 -m dexiwa --check     # environment self-check
"""

from .main import main

if __name__ == "__main__":
    raise SystemExit(main())
