"""v21: `python3 -m dexiwa` — the entrypoint alias the docs promised.

The live report (2026-12-31, the user's Arch box, right after an ALL-GREEN
verify): `python3 -m dexiwa` died with
"No module named dexiwa.__main__; 'dexiwa' is a package and cannot be
directly executed". TROUBLESHOOTING.md section 16 had already documented
`python3 -m dexiwa` as the healing command, and pyproject's console script
(`dexiwa = "dexiwa.main:main"`) only covers the installed-script form.
The fix is the classic shim: dexiwa/__main__.py forwards to dexiwa.main:main.

These tests pin the contract WITHOUT launching the cat (the app needs a
display/audio; the offline suite stays offline):
1. import-resolves — `import dexiwa.__main__` works and has no side
   effects (the __main__ guard keeps main() un-run at import time);
2. the shim points at the SAME callable pyproject's console script
   uses (`dexiwa = "dexiwa.main:main"`);
3. the package alias resolves in a fresh interpreter process — the
   exact resolution that failed live with "No module named
   dexiwa.__main__".
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_import_resolves_without_side_effects():
    """import dexiwa.__main__ must not launch the cat (guard holds)."""
    import dexiwa.main as real  # the entrypoint module, imported first
    import dexiwa.__main__ as shim  # noqa: F401  (the alias under test)

    # importing the shim did NOT run main(): we are still here, and the
    # entrypoint's own import had no display/audio side effects either.
    assert callable(shim.main)
    assert shim.main is real.main


def test_shim_is_the_console_script_target():
    """pyproject's console script and the -m alias hit one function."""
    text = (ROOT / "pyproject.toml").read_text()
    assert 'dexiwa = "dexiwa.main:main"' in text
    from dexiwa.main import main as console_target
    from dexiwa.__main__ import main as alias_target

    assert console_target is alias_target


def test_python_m_dexiwa_resolves_in_a_fresh_process():
    """A fresh interpreter resolves the package alias (pre-argparse step).

    This is the exact resolution that failed live with "No module named
    dexiwa.__main__". Running the app itself is out of scope for the
    offline suite (it needs a display/audio); resolving the module in a
    subprocess pins the failure mode without launching anything.
    """
    proc = subprocess.run(
        [sys.executable, "-c", "from dexiwa.__main__ import main; "
                               "print(callable(main))"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    assert proc.stdout.strip().endswith("True")
