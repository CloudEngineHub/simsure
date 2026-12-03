"""`simsure.verify.newton` (and the mujoco-free layers) import with `mujoco` blocked."""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent("""
    import importlib, json, pkgutil, sys
    sys.modules["mujoco"] = None          # any `import mujoco` now raises
    roots = sys.argv[1:]
    done, skipped, failed = [], [], []
    for root in roots:
        names = [root]
        mod = importlib.import_module(root)
        if hasattr(mod, "__path__"):
            names += [m.name for m in pkgutil.walk_packages(mod.__path__, root + ".")]
        for name in names:
            try:
                importlib.import_module(name)
                done.append(name)
            except ModuleNotFoundError as e:
                (failed if e.name == "mujoco" else skipped).append([name, repr(e)])
            except ImportError as e:
                (failed if "mujoco" in str(e) else skipped).append([name, repr(e)])
    loaded = sorted(k for k, v in sys.modules.items()
                    if (k == "mujoco" or k.startswith("mujoco.")) and v is not None)
    print(json.dumps({"done": done, "skipped": skipped, "failed": failed, "loaded": loaded}))
""")


def _import_blocked(*roots: str) -> dict:
    r = subprocess.run([sys.executable, "-c", SCRIPT, *roots], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("root", ["simsure._version", "simsure.config", "simsure.core",
                                  "simsure.sim", "simsure.verify.newton", "simsure.cli"])
def test_mujoco_free_layers_import_with_mujoco_blocked(root):
    # `simsure._version` imports the bare top package; the others are walked
    out = _import_blocked(root)
    assert out["failed"] == [], out["failed"]
    assert out["loaded"] == []
    if root in ("simsure.core", "simsure.sim"):     # no optional deps either
        assert out["skipped"] == [], out["skipped"]


def test_priors_reader_imports_with_mujoco_blocked():
    """priors.reader / priors.records once they exist; priors.author may need mujoco lazily."""
    out = _import_blocked("simsure.priors")
    failed = [f for f in out["failed"] if not f[0].startswith("simsure.priors.author")]
    assert failed == [], failed


def test_cli_help_does_not_load_mujoco():
    code = ("import sys; sys.modules['mujoco'] = None\n"
            "from simsure.cli import main\n"
            "try:\n    main(['--help'])\nexcept SystemExit as e:\n    sys.exit(e.code)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "simsure" in r.stdout
