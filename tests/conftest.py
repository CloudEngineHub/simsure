"""Shared pytest setup.

- `slow` tests (equivalence against stored reference outputs, CoACD builds) run only with
  `--run-slow` or `SIMSURE_RUN_SLOW=1`. CI never passes either.
- Every test runs with no user config, no `SIMSURE_*` env, PhysXVerse as the source and
  the shared raw/hull caches off.
- `tests/` is on `sys.path`, so `from toy_asset import ...` works.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path_factory):
    """No user TOML, no inherited `SIMSURE_*` env (so the source is PhysXVerse), and the
    shared caches off."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("xdg")))
    for k in [k for k in os.environ if k.startswith("SIMSURE_") and k != "SIMSURE_RUN_SLOW"]:
        monkeypatch.delenv(k)
    for k in ("SIMSURE_SOURCES_PHYSXVERSE_CACHE", "SIMSURE_SOURCES_PHYSXMOBILITY_CACHE",
              "SIMSURE_CACHE_HULLS"):
        monkeypatch.setenv(k, "off")


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also run tests marked slow (equivalence)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow") or os.environ.get("SIMSURE_RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow: pass --run-slow or set SIMSURE_RUN_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
