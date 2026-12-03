"""Where SimReady-format packages live. Every path comes from the config
(`[sources.simready]` / `[sources.palatial]` `root` and `cache`), per release
(`[run] source`):

* `simready` (default): NVIDIA SimReady (HF `nvidia/simready-assets`).
* `palatial`: Palatial NV Asset Library (HF `PalatialSim/palatial-nv-asset-library`), the
  same package layout (`<id>/simready_usd/<id>.usd`), read by the same adapter.

Both are downloaded with `simsure fetch <release>`.

* `root`: the package root, one dir per package.
* `cache`: the staged source layout the refinement ladder reads.
"""
from __future__ import annotations

import os
from pathlib import Path

from simsure.sources import _roots

#: the SimReady-format releases
DEFAULTS = ("simready", "palatial")


def release() -> str:
    """The SimReady-format release this process reads: `[run] source` when it names one,
    else `simready`."""
    name = (_roots.cfg().run.source or "").strip()
    return name if name in DEFAULTS else "simready"


def default_root() -> Path:
    return _roots.get(release(), "root", _roots.cache_root() / release())


def default_raw() -> Path:
    return _roots.raw_cache(release()) or _roots.cache_root() / "raw" / release()


def packages_root() -> Path:
    return Path(default_root())


def raw_cache() -> Path:
    return Path(default_raw())


def packages(root: Path | None = None) -> list[Path]:
    """Every package dir (holds `simready_usd/`), sorted by name."""
    root = root or packages_root()
    return sorted(p for p in root.iterdir() if (p / "simready_usd").is_dir())


def package(name: str, root: Path | None = None) -> Path:
    return (root or packages_root()) / name
