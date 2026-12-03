"""SimReady (and Palatial) as a staged release, so the PhysXVerse pipeline runs it
unchanged (`[run] source = "simready"` or `"palatial"`).

The packages are local (`paths.packages_root()`, downloaded with `simsure fetch
simready|palatial`). Staging one is `stage.stage` into the shared raw cache
(`[sources.<release>] cache`), with the completion marker and race protocol of
`sources.staging.stage_into`. An object id is the package name.
"""
from __future__ import annotations

import json
from pathlib import Path

from simsure.sources.simready import paths
from simsure.sources.simready.stage import STAGE_VERSION


def all_ids() -> list[str]:
    return [p.name for p in paths.packages()]


def raw_cache_dir() -> Path | None:
    from simsure.sources import _roots
    return _roots.raw_cache(paths.release())


def is_staged(oid: str, root: Path | None = None) -> bool:
    from simsure.sources.staging import marker_ok
    root = root if root is not None else raw_cache_dir()
    return root is not None and marker_ok(Path(root) / oid, oid, STAGE_VERSION)


def build_one(oid: str, out_dir: Path) -> Path:
    from simsure.sources.simready.stage import stage
    stage(paths.package(oid), Path(out_dir), oid)
    return Path(out_dir) / oid


def stage_object(oid: str, fallback_root: Path) -> Path:
    from simsure.sources.staging import stage_into
    return stage_into(oid, fallback_root, cache_root=raw_cache_dir(), fetch_fn=build_one,
                      version=STAGE_VERSION)


def _load(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def load_index() -> tuple[dict[str, dict], dict[str, str]]:
    """(finaljson, URDF text) of the objects staged so far."""
    root = raw_cache_dir()
    meta, urdf = {}, {}
    for oid in all_ids():
        if root is not None and is_staged(oid, root):
            meta[oid] = _load(root / oid / f"{oid}.json")
            urdf[oid] = (root / oid / f"{oid}.urdf").read_text()
    return meta, urdf
