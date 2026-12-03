"""Stage one GRScenes object into the converter's source layout, cached.

Mirrors `sources.physxverse.fetch.stage_object`, including its completion contract: the
marker is written last into a private temp directory that is then renamed into place, and
the recorded file count is checked on read — a stage cut short by a dropped range request
must not be served to every later run as complete.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from pathlib import Path

from simsure.sources.grutopia import archive as ar
from simsure.sources.grutopia import catalog as cat
from simsure.sources.grutopia.usd_source import stage_usd

STAGE_MARKER = ".staged.json"
#: Bump to invalidate every cached object -- any change to `usd_source` that alters
#: the emitted geometry, axes, pivots or scale.
#:
#: 2: joint pivots and axes are taken through body0's local-to-world transform (raw
#: `localPos0` / `localRot0` are in body0's local frame). Objects staged at 1 have
#: wrong pivots and axes. See `usd_source._joints`.
STAGE_VERSION = 2

#: Shared cache of staged objects (urdf + finaljson + partobj).
#: Versioned by directory, not only by the marker: re-staging in place would rewrite
#: files that other processes may be reading from the older path. `[sources.grutopia]
#: stage_cache`; "off" disables it. Default `<cache root>/stage/grutopia_v<N>`.


#: Earlier stage-cache directories whose VLM prior is still valid for this version.
#:
#: The prior is computed from views of the rest pose only (`mj_forward` at `qpos0`). At
#: rest a joint's pivot moves no geometry -- the fixed joint's `-pivot` cancels the DOF's
#: `+pivot` -- so a version that changes only joint pivots and axes leaves every rendered
#: pixel and every prior answer unchanged, and the prior can be carried over instead of
#: re-asking the VLM.
#:
#: A version that changes rest geometry (vertices, scale, up axis, part grouping) must
#: clear this: carrying a prior across it would score the new object on the old picture.
#: Empty by default.
PRIOR_CARRY_FROM: dict[int, Path] = {}
PRIOR_FILES = ("object_prior.json", "object_grounding.json",
               "views.png", "views_meta.json")


def _carry_prior(oid: str, made: Path) -> int | None:
    """Copy a still-valid prior into a freshly staged object. Returns the version it
    came from, or None. Recorded in the stage marker so the provenance is visible."""
    for ver, root in sorted(PRIOR_CARRY_FROM.items(), reverse=True):
        srcd = root / oid
        if not (srcd / "object_prior.json").exists():
            continue
        for name in PRIOR_FILES:
            f = srcd / name
            if f.exists():
                shutil.copy2(f, made / name)
        return ver
    return None


def stage_cache_dir() -> Path | None:
    from simsure import config as _config
    from simsure.sources import _roots
    return _config.resolve_dir(_roots.cfg().sources.grutopia.stage_cache,
                               _roots.cache_root() / "stage" / f"grutopia_v{STAGE_VERSION}")


def is_staged(key: str) -> bool:
    """Whether the stage cache holds a complete stage of ``key`` (catalog key or oid);
    False for a key the catalog does not have."""
    root = stage_cache_dir()
    try:
        o = cat.find(key)
    except KeyError:
        return False
    return root is not None and _marker_ok(root / o.oid, o.oid)


def _file_count(d: Path) -> int:
    return sum(1 for f in d.rglob("*") if f.is_file() and f.name != STAGE_MARKER)


def _marker_ok(d: Path, oid: str) -> bool:
    try:
        m = json.loads((d / STAGE_MARKER).read_text())
    except (OSError, ValueError):
        return False
    if not (m.get("oid") == oid and m.get("version") == STAGE_VERSION
            and (d / f"{oid}.json").exists() and (d / f"{oid}.urdf").exists()):
        return False
    want = m.get("files")
    return not (isinstance(want, int) and _file_count(d) < want)


def _entry(o: cat.Obj, name: str) -> ar.Entry:
    disk, off, csize, usize, method = o.entries[name]
    root = ar.ROOTS[o.archive]
    full = f"{root}/models/{o.kind}/{o.artic}/{o.category}/{o.oid}/{name}"
    return ar.Entry(full, csize, usize, disk, off, method)


def stage_one(o: cat.Obj, dest_root: Path, src: ar._Source | None = None) -> Path:
    """Extract `o`'s USD and write the staged source under `dest_root/<oid>`."""
    tmp_usd = Path(dest_root) / f".usd-{o.oid}.usd"
    ar.extract(o.archive, _entry(o, "instance.usd"), tmp_usd, src=src)
    try:
        stage_usd(tmp_usd, o.oid, o.category, Path(dest_root))
    finally:
        tmp_usd.unlink(missing_ok=True)
    return Path(dest_root) / o.oid


def stage_object(o: cat.Obj, fallback_root: Path,
                 src: ar._Source | None = None) -> Path:
    """The directory to hand the converter as `src_root`; `<returned>/<oid>` is it.

    Concurrency-safe without a lock, the same way the PhysXVerse cache is: each caller
    builds in a private temp directory and renames it into place, so a loser sees a
    non-empty destination and adopts the winner's copy. The archive is immutable and
    the staging is deterministic, so the two are byte-identical.
    """
    root = stage_cache_dir()
    if root is None:
        stage_one(o, fallback_root, src=src)
        return fallback_root
    if _marker_ok(root / o.oid, o.oid):
        return root                   # a hit needs no write access (a shared read-only cache)
    try:
        root.mkdir(parents=True, exist_ok=True)
        if not os.access(root, os.W_OK):
            raise OSError("not writable")
    except OSError as e:                                             # noqa: BLE001
        print(f"stage cache unusable ({root}): {e} — staging per-run", file=sys.stderr)
        stage_one(o, fallback_root, src=src)
        return fallback_root

    dest = root / o.oid
    tmp = root / f".staging-{o.oid}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        made = stage_one(o, tmp, src=src)
        carried = _carry_prior(o.oid, made)
        (made / (STAGE_MARKER + ".tmp")).write_text(json.dumps(
            {"oid": o.oid, "version": STAGE_VERSION, "files": _file_count(made),
             "category": o.category, "archive": o.archive,
             "prior_carried_from_stage_version": carried}))
        os.replace(made / (STAGE_MARKER + ".tmp"), made / STAGE_MARKER)
        try:
            os.replace(made, dest)
        except OSError:
            if not _marker_ok(dest, o.oid):     # not a concurrent winner: a real error
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return root
