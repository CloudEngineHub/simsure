"""Stage one GRScenes object into the converter's source layout, cached.

Mirrors `sources.physxverse.fetch.stage_object`, including its completion contract: the
marker is written last into a private temp directory that is then renamed into place, and
the recorded file count is checked on read. A stage cut short by a dropped range request
must not be served to every later run as complete.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from simsure.sources.grutopia import archive as ar
from simsure.sources.grutopia import catalog as cat
from simsure.sources.grutopia.usd_source import stage_usd

STAGE_MARKER = ".staged.json"
#: Bump to invalidate every cached object: any change to `usd_source` that alters
#: the emitted geometry, axes, pivots or scale.
#:
#: 2: joint pivots and axes are taken through body0's local-to-world transform (raw
#: `localPos0` / `localRot0` are in body0's local frame). Objects staged at 1 have
#: wrong pivots and axes. See `usd_source._joints`.
STAGE_VERSION = 2

# Shared cache of staged objects (urdf + finaljson + partobj).
# Versioned by directory, not only by the marker: re-staging in place would rewrite
# files that other processes may be reading from the older path. Set by
# `[sources.grutopia] stage_cache` ("off" disables it). Default
# `<cache root>/stage/grutopia_v<N>`.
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


def staged_paths(key: str, stage_dir: Path) -> tuple[list[str], str]:
    """What `--stage-dir` must hold for ``key``: `<oid>/<oid>.json`, with the oid from
    `<stage_dir>/catalog.json` (written by `simsure stage grutopia --out`) when there is
    one, else from the configured catalog (a stage cache dir has no catalog of its own)."""
    layout = ("<stage-dir>/<oid>/<oid>.json (the oid from <stage-dir>/catalog.json, "
              "else from the configured catalog)")
    staged = Path(stage_dir) / cat.STAGED_CATALOG
    try:
        o = cat.find(key, staged if staged.is_file() else None)
    except (KeyError, FileNotFoundError):
        return [cat.STAGED_CATALOG], layout
    return [f"{o.oid}/{o.oid}.json"], layout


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

    The shared stage-cache protocol (`sources.staging.stage_cached`): a hit needs no
    write access (a shared read-only cache); a miss builds in a private temp directory
    and renames it into place, adopting a concurrent winner's copy and evicting a stale
    one. The archive is immutable and the staging is deterministic, so two copies are
    byte-identical.
    """
    from simsure.sources import staging

    def mark(made: Path) -> None:
        (made / (STAGE_MARKER + ".tmp")).write_text(json.dumps(
            {"oid": o.oid, "version": STAGE_VERSION, "files": _file_count(made),
             "category": o.category, "archive": o.archive}))
        os.replace(made / (STAGE_MARKER + ".tmp"), made / STAGE_MARKER)

    return staging.stage_cached(
        o.oid, fallback_root, cache_root=stage_cache_dir(),
        stage_fn=lambda oid, root: stage_one(o, root, src=src),
        is_complete=lambda d: _marker_ok(d, o.oid), mark=mark)


def stage_out(key: str, out: Path | None, copy: bool) -> Path:
    """`simsure stage grutopia`: `<out>/<oid>/` plus its row in `<out>/catalog.json`."""
    import tempfile
    from simsure.sources.staging import copy_tree
    o = cat.find(key)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        # no `src`: the archive is opened by `extract`, only on a cache miss
        root = Path(stage_object(o, out if out is not None else Path(tmp)))
        if out is None and root == Path(tmp):
            raise ValueError("grutopia: the stage cache is off; give --out")
        if out is not None:
            cat.add_rows(out / cat.STAGED_CATALOG, [o])
        if copy and out is not None and root.resolve() != out.resolve():
            return copy_tree(root / o.oid, out / o.oid)
        return root / o.oid


def stage_rebuild(key: str, scratch: Path) -> tuple[Path, str]:
    """(src_root, oid) of a range rebuild: staged from the archive by oid."""
    o = cat.find(key)
    return stage_object(o, Path(scratch) / "stage", src=ar.open_source(o.archive)), o.oid
