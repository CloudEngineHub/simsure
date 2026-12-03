"""The raw-stage cache protocol every staged source shares (PhysXVerse, PhysX-Mobility,
SimReady/Palatial, Objaverse art, UniPhys, GRUtopia): extract once into `<cache>/<oid>/`,
mark it complete with :data:`STAGE_MARKER`, adopt a concurrent winner's copy, evict a
stale one. :func:`stage_into` is the protocol with this module's marker; a source whose
marker carries more (UniPhys, GRUtopia) calls :func:`stage_cached` with its own check."""
from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Callable

#: Written last, into a directory that is then renamed into place. So its presence is
#: proof the stage completed. Bump `version` to invalidate every cached object.
STAGE_MARKER = ".staged.json"

#: Files the prior authoring writes beside the staged object: renders and VLM answers.
#: They are not archive content. They must survive an eviction (they are paid model
#: output) and must not count towards the staged-entry total.
_ADDED_LATER = frozenset({
    "views.png", "views_meta.json", "views_depth.npz",
    "OBJECT_PRIOR_PROMPT.md", "OBJECT_GROUNDING_PROMPT.md",
})


def _is_added_later(f: Path) -> bool:
    return f.name in _ADDED_LATER or f.name.startswith("object_")

_cache_warned = False


def _archive_file_count(d: Path) -> int:
    """Files that came from the archive, ignoring anything added later.

    The prior authoring writes `views.png` and the prior records into this directory on
    purpose, so a bare file count grows over time and cannot be compared against
    what was staged.
    """
    return sum(1 for f in d.rglob("*")
               if f.is_file() and f.name not in _ADDED_LATER
               and not f.name.startswith("object_") and f.name != STAGE_MARKER)


def marker_ok(d: Path, oid: str, version: int) -> bool:
    """True when `d` holds a complete stage of `oid` at the current version.

    The `entries` count is checked, not merely recorded. The archive index can come back
    short under concurrency (see the guard in `physxverse.fetch.fetch_object`), and a
    short stage marked complete would be served to every future run and worker.

    Files may be added later (views, priors), never removed, so the test is `>=`.
    """
    try:
        m = json.loads((d / STAGE_MARKER).read_text())
    except (OSError, ValueError):
        return False
    if not (m.get("oid") == oid and m.get("version") == version
            and (d / f"{oid}.json").exists() and (d / f"{oid}.urdf").exists()):
        return False
    want = m.get("entries")
    if isinstance(want, int) and _archive_file_count(d) < want:
        return False                      # truncated: fewer files than were staged
    return True


def _write_marker(d: Path, oid: str, entries: int, version: int) -> None:
    """Marker file, written via a temp + replace: a truncated marker reads as absent."""
    tmp = d / (STAGE_MARKER + ".tmp")
    tmp.write_text(json.dumps(
        {"oid": oid, "version": version, "entries": entries}))
    os.replace(tmp, d / STAGE_MARKER)


def _cache_usable(root: Path) -> bool:
    """Can we write into the cache root at all? Warned about once, never fatal."""
    global _cache_warned
    try:
        root.mkdir(parents=True, exist_ok=True)
        if os.access(root, os.W_OK):
            return True
        err: str | None = "not writable"
    except OSError as e:
        err = f"{type(e).__name__}: {e}"
    if not _cache_warned:
        _cache_warned = True
        print(f"raw cache unusable ({root}): {err} — staging per-run instead",
              file=sys.stderr)
    return False


def _rescue_added_files(old: Path, new: Path) -> None:
    """Move renders/VLM answers from an evicted stage into its replacement."""
    try:
        for f in old.rglob("*"):
            if not f.is_file() or not _is_added_later(f):
                continue
            target = new / f.relative_to(old)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(target))
    except OSError:
        pass          # best effort: never fail a stage over a carried-forward file


def copy_tree(src: Path, dst: Path) -> Path:
    """``dst`` replaced by a copy of ``src`` (no-op when they are the same dir): how
    `simsure stage --out` hands over a cached object."""
    if Path(src).resolve() != Path(dst).resolve():
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, symlinks=False)
    return Path(dst)


def stage_into(oid: str, fallback_root: Path, *, cache_root: Path | None,
               fetch_fn, version: int) -> Path:
    """:func:`stage_cached` with this module's marker (:func:`marker_ok`, written after
    ``fetch_fn`` and counting its files)."""
    def mark(staged: Path) -> None:
        _write_marker(staged, oid, sum(1 for f in staged.rglob("*") if f.is_file()),
                      version)

    # `marker_ok` is looked up per call, so a test's monkeypatch reaches it
    return stage_cached(oid, fallback_root, cache_root=cache_root, stage_fn=fetch_fn,
                        is_complete=lambda d: marker_ok(d, oid, version), mark=mark)


def stage_cached(oid: str, fallback_root: Path, *, cache_root: Path | None,
                 stage_fn: Callable[[str, Path], Path], is_complete: Callable[[Path], bool],
                 mark: Callable[[Path], None] | None = None) -> Path:
    """The staging protocol itself, with the source's own cache root, stager and marker.

    ``stage_fn(oid, root)`` writes the object under ``root`` and returns its dir;
    ``mark(dir)`` then writes the marker (None: ``stage_fn`` writes it);
    ``is_complete(dir)`` reads it. Returns the root holding `<root>/<oid>/`.

    A complete stage in the cache is a hit, served without write access (a shared
    read-only cache). Otherwise the shared raw cache is used when one is configured and
    writable, staging under `fallback_root` when not. Concurrency-safe without a lock:
    each caller extracts into a private temp directory and renames it into place, so a
    loser sees ENOTEMPTY and adopts the winner's copy. The copies are byte-identical,
    because the archive is immutable.

    An unusable cache root degrades to per-run staging. A failed extraction does not:
    it propagates, because `fetch_object` raising `FileNotFoundError` on an incomplete
    stage is the guard that stops a half-staged object reaching the converter, and
    catching it here would restore exactly the silent failure that guard exists to
    prevent.

    Shared rather than copied per source: every clause below guards a real failure
    (a short stage marked complete, a stage killed before its marker, a rename that
    raced), and a second copy is a second place for one of them to be missing.
    """
    root = cache_root
    if root is not None and is_complete(root / oid):
        return root
    if root is None or not _cache_usable(root):
        stage_fn(oid, fallback_root)
        return fallback_root

    dest = root / oid
    tmp = root / f".staging-{oid}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        staged = stage_fn(oid, tmp)
        if mark is not None:
            mark(staged)
        try:
            os.replace(staged, dest)
        except OSError:
            # Something already occupies `dest`. Two very different somethings:
            #
            #  * a complete stage: we lost the race, and the winner's copy is
            #    byte-identical to ours, so adopt it.
            #  * an incomplete one: a stage killed between extraction and marker, or
            #    left by an older format. It must be evicted, not tolerated: it can
            #    never become a hit, so leaving it would make this object re-extract
            #    and then fail on this very rename on every future run.
            #
            # Evicting is a rename aside then a delete, so no reader ever sees a gap.
            # A concurrent reader of the stale copy keeps its inode until it closes,
            # and no correct reader was using it anyway. An unmarked stage is not a
            # hit, and every reader checks that first.
            if not is_complete(dest):
                doomed = root / f".stale-{oid}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
                try:
                    os.replace(dest, doomed)
                except FileNotFoundError:
                    doomed = None                      # it vanished; nothing to evict
                try:
                    os.replace(staged, dest)
                except OSError:
                    if not is_complete(dest):
                        raise
                if doomed is not None:
                    # Carry the renders and VLM answers across. They are not archive
                    # content but paid model output, and a STAGE_VERSION bump is
                    # routine invalidation; deleting them would mean re-asking the VLM.
                    _rescue_added_files(doomed, dest)
                    shutil.rmtree(doomed, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return root
