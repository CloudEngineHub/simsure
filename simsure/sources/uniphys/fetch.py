"""Stage one UniPhys-40K object: download its zip, adapt it, cache the result.

Mirrors `sources.physxverse.fetch`'s contract — `stage_object(oid, fallback)` returns a
root whose `<root>/<oid>/` is the object — so the runners and the prior authoring take
one through the source registry without knowing which dataset they are on.

Two differences from PhysXVerse, both because the release is shaped differently:

* **One zip per object**, so there is no single archive to range-read. A sample
  downloads only its own zips (~8 MB each on average).
* **Only a third of each zip is unpacked.** `plys/` (36 % of the bytes) and
  `full_model/` (32 %) are a point cloud and a concatenation of the part meshes —
  neither is in the staged contract, and `full_model` is re-derivable.

The zip is deleted once adapted. Keep it with `[sources.uniphys] keep_zips` when you
want to re-adapt without re-downloading (an `ADAPT_VERSION` bump), at ~2x the storage.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

from simsure import config as _config
from simsure.sources.uniphys import adapt as _adapt

REPO = "breezexian/UniPhys-40K"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"

#: The release is 40,014 objects, `UP_00000000` .. `UP_00040013`, 1,000 per directory.
OBJECT_COUNT = 40014
PER_SHARD = 1000

#: Staged UniPhys objects, in the PhysXVerse contract. A dataset, so on
#: `[sources.uniphys] cache` (~4.5 GB per 1,000 objects);
#: "off" disables caching and stages per run. Default `<cache root>/raw/uniphys`.

def _zip_cache_dir() -> Path:
    """Where kept zips land when `[sources.uniphys] keep_zips` is on."""
    return Path(_config.load().cache.root) / "uniphys_zips"

#: Written last into a directory that is then renamed into place, so its presence is
#: proof the stage completed. Carries `adapt_version`: a reader-mapping change
#: invalidates every staged object, and it must do so loudly rather than by leaving
#: two conventions mixed in one cache.
STAGE_MARKER = ".staged.json"
STAGE_VERSION = 1

#: Files written beside a staged object by later stages (renders, VLM answers). They
#: are paid model output, must survive a re-adapt, and must not count as staged input.
_ADDED_LATER = frozenset({
    "views.png", "views_meta.json", "views_depth.npz",
    "OBJECT_PRIOR_PROMPT.md", "OBJECT_GROUNDING_PROMPT.md",
})


def _is_added_later(f: Path) -> bool:
    return f.name in _ADDED_LATER or f.name.startswith("object_")


def object_id(index: int) -> str:
    if not 0 <= index < OBJECT_COUNT:
        raise ValueError(f"index {index} outside 0..{OBJECT_COUNT - 1}")
    return f"UP_{index:08d}"


def object_index(oid: str) -> int:
    if not (len(oid) == 11 and oid.startswith("UP_") and oid[3:].isdigit()):
        raise ValueError(f"{oid!r} is not a UniPhys object id (UP_00000000)")
    return int(oid[3:])


def all_ids() -> list[str]:
    """Every id in the release. The index is a contiguous range, so this is the
    population — no manifest to download and none to go stale."""
    return [object_id(i) for i in range(OBJECT_COUNT)]


def shard_dir(oid: str) -> str:
    """The repository directory holding `oid`, e.g. `part_21_00020000_00020999`.

    Derived, not listed: the directory names are a pure function of the index,
    checked against the HF API listing of all 40,014 files (0 mismatches).
    """
    i = object_index(oid)
    lo = (i // PER_SHARD) * PER_SHARD
    # The last directory is short and named for its real last id:
    # `part_41_00040000_00040013`, not `..._00040999`.
    hi = min(lo + PER_SHARD - 1, OBJECT_COUNT - 1)
    return f"part_{i // PER_SHARD + 1:02d}_{lo:08d}_{hi:08d}"


def url_for(oid: str) -> str:
    return f"{BASE}/{shard_dir(oid)}/{oid}.zip"


def raw_cache_dir() -> Path | None:
    from simsure.sources import _roots
    return _roots.raw_cache("uniphys")


def keep_zips() -> bool:
    from simsure.sources import _roots
    return bool(_roots.cfg().sources.uniphys.keep_zips)


def _archive_file_count(d: Path) -> int:
    return sum(1 for f in d.rglob("*")
               if f.is_file() and not _is_added_later(f) and f.name != STAGE_MARKER)


def _marker_ok(d: Path, oid: str) -> bool:
    """True when `d` holds a complete stage of `oid` at the current versions.

    The entry count is checked, not merely recorded — the same guard
    `sources.physxverse.fetch` documents. A stage killed between the last file and the
    marker would otherwise be served to every future run and worker as a hit.
    """
    try:
        m = json.loads((d / STAGE_MARKER).read_text())
    except (OSError, ValueError):
        return False
    return (m.get("oid") == oid and m.get("version") == STAGE_VERSION
            and m.get("adapt_version") == _adapt.ADAPT_VERSION
            and m.get("entries") == _archive_file_count(d))


def _write_marker(d: Path, oid: str, rec: dict) -> None:
    (d / STAGE_MARKER).write_text(json.dumps({
        "oid": oid, "version": STAGE_VERSION,
        "adapt_version": _adapt.ADAPT_VERSION,
        "entries": _archive_file_count(d),
        "staged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_parts_meshed": rec.get("n_parts_meshed"),
        "n_movable_groups": rec.get("n_movable_groups"),
        "n_dofs": rec.get("n_dofs"),
    }, indent=2))


def is_staged(oid: str, root: Path | None = None) -> bool:
    """Is `oid` already in the cache, complete and at the current versions?"""
    root = Path(root) if root is not None else raw_cache_dir()
    return root is not None and _marker_ok(root / oid, oid)


def _cache_usable(root: Path) -> bool:
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".probe-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        probe.write_text("")
        probe.unlink()
    except OSError:
        return False
    return True


#: How long a 429 may keep one object waiting before it is reported as failed. HF's
#: rate window is long: a few quick retries (seconds) lose objects to `429 Too Many
#: Requests` in the tasks that start last.
RATE_LIMIT_BUDGET_S = 1800.0


def _retry_after(e: urllib.error.HTTPError) -> float | None:
    """Seconds the server asked us to wait, if it said so in seconds."""
    v = e.headers.get("Retry-After") if e.headers is not None else None
    try:
        return max(0.0, float(v)) if v is not None else None
    except ValueError:
        return None


def download_zip(oid: str, dest: Path, *, tries: int = 6) -> Path:
    """Fetch `oid`'s archive to `dest`, atomically. Raises on a dead object id.

    * **404**: a fact about the release, raised at once, never retried.
    * **429**: HF's rate limit, not a defect of the object, so it does not spend
      `tries`. Waits `Retry-After` when sent, else exponential backoff with jitter (so
      128 concurrent downloaders do not retry in lockstep), up to
      `RATE_LIMIT_BUDGET_S` of total waiting.
    * anything else: `tries` attempts, exponential backoff.
    """
    import random

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    url = url_for(oid)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    req = urllib.request.Request(url, headers=(
        {"Authorization": f"Bearer {token}"} if token else {}))
    last: Exception | None = None
    failures = limited = 0
    waited = 0.0
    while failures < tries:
        try:
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, dest)
            return dest
        except urllib.error.HTTPError as e:
            tmp.unlink(missing_ok=True)
            if e.code == 404:
                raise FileNotFoundError(f"{oid}: no such object in {REPO} ({url})") from e
            last = e
            if e.code == 429:
                ask = _retry_after(e)
                wait = (ask if ask is not None else min(300.0, 5.0 * 2 ** limited))
                wait *= random.uniform(1.0, 1.5)
                if waited + wait > RATE_LIMIT_BUDGET_S:
                    break
                limited += 1
                waited += wait
                time.sleep(wait)
                continue
        except Exception as e:                                       # noqa: BLE001
            tmp.unlink(missing_ok=True)
            last = e
        failures += 1
        time.sleep(min(60.0, 2.0 ** failures) * random.uniform(1.0, 1.5))
    raise RuntimeError(f"{oid}: download failed after {failures} errors and {limited} "
                       f"rate-limit waits ({waited:.0f}s): {type(last).__name__}: {last}")


#: Zip members the staged contract reads. `plys/` and `full_model/` are deliberately
#: left in the archive — see the module docstring.
_WANTED = ("annotations/", "parts/", "meta_data.json")


def unpack(zip_path: Path, dest: Path) -> Path:
    """Extract only `_WANTED` from `zip_path`; return the entity directory."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = [i for i in zf.infolist() if not i.is_dir()
                   and any(f"/{w}" in f"/{i.filename}" for w in _WANTED)]
        if not any(i.filename.endswith("meta_data.json") for i in members):
            raise _adapt.AdaptError(f"{zip_path.name}: no meta_data.json in the archive")
        zf.extractall(dest, members)
    return _adapt._link(dest)


def stage_object(oid: str, fallback_root: Path) -> Path:
    """The directory to pass as ``src_root``; ``<returned>/<oid>`` is the object.

    Same concurrency protocol as `physxverse.fetch.stage_object`: each caller builds
    in a private temp directory and renames it into place, so a loser sees the
    winner's copy and adopts it. An unusable cache root degrades to per-run staging;
    a failed download or adapt does not — it propagates, because an object that
    silently loses its articulation gates as a rigid prop, which looks like a pass.
    """
    root = raw_cache_dir()
    if root is None or not _cache_usable(root):
        _stage_into(oid, Path(fallback_root))
        return Path(fallback_root)

    dest = root / oid
    if _marker_ok(dest, oid):
        return root

    tmp = root / f".staging-{oid}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        _stage_into(oid, tmp)
        try:
            os.replace(tmp / oid, dest)
        except OSError:
            # Something occupies `dest`. A complete stage means we lost the race and
            # the winner's copy is equivalent, so adopt it. An incomplete one can
            # never become a hit, so it is evicted — otherwise this object re-stages
            # and fails on this very rename on every future run.
            if not _marker_ok(dest, oid):
                doomed = root / f".stale-{oid}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
                try:
                    os.replace(dest, doomed)
                except FileNotFoundError:
                    doomed = None
                try:
                    os.replace(tmp / oid, dest)
                except OSError:
                    if not _marker_ok(dest, oid):
                        raise
                if doomed is not None:
                    for f in doomed.rglob("*"):
                        if f.is_file() and _is_added_later(f):
                            t = dest / f.relative_to(doomed)
                            t.parent.mkdir(parents=True, exist_ok=True)
                            if not t.exists():
                                shutil.copy2(f, t)
                    shutil.rmtree(doomed, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return root


def _stage_into(oid: str, root: Path) -> Path:
    """Download + unpack + adapt into `<root>/<oid>`, marker last."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    zips = _zip_cache_dir() if keep_zips() else root
    z = Path(zips) / f"{oid}.zip"
    if not (keep_zips() and z.exists() and z.stat().st_size > 0):
        download_zip(oid, z)
    scratch = root / f".unpack-{oid}-{uuid.uuid4().hex[:8]}"
    try:
        entity = unpack(z, scratch)
        rec = _adapt.adapt(entity, root, oid)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if not keep_zips():
            z.unlink(missing_ok=True)
    _write_marker(root / oid, oid, rec)
    return root / oid


