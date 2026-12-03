"""`simsure run --tier static`: the static tier over an id list, sharded.

Per object (:func:`run_one`): stage, convert and gate every arm
(`verify.mujoco.static_tier._record_arm`), keep the release model, under a wall-clock
budget (:func:`_worker`). The source registry lives here, above verify: the converter is
handed down as ``converter_for``.
"""
from __future__ import annotations

import re
import shutil
import time
import traceback
from pathlib import Path

from simsure.runner.records_io import load_shards
from simsure.verify.mujoco.static_tier import _record_arm, keep_model, keeps_model, \
    object_budget_s


#: Shard filenames are `shard_{tag}{shard:04d}.json`, so the index is the trailing four
#: digits and the tag is whatever precedes them.
_SHARD_RE = re.compile(r"^shard_(?P<tag>.*?)(?P<idx>\d{4})\.json$")


def _merge_shards(d: Path) -> list[dict]:
    """All shard files in `d`, merged per object by `load_shards`, as a sorted list.

    A missing directory, or one with no `shard_*.json`, is empty here rather than an
    error or a fall-back to `per_object.json`: the callers ask what the shards have
    produced so far, and an empty run is a valid answer.
    """
    d = Path(d)
    if not d.is_dir() or not any(d.glob("shard_*.json")):
        return []
    return list(load_shards(d).values())


def run_one(oid: str, scratch: Path, arms, dataset=None,
            keep: Path | None = None) -> dict:
    """Stage, build every arm, gate, then delete everything but the verdict -- and, with
    `keep`, the release arm's model dir (`core.arms.RELEASE_ARM`) at `<keep>/<oid>` when it
    loaded with colliders (the dataset export reads it instead of re-converting).
    ``dataset``: a source name or a `sources.base.Dataset`."""
    from simsure.sources import base as datasets
    from simsure.sim.records import git_commit

    ds = datasets.get(dataset)

    # Scratch is keyed by object, never by job index or worker slot: a job-index key
    # lets two concurrent processes share a path, and `rmtree(work)` then deletes the
    # other one's half-converted asset.
    scratch = scratch / oid
    src_root = scratch / "src"
    work = scratch / "work"
    out: dict = {"object_id": oid, "code_sha": git_commit()}
    t0 = time.time()
    keep_arms: tuple = ()
    if keep is not None:
        from simsure.core.arms import keep_subdir, release_arms
        keep_arms = release_arms()         # each non-main arm keeps under `_<arm>`
    try:
        src_root = ds.stage(oid, src_root)
    except Exception as e:                                          # noqa: BLE001
        out.update(staged=False, error=f"stage: {type(e).__name__}: {e}",
                   arms={a: {"arm": a, "outcome": "failed", "error": "not staged"}
                         for a in arms})
        return out
    out["staged"] = True
    try:
        out["arms"] = {}
        for a in arms:
            rec = out["arms"][a] = _record_arm(oid, a, src_root, work, ds.converter_for)
            if a in keep_arms and rec.get("name") and keeps_model(rec):
                try:
                    rec["kept_model"] = keep_model(work / rec["name"],
                                                   Path(keep) / keep_subdir(a) / oid)
                except OSError as e:
                    rec["kept_model_error"] = f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out["seconds"] = round(time.time() - t0, 2)
    return out


def _worker(args):
    """:func:`run_one` under the per-object budget (`parallel.wall_clock`): a blown
    budget or an exception is a record, never a raise."""
    from simsure.runner.parallel import Budget, wall_clock
    from simsure.sim.records import git_commit

    oid, scratch, arms, *rest = args
    dataset = rest[0] if rest else None
    keep = rest[1] if len(rest) > 1 else None
    budget = object_budget_s(arms)
    try:
        with wall_clock(budget):
            return run_one(oid, Path(scratch), arms, dataset, keep)
    except Budget as e:
        shutil.rmtree(Path(scratch) / oid, ignore_errors=True)
        return {"object_id": oid, "code_sha": git_commit(), "staged": True,
                "error": f"timeout: {e}",
                "arms": {a: {"arm": a, "outcome": "failed",
                             "error": f"TimeoutError: {e}"} for a in arms}}
    except Exception as e:                                          # noqa: BLE001
        return {"object_id": oid, "code_sha": git_commit(), "staged": False,
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()}


def main(argv: list[str] | None = None) -> int:
    """`simsure run <source> --tier static`: :func:`_worker` per object."""
    from simsure.runner import shards
    from simsure.sim.records import git_commit

    a = shards.parser("simsure run --tier static").parse_args(argv)
    arms = tuple(a.arms)

    def worker(oid: str, scratch: Path) -> dict:
        return _worker((oid, scratch, arms, a.source, a.keep_models))

    def died(oid: str, why: str) -> dict:
        return {"object_id": oid, "code_sha": git_commit(), "error": why, "worker_died": True}

    return shards.run(a, module="simsure.runner.static_run", worker=worker,
                      budget_s=object_budget_s(arms) * 1.5 + 900, died=died)


# The shard driver runs each object as `python -m <this module> --one ...`.
if __name__ == "__main__":
    raise SystemExit(main())
