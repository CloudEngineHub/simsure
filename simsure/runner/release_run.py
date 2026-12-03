"""`simsure refine --arm release` and `simsure finalize`: the source-registry side of the
per-asset release pipeline (`refine.release`) and of the post-release steps (`refine.finalize`).

`refine` sits below `sources` and `runner` in the import layers, so it never stages or
builds an arm itself; :class:`SourceBackend` does that here and is passed in.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Iterator

from simsure.runner import refine_one
from simsure.core.fileio import atomic_json


@contextlib.contextmanager
def _root_priors(source: str, oid: str, prior_dir: Path | None) -> Iterator[None]:
    """A source that reads its priors from `[sources.<name>] prior_root/<oid>/` whenever a
    converter asks (arm builds, friction stamp, range rebuild), never beside the staged
    object (`SourceSpec.priors_at_root`: Artiverse): for the block, a scratch root
    holding ``prior_dir``'s files."""
    from simsure.sources.base import spec
    if not spec(source).priors_at_root or prior_dir is None:
        yield
        return
    from simsure import config
    tmp = Path(tempfile.mkdtemp(prefix="simsure-priors-", dir=os.environ.get("TMPDIR")))
    try:
        root = refine_one.root_priors(oid, prior_dir, tmp)
        with config.overrides({f"sources.{source}.prior_root": root}):
            yield
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _copy_priors(root: Path, oid: str, prior_dir: Path | None, scratch: Path,
                 source: str) -> Path:
    """``root`` itself, or a scratch copy of ``<root>/<oid>`` with the released prior files
    beside it (staging may return a shared raw cache: never written). Artiverse: ``root``
    (its priors come from `prior_root`, :func:`_root_priors`)."""
    from simsure.sources.base import spec
    if prior_dir is None or spec(source).priors_at_root:
        return root
    dst = Path(scratch) / "staged_priors"
    shutil.rmtree(dst, ignore_errors=True)
    refine_one.copy_with_priors(Path(root) / oid, dst / oid, prior_dir)
    return dst


def rebuild_stage(source: str, object_id: str, scratch: Path, *,
                  prior_dir: Path | None = None, stage_dir: Path | None = None) -> tuple:
    """(src_root, oid, converter_for) for the range rebuild (`refine.finalize.rebuild`).

    Default: `sources.base.stage_for_rebuild` (the source's own stager). ``stage_dir``: an
    already staged `<stage_dir>/<oid>/`. ``prior_dir``: the asset's released prior files
    (`priors/` in the release) go beside the staged object (Artiverse: see
    :func:`_copy_priors`)."""
    from simsure.sources.base import spec, stage_for_rebuild
    if stage_dir is not None:
        if spec(source).catalog:                 # staged by oid, addressed by catalog key
            object_id = refine_one.grutopia_object(object_id, stage_dir).oid
        root = _copy_priors(Path(stage_dir), object_id, prior_dir, scratch, source)
        return root, object_id, spec(source).rebuild_converter_for
    root, oid, cfor = stage_for_rebuild({"source": source, "id": object_id}, Path(scratch))
    return _copy_priors(Path(root), oid, prior_dir, scratch, source), oid, cfor


class SourceBackend:
    """`refine.release.Backend` for one asset of a registry source (PhysX family incl.
    Objaverse art, Artiverse; a catalog source: :class:`CatalogBackend`)."""

    def __init__(self, source: str, oid: str, *, stage_dir: Path | None = None,
                 prior_dir: Path | None = None):
        from simsure.sources.base import spec
        self.source, self.oid = source, oid
        self.stamped = spec(source).stamped
        self.stage_dir = Path(stage_dir) if stage_dir is not None else None
        self.prior_dir = Path(prior_dir) if prior_dir is not None else None

    def refine_arm(self, arm: str, out: Path, *, static_only: bool = False):
        """Raises :class:`NotStaged` when the asset could not be staged: that is a missing
        input or a download error, not a verdict, so no `release.json` is written and
        `run` retries the asset."""
        out = Path(out)
        row = refine_one.refine(self.source, self.oid, arm, out, static_only=static_only,
                                stage_dir=self.stage_dir, prior_dir=self.prior_dir)
        st = json.loads((out / "static.json").read_text())
        if st.get("staged") is False:
            raise NotStaged(f"{self.source} {self.oid}: {st.get('error')}")
        dy = json.loads((out / "dyn.json").read_text()) if (out / "dyn.json").is_file() else {}
        return (st.get("arms") or {}).get(arm), (dy.get("arms") or {}).get(arm), row

    def converter(self, arm: str, work: Path):
        from simsure.sources.base import spec
        work = Path(work)
        # staged the way `refine_arm` stages it
        ds = refine_one._dataset(self.source, self.stage_dir)
        if self.prior_dir is not None and not spec(self.source).priors_at_root:
            root = refine_one._with_priors(self.stage_dir, self.oid, self.prior_dir, work, ds)
        else:
            root = self.stage_dir if self.stage_dir is not None else \
                Path(ds.stage(self.oid, work / "src"))
        return ds.converter_for(self.oid, arm, work / "out", root)

    def rebuild_stage(self, source: str, object_id: str, scratch: Path) -> tuple:
        return rebuild_stage(source, object_id, scratch, prior_dir=self.prior_dir,
                             stage_dir=self.stage_dir)


class CatalogBackend(SourceBackend):
    """:class:`SourceBackend` of a catalog source (`SourceSpec.catalog`: GRUtopia): the
    asset is a catalog key staged by oid, and each arm writes one nested `record.json`
    (`refine_one.refine_grutopia`)."""

    def refine_arm(self, arm: str, out: Path, *, static_only: bool = False):
        from simsure.core import verdict as V
        out = Path(out)
        row = refine_one.refine_grutopia(self.oid, arm, out, static_only=static_only,
                                         stage_dir=self.stage_dir, prior_dir=self.prior_dir)
        rec = json.loads((out / "record.json").read_text())
        if rec.get("stage_error"):
            raise NotStaged(f"{self.source} {self.oid}: {rec['stage_error']}")
        a = (rec.get("arms") or {}).get(arm)
        sa, da = V._split(a, True) if isinstance(a, dict) else (None, None)
        return sa, da, row

    def converter(self, arm: str, work: Path):
        # stage from the archive, or read the pre-staged cache
        from simsure import config
        from simsure.sources.base import spec
        from simsure.sources.grutopia import archive as ar
        from simsure.sources.grutopia.fetch import stage_object
        work = Path(work)
        o = refine_one.grutopia_object(self.oid, self.stage_dir)
        stage = refine_one.grutopia_stage(o, self.stage_dir, self.prior_dir, work)
        if stage is None:
            root = stage_object(o, work / "stage", src=ar.open_source(o.archive))
        else:
            with config.overrides({"sources.grutopia.stage_cache": stage}):
                root = stage_object(o, work / "stage", src=refine_one._NoArchive())
        return spec(self.source).converter_for(o.oid, arm, work / "out", root)


class NotStaged(RuntimeError):
    """The asset could not be staged (missing data, download error, unknown id)."""


def release(source: str, oid: str, out: Path, *, static_only: bool = False,
            stage_dir: Path | None = None, prior_dir: Path | None = None,
            joint_flags: Path | None = None) -> dict:
    """One asset through the composite release pipeline (`refine.release.run`; Objaverse
    rigid: `refine.release.run_rigid`)."""
    from simsure.refine import release as R
    from simsure.sources.base import activated, spec
    s = spec(source)
    if s.rigid:
        if static_only or joint_flags is not None:
            raise ValueError("objaverse_rigid: builds both tiers and has no v8 step; "
                             "--static-only and --joint-flags do not apply")
        return R.run_rigid(lambda arm, o: refine_one.refine_objaverse_rigid(
            oid, arm, o, stage_dir=stage_dir, prior_dir=prior_dir), oid, out)
    backend = CatalogBackend if s.catalog else SourceBackend
    be = backend(source, oid, stage_dir=stage_dir, prior_dir=prior_dir)
    with activated(source), _root_priors(source, oid, prior_dir):
        return R.run(be, out, joint_flags=joint_flags, static_only=static_only)


def asset_budget_s(source: str) -> int:
    """The `run` child's kill timer for one asset's pipeline: every arm's budget
    (`refine_one.arm_budget_s`), the final steps' (`[v8] one_timeout_s`), and 900 s for
    staging and the friction stamp. The tier budgets inside fire first and write
    `timeout:` records; this catches what they cannot interrupt (a hang in C code, the
    final steps)."""
    from simsure import config
    from simsure.refine import release as R
    from simsure.sources.base import spec
    arms = R.RIGID_ARMS if spec(source).rigid else (R.RELEASE_ARM, R.FALLBACK_ARM)
    return (sum(refine_one.arm_budget_s(source, a) for a in arms)
            + config.load().v8.one_timeout_s + 900)


def batch(source: str, ids: list[str], out: Path, *, shard: int = 0, of: int = 1,
          prior_root: Path | None = None, workers: int = 1) -> int:
    """`simsure run <source>` (`--tier release`): :func:`release` per asset of shard
    ``shard`` of ``of``, into `<out>/<key>/` (key = id with `/` -> `__`), the layout
    `simsure export <out>` reads. Each asset runs in its own child process
    (`parallel.run_objects`, ``workers`` at a time), killed past :func:`asset_budget_s`:
    a crash or a hang costs that asset, not the shard. An asset with a `release.json` is
    skipped (a re-run resumes); one whose child raised, died or was killed gets
    `<key>/error.json` and is retried by the next run. ``prior_root``: `<root>/<id>/`
    holds the asset's prior files and `joint_flags.json`."""
    import collections

    from simsure.runner import parallel
    from simsure.sources.base import spec
    rigid = spec(source).rigid
    n: collections.Counter = collections.Counter()
    todo = []
    for oid in ids[shard::of]:
        if (Path(out) / oid.replace("/", "__") / "release.json").is_file():
            n["done_before"] += 1
        else:
            todo.append(oid)

    def argv(oid: str, result: str) -> list[str]:
        a = [source, "--one", oid, "--out", str(Path(out) / oid.replace("/", "__")),
             "--result", result]
        pd = Path(prior_root) / oid if prior_root is not None else None
        if pd is not None and pd.is_dir():
            a += ["--prior-dir", str(pd)]
            if not rigid and (pd / "joint_flags.json").is_file():
                a += ["--joint-flags", str(pd / "joint_flags.json")]
        return a

    def died(oid: str, why: str) -> dict:
        return {"source": source, "id": oid, "outcome": "error", "error": why,
                "worker_died": True}

    # each child's scratch (`TMPDIR`) under one dir: a killed child's is removed too
    scratch = Path(tempfile.mkdtemp(prefix=f"simsure-run-s{shard}-",
                                    dir=os.environ.get("TMPDIR")))
    try:
        for rec in parallel.run_objects(todo, module="simsure.runner.release_run",
                                        argv_for=argv, workers=workers,
                                        timeout_s=asset_budget_s(source), fallback=died,
                                        env={"TMPDIR": str(scratch)}):
            oid = rec["id"]
            err = Path(out) / oid.replace("/", "__") / "error.json"
            n[rec.get("outcome")] += 1
            if rec.get("outcome") == "error":
                atomic_json(err, rec)
                print(f"{oid}: ERROR {rec['error'][-1500:]}", flush=True)
                continue
            err.unlink(missing_ok=True)
            v = rec.get("verdict_v8") or rec.get("verdict") or {}
            print(f"{oid}: {rec.get('outcome')} {v.get('ship_tier') or v.get('tier')}",
                  flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps(dict(n)))
    return 1 if n["error"] else 0


def main(argv: list[str] | None = None) -> int:
    """The `run` child (:func:`batch`): :func:`release` on one asset, its `release.json`
    row written to `--result`; an exception is an `error` row."""
    import argparse
    import traceback
    ap = argparse.ArgumentParser(description="one asset of `simsure run --tier release`")
    ap.add_argument("source")
    ap.add_argument("--one", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--prior-dir", type=Path)
    ap.add_argument("--joint-flags", type=Path)
    a = ap.parse_args(argv)
    try:
        rec = release(a.source, a.one, a.out, prior_dir=a.prior_dir,
                      joint_flags=a.joint_flags)
    except Exception:                                                  # noqa: BLE001
        rec = {"source": a.source, "id": a.one, "outcome": "error",
               "error": traceback.format_exc()[-1500:]}
    atomic_json(a.result, rec)
    return 0


def v8(model_dir: Path, source: str, oid: str, out: Path, *,
       joint_flags: Path | None = None, prior_dir: Path | None = None,
       stage_dir: Path | None = None, plan_row: Path | None = None,
       run: str | None = None, keep_work: bool = False) -> tuple[dict, dict | None]:
    """The post-release steps on one finished model (`refine.finalize`): (result, `v8_record` row).

    ``plan_row``: replay a batch plan row (`plan.jsonl`, with its paths pointing at local
    copies) instead of planning the asset here; the equivalence test uses it.
    The record goes to `<out>/records/<key>.json`."""
    from simsure.sources.base import activated, spec
    if spec(source).rigid:
        raise ValueError(f"{source}: no v8 step (its release is `simsure refine "
                         f"{source} <id> --arm release`)")
    with activated(source), _root_priors(source, oid, prior_dir):
        return _v8(model_dir, source, oid, out, joint_flags=joint_flags, prior_dir=prior_dir,
                   stage_dir=stage_dir, plan_row=plan_row, run=run, keep_work=keep_work)


def _refine_verdict(md: Path) -> tuple[str, dict] | None:
    """(arm, verdict) of ``md`` from the `simsure refine` out dir that released it:
    `<out>/model` of `--arm release` (`release.json`), or the model an `--arm <arm>` run
    releases (`summary.json`; `refine.release.shipped_model` of its records). None when
    ``md`` is no such model."""
    from simsure.core import verdict as V
    from simsure.refine.release import shipped_model
    for out in md.parents:                 # an Artiverse oid nests: `kept/<cat>/<src>/<id>`
        if (out / "release.json").is_file() and md == out / "model":
            rel = json.loads((out / "release.json").read_text())
            return rel.get("arm"), rel.get("verdict") or {}
        if not (out / "summary.json").is_file():
            continue
        arms = json.loads((out / "summary.json").read_text()).get("arms") or {}
        if len(arms) != 1:
            continue
        (arm, cell), = arms.items()
        if (out / "record.json").is_file():                  # GRUtopia: nested record
            a = (json.loads((out / "record.json").read_text()).get("arms") or {}).get(arm)
            sa, da = V._split(a, True) if isinstance(a, dict) else (None, None)
        else:
            sa, da = ((json.loads((out / f).read_text()).get("arms") or {}).get(arm)
                      if (out / f).is_file() else None for f in ("static.json", "dyn.json"))
        shipped, _ = shipped_model(sa, da)
        if shipped is not None and Path(shipped).resolve() == md:
            return arm, {**(cell.get("verdict") or {}), "profile": (sa or {}).get("profile")}
    return None


def _baseline(model_dir: Path, oid: str, out: Path) -> tuple[str | None, dict]:
    """(arm, old verdict) of a bare model dir, the reference the regression guard
    (`keep_released`) compares the final steps' result with: its `simsure refine` run's verdict
    (:func:`_refine_verdict`), else a re-test of the model itself (release arm)."""
    from simsure.refine import finalize as V
    md = Path(model_dir).resolve()
    got = _refine_verdict(md)
    if got is not None:
        arm, v = got
    else:
        arm = None
        work = Path(tempfile.mkdtemp(prefix="baseline-", dir=Path(out)))
        try:
            from simsure.core import progress
            progress.step("test the input model (the verdict the final steps guard)")
            v = V._safe_retest(md, work, "release_v6", oid, {})
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if v.get("error") or v.get("ship_tier") is None:
            raise RuntimeError(f"{md}: no verdict to guard the v8 steps with (no refine "
                               f"record beside it; re-test failed: {v.get('error')})")
    return arm, {**{k: v.get(k) for k in ("ship_tier", "accepted", "failure", "profile")},
                 "failed_gates": None}


def _v8(model_dir, source, oid, out, *, joint_flags, prior_dir, stage_dir, plan_row, run,
        keep_work) -> tuple[dict, dict | None]:
    from simsure.refine import finalize as V
    if plan_row is not None:
        e = json.loads(Path(plan_row).read_text())
    elif (Path(model_dir) / "asset.json").is_file():
        e = V.entry_for(model_dir, source, oid, joint_flags=joint_flags)
    else:
        V.refuse_finalized(Path(model_dir))          # before the baseline re-test runs
        Path(out).mkdir(parents=True, exist_ok=True)
        arm, old = _baseline(model_dir, oid, out)
        e = V.entry_for(model_dir, source, oid, joint_flags=joint_flags, arm=arm, old=old)

    def stage(src, object_id, scratch):
        return rebuild_stage(src, object_id, scratch, prior_dir=prior_dir, stage_dir=stage_dir)

    r = V.apply_one(e, out, stage=stage, keep_work=keep_work, **({"run": run} if run else {}))
    row = None
    if r.get("outcome") == "done":
        row = V.v8_record(r, e, out)
    elif r.get("outcome") == "untouched":
        row = V.untouched_row(r, e)
    if row is not None:
        atomic_json(Path(out) / "records" / f"{r['key']}.json", row)
    return r, row


# `batch` runs each asset as `python -m simsure.runner.release_run <source> --one ...`.
if __name__ == "__main__":
    raise SystemExit(main())
