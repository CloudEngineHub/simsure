"""`simsure refine <source> <id> --arm A`: build one asset at one arm, run both tiers, judge.

The same calls the batch runners make per object, under the same wall-clock budgets
(static tier `static_run._worker` with the kept model, dynamic tier `dynamic_run._worker`
with the per-joint sweep, release model and kept ship, then `verdict.summarize` =
`criteria.judge_object`). GRUtopia and Objaverse rigid get their runner's per-object
budget (:func:`arm_budget_s`). A blown budget is a `timeout:` record, never a raise.

Writes into ``out``: `static.json`, `dyn.json`, `summary.json` (the verdict row),
`kept/` (the static tier's model) and `kept_ships/` (multi-joint ship + release models).
"""
from __future__ import annotations

import os
import shutil
import stat
import tempfile
from pathlib import Path
from simsure.core.fileio import atomic_json
from simsure.core import progress

#: where each prior file goes in a staged object dir (the converter's own prior dir)
PRIOR_FILES = ("object_prior.json", "object_grounding.json", "object_travel.json")


def copy_with_priors(src: Path, dst: Path, prior_dir: Path) -> Path:
    """A writable copy of the object dir ``src`` at ``dst`` with the shipped prior files
    beside it. ``src`` may be read-only (a shared stage): file modes are not copied and
    every dir is made user-writable, so the priors can be written and the copy deleted."""
    shutil.copytree(src, dst, symlinks=False, copy_function=shutil.copyfile)
    for d, _, _ in os.walk(dst):
        os.chmod(d, stat.S_IMODE(os.stat(d).st_mode) | stat.S_IRWXU)
    for f in PRIOR_FILES:
        if (Path(prior_dir) / f).is_file():
            shutil.copyfile(Path(prior_dir) / f, Path(dst) / f)
    return Path(dst)


def _dataset(source: str, stage_dir: Path | None):
    """The source's runner `Dataset`; with ``stage_dir``, one that reads the pre-staged
    `<stage_dir>/<oid>/` instead of staging."""
    from simsure.sources import base
    ds = base.get(source)
    return base.staged_at(ds, stage_dir) if stage_dir is not None else ds


def _with_priors(stage_dir: Path | None, oid: str, prior_dir: Path, tmp: Path, ds) -> Path:
    """A scratch stage root holding the staged object with the shipped prior files beside
    it (the converter reads `<stage>/<oid>/object_prior.json` etc. as the release's own
    prior)."""
    src = Path(stage_dir) if stage_dir is not None else Path(ds.stage(oid, tmp / "src0"))
    dst = tmp / "staged"
    copy_with_priors(src / oid, dst / oid, prior_dir)
    return dst


def root_priors(oid: str, prior_dir: Path, tmp: Path) -> Path:
    """A scratch `[sources.<name>] prior_root` holding ``prior_dir``'s files as
    `<root>/<oid>/` (a `SourceSpec.priors_at_root` source, Artiverse, reads its priors
    there, never beside the source)."""
    d = Path(tmp) / "prior_root" / oid
    d.mkdir(parents=True, exist_ok=True)
    for f in PRIOR_FILES:
        if (Path(prior_dir) / f).is_file():
            shutil.copyfile(Path(prior_dir) / f, d / f)
    return Path(tmp) / "prior_root"


def arm_budget_s(source: str, arm: str) -> int:
    """One arm's wall clock for one asset, as `simsure run --tier static/dynamic` gives
    it: the static plus the dynamic tier's budget (PhysX family, Artiverse), else the
    source runner's per-object budget (`grutopia_run`, `objaverse_rigid_run`)."""
    import math
    from simsure.sources.base import spec
    s = spec(source)
    if s.catalog:
        from simsure.runner import grutopia_run
        return math.ceil(grutopia_run.object_budget_s([arm]))
    if s.rigid:
        from simsure.runner import objaverse_rigid_run
        return objaverse_rigid_run.OBJECT_BUDGET_S
    from simsure.runner import dynamic_run
    from simsure.verify.mujoco.static_tier import object_budget_s
    return object_budget_s((arm,)) + dynamic_run.object_budget_s((arm,))


def refine(source: str, oid: str, arm: str, out: Path, *, static_only: bool = False,
           stage_dir: Path | None = None, prior_dir: Path | None = None,
           perjoint: bool = True) -> dict:
    """One asset of a PhysX-family source or Artiverse at ``arm``. Returns the summary row."""
    from simsure import config
    from simsure.core import verdict as V
    from simsure.runner import dynamic_run, static_run
    from simsure.sources import base
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="simsure-refine-", dir=os.environ.get("TMPDIR")))
    try:
        over = {}
        at_root = base.spec(source).priors_at_root
        if prior_dir is not None and at_root:
            over[f"sources.{source}.prior_root"] = root_priors(oid, prior_dir, tmp)
        with base.activated(source), config.overrides(over):
            ds = _dataset(source, stage_dir)
            if prior_dir is not None and not at_root:
                ds = base.staged_at(ds, _with_priors(stage_dir, oid, prior_dir, tmp, ds))
            progress.step(oid, f"{arm}: build the model (colliders: CoACD) + static checks")
            st = static_run._worker((oid, tmp / "scratch_s", (arm,), ds, out / "kept"))
            atomic_json(out / "static.json", st)
            dy = None
            if not static_only:
                # `kept_ships/`: the kept ship/release models of a multi-joint object
                progress.step(oid, f"{arm}: dynamic checks (rollouts, per-joint sweep)")
                dy = dynamic_run._worker((oid, None, tmp / "scratch_d", (arm,), perjoint, ds,
                                          out / "kept_ships"))
                atomic_json(out / "dyn.json", dy)
        row = V.summarize(source, {oid: st}, {oid: dy} if dy is not None else {},
                          main_arm=arm)[0]
        atomic_json(out / "summary.json", row)
        return row
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class _NoArchive:
    """A GRUtopia source handle for a pre-staged object: the archive is never read."""

    def __getattr__(self, k):
        raise RuntimeError("grutopia: object not in the stage cache (archive read)")


def grutopia_object(key: str, stage_dir: Path | None):
    """The catalog row of ``key`` (catalog key or oid): from `<stage_dir>/catalog.json`
    (written by `simsure stage grutopia --out`) when there is one, else the GRScenes
    catalog."""
    from simsure.sources.grutopia import catalog as cat
    staged = Path(stage_dir) / cat.STAGED_CATALOG if stage_dir is not None else None
    return cat.find(key, staged if staged is not None and staged.is_file() else None)


def grutopia_stage(o, stage_dir: Path | None, prior_dir: Path | None, tmp: Path) -> Path | None:
    """The stage cache to read ``o`` from: ``stage_dir``, or with ``prior_dir`` a scratch
    copy of the staged `<oid>/` with the prior files beside it (as the PhysX family).
    Without ``stage_dir`` that copy is taken from the configured stage cache, staging
    into it (or into ``tmp``) on a miss."""
    if prior_dir is None:
        return stage_dir
    if stage_dir is None:
        from simsure.sources.grutopia.fetch import stage_object
        stage_dir = stage_object(o, Path(tmp) / "src0")    # reads the archive on a miss only
    return _with_priors(stage_dir, o.oid, prior_dir, tmp, None)


def refine_grutopia(key: str, arm: str, out: Path, *, static_only: bool = False,
                    stage_dir: Path | None = None, prior_dir: Path | None = None) -> dict:
    """One GRUtopia catalog object (`key` or oid): both tiers nested in one record."""
    from simsure import config
    from simsure.core import verdict as V
    from simsure.runner import grutopia_run as GC
    from simsure.runner.parallel import Budget, wall_clock
    from simsure.sources import base
    from simsure.sources.grutopia import archive as ar
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="simsure-refine-", dir=os.environ.get("TMPDIR")))
    try:
        o = grutopia_object(key, stage_dir)
        stage = grutopia_stage(o, stage_dir, prior_dir, tmp)
        over = {"sources.grutopia.stage_cache": Path(stage)} if stage is not None else {}
        with base.activated("grutopia"), config.overrides(over):
            src = _NoArchive() if stage is not None else ar.open_source(o.archive)
            progress.step(key, f"{arm}: build the model + static and dynamic checks")
            try:
                with wall_clock(arm_budget_s("grutopia", arm)):
                    rec = GC.run_one(o, [arm], src, dynamic_tier=not static_only,
                                     keep=False, keep_models=out / "kept", perjoint=True,
                                     keep_root=out / "kept_ships")
            except Budget as e:
                rec = GC._lost(o, [arm], f"timeout: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    atomic_json(out / "record.json", rec)
    row = V.summarize("grutopia", {o.key: rec}, {}, main_arm=arm, nested=True)[0]
    atomic_json(out / "summary.json", row)
    return row


def refine_objaverse_rigid(uid: str, arm: str, out: Path, *, stage_dir: Path | None = None,
                           prior_dir: Path | None = None) -> dict:
    """One Objaverse rigid object (`refine.rigid_package.build.g4_rigid`): its rigid package
    -> ``arm`` -> both tiers -> the export verdict.

    ``stage_dir``: a run root in the art_v2 layout (`work/<uid>/pkg_rigid/`, `route.json`,
    `object_prior.json`; `intake/routes.json`), as `simsure stage objaverse_rigid` writes;
    default `[sources.objaverse] work`. ``prior_dir``: prior files that replace the staged
    ones. Writes into ``out``: `g4.json` (the record, `release` = the verdict),
    `converted/<arm>/<uid>/` (the model) and `kept/<uid>/` (a verified/partial copy)."""
    from simsure.refine.rigid_package import build as B
    from simsure.runner.parallel import Budget, wall_clock
    from simsure.sources import base
    from simsure.sources.objaverse import rigid
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(stage_dir) if stage_dir is not None else rigid.run_root()
    if not rigid.is_staged(uid, root):
        raise FileNotFoundError(f"objaverse_rigid {uid}: no rigid package under {root}/work "
                                "(simsure stage objaverse_rigid)")
    tmp = Path(tempfile.mkdtemp(prefix="simsure-refine-", dir=os.environ.get("TMPDIR")))
    try:
        pdir = None
        if prior_dir is not None:
            pdir = copy_with_priors(rigid.work(uid, root), tmp / "priors", prior_dir)
        progress.step(uid, f"{arm}: build the rigid model + static and dynamic checks")
        with base.activated("objaverse_rigid"), \
                wall_clock(arm_budget_s("objaverse_rigid", arm)):
            return B.g4_rigid(uid, root, out / "converted", arm=arm,
                              keep_dir=out / "kept" / uid, record_path=out / "g4.json",
                              prior_dir=pdir)
    except Budget as e:
        res = {"uid": uid, "rigid": True, "arm": arm, "ok": False, "why": f"timeout: {e}"}
        atomic_json(out / "g4.json", res)
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
