"""`simsure run --tier dynamic`: the dynamic tier (rollouts, per-joint sweep, release model)
over an id list, sharded. Per object (:func:`run_one`): stage, convert in every arm, run
the battery (`verify.mujoco.dynamic.run_asset`) and the per-joint block
(`refine.multijoint.perjoint_and_a5`) under a wall-clock budget
(:func:`_worker`). The source registry lives here, above verify: the converter is
handed down as ``cfor``."""
from __future__ import annotations

import shutil
import time
import traceback
from pathlib import Path

from simsure.core.arms import probe_kwargs
from simsure.core.readings import a3_class
from simsure.refine.multijoint import perjoint_and_a5
from simsure.sim import records, restpose
from simsure.verify.mujoco.dynamic import profile_record, run_asset


def run_one(oid: str, stratum: str, scratch: Path, arms, *,
            perjoint: bool = True,
            dataset=None, keep_root: Path | None = None) -> dict:
    """Every gate on one object, in every arm — per asset AND per joint.

    ``perjoint`` is on by default. `pick_target` still names the joint the per-asset
    gates and the clips use, because it names the joint a person cares about; the sweep
    is the unbiased denominator beside it. The two are recorded in separate blocks and
    must never share a table. The sweep runs only on multi-articulation objects; it
    builds the object once per arm (+ one variant per articulation) and has no cap:
    every joint is driven or listed as a failed build. ``dataset``: a source name or a
    `sources.base.Dataset`. ``keep_root``: where the release arm's ship and release
    models are kept (`release_model.keep_ship`; None = not kept).
    """
    from simsure.sources import base as datasets

    ds = datasets.get(dataset)

    # Scratch is keyed by object, never by job index or worker slot: a job-index key
    # lets two concurrent processes share a path, and `rmtree(work)` then deletes the
    # other one's half-converted asset.
    scratch = scratch / oid
    src_root, work = scratch / "src", scratch / "work"
    # `code_sha` as the static tier writes it: which code measured it
    out: dict = {"object_id": oid, "code_sha": records.git_commit(), "stratum": stratum,
                 "source": ds.name, "arms": {}}
    t0 = time.time()
    # Raw staging is cached across runs (`fetch.stage_object`): the archive is immutable
    # and keyed by object id. `src_root` becomes the cache root on a hit, so the
    # `rmtree(scratch)` below does not take the staged copy with it.
    out["raw_cache_hit"] = ds.is_staged(oid)
    try:
        src_root = ds.stage(oid, src_root)
    except Exception as e:                                          # noqa: BLE001
        out["error"] = f"stage: {type(e).__name__}: {e}"
        return out
    try:
        for arm in arms:
            r: dict = {"arm": arm}
            try:
                # There is no frame-verify arm: picking the frame candidate that settled
                # and then scoring it on settling would be a tautology.
                info = ds.converter_for(oid, arm, work, src_root).run()
                d = work / info["name"]
                r["articulated"] = bool(info.get("target_joint"))
                r["total_mass_kg"] = info.get("total_mass_kg")
                # What this arm letter means. `static_run._merge_shards` refuses a
                # directory holding two ladders by comparing each arm's repair set, so
                # the dynamic record must carry `repairs` too; otherwise shards from two
                # ladder orders would merge into one table. `test_shard_merge.py`
                # checks the refusal.
                r["repairs"] = info.get("repairs")
                r["ladder_order"] = info.get("ladder_order")
                # Same reason as `static_tier._record_arm`: what the reader declined to
                # build, so "declared but unbuildable" is countable in the A6/A8 numbers.
                r["source"] = info.get("source") or ds.name
                # record schema (`sim.records`): what reproduces this verdict
                # (MuJoCo, model + mesh hashes, commit, dataset) and every contact
                # exclusion as named body pairs, so `exclude` is never invisible.
                r["provenance"] = records.provenance(d / "model.xml", source=ds.name)
                try:
                    import mujoco as _mj
                    r["contact_exclusions"] = records.contact_exclusions(
                        _mj.MjModel.from_xml_path(str(d / "model.xml")))
                except Exception as e:                              # noqa: BLE001
                    r["contact_exclusions"] = {"error": f"{type(e).__name__}: {e}"}
                r["source_adapt"] = info.get("source_adapt")
                r["source_origin"] = info.get("source_origin")
                r["declared_mass_kg"] = info.get("declared_mass_kg")
                # repair provenance, so a rollout delta can be tied to the repair that
                # actually fired on that asset rather than to the arm it ran in
                r["handle_source"] = info.get("handle_source")
                r["hollow_verified"] = info.get("hollow_verified")
                r["leaf_carcass_contact"] = info.get("leaf_carcass_contact")
                # what the rest-pose step did (`convert_info.rest_pose`)
                rf = restpose.record_fields(info)
                for k in ("rest_pose_applied", "rest_tilt_before", "rest_tilt_after",
                          "rest_rotation_deg"):
                    r[k] = rf[k]
                # Which sign opens the leaf. `axis_flipped` in the A8 record says the
                # probe had to reverse it; this says which way the converter chose in the
                # first place, and without both a flip cannot be told from an
                # already-correct guess.
                r["axis_sign"] = info.get("axis_sign")
                # The scratch dir is deleted in the `finally` below, so a field not
                # copied here does not survive the run. `range_role` matters most: a
                # `spinner_unbounded` joint is a wheel, which has no open state, and an
                # A6/A8 rate that counts it as "did not open" is counting a correctly
                # annotated mechanism as a defect.
                r["range_role"] = info.get("range_role")
                r["range_widened"] = info.get("range_widened")
                r["n_articulations"] = info.get("n_articulations")
                r["n_dof_trials"] = info.get("n_dof_trials")
                r["target_chain_dofs"] = info.get("target_chain_dofs")
                r["target_chain_dof_index"] = info.get("target_chain_dof_index")
                r["target_priority_rank"] = info.get("target_priority_rank")
                r["cavity_filled"] = len(info.get("cavity_filled") or [])
                # Parts that blew the CoACD wall-clock budget and got a convex hull.
                # Countable like `cavity_filled`, and for the same reason: the asset is
                # not the one its arm claims. `carcass` matters most: a hulled carcass
                # has no cavity left, so its leaf jams.
                # Prior size: whether the prior set the metric scale and how far it
                # disagreed with the declared height. Lifted here because convert_info.json
                # is deleted with the scratch dir.
                vs = info.get("vlm_size") or {}
                r["vlm_size_used"] = bool(vs.get("used"))
                r["vlm_size_ratio"] = vs.get("ratio")
                # ...and whether the prior moved any part's mass. Without it a dynamic
                # delta at the prior's rung cannot be told from noise: the arm says the
                # rung was on, this says it found something to change.
                #
                # `_n`, not `vlm_prior_parts`: the static record keeps that name for the
                # list, and one name must not mean a list in one tier and a count in another.
                r["vlm_prior_parts_n"] = len(info.get("vlm_prior_parts") or [])
                r["vlm_prior_rejected_n"] = len(info.get("vlm_prior_rejected") or [])
                to = info.get("coacd_timeouts") or []
                r["coacd_timeouts"] = len(to)
                r["coacd_timeouts_carcass"] = sum(1 for t in to if t.get("carcass"))
                # `hollow`: was the leaf carve kept, its cover, and why not
                # (convert_info.json is deleted with the scratch dir).
                r["leaf_carve"] = info.get("leaf_carve")
                # S10: count and both directions. See `static_tier._record_arm`: the decomposed
                # volume can land either side of the whole-part hull, so a count alone
                # cannot distinguish inert from lighter from heavier.
                cv = info.get("coacd_volume_parts") or []
                r["coacd_volume_parts"] = len(cv)
                r["coacd_volume_lighter"] = sum(
                    1 for c in cv
                    if isinstance(c.get("ratio"), (int, float)) and c["ratio"] < 1.0)
                r["coacd_volume_heavier"] = sum(
                    1 for c in cv
                    if isinstance(c.get("ratio"), (int, float)) and c["ratio"] > 1.0)
                # the volume diagnostic, aggregated — the scratch dir is deleted below,
                # so anything not lifted here does not survive the run
                from collections import Counter as _C
                vts = info.get("volume_terms") or []
                r["volume_binds"] = dict(_C(v.get("binds") for v in vts if v.get("binds")))
                r["volume_terms_n"] = len(vts)
                # A3's verdict is class-dependent, so the class goes on the record:
                # `stratum` at the top level is the sample bucket (`furniture_like`),
                # a different vocabulary from the taxonomy's (`furniture-like`), and
                # only the category resolves a `domain` at all.
                r["tax_stratum"], r["domain"] = a3_class(
                    info.get("category"), stratum, r["articulated"],
                    # `name` is keyword on purpose: with `a3_class(stratum=stratum)`
                    # callers, a new positional would turn a bucket string into a name.
                    name=info.get("object_name"))
                r.update(run_asset(d, r["articulated"], stratum=r["tax_stratum"],
                                   domain=r["domain"], probe_kw=probe_kwargs(arm),
                                   profile=profile_record(d, info)))
                perjoint_and_a5(r, oid, arm, work / "_perjoint", src_root,
                                dataset=ds.name, perjoint=perjoint,
                                keep_root=keep_root, cfor=ds.converter_for)
            except Exception as e:                                  # noqa: BLE001
                r["error"] = f"{type(e).__name__}: {e}"
            out["arms"][arm] = r
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out["seconds"] = round(time.time() - t0, 2)
    return out


#: Per-arm wall-clock allowance for one object in this tier, and the floor for a
#: one-arm run. See `object_budget_s` for where both numbers come from: the measured
#: per-object time of a verification run, not the CoACD per-convert budget.
PER_ARM_BUDGET_S = 225


DYN_BUDGET_FLOOR_S = 900


def object_budget_s(arms) -> int:
    """Per-object wall-clock budget, scaled by how much work an object actually implies.

    A SIGALRM inside the worker turns an object that runs long into a recorded `timeout:`
    row with a per-arm reason, as the static tier does. Without it the only guard is the
    parent's `kill_after`, whose row (`worker died (SIGKILL ...)`) names no cause.

    Not derived from the convert budget (`run.budgets.convert_s`, per convert): this tier
    does one convert per DOF trial per arm, so any multiple of it is too long to bind.
    Instead it is set from measured per-object times (on a 500-object verification run the
    16-arm ladder took median 208 s, max 2,265 s): `PER_ARM_BUDGET_S` * 16 = 3,600 s is
    ~1.6x that max. The floor covers one-arm runs, where a single cold CoACD arm (no hull
    cache) is the expensive case.

    `run.budgets.dyn_s` (`SIMSURE_RUN_BUDGETS_DYN_S`) overrides outright, for a deliberately
    generous re-run of objects this screens out.
    """
    from simsure import config as _config
    env = _config.load().run.budgets.dyn_s         # env: SIMSURE_RUN_BUDGETS_DYN_S
    if env is not None:
        return int(env)
    return max(DYN_BUDGET_FLOOR_S, PER_ARM_BUDGET_S * len(tuple(arms)))


def _worker(args):
    """:func:`run_one` under the per-object budget (`parallel.wall_clock`): a blown
    budget or an exception is a record, never a raise."""
    from simsure.runner.parallel import Budget, wall_clock

    # `*rest` carries the dataset and the keep root, so a 5-tuple caller still works.
    oid, stratum, scratch, arms, perjoint, *rest = args
    dataset = rest[0] if rest else None
    keep_root = rest[1] if len(rest) > 1 else None
    budget = object_budget_s(arms)
    try:
        with wall_clock(budget):
            return run_one(oid, stratum, Path(scratch), arms, perjoint=perjoint,
                           dataset=dataset, keep_root=keep_root)
    except Budget as e:
        # A skipped object with a reason is data; a shard that dies is a hole. Every arm
        # gets an explicit error so `arms_evaluated` counts it as attempted-and-failed,
        # the same shape `static_run._worker` writes.
        shutil.rmtree(Path(scratch) / oid, ignore_errors=True)
        return {"object_id": oid, "code_sha": records.git_commit(), "stratum": stratum,
                "staged": True,
                "error": f"timeout: {e}", "budget_exceeded": True,
                "arms": {a: {"arm": a, "outcome": "failed",
                             "error": f"TimeoutError: {e}"} for a in arms}}
    except Exception as e:                                          # noqa: BLE001
        return {"object_id": oid, "code_sha": records.git_commit(), "stratum": stratum,
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()}


def main(argv: list[str] | None = None) -> int:
    from simsure.runner import shards
    from simsure.sim.records import git_commit

    a = shards.parser(__doc__.splitlines()[0]).parse_args(argv)
    arms = tuple(a.arms)

    def worker(oid: str, scratch: Path) -> dict:
        from simsure import config
        # no stratified sample here: the category decides A3's class (stratum None);
        # the ship/release models are kept under `[run] keep_models`
        return _worker((oid, None, scratch, arms, not a.no_perjoint, a.source,
                        config.load().run.keep_models))

    def died(oid: str, why: str) -> dict:
        return {"object_id": oid, "code_sha": git_commit(), "stratum": None,
                "error": why, "worker_died": True}

    return shards.run(a, module="simsure.runner.dynamic_run", worker=worker,
                      budget_s=object_budget_s(arms) * 1.5 + 900, died=died)


# The shard driver runs each object as `python -m <this module> --one ...`.
if __name__ == "__main__":
    raise SystemExit(main())
