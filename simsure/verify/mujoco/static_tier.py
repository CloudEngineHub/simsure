"""Static tier: build one object in one arm, check that it loads, and run the static gates.

Loading and the static battery run together because the expensive part (staging and
converting the object) is shared. The driver (`runner.static_run`) stages each object
into scratch, converts it in each arm, gates it, and deletes the scratch dir, so only
the JSON record survives. That is why :func:`_record_arm` copies every converter field
a report needs into the record.

Three load outcomes:

``loaded``               compiles and ``mj_forward`` runs, with nothing we had to
                         decide for the source.
``loaded-with-caveat``   compiles, but only because we resolved an ambiguity the source
                         data left open. In practice that is the scale convention: the
                         declared ``dimension`` disagrees with the mesh aspect, so we
                         scale uniformly by declared height and absorb the error into
                         width/depth. The residual (``aspect_err``) is recorded. Caveated
                         objects count as loaded, but reports give the caveated fraction.
``failed``               MuJoCo refuses the model, or the build raised or timed out.

This module does not repair: a part that makes MuJoCo refuse the model is recorded as
a failure of the asset.

    simsure run <source> --tier static --ids ids.txt --shard 3 --of 72 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import os
import shutil
import time
from collections import Counter
from pathlib import Path

from simsure.core import gate_docs
from simsure.core import profiles as _profiles
from simsure.sim import restpose

#: Wall-clock budget per object, all arms together. "Did not build within budget" is a
#: result, not a crash: without it, one pathological object can use up a whole shard
#: and get OOM-killed, taking the rest of the shard with it.
#:
#: SIGALRM interrupts Python, so it catches a runaway loop or a pathological convert; it
#: cannot preempt a single hung call inside MuJoCo or CoACD's C code. The shard
#: checkpoint every 10 objects is the backstop for that case.
OBJECT_BUDGET_S = 300
#: Budget for arms that run CoACD. A vanilla object takes about 2 s, a CoACD object
#: about 340 s (median), so the 300 s budget would cut off normal objects there. The
#: budget must be a multiple of the arm's own cost.
#:
#: Both budgets are overridable from config, because a budget depends on the machine
#: and the arm. It also depends on `--workers`: under CPU contention objects run much
#: slower, so a timeout at a high worker count is not proof of a pathological asset.
#: Raise the budget or lower the worker count.
CONVERT_BUDGET_S = 3600


def object_budget_s(arms) -> int:
    """Per-object wall-clock budget for a run over `arms`, set by the slowest arm.

    Config is read here rather than at import, so a test can set a budget without
    reloading the module.
    """
    from simsure.core.arms import uses_coacd
    from simsure import config as _config
    b = _config.load().run.budgets
    if any(uses_coacd(a) for a in tuple(arms)):
        return int(b.convert_s)
    return int(b.object_s)

from simsure.core.thresholds import CAVEAT_ASPECT_ERR  # noqa: F401  (re-exported)
#: thresholds the sensitivity curve is reported at, so the reader can pick their own
CAVEAT_SWEEP = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)

#: Note printed in run summaries: `aspect_err` is the residual of the declared
#: dimensions against the mesh in the single Y-up (glTF) frame, not a search over
#: candidate up-axes, so its caveat rate is not comparable to residuals computed the
#: other way. `summarise` puts it in the summary and `_md` prints it.
CAVEAT_REBASELINE_NOTE = (
    "`aspect_err` changed MEANING in v4 and kept its name: it is now the **Y-up "
    "residual** (one frame, `convert.py:_frame_gltf`), where up to v3 it was the "
    "residual of the aspect SEARCH over several candidate up-axes. The caveat "
    "threshold is untouched at {thr:g}, so **this rate re-baselines with no gate "
    "changed** — it is not a regression and it is not comparable to the v3 figure. "
    "See `docs/archived_plans/physxverse_v4_plan.md` §2, trap 7.")

#: What the converter says `aspect_err` means, when it says anything. `unspecified`
#: when the converter does not write `aspect_err_kind`; the note above is printed
#: either way.
ASPECT_ERR_KIND_UNKNOWN = "unspecified"


def _record_arm(oid: str, arm: str, src_root: Path, work: Path,
                converter_for=None) -> dict:
    """Convert + compile + statically gate one object in one arm. ``converter_for`` = the
    source's (`sources.base.get(name).converter_for`), INJECTED: verify imports neither
    the source registry nor the refiner."""
    from simsure.core import profiles
    from simsure.verify.mujoco.profile_run import run_profile

    rec: dict = {"arm": arm}
    t0 = time.time()
    try:
        info = converter_for(oid, arm, work, src_root).run()
    except Exception as e:                                          # noqa: BLE001
        rec.update(outcome="failed", error=f"{type(e).__name__}: {e}",
                   seconds=round(time.time() - t0, 2))
        return rec

    asset_dir = work / info["name"]
    axes = info.get("axes") or {}
    # `None` means the source declared no dimension, which is not the same as "declared
    # one and it fitted perfectly" (Artiverse declares none for any object; storing 0.0
    # would read as a perfect scale fit). The caveat decision treats "no declaration"
    # as "no caveat", but the record keeps the distinction and `_quantiles` skips None.
    raw_err = axes.get("aspect_err")
    err = float(raw_err or 0.0)
    rec.update(
        outcome="loaded-with-caveat" if err > CAVEAT_ASPECT_ERR else "loaded",
        caveats=(["scale_convention"] if err > CAVEAT_ASPECT_ERR else []),
        aspect_err=None if raw_err is None else round(err, 4),
        # which residual this is (see `CAVEAT_REBASELINE_NOTE`), stored per record so
        # residuals of different kinds are never pooled
        aspect_err_kind=axes.get("aspect_err_kind") or ASPECT_ERR_KIND_UNKNOWN,
        name=info["name"],
        # which source release; the merge guard that refuses a directory holding two
        # releases reads this field
        source=info.get("source"),
        # the source reader's own losses, as counts (see `Converter.source_adapt`): the
        # gap between declared and buildable articulation starts in the reader
        source_adapt=info.get("source_adapt"),
        # upstream provenance (`{dataset, original_id}`), so a record from an aggregate
        # source (UniPhys) can be joined to other records for the same mesh
        source_origin=info.get("source_origin"),
        declared_mass_kg=info.get("declared_mass_kg"),
        kinematics=info.get("kinematics", "articulated"),
        height_m=round(float(info.get("height_m") or 0.0), 4),
        total_mass_kg=info.get("total_mass_kg"),
        masses_kg=info.get("masses_kg"),
        collision_hulls=info.get("collision_hulls"),
        degenerate_parts=len(info.get("degenerate_parts") or []),
        n_notes=len(info.get("notes") or []),
        # the notes themselves (capped): what the converter decided, for the run summary
        notes=[str(n)[:200] for n in (info.get("notes") or [])[:20]],
        # per-part mass build (solid / shell) and who chose it, as counts
        mass_build=dict(Counter(
            f"{v.get('build')}:{v.get('from')}"
            for v in (info.get("mass_build_parts") or {}).values())),
        # where each part's density came from: source / material / vlm_mass
        mass_source=dict(Counter(
            v.get("from") for v in (info.get("mass_source_parts") or {}).values())),
        # the scale: `vlm_size.used` = the prior's height set it (no declared size)
        vlm_size=info.get("vlm_size"),
        # which repairs this arm applied, so a gain can be attributed to a repair that
        # actually ran on those assets
        repairs=info.get("repairs"),
        # ...and the step list the arm name refers to: `repairs` says what this arm
        # is, `ladder_order` names the ordered list of refinement steps
        ladder_order=info.get("ladder_order"),
        collider_kind=info.get("collider_kind"),
        handle_source=info.get("handle_source"),
        hollow_verified=info.get("hollow_verified"),
        leaf_carcass_contact=info.get("leaf_carcass_contact"),
        # what the rest-pose step did (`convert_info.rest_pose`; None = step off)
        **restpose.record_fields(info),
        # measured at convert time on the model BEFORE the contact excludes go in, so
        # unlike the dynamic tier's G2 it can actually see leaf-into-carcass overlap
        self_penetration_mm=(info.get("self_penetration") or {}).get(
            "max_penetration_mm"),
        # Cavity census, range repairs and per-joint denominators. Counts, not payloads:
        # the per-part lists can run to dozens of entries per object, and there is one
        # record per object per arm.
        cavity_filled=len(info.get("cavity_filled") or []),
        cavity_worst_fill=max((c.get("fill") or 0.0)
                              for c in (info.get("cavity_filled") or [{}])) or None,
        adaptive_refined=len(info.get("adaptive_refined") or []),
        # the `coacd_volume` repair. Count and direction: the decomposed volume can come out
        # either side of the whole-part hull (CoACD's preprocess remesh can extend past
        # the source surface), so a scorer that sees only a count cannot tell "did
        # nothing" from "made things lighter" from "made things heavier".
        coacd_volume_parts=len(info.get("coacd_volume_parts") or []),
        coacd_volume_median_ratio=_median(
            [c.get("ratio") for c in (info.get("coacd_volume_parts") or [])
             if isinstance(c.get("ratio"), (int, float))]) or None,
        coacd_volume_lighter=sum(
            1 for c in (info.get("coacd_volume_parts") or [])
            if isinstance(c.get("ratio"), (int, float)) and c["ratio"] < 1.0),
        coacd_volume_heavier=sum(
            1 for c in (info.get("coacd_volume_parts") or [])
            if isinstance(c.get("ratio"), (int, float)) and c["ratio"] > 1.0),
        # The per-part volume diagnostic, aggregated: a mass question needs which term
        # bound and how far apart the readings were, not every per-part number.
        volume_binds=dict(Counter(
            v.get("binds") for v in (info.get("volume_terms") or []) if v.get("binds"))),
        volume_hull_over_coacd=_median(
            [v.get("hull_over_coacd") for v in (info.get("volume_terms") or [])
             if isinstance(v.get("hull_over_coacd"), (int, float))]) or None,
        volume_area_ratio_p90=_quantiles(
            [v.get("area_ratio") for v in (info.get("volume_terms") or [])
             if isinstance(v.get("area_ratio"), (int, float))]).get("p90"),
        volume_terms_n=len(info.get("volume_terms") or []),
        # which range a limitless `continuous` joint ended up with, and who chose
        # it. `spinner_unbounded` is the exemption flag: a wheel has no open state, so
        # a scorer must drop it from the denominator rather than fail it.
        range_role=info.get("range_role"),
        # the widened range, when a declared one was too small to count as opening
        range_widened=info.get("range_widened"),
        # which sign opens the leaf: -1.0 means the axis was flipped because the
        # declared travel was negative
        axis_sign=info.get("axis_sign"),
        # per-joint denominators, and which axis of a chain this build drove
        n_articulations=info.get("n_articulations"),
        n_dof_trials=info.get("n_dof_trials"),
        target_chain_dofs=info.get("target_chain_dofs"),
        target_chain_dof_index=info.get("target_chain_dof_index"),
        target_priority_rank=info.get("target_priority_rank"),
        target_joint_range=info.get("target_joint_range"),
    )
    try:
        r = run_profile(asset_dir)
        rec["profile"] = r["profile"]
        # Three different facts could be called "grounding": A1b's `free`/`welded`
        # (`run_profile`'s `base_attachment`), the converter's `grounding: "freejoint"`
        # on rigid objects, and the pose class (`standing`/`unposed`/`mounted`/`unknown`,
        # from the VLM prior). Each gets its own key: the attachment is stored as
        # `grounding_attachment`, the pose as `grounding_class`. Reading
        # `info["grounding"]` for the pose would return "freejoint" on every object.
        rec["grounding_attachment"] = r.get("base_attachment")
        # per-joint resistance sizing from the damping/frictionloss repairs
        rec["joint_resistance"] = info.get("joint_resistance") or []
        rec["vlm_prior_parts"] = info.get("vlm_prior_parts") or []
        # priors the VLM-prior repair declined; without this a rejection looks the same
        # as a prior that was never offered
        rec["vlm_prior_rejected"] = info.get("vlm_prior_rejected") or []
        # the source-collider arm's denominator: parts whose source has no collider
        rec["shipped_collider_missing"] = info.get("shipped_collider_missing") or []
        rec["shipped_collider_full_coverage"] = info.get("shipped_collider_full_coverage")
        rec["grounding_class"] = info.get(_profiles.GROUNDING_KEY)
        rec["grounding_source"] = info.get(_profiles.GROUNDING_SOURCE_KEY)
        # which STORE the prior was read from (`release` / `prior_root` / `none`):
        # grounding_source says who answered, this says where the file was
        rec["prior_source"] = info.get("prior_source")
        rec["static_gates_passed"] = r["static_gates_passed"]
        rec["failed_gates"] = r["failed_gates"]
        rec["gates"] = {k: v["status"] for k, v in r["gates"].items()}
        if errs := _profiles.error_text(r["gates"]):
            rec["error_text"] = errs
        # The diagnostics too. Whether a check gates depends on the profile (G5, the
        # collider budget, is diagnostic for `Rigid-Prop` and `Articulated-Free` but
        # gating for `Articulated-Fixed`), so storing them lets a record be re-scored
        # under another profile without a re-run.
        rec["diagnostics"] = {k: v["status"] for k, v in (r.get("diagnostics") or {}).items()}
        rec["coverage"] = r["coverage"]
        # G7's reading, so a stored record can be re-judged when the wafer rule changes
        # (wafers on a leaf that opens are excused, see `criteria`)
        rec["g7"] = _profiles.g7_reading(r)
        m2 = r["findings"].get("M2") or {}
        rec["m2_value"] = m2.get("value")
        det = m2.get("detail") or {}
        # why the body was impossible, and against which bracket, so a stored failure
        # can be re-scored when the bracket changes
        if det.get("physically_impossible"):
            rec["m2_impossible"] = det["physically_impossible"]
        # ...and M2's other clause, visual geometry carrying mass, so a stored failure
        # says which clause fired
        if det.get("visual_geoms_carry_mass"):
            rec["m2_visual_leak"] = det["visual_geoms_carry_mass"]
    except Exception as e:                                          # noqa: BLE001
        rec["gate_error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def _quantiles(xs) -> dict:
    """median / p90 / p99 / max of the declared-vs-mesh aspect residual."""
    v = sorted(float(x) for x in xs if x is not None)
    if not v:
        return {}

    def q(p: float) -> float:
        return round(v[min(len(v) - 1, int(p * len(v)))], 4)

    return {"n": len(v), "median": q(0.5), "p90": q(0.9), "p99": q(0.99),
            "max": round(v[-1], 4)}


def _median(xs: list[float]) -> float:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return 0.0
    n = len(xs)
    return round(xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2, 2)


def keeps_model(rec: dict) -> bool:
    """Keep this arm's model? Yes unless the export would call it `failed`: it loaded and
    has colliders (`criteria.judge` tiers `verified`/`partial` differ only in rollout bars)."""
    from simsure.core import criteria
    f = criteria.static_flags(rec)
    return bool(f and f[0] and f[1])


def keep_model(asset_dir: Path, dst: Path) -> str:
    """Copy one converted model dir to `dst` (tmp + rename, so a crash leaves no half copy)."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(asset_dir, tmp)
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(tmp, dst)
    return str(dst)


def kept_models_dir(flag: str | None, out: Path) -> Path | None:
    """`--keep-models` as given, else `<config run.keep_models>/<run name>`, else off.
    `none` turns it off."""
    if flag:
        return None if flag.lower() == "none" else Path(flag)
    from simsure import config as _config
    root = _config.load().run.keep_models
    return Path(root) / Path(out).name if root else None
