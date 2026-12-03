"""The per-joint block of a dynamic record: A5 readings and the kept models.

`refine.multijoint.perjoint_and_a5` builds and sweeps a multi-joint object and calls
:func:`a5_block`. :func:`keep_ship` keeps the all-joints model (`ship/`) and the release
model (`release/`) for the export.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from simsure.core.arms import ship_label


# --- per joint: a different denominator from the per-asset gates -------------------

#: Per-joint row fields kept per driven joint. `outcome` / `opens_flipped` /
#: `small_travel` are the deciding drive's, `A4_rezero` / `N1_ok` its readings.
PERJOINT_KEEP = ("articulation", "joint", "source_name", "articulates", "decided_by",
                 "outcome", "opens_flipped", "small_travel", "open_fraction", "A8b",
                 "A6b", "k_open", "spinner", "continuous", "locked", "needed_sequence",
                 "blocked_by", "A4_rezero", "A4_pen_growth_mm", "N1_ok",
                 "joint_direction_pick", "matched_by", "problems", "error", "A5")


#: The per-joint block's summary keys. They must never appear beside the per-asset
#: counters: the two have different denominators.
PERJOINT_SUMMARY_KEYS = (
    "joints_probed", "joints_articulating", "joint_articulation_rate",
    "joints_needed_sequence", "joints_spinner_or_continuous",
    "joints_spinner_or_continuous_articulating", "joints_failed_build",
    "joints_a4_not_rezeroed", "joints_n1_failed", "joint_outcomes",
    "objects_swept", "objects_any_joint", "objects_selected_joint",
    "objects_selected_missing", "denominator",
)


def compact_perjoint(sweep: dict) -> dict:
    """One object's per-joint sweep, trimmed for the corpus record (:data:`PERJOINT_KEEP`
    per joint; every count and the failed builds kept)."""
    if not isinstance(sweep, dict):
        return {}
    out = {k: v for k, v in sweep.items() if k != "joints"}
    out["joints"] = [{k: j.get(k) for k in PERJOINT_KEEP if k in j}
                     for j in (sweep.get("joints") or [])]
    # named on the record, not only in a report caption: a rate whose denominator has
    # to be looked up somewhere else is a rate that will be quoted against the wrong one
    out["denominator"] = ("driven joints with an open state on this object (NOT assets; "
                          "spinners/continuous and failed builds counted apart)")
    return out


def a5_block(arm_rec: dict, perjoint: bool = True) -> dict:
    """A5 joint isolation for one arm, read off its per-joint sweep (`perjoint.isolation`):
    ``passed`` True/False, or ``n/a`` (rigid, one articulation) / ``not_run``."""
    if not arm_rec.get("articulated"):
        return {"n/a": "not articulated"}
    if int(arm_rec.get("n_articulations") or 0) < 2:
        return {"n/a": "single joint"}
    pj = arm_rec.get("perjoint")
    if not perjoint or not isinstance(pj, dict):
        return {"not_run": "no per-joint sweep"}
    a5 = pj.get("A5")
    if not isinstance(a5, dict):
        return {"error": pj.get("error") or "per-joint sweep has no A5 reading"}
    return a5


def a5_for_model(d: Path, articulated: bool) -> dict:
    """A5 for a model gated as one build with no per-joint sweep (`gate_mjcf` and
    `rigid_package.build`): read off the joints the model actually has. One free
    hinge/slide = ``n/a`` single joint, which is exactly what `a5_block`
    says for a one-articulation object; two or more and nobody measured isolation =
    ``not_run``, which fails the object (the export reads it `not_measured`)."""
    if not articulated:
        return {"n/a": "not articulated"}
    import mujoco
    try:
        m = mujoco.MjModel.from_xml_path(str(Path(d) / "model.xml"))
    except Exception as e:                                            # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    n = sum(1 for t in m.jnt_type if int(t) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)))
    if n < 2:
        return {"n/a": "single joint", "n_joints_shipped": n}
    return {"not_run": f"{n} free joints, no isolation sweep", "n_joints_shipped": n}


def keep_ship(oid: str, arm: str, mj: Path, dataset: str | None, *,
              root: Path | None = None, dst: Path | None = None) -> str | None:
    """Keep the all-joints model of a multi-joint object at the release arm, and its
    release model when `perjoint.release_gate` built one.

    The static tier keeps the per-asset build (one movable joint, the rest welded). The
    export releases the release model, so it needs what this sweep built, which is
    otherwise deleted with the scratch dir. Copied to `<root>/_ships/<release>/<oid>/`
    (`core.arms.ship_label`; ``dst`` overrides the whole path, e.g. to re-keep into a
    record's own `kept_ship`): `ship/` = every joint movable, `release/` =
    :func:`keep_release`, plus `build.json`. Off when neither is given. The per-joint
    verdicts stay on the record (`perjoint.joints[].joint` = the joint names in `ship/`)."""
    if not root and dst is None:
        return None
    from simsure.core.arms import keep_subdir, release_arms
    from simsure.verify.mujoco import static_tier as corpus
    if arm not in release_arms():
        return None
    b = mj / "build.json"
    if not b.is_file():
        return None
    ship = Path(json.loads(b.read_text()).get("ship_dir") or "")
    if not (ship / "model.xml").is_file():
        return None
    if dst is None:
        dst = (Path(root) / ("_ships" + keep_subdir(arm)) / ship_label(dataset)
               / oid.replace("/", "__"))
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    corpus.keep_model(ship, dst / "ship")
    shutil.copy2(b, dst / "build.json")
    rel = mj / "release"
    if (rel / "model.xml").is_file():
        keep_release(rel, dst / "release")
    else:
        shutil.rmtree(dst / "release", ignore_errors=True)
    return str(dst)


def keep_release(rel: Path, dst: Path) -> str:
    """Copy a release model dir (`perjoint.release_gate`) next to its kept `ship/`: every
    file but `meshes/`, which is the same as in `ship/` (`multijoint.release_model` only
    deletes joints), so it is a relative symlink `../ship/meshes`. Tmp + rename."""
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in Path(rel).iterdir():
        if f.name != "meshes" and f.is_file():
            shutil.copy2(f, tmp / f.name)
    (tmp / "meshes").symlink_to(Path("..") / "ship" / "meshes")
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(tmp, dst)
    return str(dst)


