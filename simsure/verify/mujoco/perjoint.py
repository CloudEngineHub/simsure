"""Per-joint articulation: every joint of an object, each driven with the others locked,
on one model (`refine.multijoint.build`).

A per-asset rate tests the one joint `pick_target` chose with every other group welded
into the carcass. This asks the other question: of the joints an object declares, how
many work? `runner.dynamic_run.run_one` sweeps every multi-articulation object
(`refine.multijoint.sweep_object`, which builds it and calls :func:`sweep_built`).

Per joint, on the all-joints model (`ship/`, via `multijoint.write_view`): every other
joint locked (welded at rest; a nested leaf rides its parent and keeps its own
contacts; a locked sibling is its own body, so the driven leaf's base<->leaf exclude
does not cover it), then the per-asset articulation battery with the per-asset
kwargs: A8b, and A6b when A8b did not open it (`dynamic.a6b_needed`). Verdict =
`criteria.dof_union` (A6b ∪ A8b), the export's.

**Sequential mode.** A joint that does not open is swept kinematically against the
locked leaves (`multijoint.blockers`). If one blocks it (a drawer behind a closed
door) and that blocker opens on its own, the blocker is welded open and the joint
retested. `needed_sequence` names the joints opened first.

**A5 joint isolation** (:func:`isolation`). The verdict drives above weld every other
joint, so they cannot show coupling. Each joint that opened is driven once more on the
all-joints model with the carcass welded and every other hinge/slide free (at the effort
that opened it); each other joint's peak excursion from its settled value is read
net of its own drift in one undriven settle, against `thresholds.a5_tol`.
Spinners/wheels (`wheels.rotating_parts`) are recorded, not counted.

**Denominator.** Spinners and continuous joints are reported in their own counts and
are not in `n_joints` (the per-joint denominator). Failed builds are listed, never
dropped. Per-joint and per-asset rates never share a table.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from simsure.verify.mujoco import multijoint as MJ

#: per-joint row fields kept from the deciding probe record
ROW_KEYS = ("outcome", "opens_flipped", "small_travel", "open_fraction", "direction",
            "verdict", "k_open", "pen_growth_mm", "settled", "diverged")

#: `multijoint.differences` problems that can mean the gate drove the wrong joint. Every
#: other variant difference is info (the hollow carve makes colliders differ).
MAPPING_BROKEN = ("variant target joint not", "exclude names a body the all-joints model lacks",
                  # the same problem as records before 0.1.5 word it
                  "exclude names a body the ship lacks")


def mapping_broken(row: dict) -> bool:
    return any(m in p for p in row.get("problems") or [] for m in MAPPING_BROKEN)


def joint_passes(row: dict) -> bool:
    """The per-joint pass, one definition for the release model and the export's
    `joints[].verified`: the joint opened on its view of the all-joints model (A6b ∪ A8b,
    alone or after `needed_sequence`) and its row maps to that model's joint. Reads a compact row
    (`release_model.PERJOINT_KEEP`) or a full one."""
    return row.get("articulates") is True and not mapping_broken(row)


def weld_reason(row: dict) -> str:
    """Why a joint that does not pass (:func:`joint_passes`) is welded in the release model."""
    if mapping_broken(row):
        return "target joint mapping to the all-joints model is broken"
    if row.get("error"):
        return f"per-joint drive errored: {str(row['error'])[:120]}"
    if row.get("articulates") is False:
        return f"did not open on its view (outcome={row.get('outcome')})"
    return "no per-joint verdict (neither A6b nor A8b answered)"


def drive_joint(view: Path, arm: str) -> dict:
    """The per-asset articulation battery on one joint's view, DOF drives only: A8b,
    then A6b when A8b did not open it. Profile `n/a` applies as per asset."""
    from simsure.verify.mujoco import dynamic as dyn
    from simsure.core.arms import probe_kwargs
    info = json.loads((Path(view) / "convert_info.json").read_text())
    prof = dyn.profile_record(view, info)
    rec = {k: prof.get(k) for k in ("profile", "leaf_spinner", "range_role")}
    dyn.run_drives(Path(view), rec, dyn.gate_runner(rec, prof, True),
                   probe_kwargs(arm), handle=False)
    for g in ("A8b_free_dof", "A6b_joint_dof"):
        if isinstance(rec.get(g), dict):
            rec[g].pop("metrics", None)
    return rec


def joint_row(rec: dict) -> dict:
    """One joint's compact row: the union verdict, and the deciding probe's readings
    (A8b when it opened or A6b did not run, else A6b), with A4 and N1."""
    from simsure.core.criteria import dof_union
    a8b, a6b = rec.get("A8b_free_dof") or {}, rec.get("A6b_joint_dof") or {}
    use = a6b if ("outcome" in a6b and a8b.get("articulates_free_dof") is not True) else a8b
    row = {"articulates": dof_union(rec), "decided_by": "A6b" if use is a6b else "A8b",
           **{k: use.get(k) for k in ROW_KEYS},
           "A8b": a8b.get("verdict") or ("n/a" if "n/a" in a8b else None),
           "A6b": a6b.get("verdict") or ("not_run" if "not_run" in a6b else
                                         "n/a" if "n/a" in a6b else None)}
    a4 = [r.get("A4_dynamic") for r in (a8b, a6b) if isinstance(r.get("A4_dynamic"), dict)]
    n1 = [r.get("N1_bbox") for r in (a8b, a6b) if isinstance(r.get("N1_bbox"), dict)]
    row["A4_rezero"] = None if not a4 or all(x.get("rezero") is None for x in a4) else \
        all(x.get("rezero") is not False for x in a4)
    row["A4_pen_growth_mm"] = max((x.get("pen_growth_mm") or 0.0 for x in a4), default=None)
    row["N1_ok"] = None if not n1 else all(x.get("ok") for x in n1)
    return row


def isolation(ship: Path, built: list[dict], rows: dict,
              deadline: float | None = None) -> dict:
    """A5 on the all-joints model: drive each opened joint with the others free (welded
    carcass, effort = its own ``k_open``) and read the others' excursions net of their
    own drift in one undriven settle of a full drive's length
    (`rollouts.protocol.isolation_reading`). Joints nested under the driven one
    (`rollouts.primitives.chain_children`) ride on it and are recorded, not counted. Writes ``row["A5"]`` per driven joint; returns the
    object verdict (``passed`` True/False, or ``n/a`` with why)."""
    from simsure.verify.mujoco import force_probe
    from simsure.sim import mount, wheels
    from simsure.sim import probe_scenes as PS
    from simsure.sim.rollouts import primitives, protocol
    from simsure.core import thresholds as T
    counted = [r for r in rows.values() if not (r["spinner"] or r["continuous"])]
    if len(counted) < 2:
        return {"n/a": "fewer than two non-spinner joints"}
    info = json.loads((Path(ship) / "convert_info.json").read_text())
    m, d = mount.welded_scene(Path(ship))
    exempt = wheels.rotating_parts(m, d, info)
    exempt.update({r["joint"]: "spinner" for r in built
                   if r.get("joint") and r.get("leaf_spinner")})
    # the baseline: the same pinned settle welded_rollout starts with, then no drive.
    # With an unpinned settle a frictionless joint would fall during the settle in the
    # baseline but during the drive in the driven run, which reads as coupling.
    primitives.settle_pinned(m, d, seconds=PS.DT_SETTLE, dropped=False)
    base = primitives.JointWatch()
    base.bind(m, d, None)
    primitives.settle(m, d, seconds=T.DRIVE_OPEN_S + T.DRIVE_HOLD_S + T.DRIVE_RETURN_S
              + T.DRIVE_SETTLE_S, dropped=False, on_step=base)
    out = {}
    for row in counted:
        if not row.get("articulates") or row.get("needed_sequence"):
            row["A5"] = {"n/a": "joint does not open alone"}
            continue
        if deadline is not None and time.time() > deadline:
            row["A5"] = {"not_run": MJ.BUDGET_WHY}
            continue
        # its own k_open first (A8b's is free-base, so welded it can stall); else the top
        # rung. The servo is velocity-limited, so k only matters when something resists.
        w = primitives.JointWatch()
        try:
            for k in dict.fromkeys(x for x in (row.get("k_open"), max(protocol.K_SWEEP)) if x):
                res = force_probe.welded_rollout(ship, joint=row["joint"], at_dof=True,
                                                 force_k=k, watch=w)["res"]
                if res and res["opened"]:
                    break
        except Exception as e:                                        # noqa: BLE001
            row["A5"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            continue
        if not res or not res["opened"]:
            row["A5"] = {"n/a": "did not open with the others free", "k": k,
                         "outcome": res and res["outcome"]}
            continue
        rd = protocol.isolation_reading(w, exempt, base, primitives.chain_children(m, row["joint"]),
                                  primitives.chain_carriers(m, row["joint"]))
        row["A5"] = {**{key: rd[key] for key in ("passed", "n_counted", "worst",
                                                 "worst_disp", "worst_ratio", "worst_type",
                                                 "drive_steps", "chain_children",
                                                 "carriers")},
                     "k": k, "max_disp": {n: o["max_disp"] for n, o in rd["others"].items()},
                     "drift": {n: o["drift"] for n, o in rd["others"].items() if o["drift"]},
                     "exempt": sorted(n for n, o in rd["others"].items() if "exempt" in o),
                     "drifting": sorted(n for n, o in rd["others"].items()
                                        if "drifting" in o)}
        if rd["passed"] is not None:
            out[row["joint"]] = row["A5"]
    if not out:
        opened = any("passed" in (r.get("A5") or {}) for r in counted)
        return {"n/a": "every neighbour is exempt or a chain child" if opened
                else "no joint opens alone"}
    worst = max(out, key=lambda j: out[j]["worst_ratio"])
    return {"passed": all(v["passed"] for v in out.values()), "n_driven": len(out),
            "worst_driven": worst, "worst_other": out[worst]["worst"],
            "worst_disp": out[worst]["worst_disp"], "worst_ratio": out[worst]["worst_ratio"]}


def _open_end(rng) -> float:
    """The declared opening end of a ``[lo, hi]`` range: the limit farther from rest."""
    lo, hi = (float(x) for x in rng)
    return hi if hi >= -lo else lo


def sweep_budget_s() -> float:
    """The per-joint sweep budget: config `run.budgets.perjoint_s`
    (`SIMSURE_RUN_BUDGETS_PERJOINT_S`), else `thresholds.PERJOINT_SWEEP_BUDGET_S`."""
    from simsure import config as _config
    return float(_config.load().run.budgets.perjoint_s)


def _drive_order(joints: list[dict]) -> list[dict]:
    """The fixed drive order: `j_target` (the joint `pick_target` chose) first, then by
    articulation index."""
    return sorted(joints, key=lambda r: (r.get("joint") != "j_target", r["articulation"]))


def sweep_built(oid: str, b: dict, arm: str, work: Path, *, sequential: bool = True,
                budget_s: float | None = None, t0: float | None = None) -> dict:
    """Drive every joint of an already-built all-joints model: ``b`` = a `build.json` dict
    (``ship_dir``, ``joints`` rows with ``articulation``/``joint``/``built``, and
    ``n_articulations``/``consistent``). `refine.multijoint.sweep_object` builds with the
    converter and calls this; `gate_mjcf.gate_mjcf` calls it on an authored MJCF it canonicalised
    itself. ``t0``/``budget_s`` = the sweep clock (default: now, :func:`sweep_budget_s`)."""
    from simsure.core import thresholds as T
    work = Path(work)
    t0 = time.time() if t0 is None else t0
    budget = sweep_budget_s() if budget_s is None else float(budget_s)
    deadline = t0 + budget
    ship = Path(b["ship_dir"])
    joints, failed, rows, skipped = [], [], {}, []
    for r in _drive_order(b["joints"]):
        if not r.get("built") or not r.get("joint"):
            failed.append({"articulation": r["articulation"], "source_name": r["source_name"],
                           "why": r.get("why") or "; ".join(r.get("problems") or [])
                           or "variant target joint not in the all-joints model",
                           **({"budget": True} if r.get("budget") else {})})
            continue
        if joints and time.time() > deadline:
            skipped.append({"articulation": r["articulation"], "joint": r["joint"],
                            "source_name": r["source_name"], "why": MJ.BUDGET_WHY})
            continue
        t = time.time()
        row = {"articulation": r["articulation"], "joint": r["joint"],
               "source_name": r["source_name"], "range": r.get("range"),
               "spinner": bool(r.get("leaf_spinner")), "continuous": bool(r.get("continuous")),
               "problems": r.get("problems") or [],
               "joint_direction_pick": (r.get("joint_direction_pick") or {}).get("picked"),
               "matched_by": r.get("matched_by")}
        try:
            view = work / f"view_{r['articulation']}"
            row["locked"] = len(MJ.write_view(ship, r, view)["locked"])
            rec = drive_joint(view, arm)
            row.update(joint_row(rec))
        except Exception as e:                                        # noqa: BLE001
            row.update(articulates=None, error=f"{type(e).__name__}: {str(e)[:200]}")
        row["seconds"] = round(time.time() - t, 1)
        rows[r["joint"]] = row
        joints.append(row)

    if sequential:
        by = {r["joint"]: r for r in b["joints"] if r.get("joint")}
        for row in joints:
            if row.get("articulates") is not False:
                continue
            if time.time() > deadline:
                row["sequence_not_tried"] = MJ.BUDGET_WHY
                continue
            opened: dict = {}
            for _ in range(len(joints) - 1):
                view = work / f"seq_{row['articulation']}"
                MJ.write_view(ship, by[row["joint"]], view, open_at=opened or None)
                blk = MJ.blockers(ship, view, row["joint"], _open_end(row["range"]))
                cand = [j for j in sorted(blk, key=blk.get, reverse=True)
                        if j not in opened and rows.get(j, {}).get("articulates")]
                if not blk:
                    break
                row.setdefault("blocked_by", {}).update(blk)
                if not cand:
                    break
                # welded where its own drive holds it open
                opened[cand[0]] = T.DRIVE_HOLD_FRAC * _open_end(rows[cand[0]]["range"])
                MJ.write_view(ship, by[row["joint"]], view, open_at=opened)
                rec = drive_joint(view, arm)
                again = joint_row(rec)
                row["sequence_tried"] = list(opened)
                if again["articulates"]:
                    row["needed_sequence"] = list(opened)
                    row["articulates_alone"] = False
                    row.update({k: v for k, v in again.items() if k != "articulates"},
                               articulates=True)
                    break
    try:
        a5 = isolation(ship, b["joints"], rows, deadline=deadline)
    except Exception as e:                                            # noqa: BLE001
        a5 = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    counted = [j for j in joints if not (j["spinner"] or j["continuous"])]
    res = {"A5": a5, "object_id": oid, "arm": arm, "n_articulations": b["n_articulations"],
           "selected": b.get("selected"), "consistent": b["consistent"],
           "joints": joints, "failed_builds": failed, "n_failed_builds": len(failed),
           # the sweep budget: joints driven, and joints never built or driven for it
           "budget_s": budget, "n_driven": len(joints),
           "skipped_budget": skipped,
           "n_skipped_budget": len(skipped) + sum(1 for f in failed if f.get("budget")),
           # the denominator: driven joints that have an open state
           "n_joints": len(counted),
           "n_articulating": sum(1 for j in counted if j.get("articulates")),
           "n_needed_sequence": sum(1 for j in counted if j.get("needed_sequence")),
           "n_spinner_or_continuous": len(joints) - len(counted),
           # a chain drives its default DOF; the other axes are released rigid and are
           # not tested (per-DOF views would need the model to emit every chain DOF)
           "n_chain_dofs_not_driven": sum(int(r.get("n_dof") or 1) - 1
                                          for r in b["joints"] if r.get("built")),
           "n_spinner_or_continuous_articulating": sum(
               1 for j in joints if (j["spinner"] or j["continuous"]) and j.get("articulates")),
           "a4_not_rezeroed": sum(1 for j in joints if j.get("A4_rezero") is False),
           "n1_failed": sum(1 for j in joints if j.get("N1_ok") is False),
           "seconds": round(time.time() - t0, 1)}
    sel = rows.get("j_target")
    res["selected_joint_articulates"] = None if sel is None else sel.get("articulates")
    res["any_joint_articulates"] = any(j.get("articulates") for j in counted)
    res["joint_articulation_rate"] = (round(res["n_articulating"] / res["n_joints"], 4)
                                      if res["n_joints"] else None)
    return res


def release_gate(mj: Path, sweep: dict, arm: str, dst: Path | None = None) -> dict:
    """The release model of a swept object (`multijoint.release_model`: passing joints
    movable, the rest welded; none = rigid) and the object-level battery on it.

    Returns the `perjoint.release` block: {movable, welded, rigid, target, tags,
    model_dir, static, dynamic, seconds}. ``static`` = the static profile
    (`multijoint._static`); ``dynamic`` = `dynamic.run_asset` with ``drives=False``:
    every object-level rollout (G1/G6/I2 floor battery, A3 settle and G2/A4 sweep over
    every movable joint, N5, N1) runs on the release model, while OPENING is the
    per-joint rows already measured on the all-joints model (``opens_perjoint``: passed iff a
    movable joint passed, true by construction) and A5 is re-read with only the movable
    joints free (:func:`isolation` on the release model). `criteria.judge_object`
    judges the object on this block."""
    import mujoco

    t = time.time()
    mj = Path(mj)
    b = json.loads((mj / "build.json").read_text())
    ship = Path(b["ship_dir"])
    rows = [r for r in sweep.get("joints") or [] if r.get("joint")]
    movable = [r["joint"] for r in rows if joint_passes(r)]
    dst = Path(dst) if dst else mj / "release"
    welded = {r["joint"]: weld_reason(r) for r in rows if not joint_passes(r)}
    welded.update({s["joint"]: MJ.BUDGET_WHY for s in sweep.get("skipped_budget") or []})
    # a model joint with no row at all: its variant was not built. Which model joint a
    # skipped variant is cannot be known without building it, so the reason says what
    # the build record allows
    fb = sweep.get("failed_builds") or []
    n_budget = sum(1 for f in fb if f.get("budget"))
    unmatched = (MJ.BUDGET_WHY if n_budget == len(fb) else
                 "not driven (variant build failed)" if not n_budget else
                 "not measured (budget, or variant build failed)")
    m = mujoco.MjModel.from_xml_path(str(ship / "model.xml"))
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if name and name not in welded and name not in movable:
            welded[name] = unmatched
    out = MJ.release_model(ship, movable, dst, joints=b["joints"], welded=welded)
    out["model_dir"] = str(dst)
    out["n_driven"] = sweep.get("n_driven", len(rows))
    out["n_skipped_budget"] = sweep.get("n_skipped_budget", 0)
    try:
        out["static"] = MJ._static(dst)
    except Exception as e:                                            # noqa: BLE001
        out["static"] = {"outcome": "failed", "error": f"{type(e).__name__}: {e}"}
    out["dynamic"] = release_dynamic(dst, arm, rows, movable, b["joints"])
    out["seconds"] = round(time.time() - t, 1)
    return out


def release_dynamic(dst: Path, arm: str, rows: list, movable: list, joints: list) -> dict:
    """The ``dynamic`` block of :func:`release_gate` on release model ``dst``:
    `dynamic.run_asset` with ``drives=False``, ``opens_perjoint`` from the sweep ``rows``
    and A5 re-read with only ``movable`` free. ``joints`` = the build rows (`build.json`).
    An error is returned as ``{"error": ...}``."""
    from simsure.verify.mujoco import dynamic as dyn
    from simsure.core.readings import a3_class
    from simsure.core.arms import probe_kwargs
    dst = Path(dst)
    try:
        art = bool(movable)
        info = json.loads((dst / "convert_info.json").read_text())
        stratum, domain = a3_class(info.get("category"), None, art,
                                       name=info.get("object_name"))
        d = dyn.run_asset(dst, art, stratum=stratum, domain=domain,
                          probe_kw=probe_kwargs(arm),
                          profile=dyn.profile_record(dst, info), drives=False)
        d["articulated"] = art
        d["tax_stratum"], d["domain"] = stratum, domain
        if art:
            mov = [r for r in rows if r["joint"] in set(movable)]
            d["opens_perjoint"] = {
                "passed": any(joint_passes(r) for r in mov), "movable": movable,
                "decided_on": "each joint's view of the ship (perjoint rows)"}
            built = [r for r in joints if r.get("joint") in set(movable)]
            try:
                d["A5_isolation"] = isolation(
                    dst, built, {r["joint"]: {**r, "spinner": bool(r.get("spinner")),
                                              "continuous": bool(r.get("continuous"))}
                                 for r in mov})
            except Exception as e:                                    # noqa: BLE001
                d["A5_isolation"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        else:
            d["A5_isolation"] = {"n/a": "not articulated"}
        return d
    except Exception as e:                                            # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
