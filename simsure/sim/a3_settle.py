"""A3 rollout: the welded settle with joints free (`_settle`), the floor settle and the
joint sweep. The pure readers it calls are in :mod:`simsure.core.readings`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from simsure.core import mjproto as MP
from simsure.core.mjproto import mujoco   # lazy: loaded only by a MuJoCo code path

from simsure.sim import floor_scene
from simsure.core import thresholds as T
from simsure.core.readings import (
    A3_SAMPLE_HZ,
    _drift_thresh,
    a3_case,
    a3_motion,
    auto_open_is_defect,
    creep_reading,
    open_sign,
)


#: The A3 window (welded settle, joints free). 2 s hides friction creep: a leaf held by
#: friction loss or a light drag can drift past threshold only after seconds.
SETTLE_SECONDS = 10.0


SETTLE_VEL_THRESH = T.SCREEN_SETTLE_VEL      # rad|m /s — movable DOFs at rest


PENETRATION_THRESH_MM = T.SWEEP_PENETRATION_MM  # sweep self-collision flag


SWEEP_SAMPLES = 24


def _settle(model, data, stratum: str | None = None,
            domain: str | None = None, info: dict | None = None, on_step=None) -> dict:
    """A3: step the free dynamics under gravity for ``SETTLE_SECONDS`` on the SETTLE
    primitive (base welded, so only the articulated leaves can move); report stability,
    the final speed of the movable DOFs, AND how far each joint drifted from its closed
    pose — a joint that swings/slides open on its own under gravity is an asset defect.

    The drift is ALWAYS measured and recorded, on every joint. Joints in a part class
    the profile exempts for A3 (`profiles.GATE_EXEMPT_PART_CLASSES`, today
    ``rotating_part``: continuous/spinner joints, wheels, caster swivels) are listed
    under ``exempt_joints`` and do not count toward ``auto_opens``; ``auto_opens_any``
    is the count with them. ``info`` (convert_info) names the spinner target.
    """
    from simsure.core import profiles
    from simsure.sim.rollouts import primitives
    from simsure.sim import wheels
    q0 = data.qpos.copy()
    exempt: dict[str, str] = {}
    classes = profiles.GATE_EXEMPT_PART_CLASSES.get("A3", ())
    if wheels.ROTATING_PART in classes:
        exempt = wheels.rotating_parts(model, data, info)
    # A3 creep: keep the last T.A3_CREEP_FIT_S of every hinge/slide q (creep_reading)
    jids = [j for j in range(model.njnt) if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
    qadr = np.array([model.jnt_qposadr[j] for j in jids], int)
    dt = float(model.opt.timestep)
    fit_from = int(round(SETTLE_SECONDS / dt)) - max(int(round(T.A3_CREEP_FIT_S / dt)), 3)
    ts, qs = [], []
    # A3 motion: every joint's q over the whole window, the potential energy before
    # and after, and gravity's force on each dof at the closed pose
    every = max(1, int(round(1.0 / (A3_SAMPLE_HZ * dt))))
    ta, qa = [0.0], [data.qpos[qadr].copy()]
    en_flag = int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    had_energy = bool(model.opt.enableflags & en_flag)
    model.opt.enableflags |= en_flag
    mujoco.mj_forward(model, data)
    pe0 = float(data.energy[0])
    bias0 = data.qfrc_bias.copy()

    def step(i, d):
        if i >= fit_from:
            ts.append((i + 1) * dt)
            qs.append(d.qpos[qadr].copy())
        if (i + 1) % every == 0:
            ta.append((i + 1) * dt)
            qa.append(d.qpos[qadr].copy())
        return on_step(i, d) if on_step is not None else None

    try:
        ro = primitives.settle(model, data, seconds=SETTLE_SECONDS, free_qadr=None,
                             dropped=False, on_step=step)
        mujoco.mj_forward(model, data)
        pe1 = float(data.energy[0])
    finally:
        if not had_energy:
            model.opt.enableflags &= ~en_flag
    exploded = ro.fatal is not None
    final_speed = float(np.max(np.abs(data.qvel))) if model.nv else 0.0

    drift, max_drift, worst_joint, worst_ratio, any_ratio = {}, 0.0, None, 0.0, 0.0
    for j in range(model.njnt):
        if int(model.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        adr = model.jnt_qposadr[j]
        d = abs(float(data.qpos[adr] - q0[adr]))
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
        drift[nm] = d
        # rank by ratio-to-own-threshold: 6 deg of hinge and 6 cm of slide are both
        # "opened itself", and picking the larger RAW number would always name the
        # hinge on a mixed asset, since radians are numerically bigger than metres.
        ratio = d / _drift_thresh(model.jnt_type[j])
        any_ratio = max(any_ratio, ratio)
        if nm in exempt:
            continue
        if ratio > worst_ratio:
            worst_ratio, max_drift, worst_joint = ratio, d, nm
    auto_opens = worst_ratio > 1.0
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
             for j in jids]
    creep = {"creep_ratio": None, "creep_joint": None, "creep_rate": None}
    if not exploded and jids:
        creep = creep_reading(
            ts, np.array(qs).reshape(len(qs), len(jids)), q0[qadr],
            [model.jnt_range[j] if model.jnt_limited[j] else (np.nan, np.nan)
             for j in jids],
            [_drift_thresh(model.jnt_type[j]) for j in jids],
            [nm in exempt for nm in names], SETTLE_SECONDS)
        if creep["creep_joint"] is not None:
            creep["creep_joint"] = names[creep["creep_joint"]]
    # MEASURED, by extrapolation: under the bar now, over it by the creep horizon.
    creeps = (not auto_opens) and (creep["creep_ratio"] or 0.0) > 1.0

    # A3 motion of every joint past half its bar (or the creep joint): which way it
    # went, where it stopped, whether it fell (`a3_case`, `readings.a3_defect_v2`)
    roles = dict((info or {}).get("joint_roles") or {})
    if (info or {}).get("target_joint"):
        roles.setdefault(info["target_joint"], info.get("leaf_role"))
    motion = {}
    QA = np.array(qa).reshape(len(qa), len(jids)) if jids else None
    for k, j in enumerate(jids):
        nm = names[k]
        bar = _drift_thresh(model.jnt_type[j])
        if drift.get(nm, 0.0) <= 0.5 * bar and nm != creep.get("creep_joint"):
            continue
        lo, hi = ((float(model.jnt_range[j][0]), float(model.jnt_range[j][1]))
                  if model.jnt_limited[j] else (None, None))
        sg = open_sign(float(q0[qadr[k]]), lo, hi)
        dof = int(model.jnt_dofadr[j])
        motion[nm] = a3_motion(
            ta, QA[:, k], float(q0[qadr[k]]), lo, hi, bar, role=roles.get(nm),
            tau_open=None if sg is None else float(-bias0[dof] * sg),
            frictionloss=float(model.dof_frictionloss[dof]), d_pe=pe1 - pe0,
            window_s=SETTLE_SECONDS)
        motion[nm]["case"] = a3_case(motion[nm])

    return {
        "exploded": exploded,
        "fatal": ro.fatal,
        "final_speed": final_speed,
        "settled": (not exploded) and final_speed < SETTLE_VEL_THRESH,
        "window_s": SETTLE_SECONDS,
        "max_joint_drift": max_drift,
        "max_drift_ratio": round(worst_ratio, 3),
        "worst_drift_joint": worst_joint,
        "joint_drift": {k: round(v, 4) for k, v in drift.items()},
        # MEASURED: some non-exempt joint drifted past its own threshold.
        "auto_opens": bool(auto_opens),
        **creep, "creep_horizon_s": T.A3_CREEP_HORIZON_S,
        "auto_opens_creep": bool(creeps),
        # every joint, exempt ones included
        "auto_opens_any": bool(any_ratio > 1.0),
        "exempt_class": wheels.ROTATING_PART if exempt else None,
        "exempt_joints": exempt,
        # DECIDED: does that drift count against an object of this class.
        "stratum": stratum, "domain": domain,
        "auto_opens_is_defect": auto_open_is_defect(stratum, bool(auto_opens or creeps),
                                                    domain),
        "metrics": ro.phase("settle"),
        "motion": motion,
        "pe_J": [round(pe0, 6), round(pe1, 6)],
    }


# The free-base floor scene lives in simsure.sim.floor_scene, so G1/G6/A8 all drop
# the asset onto the same ground.
def _settle_on_floor(asset_dir: Path) -> dict:
    """Physical placement test: give the base a FREE joint, drop the object onto a
    floor from ~5 cm, and settle under gravity — does it come to rest stably like a
    real free-standing appliance, or tip / slide / sink through the floor?"""
    return floor_scene.settle_on_floor(asset_dir, pin_joints=True)


def _sweep(model, data) -> dict:
    """Kinematically sweep every hinge/slide joint through range; report the
    worst self-collision penetration seen (convex-hull overlap between parts)."""
    worst = 0.0
    worst_pair = None
    jids = [j for j in range(model.njnt)
            if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
    for j in jids:
        qadr = model.jnt_qposadr[j]
        lo, hi = model.jnt_range[j]
        if hi <= lo:
            continue
        for t in np.linspace(lo, hi, SWEEP_SAMPLES):
            mujoco.mj_resetData(model, data)
            data.qpos[qadr] = t
            mujoco.mj_forward(model, data)
            for c in range(data.ncon):
                pen = -data.contact[c].dist
                if pen > worst:
                    worst = pen
                    g1, g2 = data.contact[c].geom1, data.contact[c].geom2
                    worst_pair = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1),
                                  mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2)]
    return {"max_penetration_mm": worst * 1000.0, "worst_pair": worst_pair, "n_swept": len(jids)}

