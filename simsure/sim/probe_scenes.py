"""Probe scenes: what an articulation rollout drives, where, and how hard.

Shared by A6/A6b (welded carcass) and A8/A8b (free base on the floor): scene
(:func:`_load`), joint (:func:`_resolve`), pull point and lever (:func:`_pick_rim_point`,
:func:`pull_arm`), force law (:func:`torque_force`, legacy newton laws), the actuator for
:func:`simsure.sim.rollouts.primitives.drive`, and floor-support geometry. Rollouts live in
:mod:`simsure.sim.rollouts`; records are written by
:mod:`simsure.verify.mujoco.force_probe` / :mod:`simsure.verify.mujoco.freebase_probe`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from simsure.core import mjproto as MP
from simsure.core import thresholds as T
from simsure.sim.mj_compat import mass_diag
from simsure.core.mjproto import mujoco   # lazy: loaded only by a MuJoCo code path

# --- constants ------------------------------------------------------------------
# The probe tests the MECHANISM, so force must scale with leaf mass: a fixed 20 N is 2 g
# on a 1 kg lid and 0.08 g on a 25 kg door. (20 N, 6 kg) is kept as a force-to-weight ratio.
REFERENCE_FORCE_N = 20.0     # N at ...
REFERENCE_MASS_KG = 6.0      # ... this leaf mass
MAX_TEST_FORCE_N = 250.0     # beyond a two-handed heave it stops being a fair test
#: floor for the opt-in light-leaf law only; below it the pull is under settle noise.
MIN_TEST_FORCE_N = 2.0
TEST_FORCE = REFERENCE_FORCE_N   # back-compat: the force for a reference-mass leaf

GRAVITY = T.GRAVITY

# --- the force law --------------------------------------------------------------
#: Three laws, not interchangeable: every record carries the name and
#: :func:`assert_one_force_law` refuses a mixed population.
#:
#:  ``torque``       — default. ``tau = k * max(|qfrc_bias[dof]| at rest, m*g*r_cg)``,
#:                     applied as ``F = tau / L_arm``. No absolute newton term.
#:  ``legacy_flat``  — ``20 * max(1, m/6)``, cap 250 N. Flat below 6 kg, so in practice
#:                     it is a constant force for most leaves.
#:  ``legacy_light`` — ``clamp(20*m/6, 2, 250)``. Pins most leaves at one of the clamps.
FORCE_LAW_TORQUE = "torque"
FORCE_LAW_LEGACY_FLAT = "legacy_flat"
FORCE_LAW_LEGACY_LIGHT = "legacy_light"
FORCE_LAWS = (FORCE_LAW_TORQUE, FORCE_LAW_LEGACY_FLAT, FORCE_LAW_LEGACY_LIGHT)
DEFAULT_FORCE_LAW = FORCE_LAW_TORQUE

#: Calibrates ``k``: a uniform panel pulled at its free rim has ``L_arm = 2 * r_cg``, so a
#: 6 kg leaf of that shape gets exactly the legacy 20 N (laws comparable at the reference).
REFERENCE_ARM_RATIO = 2.0
K_TORQUE_DEFAULT = REFERENCE_ARM_RATIO * REFERENCE_FORCE_N / (REFERENCE_MASS_KG * GRAVITY)

# k ~ 0.68 < 1 is the MOVE floor of the handle pull (A6/A8), added on top of what holds
# the leaf (frictionloss + gravity): see `torque_force` and T.PULL_MOVE_MARGIN.
# The DOF sweep (A6b/A8b) still applies k * tau_ref and climbs k.

OPEN_FRAC = T.OPEN_FRAC  # "opened" at 66.7 % of the travel available that way
DT_SETTLE = 0.5          # s, settle under gravity before probing
DT_PHASE = T.DRIVE_OPEN_S  # s, max open phase (alias)
RETURN_TOL = T.RETURN_TOL  # returned if within 20% of range of the rest pose

#: The converter's small-range line (joint ranking, range widening) and its relaxations.
#: The probe's own floor is :func:`degenerate_floor`; these only set `small_travel`.
#: Here because `convert` imports this module, not the reverse.
DEGENERATE_HINGE_RAD = T.DEGENERATE_HINGE_RAD   # 15 degrees
DEGENERATE_SLIDE_M = T.DEGENERATE_SLIDE_M       # 5 cm
PLAUSIBLE_SLIDE_FRACTION = T.PLAUSIBLE_SLIDE_FRACTION     # of the object's longest side
PLAUSIBLE_MICRO_HINGE_RAD = T.PLAUSIBLE_MICRO_HINGE_RAD   # 8 degrees, named micro-actuator


def leaf_mass(model, R) -> float:
    """Subtree mass driven by the joint (some converters put geoms in a child body, so
    the joint body's own mass is 0)."""
    bid = int(model.jnt_bodyid[R["jid"]])
    return float(model.body_subtreemass[bid])


def test_force(model, R, *, light_leaf_scaling: bool = False) -> tuple[float, float]:
    """(force N, leaf mass kg) under a legacy law.

    ``light_leaf_scaling=False``: ``legacy_flat``, ``20 N * max(1, m/6 kg)`` capped at
    250 N (flat below 6 kg, so old verdicts stay comparable).
    ``light_leaf_scaling=True``: ``legacy_light``, ``clamp(20 N * m/6 kg, 2 N, 250 N)``.
    Never mix the two in one comparison.
    """
    m = leaf_mass(model, R)
    if light_leaf_scaling:
        f = REFERENCE_FORCE_N * m / REFERENCE_MASS_KG
        return float(min(max(f, MIN_TEST_FORCE_N), MAX_TEST_FORCE_N)), m
    f = REFERENCE_FORCE_N * max(1.0, m / REFERENCE_MASS_KG)
    return min(f, MAX_TEST_FORCE_N), m


def free_edge_force(force: float) -> float:
    """Double a legacy force at the mid-panel free-edge point (~half a handle's lever),
    re-clamped to the cap. **Legacy laws only**: ``torque`` already divides by the
    measured arm, so applying this too would double twice."""
    return float(min(force * 2.0, MAX_TEST_FORCE_N))


# --- the gravity-relative torque law -----------------------------------------
def resolve_force_law(force_law: str | None = None,
                      light_leaf_scaling: bool | None = None) -> str:
    """One law name from the two spellings, or ``ValueError``.

    ``light_leaf_scaling`` (old boolean) works alone; together with ``force_law`` it is
    refused, since only one law name reaches the record.
    """
    if force_law is not None and light_leaf_scaling:
        raise ValueError(
            f"force_law={force_law!r} and light_leaf_scaling=True name two different "
            "laws; pass one. (light_leaf_scaling=True == force_law='legacy_light')")
    if force_law is None:
        return FORCE_LAW_LEGACY_LIGHT if light_leaf_scaling else DEFAULT_FORCE_LAW
    if force_law not in FORCE_LAWS:
        raise ValueError(f"unknown force_law {force_law!r}; expected one of {FORCE_LAWS}")
    return force_law


def assert_one_force_law(records) -> str | None:
    """Return the one ``force_law`` in ``records`` (None if empty); raise on a mix.

    Two laws in one population is an instrument difference, not an asset one. Records
    with no ``force_law`` read as ``legacy_flat``; ``force_source == "explicit"`` is skipped.
    """
    laws = set()
    for r in records or ():
        if isinstance(r, dict) and r.get("force_source") != "explicit":
            laws.add(str(r.get("force_law") or FORCE_LAW_LEGACY_FLAT))
    if len(laws) > 1:
        raise ValueError(f"records mix force laws {sorted(laws)}; they are not comparable")
    return next(iter(laws), None)


def leaf_cg_arm_for(model, data, jid: int, bid: int, hinge: bool) -> float:
    """:func:`leaf_cg_arm` by raw ids, for callers with no probe ``R``.

    The converter sizes the ``frictionloss`` repair against this lever, so the converter
    and the probe share one implementation.
    """
    # `hbody`/`hgeom` are required: the CoM-on-axis fallback reads both via `_leaf_geoms`
    # (KeyError otherwise, exactly on the symmetric panels it exists for). -1 = no handle.
    return leaf_cg_arm(model, data, {"jid": int(jid),
                                     "jtype": "hinge" if hinge else "slide",
                                     "hbody": int(bid),
                                     "hgeom": -1})


def leaf_rim_arm_for(model, data, jid: int, bid: int) -> float:
    """The far-rim lever of a hinge: the largest distance from the axis over the
    colliders of the moving subtree under ``bid`` (mesh vertices, AABB corners for a
    primitive). Where a hand pulls a door or lid; the converter caps the frictionloss floor
    as a force there. 1.0 for a slide (its generalized force is a force)."""
    if int(model.jnt_type[jid]) != MP.JNT_HINGE:
        return 1.0
    anchor = np.asarray(data.xanchor[jid], float)
    axis = np.asarray(data.xaxis[jid], float)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    sub = set()
    for b in range(model.nbody):
        p = b
        while p > 0 and p != bid:
            p = int(model.body_parentid[p])
        if p == bid:
            sub.add(b)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                        for sz in (-1, 1)], dtype=float)
    best = 0.0
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) not in sub or not (
                model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        v = _vertex_arms(model, data, g, anchor, axis)
        if v is not None and len(v[2]):
            best = max(best, float(v[2].max()))
            continue
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        pts = data.geom_xpos[g] + (c + corners * h) @ data.geom_xmat[g].reshape(3, 3).T
        d = pts - anchor
        best = max(best, float(np.linalg.norm(d - np.outer(d @ axis, axis), axis=1).max()))
    return best


def leaf_cg_arm(model, data, R) -> float:
    """``r_cg``: the lever at which the leaf's own weight acts on this DOF.

    Metres for a hinge; **dimensionless 1.0 for a slide** (its generalized force is a
    force). Taken from the subtree CoM (as :func:`leaf_mass`). When the CoM sits on the
    axis (a panel symmetric about its hinge) the leaf's spread
    (:func:`_leaf_spread_arm`) stands in, else ``tau_ref`` would be 0 and a real
    mechanism would read ``n/a``.
    """
    if R["jtype"] != "hinge":
        return 1.0
    jid, bid = R["jid"], int(model.jnt_bodyid[R["jid"]])
    anchor = np.asarray(data.xanchor[jid], float)
    axis = np.asarray(data.xaxis[jid], float)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    rel = np.asarray(data.subtree_com[bid], float) - anchor
    r = float(np.linalg.norm(rel - np.dot(rel, axis) * axis))
    spread = _leaf_spread_arm(model, data, R, anchor, axis)
    # "On the axis" is relative to the leaf: an absolute 1e-6 m test would keep mm-scale
    # levers on 0.3-0.5 m leaves and pull with a fraction of a newton.
    if spread > 0.0 and r < CG_ARM_MIN_FRAC * spread:
        return spread
    if r > 1e-6:
        return r
    return spread


#: Below this fraction of the leaf's spread the CoM counts as ON the axis. The symmetric
#: panels this rescues measure 1e-4 to 1e-2; 1 % is well over float noise.
CG_ARM_MIN_FRAC = 0.01


def _leaf_spread_arm(model, data, R, anchor, axis) -> float:
    """Mean point arm over the leaf's colliders; stands in for a degenerate CoM lever."""
    arms = []
    for g in dict.fromkeys(_leaf_geoms(model, R)
                           + ([int(R["hgeom"])] if R["hgeom"] >= 0 else [])):
        v = _vertex_arms(model, data, g, anchor, axis)
        if v is not None and len(v[2]):
            arms.append(float(v[2].mean()))
            continue
        # a primitive has no mesh vertices; its AABB corners span the same extent
        # (exact for a box), so a leaf of boxes does not read `n/a`.
        if g < 0:
            continue
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                            for sz in (-1, 1)], dtype=float)
        pts = data.geom_xpos[g] + (c + corners * h) @ data.geom_xmat[g].reshape(3, 3).T
        d = pts - anchor
        arms.append(float(np.linalg.norm(d - np.outer(d @ axis, axis), axis=1).mean()))
    return float(np.mean(arms)) if arms else 0.0


def torque_reference(model, data, R) -> dict:
    """``tau_ref = max(|qfrc_bias[dofadr]| at rest, m_leaf * g * r_cg)`` and its parts.

    Term 1 is the gravity holding torque. Term 2 is mandatory: ``qfrc_bias`` is
    exactly 0 on a horizontal slide or a vertical hinge (25 % of articulated
    PhysXVerse objects). Neither term is an absolute newton value; leaf mass spans
    0.001-2,418 kg. ``qfrc_bias`` is read with velocities zeroed (no Coriolis terms).

    Keys: ``tau_g``, ``tau_floor``, ``r_cg``, ``leaf_mass_kg``, ``tau_ref``.
    """
    tau_g = abs(float(MP.gravity_bias(model, data)[R["dadr"]]))

    m = leaf_mass(model, R)
    r_cg = leaf_cg_arm(model, data, R)
    tau_floor = float(m * GRAVITY * r_cg)
    return {"tau_g": tau_g, "tau_floor": tau_floor, "r_cg": float(r_cg),
            "leaf_mass_kg": float(m), "tau_ref": float(max(tau_g, tau_floor))}


def pull_arm(model, data, R) -> float:
    """``|jacp[:, dofadr]|`` at the pull point: the moment arm (m) for a hinge, exactly 1
    for a slide (so ``F = tau``). Measured where the force really lands.
    """
    p = _handle_point(model, data, R)
    jacp = MP.jacp(model, data, p, R["hbody"])
    return float(np.linalg.norm(jacp[:, R["dadr"]]))


def pull_torque(model, data, R, ref: dict, k: float = K_TORQUE_DEFAULT) -> dict:
    """The handle pull's torque on the start pose: ``tau_hold + tau_move``.

    ``tau_hold`` = the DOF's frictionloss + ``tau_g`` (what keeps the leaf where it is);
    ``tau_move = max(k * tau_ref, PULL_MOVE_MARGIN * tau_need)`` with
    ``tau_need = 2 I theta / t^2`` (theta = DRIVE_HOLD_FRAC of the travel toward the
    farther limit, t = DRIVE_OPEN_S; no damping term). So the torque left after the
    joint's own resistance is what moves the leaf, whatever frictionloss the repairs set. Every term scales with
    the leaf's mass. Reads the mass matrix (`mj_compat.mass_diag`): call after ``mj_forward``."""
    d = int(R["dadr"])
    q = float(data.qpos[R["qadr"]])
    theta = T.DRIVE_HOLD_FRAC * max(float(R["hi"]) - q, q - float(R["lo"]), 0.0)
    t = T.DRIVE_OPEN_S
    inertia = mass_diag(model, data, d)
    fl = float(model.dof_frictionloss[d])
    need = 2.0 * inertia * theta / t ** 2
    hold = fl + float(ref["tau_g"])
    move = max(float(k) * float(ref["tau_ref"]), T.PULL_MOVE_MARGIN * need)
    return {"tau_frictionloss": fl, "tau_hold": hold, "tau_need": need,
            "tau_move": move, "torque_Nm": hold + move}


def torque_force(model, data, R, k: float = K_TORQUE_DEFAULT) -> dict:
    """The handle pull :func:`pull_torque` delivered as ``F = tau / L_arm``; returns
    :func:`torque_reference` keys plus ``k``, ``pull_arm_m``, the :func:`pull_torque`
    terms, ``torque_Nm``, ``force_N``, ``na_reason``.

    Unmeasurable, never floored: ``tau_ref == 0`` (no mass, or no lever) or ``L_arm == 0`` gives ``force_N = None`` and a ``na_reason``. A constant
    substitute would turn the law back into a fixed-force test.
    """
    ref = torque_reference(model, data, R)
    arm = pull_arm(model, data, R)
    out = {**ref, "k": float(k), "pull_arm_m": arm, **pull_torque(model, data, R, ref, k),
           "force_N": None, "na_reason": None}
    if ref["tau_ref"] <= 0.0:
        out["na_reason"] = ("leaf_mass_unmeasurable" if ref["leaf_mass_kg"] <= 0.0
                            else "zero_reference_torque")
        return out
    if arm <= 1e-9:
        out["na_reason"] = "zero_lever"
        return out
    out["force_N"] = float(out["torque_Nm"] / arm)
    return out


def _load(asset_dir: Path, model_xml: str = "model.xml"):
    info = json.loads((asset_dir / "convert_info.json").read_text())
    # a mounted object is welded at its mount face, with a plane a leaf can hit
    from simsure.sim import mount
    model, data = mount.welded_scene(asset_dir, model_xml)
    return info, model, data


def _resolve(model, info, jname: str | None = None, hbody_name: str | None = None):
    """Resolve one drivable joint (default: the target; any joint can be named).

    ``hbody_name`` sets the pulled body; an extra leaf has no handle geom and takes the
    free-edge fallback.
    """
    jname = jname or info["target_joint"]
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid < 0:
        raise ValueError(f"target joint {jname!r} not in model")
    qadr = int(model.jnt_qposadr[jid]); dadr = int(model.jnt_dofadr[jid])
    lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
    jtype = "hinge" if int(model.jnt_type[jid]) == mujoco.mjtJoint.mjJNT_HINGE else "slide"
    # declared direction: convert_info holds it for the TARGET joint only, so it is
    # dropped for any other joint. None = unconstrained flip.
    is_target = jname == info.get("target_joint")
    declared_direction = info.get("target_joint_declared_direction") if is_target else None
    opposite_travel = info.get("target_joint_opposite_travel") if is_target else None
    # relative small-range floor (a 5 mm trigger is not `range_too_small`). Arm-gated:
    # it is `degenerate_range`'s repair, so only `degenerate_floor_relaxed` arms use it;
    # others keep the absolute floor and the as-authored baseline does not move.
    relaxed = bool(info.get("degenerate_floor_relaxed"))
    micro_actuator = (info.get("target_joint_micro_actuator")
                      if is_target and relaxed else None)
    extent_m = info.get("object_extent_m") if relaxed else None
    # handle body + geom. `or`, not get()'s default: "handle_geom": null exists as a key,
    # and mj_name2id(..., None) SEGFAULTS (common on handle-less assets).
    if hbody_name:
        # an extra leaf: the target's handle geom is on a different body
        hbody = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hbody_name)
        hgeom = -1
    else:
        hbody = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                  info.get("handle_body") or "")
        hgeom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                  info.get("handle_geom") or "handle_bar")
    # no handle geom: the body origin sits on the hinge axis (zero lever, no force), so
    # use the free edge: the body-local geom position farthest from the axis.
    fallback = None
    if hgeom < 0 and hbody >= 0:
        anchor = np.asarray(model.jnt_pos[jid], float)
        axis = np.asarray(model.jnt_axis[jid], float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        best, best_d = None, -1.0
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != hbody:
                continue
            p = np.asarray(model.geom_pos[g], float)
            r = (p - anchor) - np.dot(p - anchor, axis) * axis
            d = float(np.linalg.norm(r))
            if d > best_d:
                best, best_d = p, d
        if best is not None and best_d > 1e-4:
            fallback = best
    # `range_is_ours` is not carried: its consumers read convert_info directly.
    return dict(jname=jname, jid=jid, qadr=qadr, dadr=dadr, lo=lo, hi=hi,
                jtype=jtype, hbody=hbody, hgeom=hgeom, fallback_local=fallback,
                declared_direction=declared_direction,
                opposite_travel=opposite_travel,
                micro_actuator=micro_actuator, extent_m=extent_m)


def _handle_point(model, data, R):
    """World force-application point: the picked rim vertex, else the handle geom
    centroid, else the free-edge point, else the body origin."""
    if R.get("happ_local") is not None and R["hgeom"] >= 0:
        g = R["hgeom"]
        return data.geom_xpos[g] + data.geom_xmat[g].reshape(3, 3) @ R["happ_local"]
    if R["hgeom"] >= 0:
        return data.geom_xpos[R["hgeom"]].copy()
    if R.get("fallback_local") is not None:
        b = R["hbody"]
        Rm = data.xmat[b].reshape(3, 3)
        return data.xpos[b] + Rm @ R["fallback_local"]
    return data.xpos[R["hbody"]].copy()


#: arms within this fraction of the best count as equal (every height on a vertical
#: hinge's free edge ties), so the pull point can move along the axis for free.
ARM_TIE_BAND = 0.98


def _vertex_arms(model, data, g, anchor, axis):
    """``(v_local, v_world, arm)`` for one mesh geom's vertices, arms measured
    perpendicular to the hinge axis. ``None`` for a geom with no mesh."""
    if g < 0 or model.geom_dataid[g] < 0:
        return None
    mid = int(model.geom_dataid[g])
    adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    v_local = model.mesh_vert[adr: adr + num].astype(np.float64)
    xmat = data.geom_xmat[g].reshape(3, 3)
    v_world = v_local @ xmat.T + data.geom_xpos[g]
    rel = v_world - anchor
    arm = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
    return v_local, v_world, arm


def _leaf_geoms(model, R):
    """Every collidable (group-3) geom on the leaf body."""
    return [g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == R["hbody"] and int(model.geom_group[g]) == 3]


def lower_pull_point(model, data, R, band: float = ARM_TIE_BAND) -> float | None:
    """Among leaf vertices with arm within ``band`` of the best, pull at the LOWEST.

    Same opening torque, far less carcass tipping moment (the fairer free-base test).
    A slide ties everywhere (``F . axis``); a horizontal hinge keeps its point.
    Returns the world z of the point, or ``None`` if there are no mesh vertices
    (point unchanged).
    """
    anchor, axis = data.xanchor[R["jid"]], data.xaxis[R["jid"]]
    slide = R["jtype"] != "hinge"
    best_arm = 0.0
    scanned = []
    # dict.fromkeys: the handle geom is usually also a leaf geom
    for g in dict.fromkeys(_leaf_geoms(model, R)
                           + ([int(R["hgeom"])] if R["hgeom"] >= 0 else [])):
        v = _vertex_arms(model, data, g, anchor, axis)
        if v is None:
            continue
        scanned.append((g, v))
        best_arm = max(best_arm, float(v[2].max()))
    if not scanned or (not slide and best_arm <= 1e-6):
        return None
    pick = None
    for g, (v_local, v_world, arm) in scanned:
        near = (np.arange(len(arm)) if slide
                else np.flatnonzero(arm >= band * best_arm))
        if not len(near):
            continue
        k = int(near[np.argmin(v_world[near, 2])])
        if pick is None or v_world[k, 2] < pick[0]:
            pick = (float(v_world[k, 2]), g, v_local[k].copy(), float(arm[k]))
    if pick is None:
        return None
    z, g, local, arm = pick
    R["hgeom"], R["happ_local"], R["rim_arm"] = g, local, arm
    R["pull_point"] = "low_rim"
    R["pull_height_m"] = z
    return z


def _current_arm(model, data, R) -> float:
    """Moment arm of the current pull point.

    Guards the leaf-rim fallback: a primitive handle has no mesh vertices, and the rim
    can be a shorter lever than its centroid.
    """
    anchor = np.asarray(data.xanchor[R["jid"]], float)
    axis = np.asarray(data.xaxis[R["jid"]], float)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    rel = _handle_point(model, data, R) - anchor
    return float(np.linalg.norm(rel - np.dot(rel, axis) * axis))


def _pick_rim_point(model, data, R):
    """Pick the max-arm vertex of the handle geom, or of the whole leaf when the handle's
    best arm is under half the leaf's (a latch near the hinge starves the torque).
    Stored geom-local so it co-rotates. Hinges only."""
    if R["jtype"] != "hinge":
        return
    anchor = data.xanchor[R["jid"]]
    axis = data.xaxis[R["jid"]]

    def best_vertex(g):
        v = _vertex_arms(model, data, g, anchor, axis)
        if v is None:
            return None
        v_local, v_world, arm = v
        rel = v_world - anchor
        k = int(np.argmax(arm))
        # among tied arms take the one nearest the geom's axial middle (a hand
        # pulls the handle's middle, not a tip)
        near = np.flatnonzero(arm >= ARM_TIE_BAND * arm[k])
        if len(near) > 1:
            a_ax = rel @ axis
            mid = 0.5 * (float(a_ax.min()) + float(a_ax.max()))
            k = int(near[np.argmin(np.abs(a_ax[near] - mid))])
        return float(arm[k]), v_local[k].copy()

    handle_best = best_vertex(R["hgeom"])
    leaf_best, leaf_geom = None, -1
    for g in _leaf_geoms(model, R):
        b = best_vertex(g)
        if b is not None and (leaf_best is None or b[0] > leaf_best[0]):
            leaf_best, leaf_geom = b, g
    if handle_best is not None and (leaf_best is None or handle_best[0] >= 0.5 * leaf_best[0]):
        R["happ_local"], R["rim_arm"] = handle_best[1], handle_best[0]
    elif leaf_best is not None and leaf_best[0] > _current_arm(model, data, R):
        R["hgeom"] = leaf_geom          # apply at the leaf's far rim instead
        R["happ_local"], R["rim_arm"] = leaf_best[1], leaf_best[0]
        R["pull_point"] = "leaf_rim"


def _jac_dir(model, data, R):
    """Unit point-Jacobian column for the DOF at the handle, or None. UNSIGNED: the
    caller fixes the open/close sign (a per-step sign flips at the range midpoint)."""
    p = _handle_point(model, data, R)
    jacp = MP.jacp(model, data, p, R["hbody"])
    d = jacp[:, R["dadr"]].copy()
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None
    return d / n


def _apply_at_handle(model, data, R, force_vec):
    """Set xfrc_applied so ``force_vec`` acts at the handle point on the handle body."""
    data.xfrc_applied[R["hbody"]] = 0.0
    if force_vec is None:
        return
    p = _handle_point(model, data, R)
    com = data.xipos[R["hbody"]].copy()
    data.xfrc_applied[R["hbody"], :3] = force_vec
    data.xfrc_applied[R["hbody"], 3:] = np.cross(p - com, force_vec)


def _apply_at_dof(model, data, R, tau):
    """**A6b**: ``data.qfrc_applied[dofadr] = tau`` — the mechanism alone, no handle.

    Upper bound on A6, blind to handle defects. ``qfrc_applied`` **bypasses**
    ``forcerange``/``actuatorfrclimited`` (those clamp actuators), so the sweep carries
    its own ``k_max``.
    """
    data.qfrc_applied[R["dadr"]] = 0.0 if tau is None else float(tau)


def _actuator(model, R, force: float):
    """``(apply, limit)`` for :func:`simsure.sim.rollouts.primitives.drive`. ``apply(data, u)`` takes a
    signed generalized effort along +q (``None`` = off); ``limit(data)`` is in the same
    units. ``R["actuate_dof"]`` (A6b/A8b): effort is the DOF force, limit ``force``.
    Else a handle point force along the Jacobian (A6/A8), limit ``force`` x current arm."""
    if R.get("actuate_dof"):
        return (lambda data, u: _apply_at_dof(model, data, R, u)), float(force)

    def col(data):
        p = _handle_point(model, data, R)
        return MP.jacp(model, data, p, R["hbody"])[:, R["dadr"]]

    def apply(data, u):
        c = None if u is None else col(data)
        n2 = 0.0 if c is None else float(c @ c)
        _apply_at_handle(model, data, R, c * (u / n2) if n2 > 1e-18 else None)

    return apply, (lambda data: float(force) * float(np.linalg.norm(col(data))))


def _free_qadr(model) -> int | None:
    """qpos address of the base freejoint, None when the carcass is welded."""
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            return int(model.jnt_qposadr[j])
    return None


def degenerate_floor(model, data, R) -> float:
    """Declared span below which a joint is degenerate: 3 deg for a hinge; for a slide
    max(2 mm, 5 % of the leaf subtree's extent along the axis)."""
    if R["jtype"] == "hinge":
        return T.DEGEN_HINGE_RAD
    axis = np.asarray(data.xaxis[R["jid"]], float)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    root = int(model.jnt_bodyid[R["jid"]])
    sub = {root}
    for b in range(root + 1, model.nbody):          # children follow their parent
        if int(model.body_parentid[b]) in sub:
            sub.add(b)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    pts = [data.geom_xpos[g] + (model.geom_aabb[g, :3] + corners * model.geom_aabb[g, 3:])
           @ data.geom_xmat[g].reshape(3, 3).T
           for g in range(model.ngeom) if int(model.geom_bodyid[g]) in sub]
    ext = float(np.ptp(np.vstack(pts) @ axis)) if pts else 0.0
    return max(T.DEGEN_SLIDE_M, T.DEGEN_SLIDE_LEAF_FRAC * ext)


def degenerate_threshold(jtype, *, micro: bool = False,
                         extent_m: float | None = None) -> float:
    """The converter's small-range line; the probe only flags below it ``small_travel``.
    A slide is relative to the object's longest side, a hinge relaxed only for a named
    micro-actuator; else 15 deg / 5 cm."""
    if jtype == "hinge":
        return PLAUSIBLE_MICRO_HINGE_RAD if micro else DEGENERATE_HINGE_RAD
    if extent_m:
        return min(DEGENERATE_SLIDE_M, PLAUSIBLE_SLIDE_FRACTION * float(extent_m))
    return DEGENERATE_SLIDE_M


def flip_joint_direction(model, data, R, q_rest: float,
                         opposite_travel: float | None = None) -> float:
    """Reverse the joint axis, mirroring travel about the current rest pose; returns
    ``-q_rest``. Exact and self-inverse: ``q' = -q`` keeps the rest pose bit-identical.

    Diagnostic only (``opens_flipped``): flipping inside the gate would score leaves
    swept through the carcass as opening.
    ``opposite_travel`` bounds the flipped range to ``[-q_rest, -lo + allow]``; zero
    raises. ``None`` mirrors the range unbounded.
    """
    jid, qadr = R["jid"], R["qadr"]
    if opposite_travel is not None and opposite_travel <= 0.0:
        raise ValueError(
            "refusing to flip: the annotation declares zero travel that way. A leaf "
            "that will not open the declared way is a defect of the asset, not of the "
            "sign we guessed.")
    model.jnt_axis[jid] = -np.asarray(model.jnt_axis[jid], dtype=float)
    lo0, hi0 = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
    if opposite_travel is None:
        # the kept magnitude carried across, unbounded by any annotation
        lo, hi = lo0 - 2.0 * q_rest, hi0 - 2.0 * q_rest
    else:
        # both ends: rest pose to `allow` past the declared lower limit (clamping only
        # the far end would re-drive forward or widen the range; test_declared_direction)
        span0 = abs(hi0 - lo0)
        allow = min(float(opposite_travel), span0)
        lo, hi = -q_rest, -lo0 + allow
    model.jnt_range[jid] = [lo, hi]
    R["lo"], R["hi"] = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
    data.qpos[qadr] = -q_rest
    mujoco.mj_forward(model, data)
    return -float(q_rest)


# --- one pull setup for A6, A6b, A8, A8b -------------------------------------------
def setup_pull(model, data, R, *, at_dof: bool = False, low_pull: bool = False) -> float:
    """Set where the drive enters on the settled pose; returns the pull lever (0 at DOF).

    Handle drive: rim point, optionally lowered, records ``pull_arm`` (and ``rim_arm``
    on a hinge). DOF drive picks no point."""
    if R["hgeom"] < 0 and R.get("fallback_local") is not None:
        R["pull_point"] = "free_edge"
    if at_dof:
        R["actuate_dof"], R["pull_point"] = True, "dof"
        return 0.0
    _pick_rim_point(model, data, R)
    if low_pull:
        lower_pull_point(model, data, R)
    arm = pull_arm(model, data, R)
    R["pull_arm"] = arm
    if R["jtype"] == "hinge":
        R["rim_arm"] = arm
    return arm


def pull_force(model, data, R, *, force=None, law: str = DEFAULT_FORCE_LAW,
               force_k: float = K_TORQUE_DEFAULT, at_dof: bool = False,
               tau_ref: float | None = None) -> dict:
    """Effort limit for one drive: ``force`` (N at the handle; N·m or N at the DOF),
    ``m_leaf``, ``torque`` (law ingredients or None), ``source``, ``na_reason`` (set
    when no mass-scaled law applies; never floored). DOF: ``k * tau_ref``; handle:
    explicit, torque law, or a legacy law."""
    out = {"force": force, "m_leaf": leaf_mass(model, R), "torque": None,
           "source": "explicit", "na_reason": None}
    if at_dof and tau_ref is not None:
        # A6b rungs reuse the sweep's tau_ref; re-measuring would mj_forward mid-rollout
        out.update(force=float(force_k) * float(tau_ref), source="torque_law")
    elif at_dof:
        ref = torque_reference(model, data, R)
        out["m_leaf"] = ref["leaf_mass_kg"]
        if ref["tau_ref"] <= 0.0:
            out["na_reason"] = ("leaf_mass_unmeasurable" if ref["leaf_mass_kg"] <= 0.0
                                else "zero_reference_torque")
            return out
        out["force"] = float(force_k) * float(ref["tau_ref"])
        out["torque"] = {**ref, "torque_Nm": out["force"]}
        out["source"] = "torque_law"
    elif force is not None:
        pass
    elif law == FORCE_LAW_TORQUE:
        ti = torque_force(model, data, R, k=force_k)
        out.update(force=ti["force_N"], m_leaf=ti["leaf_mass_kg"], torque=ti,
                   source="torque_law", na_reason=ti["na_reason"])
    else:
        out["force"], out["m_leaf"] = test_force(
            model, R, light_leaf_scaling=(law == FORCE_LAW_LEGACY_LIGHT))
        out["source"] = ("scaled_to_leaf_mass_light" if law == FORCE_LAW_LEGACY_LIGHT
                         else "scaled_to_leaf_mass")
        if R.get("pull_point") == "free_edge" and R["jtype"] == "hinge":
            out["force"] = free_edge_force(out["force"])
    return out


def _r4(x):
    return None if x is None else round(float(x), 4)


def pull_fields(info, R) -> dict:
    """The joint and pull-point fields every articulation record carries."""
    return {"joint": R["jname"], "joint_type": R["jtype"], "range": [R["lo"], R["hi"]],
            "handle_geom": info.get("handle_geom"), "handle_source": info.get("handle_source"),
            "rim_arm_m": _r4(R.get("rim_arm")), "pull_arm_m": round(float(R.get("pull_arm", 0.0)), 4),
            "pull_point": R.get("pull_point", "handle"), "pull_height_m": _r4(R.get("pull_height_m"))}


def torque_fields(ti: dict | None, applied: bool = True) -> dict:
    """The torque law's ingredients on a record (empty when no torque law ran)."""
    if not ti:
        return {}
    return {"torque_ref_Nm": round(ti["tau_ref"], 4),
            **({"torque_applied_Nm": round(ti["torque_Nm"], 4)} if applied else {}),
            **{f"torque_{k}_Nm": round(ti[f"tau_{k}"], 4)
               for k in ("hold", "need", "move") if f"tau_{k}" in ti},
            "torque_gravity_Nm": round(ti["tau_g"], 4),
            "torque_floor_Nm": round(ti["tau_floor"], 4), "cg_arm_m": round(ti["r_cg"], 4)}


def write_json(asset_dir, name: str, verdict: dict) -> None:
    """Persist a gate verdict (minus the bulky verifier summary) next to the model."""
    try:
        p = Path(asset_dir) / name
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: v for k, v in verdict.items() if k != "verifier"},
                                  indent=1, default=float))
        tmp.replace(p)
    except Exception as e:                                            # noqa: BLE001
        verdict["artifact_error"] = str(e)


# --- floor support geometry (G6, A8) -------------------------------------------
# the pure 2-D helpers live in `support_geom` (mujoco-free); re-exported here
from simsure.core.support_geom import (
    _cross2,
    _poly_area,
    analytic_tip_deg,
    hull_2d,
    polygon_margin,
    weakest_direction,
)


def body_on_floor(model, data, bid: int) -> bool:
    """Is this body touching the floor? Separates a leaf dragging on the floor (no plinth
    clearance; hidden when the base is welded) from a plain failure to open."""
    from simsure.sim import floor_scene
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor_scene.FLOOR_GEOM)
    for c in range(data.ncon):
        con = data.contact[c]
        if fid not in (con.geom1, con.geom2):
            continue
        other = con.geom2 if con.geom1 == fid else con.geom1
        if int(model.geom_bodyid[other]) == bid:
            return True
    return False


def support_state(model, data, tol: float | None = None) -> dict:
    """Tip geometry of a resting asset, no stepping. Footprint = collider points within
    ``tol`` of the floor (:func:`floor_scene.support_points`); the CoM is projected
    ALONG GRAVITY (the ramp tilts it), so ``margin < 0`` means it crossed the edge.
    Keys: ``pts``, ``com``, ``poly``, ``margin``, ``mass``, ``com_height``, ``weakest_xy``."""
    from simsure.sim import floor_scene
    pts = floor_scene.support_points(model, data, tol)
    com = np.asarray(data.subtree_com[0], dtype=float)
    g = np.asarray(model.opt.gravity, float)
    z0 = float(pts[:, 2].mean()) if len(pts) else 0.0
    t = (com[2] - z0) / max(-g[2], 1e-9)
    proj = com[:2] + t * g[:2]
    poly = hull_2d(pts[:, :2]) if len(pts) else np.empty((0, 2))
    margin = polygon_margin(poly, proj) if len(poly) else float("-inf")
    return {
        "pts": pts, "com": com, "poly": poly, "margin": margin,
        "mass": float(model.body_subtreemass[0]),
        "com_height": float(com[2] - z0),
        "weakest_xy": (weakest_direction(poly, proj) if len(poly) >= 2
                       else np.array([1.0, 0.0])),
    }


def carcass_pull_cap(model, data, R) -> dict:
    """A8's handle-force ceiling on the free carcass: PULL_CARCASS_FRAC of the
    smaller of the quasi-static tip force ``W * margin / h`` (weakest support edge,
    ``h`` = pull point height over the footprint) and slide force ``mu * W`` (``mu`` =
    the friction MuJoCo applies at the floor contacts). ``cap_N`` is None when the
    carcass has no positive support margin (it does not rest; G1's question)."""
    from simsure.sim import floor_scene
    s = support_state(model, data)
    W = s["mass"] * GRAVITY
    mu = floor_scene.floor_friction_effective(model, data)
    mu = float(floor_scene.FLOOR_FRICTION[0] if mu is None else mu)
    z0 = float(s["pts"][:, 2].mean()) if len(s["pts"]) else 0.0
    h = max(float(_handle_point(model, data, R)[2]) - z0, 1e-6)
    margin = float(s["margin"])
    tip = W * margin / h if np.isfinite(margin) and margin > 0 else None
    cap = None if tip is None else T.PULL_CARCASS_FRAC * min(tip, mu * W)
    return {"cap_N": cap, "tip_N": tip, "slide_N": mu * W, "pull_height_m": h}


def _leaf_drift(model, data, q0) -> float:
    """Largest movement of any non-free DOF since ``q0`` — the pinning's own check."""
    worst = 0.0
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            adr = int(model.jnt_qposadr[j])
            worst = max(worst, abs(float(data.qpos[adr] - q0[adr])))
    return worst


def _r(x, nd=2):
    return None if x is None else round(float(x), nd)


def _friction_band(mu, cone) -> tuple[float, float] | None:
    """Slip-onset angle band (deg): atan(mu) for an elliptic cone; [atan(mu/sqrt2),
    atan(mu)] for the default pyramidal cone (weakest along the diagonal)."""
    if mu is None:
        return None
    hi = float(np.degrees(np.arctan(mu)))
    if int(cone) == MP.CONE_ELLIPTIC:
        return hi, hi
    return float(np.degrees(np.arctan(mu / np.sqrt(2.0)))), hi


