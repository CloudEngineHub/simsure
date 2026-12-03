"""Articulation diagnostic for one-leaf authored models (`check_model`): recorded in
`convert_info.articulation`, never a gate.
"""
from __future__ import annotations

import numpy as np
import mujoco
from scipy.optimize import minimize


# leaf seated against the carcass: rest gap below this (m) is "attached"
ATTACH_GAP_TOL_M = 0.02
# opening must not deepen leaf<->carcass penetration by more than this (m)
PEN_GROWTH_TOL_M = 0.01
# free edge must move at least this far along the front normal over the sweep (m)
OUTWARD_MIN_M = 0.02
_DISTMAX = 0.20

_AXIS = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0),
         "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}


def _grp3(model, body):
    return [g for g in range(model.ngeom)
            if int(model.geom_group[g]) == 3 and int(model.geom_bodyid[g]) == body]


def _obb_penetration(pa, Ra, ha, pb, Rb, hb):
    """SAT on two oriented boxes -> (intersecting, min translational overlap).

    The 15 standard axes: 3 face normals each, 9 edge cross products. If any axis
    separates them the boxes are disjoint; otherwise the smallest overlap along a
    tested axis is the penetration depth."""
    A = [Ra[:, i] for i in range(3)]
    B = [Rb[:, i] for i in range(3)]
    t = pb - pa
    axes = A + B + [np.cross(a, b) for a in A for b in B]
    depth = np.inf
    for L in axes:
        n = np.linalg.norm(L)
        if n < 1e-9:                       # parallel edges: the face normals cover it
            continue
        L = L / n
        rA = float(np.sum([ha[i] * abs(np.dot(A[i], L)) for i in range(3)]))
        rB = float(np.sum([hb[i] * abs(np.dot(B[i], L)) for i in range(3)]))
        overlap = rA + rB - abs(float(np.dot(t, L)))
        if overlap <= 0.0:
            return False, 0.0
        depth = min(depth, overlap)
    return True, float(depth)


def _box_box_gap(pa, Ra, ha, pb, Rb, hb):
    """Signed separation between two oriented boxes: >0 apart, <0 interpenetrating
    by that depth.

    ``mj_geomDistance`` is not usable here: MuJoCo's specialised box-box collider
    reports contacts rather than distances, so for two boxes 93 mm apart it returns
    0.0 (and distmax when nothing is found), which would mark a detached door as
    "attached". Disjoint boxes get the true distance: minimise |x-y| with x,y
    constrained to the boxes. Affine maps of a convex objective -> the bounded
    minimisation is convex, so L-BFGS-B is globally optimal. Overlapping boxes get SAT
    depth -- clamping those to 0 would make every penetration-growth metric zero on
    box-collider assets, so a door driving through its carcass would read like a door
    resting against it.
    """
    hit, depth = _obb_penetration(pa, Ra, ha, pb, Rb, hb)
    if hit:
        return -depth

    def f(t):
        x = pa + Ra @ (ha * t[:3])
        y = pb + Rb @ (hb * t[3:])
        return float(np.sum((x - y) ** 2))
    best = np.inf
    for t0 in (np.zeros(6), np.concatenate([np.sign(pb - pa), np.sign(pa - pb)])):
        r = minimize(f, t0, method="L-BFGS-B", bounds=[(-1, 1)] * 6)
        best = min(best, float(r.fun))
    return float(np.sqrt(max(best, 0.0)))


def _min_gap(model, data, gs_a, gs_b):
    """Min signed separation over all a-b geom pairs (<0 = interpenetrating).

    Uses the exact box solver for box geoms (what the hybrid converter emits) and
    falls back to mj_geomDistance for mesh hulls, where GJK gives real distances."""
    ft = np.zeros(6)
    out = np.inf
    for a in gs_a:
        for b in gs_b:
            if (model.geom_type[a] == mujoco.mjtGeom.mjGEOM_BOX
                    and model.geom_type[b] == mujoco.mjtGeom.mjGEOM_BOX):
                g = _box_box_gap(data.geom_xpos[a], data.geom_xmat[a].reshape(3, 3),
                                 model.geom_size[a],
                                 data.geom_xpos[b], data.geom_xmat[b].reshape(3, 3),
                                 model.geom_size[b])
            else:
                g = mujoco.mj_geomDistance(model, data, a, b, _DISTMAX, ft)
            out = min(out, g)
    return out


def check_model(model_path, target_joint, carcass_body=None, front_axis=None,
                name="", n_angles=13):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, target_joint)
    qadr = int(model.jnt_qposadr[jid])
    leaf_body = int(model.jnt_bodyid[jid])
    lo, hi = (float(x) for x in model.jnt_range[jid])
    # home = the joint's natural rest (q=0 if the range spans it, else nearest end).
    # Do not assume rest is a range endpoint -- assets keep q=0 as the closed pose
    # even with an asymmetric range (e.g. [-1.20, 0.84]).
    home = 0.0 if lo <= 0.0 <= hi else (lo if abs(lo) < abs(hi) else hi)
    # each limit that differs from home is a candidate open direction; a well-formed
    # door must be openable outward toward at least one, crash-free.
    opens = [e for e in (lo, hi) if abs(e - home) > 1e-3]

    cb = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, carcass_body)
          if carcass_body else int(model.body_parentid[leaf_body]))
    leaf_g = _grp3(model, leaf_body)
    carc_g = _grp3(model, cb)
    if not leaf_g or not carc_g:
        return {"asset": name, "passed": False, "error": "missing group-3 colliders",
                "n_leaf": len(leaf_g), "n_carcass": len(carc_g)}

    hinge = data.xpos[leaf_body].copy()  # joint anchor = leaf body origin
    def _forward():
        cc = np.mean([data.geom_xpos[g] for g in carc_g], axis=0)
        if front_axis in _AXIS:
            n = np.array(_AXIS[front_axis], float)
        else:  # fallback: carcass-center -> hinge, flattened to horizontal
            n = hinge - cc; n[2] = 0
        return n / (np.linalg.norm(n) + 1e-9)

    mujoco.mj_resetData(model, data); data.qpos[qadr] = home; mujoco.mj_forward(model, data)
    free_g = max(leaf_g, key=lambda g: np.linalg.norm(data.geom_xpos[g] - hinge))
    n_front = _forward()
    rest_gap = _min_gap(model, data, leaf_g, carc_g)
    free_home = data.geom_xpos[free_g].copy()
    rest_pen = min(0.0, rest_gap)

    # sweep each candidate open direction; record free-edge outward + max crash
    dirs = []
    for opened in opens:
        worst_pen = 0.0
        free_end = free_home
        for ang in np.linspace(home, opened, n_angles):
            mujoco.mj_resetData(model, data); data.qpos[qadr] = ang; mujoco.mj_forward(model, data)
            worst_pen = min(worst_pen, _min_gap(model, data, leaf_g, carc_g))
            free_end = data.geom_xpos[free_g].copy()
        dirs.append({"limit": round(opened, 3),
                     "outward_mm": round(float((free_end - free_home) @ n_front) * 1000, 1),
                     "pen_growth_mm": round(float((-worst_pen) - (-rest_pen)) * 1000, 1)})
    # the open direction = the outward-most candidate (how the door is meant to open)
    best = max(dirs, key=lambda d: d["outward_mm"]) if dirs else \
        {"limit": home, "outward_mm": 0.0, "pen_growth_mm": 0.0}

    attached = rest_gap <= ATTACH_GAP_TOL_M
    not_backwards = best["outward_mm"] >= OUTWARD_MIN_M * 1000
    no_crash = best["pen_growth_mm"] <= PEN_GROWTH_TOL_M * 1000
    # hard checks = the two geometry-correctness errors: the joint in the wrong place
    # (detached) and swinging the wrong way (backwards). Collider penetration between
    # the (contact-excluded) door/carcass hulls is a fit-quality metric -- a working
    # door can carry it -- so it is a warning here, not a fail.
    rep = {
        "asset": name, "target_joint": target_joint,
        "home_q": round(home, 3),
        "rest_gap_mm": round(rest_gap * 1000, 1),
        "attached": bool(attached),
        "open_limit": best["limit"],
        "free_edge_outward_mm": best["outward_mm"],
        "opens_outward": bool(not_backwards),
        "penetration_growth_mm": best["pen_growth_mm"],
        "no_carcass_crash": bool(no_crash),
        "front_axis": front_axis,
        "directions": dirs,
        "passed": bool(attached and not_backwards),
    }
    fails, warns = [], []
    if not attached:
        fails.append(f"DETACHED: leaf floats {rep['rest_gap_mm']}mm from carcass at rest "
                     f"(tol {ATTACH_GAP_TOL_M*1000:.0f}mm)")
    if not not_backwards:
        fails.append(f"BACKWARDS: free edge moves {rep['free_edge_outward_mm']}mm along front "
                     f"normal (need >= {OUTWARD_MIN_M*1000:.0f}mm outward)")
    if not no_crash:
        warns.append(f"penetration grows {rep['penetration_growth_mm']}mm on opening "
                     f"(contact-excluded collider overlap; see interpart_check)")
    rep["failures"] = fails
    rep["warnings"] = warns
    return rep
