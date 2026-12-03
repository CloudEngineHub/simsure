"""Wheels: which joints of a model are wheels (or caster swivels), and whether the
object has wheels at all when none of them can turn.

Evidence, combined:

* **joints**: a hinge that is continuous (unlimited, or a range of a full turn), or
  whose joint/body name says wheel/caster, or is the converter's spinner target
  (`convert_info.leaf_spinner`), AND whose moving geometry is a small near-cylinder
  about the hinge axis, axis roughly horizontal, reaching the lowest 15 % of the
  object's height. A vertical hinge between such a wheel and the carcass is its caster
  swivel.
* **geometry alone**: two or more single collider hulls that pass the same cylinder
  test (axis = the hull's thinnest direction): wheels fused into the body.
* **the VLM**: the object prior's `mobility` field (in ``info``) when present.

`status`: ``wheels`` (two or more turnable wheel joints), ``wheels_fused`` (wheels by
geometry or VLM, or a single turnable wheel among welded ones: the roll test is n/a),
``none``.

The same joints are the A3 ``rotating_part`` class (:func:`rotating_parts`): a wheel
or spinner that turns under gravity has no closed state to leave, so its drift is
recorded and not counted as opening by itself.
"""
from __future__ import annotations

import re

import numpy as np

from simsure.core import mjproto as MP

#: a moving part is "low" when its bottom is within this fraction of the object's
#: height from the object's bottom. rel.
LOW_FRAC = 0.15
#: a wheel's diameter is at most this fraction of the object's largest extent. rel.
SMALL_FRAC = 0.75
#: coefficient of variation of the per-sector outer radius that still reads as round.
ROUND_CV = 0.15
#: a fused wheel's bottom is within this fraction of the height of the object's bottom,
#: and its width at most DISK_WIDTH x its diameter. rel.
FLOOR_TOUCH = 0.03
DISK_WIDTH = 0.7
#: |axis . z| below this = a horizontal axle; above SWIVEL_Z = a vertical swivel.
AXLE_Z = 0.5
SWIVEL_Z = 0.8
#: a continuous joint's range, when the converter wrote one. rad.
FULL_TURN = 2.0 * np.pi - 0.2
SECTORS = 16
_ROUND = (MP.GEOM_CYLINDER, MP.GEOM_CAPSULE, MP.GEOM_SPHERE, MP.GEOM_ELLIPSOID)
WHEEL_RE = re.compile(r"wheel|caster|castor|tyre|tire|roller", re.I)
#: the A3 exemption class these joints belong to.
ROTATING_PART = "rotating_part"


def _geom_points(model, data, g: int) -> np.ndarray:
    """World points bounding geom ``g``: mesh vertices, else its AABB corners."""
    gx, gm = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
    if int(model.geom_type[g]) == MP.GEOM_MESH and model.geom_dataid[g] >= 0:
        mid = int(model.geom_dataid[g])
        adr, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        loc = np.asarray(model.mesh_vert[adr:adr + n], float)
    elif int(model.geom_type[g]) in _ROUND:
        # round primitives: sample their surface (AABB corners would read square)
        s = np.asarray(model.geom_size[g], float)
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], 1)
        typ = int(model.geom_type[g])
        if typ == MP.GEOM_CYLINDER:
            loc = np.vstack([ring * s[0] + [0, 0, z] for z in (-s[1], s[1])])
        elif typ == MP.GEOM_CAPSULE:
            loc = np.vstack([ring * s[0] + [0, 0, z] for z in (-s[1], s[1])]
                            + [[[0, 0, -s[1] - s[0]], [0, 0, s[1] + s[0]]]])
        else:                                           # sphere / ellipsoid
            r = s if typ == MP.GEOM_ELLIPSOID else np.repeat(s[0], 3)
            loc = np.vstack([ring, ring[:, [0, 2, 1]], ring[:, [2, 0, 1]]]) * r
    else:
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        loc = c + corners * h
    return gx + loc @ gm.T


def _colliders(model) -> list[int]:
    return [g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) != 0
            and (model.geom_contype[g] or model.geom_conaffinity[g])
            and int(model.geom_type[g]) != MP.GEOM_PLANE]


def _subtree(model, root: int) -> set[int]:
    out = {root}
    for b in range(root + 1, model.nbody):
        p = int(model.body_parentid[b])
        if p in out:
            out.add(b)
    return out


def round_about(pts: np.ndarray, anchor, axis) -> dict | None:
    """Is ``pts`` a near-cylinder about the line (anchor, axis)? Returns the radius,
    width along the axis and the roundness CV, or None if it is not round."""
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    rel = np.asarray(pts, float) - np.asarray(anchor, float)
    along = rel @ a
    radial = rel - np.outer(along, a)
    r = np.linalg.norm(radial, axis=1)
    if len(r) < 8 or float(r.max()) <= 1e-6:
        return None
    e1 = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    ang = np.arctan2(radial @ e2, radial @ e1)
    sec = np.floor((ang + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    rmax = np.array([r[sec == k].max() if np.any(sec == k) else 0.0 for k in range(SECTORS)])
    filled = int(np.count_nonzero(rmax > 0.5 * r.max()))
    if filled < SECTORS - 2:
        return None
    cv = float(np.std(rmax[rmax > 0]) / (np.mean(rmax[rmax > 0]) + 1e-12))
    if cv > ROUND_CV:
        return None
    return {"radius_m": round(float(rmax.max()), 4),
            "width_m": round(float(along.max() - along.min()), 4), "round_cv": round(cv, 3)}


def detect(model, data, info: dict | None = None) -> dict:
    """Wheel evidence for a compiled model in its current pose (call ``mj_forward``)."""
    info = info or {}
    cols = _colliders(model)
    if not cols:
        return {"status": "none", "wheel_joints": [], "swivel_joints": [], "evidence": {}}
    pts_by_geom = {g: _geom_points(model, data, g) for g in cols}
    allp = np.vstack(list(pts_by_geom.values()))
    lo, hi = allp.min(0), allp.max(0)
    H = float(hi[2] - lo[2]) or 1e-9
    big = float(max(hi - lo))
    zlow = float(lo[2]) + LOW_FRAC * H

    by_body: dict[int, list[int]] = {}
    for g in cols:
        by_body.setdefault(int(model.geom_bodyid[g]), []).append(g)
    target = info.get("target_joint")
    spinner_target = bool(info.get("leaf_spinner"))

    wheels, ev = [], {}
    for j in range(model.njnt):
        if int(model.jnt_type[j]) != MP.JNT_HINGE:
            continue
        name = MP.id2name(model, MP.OBJ_JOINT, j) or f"joint{j}"
        b = int(model.jnt_bodyid[j])
        bname = MP.id2name(model, MP.OBJ_BODY, b) or ""
        rng = model.jnt_range[j]
        continuous = (not model.jnt_limited[j]) or float(rng[1] - rng[0]) >= FULL_TURN
        named = bool(WHEEL_RE.search(name) or WHEEL_RE.search(bname))
        spin = spinner_target and name == target
        if not (continuous or named or spin):
            continue
        gs = [g for bb in _subtree(model, b) for g in by_body.get(bb, [])]
        if not gs:
            continue
        p = np.vstack([pts_by_geom[g] for g in gs])
        axis = data.xaxis[j].copy()
        if abs(axis[2]) >= AXLE_Z:
            continue
        rd = round_about(p, data.xanchor[j], axis)
        low = float(p[:, 2].min()) <= zlow
        small = rd is not None and 2 * rd["radius_m"] <= SMALL_FRAC * big
        ev[name] = {"continuous": bool(continuous), "named": named, "spinner": spin,
                    "round": rd, "low": low, "small": small}
        if rd is not None and low and small:
            wheels.append(j)

    # caster swivels: vertical hinges on the path from a wheel up to the carcass
    swivels = set()
    for j in wheels:
        b = int(model.body_parentid[int(model.jnt_bodyid[j])])
        while b > 0 and int(model.body_parentid[b]) > 0:      # stop at the carcass
            js = [k for k in range(model.njnt) if int(model.jnt_bodyid[k]) == b]
            if js and not all(int(model.jnt_type[k]) == MP.JNT_HINGE
                              and abs(float(data.xaxis[k][2])) >= SWIVEL_Z for k in js):
                break
            swivels.update(js)
            b = int(model.body_parentid[b])

    # fused: single hulls that are wheels by shape, on no turnable joint. Stricter than
    # the jointed test (under the loose one, cherries, a can of peas and a camera lens
    # read as wheels): a thin disk (width <= DISK_WIDTH x diameter) standing on the
    # floor, and at least two of them with parallel axles, similar radii and centres
    # more than a diameter apart (two halves of one hull are not two wheels).
    cand = []
    if not wheels:
        zfloor = float(lo[2]) + FLOOR_TOUCH * H
        for g, p in pts_by_geom.items():
            c = p.mean(0)
            w, v = np.linalg.eigh(np.cov((p - c).T))
            axis = v[:, 0]                              # thinnest direction
            if abs(axis[2]) >= AXLE_Z:
                continue
            rd = round_about(p, c, axis)
            if (rd is not None and float(p[:, 2].min()) <= zfloor
                    and 2 * rd["radius_m"] <= SMALL_FRAC * big
                    and rd["width_m"] <= DISK_WIDTH * 2 * rd["radius_m"]):
                cand.append((g, c, axis, rd["radius_m"]))
    fused = set()
    for i, (g1, c1, a1, r1) in enumerate(cand):
        for g2, c2, a2, r2 in cand[i + 1:]:
            if (abs(float(a1 @ a2)) > 0.8 and abs(r1 - r2) <= 0.25 * max(r1, r2)
                    and float(np.linalg.norm(c1 - c2)) > 2 * max(r1, r2)):
                fused.update((g1, g2))
    fused = [MP.id2name(model, MP.OBJ_GEOM, g) or f"geom{g}"
             for g in sorted(fused)]
    vlm = info.get("mobility")
    if len(wheels) >= 2:
        status = "wheels"
    elif fused or vlm == "wheels" or wheels:
        # one turnable wheel among welded ones (converters keep only the target
        # joint) cannot roll the object: the roll test is n/a, like fused wheels
        status = "wheels_fused"
    else:
        status = "none"
    jn = lambda j: MP.id2name(model, MP.OBJ_JOINT, j) or f"joint{j}"
    return {"status": status,
            "wheel_joints": [jn(j) for j in wheels],
            "swivel_joints": [jn(j) for j in sorted(swivels)],
            "fused_hulls": fused[:12], "vlm_mobility": vlm,
            "evidence": dict(list(ev.items())[:12])}


def roll_direction(model, data, joints) -> np.ndarray:
    """Floor direction a wheeled object rolls in: perpendicular to its axles (the
    principal horizontal direction of the wheel-joint axes, sign-free)."""
    ax = []
    for name in joints:
        j = MP.name2id(model, MP.OBJ_JOINT, name)
        if j >= 0:
            a = np.array(data.xaxis[j][:2], float)
            if np.linalg.norm(a) > 1e-6:
                ax.append(a / np.linalg.norm(a))
    if not ax:
        return np.array([1.0, 0.0])
    M = sum(np.outer(a, a) for a in ax)
    w, v = np.linalg.eigh(M)
    a = v[:, -1]
    return np.array([-a[1], a[0]])


def rotating_parts(model, data, info: dict | None = None) -> dict[str, str]:
    """Joints in the A3 ``rotating_part`` class -> why: every continuous hinge, the
    converter's spinner target, detected wheels and caster swivels."""
    info = info or {}
    out = {}
    for j in range(model.njnt):
        if int(model.jnt_type[j]) != MP.JNT_HINGE:
            continue
        name = MP.id2name(model, MP.OBJ_JOINT, j) or f"joint{j}"
        rng = model.jnt_range[j]
        if (not model.jnt_limited[j]) or float(rng[1] - rng[0]) >= FULL_TURN:
            out[name] = "continuous"
    if info.get("leaf_spinner") and info.get("target_joint"):
        out.setdefault(str(info["target_joint"]), "spinner")
    w = detect(model, data, info)
    for n in w["wheel_joints"]:
        out[n] = "wheel"
    for n in w["swivel_joints"]:
        out[n] = "caster_swivel"
    return out
