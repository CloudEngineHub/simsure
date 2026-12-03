"""Contact gates: **G2** rest overlap (with contact exclusions removed) and **S1**
inward travel (does opening drive a leaf into its own carcass)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import mujoco

from simsure.core.findings import Finding
from simsure.core.static_pure import PRIMITIVE_COLLIDERS, _na, primitive_points
from simsure.verify.mujoco.static.asset import Asset
from simsure.verify.mujoco.static.cavity import _rest_cavity, _s1_min_cavity_vox


# --- G2 at rest and S1 inward: contact-live readings ------------------------------
def live_contacts(model) -> int:
    """Every collider back to the default contact mask (contype = conaffinity = 1), in
    place; returns how many geoms changed. A geom with contype 0 is visual-only and is
    left alone. The noslip clear (`refine.colliders.exclude_geom_pairs`) switches
    leaf-carcass pairs off through contype/conaffinity bits, so stripping ``<exclude>``
    alone would leave S1 and G2 blind to a leaf driven through its carcass."""
    n = 0
    for g in range(model.ngeom):
        if int(model.geom_contype[g]) and (int(model.geom_contype[g]),
                                           int(model.geom_conaffinity[g])) != (1, 1):
            model.geom_contype[g] = 1
            model.geom_conaffinity[g] = 1
            n += 1
    return n


def no_exclude_model(asset_dir: str | Path) -> mujoco.MjModel:
    """The asset with every contact exclusion removed: ``model_noexclude.xml`` when the
    converter wrote one, else ``model.xml`` with its ``<exclude>`` pairs deleted; and
    every pair switched off by contact bits switched back on (:func:`live_contacts`)."""
    d = Path(asset_dir)
    if (d / "model_noexclude.xml").exists():
        m = mujoco.MjModel.from_xml_path(str(d / "model_noexclude.xml"))
    else:
        spec = mujoco.MjSpec.from_file(str(d / "model.xml"))
        for e in list(spec.excludes):
            spec.delete(e)
        m = spec.compile()
    live_contacts(m)
    return m


def subtree(model, b: int) -> set[int]:
    """``b`` and every body under it (MuJoCo orders parents before children)."""
    out = {int(b)}
    for c in range(int(b) + 1, model.nbody):
        if int(model.body_parentid[c]) in out:
            out.add(c)
    return out


def rest_overlap(model, data) -> dict:
    """G2 at rest: the deepest penetration between two weld groups in the CURRENT pose
    (MuJoCo never collides one weld group with itself), against the size-relative bar
    max(G2_REST_MIN_MM, G2_REST_FRAC * L)."""
    from simsure.core import thresholds as T
    from simsure.sim.records import model_size_L
    worst, pair = 0.0, None
    for c in data.contact[:data.ncon]:
        if -c.dist * 1000.0 > worst:
            worst = -float(c.dist) * 1000.0
            pair = sorted(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                            int(model.geom_bodyid[g])) or str(g)
                          for g in (c.geom1, c.geom2))
    L = model_size_L(model, data)
    bar = max(T.G2_REST_MIN_MM, T.G2_REST_FRAC * L * 1000.0)
    return {"rest_pen_mm": round(worst, 2), "pair": pair, "size_L_m": round(L, 4),
            "bar_mm": round(bar, 2), "ok": bool(worst <= bar)}


def check_g2_rest_overlap(a: Asset) -> Finding:
    """**G2** — no interpenetration at rest, contact exclusions stripped.

    The drive charges only penetration growth over its first frame, so a leaf that
    rests deep inside its carcass opens "cleanly"; this is the check that fails it.
    The exclusions are stripped because ``model.xml`` hides exactly the leaf<->carcass
    overlap the gate asks about. The kinematic range sweep stays a dynamic reading
    (``G2_A4_sweep``)."""
    m = no_exclude_model(a.dir) if a.dir else a.model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = rest_overlap(m, d)
    return Finding("G2_rest_overlap", r["ok"], r["rest_pen_mm"], None, None, detail=r)


def _collider_verts(model, data, bodies: set[int], max_n: int | None = None) -> np.ndarray:
    """World points of the contact-flagged mesh and primitive geoms on ``bodies``
    (seeded sample): mesh vertices, and a surface sample of each primitive."""
    out = []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) not in bodies:
            continue
        if not (int(model.geom_contype[g]) or int(model.geom_conaffinity[g])):
            continue
        mid, gt = int(model.geom_dataid[g]), int(model.geom_type[g])
        if gt == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
            a, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            v = model.mesh_vert[a:a + n]
        elif gt in PRIMITIVE_COLLIDERS:
            v = primitive_points(gt, model.geom_size[g])
        else:
            continue
        out.append(v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    v = np.vstack(out) if out else np.zeros((0, 3))
    if max_n and len(v) > max_n:
        v = v[np.random.default_rng(0).choice(len(v), max_n, replace=False)]
    return v


def s1_inward(model, jid: int, q_end: float, data=None) -> dict:
    """**S1** reading for one joint swept from rest (q = 0, every other joint at
    qpos0) to ``q_end`` on a NO-EXCLUDE model. The leaf (the joint's body subtree) goes
    into the carcass (every other asset body) when the share of its collider vertices
    inside the carcass's convex hull grows by more than S1_HULL_FRAC AND it goes in
    DEEP: either its contact penetration with the carcass grows by S1_PEN_GROWTH_MM, or
    the 95th-percentile depth of its vertices inside that hull grows by S1_DEPTH_FRAC
    of the carcass size. The depth term is geometric, so it also catches a leaf
    swinging into a hollow cavity, where no contact deepens."""
    from scipy.spatial import ConvexHull, Delaunay, QhullError

    from simsure.core import thresholds as T
    d = data if data is not None else mujoco.MjData(model)
    qa = int(model.jnt_qposadr[jid])
    leaf = subtree(model, int(model.jnt_bodyid[jid]))
    rest = set(range(1, model.nbody)) - leaf

    def pose(q):
        d.qpos[:] = model.qpos0
        d.qpos[qa] = q
        mujoco.mj_forward(model, d)

    def pen():
        w = 0.0
        for c in d.contact[:d.ncon]:
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            if (b1 in leaf) != (b2 in leaf) and c.dist < 0:
                w = max(w, -float(c.dist) * 1000.0)
        return w

    pose(0.0)
    car = _collider_verts(model, d, rest)
    try:
        hull = ConvexHull(car) if len(car) >= 4 else None
        tri = Delaunay(car[hull.vertices]) if hull is not None else None
    except QhullError:
        hull = None
    if hull is None:
        return {"n/a": "carcass has no collider volume to be inside of", "q_end": q_end}
    L = float(np.linalg.norm(car.max(0) - car.min(0)))

    def inside():
        """(share of leaf vertices inside the hull, p95 depth inside it in mm)"""
        lv = _collider_verts(model, d, leaf, T.S1_MAX_VERTS)
        if not len(lv):
            return None
        ins = tri.find_simplex(lv) >= 0
        depth = -(lv @ hull.equations[:, :3].T + hull.equations[:, 3]).max(1)
        return float(ins.mean()), float(np.percentile(np.where(ins, depth, 0.0), 95)) * 1000

    r0, p0 = inside(), pen()
    if r0 is None:
        return {"n/a": "leaf has no mesh or primitive colliders", "q_end": q_end}
    p_max, dep_max = p0, r0[1]
    for q in np.linspace(0.0, q_end, T.S1_SAMPLES)[1:]:
        pose(float(q))
        p_max = max(p_max, pen())
        r1 = inside()
        dep_max = max(dep_max, r1[1])
    pose(0.0)
    dh, dp, dd = r1[0] - r0[0], p_max - p0, dep_max - r0[1]
    deep = dp >= T.S1_PEN_GROWTH_MM or dd >= T.S1_DEPTH_FRAC * L * 1000
    return {"q_end": round(float(q_end), 4), "in_hull_rest": round(r0[0], 3),
            "in_hull_end": round(r1[0], 3), "pen_rest_mm": round(p0, 1),
            "pen_max_mm": round(p_max, 1), "depth_rest_mm": round(r0[1], 1),
            "depth_max_mm": round(dep_max, 1), "size_L_m": round(L, 4),
            "inward": bool(dh > T.S1_HULL_FRAC and deep)}


def open_end(model, jid: int) -> float:
    """The joint's declared opening end: the range limit farther from q = 0."""
    lo, hi = (float(x) for x in model.jnt_range[jid])
    return hi if hi >= -lo else lo


def check_s1_inward(a: Asset) -> Finding:
    """**S1** — the target leaf opens away from the carcass, not into it, swept over its
    declared travel on the no-exclude model (``s1_inward``). The converter's
    ``joint_direction`` repair picks the direction with this same reading; the gate
    itself never flips the joint."""
    tj = a.info.get("target_joint")
    if not tj:
        return _na("S1_inward", "no target joint (rigid asset)")
    m = no_exclude_model(a.dir) if a.dir else a.model
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, tj)
    if jid < 0:
        return _na("S1_inward", f"target joint {tj!r} not in the model")
    r = s1_inward(m, jid, open_end(m, jid))
    if "n/a" in r:
        return _na("S1_inward", r["n/a"])
    from simsure.core import thresholds as T
    pen_grew = r["pen_max_mm"] - r["pen_rest_mm"] >= T.S1_PEN_GROWTH_MM
    if r["inward"] and not pen_grew and a.dir is not None:
        # (a leaf that drives INTO carcass colliders stays a fail: that is a collision)
        r["rest_cavity"] = _rest_cavity(a.dir, tj, r["q_end"])
        if r["rest_cavity"].get("cavity_vox", 0) < _s1_min_cavity_vox():
            # Inward only matters for a leaf that closes a cavity at rest (a door, lid
            # or drawer front that swings into the box it shuts). No cavity enclosed at
            # rest means a fold-in part (spectacle arms, levers, limbs, a telescoping
            # handle) or a leaf that rests open and whose stroke closes it; failing
            # those was wrong on review. Doors that rest closed into a real cavity
            # still fail.
            r["inward_relaxed"] = "no cavity closed at rest: fold-in or rests open"
            r["inward"] = False
    return Finding("S1_inward", not r["inward"], r["in_hull_end"] - r["in_hull_rest"],
                   None, None, detail=r)
