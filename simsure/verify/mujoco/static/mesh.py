"""Collider and mesh gates: **G3** collision/visual split, **G5** collider budget,
**G7** mesh hygiene, and **M1** metric scale."""
from __future__ import annotations

from typing import Any

import numpy as np
import mujoco

from simsure.core.findings import Finding
from simsure.core.static_pure import (
    DEGENERATE_FACE_AREA,
    MAX_HULL_TRIS,
    MIN_HULL_THICKNESS_M,
    PRIMITIVE_COLLIDERS,
    WAFER_HARD_FLOOR_M,
    WAFER_REL_FRAC,
    _na,
    is_wafer,
    m1_finding,
    primitive_thickness,
    wafer_floor_mm,
)
from simsure.verify.mujoco.static.asset import Asset
from simsure.verify.mujoco.static.mass import plausibility_measures


# --- G3: convex colliders, separate from the visual meshes -----------------------
def check_g3_collision_split(a: Asset) -> Finding:
    """Collision geometry exists, is separate from the visual meshes, and the visual
    meshes are contact-disabled.

    MuJoCo makes every mesh geom convex for collision anyway, so the part of G3 that
    can actually go wrong is the SPLIT: an asset that collides with its raw visual
    mesh gets a hull nothing intended (the CoACD-swallowed handle, the filled
    cavity), and one with no collision geometry at all is a ghost."""
    m = a.model
    col, vis = a.collision_geoms(), a.visual_geoms()
    if not col:
        return Finding("G3_collider_split", False, 0.0, None, None,
                       detail={"failure": "no contacting geometry — the asset is a ghost",
                               "n_geoms": int(m.ngeom)})
    # An unsplit asset collides with its own render mesh. Group 2 is the converters'
    # visual group, but only a group-2 MESH is that defect: a group-2 PRIMITIVE that
    # collides is the synthesized handle bar (a box/capsule we add so the gripper has
    # something to hold), which is meant to be both drawn and grasped.
    unsplit = [a.geom_name(g) for g in col if int(m.geom_group[g]) == 2
               and int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH]
    synth = [a.geom_name(g) for g in col if int(m.geom_group[g]) == 2
             and int(m.geom_type[g]) != mujoco.mjtGeom.mjGEOM_MESH]
    detail: dict[str, Any] = {
        "n_collision_geoms": len(col),
        "n_visual_geoms": len(vis),
        "collision_groups": sorted({int(m.geom_group[g]) for g in col}),
        "n_mesh_colliders": sum(1 for g in col
                                if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH),
    }
    if synth:
        detail["visual_primitives_colliding"] = synth[:10]   # synthesized handle: fine
    if unsplit:
        detail["visual_meshes_colliding"] = unsplit[:10]
        detail["failure"] = ("group-2 (visual) MESH geoms take part in contact — the "
                             "collision/visual split was not applied, so contact runs "
                             "against the render mesh")
    if not vis:
        # not a failure: a primitive-collider asset may have no separate visual mesh
        detail["note"] = "no separate visual geometry (colliders are the visuals)"
    return Finding("G3_collider_split", not unsplit, float(len(col)), None, None,
                   detail=detail)


# --- G5: collider budget ---------------------------------------------------------
def check_g5_budget(a: Asset) -> Finding:
    """Hull triangle budget and hull count.

    <=255 triangles per convex hull is the Unity ``MeshCollider`` cook limit:
    over budget, Unity silently simplifies and the imported asset is no longer the
    one we verified."""
    m = a.model
    per_body: dict[str, int] = {}
    tris: list[tuple[str, int]] = []
    n_primitive = 0
    # INTENT, not effect: a geom the author shipped as a collider blows the budget
    # whether or not it currently has an eligible partner to touch.
    for g in a.contact_flagged_geoms():
        bn = a.body_name(int(m.geom_bodyid[g]))
        per_body[bn] = per_body.get(bn, 0) + 1
        mid = int(m.geom_dataid[g])
        if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
            tris.append((a.geom_name(g), int(m.mesh_facenum[mid])))
        else:
            n_primitive += 1
    if not tris and not n_primitive:
        return _na("G5_collider_budget", "no collision geometry")

    over = {n: t for n, t in tris if t > MAX_HULL_TRIS}
    worst = max(tris, key=lambda kv: kv[1], default=("-", 0))
    detail = {
        "n_collision_geoms": len(tris) + n_primitive,
        "n_primitive_geoms": n_primitive,
        "hulls_per_body": per_body,
        "max_hull_tris": worst[1],
        "worst_hull": worst[0],
        "total_collision_tris": int(sum(t for _, t in tris)),
        "budget": MAX_HULL_TRIS,
    }
    if over:
        detail["over_budget"] = dict(sorted(over.items(), key=lambda kv: -kv[1])[:10])
        detail["n_over_budget"] = len(over)
    return Finding("G5_collider_budget", not over, float(worst[1]), None, None,
                   detail=detail)


# --- G7: mesh hygiene ------------------------------------------------------------
def _moving_joint(m, b: int) -> str | None:
    """The hinge/slide nearest above body ``b`` (its own first), or None when ``b``
    is fixed to the root: which joint moves this body."""
    while b > 0:
        for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + int(m.body_jntnum[b])):
            if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                      int(mujoco.mjtJoint.mjJNT_SLIDE)):
                return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
        b = int(m.body_parentid[b])
    return None


def check_g7_hygiene(a: Asset) -> Finding:
    """Degenerate faces, wafer-thin hulls and duplicated shells on the collision
    meshes, and wafer-thin or duplicated primitive colliders: the defects that produce
    contact chatter and missed collisions rather than a clean failure. Read from the
    compiled mesh arrays, so no file IO and no dependence on what the converter kept
    on disk.

    The verdict is not exactly reproducible. The wafer clause compares a hull's
    thinness against `WAFER_REL_FRAC * obj_diag`, so a hull near that threshold is
    decided by the exact hull CoACD produced, and CoACD is non-deterministic (about
    1 % of objects flip G7 between refinement steps that cannot touch geometry). Do
    not attribute a G7 change of a few objects to one repair; quote a rate with its
    run-to-run spread."""
    m = a.model
    mids = sorted({int(m.geom_dataid[g]) for g in a.collision_geoms()
                   if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH
                   and int(m.geom_dataid[g]) >= 0})
    prims = [g for g in a.collision_geoms() if int(m.geom_type[g]) in PRIMITIVE_COLLIDERS]
    if not mids and not prims:
        return _na("G7_hygiene", "no mesh or primitive colliders")

    # The object's own size, for the relative half of the wafer test.
    _cg = a.collision_geoms()
    _boxes = [a.geom_aabb_world(g) for g in _cg]
    if _boxes:
        _lo = np.min([b[0] for b in _boxes], axis=0)
        _hi = np.max([b[1] for b in _boxes], axis=0)
        obj_diag = float(np.linalg.norm(_hi - _lo))
    else:
        obj_diag = 0.0
    rel_floor = WAFER_REL_FRAC * obj_diag

    degenerate: dict[str, int] = {}
    orphaned: dict[str, int] = {}
    thin: dict[str, float] = {}
    thinnest = (None, float("inf"))
    name_of = {int(m.geom_dataid[g]): a.geom_name(g) for g in a.collision_geoms()
               if int(m.geom_dataid[g]) >= 0}
    for mid in mids:
        v = a.mesh_verts(mid)
        f = a.mesh_faces(mid)
        nm = name_of.get(mid, f"mesh{mid}")
        if f.size:
            e1 = v[f[:, 1]] - v[f[:, 0]]
            e2 = v[f[:, 2]] - v[f[:, 0]]
            areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
            bad = areas < DEGENERATE_FACE_AREA
            n_bad = int(np.count_nonzero(bad))
            if n_bad:
                # Recorded, not gating. MuJoCo resolves a mesh geom through its convex
                # hull's support function, which reads the vertex cloud: a zero-area
                # triangle adds no vertex the hull did not already have, so it cannot
                # change a contact.
                degenerate[nm] = n_bad
                # A vertex that appears only in degenerate faces. MuJoCo builds the
                # collision hull from the vertex array and ignores faces, so such a
                # vertex is still a hull vertex; if nothing else references it, it is
                # phantom geometry that inflates the hull (one stray vertex on a unit
                # box moves `rbound` from 1.7 to 9.1 at unchanged mass).
                #
                # Known gap: this only sees vertices that appear in some face, so a
                # fully unreferenced vertex is invisible here.
                lost = set(f.ravel().tolist()) - set(f[~bad].ravel().tolist())
                if lost:
                    orphaned[nm] = len(lost)
        if len(v) >= 4:
            # thickness = smallest principal extent of the hull's vertex cloud
            c = v - v.mean(axis=0)
            _, s, vt = np.linalg.svd(c, full_matrices=False)
            ext = np.ptp(c @ vt.T, axis=0)
            t = float(ext.min())
            if t < thinnest[1]:
                thinnest = (nm, t)
            # thin at any scale, OR thin relative to the object it belongs to
            if is_wafer(t, rel_floor):
                thin[nm] = round(t * 1000, 3)
    # Primitives: the same wafer rule on their exact smallest extent. No faces, so no
    # degenerate or orphaned reading.
    for g in prims:
        nm = a.geom_name(g)
        t = primitive_thickness(int(m.geom_type[g]), m.geom_size[g])
        if t < thinnest[1]:
            thinnest = (nm, t)
        if is_wafer(t, rel_floor):
            thin[nm] = round(t * 1000, 3)

    # duplicated shells: same body, same vertex count (a primitive: same type),
    # coincident centroid and extent
    dup: list[list[str]] = []
    by_body: dict[int, list[int]] = {}
    for g in a.collision_geoms():
        if (int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH
                and int(m.geom_dataid[g]) >= 0) or g in prims:
            by_body.setdefault(int(m.geom_bodyid[g]), []).append(g)
    for b, gs in by_body.items():
        sig: dict[tuple, list[int]] = {}
        for g in gs:
            lo, hi = a.geom_aabb_world(g)
            key = (("prim", int(m.geom_type[g])) if g in prims
                   else int(m.mesh_vertnum[int(m.geom_dataid[g])]),
                   *np.round((lo + hi) * 0.5, 5), *np.round(hi - lo, 5))
            sig.setdefault(key, []).append(g)
        dup += [[a.geom_name(g) for g in v] for v in sig.values() if len(v) > 1]

    detail: dict[str, Any] = {
        "n_collision_meshes": len(mids),
        "n_collision_primitives": len(prims),
        "thinnest_hull_mm": round(thinnest[1] * 1000, 3),
        "thinnest_hull": thinnest[0],
        # Counts, always present, never truncated. The maps below are capped at 10
        # entries for a human reader, so only the counts tell 3 wafers from 400.
        # A zero here is a measured zero.
        "n_wafer_hulls": len(thin),
        "n_degenerate_meshes": len(degenerate),
        "n_orphaned_meshes": len(orphaned),
        "n_duplicate_shells": len(dup),
        # Both terms, and the object size they were derived from: the effective floor
        # depends on this asset, so a reader cannot recompute the verdict without it.
        "object_diagonal_m": round(obj_diag, 4),
        "wafer_floor_mm": wafer_floor_mm(rel_floor),
        "wafer_hard_floor_mm": WAFER_HARD_FLOOR_M * 1000,
        "wafer_rel_frac": WAFER_REL_FRAC,
        "thickness_floor_mm": MIN_HULL_THICKNESS_M * 1000,
    }
    if degenerate:
        detail["degenerate_faces"] = dict(sorted(degenerate.items(),
                                                 key=lambda kv: -kv[1])[:10])
        detail["degenerate_faces_gating"] = False
    if orphaned:
        detail["orphaned_vertices"] = dict(sorted(orphaned.items(),
                                                  key=lambda kv: -kv[1])[:10])
    if thin:
        detail["wafer_hulls_mm"] = dict(sorted(thin.items(), key=lambda kv: kv[1])[:10])
        # Where the wafers are: per body, how many, the thinnest, and the hinge/slide
        # that moves it (None = carcass). `criteria` excuses wafers on a leaf whose
        # joint opens: thin is fine when it opens.
        geom_of = {}
        for g in a.collision_geoms():
            if int(m.geom_dataid[g]) >= 0 or g in prims:
                geom_of.setdefault(a.geom_name(g), g)
        wb: dict[str, dict] = {}
        for nm, t_mm in thin.items():
            g = geom_of.get(nm)
            if g is None:
                continue
            b = int(m.geom_bodyid[g])
            row = wb.setdefault(a.body_name(b), {"n": 0, "min_mm": t_mm,
                                                 "joint": _moving_joint(m, b)})
            row["n"] += 1
            row["min_mm"] = min(row["min_mm"], t_mm)
        detail["wafer_bodies"] = wb
        detail["wafer_joints"] = sorted({r["joint"] for r in wb.values() if r["joint"]})
        detail["wafer_on_carcass"] = sum(r["n"] for r in wb.values() if not r["joint"])
        detail["wafer_min_mm"] = min(thin.values())
    if dup:
        detail["duplicate_shells"] = dup[:10]
    # `degenerate` is reported and NOT gated; `orphaned` is the part of it that could
    # actually change a contact, and gates.
    passed = not orphaned and not thin and not dup
    return Finding("G7_hygiene", passed, float(len(orphaned) + len(thin) + len(dup)),
                   None, None, detail=detail)


# --- M1: metric scale ------------------------------------------------------------
def check_m1_scale(a: Asset) -> Finding:
    """Units and magnitude: an object's longest dimension is 2 cm to 6 m, or 5 mm to
    100 m when a size prior confirms it (built longest side within 2x of the prior's
    longest side, or built height within 2x of a height-only prior). Whether this
    object should be 2 m rather than 0.2 m is S2 (needs a class label) and is not
    decided here.

    The band is the whole gate: `aspect_ratio` goes into `detail`, never into `passed`.

    Deliberately the world box, unlike M2 and M3. Those ask about one body; this asks
    how big the whole asset is as it stands, across bodies that each have their own
    frame, so there is no single local frame to ask it in. That makes it pose-sensitive
    on purpose: a rotated near-6 m asset can cross the band edge on pose alone.
    """
    gs = a.collision_geoms()
    if not gs:
        return _na("M1_scale", "no collision geometry")
    los, his = zip(*(a.geom_aabb_world(g) for g in gs))
    ext = np.max(his, axis=0) - np.min(los, axis=0)
    return m1_finding(ext, a.info, lambda: plausibility_measures(a))
