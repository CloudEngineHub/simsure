"""Structure gates: **A1** tree / single root / URDF-able joint types, **A1b** hierarchy
(the carcass is the root, the leaf its child), **A7** orphan geometry and detached links
per weld composite."""
from __future__ import annotations

from typing import Any

import numpy as np
import mujoco

from simsure.core.findings import Finding
from simsure.core.static_pure import (
    DETACH_TOL_M,
    INVERTED_VOL_RATIO,
    ORPHAN_VOL_FRAC,
    _aabb_gap,
    _clusters,
    _na,
)
from simsure.verify.mujoco.static.asset import Asset
from simsure.verify.mujoco.static.mass import _weld_root


# --- A1: URDF-able part decomposition -------------------------------------------
def check_a1_tree(a: Asset) -> Finding:
    """One root, joints that a URDF can express, loop closures declared not implied."""
    m = a.model
    roots = a.roots()
    bad_joints = {}
    for j in range(m.njnt):
        t = int(m.jnt_type[j])
        if t == mujoco.mjtJoint.mjJNT_BALL:
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
            bad_joints[nm] = "ball (no URDF equivalent)"
    detail: dict[str, Any] = {
        "n_bodies": m.nbody - 1,
        "n_roots": len(roots),
        "roots": [a.body_name(b) for b in roots],
        "n_joints": int(m.njnt),
        "n_equality_constraints": int(m.neq),
        "movable_links": [a.body_name(b) for b in a.bodies() if a.is_movable(b)],
    }
    if bad_joints:
        detail["unexportable_joints"] = bad_joints
    if int(m.neq):
        # a real loop mechanism (four-bar, sealed fridge door) is legitimate, but it
        # must be an explicit constraint, which is exactly what neq counts.
        detail["note"] = "equality constraints present — loop mechanism, not a pure tree"
    passed = len(roots) == 1 and not bad_joints
    if len(roots) != 1:
        detail["failure"] = ("no root body" if not roots else
                             f"{len(roots)} disconnected root bodies — this file holds "
                             "more than one object")
    return Finding("A1_tree", passed, float(len(roots)), None, None, detail=detail)


# --- A1b: correct hierarchy ------------------------------------------------------
def check_a1b_hierarchy(a: Asset) -> Finding:
    """The static carcass is the root; moving leaves hang off it, not the reverse.

    An inverted tree simulates perfectly and moves the whole cupboard when you pull
    the door, so nothing in the dynamic battery can catch it."""
    roots = a.roots()
    if len(roots) != 1:
        return _na("A1b_hierarchy", "needs exactly one root body (see A1_tree)")
    root = roots[0]
    # Weigh rigid groups, not bodies: a group is everything welded to one hinge/slide
    # body (`_weld_root`), the carcass group is everything welded to the root. Single
    # bodies miss converters that put each leaf's colliders in a jointless child body,
    # which `is_movable` calls False.
    boxes: dict[int, list] = {}
    for b in a.bodies():
        box = a.body_aabb(b)
        if box is not None:
            g = _weld_root(a, b)
            boxes.setdefault(root if g == 0 else g, []).append(box)
    if not boxes:
        return _na("A1b_hierarchy", "no collision geometry to weigh the hierarchy")
    vols = {g: float(np.prod(np.maximum(np.max([h for _, h in bs], axis=0)
                                        - np.min([l for l, _ in bs], axis=0), 1e-6)))
            for g, bs in boxes.items()}
    biggest = max(vols, key=lambda g: vols[g])
    root_vol = vols.get(root) or 1e-9
    ratio = vols[biggest] / root_vol

    detail: dict[str, Any] = {
        "root": a.body_name(root),
        # How the harness pinned this asset, not how the object is grounded in the
        # world (that is the asset-level `grounding` axis that picks the profile).
        "base_attachment": "free" if any(
            int(a.model.jnt_type[j]) == mujoco.mjtJoint.mjJNT_FREE
            for j in a.joints_of(root)) else "welded",
        "largest_body": a.body_name(biggest),
        "largest_over_root_volume": round(float(ratio), 2),
    }
    failures = []
    # 1) the bulk of the object must be the root, not something behind a joint
    if biggest != root and ratio > INVERTED_VOL_RATIO:
        failures.append(
            f"INVERTED: {a.body_name(biggest)} is {ratio:.1f}x the root's collider "
            f"volume and hangs off a movable joint — the carcass is the leaf")
    # 2) convert_info's own declaration must agree with the tree
    carc, targ = a.body_id(a.info.get("carcass_body")), a.body_id(a.info.get("target_body"))
    if carc >= 0 and targ >= 0:
        detail["declared_carcass"] = a.body_name(carc)
        detail["declared_target"] = a.body_name(targ)
        if targ == carc:
            failures.append("carcass_body and target_body are the same body")
        elif carc in a.descendants(targ):
            failures.append(
                f"INVERTED: declared carcass {a.body_name(carc)} is a descendant of "
                f"the moving {a.body_name(targ)}")
        elif targ not in a.descendants(carc):
            failures.append(
                f"target {a.body_name(targ)} is not under the carcass "
                f"{a.body_name(carc)} — the joint is on an unrelated branch")
    if failures:
        detail["failures"] = failures
    return Finding("A1b_hierarchy", not failures, round(float(ratio), 3), None, None,
                   detail=detail)


# --- A7: detachment / orphan geometry -------------------------------------------
def _weld_groups(a: Asset) -> dict[int, list[int]]:
    """Bodies grouped into MuJoCo's rigid composites — ``body_weldid`` is the id of
    the weld ROOT, and a hinge, slide or free joint starts a new group."""
    m = a.model
    out: dict[int, list[int]] = {}
    for b in a.bodies():
        out.setdefault(int(m.body_weldid[b]), []).append(b)
    return out


def check_a7_attachment(a: Asset) -> Finding:
    """Parts stay attached and no geometry floats unconstrained.

    Complements the exact leaf<->carcass gap of
    ``refine.rigid_package.articulation_check``: this is the cheap
    AABB version applied to EVERY jointed link (not just the target), plus the two
    authoring accidents that produce orphan geometry — a mesh bound to a body it does
    not touch, and mass that no contact can ever reach.

    The unit is the weld composite, not the body. MuJoCo fuses bodies joined by no
    joint into one rigid composite with one inertia and one contact set, so where the
    author split that composite into bodies has no physical consequence. Asked per
    body, both questions measure the converter's body split instead: mass on a jointed
    pivot whose geoms sit in a welded child reads as "mass with no collider", and
    detachment never runs because no body is both movable and collidered.

    Per composite both questions are the physical ones again: mass welded to a
    collidered sibling is contactable and is recorded (``mass_on_welded_body``) but
    does not gate; a composite with mass and no collider anywhere still gates.
    """
    m = a.model
    detached, orphans, massive_no_collider, welded_mass = {}, {}, {}, {}
    groups = _weld_groups(a)
    # `collision_geoms` re-derives eligibility over every flagged geom on each call, so
    # ask it once per body and index the answer: the composite pass and the per-body
    # diagnostic below both want it.
    bgeoms = {b: a.collision_geoms(b) for b in a.bodies()}
    cgeoms = {w: [g for b in bs for g in bgeoms[b]] for w, bs in groups.items()}

    def _cbox(w: int):
        gs = cgeoms.get(w) or []
        if not gs:
            return None
        los, his = zip(*(a.geom_aabb_world(g) for g in gs))
        return np.min(los, axis=0), np.max(his, axis=0)

    for w, members in groups.items():
        gs = cgeoms[w]
        mass = sum(float(m.body_mass[b]) for b in members)
        if mass > 1e-6 and not gs:
            # mass with no collider anywhere in the composite: it swings the inertia and
            # can never be touched. (A pure visual body with mass=0 is fine, uncounted.)
            massive_no_collider[a.body_name(w) if w else "world"] = round(mass, 3)
        elif gs:
            for b in members:
                mb = float(m.body_mass[b])
                if mb > 1e-6 and not bgeoms[b]:
                    welded_mass[a.body_name(b)] = round(mb, 3)
        if not gs:
            continue
        box = _cbox(w)
        diag = float(np.linalg.norm(box[1] - box[0]))
        tol = max(DETACH_TOL_M, 0.05 * diag)

        # (1) jointed composite floating away from the composite it hangs off. `w` is
        # the weld root, so its parent is the first body outside this composite.
        if w and a.is_movable(w):
            pw = int(m.body_weldid[int(m.body_parentid[w])])
            pbox = _cbox(pw)
            if pbox is not None:
                gap = _aabb_gap(box, pbox)
                if gap > tol:
                    detached[a.body_name(w)] = {
                        "gap_mm": round(gap * 1000, 1), "tol_mm": round(tol * 1000, 1),
                        "parent": a.body_name(pw) if pw else "world"}

        # (2) a composite's own colliders split into pieces that never touch
        boxes = [a.geom_aabb_world(g) for g in gs]
        vols = [float(np.prod(np.maximum(hi - lo, 1e-9))) for lo, hi in boxes]
        clusters = _clusters(boxes, tol=0.005)   # 5 mm: hulls of one part abut
        if len(clusters) > 1:
            total = sum(vols) or 1e-9
            ranked = sorted(clusters, key=lambda idx: -sum(vols[i] for i in idx))
            stray = [g for g in ranked[1:] if sum(vols[i] for i in g) / total > ORPHAN_VOL_FRAC]
            if stray:
                orphans[a.body_name(w) if w else "world"] = {
                    "n_clusters": len(clusters),
                    "stray_volume_frac": round(
                        sum(sum(vols[i] for i in g) for g in stray) / total, 3),
                    "stray_geoms": [a.geom_name(gs[i]) for g in stray for i in g][:6]}

    detail: dict[str, Any] = {"n_bodies_checked": len(a.bodies()),
                              "n_composites_checked": len(groups)}
    if detached:
        detail["detached_links"] = detached
    if massive_no_collider:
        detail["mass_without_collider"] = massive_no_collider
    if welded_mass:
        # Diagnostic: mass on a colliderless body that is welded to a collidered one.
        # Physically contactable, so it does not gate.
        detail["mass_on_welded_body"] = welded_mass
    if orphans:
        # DIAGNOSTIC, not gating: a legitimately multi-part carcass (a frame with
        # separate side panels, a bank of drawers) decomposes into clusters that do
        # not touch, and failing those would flag correct assets. Detachment and
        # mass-without-collider are unambiguous, so they gate.
        detail["disconnected_geometry"] = orphans
    passed = not detached and not massive_no_collider
    return Finding("A7_attachment", passed, float(len(detached)), None, None, detail=detail)
