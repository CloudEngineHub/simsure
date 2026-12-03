"""Mass gates: **M2** plausible mass with no visual mass, **M3** valid inertia,
**M4** materials, **M5** a size and mass a real object could have."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import mujoco

from simsure.core.findings import Finding
from simsure.core.static_pure import (
    _UNSET,
    COM_PAD_FRAC,
    VISUAL_LEAK_ABS_KG,
    VISUAL_LEAK_FRAC,
    _na,
    add_prior_ratios,
    m5_finding,
    prior_size,
)
from simsure.verify.mujoco.static.asset import Asset


# --- M2: plausible mass ----------------------------------------------------------



def _weld_root(a: Asset, b: int) -> int:
    """The nearest self-or-ancestor that carries its own hinge/slide, that is, the body
    whose motion this one rigidly follows.

    A body welded to a leaf is part of that leaf and must be judged by the leaf's band.
    Without this, a converter that puts a leaf's collision geoms in a jointless child
    body gets every door and drawer front labelled `static` and judged on the carcass
    band.

    Stops at a hinge or slide specifically, matching `is_movable`, and walks through any
    other joint type: a ball joint between a door and its sub-assembly must not end the
    walk on a body that `is_movable` calls False.
    """
    while b > 0:
        if a.is_movable(b):
            return b
        b = int(a.model.body_parentid[b])   # strictly decreasing: MuJoCo orders parents
    return b                                # before children, so this terminates


def _mass_without_visuals(a: Asset) -> dict[str, float] | None:
    """Memoised on the Asset: it is a full MjSpec compile, and more than one gate
    asks for it."""
    if a._novis is not _UNSET:
        return a._novis
    a._novis = _mass_without_visuals_uncached(a)
    return a._novis


def _mass_without_visuals_uncached(a: Asset) -> dict[str, float] | None:
    """Body masses with every non-contacting geom weighed as zero. Compare with the
    real masses to see whether visual meshes are contributing mass (a converter
    defect that turns doors into 99 kg slabs).

    Done through ``MjSpec`` rather than by rewriting the XML: this check must be safe
    to run over an asset tree we do not own, so it writes nothing to disk. Zeroing
    mass in place (instead of deleting the geoms) also keeps every body populated, so
    a visual-only body cannot turn a mass audit into a compile error. Returns None
    when the model still will not compile."""
    if a.dir is None:
        return None
    try:
        spec = mujoco.MjSpec.from_file(str(a.dir / "model.xml"))
        for g in spec.geoms:
            if not (int(g.contype) or int(g.conaffinity)):
                g.mass = 0.0
                g.density = 0.0
        m = spec.compile()
        return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}":
                float(m.body_mass[b]) for b in range(1, m.nbody)}
    except Exception:                                              # noqa: BLE001
        return None


def _visual_mass_leak(a: Asset, exact: dict[str, float]) -> tuple[str, dict]:
    """``(status, per-body evidence)`` for "visual geometry weighs nothing".

    ``exact`` must be unrounded body masses: comparing a rounded report value against
    the stripped model's exact mass fires the 1 % tolerance on sub-gram bodies whose
    two masses are identical.

    Scope is every body, colliders or not. A body with no colliders weighs whatever its
    visuals weigh and so trips this, but A7 is the gate that owns uncontactable mass.
    """
    stripped = _mass_without_visuals(a)
    if stripped is None:
        return "skipped (stripped model does not compile)", {}
    leak = {}
    for nm, real in exact.items():
        col = stripped.get(nm)
        if col is None:
            continue
        if real > col * (1.0 + VISUAL_LEAK_FRAC) + VISUAL_LEAK_ABS_KG:
            leak[nm] = {"with_visuals_kg": float(f"{real:.6g}"),
                        "colliders_only_kg": float(f"{col:.6g}"),
                        "over_by": float(f"{real / max(col, 1e-30):.4g}")}
    return ("ok" if not leak else "LEAKING"), leak


def check_m2_mass(a: Asset) -> Finding:
    """Every body's mass is physically possible for a body that size, and visual
    geometry weighs nothing.

    Works on any category. Each collidered body is capped by
    :func:`materials.mass_bracket` at a solid block of the densest material filling its
    own bounding box, so a ring, a burger and a wardrobe are all askable and only the
    impossible fires.

    The box is the body's own (:meth:`Asset.body_extents_local`), not the world AABB:
    a world box grows with rotation and would loosen the gate on posed bodies, most on
    the thin parts a ceiling is likely to catch. On a hull decomposition the hulls lie
    inside the mesh box, so this box is at most the one the mass repair brackets and
    the gate is the stricter of the two.

    One-sided. A minimum-wall-shell floor never fired on real bodies and made the
    gate's strictness scale with size (a shell floor grows as L^2, the ceiling as L^3).
    An absolute furniture band (carcass 1-500 kg, leaf 0.2-60 kg) is not used either:
    on a mixed-category corpus it measures how big the object is.

    The ceiling stays reachable when mass is derived from collider volume: the
    material's density (~500-8,000 kg/m^3) is well under the ceiling density, so the
    colliders would have to outgrow the body's box by 2.5-40x, and they do not.

    Rejected alternatives: banding the implied density (it spans ~40x across size for
    one material and rejects every correctly modelled hollow carcass), and comparing
    against a VLM mass estimate (median fold error ~4x; it prices the real object, not
    the model).
    """
    try:
        from simsure.core.materials import mass_bracket
    except Exception:                                              # noqa: BLE001
        return _na("M2_mass", "complex_mesh_exp.properties unavailable — no bracket")

    m = a.model
    exact, masses, impossible = {}, {}, {}
    for b in a.bodies():
        mass = float(m.body_mass[b])
        nm = a.body_name(b)
        exact[nm] = mass
        masses[nm] = round(mass, 6)
        ext = a.body_extents_local(b)      # None => no colliders; A7 owns that case
        if ext is None:
            continue
        _lo, hi = mass_bracket(ext)
        if mass > hi:
            impossible[nm] = {
                "mass_kg": float(f"{mass:.6g}"),
                # Not round(hi, 3): a sub-gram part's ceiling would print as `0.0`.
                "ceiling_kg": float(f"{hi:.6g}"),
                "over_by": float(f"{mass / hi:.4g}"),
                "bbox_m": [float(f"{x:.4g}") for x in ext],
                "how": "heavier than a solid block of the densest material",
            }

    detail: dict[str, Any] = {
        "body_masses_kg": masses,
        "total_mass_kg": round(float(sum(exact.values())), 3),
    }
    if impossible:
        detail["physically_impossible"] = impossible

    status, visual_mass = _visual_mass_leak(a, exact)
    detail["visual_mass_check"] = status
    if visual_mass:
        detail["visual_geoms_carry_mass"] = visual_mass
        detail["note"] = ("visual meshes are contributing mass — set mass=0 or "
                          "density=0 on non-contacting geoms")
    passed = not impossible and not visual_mass
    return Finding("M2_mass", passed, detail["total_mass_kg"], None, None, detail=detail)


# --- M3: valid inertia -----------------------------------------------------------
def check_m3_inertia(a: Asset) -> Finding:
    """Positive-definite inertia, physically realisable principal moments, and a CoM
    that lies inside the body. Bad inertia surfaces later as an unexplained G1/A3
    failure, so name it here.

    On a model MuJoCo compiled, the first two are belt-and-braces: the compiler
    itself rejects non-positive inertia and ``A + B >= C`` violations. They stay
    because they are free and this runs on models built other ways (MjSpec, a
    converter's own emission). ``balanceinertia`` makes the compiler silently repair
    an impossible tensor instead of rejecting it, so a pass under that flag means the
    numbers were rewritten and the authored asset was wrong.

    The CoM check can only fire where an explicit ``<inertial>`` is authored. Where
    mass is derived, MuJoCo computes ``body_ipos`` from the collision geometry, so the
    CoM lies inside the colliders by construction.

    The box is the body's own (:meth:`Asset.body_aabb_local`), the frame ``body_ipos``
    already lives in; a world AABB and its pad would both grow under rotation."""
    m = a.model
    non_positive, triangle, com_outside = {}, {}, {}
    n_checked = 0
    for b in a.bodies():
        if float(m.body_mass[b]) <= 1e-9:
            continue
        n_checked += 1
        nm = a.body_name(b)
        I = np.asarray(m.body_inertia[b], float)
        if not np.all(np.isfinite(I)) or np.any(I <= 0):
            non_positive[nm] = [round(float(x), 9) for x in I]
            continue
        # principal moments of a real body satisfy the triangle inequality
        i1, i2, i3 = sorted(I)
        if i1 + i2 < i3 * (1 - 1e-6):
            triangle[nm] = [round(float(x), 9) for x in sorted(I)]
        box = a.body_aabb_local(b)
        if box is not None:
            # body_ipos is already in this frame, so there is nothing to lift.
            com = np.asarray(m.body_ipos[b], float)
            pad = COM_PAD_FRAC * (box[1] - box[0]) + 1e-6
            if np.any(com < box[0] - pad) or np.any(com > box[1] + pad):
                com_outside[nm] = {"com": [round(float(x), 4) for x in com],
                                   "box_lo": [round(float(x), 4) for x in box[0]],
                                   "box_hi": [round(float(x), 4) for x in box[1]],
                                   "frame": "body"}
    detail: dict[str, Any] = {"n_dynamic_bodies": n_checked}
    comp = a.root.find("compiler") if a.root is not None else None
    if comp is not None and comp.get("balanceinertia") in ("true", "1"):
        detail["balanceinertia"] = ("compiler is repairing impossible inertia tensors "
                                    "— the authored values are not physical")
    if non_positive:
        detail["non_positive_inertia"] = non_positive
    if triangle:
        detail["triangle_inequality_violated"] = triangle
    if com_outside:
        detail["com_outside_body"] = com_outside
    passed = not (non_positive or triangle or com_outside)
    return Finding("M3_inertia", passed,
                   float(len(non_positive) + len(triangle) + len(com_outside)),
                   None, None, detail=detail)


# --- M4: consistent material assignment ------------------------------------------
def check_m4_materials(a: Asset) -> Finding:
    """Every collider belongs to exactly one annotated part, every material is a
    known class, and the model's friction is the one that class prescribes.

    Also: each collider's static friction must be plausible for its material,
    ``thresholds.MU_PLAUSIBLE``. This is a sanity bound on the friction table itself,
    since a wrong table value is shared by every object of that material.

    M4 is internal consistency only. Whether an oak cabinet SHOULD be oak is S3."""
    if a.dir is None:
        return _na("M4_materials", "no asset dir")
    try:
        from simsure.core import materials as mat_mod
        from simsure.core.materials import HANDLE_FRICTION
    except Exception:                                              # noqa: BLE001
        return _na("M4_materials", "complex_mesh_exp.materials unavailable")
    ann = mat_mod.load(a.dir)
    if ann is None:
        return _na("M4_materials", "asset has no part_materials.json (legacy asset)")

    m = a.model
    from simsure.core import thresholds as T
    unknown, mismatched, implausible = {}, {}, {}
    assigned: dict[str, list[str]] = {}
    for key, part in ann.parts.items():
        for mat in {part.material, *(c.material for c in part.components)}:
            if not mat_mod.is_known(mat):
                unknown[key] = mat
        for gname in part.geoms:
            assigned.setdefault(gname, []).append(key)

    handle = set(ann.handle_geoms)
    for g in a.collision_geoms():
        gname = a.geom_name(g)
        if gname in handle:
            continue          # handle geoms carry the gripper-pad CONTACT policy,
                              # which is a pair policy, not the material's friction
        keys = assigned.get(gname)
        if not keys:
            continue          # coverage is reported below, not as a friction fault
        part = ann.parts[keys[0]]
        want = mat_mod.get(part.dominant_material()).friction
        got = np.asarray(m.geom_friction[g], float)
        band = T.MU_PLAUSIBLE.get(part.dominant_material())
        if band is not None and not band[0] <= float(got[0]) <= band[1]:
            implausible[gname] = {"material": part.dominant_material(),
                                  "mu": round(float(got[0]), 4), "plausible": list(band)}
        if not np.allclose(got, np.asarray(want, float), rtol=0.02, atol=1e-6):
            mismatched[gname] = {"material": part.dominant_material(),
                                 "expected": [round(float(x), 4) for x in want],
                                 "model": [round(float(x), 4) for x in got]}

    col_names = {a.geom_name(g) for g in a.collision_geoms()}
    unassigned = sorted(col_names - set(assigned))
    double = {g: k for g, k in assigned.items() if len(k) > 1}
    detail: dict[str, Any] = {
        "n_parts": len(ann.parts),
        "materials": ann.materials(),
        "n_colliders": len(col_names),
        "n_unassigned_colliders": len(unassigned),
        "handle_friction_policy": list(HANDLE_FRICTION),
    }
    if unknown:
        detail["unknown_materials"] = unknown
    if mismatched:
        detail["friction_mismatch"] = dict(list(mismatched.items())[:10])
    if unassigned:
        detail["unassigned_colliders"] = unassigned[:10]
    if double:
        detail["double_assigned"] = dict(list(double.items())[:10])
    if implausible:
        detail["mu_implausible"] = dict(list(implausible.items())[:10])
        detail["n_mu_implausible"] = len(implausible)
    passed = not (unknown or mismatched or double or implausible)
    return Finding("M4_materials", passed,
                   float(len(unknown) + len(mismatched) + len(double) + len(implausible)),
                   None, None, detail=detail)


# --- M5_plausible: size and mass a real object could have --------------------------
def _prior_size(a: Asset, prior: dict | None, built=None) -> tuple[dict, str]:
    """``({"height_m", "width_m", "depth_m"} subset, where from)`` for the VLM prior.

    ``prior`` (an `object_prior` record) wins; else ``object_prior.json`` beside the
    model; else the height the converter recorded (`convert_info.vlm_size.prior_h_m`).
    Empty when there is none. A height-only prior gains the source's declared box
    (`static_pure.prior_size`)."""
    src = "arg"
    if prior is None and a.prior:
        prior, src = a.prior, a.prior_src
    if prior is None and a.dir is not None and (Path(a.dir) / "object_prior.json").is_file():
        try:
            prior, src = json.loads((Path(a.dir) / "object_prior.json").read_text()), "file"
        except (OSError, ValueError):
            prior = None
    return prior_size(prior, src, a.info, built)


def plausibility_measures(a: Asset, prior: dict | None = None) -> dict | None:
    """The numbers M5_plausible judges, or ``None`` with no collision geometry.

    * ``extents_m``: the WORLD box of the VISUAL geoms (``size_from``; the collider box
      when there are no visuals). Z is up in every model we release. ``height_m`` is its
      Z extent, ``largest_m`` its longest side.
    * ``collider_over_visual``: collider box longest side / visual box longest side.
    * ``bulk_density``: total mass / the visual box's volume, kg/m^3. Invariant to a unit
      error that keeps density (mass x s^3), so it judges mass and the size clause
      judges size.
    * ``worst_body``: the body closest to (or furthest over) its own ceiling: mass / its
      OWN collider box (`Asset.body_extents_local`, M2's box) against
      M3P_BODY_CEILING_FACTOR x `thresholds.m3p_rho_max` of that box's equivalent cube
      side (volume^(1/3)).
    * ``prior`` / ``ratio_h`` / ``ratio_largest``: built / prior height and built /
      prior longest side (prior longest = max of the dims it gave).
    """
    from simsure.core import thresholds as TH
    gs = a.collision_geoms()
    if not gs:
        return None
    los, his = zip(*(a.geom_aabb_world(g) for g in gs))
    col_ext = np.max(his, axis=0) - np.min(los, axis=0)
    # Size comes from the visual mesh when there is one: the thicken repair inflates
    # degenerate hulls, so a 3-19 mm object can carry 20-240 mm colliders and pass M1
    # on them.
    vs = [g for g in a.visual_geoms()
          if int(a.model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)]
    if vs:
        vlo, vhi = zip(*(a.geom_aabb_world(g) for g in vs))
        ext = np.max(vhi, axis=0) - np.min(vlo, axis=0)
        size_from = "visual"
    else:
        ext, size_from = col_ext, "collider"
    floor = TH.M3P_EXTENT_FLOOR_FRAC * float(ext.max())
    vol = float(np.prod(np.maximum(ext, floor)))
    m = a.model
    total = float(sum(float(m.body_mass[b]) for b in a.bodies()))
    worst = None
    for b in a.bodies():
        e = a.body_extents_local(b)
        mass = float(m.body_mass[b])
        if e is None or mass <= 0 or float(e.max()) <= 0:
            continue
        v = float(np.prod(np.maximum(e, TH.M3P_EXTENT_FLOOR_FRAC * float(e.max()))))
        rho_b = mass / v
        cap = TH.M3P_BODY_CEILING_FACTOR * TH.m3p_rho_max(v ** (1.0 / 3.0))
        if worst is None or rho_b / cap > worst["over"]:
            worst = {"name": a.body_name(b), "mass_kg": mass,
                     "bbox_m": [float(x) for x in e], "density": rho_b,
                     "ceiling": cap, "over": rho_b / cap}
    out: dict[str, Any] = {
        "size_from": size_from,
        "extents_m": [float(x) for x in ext],
        "collider_extents_m": [float(x) for x in col_ext],
        "height_m": float(ext[2]),
        "largest_m": float(ext.max()),
        # collider box longest side / visual box longest side (1.0 without visuals)
        "collider_over_visual": float(col_ext.max()) / max(float(ext.max()), 1e-9),
        "total_mass_kg": total,
        "bulk_density": total / vol if vol > 0 else float("nan"),
        "cube_side_m": vol ** (1.0 / 3.0),
        "bulk_density_ceiling": TH.m3p_rho_max(vol ** (1.0 / 3.0)),
    }
    if worst is not None:
        out["worst_body"] = worst
    size, src = _prior_size(a, prior, ext)
    return add_prior_ratios(out, size, src)


def check_m5_plausible(a: Asset, prior: dict | None = None) -> Finding:
    """Size and mass a REAL object could have, not just a physically possible one.

    M1 (2 cm to 6 m on the collider box, 5 mm to 100 m with a prior) and M2 (no body
    heavier than a solid block of the densest material) reject only the impossible.
    This rejects the implausible. Bars are in `thresholds` (M3P_*). Size is the visual box.

    * **bulk density**: total mass / visual box volume below M3P_BULK_RHO_MIN_KG_M3 or above
      `thresholds.m3p_rho_max(cube side)` (10,000 kg/m^3 up to a 20 cm equivalent cube,
      1,000 from 1 m).
      Scale-free for a density-keeping unit error, so it judges MASS: a solid-filled
      104 t tractor, a 2.5 t door, a 1 kg phone, a 0.05 kg 1.4 m plant.
    * **worst body**: one body's mass / its own collider box over
      M3P_BODY_CEILING_FACTOR x the same ceiling at that box's size (one leaf x100
      while the whole stays in band).
    * **collider vs visual**: collider box longest side over M3P_COLLIDER_OVER_VISUAL
      times the visual's (a thickened mm-scale object whose colliders grew to cm).
    * **size vs the VLM prior**: built height AND built longest side both more than
      M3P_SIZE_FOLD_BIG LARGER than the prior's. Both readings, because a flat object
      lying down has the prior's "height" as its length. One-sided: a build much
      SMALLER than the prior is mostly a scale model the prior priced as the real thing
      (M3P_SIZE_FOLD_SMALL, off). ``n/a`` without a prior.
    """
    mz = plausibility_measures(a, prior)
    if mz is None:
        return _na("M5_plausible", "no collision geometry")
    return m5_finding(mz)
