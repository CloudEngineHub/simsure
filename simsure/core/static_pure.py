"""The MuJoCo-free half of the static gates (`simsure.verify.mujoco.static`): thresholds,
primitive geometry and the pure verdict helpers. The MuJoCo gates and
`simsure.verify.newton.static_usd` (the MuJoCo-free static gates on a USD) both read
them from here, so the two cannot drift.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from simsure.core.findings import Finding

_UNSET = "__unset__"

# --- thresholds ----------------------------------------------------------------
MAX_HULL_TRIS = 255           # Unity cooks convex MeshColliders down past this
                              # (silently) -> the asset it runs is not the asset we
                              # verified. Free to satisfy, so it is a hard gate.
#: A wafer is a hull thin enough to matter. The thinnest hull scales with the object:
#: thinnest/diagonal is roughly constant (~1.7 %) across object sizes, while the
#: absolute thinnest hull varies over two orders of magnitude. A fixed absolute floor
#: would bite small objects and spare large ones. So two terms:
#:   * hard floor: below this a hull is numerically dangerous at any scale (contact
#:     chatter), whatever it belongs to.
#:   * relative floor: above the hard floor, a hull only counts as a wafer if it is
#:     also thin in proportion to its object. A 0.6 mm hull is 1.2 % of a 5 cm object
#:     (proportionate geometry) and 0.025 % of a 2.4 m one (a cut artefact).
WAFER_HARD_FLOOR_M = 1.0e-4    # 0.1 mm: a sliver at any scale
MIN_HULL_THICKNESS_M = 1.0e-3  # 1 mm: the refine side's wafer ceiling and thicken target
WAFER_REL_FRAC = 0.002         # ...and 0.2 % of the object's own bbox diagonal
#: The G7 gate's ceiling. A hull thinner than this (and than the relative floor)
#: fails; 0.5-1 mm hulls pass. The thicken repair keeps `MIN_HULL_THICKNESS_M` (1 mm)
#: as its target, so repaired colliders do not get thinner.
G7_WAFER_CEIL_M = 5.0e-4
DEGENERATE_FACE_AREA = 1.0e-12  # m^2
#: M1 checks units: a cm/mm export of a 1 m object reads 100-1000 m.
SCALE_BAND_M = (0.02, 6.0)    # metres: always fine
#: Above the band, up to this size passes only when a size prior confirms it: the built
#: size within SCALE_PRIOR_H_FOLD of the prior's (a unit error scales the size too:
#: x2.54 inch, x10, x100). So a confirmed tank, bus or tram passes; a large build with
#: no prior stays rejected.
SCALE_TOP_WITH_PRIOR_M = 100.0
#: Below the band, 5 mm-2 cm passes only when a size prior confirms it too (a 3 mm
#: cable whose prior says 5 cm stays rejected: a unit error).
SCALE_BOTTOM_WITH_PRIOR_M = 0.005
SCALE_PRIOR_H_FOLD = 2.0
#: The confirming reading is the built longest side against the prior's longest (max
#: of height/width/depth) whenever the prior gives more than a height. Height alone is
#: pose-dependent: an object lying in its file pose (a 15 m shovel lying flat) has a
#: height the prior's upright height can match by chance. With a height-only prior
#: (`convert_info.vlm_size`) the height reading stays (`m1_finding`).
#: M3: how far outside its own collider box a body's centre of mass may sit, as a
#: fraction of that box's extents. Slack for a CoM that legitimately sits on the
#: surface (a shell, an L-bracket) plus compile-time rounding. It is not for a CoM that is
#: somewhere else entirely, which is the defect.
COM_PAD_FRAC = 0.1
DETACH_TOL_M = 0.05           # a jointed link whose collider sits further than this
                              # from its parent's is floating (cheap AABB version of
                              # `refine.rigid_package.articulation_check`'s exact
                              # leaf<->carcass gap)
ORPHAN_VOL_FRAC = 0.02        # a disconnected geom cluster carrying more than this
                              # share of a body's collider volume is real geometry in
                              # the wrong place, not decomposition dust
INVERTED_VOL_RATIO = 1.5      # a jointed child this much bigger than the root is an
                              # inverted hierarchy (pull the door, the cupboard moves)


#: Primitive collider types G7 and S1 read. Planes, height fields and SDFs are not
#: object colliders. Reading primitives keeps an all-primitive object from being
#: excused by checks that only look at meshes.
class _G:
    """`mujoco.mjtGeom` values (stable across MuJoCo releases; `verify.mujoco.static` asserts
    them against the installed mujoco)."""
    mjGEOM_PLANE, mjGEOM_HFIELD, mjGEOM_SPHERE, mjGEOM_CAPSULE = 0, 1, 2, 3
    mjGEOM_ELLIPSOID, mjGEOM_CYLINDER, mjGEOM_BOX, mjGEOM_MESH = 4, 5, 6, 7


PRIMITIVE_COLLIDERS = (int(_G.mjGEOM_SPHERE), int(_G.mjGEOM_CAPSULE),
                       int(_G.mjGEOM_ELLIPSOID), int(_G.mjGEOM_CYLINDER), int(_G.mjGEOM_BOX))


def primitive_thickness(gtype: int, size: np.ndarray) -> float:
    """A primitive's smallest full extent in m: the G7 wafer reading of a mesh hull
    (smallest principal extent), exact for a primitive. Cylinder and capsule `size` is
    (radius, half-length)."""
    r, h = float(size[0]), float(size[1])
    if gtype in (int(_G.mjGEOM_BOX), int(_G.mjGEOM_ELLIPSOID)):
        return 2.0 * float(np.min(size[:3]))
    if gtype == int(_G.mjGEOM_CYLINDER):
        return 2.0 * min(r, h)
    return 2.0 * r                                  # sphere, capsule


def _fib_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    p = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    return np.vstack([p, np.eye(3), -np.eye(3)])    # the six extremes, for exact extent


def primitive_points(gtype: int, size: np.ndarray, k: int = 5) -> np.ndarray:
    """Surface sample of a primitive in its own frame: its corners/rims, so the convex
    hull is right, plus points over its faces, so a share of points inside another
    body's hull means a share of its surface (S1)."""
    r, h = float(size[0]), float(size[1])
    t = np.linspace(-1.0, 1.0, k)
    if gtype == int(_G.mjGEOM_BOX):
        u, v = (a.ravel() for a in np.meshgrid(t, t))
        faces = []
        for ax in range(3):
            for s in (-1.0, 1.0):
                p = np.zeros((len(u), 3))
                p[:, ax], p[:, (ax + 1) % 3], p[:, (ax + 2) % 3] = s, u, v
                faces.append(p)
        return np.unique(np.vstack(faces), axis=0) * np.asarray(size[:3], float)
    if gtype in (int(_G.mjGEOM_SPHERE), int(_G.mjGEOM_ELLIPSOID)):
        sc = np.array([r, r, r]) if gtype == int(_G.mjGEOM_SPHERE) else np.asarray(size[:3])
        return _fib_sphere(8 * k * k) * sc
    ang = np.linspace(0.0, 2 * np.pi, 4 * k * 2, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], 1) * r
    rings = [ring + [0.0, 0.0, z] for z in t * h]
    if gtype == int(_G.mjGEOM_CYLINDER):
        disc = [ring * f for f in np.linspace(0.0, 1.0, k)[:-1]]
        caps = [np.vstack(disc) + [0.0, 0.0, s * h] for s in (-1.0, 1.0)]
        return np.vstack(rings + caps)
    s = _fib_sphere(8 * k * k) * r                  # capsule: two hemispheres
    caps = [s[s[:, 2] >= 0] + [0.0, 0.0, h], s[s[:, 2] < 0] - [0.0, 0.0, h]]
    return np.vstack(rings + caps)


def is_wafer(t: float, rel_floor: float) -> bool:
    """G7's wafer rule on one hull's (or primitive's) thickness ``t``: thin at any scale,
    or thinner than both the gate ceiling `G7_WAFER_CEIL_M` and ``rel_floor``
    (`WAFER_REL_FRAC` x the object's diagonal)."""
    return t < WAFER_HARD_FLOOR_M or (t < G7_WAFER_CEIL_M and t < rel_floor)


def wafer_floor_mm(rel_floor: float) -> float:
    """The effective wafer floor G7 reports, in mm."""
    return round(max(WAFER_HARD_FLOOR_M, min(G7_WAFER_CEIL_M, rel_floor)) * 1000, 4)


def m1_finding(ext, info: dict, measures) -> Finding:
    """M1's verdict on the world collider box extents ``ext`` (the judgement half of
    `static.mesh.check_m1_scale`, shared with `newton.static_usd`). ``measures`` is a
    zero-argument callable returning the `plausibility_measures` dict (or None); it is
    called only when the size is outside the band but inside the prior-confirmed band."""
    ext = np.asarray(ext, float)
    lo, hi = SCALE_BAND_M
    biggest = float(ext.max())
    ok = lo <= biggest <= hi
    detail = {
        "extents_m": [round(float(x), 4) for x in ext],
        "largest_dim_m": round(biggest, 4),
        "band_m": list(SCALE_BAND_M),
        "aspect_ratio": round(float(ext.max() / max(ext.min(), 1e-9)), 1),
    }
    if info.get("size"):
        detail["convert_info_size"] = [round(float(x), 4) for x in info["size"]]
    if hi < biggest <= SCALE_TOP_WITH_PRIOR_M or SCALE_BOTTOM_WITH_PRIOR_M <= biggest < lo:
        mz = measures() or {}
        rh, rl = mz.get("ratio_h"), mz.get("ratio_largest")
        detail["prior"] = mz.get("prior")
        detail["prior_from"] = mz.get("prior_from")
        detail["ratio_h"] = None if rh is None else round(float(rh), 3)
        detail["ratio_largest"] = None if rl is None else round(float(rl), 3)
        # longest vs longest when the VLM itself gave more than a height (pose-free); else
        # height. A width/depth taken from the source's declared box ("+declared") is not
        # evidence here: the build was scaled from that same declaration, so it would
        # confirm itself.
        full = (len(mz.get("prior") or {}) > 1
                and not str(mz.get("prior_from") or "").endswith("+declared"))
        use = rl if full else rh
        detail["confirmed_on"] = "ratio_largest" if full else "ratio_h"
        ok = use is not None and 1.0 / SCALE_PRIOR_H_FOLD <= use <= SCALE_PRIOR_H_FOLD
        detail["large_confirmed_by_prior" if biggest > hi else "small_confirmed_by_prior"] = ok
    if not ok:
        detail["failure"] = (f"largest dimension {biggest:.3f} m is outside "
                             f"[{lo}, {hi}] m and no size prior confirms it ("
                             f"{SCALE_BOTTOM_WITH_PRIOR_M}-{SCALE_TOP_WITH_PRIOR_M} m with a prior size within "
                             f"{SCALE_PRIOR_H_FOLD}x) — wrong units or a broken scale")
    return Finding("M1_scale", ok, round(biggest, 4), None, None, detail=detail)


def _declared_box(declared) -> tuple[float, float, float] | None:
    """A source's declared ``W*D*H`` cm string as metres, or ``None``."""
    import re
    try:
        W, D, H = (float(x) / 100.0 for x in re.split(r"[*x×]", str(declared).strip()))
    except (TypeError, ValueError):
        return None
    return (W, D, H) if min(W, D, H) > 0 else None


def prior_size(prior: dict | None, src: str, info: dict, built=None) -> tuple[dict, str]:
    """``({"height_m", "width_m", "depth_m"} subset, where from)`` from an already
    resolved `object_prior` record ``prior`` (found at ``src``), else the height the
    converter recorded (``info.vlm_size.prior_h_m``); ``({}, "none")`` with neither.
    The pure half of `static.mass._prior_size`."""
    size = {}
    if prior:
        from simsure.core import prior_fields as _op
        size = {k: float(v) for k, v in _op.size_of(prior).items()
                if isinstance(v, (int, float)) and float(v) > 0}
    if not size:
        h = (info.get("vlm_size") or {}).get("prior_h_m")
        if isinstance(h, (int, float)) and h > 0:
            size, src = {"height_m": float(h)}, "convert_info"
        else:
            return {}, "none"
    if set(size) == {"height_m"}:
        # A height alone says nothing about the longest side: an open laptop whose
        # source declares the closed lid (32*22*1.8 cm) would compare its 0.32 m
        # longest side to a 0.02 m "prior" and fail M5. The source's declared box gives
        # the longest side; a unit error still scales it, so size_vs_prior still fires.
        # A declared box that merely copies the built box (some sources write their
        # built extents as "dimension") is no evidence: ignored, else it passes every
        # size it is compared to.
        wd = _declared_box(info.get("declared_dimension_cm"))
        if wd is not None and built is not None and np.allclose(
                np.sort(wd), np.sort(np.asarray(built, float)), rtol=0.02, atol=1e-3):
            wd = None
        if wd is not None:
            size = {**size, "width_m": wd[0], "depth_m": wd[1]}
            src += "+declared"
    return size, src


def add_prior_ratios(out: dict, size: dict, src: str) -> dict:
    """Write ``prior_from`` / ``prior`` / ``ratio_h`` / ``ratio_largest`` (built / prior
    height, built / prior longest side) into a `plausibility_measures` dict ``out``."""
    out["prior_from"] = src
    if size:
        out["prior"] = size
        if "height_m" in size:
            out["ratio_h"] = out["height_m"] / size["height_m"]
        out["ratio_largest"] = out["largest_m"] / max(size.values())
    return out


def _na(name: str, why: str) -> Finding:
    return Finding(name, True, 0.0, None, None, detail={"n/a": why})


def _aabb_gap(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    """Separation between two AABBs (0 when they overlap)."""
    d = np.maximum(np.maximum(a[0] - b[1], b[0] - a[1]), 0.0)
    return float(np.linalg.norm(d))


def _clusters(boxes: list[tuple[np.ndarray, np.ndarray]], tol: float) -> list[list[int]]:
    """Group AABBs that touch (within ``tol``): union-find over proximity."""
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _aabb_gap(boxes[i], boxes[j]) <= tol:
                parent[find(i)] = find(j)
    out: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


_HANDLE_TOKENS = ("handle", "knob", "grip", "pull", "clasp", "latch", "lever")
FITTING_VOL_FRAC = 0.10       # a body under this share of its parent's collider box
                              # is a fitting bolted onto it, not a part in its own right


#: A body counts as leaking visual mass when it is heavier than its colliders alone by
#: more than this fraction. Relative, because the two numbers come from the same model
#: compiled twice and any honest difference between them is float noise, which scales.
#: The 1 % is generous on purpose: the defect it is for (a visual mesh weighing as
#: much as the part) is a factor, not a percent.
VISUAL_LEAK_FRAC = 0.01
#: ...plus a floor for the one case the fraction cannot cover: colliders that weigh
#: exactly nothing, where any fraction of zero is zero. A nanogram is 1000x below
#: `mass_model.MIN_MASS_KG`, the lightest body the converter will emit, so nothing
#: modelled can hide under it.
VISUAL_LEAK_ABS_KG = 1e-9


#: The inward-opening check's ID. Named once because the same two characters also name a
#: ladder arm (`S1` = coacd), and readers that must never hard-code an arm (the exporter)
#: import this instead of spelling the check.
INWARD_GATE = "S1"


def _box(ext) -> str:
    return "x".join(f"{x:.3g}" for x in ext)


def m5_finding(mz: dict) -> Finding:
    """M5's verdict on `static.mass.plausibility_measures`' numbers (the judgement
    half of `static.mass.check_m5_plausible`, shared with `newton.static_usd`)."""
    from simsure.core import thresholds as TH
    fails = {}
    rho, cap = mz["bulk_density"], mz["bulk_density_ceiling"]
    if np.isfinite(rho) and rho < TH.M3P_BULK_RHO_MIN_KG_M3:
        fails["bulk_density_low"] = (f"{mz['total_mass_kg']:.4g} kg in a "
                                     f"{_box(mz['extents_m'])} m box = {rho:.3g} kg/m^3 "
                                     f"< {TH.M3P_BULK_RHO_MIN_KG_M3}")
    if np.isfinite(rho) and rho > cap:
        fails["bulk_density_high"] = (f"{mz['total_mass_kg']:.4g} kg in a "
                                      f"{_box(mz['extents_m'])} m box = {rho:.3g} kg/m^3 "
                                      f"> {cap:.4g}")
    wb = mz.get("worst_body")
    if wb is not None and wb["over"] > 1.0:
        fails["body_density_high"] = (f"body {wb['name']}: {wb['mass_kg']:.4g} kg in its "
                                      f"{_box(wb['bbox_m'])} m box = {wb['density']:.3g} "
                                      f"kg/m^3 > {wb['ceiling']:.4g}")
    cov = mz["collider_over_visual"]
    if mz["size_from"] == "visual" and cov > TH.M3P_COLLIDER_OVER_VISUAL:
        fails["collider_bigger_than_visual"] = (
            f"collider box longest side {max(mz['collider_extents_m']):.3g} m is "
            f"{cov:.3g}x the visual's {mz['largest_m']:.3g} m > "
            f"{TH.M3P_COLLIDER_OVER_VISUAL}x")
    rs = [r for r in (mz.get("ratio_h"), mz.get("ratio_largest"))
          if r is not None and np.isfinite(r) and r > 0]
    if not rs:
        mz["size_vs_prior"] = "n/a: no prior size"
    elif min(rs) > TH.M3P_SIZE_FOLD_BIG:
        fails["size_vs_prior"] = (f"built H {mz['height_m']:.3g} m / longest "
                                  f"{mz['largest_m']:.3g} m vs prior {mz['prior']}: both "
                                  f">= {min(rs):.3g}x larger > {TH.M3P_SIZE_FOLD_BIG}x")
    elif max(rs) < 1.0 / TH.M3P_SIZE_FOLD_SMALL:
        fails["size_vs_prior"] = (f"built H {mz['height_m']:.3g} m / longest "
                                  f"{mz['largest_m']:.3g} m vs prior {mz['prior']}: both "
                                  f">= {1 / max(rs):.3g}x smaller > "
                                  f"{TH.M3P_SIZE_FOLD_SMALL}x")
    detail = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in mz.items()}
    detail["bars"] = {"bulk_rho_min_kg_m3": TH.M3P_BULK_RHO_MIN_KG_M3,
                      "rho_max_kg_m3": [TH.M3P_RHO_MAX_SMALL_KG_M3, TH.M3P_RHO_MAX_LARGE_KG_M3],
                      "rho_max_at_m": [TH.M3P_RHO_SMALL_L_M, TH.M3P_RHO_LARGE_L_M],
                      "body_ceiling_factor": TH.M3P_BODY_CEILING_FACTOR,
                      "size_fold_big": TH.M3P_SIZE_FOLD_BIG,
                      "size_fold_small": TH.M3P_SIZE_FOLD_SMALL,
                      "collider_over_visual": TH.M3P_COLLIDER_OVER_VISUAL}
    if fails:
        detail["failure"] = fails
    return Finding("M5_plausible", not fails, round(float(rho), 4) if np.isfinite(rho) else 0.0,
                   None, None, detail=detail)
