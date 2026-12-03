"""Interior + handle test for drawer / door joints. Geometry only.

Per movable hinge/slide joint of a compiled release model, at the
closed pose (qpos0) in a frame of the joint's own opening direction ``n`` (slide: the
axis toward the open end; hinge: the leaf's mean motion just off closed):

* ``kind``: drawer (horizontal slide), door (vertical hinge) / flap (horizontal hinge)
  when the leaf is a thin panel hinged at its edge, lid (panel facing up), vslide, spin
  (axis through the leaf's middle), block, other. :func:`is_closure` keeps drawers,
  doors and flaps at the carcass front (``front_gap``) with the body behind them
  (``behind_frac``) that travel like one (``travel``): buttons, dials, laptop screens,
  plinths are not asked.
* ``depth_ratio``: leaf extent along ``n`` / carcass extent along ``n``. A front panel is
  a few %, a drawer with its box tens of %.
* ``interior_frac``: space the closed leaf shuts in and opening exposes (G4's voxel
  cavity with the leaf's front sealed) / (leaf footprint x carcass depth). 0 = nothing
  behind it. ``leaf_hollow``: the leaf's own hollow (a drawer box) / its bounding box. ``behind_depth``: median free depth behind the leaf to
  the carcass / depth, for doors on cabinets too leaky to enclose anything.
* ``coverage`` / ``handle_ratio``: share of the leaf's footprint (plane normal to ``n``)
  with a CARCASS surface right behind the leaf's back face, and leaf footprint / the
  footprint of the parts forming that sheet. A handle on a static drawer front: ~1 and
  a few %.
* ``sheet_parts`` / ``slot_parts``: carcass parts forming that sheet, and carcass parts
  inside the leaf's footprint prism behind it (``slot_depth``, ``slot_cover``: a drawer
  box left in the body covers the footprint; rails project to lines). What the
  re-segment repair moves into the leaf (`simsure.refine.interior_repair`).
* ``fused``: the leaf splits into two side-by-side panel groups, each a panel on the
  leaf's front surface (:func:`_two_fronts`): two leaves on one joint.

:func:`classify` turns a row into one class: handle_only (b), panel_no_box (c),
front_only / no_interior (a), fused, ok, n/a. Thresholds: :data:`TH`, set by hand on
rendered examples.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import ndimage

#: classification thresholds (set from the measured distributions, see module doc)
TH = {
    "handle_depth_max": 0.25,     # a handle is shallow
    "handle_cov_min": 0.85,       # ...sits on a carcass sheet over most of its footprint
    "handle_ratio_max": 0.1,      # ...that is >= 10x its own footprint
    "handle_area_max": 0.03,      # and the leaf is <= 3 % of the carcass face
    "front_depth_max": 0.15,      # a drawer leaf this shallow is a front panel only
    "slot_depth_min": 0.3,        # static parts behind it this deep = a box left behind
    "slot_cover_min": 0.5,        # ...covering half its footprint (not rails, dividers)
    "behind_min": 0.5,            # a closure has the body behind >= half its footprint
    "behind_depth_min": 0.25,     # a door with >= 25 % of the depth free behind it is ok
    "interior_min": 0.10,         # interior_frac below this = nothing behind the leaf
    "fused_min_side": 0.3,        # each fused leaf group spans >= 30 % of the width
    "fused_max_overlap": 0.08,    # and the two overlap by <= 8 % of the width
    "fused_min_area": 0.2,        # and each holds >= 20 % of the leaf footprint
    "fused_front_area": 0.3,      # and each is a panel: >= 30 % of the front face
    "fused_front_span": 0.7,      # spanning >= 70 % of it across the seam
    "door_min_offset": 0.3,       # hinge axis to leaf centroid / leaf width: edge hinge ~0.5
    "door_max_thin": 0.4,         # leaf thickness along n / its smaller in-plane extent
    "front_gap_max": 0.15,        # leaf front within 15 % of the depth of the carcass front
    "drawer_min_travel": 0.15,    # a drawer slides >= 15 % of the body depth
    "drawer_min_travel_diag": 0.05,  # ...and >= 5 % of the object diagonal
    "door_min_travel_rad": 0.8,   # a door / flap opens >= ~45 deg
}
NGRID = 120                       # footprint raster: object diagonal / NGRID
PART_RE = (re.compile(r"^p(\d+)_"), re.compile(r"^handle_col_(\d+)_"))


def part_of(name: str, extra: dict | None = None) -> int | None:
    for r in PART_RE:
        m = r.match(name)
        if m:
            return int(m.group(1))
    return (extra or {}).get(name)


class Model:
    """A compiled release model at qpos0 with per-part world surface samples."""

    def __init__(self, model_dir: Path, xml: str = "model.xml"):
        import mujoco
        self.mj = mujoco
        self.dir = Path(model_dir)
        self.m = m = mujoco.MjModel.from_xml_path(str(self.dir / xml))
        self.d = mujoco.MjData(m)
        mujoco.mj_forward(m, self.d)
        try:
            self.info = json.loads((self.dir / "convert_info.json").read_text())
        except (OSError, ValueError):
            self.info = {}
        # geoms the part regex misses (`handle_bar`): from convert_info.part_geoms
        pg = self.info.get("part_geoms") or {}
        extra = {}
        for gs in pg.values():
            ks = {part_of(g) for g in gs} - {None}
            if len(ks) == 1:
                k = ks.pop()
                for g in gs:
                    if part_of(g) is None:
                        extra[g] = k
        self.extra = extra
        self.gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}"
                      for g in range(m.ngeom)]
        self.gpart = [part_of(n, extra) for n in self.gname]
        # geom -> the source's part name (convert_info.part_geoms), for the closure names
        by_name = {g: name for name, gs in pg.items() for g in gs}
        self.pname = {g: by_name[n] for g, n in enumerate(self.gname) if n in by_name}
        mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
        self.vis = [g for g in range(m.ngeom) if self.gname[g].endswith("_vis")
                    and int(m.geom_type[g]) == mesh]
        coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                and int(m.geom_type[g]) == mesh]
        if not self.vis:                      # no separate visuals: colliders are the visuals
            self.vis = coll
        self.owner = self._owners()
        self.joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)
                       if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                                 int(mujoco.mjtJoint.mjJNT_SLIDE))]
        V = np.vstack([self.world_verts(g) for g in self.vis])
        self.diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        self.pitch = self.diag / NGRID

    def _owners(self) -> dict[int, str | None]:
        m, mj = self.m, self.mj
        jb = {int(m.jnt_bodyid[j]): mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j)
              for j in range(m.njnt)}
        out = {}
        for b in range(m.nbody):
            x = b
            while x > 0 and x not in jb:
                x = int(m.body_parentid[x])
            out[b] = jb.get(x) if x > 0 else None
        return out

    def subtree(self, jname: str) -> set[int]:
        m = self.m
        j = self.mj.mj_name2id(m, self.mj.mjtObj.mjOBJ_JOINT, jname)
        out = {int(m.jnt_bodyid[j])}
        for b in range(m.nbody):
            if int(m.body_parentid[b]) in out:
                out.add(b)
        return out

    def pose(self, q: dict | None = None):
        self.d.qpos[:] = self.m.qpos0
        for name, v in (q or {}).items():
            j = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_JOINT, name)
            self.d.qpos[self.m.jnt_qposadr[j]] = v
        self.mj.mj_forward(self.m, self.d)

    def mesh_vf(self, g):
        m = self.m
        k = int(m.geom_dataid[g])
        V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        F = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
        return V, F

    def world_verts(self, g):
        V, F = self.mesh_vf(g)
        if len(F):
            V = V[np.unique(F)]          # a split OBJ keeps its unused vertices
        return V @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def samples(self, g, spacing: float, cap: int = 60000, seed: int = 0):
        """Area-weighted surface samples of geom g (world, current pose) + its vertices."""
        V, F = self.mesh_vf(g)
        W = V @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
        if not len(F):
            return W
        T = W[F]
        W = W[np.unique(F)]
        a = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        n = int(min(cap, max(200, a.sum() / spacing ** 2)))
        if a.sum() <= 0:
            return W
        rng = np.random.default_rng(seed)
        i = rng.choice(len(F), n, p=a / a.sum())
        r = rng.random((n, 2))
        flip = r.sum(1) > 1
        r[flip] = 1 - r[flip]
        P = T[i, 0] + r[:, :1] * (T[i, 1] - T[i, 0]) + r[:, 1:] * (T[i, 2] - T[i, 0])
        return np.vstack([P, W])


def _raster(ab, lo, p, shape):
    idx = np.floor((ab - lo) / p).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    g = np.zeros(shape, bool)
    g[tuple(idx[ok].T)] = True
    return g


def _fp(g):
    """Footprint: occupied cells, closed and hole-filled (a panel sampled sparsely)."""
    return ndimage.binary_fill_holes(ndimage.binary_closing(g, iterations=1)) | g


def _closed(g):
    return ndimage.binary_closing(g, iterations=1) | g


def _behind_depth(LP, CP, s, ab, lo, p, shape, FL, t, D) -> float:
    """Median over the leaf's footprint cells of the free depth behind its back face to
    the nearest carcass surface (capped at D), / D. A door on a solid block ~0; a
    cabinet door, even a louvered one in a leaky carcass, ~the cabinet depth."""
    def cells(P):
        idx = np.floor((ab(P) - lo) / p).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
        return np.ravel_multi_index(tuple(idx[ok].T), shape), s(P)[ok]
    lc, ls = cells(LP)
    back = np.full(int(np.prod(shape)), np.inf)
    np.minimum.at(back, lc, ls)
    cc, cs = cells(CP)
    keep = cs < back[cc] - t
    near = np.full(int(np.prod(shape)), -np.inf)
    np.maximum.at(near, cc[keep], cs[keep])
    f = np.flatnonzero(FL.ravel() & np.isfinite(back))
    if not len(f):
        return 0.0
    gap = np.where(np.isfinite(near[f]), back[f] - near[f], D)
    return float(np.median(np.minimum(gap, D)) / max(D, 1e-9))


def _open_end(m, jid) -> float:
    lo, hi = (float(x) for x in m.jnt_range[jid])
    if not m.jnt_limited[jid]:
        return np.pi / 2
    return hi if abs(hi) >= abs(lo) else lo


def joint_frame(M: Model, jname: str, leaf_pts_fn) -> dict:
    """Opening direction n, in-plane u, v and the joint kind."""
    m, mj = M.m, M.mj
    jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jname)
    slide = int(m.jnt_type[jid]) == int(mj.mjtJoint.mjJNT_SLIDE)
    qe = _open_end(m, jid)
    M.pose()
    b = int(m.jnt_bodyid[jid])
    axis = M.d.xmat[b].reshape(3, 3) @ m.jnt_axis[jid]
    axis /= np.linalg.norm(axis) + 1e-12
    P0 = leaf_pts_fn()
    if slide:
        n = axis * np.sign(qe or 1.0)
    else:
        M.pose({jname: 0.08 * qe})
        P1 = leaf_pts_fn()
        M.pose()
        disp = (P1 - P0).mean(0)
        disp -= axis * (disp @ axis)
        n = disp / (np.linalg.norm(disp) + 1e-12)
    z = np.array([0.0, 0.0, 1.0])
    v = z - n * (z @ n)
    if np.linalg.norm(v) < 0.3:
        v = np.array([1.0, 0, 0]) - n * n[0]
    v /= np.linalg.norm(v)
    u = np.cross(n, v)
    nz = abs(float(n @ z))
    if slide:
        kind = "drawer" if nz < 0.5 else "vslide"
    else:
        az = abs(float(axis @ z))
        if nz >= 0.5:
            kind = "lid"
        elif az > 0.8:
            kind = "door"
        elif az < 0.3:
            kind = "flap"
        else:
            kind = "other"
    # a door/flap is a PANEL hinged at its EDGE: a swivel (lamp, chair seat, knob) turns
    # about an axis through its own middle, a block is not thin along n
    shape = {}
    if not slide:
        pv = M.d.xpos[b] + M.d.xmat[b].reshape(3, 3) @ m.jnt_pos[jid]
        r = P0.mean(0) - pv
        r -= axis * (r @ axis)
        dist = float(np.linalg.norm(r))
        dvec = r / (dist + 1e-12)
        w = _span(P0 @ dvec)
        ext = sorted([_span(P0 @ n), _span(P0 @ u), _span(P0 @ v)])
        shape = {"hinge_offset": round(dist / max(w, 1e-9), 3),
                 "thin": round(_span(P0 @ n) / max(min(_span(P0 @ u), _span(P0 @ v)), 1e-9), 3)}
        if kind in ("door", "flap") and (shape["hinge_offset"] < TH["door_min_offset"]
                                         or shape["thin"] > TH["door_max_thin"]):
            kind = "spin" if shape["hinge_offset"] < TH["door_min_offset"] else "block"
    return {"slide": slide, "n": n, "u": u, "v": v, "axis": axis, "q_open": float(qe),
            "kind": kind, "jid": int(jid), **shape}


def _span(x):
    return float(np.percentile(x, 99.5) - np.percentile(x, 0.5)) if len(x) else 0.0


def measure_joint(M: Model, jname: str, cavity: bool = True) -> dict:
    """The signals of one joint (module doc)."""
    leaf_b = M.subtree(jname)
    sp = M.pitch / 2.5
    M.pose()
    leaf_g = [g for g in M.vis if int(M.m.geom_bodyid[g]) in leaf_b]
    carc_g = [g for g in M.vis if M.owner[int(M.m.geom_bodyid[g])] is None]
    if not leaf_g or not carc_g:
        return {"joint": jname, "error": "no leaf or no carcass visual"}

    def leaf_pts():
        return np.vstack([M.samples(g, sp * 2, cap=8000) for g in leaf_g])
    fr = joint_frame(M, jname, leaf_pts)
    n, u, v = fr["n"], fr["u"], fr["v"]
    M.pose()
    L = {g: M.samples(g, sp) for g in leaf_g}
    C = {g: M.samples(g, sp) for g in carc_g}
    LP = np.vstack(list(L.values()))
    CP = np.vstack(list(C.values()))
    s = lambda P: P @ n
    ab = lambda P: np.c_[P @ u, P @ v]
    D = _span(s(CP))
    allab = np.vstack([ab(LP), ab(CP)])
    p = M.pitch
    lo = allab.min(0) - 3 * p
    shape = tuple(np.ceil((allab.max(0) + 3 * p - lo) / p).astype(int) + 1)
    FL = _fp(_raster(ab(LP), lo, p, shape))
    AL = float(FL.sum()) * p * p
    sL = s(LP)
    s_front, s_back = float(np.percentile(sL, 99.5)), float(np.percentile(sL, 0.5))
    leaf_depth = s_front - s_back
    t = max(2 * p, 0.03 * D)
    # carcass sheet right behind the leaf's back face, per part
    sheet = np.zeros(shape, bool)
    major = np.zeros(shape, bool)          # parts covering >= 30 % of the leaf
    parts_sheet, parts_slot = {}, {}
    FLd = ndimage.binary_dilation(FL, iterations=2)
    by_part: dict = {}
    for g, P in C.items():
        k = M.gpart[g] if M.gpart[g] is not None else f"g{g}"
        by_part.setdefault(k, []).append(P)
    carc_ab = ab(CP)
    carc_fp = _fp(_raster(carc_ab, lo, p, shape))
    carc_lo, carc_hi = np.percentile(carc_ab, 0.5, axis=0), np.percentile(carc_ab, 99.5, axis=0)
    s_carc_min = float(np.percentile(s(CP), 0.5))
    for k, Ps in by_part.items():
        P = np.vstack(Ps)
        sp_ = s(P)
        inslab = (sp_ >= s_back - t) & (sp_ <= s_back + max(t, 0.5 * leaf_depth))
        if inslab.any():
            r = _raster(ab(P[inslab]), lo, p, shape)
            cov = float((r & FLd).sum()) / max(1.0, float(FL.sum()))
            if cov > 0.05:
                sheet |= r
                if cov >= 0.3:
                    major |= r
                parts_sheet[k] = {"cov": round(min(cov, 1.0), 3),
                                  "area_frac": round(float(_fp(_raster(ab(P), lo, p, shape)).sum())
                                                     / max(1.0, float(carc_fp.sum())), 3),
                                  "depth": round(_span(sp_) / max(D, 1e-9), 3)}
        # slot: inside the footprint prism, behind the leaf front
        idx = np.floor((ab(P) - lo) / p).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
        inside = np.zeros(len(P), bool)
        inside[ok] = FLd[tuple(idx[ok].T)]
        frac = float((inside & (sp_ <= s_front + t)).mean())
        pfp = _fp(_raster(ab(P), lo, p, shape))
        # a drawer box sits INSIDE the body: not on its back face or its outer sides/top/
        # bottom (a whole cabinet module behind a fused front is not a box)
        pab = ab(P)
        inner = (float(np.percentile(sp_, 1)) > s_carc_min + t
                 and np.all(np.percentile(pab, 1, axis=0) > carc_lo + t)
                 and np.all(np.percentile(pab, 99, axis=0) < carc_hi - t))
        if frac >= 0.85 and pfp.sum() <= 1.5 * FL.sum() and inner:
            parts_slot[k] = {"frac": round(frac, 3), "depth": round(_span(sp_) / max(D, 1e-9), 3),
                             "s_min": round((float(sp_.min()) - s_back) / max(D, 1e-9), 3)}
    # no hole fill: the face-frame ring around an overlay drawer is not a sheet behind it
    sheet_fp = _closed(sheet)
    coverage = float((FL & ndimage.binary_dilation(sheet_fp, iterations=1)).sum()) / max(1.0, float(FL.sum()))
    # the sheet a handle sits on = the parts right behind most of it, not every carcass
    # surface coplanar with it (a console's whole front frame read as one sheet)
    A_sheet = float(_closed(major).sum()) * p * p
    s_carc_max = float(np.percentile(s(CP), 99.5))
    slot_depth, slot_cover = 0.0, 0.0
    if parts_slot:
        Ps = np.vstack([np.vstack(by_part[k]) for k in parts_slot])
        slot_depth = _span(s(Ps)) / max(D, 1e-9)
        # a drawer box covers the leaf's footprint (its front/back walls); dividers and
        # rails left in the slot project to lines
        slot_cover = float((_fp(_raster(ab(Ps), lo, p, shape)) & FL).sum()) / max(1.0, float(FL.sum()))
    # carcass behind the leaf over its footprint: a container's closure has the body
    # behind it; a laptop screen, a bench plinth, a gate do not
    beh = CP[s(CP) < s_front - t]
    behind_frac = (float((_fp(_raster(ab(beh), lo, p, shape)) & FL).sum()) / max(1.0, float(FL.sum()))
                   if len(beh) else 0.0)
    row = {"joint": jname, "kind": fr["kind"], "slide": fr["slide"],
           "hinge_offset": fr.get("hinge_offset"), "thin": fr.get("thin"),
           "role": (M.info.get("joint_roles") or {}).get(jname),
           "leaf_names": sorted({M.pname[g] for g in leaf_g if M.pname.get(g)}),
           "n": [round(x, 4) for x in n], "q_open": round(fr["q_open"], 5),
           "pitch_mm": round(p * 1000, 2), "body_depth_m": round(D, 4),
           "leaf_depth_m": round(leaf_depth, 4),
           "depth_ratio": round(leaf_depth / max(D, 1e-9), 4),
           "leaf_area_m2": round(AL, 5), "leaf_area_frac": round(float(FL.sum()) / max(1.0, float(carc_fp.sum())), 4),
           "coverage": round(coverage, 3),
           "handle_ratio": round(AL / A_sheet, 4) if A_sheet > 0 else None,
           "sheet_parts": parts_sheet, "slot_parts": parts_slot,
           "slot_depth": round(slot_depth, 3), "slot_cover": round(slot_cover, 3),
           "behind_frac": round(behind_frac, 3),
           "behind_depth": round(_behind_depth(LP, CP, s, ab, lo, p, shape, FL, t, D), 3),
           # leaf front behind the carcass front along n (0 = at the front face; a push
           # button moving into the body ~1) and travel / depth (a button: a few %)
           "front_gap": round((s_carc_max - s_front) / max(D, 1e-9), 4),
           "travel": round(abs(fr["q_open"]) / max(D, 1e-9), 4) if fr["slide"]
           else round(abs(fr["q_open"]), 4),
           "travel_diag": round(abs(fr["q_open"]) / M.diag, 4) if fr["slide"] else None,
           "leaf_parts": sorted({str(M.gpart[g]) for g in leaf_g}),
           "n_leaf_parts": len({M.gpart[g] for g in leaf_g})}
    row["fused"] = fused(M, leaf_g, L, fr)
    if cavity:
        row.update(interior(M, jname, AL, D, fr, FL, lo, p, s_front))
    return row


def interior(M: Model, jname: str, area: float, depth: float, fr: dict, FL, lo2, p2,
             s_front: float) -> dict:
    """The space the closed leaf shuts in and opening it exposes, as a fraction of the
    footprint x depth box behind it.

    `sim.cavity._cavity` (G4) with one change: the leaf's front layer is sealed over its
    footprint at the closed pose, so a louvered or glass-less door (whose mesh has holes)
    still closes its cabinet. Voxels at diag/96: free and enclosed with the leaf closed
    and exterior with it open, minus a 2-voxel skin. Plus ``leaf_hollow``
    (:func:`_leaf_hollow`)."""
    try:
        n, u, v = fr["n"], fr["u"], fr["v"]
        M.pose()
        sp = M.diag / 96

        def pts(q):
            M.pose({jname: q})
            out = [M.samples(g, sp / 3, cap=400000) for g in M.vis]
            M.pose()
            return np.vstack(out)
        P0, P1 = pts(0.0), pts(fr["q_open"])
        allp = np.vstack([P0, P1])
        lo, hi = allp.min(0) - 3 * sp, allp.max(0) + 3 * sp
        shape = tuple(np.ceil((hi - lo) / sp).astype(int) + 1)
        occ0 = _occ3(P0, lo, sp, shape)
        # seal: voxel centres within the leaf footprint and its front 2 voxels
        C = (np.argwhere(np.ones(shape, bool)) + 0.5) * sp + lo
        sv = C @ n
        cand = (sv <= s_front + 0.5 * sp) & (sv >= s_front - 2 * sp)
        ab = np.c_[C[cand] @ u, C[cand] @ v]
        idx = np.floor((ab - lo2) / p2).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(FL.shape)), axis=1)
        inside = np.zeros(len(ab), bool)
        inside[ok] = FL[tuple(idx[ok].T)]
        seal = np.zeros(int(np.prod(shape)), bool)
        seal[np.flatnonzero(cand)[inside]] = True
        occ0s = occ0 | seal.reshape(shape)
        ext0, free0 = _ext3(occ0s)
        ext1, free1 = _ext3(_occ3(P1, lo, sp, shape))
        enc0 = free0 & ~ext0 & ~ndimage.binary_dilation(occ0s, iterations=2)
        # exposed by opening; a drawer box's own hollow is in here too (its world voxels
        # are exterior once the box has slid out), so G4's leaf-own split is not needed
        n_cav = int((enc0 & ext1).sum())
        vol = n_cav * sp ** 3
        return {"cavity_vox": n_cav, "pitch_int_mm": round(sp * 1000, 1),
                "interior_L": round(vol * 1000, 3),
                "interior_frac": round(vol / max(area * depth, 1e-12), 4),
                "leaf_hollow": _leaf_hollow(M, jname, sp)}
    except Exception as e:                                          # noqa: BLE001
        return {"interior_error": f"{type(e).__name__}: {str(e)[:160]}"}


def _leaf_hollow(M: Model, jname: str, sp: float) -> float:
    """The leaf ALONE seen from above: the area its TALL columns (walls reaching >= 60 %
    of its height) ring in, / its top-view bounding box. A drawer box (walls around a low
    floor) ~0.5+, a front panel or a solid slab 0. For drawers in a carcass too leaky for
    the cavity test (PartNet-Mobility cabinets with open tops)."""
    leaf = M.subtree(jname)
    M.pose()
    gs = [g for g in M.vis if int(M.m.geom_bodyid[g]) in leaf]
    P = np.vstack([M.samples(g, sp / 3, cap=400000) for g in gs])
    z0, z1 = np.percentile(P[:, 2], [0.5, 99.5])
    if z1 - z0 < 3 * sp:
        return 0.0
    lo = P[:, :2].min(0) - 2 * sp
    shape = tuple(np.ceil((P[:, :2].max(0) + 2 * sp - lo) / sp).astype(int) + 1)
    idx = np.floor((P[:, :2] - lo) / sp).astype(int)
    top = np.full(shape, -np.inf)
    np.maximum.at(top, (idx[:, 0], idx[:, 1]), P[:, 2])
    tall = top >= z0 + 0.6 * (z1 - z0)
    tall = ndimage.binary_closing(tall, iterations=1) | tall
    hole = ndimage.binary_fill_holes(tall) & ~tall
    return round(float(hole.sum()) / max(1.0, float(np.prod(np.ptp(P[:, :2], 0) / sp))), 4)


def _occ3(P, lo, p, shape):
    idx = np.floor((P - lo) / p).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    occ = np.zeros(shape, bool)
    occ[tuple(idx[ok].T)] = True
    return occ


def _ext3(occ):
    """(exterior, free): free = not within 1 voxel of a surface; exterior = the free
    components touching the grid border (`sim.cavity._exterior`)."""
    free = ~ndimage.binary_dilation(occ, iterations=1)
    lab, _ = ndimage.label(free)
    border = np.unique(np.concatenate([lab[[0, -1]].ravel(), lab[:, [0, -1]].ravel(),
                                       lab[:, :, [0, -1]].ravel()]))
    return np.isin(lab, border[border > 0]), free


def fused(M: Model, leaf_g, L: dict, fr: dict) -> dict | None:
    """Two panel groups side by side on one joint: split the leaf's parts (or, for a
    single dominant part, its mesh's connected components) along u (and v for a drawer)
    where the two groups barely overlap. Returns the best split or None."""
    # side by side only: a stacked (v) split of a drawer front can read its frame rails
    # as two drawers, and stacked fused fronts are usually one connected mesh this split
    # cannot see anyway
    axes = [("u", fr["u"])]
    items = []                                     # (label, geoms, points)
    by_part: dict = {}
    for g in leaf_g:
        by_part.setdefault(M.gpart[g] if M.gpart[g] is not None else f"g{g}", []).append(g)
    for k, gs in by_part.items():
        items.append((str(k), gs, np.vstack([L[g] for g in gs])))
    LP = np.vstack([x[2] for x in items])
    best = None
    for name, ax in axes:
        x = LP @ ax
        W = _span(x)
        if W <= 0:
            continue
        x0 = float(np.percentile(x, 0.5))
        its = items
        big = [it for it in items if _span(it[2] @ ax) > 0.7 * W]
        comp_mode = False
        if big:
            # one part spans the width: try its mesh components
            comps = _components(M, big[0][1])
            if len(comps) >= 2:
                its = [it for it in items if it is not big[0]] + comps
                comp_mode = True
        iv = [(it, float(np.percentile(it[2] @ ax, 1)), float(np.percentile(it[2] @ ax, 99)))
              for it in its]
        for cut in np.linspace(x0 + 0.3 * W, x0 + 0.7 * W, 21):
            left = [t for t in iv if 0.5 * (t[1] + t[2]) < cut]
            right = [t for t in iv if 0.5 * (t[1] + t[2]) >= cut]
            if not left or not right:
                continue
            l_hi = max(t[2] for t in left)
            r_lo = min(t[1] for t in right)
            wl = (l_hi - x0) / W
            wr = (x0 + W - r_lo) / W
            ov = (l_hi - r_lo) / W
            al = sum(len(t[0][2]) for t in left)
            ar = sum(len(t[0][2]) for t in right)
            fa = min(al, ar) / (al + ar)
            if (wl >= TH["fused_min_side"] and wr >= TH["fused_min_side"]
                    and ov <= TH["fused_max_overlap"] and fa >= TH["fused_min_area"]
                    and _two_fronts(M, LP, [t[0][2] for t in left], [t[0][2] for t in right],
                                    fr, name)):
                # the seam: the middle of the gap (or overlap) between the two groups,
                # so a handle near the seam stays wholly on its own leaf
                seam = 0.5 * (l_hi + r_lo)
                cand = {"axis": name, "cut_frac": round((seam - x0) / W, 3),
                        "cut_abs": float(seam), "grid_cut_frac": round((cut - x0) / W, 3),
                        "overlap": round(ov, 3), "area_split": round(fa, 3),
                        "left": [t[0][0] for t in left], "right": [t[0][0] for t in right],
                        "components": comp_mode}
                if best is None or abs(cand["grid_cut_frac"] - 0.5) < abs(best["grid_cut_frac"] - 0.5):
                    best = cand
    return best


def _two_fronts(M: Model, LP, left, right, fr: dict, axis: str) -> bool:
    """Both groups are a PANEL on the leaf's front surface (per footprint cell, the
    frontmost leaf points along n, within 3 voxels): each is frontmost over
    >= fused_front_area of the footprint and spans >= fused_front_span of it across the
    split axis. Two doors side by side do; a drawer front vs its box, a pull-out rack's
    front vs its shelves, a door's stile vs the rest of it do not."""
    n = fr["n"]
    o = fr["v"] if axis == "u" else fr["u"]
    x = fr[axis]
    tf = 3 * M.pitch
    p = M.pitch
    lo = np.array([(LP @ x).min(), (LP @ o).min()]) - p
    shape = tuple(np.ceil((np.array([(LP @ x).max(), (LP @ o).max()]) + p - lo) / p)
                  .astype(int) + 1)

    def cells(P):
        idx = np.floor((np.c_[P @ x, P @ o] - lo) / p).astype(int)
        idx = np.clip(idx, 0, np.array(shape) - 1)
        return np.ravel_multi_index(tuple(idx.T), shape)
    top = np.full(int(np.prod(shape)), -np.inf)
    np.maximum.at(top, cells(LP), LP @ n)
    total = float(np.isfinite(top).sum())
    span = _span(LP @ o)
    if total <= 0 or span <= 0:
        return False
    for grp in (left, right):
        G = np.vstack(grp)
        c = cells(G)
        fm = (G @ n) >= top[c] - tf
        if fm.sum() < 10:
            return False
        if float(len(np.unique(c[fm]))) < TH["fused_front_area"] * total:
            return False
        if _span(G[fm] @ o) < TH["fused_front_span"] * span:
            return False
    return True


def _components(M: Model, geoms) -> list:
    """Connected components of one part's visual mesh(es), as (label, [g], points)."""
    out = []
    for g in geoms:
        if not M.gname[g].endswith("_vis"):
            continue
        V, F = M.mesh_vf(g)
        if len(F) == 0:
            continue
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        e = np.r_[F[:, [0, 1]], F[:, [1, 2]]]
        A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
        nc, lab = connected_components(A, directed=False)
        if nc < 2:
            continue
        W = V @ M.d.geom_xmat[g].reshape(3, 3).T + M.d.geom_xpos[g]
        T = W[F]
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        flab = lab[F[:, 0]]
        rng = np.random.default_rng(0)
        sp = M.pitch / 2.5
        for c in range(nc):
            idx = lab == c
            fi = np.flatnonzero(flab == c)
            if idx.sum() < 8 or not len(fi) or area[fi].sum() <= 0:
                continue
            # surface samples, as the parts get (vertices alone under-weight big flat faces)
            k = int(min(20000, max(50, area[fi].sum() / sp ** 2)))
            pick = rng.choice(fi, k, p=area[fi] / area[fi].sum())
            r = rng.random((k, 2))
            r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
            S = T[pick, 0] + r[:, :1] * (T[pick, 1] - T[pick, 0]) + r[:, 1:] * (T[pick, 2] - T[pick, 0])
            out.append((f"{M.gname[g]}#c{c}", [g], np.vstack([S, W[idx]])))
    return out


#: a leaf whose source part names say drawer/door (any language the sources use is
#: English here); names that say something else (a keyboard tray, a pistol slide, a
#: suppressor) are not closures however they move
CLOSURE_NAME = re.compile(r"drawer|door|flap|hatch|gate|shutter|compartment|cupboard|locker|bin\b",
                          re.I)


GENERIC_NAME = re.compile(r"^(leaf|part|link|body|mesh|geom|obj(ect)?|base)[_\-\s]*\d*$", re.I)


def is_closure(r: dict) -> bool:
    """A drawer or door: a horizontal slide or an edge-hinged panel (`joint_frame`) at the
    carcass front that travels like one, and named like one when the source names its
    parts. Buttons, dials, switches, swivels, trays and gun slides are not."""
    # generic names ("leaf", "leaf_2": Objaverse art) say nothing either way
    names = [n for n in r.get("leaf_names") or [] if not GENERIC_NAME.match(n)]
    if names and not any(CLOSURE_NAME.search(n) for n in names):
        return False
    k = r.get("kind")
    if k not in ("drawer", "door", "flap") or r.get("front_gap") is None:
        return False
    if r["front_gap"] > TH["front_gap_max"]:
        return False
    if r.get("behind_frac", 1.0) < TH["behind_min"]:
        return False
    if k == "drawer":
        # travel vs depth AND vs the object: a wall switch's plate is thin, so a 1 cm
        # push is a large share of its depth
        return (r["travel"] >= TH["drawer_min_travel"]
                and r.get("travel_diag", 1.0) >= TH["drawer_min_travel_diag"])
    return r["travel"] >= TH["door_min_travel_rad"]


def classify(r: dict) -> str:
    """One class per joint row (module doc). Order: n/a, fused, handle_only (b), then a
    drawer that is a front panel only: panel_no_box (c) when its box (or anything) stays
    behind it, else front_only (a); then no_interior (a); else ok."""
    if "error" in r or not is_closure(r):
        return "n/a"
    if r.get("fused"):
        return "fused"
    hr = r.get("handle_ratio")
    if (r["depth_ratio"] <= TH["handle_depth_max"] and r["coverage"] >= TH["handle_cov_min"]
            and hr is not None and hr <= TH["handle_ratio_max"]
            and r.get("leaf_area_frac", 1) <= TH["handle_area_max"]):
        return "handle_only"
    intr = r.get("interior_frac")
    if r["kind"] == "drawer" and r["depth_ratio"] <= TH["front_depth_max"]:
        box = (r.get("slot_depth", 0) >= TH["slot_depth_min"]
               and r.get("slot_cover", 0) >= TH["slot_cover_min"])
        # the box, or any other carcass, stays right behind the front
        if box or r.get("behind_depth", 1.0) < TH["behind_depth_min"]:
            return "panel_no_box"
        return "front_only"
    if intr is not None and intr < TH["interior_min"]:
        # a door whose cabinet leaks (louvers, glass-less panes, open back) shuts in
        # nothing measurable: free depth behind it says whether there is a cabinet; a
        # drawer box is hollow on its own
        if r["kind"] in ("door", "flap") and r.get("behind_depth", 0) >= TH["behind_depth_min"]:
            return "ok"
        if r["kind"] == "drawer" and (r.get("leaf_hollow") or 0) >= TH["interior_min"]:
            return "ok"
        return "no_interior"
    return "ok"


def measure(model_dir: Path, joints=None, cavity: bool = True) -> list[dict]:
    M = Model(model_dir)
    out = []
    for j in joints or M.joints:
        try:
            r = measure_joint(M, j, cavity=cavity)
        except Exception as e:                                      # noqa: BLE001
            r = {"joint": j, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        r["class"] = classify(r)
        out.append(r)
    return out
