"""Collider repair instead of `exclude`: GSD and the leaf carve.

On the objects that open only with `exclude`, the GSD fallback alone opens 4.6 %; with the
carve 48 % at a 0.95 cover rule, 66 % at 0.85, 69 % with the carcass re-hull below.

* :func:`gsd_hulls`: greedy split decomposition, the fallback when CoACD times out. Split
  the worst piece by the axis plane (3 axes x 7 quantiles) that minimises the halves'
  summed hull volume, until no hull holds an empty sample deeper than 2 eps (empty =
  farther than eps from the surface and outside every closed component). A hull can
  therefore not fill a cavity thicker than ~eps. Deterministic, no wall-clock budget.
  It replaces `m.convex_hull`, which fills the cavity and holds the leaf shut.
* :func:`gsd_carcass`: before the carve, re-hull with GSD every carcass part the leaf
  runs into, or that fills a G4 cavity. CoACD hulls bridge the gap a drawer or door
  moves through. GSD hulls stay on the surface, leaving the carve less to cut.
* :func:`carve`: clip every leaf hull that touches a carcass hull anywhere on a dense q
  grid against the swept, grown carcass hulls, in the leaf frame. Kept only if the leaf's
  visual surface stays covered (`MIN_LEAF_COVER`) by a leaf collider at rest; slivers
  under G7's thickness floor are dropped. The closed pose is never moved: it is the
  asset's own articulation.
* :func:`carve_carcass`: when the leaf carve is refused, the carcass gives way instead:
  its hulls are clipped clear of the leaf's swept hulls (its visual cover may drop
  `CARCASS_MAX_LOSS`), then the leaf is carved for what is left. Only when the leaf's
  own mesh pierces no carcass wall (:func:`visual_pierce`) and S1 does not read the
  joint as inward: then the conflict is a fat hull, not a wall the door should stop at.

G4's cavity reading (`Joint`, `_cavity`) is `simsure.sim.cavity`.
"""
from __future__ import annotations

import heapq
import re
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

from simsure.core import thresholds as T

try:
    import igl
except Exception:                                   # noqa: BLE001 (optional, see Part)
    igl = None

#: clearance carved off the leaf (m)
CARVE_DELTA = 0.0015
#: a carve is kept only if this share of the leaf's visual surface stays within the
#: static band of a leaf collider. Visual surface, not hull volume: a hull spanning an
#: empty gap loses volume without losing any leaf. 0.85 accepts up to 15 % of a door
#: losing its collider, and opens clearly more objects than 0.95 (module doc).
MIN_LEAF_COVER = 0.85
#: re-hull the carcass parts the leaf runs into (or that fill a G4 cavity) with GSD
#: before carving (opens 66 -> 69 % of the exclude-dependent objects).
CARCASS_GSD = True
#: halve a leaf hull before clipping when one clip would cost it > SPLIT_LOSS of its volume.
#: It opens more slides (44 -> 57 %) than hinges (78 -> 82 %) and costs ~60 % more convert
#: time, so it runs on slide joints only: "slide" | True (all) | False.
SPLIT_LEAF = "slide"
SPLIT_LOSS = 0.02
SPLIT_DEPTH = 3
#: exact plane trims tried per cut, on the faces that keep the most sampled volume
CLIP_TOP_K = 4
#: when the leaf carve is refused, carve the carcass clear of the leaf's sweep first
#: (keeping the carcass's visual cover within CARCASS_MAX_LOSS), then the leaf again
CARCASS_YIELD = True
CARCASS_MAX_LOSS = 0.02
#: ... and not through a wall: refused when more than YIELD_MAX_PIERCE of the leaf's
#: visual surface pierces the carcass's mesh (`visual_pierce`) AND more than
#: YIELD_MAX_SINK sinks > 2 mm into it (`visual_passthrough`); nor when S1 reads inward
YIELD_MAX_PIERCE = 0.01
YIELD_MAX_SINK = 0.01
GSD_MAX_HULLS = 128
#: bump when GSD's output changes, so the shared hull store does not serve stale hulls
GSD_VERSION = 2
#: carcass parts smaller than this (bbox diagonal, m) keep their CoACD hulls
GSD_MIN_PART_DIAG = 0.05
from simsure.sim.cavity import Joint, _cavity, _hull, _inside


def band(diag: float) -> float:
    """Fidelity band: a visual point this close to a collider counts as covered."""
    return max(0.003, 0.005 * diag)


# ----------------------------------------------------------------------------- GSD
class Part:
    def __init__(self, mesh: trimesh.Trimesh, eps: float, seed=0, void=()):
        #: convex point sets (hull equations) the leaf sweeps through: never material
        #: unless on this part's own surface, so a closed shell around a drawer or a
        #: rifle bolt keeps its walls and loses the inside the leaf moves in
        self.void = [ConvexHull(V).equations for V in void]
        mm = mesh.copy()
        mm.merge_vertices()
        self.eps = eps
        n = int(np.clip(mm.area / (0.7 * eps) ** 2, 20000, 400000))   # finer than eps
        S = np.asarray(trimesh.sample.sample_surface(mm, n, seed=seed)[0])
        self.S = np.vstack([S, np.asarray(mm.vertices)])
        self.kd = cKDTree(self.S)
        # Closed components are solid material. By face adjacency, NOT `mm.split`: split
        # hands back a box with its open top filled, so an open box read as solid.
        closed = []
        lab = trimesh.graph.connected_component_labels(mm.face_adjacency, node_count=len(mm.faces))
        for k in np.unique(lab):
            F = mm.faces[lab == k]
            e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
            _, cnt = np.unique(e, axis=0, return_counts=True)
            if len(cnt) and (cnt == 2).mean() >= 0.999:
                closed.append(F)
        self.solid = (np.asarray(mm.vertices, float), np.vstack(closed).astype(np.int64)) \
            if closed and igl is not None else None
        self.rng = np.random.default_rng(seed)

    def is_material(self, P):
        m = self.kd.query(P)[0] <= self.eps
        rest = ~m
        for eq in self.void:
            rest &= (P @ eq[:, :3].T + eq[:, 3]).max(1) > 0
        if self.solid is not None and rest.any():
            m[rest] = np.abs(igl.fast_winding_number(*self.solid, P[rest])) > 0.5
        return m


def _empty_depth(part: Part, P, n=600) -> float:
    """Deepest EMPTY sample of P's hull, as distance to the part surface."""
    h = _hull(P)
    if h is None or h.volume <= 0:
        return 0.0
    lo, hi, eq, got = P.min(0), P.max(0), h.equations, []
    for _ in range(20):
        Q = part.rng.uniform(lo, hi, size=(n * 3, 3))
        got.append(Q[(Q @ eq[:, :3].T + eq[:, 3]).max(1) <= 0])
        if sum(map(len, got)) >= n:
            break
    Q = np.vstack(got)[:n]
    emp = ~part.is_material(Q) if len(Q) else np.zeros(0, bool)
    return float(part.kd.query(Q[emp])[0].max()) if emp.any() else 0.0


def _best_cut(P):
    best = None
    for ax in range(3):
        x = P[:, ax]
        if np.ptp(x) <= 1e-9:
            continue
        for q in np.linspace(0.15, 0.85, 7):
            c = np.quantile(x, q)
            L, R = P[x <= c], P[x > c]
            if len(L) < 8 or len(R) < 8:
                continue
            s = sum((h.volume if (h := _hull(X)) is not None else 0.0) for X in (L, R))
            if best is None or s < best[0]:
                best = (s, L, R)
    return best


def _decompose(part: Part, max_hulls: int) -> list[np.ndarray]:
    tight = 2 * part.eps
    heap, done, k = [(-_empty_depth(part, part.S), 0, part.S)], [], 1
    while heap and len(heap) + len(done) < max_hulls:
        ne, _, P = heapq.heappop(heap)
        cut = None if (-ne <= tight or np.ptp(P, axis=0).max() <= tight) else _best_cut(P)
        if cut is None:
            done.append(P)
            continue
        for Q in cut[1:]:
            heapq.heappush(heap, (-_empty_depth(part, Q), k, Q))
            k += 1
    return done + [h[2] for h in heap]


#: `prim_release` arm: boxes per connected component.
#: A part with more components than this keeps CoACD (returns None).
PRIM_MAX_BOXES = 64
#: box sides never thinner than this (m); the caller raises it with the object's size so
#: no box is a G7 wafer (0.2 % of the object's diagonal)
PRIM_MIN_SIDE = 0.003
#: use the oriented box when it is this much smaller than the axis-aligned one
PRIM_OBB_GAIN = 0.8
#: a component whose filled voxels cover at least this share of its box is one box;
#: below it (a hollow carcass, an L bracket) it is split into panel boxes
PRIM_SOLID_FILL = 0.6
#: voxel cells along a component's longest side, for the panel split
PRIM_VOX = 32
#: more panel boxes than this for one component: the part keeps CoACD
PRIM_MAX_PANELS = 24
#: min box side as a share of the object's diagonal: 1.5x G7's wafer floor (0.2 %)
PRIM_MIN_SIDE_REL = 0.003
#: every box of a moving part shrinks by this per side (m): clearance at rest against
#: the carcass
PRIM_LEAF_INSET = 0.001


def _greedy_boxes(occ: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cover a boolean voxel grid with axis-aligned boxes, greedily: from the first free
    cell grow along x, then y (whole rows), then z (whole slabs). [(i0, i1)] inclusive."""
    free = occ.copy()
    out = []
    while True:
        idx = np.argwhere(free)
        if not len(idx):
            return out
        x0, y0, z0 = idx[0]
        x1 = x0
        while x1 + 1 < occ.shape[0] and free[x1 + 1, y0, z0]:
            x1 += 1
        y1 = y0
        while y1 + 1 < occ.shape[1] and free[x0:x1 + 1, y1 + 1, z0].all():
            y1 += 1
        z1 = z0
        while z1 + 1 < occ.shape[2] and free[x0:x1 + 1, y0:y1 + 1, z1 + 1].all():
            z1 += 1
        free[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1] = False
        out.append((np.array([x0, y0, z0]), np.array([x1, y1, z1])))


def _panel_boxes(P: np.ndarray, lo: np.ndarray, ext: np.ndarray, min_side: float):
    """[(lo, hi)] panel boxes for one component's points P, or None when it is solid
    (one box will do) or splits into more than PRIM_MAX_PANELS boxes ("too many")."""
    pitch = max(float(ext.max()) / PRIM_VOX, min_side)
    shape = np.maximum(np.ceil(ext / pitch).astype(int), 1)
    ijk = np.clip(((P - lo) / pitch).astype(int), 0, shape - 1)
    occ = np.zeros(shape, bool)
    occ[tuple(ijk.T)] = True
    filled = ndimage.binary_fill_holes(occ)
    if filled.mean() >= PRIM_SOLID_FILL:
        return None
    boxes = _greedy_boxes(filled)
    if len(boxes) > PRIM_MAX_PANELS:
        return "too many"
    out = []
    for i0, i1 in boxes:
        blo, bhi = lo + i0 * pitch, lo + (i1 + 1) * pitch
        # tighten to the surface points inside the cell box: a 1-voxel panel is as thick
        # as the mesh, not as the voxel
        m = np.all((P >= blo - 1e-9) & (P <= bhi + 1e-9), axis=1)
        if m.any():
            blo, bhi = np.maximum(blo, P[m].min(0)), np.minimum(bhi, P[m].max(0))
        out.append((blo, bhi))
    return out


def _box(lo, hi, min_side, inset, T4=None):
    c = (lo + hi) / 2
    ext = np.maximum(hi - lo - 2 * inset, min_side)
    if T4 is None:
        T4 = np.eye(4)
        T4[:3, 3] = c
    return trimesh.creation.box(extents=ext, transform=T4)


def prim_boxes(mesh: trimesh.Trimesh, max_boxes: int = PRIM_MAX_BOXES,
               min_side: float = PRIM_MIN_SIDE, inset: float = 0.0) -> list | None:
    """Box colliders for one part (`prim_release`), for leaves that jam on the CoACD
    hulls.

    Per connected component (face adjacency): one box (axis-aligned in the part frame,
    oriented when the OBB is clearly tighter) when the component is solid; a hollow one
    (a carcass, a frame) is voxelized and covered by panel boxes, each tightened to the
    surface, so the cavity a door or drawer moves into stays empty. `inset` shrinks every
    box (moving parts: clearance against the carcass). None (the caller keeps CoACD)
    when the part has more than `max_boxes` components or a component needs more than
    PRIM_MAX_PANELS panels."""
    mm = mesh.copy()
    mm.merge_vertices()
    if not len(mm.faces):
        return None
    lab = trimesh.graph.connected_component_labels(mm.face_adjacency,
                                                   node_count=len(mm.faces))
    comps = np.unique(lab)
    if len(comps) > max_boxes:
        return None
    out = []
    for k in comps:
        sub = trimesh.Trimesh(mm.vertices, mm.faces[lab == k], process=False)
        sub.remove_unreferenced_vertices()
        V = np.asarray(sub.vertices)
        if len(V) < 3:
            continue
        lo, hi = V.min(0), V.max(0)
        ext = hi - lo
        if ext.max() > 4 * min_side and sub.area > 0:
            n = int(np.clip(sub.area / (ext.max() / PRIM_VOX) ** 2 * 8, 500, 40000))
            P = np.vstack([V, trimesh.sample.sample_surface(sub, n, seed=0)[0]])
            panels = _panel_boxes(P, lo, ext, min_side)
            if panels == "too many":
                return None
            if panels is not None:
                out += [_box(a, b, min_side, inset) for a, b in panels]
                continue
        T4 = None
        if len(V) >= 4:
            try:
                to, ext_o = trimesh.bounds.oriented_bounds(V)
                if np.prod(np.maximum(ext_o, min_side)) < \
                        PRIM_OBB_GAIN * np.prod(np.maximum(ext, min_side)):
                    T4 = np.linalg.inv(to)
                    out.append(_box(-ext_o / 2, ext_o / 2, min_side, inset, T4))
                    continue
            except Exception:                           # noqa: BLE001 (flat/degenerate set)
                pass
        out.append(_box(lo, hi, min_side, inset, T4))
    if len(out) > max_boxes:
        return None
    return out or None


def clean_hull(V) -> trimesh.Trimesh | None:
    """Convex hull of V without near-duplicate vertices or zero-area faces: G7 fails a
    hull with a vertex used only by sub-1e-12 m^2 faces, which plane clips leave behind."""
    V = np.unique(np.round(np.asarray(V, float), 6), axis=0)
    h = _hull(V)
    if h is None:
        return None
    h = trimesh.Trimesh(V, h.simplices, process=True).convex_hull
    h.update_faces(h.area_faces >= 1e-12)
    h.remove_unreferenced_vertices()
    return h if len(h.faces) >= 4 else None


def _hull_mesh(P, t_min, max_verts=100):
    """Hull of P, every principal extent at least t_min, at most `max_verts` vertices
    (G5). Subsampled before thickening: thickening first lets the subsample drop one face of
    the slab and leave a sub-mm wafer (G7)."""
    h = _hull(P)
    V = P[h.vertices] if h is not None else P
    k = max_verts // 2
    if len(V) > k:                                   # farthest-point subsample
        idx = [int(np.argmax(np.linalg.norm(V - V.mean(0), axis=1)))]
        d = np.linalg.norm(V - V[idx[0]], axis=1)
        while len(idx) < k:
            idx.append(int(np.argmax(d)))
            d = np.minimum(d, np.linalg.norm(V - V[idx[-1]], axis=1))
        V = V[idx]
    c = V.mean(0)
    for ax in np.linalg.svd(V - c, full_matrices=False)[2]:
        t = np.ptp((V - c) @ ax)
        if t < t_min:
            V = np.vstack([V + ax * (t_min - t) / 2, V - ax * (t_min - t) / 2])
    return clean_hull(V)


def gsd_hulls(mesh: trimesh.Trimesh, max_hulls=GSD_MAX_HULLS, void=()) -> list[trimesh.Trimesh]:
    """Cavity-keeping convex decomposition of one part (the CoACD-timeout fallback);
    `void` = convex point sets that are never material (see `Part`).

    Behind `meshprep.cached`: a timed-out part reaches this on every arm and every DOF
    trial, and at ~20 s a part that makes a run several times slower per object."""
    import hashlib
    from simsure.refine import meshprep

    def compute(m):
        diag = float(np.linalg.norm(m.extents))
        eps = float(np.clip(0.003 * diag, 0.0015, 0.004))
        t_min = max(0.002, 0.002 * diag)
        hs = [_hull_mesh(P, t_min) for P in _decompose(Part(m, eps, void=void), max_hulls)]
        return [h for h in hs if h is not None]
    vh = hashlib.sha1(b"".join(np.round(np.asarray(V, float), 5).tobytes() for V in void)).hexdigest()
    return meshprep.cached(mesh, {"gsd": GSD_VERSION, "max_hulls": max_hulls, "void": vh}, compute)


def leaf_cover(J: Joint) -> float | None:
    """Share of the leaf's visual surface within `band` of a LEAF collider (closed pose)."""
    J.pose(J.lo)
    S = J.visual(leaf=True)
    if not len(S) or not J.leaf_g:
        return None
    b = band(J.diag())
    return float((_inside(S, [J.world(g) for g in J.leaf_g], b) <= b).mean())


# ----------------------------------------------------------------------------- carcass GSD
def _parts(names) -> set[int]:
    return {int(m.group(1)) for n in names if (m := re.match(r"p(\d+)_c\d+$", n))}


def _leaf_sweep(J: Joint, body: int, n=9) -> list[np.ndarray]:
    """The space the leaf's visual hulls sweep over its travel, in `body`'s frame, as
    convex point sets (each = one leaf mesh's hull at two consecutive poses)."""
    hv = [(np.asarray(t.convex_hull.vertices), b) for t, b in J.vis if b in J.leaf_b]
    poses = []
    for q in np.linspace(J.lo, J.hi, n):
        J.pose(q)
        R, t = J.d.xmat[body].reshape(3, 3), J.d.xpos[body]
        poses.append([((V @ J.d.xmat[b].reshape(3, 3).T + J.d.xpos[b]) - t) @ R for V, b in hv])
    return [np.vstack([a[i], c[i]]) for a, c in zip(poses, poses[1:]) for i in range(len(hv))]


def gsd_carcass(asset: Path, joints=("j_target",), max_hulls=GSD_MAX_HULLS) -> dict:
    """Re-decompose with GSD every carcass part whose colliders a leaf runs into over
    its travel, or that fill the cavity its joint exposes (G4). CoACD hulls bridge the
    channel a drawer or a rifle bolt slides in; GSD hulls stay within ~eps of the surface,
    so only real interference is left for the carve. Each part is re-hulled ONCE, its
    void the union of the sweeps of every leaf in ``joints`` that hits it. In place."""
    asset = Path(asset)
    hits: dict[int, list] = {}                     # part -> the Joints that hit it
    cav_lost = {}
    for jn in joints:
        J = Joint(asset, jn)
        hit = {J.name(cg) for q in J.grid() for _, cg, _ in J.overlaps(q)}
        cav, centres = _cavity(J)
        cav_lost[jn] = bool(cav.get("lost"))
        if cav.get("lost"):
            J.pose(J.lo)
            hit |= {J.name(g) for g in J.carc_g if (_inside(centres, [J.world(g)]) <= 0).any()}
        for k in _parts(hit):
            hits.setdefault(k, []).append(J)
    xml = asset / "model.xml"
    txt = xml.read_text()
    done = []
    for k in sorted(hits):
        J = hits[k][0]
        vis = asset / "meshes" / f"p{k}_vis.obj"
        lines = list(re.finditer(rf'^(\s*)<geom name="p{k}_c\d+"([^\n]*)/>\n', txt, re.M))
        if not vis.exists() or not lines:
            continue
        mesh = trimesh.load(vis, force="mesh", process=False)
        if np.linalg.norm(mesh.extents) < GSD_MIN_PART_DIAG:
            # GSD resolves ~1.5 mm; a 3 x 7 x 20 mm button well came back as one hull that
            # filled it. CoACD resolves small parts fine.
            done.append({"part": k, "skipped": "part smaller than GSD resolves"})
            continue
        body = next(int(J.m.geom_bodyid[g]) for g in J.carc_g
                    if re.fullmatch(rf"p{k}_c\d+", J.name(g)))
        hulls = gsd_hulls(mesh, max_hulls=max_hulls,
                          void=[V for Jl in hits[k] for V in _leaf_sweep(Jl, body)])
        if not hulls:
            continue
        vols = np.array([max(abs(h.volume), 1e-12) for h in hulls])
        # The re-hull must not add collider volume. A closed shell around a cavity reads
        # as solid to GSD's winding test, and many CoACD hulls can become one block that
        # jams the drawer.
        old = sum(ConvexHull(J.verts(g)).volume for g in J.carc_g
                  if re.fullmatch(rf"p{k}_c\d+", J.name(g)))
        if vols.sum() > 1.02 * old:
            done.append({"part": k, "skipped": "GSD hulls hold more volume than CoACD's",
                         "gsd_vol": round(float(vols.sum()), 6), "coacd_vol": round(float(old), 6)})
            continue
        mass = sum(float(x.group(1)) for ln in lines
                   if (x := re.search(r'mass="([^"]+)"', ln.group(2))))
        attrs = re.sub(r'\s(name|mesh|mass)="[^"]*"', "", lines[0].group(2))
        new, assets = [], []
        for i, h in enumerate(hulls):
            n = f"p{k}_gsd{i}"
            h.export(asset / "meshes" / f"{n}.obj")
            assets.append(f'    <mesh name="{n}" file="{n}.obj"/>\n')
            ma = f' mass="{mass * vols[i] / vols.sum():.6g}"' if mass else ""
            new.append(f'{lines[0].group(1)}<geom name="{n}" mesh="{n}"{attrs}{ma}/>\n')
        for ln in lines[1:]:
            txt = txt.replace(ln.group(0), "", 1)
        txt = txt.replace(lines[0].group(0), "".join(new), 1)
        txt = txt.replace("</asset>", "".join(assets) + "</asset>", 1)
        done.append({"part": k, "hulls_before": len(lines), "hulls_after": len(hulls)})
    xml.write_text(txt)
    return {"parts": done, "cavity_lost_before": cav_lost if len(joints) > 1
            else cav_lost[joints[0]]}


# ----------------------------------------------------------------------------- carve
def _clip(J: Joint, lg: int, cgs, qs, world_c, delta, split=False) -> list:
    """The leaf hull `lg` minus every swept carcass hull in `cgs`, as convex hulls.

    Each cut is ONE plane (the cutter face that keeps the most), so a single hull loses
    a whole strip where a notch would do. With `split`, a hull that would lose more than
    `SPLIT_LOSS` of its volume is halved along its longest axis and each half clipped on
    its own, to `SPLIT_DEPTH` levels (<= 8 pieces): only the pieces that meet the
    carcass are cut."""
    frames = []
    for q in qs:
        J.pose(q)
        frames.append((J.d.geom_xmat[lg].reshape(3, 3).copy(), J.d.geom_xpos[lg].copy()))
    cuts = []
    for cg in cgs:
        loc = [(world_c[cg] - t) @ Rm for Rm, t in frames]
        cuts += [np.vstack([loc[i], loc[i + 1]]) for i in range(len(qs) - 1)]
    return _clip_cuts(J.verts(lg), cuts, split, delta)


def _interior_samples(R, n=1500, seed=0):
    """Uniform points inside the convex manifold R (rejection in its box), or None."""
    V = np.asarray(R.to_mesh().vert_properties)[:, :3]
    h = _hull(V)
    if h is None:
        return None
    lo, hi = V.min(0), V.max(0)
    Q = np.random.default_rng(seed).uniform(lo, hi, size=(4 * n, 3))
    Q = Q[(Q @ h.equations[:, :3].T + h.equations[:, 3]).max(1) <= 0]
    return Q if len(Q) >= 50 else None


def _clip_cuts(V, cuts, split=False, delta=0.0) -> list:
    """The hull of V (geom frame) minus each convex cutter in `cuts` (same frame), each
    grown by `delta`; see :func:`_clip` for the one-plane cut and the split."""
    import manifold3d as m3
    LO = np.array([c.min(0) for c in cuts]).reshape(-1, 3) - delta
    HI = np.array([c.max(0) for c in cuts]).reshape(-1, 3) + delta
    EQ: dict[int, np.ndarray | None] = {}

    def planes(i):
        """The cutter's face planes pushed out by `delta`: its clearance (planes, not
        the hull of shifted copies of the points, whose many faces dominated the carve)."""
        if i not in EQ:
            h = _hull(cuts[i])
            EQ[i] = None if h is None else h.equations - np.r_[0, 0, 0, delta]
        return EQ[i]

    def clip(R):
        # A piece only shrinks, so the cutters whose box misses its box now miss it for
        # good: one vectorised filter, not a Python test per cutter.
        b = np.asarray(R.bounding_box())
        live = np.flatnonzero(np.all(LO <= b[3:], axis=1) & np.all(HI >= b[:3], axis=1))
        for i in live:
            if R.is_empty():
                break
            eqs = planes(i)
            if eqs is None:
                continue
            Rv = np.asarray(R.to_mesh().vert_properties)[:, :3]
            # a cutter face with the whole piece outside it: no overlap (exact)
            if ((Rv @ eqs[:, :3].T + eqs[:, 3]) >= -1e-9).all(0).any():
                continue
            # a piece face with the whole grown cutter outside it: no overlap (exact)
            hR = _hull(Rv)
            if hR is not None and ((cuts[i] @ hR.equations[:, :3].T + hR.equations[:, 3])
                                   >= delta).all(0).any():
                continue
            # neither face set separates them (an edge pair may): the exact boolean, on
            # the ungrown cutter (overlap only within `delta` of it is left uncut)
            if (R ^ m3.Manifold.hull_points(cuts[i])).volume() < 1e-12:
                continue
            # keep the side of the cutter face that leaves the most of the piece: faces
            # ranked on points sampled in the piece, exact trims on the best CLIP_TOP_K
            P = _interior_samples(R, n=400)
            top = eqs
            if P is not None:
                keep = ((P @ eqs[:, :3].T + eqs[:, 3]) >= 0).sum(0)
                top = eqs[np.argsort(-keep, kind="stable")[:CLIP_TOP_K]]
            R = max((R.trim_by_plane(eq[:3].tolist(), float(-eq[3])) for eq in top),
                    key=lambda k: k.volume())
        return R

    out = []

    def rec(R, depth):
        kept = clip(R)
        if split and depth < SPLIT_DEPTH and 1 - kept.volume() / max(R.volume(), 1e-15) > SPLIT_LOSS:
            V = np.asarray(R.to_mesh().vert_properties)[:, :3]
            c = V.mean(0)
            axes = np.linalg.svd(V - c, full_matrices=False)[2]
            ax = axes[int(np.argmax([np.ptp((V - c) @ a) for a in axes]))]
            for s in (1.0, -1.0):
                half = R.trim_by_plane((s * ax).tolist(), float(s * ax @ c))
                if not half.is_empty():
                    rec(half, depth + 1)
        elif not kept.is_empty():
            out.append(kept)

    rec(m3.Manifold.hull_points(V), 0)
    hulls = [clean_hull(np.asarray(R.to_mesh().vert_properties)[:, :3]) for R in out]
    return [h for h in hulls if h is not None]


def _segment_crossings(O, D, M) -> tuple[np.ndarray, np.ndarray]:
    """Per segment O -> O + D against mesh M: (first t in [0, 1] where it ENTERS a face,
    against the face normal, else inf; last t where it EXITS one, else -inf).
    Moller-Trumbore on the faces of a voxel neighbourhood (no rtree / embree here)."""
    T, N = M.vertices[M.faces], M.face_normals
    h = max(float(np.linalg.norm(D, axis=1).max()), 0.02)  # cell >= the longest segment
    lo = np.minimum(O, O + D).min(0)
    key = lambda X: np.floor((X - lo) / h).astype(np.int64)
    tmin, tmax = key(T.min(1)), key(T.max(1))
    small = ((tmax - tmin) <= 3).all(1)
    cells: dict[tuple, list] = {}
    for f in np.flatnonzero(small):
        for i in range(tmin[f, 0], tmax[f, 0] + 1):
            for j in range(tmin[f, 1], tmax[f, 1] + 1):
                for k in range(tmin[f, 2], tmax[f, 2] + 1):
                    cells.setdefault((i, j, k), []).append(f)
    big = np.flatnonzero(~small).tolist()                  # tested by every segment
    sk = key(O)
    te, tx = np.full(len(O), np.inf), np.full(len(O), -np.inf)
    order = np.lexsort(sk.T)
    brk = np.flatnonzero(np.any(np.diff(sk[order], axis=0) != 0, axis=1)) + 1
    for grp in np.split(order, brk):
        c = sk[grp[0]]
        fs = set(big)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    fs.update(cells.get((c[0] + di, c[1] + dj, c[2] + dk), ()))
        if not fs:
            continue
        fs = np.fromiter(fs, np.int64)
        # bounded blocks of (segments x faces): one dense block of a large carcass's
        # many big faces against a crowded cell can reach tens of GB
        nf = max(1, min(len(fs), _CROSS_PAIRS // max(1, min(len(grp), _CROSS_PAIRS))))
        ns = max(1, _CROSS_PAIRS // nf)
        for a in range(0, len(grp), ns):
            g = grp[a:a + ns]
            for b in range(0, len(fs), nf):
                e, x = _crossing_block(O[g], D[g], T, N, fs[b:b + nf])
                te[g] = np.minimum(te[g], e)
                tx[g] = np.maximum(tx[g], x)
    return te, tx


#: segment x face pairs per Moller-Trumbore block (~10 float64 arrays of 3 x this): ~0.5 GB
_CROSS_PAIRS = 2_000_000


def _crossing_block(O, D, T, N, fs) -> tuple[np.ndarray, np.ndarray]:
    """`_segment_crossings` for segments O, D against faces ``fs`` only."""
    o, d = O[:, None, :], D[:, None, :]
    v0, e1, e2 = T[fs, 0][None], (T[fs, 1] - T[fs, 0])[None], (T[fs, 2] - T[fs, 0])[None]
    p = np.cross(d, e2)
    det = np.einsum("abk,abk->ab", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - v0
    u = np.einsum("abk,abk->ab", s, p) * inv
    qv = np.cross(s, e1)
    v = np.einsum("abk,abk->ab", d, qv) * inv
    t = np.einsum("abk,abk->ab", e2, qv) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
    enter = np.einsum("abk,bk->ab", d, N[fs]) < 0
    return (np.where(hit & enter, t, np.inf).min(1),
            np.where(hit & ~enter, t, -np.inf).max(1))


def visual_pierce(J: Joint, n=600) -> float | None:
    """Share of the leaf's visual surface whose path over the travel PIERCES the
    carcass's mesh: enters a carcass face and later exits one, i.e. goes through a wall.
    Collider-independent. Not counted: a point that enters and stays (a pin or a stock
    sliding into a body whose mesh models no bore), and carcass faces that lie on the
    leaf at rest or inside its rest hull (a closed cabinet front behind a drawer front).
    E.g. a windmill's sails through its tower: 28 %; a gun's stock and trigger: 0 %."""
    from scipy.spatial import ConvexHull
    carc = [(t, b) for t, b in J.vis if b not in J.leaf_b]
    leaf = [(t, b) for t, b in J.vis if b in J.leaf_b]
    if not carc or not leaf:
        return None
    cap = max(0.002, band(J.diag()))
    J.pose(J.lo)
    C = trimesh.util.concatenate([trimesh.Trimesh(
        np.asarray(t.vertices) @ J.d.xmat[b].reshape(3, 3).T + J.d.xpos[b], t.faces, process=False)
        for t, b in carc])
    Lw = J.visual(leaf=True, n=20000)
    eq = ConvexHull(Lw).equations
    near = cKDTree(Lw).query(C.vertices)[0] <= cap
    inside = ((C.vertices @ eq[:, :3].T + eq[:, 3]) <= cap).all(1)
    keep = ~((near | inside)[C.faces].all(1))
    W = trimesh.Trimesh(C.vertices, C.faces[keep], process=False)
    S = [(np.asarray(trimesh.sample.sample_surface(t, n, seed=0)[0]), b) for t, b in leaf]
    P = []
    for q in J.grid():
        J.pose(q)
        P.append(np.vstack([X @ J.d.xmat[b].reshape(3, 3).T + J.d.xpos[b] for X, b in S]))
    P = np.array(P)
    ns, m = P.shape[0] - 1, P.shape[1]
    O, D = P[:-1].reshape(-1, 3), (P[1:] - P[:-1]).reshape(-1, 3)
    te, tx = np.full(len(O), np.inf), np.full(len(O), -np.inf)
    mv = np.linalg.norm(D, axis=1) > 1e-9
    if len(W.faces) and mv.any():
        te[mv], tx[mv] = _segment_crossings(O[mv], D[mv], W)
    seg = np.arange(ns)[:, None]                           # travel time = segment + t
    TE, TX = (seg + te.reshape(ns, m)).min(0), (seg + tx.reshape(ns, m)).max(0)
    return float((np.isfinite(TE) & (TX > TE)).mean())


def visual_passthrough(J: Joint, depth=0.002, n=4000) -> float | None:
    """How far the leaf's own MESH sinks into the carcass's mesh over the travel: the
    largest share of the leaf's visual surface more than `depth` inside the carcass
    visual at any grid q, minus that share at rest. Collider-independent. Alone it also
    reads a pin sliding into a body with no modelled bore; with :func:`visual_pierce` it
    tells a wall from a graze."""
    carc = [(t, b) for t, b in J.vis if b not in J.leaf_b]
    leaf = [(t, b) for t, b in J.vis if b in J.leaf_b]
    if not carc or not leaf or igl is None:
        return None
    S = [(np.asarray(trimesh.sample.sample_surface(t, n, seed=0)[0]), b) for t, b in leaf]
    # The carcass does not move: each part in the world frame once. Only points inside a
    # part's box are tested against it, and its surface tree is built on first use (a
    # winding call per part per pose took ~800 s on many-part objects).
    J.pose(J.lo)
    C = []
    for t, b in carc:
        V = np.asarray(t.vertices, float) @ J.d.xmat[b].reshape(3, 3).T + J.d.xpos[b]
        C.append([V, np.asarray(t.faces, np.int64), V.min(0) - depth, V.max(0) + depth, t, b, None])
    prof = []
    for q in J.grid():
        J.pose(q)
        P = np.vstack([X @ J.d.xmat[b].reshape(3, 3).T + J.d.xpos[b] for X, b in S])
        deep = np.zeros(len(P), bool)
        for c in C:
            V, F, lo, hi = c[:4]
            box = np.flatnonzero(np.all((P >= lo) & (P <= hi), axis=1))
            if not len(box):
                continue
            idx = box[np.abs(igl.fast_winding_number(V, F, P[box])) > 0.5]
            if len(idx):
                if c[6] is None:                # carcass bodies sit still: world = rest
                    Sv = np.asarray(trimesh.sample.sample_surface(c[4], 30000, seed=1)[0])
                    c[6] = cKDTree(Sv @ J.d.xmat[c[5]].reshape(3, 3).T + J.d.xpos[c[5]])
                deep[idx[c[6].query(P[idx])[0] > depth]] = True
        prof.append(float(deep.mean()))
    return max(prof) - prof[0]


def _s1_inward(J: Joint) -> bool | None:
    """S1's inward reading of the joint on the colliders as they are now (None: n/a)."""
    from simsure.verify.mujoco.static.contact import open_end, s1_inward
    jid = J.mj.mj_name2id(J.m, J.mj.mjtObj.mjOBJ_JOINT, J.joint)
    r = s1_inward(J.m, jid, open_end(J.m, jid))
    return None if "n/a" in r else bool(r["inward"])


def carcass_cover(J: Joint) -> float | None:
    """Share of the carcass's visual surface within `band` of a carcass collider."""
    J.pose(J.lo)
    S = J.visual(leaf=False)
    if not len(S) or not J.carc_g:
        return None
    b = band(J.diag())
    return float((_inside(S, [J.world(g) for g in J.carc_g], b) <= b).mean())


def carve_carcass(asset: Path, delta=CARVE_DELTA, max_loss=None, split=True,
                  joint="j_target", min_cover=MIN_LEAF_COVER, siblings=True) -> dict:
    """Clear the carcass hulls the leaf runs into of the leaf's swept hulls (the leaf is
    left whole). Kept if the carcass's visual cover drops by at most `max_loss` (default
    `CARCASS_MAX_LOSS`), and every other leaf it cut (a closed sibling on the
    multi-joint model; only with `siblings`) keeps `min_cover` of its own; the leaf carve
    then cuts whatever is left. In place."""
    max_loss = CARCASS_MAX_LOSS if max_loss is None else max_loss
    asset = Path(asset)
    J = Joint(asset, joint)
    qs = J.grid()
    off: dict[int, set] = {}
    for q in qs:
        for lg, cg, _ in J.overlaps(q):
            off.setdefault(cg, set()).add(lg)
    if not siblings:
        off = {cg: v for cg, v in off.items()
               if not _leaves_holding(J, {int(J.m.geom_bodyid[cg])})}
    if not off:
        return {"kept": False, "reason": "no leaf-carcass overlap"}
    c0 = carcass_cover(J)
    J.pose(0.0)
    frame = {cg: (J.d.geom_xmat[cg].reshape(3, 3).copy(), J.d.geom_xpos[cg].copy()) for cg in off}
    leaf_w = {}
    for q in qs:
        J.pose(q)
        for lg in set().union(*off.values()):
            leaf_w.setdefault(lg, []).append(J.world(lg))
    from simsure.core.static_pure import MIN_HULL_THICKNESS_M
    thin = lambda h: np.ptp((h.vertices - h.vertices.mean(0))
                            @ np.linalg.svd(h.vertices - h.vertices.mean(0))[2][2]) < MIN_HULL_THICKNESS_M
    edits = {}
    for cg, lgs in off.items():
        Rm, t = frame[cg]
        cuts = [np.vstack([(W[i] - t) @ Rm, (W[i + 1] - t) @ Rm])
                for lg in lgs for W in [leaf_w[lg]] for i in range(len(qs) - 1)]
        edits[cg] = [h for h in _clip_cuts(J.verts(cg), cuts, split, delta) if not thin(h)]
    txt0, new = _write_hulls(asset, J, edits)
    c1 = carcass_cover(Joint(asset, joint))
    rec = {"carcass_cover_before": c0, "carcass_cover": c1, "n_hulls": len(edits),
           "n_pieces": sum(len(h) for h in edits.values())}
    rec["kept"] = c0 is not None and c1 is not None and c1 >= c0 - max_loss
    if not rec["kept"]:
        rec["reason"] = f"carcass cover {c0} -> {c1}"
    else:
        sib = {}
        for jn in _leaves_holding(J, {int(J.m.geom_bodyid[cg]) for cg in edits}):
            sib[jn] = leaf_cover(Joint(asset, jn))
            if sib[jn] is not None and sib[jn] < min_cover:
                rec.update(kept=False, reason=f"sibling {jn} leaf cover {sib[jn]} < {min_cover}")
        if sib:
            rec["sibling_cover"] = sib
    if not rec["kept"]:
        (asset / "model.xml").write_text(txt0)
        for f in new:
            f.unlink(missing_ok=True)
    return rec


def _leaves_holding(J: Joint, bodies: set) -> list[str]:
    """The other `j_*` joints whose leaf subtree holds any of `bodies`."""
    if not hasattr(J, "_owners"):                   # body -> the j_* leaves above it
        m, J._owners = J.m, {}
        for b in range(1, m.nbody):
            up, x = set(), b
            while x > 0:
                for j in range(m.body_jntadr[x], m.body_jntadr[x] + m.body_jntnum[x]):
                    jn = J.mj.mj_id2name(m, J.mj.mjtObj.mjOBJ_JOINT, j) or ""
                    if jn.startswith("j_") and jn != J.joint:
                        up.add(jn)
                x = int(m.body_parentid[x])
            J._owners[b] = up
    return sorted(set().union(*(J._owners.get(b, set()) for b in bodies)))


def carve(asset: Path, delta=CARVE_DELTA, min_cover=MIN_LEAF_COVER,
          carcass=None, split=None) -> dict:
    """(With `carcass`, default `CARCASS_GSD`: :func:`gsd_carcass` first, kept either
    way.) Clear the leaf's colliders of the carcass over its whole travel. In place on
    `asset/model.xml` + `meshes/`; the carve is reverted when more than `1 - min_cover` of
    the leaf's visual surface is not near a leaf collider at rest, or it
    deletes every leaf collider."""
    return carve_leaves(asset, ("j_target",), delta, min_cover, carcass, split)["j_target"]


def carve_leaves(asset: Path, joints, delta=CARVE_DELTA, min_cover=MIN_LEAF_COVER,
                 carcass=None, split=None, gsd_max_hulls=GSD_MAX_HULLS) -> dict:
    """:func:`carve` for every leaf of a multi-joint model, in the order given
    (the caller's articulation order, so a build with another target cuts the same
    hulls): one carcass GSD over the union of the leaves' sweeps, then per leaf its own
    carve, else its own yield, each under the single-leaf rules. Each leaf is cleared
    of the carcass AND of its closed siblings. {joint: record}; each record says which
    repair applied (`repair_kind`)."""
    asset = Path(asset)
    carcass = CARCASS_GSD if carcass is None else carcass
    split = SPLIT_LEAF if split is None else split
    pre = gsd_carcass(asset, tuple(joints), gsd_max_hulls) if carcass else None
    out = {}
    for jn in joints:
        try:
            rec = _carve(asset, delta, min_cover, split, jn)
        except Exception as e:                                      # noqa: BLE001
            rec = {"kept": False, "reason": f"{type(e).__name__}: {e}"}
        if CARCASS_YIELD and not rec.get("kept") and rec.get("reason") != "no leaf-carcass overlap":
            rec = _yield_then_carve(asset, delta, min_cover, split, rec, jn)
        rec["repair_kind"] = repair_kind(rec)
        out[jn] = {**rec, "carcass_gsd": pre} if carcass else rec
    return out


def repair_kind(rec: dict) -> str:
    """`carve` | `yield` (the carcass gave way, then the leaf) | `none` (no overlap) |
    `refused` (the leaf keeps its uncarved colliders)."""
    if rec.get("kept"):
        return "yield" if (rec.get("carcass_yield") or {}).get("kept") else "carve"
    return "none" if rec.get("reason") == "no leaf-carcass overlap" else "refused"


def _yield_then_carve(asset: Path, delta, min_cover, split, leaf_only: dict,
                      joint="j_target") -> dict:
    """The leaf carve was refused: carve the carcass clear of the leaf's sweep, then the
    leaf for what is left. Both undone unless the leaf carve is then kept (or has nothing
    left to cut)."""
    xml, mdir = asset / "model.xml", asset / "meshes"
    txt0, files0 = xml.read_text(), set(mdir.iterdir())
    # Only a fat hull may give way. When the door's own mesh runs through the cabinet's,
    # carving the carcass would let it pass a wall it should stop at.
    # A wall is both: the leaf's mesh goes through a carcass face and out (pierce) and
    # sinks into the carcass's mesh. Pierce alone also reads a graze (a tyre in its arch,
    # a scale beam through its post at the pivot); sinking alone also reads a stock or
    # pin sliding into a body whose mesh models no bore.
    try:
        J = Joint(asset, joint)
        pt = visual_pierce(J)
        sink = visual_passthrough(J) if pt is not None and pt > YIELD_MAX_PIERCE else 0.0
        inward = _s1_inward(J)
    except Exception:                                               # noqa: BLE001
        pt, sink, inward = None, None, None                         # unmeasured: no yield
    if pt is None or sink is None or (pt > YIELD_MAX_PIERCE and sink > YIELD_MAX_SINK):
        return {**leaf_only, "carcass_yield": {"kept": False, "visual_pierce": pt, "visual_sink": sink,
                                               "reason": "the leaf mesh goes through a carcass wall"}}
    # Carving the carcass removes the very overlap S1 reads an inward joint by (an inward
    # drawer would turn S1 fail -> pass): no yield for a joint S1 already calls inward.
    if inward is not False:
        return {**leaf_only, "carcass_yield": {"kept": False, "visual_pierce": pt, "s1_inward": inward,
                                               "reason": "S1 reads the joint as opening inward"}}
    # The fixed carcass gives way first; only if the leaf is still refused do its closed
    # siblings give way too, each keeping its own cover (multi-joint model).
    for sib in (False, True) if _leaves_holding(J, set(range(J.m.nbody))) else (False,):
        try:
            y = carve_carcass(asset, delta, joint=joint, min_cover=min_cover, siblings=sib)
            rec = _carve(asset, delta, min_cover, split, joint) if y.get("kept") else None
        except Exception as e:                                      # noqa: BLE001
            y, rec = {"kept": False, "reason": f"{type(e).__name__}: {e}"}, None
        if rec is not None and rec.get("reason") == "no leaf-carcass overlap":
            c = rec.get("leaf_cover_before")
            if c is not None and c >= min_cover:        # the leaf is untouched
                rec = {**rec, "kept": True, "leaf_cover": c}
                rec.pop("reason")
        if rec is not None and rec.get("kept"):
            return {**rec, "carcass_yield": {**y, "siblings": sib},
                    "leaf_only": {k: leaf_only.get(k) for k in ("leaf_cover", "reason")}}
        xml.write_text(txt0)
        for f in set(mdir.iterdir()) - files0:
            f.unlink(missing_ok=True)
    return {**leaf_only, "carcass_yield": y}


def _carve(asset: Path, delta, min_cover, split=False, joint="j_target") -> dict:
    from simsure.core.static_pure import MIN_HULL_THICKNESS_M

    J = Joint(asset, joint)
    if split == "slide":
        split = J.slide
    qs = J.grid()
    off: dict[int, set] = {}
    for q in qs:
        for lg, cg, _ in J.overlaps(q):
            off.setdefault(lg, set()).add(cg)
    c0 = leaf_cover(J)
    rec = {"carved_pairs": sorted([J.name(lg), J.name(cg)] for lg, s in off.items() for cg in s),
           "leaf_cover_before": c0}
    if not off:
        return {**rec, "kept": False, "reason": "no leaf-carcass overlap"}
    J.pose(0.0)
    world_c = {cg: J.world(cg) for cg in set().union(*off.values())}
    edits = {}
    thin = lambda h: np.ptp((h.vertices - h.vertices.mean(0))
                            @ np.linalg.svd(h.vertices - h.vertices.mean(0))[2][2]) < MIN_HULL_THICKNESS_M
    for lg, cgs in off.items():
        # a sliver under G7's thickness floor is dropped, not kept (G7 would fail it)
        edits[lg] = [h for h in _clip(J, lg, cgs, qs, world_c, delta, split) if not thin(h)]
    if all(not edits.get(g, [1]) for g in J.leaf_g):
        return {**rec, "kept": False, "reason": "the carve deletes every leaf collider"}
    # Per body too: `leaf_b` holds the joint's whole subtree, so carving a parent leaf
    # could delete every hull of a nested leaf while the parent keeps its own. The nested
    # body would be left with a density-0 visual only, zero mass, and the model would not
    # compile. Such a body keeps its hulls uncarved.
    spared = []
    for b in sorted({int(J.m.geom_bodyid[g]) for g in J.leaf_g}):
        gs = [g for g in J.leaf_g if int(J.m.geom_bodyid[g]) == b]
        if all(g in edits and not edits[g] for g in gs):
            for g in gs:
                edits.pop(g)
            spared.append(J.mj.mj_id2name(J.m, J.mj.mjtObj.mjOBJ_BODY, b))
    if spared:
        rec["spared_bodies"] = spared
    if not edits:
        return {**rec, "kept": False, "reason": "the carve deletes every collider of each body"}
    txt0, new = _write_hulls(asset, J, edits)
    cover = leaf_cover(Joint(asset, joint))
    rec.update(leaf_cover=cover, n_dropped=sum(not hs for hs in edits.values()),
               n_pieces=sum(len(hs) for hs in edits.values()))
    rec["kept"] = cover is not None and cover >= min_cover
    if not rec["kept"]:
        (asset / "model.xml").write_text(txt0)
        rec["reason"] = f"leaf cover {cover} < {min_cover}"
    # A rejected carve's files go. The superseded originals stay: another mesh asset
    # can share the file.
    for f in new if not rec["kept"] else ():
        f.unlink(missing_ok=True)
    return rec


def _write_hulls(asset: Path, J: Joint, edits: dict) -> tuple[str, list[Path]]:
    """Replace each geom in `edits` ({geom id: [hulls in its geom frame]}) by its hulls
    (none = the geom goes), mass split by volume. Returns (the old model.xml, new files)."""
    xml = asset / "model.xml"
    txt0 = xml.read_text()
    txt, new = txt0, []
    names: dict[int, list[str]] = {}        # edited geom -> the geom names it became
    lost: dict[int, float] = {}             # body -> mass of the geoms removed from it
    for lg, hs in edits.items():
        n = J.name(lg)
        line = re.search(rf'^(\s*)<geom name="{re.escape(n)}"([^\n]*)/>\n', txt, re.M)
        if line is None:
            continue
        if not hs:
            m = re.search(r'\smass="([^"]+)"', line.group(2))
            if m:
                b = int(J.m.geom_bodyid[lg])
                lost[b] = lost.get(b, 0.0) + float(m.group(1))
            names[lg] = []
            txt = txt.replace(line.group(0), "")
            continue
        # New file names, not an overwrite: MuJoCo caches mesh assets by path and mtime,
        # so a hull rewritten within the same second compiles as the old one.
        # Written in the body frame with no geom pos/quat, as the converter writes hulls.
        Rg = np.zeros(9)
        J.mj.mju_quat2Mat(Rg, J.m.geom_quat[lg])
        prim = int(J.m.geom_type[lg]) != int(J.mj.mjtGeom.mjGEOM_MESH)
        # a carved primitive (box, capsule, ...) becomes mesh hulls: drop its type/size
        drop = "name|mesh|type|size|pos|quat|euler|axisangle|mass" if prim else \
            "name|mesh|pos|quat|euler|axisangle|mass"
        attrs = re.sub(rf'\s({drop})="[^"]*"', "", line.group(2))
        if prim and "</asset>" not in txt:
            txt = txt.replace("<worldbody>", "<asset>\n</asset>\n<worldbody>", 1)
        mass = re.search(r'\smass="([^"]+)"', line.group(2))
        vols = np.array([max(abs(h.volume), 1e-12) for h in hs])
        geoms = []
        for i, h in enumerate(hs):
            h.vertices = h.vertices @ Rg.reshape(3, 3).T + J.m.geom_pos[lg]
            # fresh names: a hull carved twice (one leaf's yield, then another's, on
            # the multi-joint model) would repeat a name and overwrite the file the
            # first carve's revert point still names
            gn = n if i == 0 else _fresh(lambda c: f'name="{c}"' in txt, f"{n}_s{i}")
            f = asset / "meshes" / (_fresh(lambda c: (asset / "meshes" / f"{c}.obj").exists(),
                                           f"{gn}_carved") + ".obj")
            h.export(f)
            new.append(f)
            mn = gn                     # the mesh asset; a primitive's name may be taken
            if i == 0 and prim:
                mn = _fresh(lambda c: f'<mesh name="{c}"' in txt, gn)
            if i == 0 and not prim:
                txt = re.sub(rf'(<mesh name="{re.escape(n)}" file=")[^"]*"', rf'\g<1>{f.name}"', txt)
            else:
                txt = txt.replace("</asset>", f'  <mesh name="{mn}" file="{f.name}"/>\n</asset>', 1)
            ma = f' mass="{float(mass.group(1)) * vols[i] / vols.sum():.6g}"' if mass else ""
            ty = ' type="mesh"' if prim else ""
            geoms.append(f'{line.group(1)}<geom name="{gn}"{ty} mesh="{mn}"{attrs}{ma}/>\n')
            names.setdefault(lg, []).append(gn)
        txt = txt.replace(line.group(0), "".join(geoms))
    # A geom carved away entirely would take its mass with it, and the leaf would get
    # lighter with every carve. The body keeps its mass; its surviving geoms share the
    # removed part pro rata.
    for b, dm in lost.items():
        keep = [nm for g in range(J.m.ngeom) if int(J.m.geom_bodyid[g]) == b
                for nm in names.get(g, [J.name(g)])]
        lines = [x for nm in keep if (x := re.search(
            rf'^(\s*<geom name="{re.escape(nm)}"[^\n]*\smass=")([^"]+)("[^\n]*/>)$', txt, re.M))]
        tot = sum(float(x.group(2)) for x in lines)
        if tot <= 0:
            continue                 # nothing left to carry it; the cover rule refuses that
        for x in lines:
            txt = txt.replace(x.group(0), f"{x.group(1)}{float(x.group(2)) * (tot + dm) / tot:.6g}"
                              f"{x.group(3)}", 1)
    xml.write_text(txt)
    return txt0, new


def _fresh(taken, stem: str) -> str:
    """`stem`, else `stem_1`, `stem_2`, ...: the first name `taken` does not claim."""
    k, c = 0, stem
    while taken(c):
        k += 1
        c = f"{stem}_{k}"
    return c


# ----------------------------------------------------------------------------- rest overlap
def _rest_pairs(J: Joint, tol: float) -> list[tuple[int, int, float]]:
    """[(leaf geom, carcass geom, penetration m)] deeper than `tol` at rest (qpos 0)."""
    return [(a, b, p) for a, b, p in J.overlaps(0.0) if p > tol]


def _hinge_slide_joints(asset: Path) -> list[str]:
    """Every named hinge/slide joint of the model, `j_target` first."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(Path(asset) / "model.xml"))
    ok = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)
             if int(m.jnt_type[j]) in ok]
    names = [n for n in names if n]
    return sorted(names, key=lambda n: n != "j_target")


def _rest_carve_leaf(asset: Path, J: Joint, pairs, delta, min_cover) -> dict:
    """Clip each overlapping leaf hull clear of its carcass hulls AT REST only (one pose,
    `delta` clearance). The `_carve` rules: G7 slivers dropped, a body never loses all
    its hulls, kept only if the leaf keeps `min_cover` of its visual surface."""
    from simsure.core.static_pure import MIN_HULL_THICKNESS_M
    off: dict[int, set] = {}
    for lg, cg, _ in pairs:
        off.setdefault(lg, set()).add(cg)
    J.pose(0.0)
    world_c = {cg: J.world(cg) for cg in set().union(*off.values())}
    thin = lambda h: np.ptp((h.vertices - h.vertices.mean(0))
                            @ np.linalg.svd(h.vertices - h.vertices.mean(0))[2][2]) < MIN_HULL_THICKNESS_M
    edits = {lg: [h for h in _clip(J, lg, cgs, [0.0, 0.0], world_c, delta, split=True)
                  if not thin(h)] for lg, cgs in off.items()}
    for b in sorted({int(J.m.geom_bodyid[g]) for g in J.leaf_g}):
        gs = [g for g in J.leaf_g if int(J.m.geom_bodyid[g]) == b]
        if all(g in edits and not edits[g] for g in gs):
            return {"kept": False, "reason": "the rest carve deletes every collider of a leaf body"}
    txt0, new = _write_hulls(asset, J, edits)
    cover = leaf_cover(Joint(asset, J.joint))
    rec = {"leaf_cover": cover, "n_pieces": sum(len(h) for h in edits.values())}
    rec["kept"] = cover is not None and cover >= min_cover
    if not rec["kept"]:
        rec["reason"] = f"leaf cover {cover} < {min_cover}"
        (asset / "model.xml").write_text(txt0)
        for f in new:
            f.unlink(missing_ok=True)
    return rec


def _rest_carve_carcass(asset: Path, J: Joint, pairs, delta, min_cover) -> dict:
    """Clip each overlapping carcass hull clear of the leaf hulls AT REST only. The yield
    rules: not through a wall (pierce AND sink), not when S1 reads the joint inward, the
    carcass keeps its visual cover within `CARCASS_MAX_LOSS`, a closed sibling leaf it
    cuts keeps `min_cover`, G7 slivers dropped."""
    from simsure.core.static_pure import MIN_HULL_THICKNESS_M
    pt = visual_pierce(J)
    sink = visual_passthrough(J) if pt is not None and pt > YIELD_MAX_PIERCE else 0.0
    if pt is None or sink is None or (pt > YIELD_MAX_PIERCE and sink > YIELD_MAX_SINK):
        return {"kept": False, "visual_pierce": pt, "visual_sink": sink,
                "reason": "the leaf mesh goes through a carcass wall"}
    inward = _s1_inward(J)
    if inward is not False:
        return {"kept": False, "s1_inward": inward,
                "reason": "S1 reads the joint as opening inward"}
    off: dict[int, set] = {}
    for lg, cg, _ in pairs:
        off.setdefault(cg, set()).add(lg)
    c0 = carcass_cover(J)
    J.pose(0.0)
    thin = lambda h: np.ptp((h.vertices - h.vertices.mean(0))
                            @ np.linalg.svd(h.vertices - h.vertices.mean(0))[2][2]) < MIN_HULL_THICKNESS_M
    edits = {}
    for cg, lgs in off.items():
        Rm, t = J.d.geom_xmat[cg].reshape(3, 3), J.d.geom_xpos[cg]
        cuts = [(J.world(lg) - t) @ Rm for lg in lgs]
        edits[cg] = [h for h in _clip_cuts(J.verts(cg), cuts, True, delta) if not thin(h)]
    txt0, new = _write_hulls(asset, J, edits)
    c1 = carcass_cover(Joint(asset, J.joint))
    rec = {"carcass_cover_before": c0, "carcass_cover": c1,
           "n_pieces": sum(len(h) for h in edits.values())}
    rec["kept"] = c0 is not None and c1 is not None and c1 >= c0 - CARCASS_MAX_LOSS
    if not rec["kept"]:
        rec["reason"] = f"carcass cover {c0} -> {c1}"
    else:
        for jn in _leaves_holding(J, {int(J.m.geom_bodyid[cg]) for cg in edits}):
            c = leaf_cover(Joint(asset, jn))
            if c is not None and c < min_cover:
                rec.update(kept=False, reason=f"sibling {jn} leaf cover {c} < {min_cover}")
    if not rec["kept"]:
        (asset / "model.xml").write_text(txt0)
        for f in new:
            f.unlink(missing_ok=True)
    return rec


#: contype/conaffinity are signed 32-bit ints in MuJoCo: bits 1..30 are usable (bit 0
#: stays every other geom's default). Bit 31 (2^31) fails to load: "XML Error: problem
#: reading attribute conaffinity".
_PAIR_BITS = 30


def _bits_per_geom(partners: dict) -> dict | None:
    """{geom: (contype, conaffinity)}, each touched geom group its own bit (geoms with
    the same partner set share one): contype = 1 << k_g, conaffinity = 1 | the bits of
    every touched geom it must still hit. None when there are more than 30 groups."""
    groups = sorted({frozenset(s) for s in partners.values()}, key=sorted)
    if len(groups) > _PAIR_BITS:
        return None
    bit = {g: 1 << (1 + groups.index(frozenset(partners[g]))) for g in partners}
    return {g: (bit[g], 1 | sum({bit[h] for h in partners if h not in partners[g]}))
            for g in partners}


def _bits_bipartite(partners: dict, side: dict) -> dict | None:
    """The same for a two-sided exclusion (leaf geoms x carcass geoms, no geom on both
    sides): only the side with fewer partner groups needs one bit per group. That side
    Y: contype = its bit, conaffinity = 1 | every Y bit (Y geoms still hit each other).
    The other side X: contype = a shared bit B, conaffinity = 1 | B | the Y bits it
    must still hit. X-Y collide iff the Y bit is in X's affinity; X-X through B, Y-Y
    through their bits, everything with a default geom through bit 0."""
    sides = ({g for g in partners if side[g] == "leaf"}, {g for g in partners if side[g] == "carc"})
    X, Y = sorted(sides, key=lambda S: len({frozenset(partners[g]) for g in S}), reverse=True)
    groups = sorted({frozenset(partners[g]) for g in Y}, key=sorted)
    if len(groups) > _PAIR_BITS - 1:
        return None
    B = 1 << 1
    yb = {g: 1 << (2 + groups.index(frozenset(partners[g]))) for g in Y}
    allY = sum(set(yb.values()))
    out = {g: (yb[g], 1 | allY) for g in Y}
    out.update({x: (B, 1 | B | sum({yb[y] for y in Y if y not in partners[x]})) for x in X})
    return out


def exclude_geom_pairs(asset: Path, pairs: list[tuple[str, str]]) -> dict:
    """Stop exactly these GEOM pairs (leaf, carcass) colliding, every other pair
    untouched, through contype/conaffinity (MuJoCo has no geom-level `<exclude>`; a
    body-level one would drop the leaf's real stops too). Every other collider keeps
    contype = conaffinity = 1; two geoms collide iff (contype_a & conaffinity_b) |
    (contype_b & conaffinity_a). One bit per touched geom group (`_bits_per_geom`),
    else, past 30 groups, one bit per group of the smaller side (`_bits_bipartite`).
    In place."""
    import mujoco
    asset = Path(asset)
    if not pairs:
        return {"kept": True, "pairs": []}
    xml = asset / "model.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    for g in range(m.ngeom):
        bits = (int(m.geom_contype[g]), int(m.geom_conaffinity[g]))
        if bits not in ((1, 1), (0, 0)):
            return {"kept": False, "reason": f"geom {g} has contact bits {bits}, not the default"}
    partners: dict[str, set] = {}
    side: dict[str, str] = {}
    for a, b in pairs:
        if gid(a) < 0 or gid(b) < 0:
            return {"kept": False, "reason": f"no geom {a if gid(a) < 0 else b}"}
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
        side[a] = "leaf" if side.get(a, "leaf") == "leaf" else "both"
        side[b] = "carc" if side.get(b, "carc") == "carc" else "both"
    bits, scheme = _bits_per_geom(partners), "per_geom"
    if bits is None and "both" not in side.values():
        bits, scheme = _bits_bipartite(partners, side), "bipartite"
    if bits is None:
        n = len({frozenset(s) for s in partners.values()})
        return {"kept": False, "reason": f"{n} geom groups do not fit {_PAIR_BITS} contact bits"}
    txt = xml.read_text()
    for g in sorted(partners):
        ct, aff = bits[g]
        line = re.search(rf'<geom name="{re.escape(g)}"[^\n]*?/>', txt)
        if line is None:
            return {"kept": False, "reason": f"geom {g} not on one line of model.xml"}
        new = re.sub(r'\s(contype|conaffinity)="[^"]*"', "", line.group(0))
        new = new.replace(f'<geom name="{g}"',
                          f'<geom name="{g}" contype="{ct}" conaffinity="{aff}"', 1)
        txt = txt.replace(line.group(0), new, 1)
    xml.write_text(txt)
    return {"kept": True, "pairs": [list(p) for p in pairs], "scheme": scheme,
            "n_bits": len({b for v in bits.values() for b in v})}


def _family(name: str) -> str:
    """A carved geom's source name: `_write_hulls` names pieces `<n>`, `<n>_s<i>[_<k>]`."""
    return re.sub(r"(_s\d+(_\d+)?)+$", "", name)


def _sweep_hits(J: Joint, lnames: set, cnames: set, tol: float) -> float | None:
    """The first grid q > rest where a leaf geom of `lnames` still overlaps a carcass geom
    of `cnames` (by source name) deeper than `tol`, else None."""
    for q in J.grid():
        if q == 0.0:
            continue
        for a, b, p in J.overlaps(q):
            if p > tol and _family(J.name(a)) in lnames and _family(J.name(b)) in cnames:
                return float(q)
    return None


def clear_rest_overlap(asset: Path, joints=None, tol=None, delta=CARVE_DELTA,
                       min_cover=MIN_LEAF_COVER) -> dict:
    """No leaf-carcass collider pair may overlap at rest in a model built with
    MuJoCo's no-slip pass: no-slip makes that contact's friction hard, and the leaf then
    cannot move under any probe torque (most `release_v6` `will_not_open` failures are
    such rest overlaps, 0.8-24 mm, where the cover rule refused the carve). Per leaf
    joint (default: every hinge/slide, `j_target` first), pairs deeper than `tol`
    (`thresholds.REST_OVERLAP_TOL_M`) at qpos 0 are cleared by, in order: the leaf carved
    clear at rest only (`_carve` rules), the carcass carved clear at rest (yield rules),
    else those geom pairs stop colliding (`exclude_geom_pairs`). A carve counts only if
    the same hulls do not overlap again anywhere on the carve grid (`_sweep_hits`):
    otherwise the leaf locks a step out. In place. Returns {"pairs": [[leaf, carcass, mm]],
    "joints": {joint: {method, ...}}, "remaining": [...]} ({"pairs": []} when clear)."""
    asset = Path(asset)
    tol = T.REST_OVERLAP_TOL_M if tol is None else tol
    joints = list(joints) if joints else _hinge_slide_joints(asset)
    out: dict = {"pairs": [], "joints": {}}
    excl: list[tuple[str, str]] = []
    for jn in joints:
        try:
            J = Joint(asset, jn)
        except ValueError:
            continue
        pairs = _rest_pairs(J, tol)
        if not pairs:
            continue
        named = [[J.name(a), J.name(b), round(p * 1e3, 3)] for a, b, p in pairs]
        out["pairs"] += named
        rec: dict = {"pairs": named}
        for method, fn in (("leaf_carve", _rest_carve_leaf),
                           ("carcass_carve", _rest_carve_carcass)):
            txt0, files0 = (asset / "model.xml").read_text(), set((asset / "meshes").iterdir())
            try:
                r = fn(asset, J, pairs, delta, min_cover)
                if r.get("kept"):
                    J2 = Joint(asset, jn)
                    left = _rest_pairs(J2, tol)
                    # A rest-only cut frees the leaf only if those hulls do not meet
                    # again as it opens: most leaves cleared at rest alone still lock
                    # on the same hulls a few degrees out.
                    hit = None if left else _sweep_hits(
                        J2, {_family(x[0]) for x in named}, {_family(x[1]) for x in named}, tol)
                    if left:          # a cut that leaves an overlap is no clear
                        r = {**r, "kept": False, "reason": f"{len(left)} pairs still overlap"}
                    elif hit is not None:
                        r = {**r, "kept": False,
                             "reason": f"the same hulls overlap again at q = {hit:.4g}"}
            except Exception as e:                                  # noqa: BLE001
                r = {"kept": False, "reason": f"{type(e).__name__}: {e}"}
            if not r.get("kept"):
                (asset / "model.xml").write_text(txt0)
                for f in set((asset / "meshes").iterdir()) - files0:
                    f.unlink(missing_ok=True)
                J = Joint(asset, jn)
            rec[method] = r
            if r.get("kept"):
                rec["method"] = method
                break
        if "method" not in rec:
            # the overlap stays in the geometry; only these geom pairs stop colliding
            J = Joint(asset, jn)
            excl += [(J.name(a), J.name(b)) for a, b, _ in _rest_pairs(J, tol)]
            rec["method"] = "contact_bits"
        out["joints"][jn] = rec
    if excl:
        out["contact_bits"] = exclude_geom_pairs(asset, sorted(set(excl)))
        if not out["contact_bits"].get("kept"):
            for r in out["joints"].values():
                if r["method"] == "contact_bits":
                    r["method"] = "none"
    out["remaining"] = []
    for jn in out["joints"]:
        J = Joint(asset, jn)
        out["remaining"] += [[J.name(a), J.name(b), round(p * 1e3, 3)]
                             for a, b, p in _rest_pairs(J, tol)]
    return out


# ----------------------------------------------------------------------------- prim sweep
#: Poses sampled over a leaf's travel (rest included) and surface points per leaf hull.
PRIM_SWEEP_N = 24
PRIM_SWEEP_PTS = 600
#: A carcass hull keeps at least this share of its volume, else it is left whole for
#: `clear_rest_overlap` (a cut that deletes the hull is no clearance).
PRIM_SWEEP_MIN_KEEP = 0.3


def _fixed_bodies(m) -> set[int]:
    """Bodies with no hinge/slide joint on the path to the world (the fixed carcass)."""
    out = set()
    for b in range(1, m.nbody):
        x, moving = b, False
        while x:
            for j in range(int(m.body_jntadr[x]), int(m.body_jntadr[x] + m.body_jntnum[x])):
                if int(m.jnt_type[j]) in (2, 3):              # slide, hinge
                    moving = True
            x = int(m.body_parentid[x])
        if not moving:
            out.add(b)
    return out


def _hull_cut(V: np.ndarray, P: np.ndarray, delta: float):
    """Cut convex hull ``V`` (geom frame) clear of points ``P`` (same frame) with ONE
    plane normal to one of its own OBB axes, on the side that keeps the most volume.
    (kept volume share, new hull), or (1.0, None) when no point is inside the hull."""
    from scipy.spatial import ConvexHull
    lo, hi = V.min(0), V.max(0)
    P = P[np.all((P > lo) & (P < hi), axis=1)]      # AABB first: a sweep is ~1M points
    if not len(P):
        return 1.0, None
    H = ConvexHull(V)
    A, b = H.equations[:, :3], H.equations[:, 3]
    inside = np.concatenate([c[np.all(c @ A.T + b < 0.0, axis=1)]
                             for c in np.array_split(P, max(1, len(P) // 200_000))])
    if not len(inside):
        return 1.0, None
    T, _ = trimesh.bounds.oriented_bounds(V)
    R = T[:3, :3]                                   # rows: the OBB axes
    mesh = trimesh.Trimesh(V, H.simplices).convex_hull
    vol0 = max(float(mesh.volume), 1e-15)
    best = (0.0, None)
    for k in range(3):
        u = R[k]
        for sgn in (1.0, -1.0):
            n = sgn * u                               # keep the side n . x <= cut
            cut = float((inside @ n).min()) - delta
            try:
                piece = trimesh.intersections.slice_mesh_plane(
                    mesh, plane_normal=-n, plane_origin=n * cut, cap=True)
            except Exception:                           # noqa: BLE001
                continue
            if piece is None or len(piece.vertices) < 4:
                continue
            piece = piece.convex_hull
            keep = float(piece.volume) / vol0
            if keep > best[0]:
                best = (keep, piece)
    return best


def prim_sweep_clear(asset: Path, joints=None, delta=CARVE_DELTA, n=PRIM_SWEEP_N,
                     min_keep=PRIM_SWEEP_MIN_KEEP) -> dict:
    """Prim-box carcass yields to the leaf's whole sweep, so no moving part overlaps the
    fixed body at rest or on the way open. For each fixed carcass box the sampled leaf
    surface enters anywhere on [lo, hi] (q 0 included), cut one face back
    past every point inside (+`delta`), choosing the face that keeps the most box; a cut
    keeping less than `min_keep` of that axis is refused and the box stays whole.

    Why: without it, many prim builds leave rest overlaps to `contact_bits` (pairs
    excluded, geometry still inside the carcass), and those carry most of the prim
    will_not_open and interpenetrates failures: the leaf carve is refused because the
    same carcass box sits in its path. The wall rule of `_yield_then_carve` holds: a
    leaf whose visual goes through a carcass wall is not
    cleared (the joint is wrong, not the collider). Any convex carcass hull (a box, or
    the CoACD hulls of a part too fragmented for boxes) is cut by one plane normal to
    one of its OBB axes. In place. {joint: {kept, cut, refused, ...}}."""
    asset = Path(asset)
    joints = list(joints) if joints else _hinge_slide_joints(asset)
    out: dict = {}
    for jn in joints:
        try:
            J = Joint(asset, jn)
        except ValueError:
            continue
        pt = visual_pierce(J)
        sink = visual_passthrough(J) if pt is not None and pt > YIELD_MAX_PIERCE else 0.0
        if pt is None or sink is None or (pt > YIELD_MAX_PIERCE and sink > YIELD_MAX_SINK):
            out[jn] = {"kept": False, "visual_pierce": pt, "visual_sink": sink,
                       "reason": "the leaf mesh goes through a carcass wall"}
            continue
        fixed = _fixed_bodies(J.m)
        # leaf surface in each leaf geom's frame: hull vertices + area samples
        local = []
        for g in J.leaf_g:
            V = J.verts(g)
            try:
                h = trimesh.convex.convex_hull(V)
                S = np.vstack([V, trimesh.sample.sample_surface(h, PRIM_SWEEP_PTS, seed=0)[0]])
            except Exception:                                       # noqa: BLE001
                S = V
            local.append((g, S))
        qs = np.unique(np.concatenate([[0.0], np.linspace(J.lo, J.hi, n)]))
        P = []
        for q in qs:
            J.pose(float(q))
            for g, S in local:
                P.append(S @ J.d.geom_xmat[g].reshape(3, 3).T + J.d.geom_xpos[g])
        P = np.vstack(P) if P else np.zeros((0, 3))
        J.pose(0.0)
        edits, cut, refused = {}, [], []
        for c in J.carc_g:
            if int(J.m.geom_bodyid[c]) not in fixed:
                continue                       # a sibling leaf: not this repair's to cut
            Pg = (P - J.d.geom_xpos[c]) @ J.d.geom_xmat[c].reshape(3, 3)
            keep, piece = _hull_cut(J.verts(c), Pg, delta)
            if piece is None and keep >= 1.0:
                continue                                       # the sweep never enters it
            if piece is None or keep < min_keep:
                refused.append([J.name(c), round(keep, 3)])
                continue
            edits[c] = [piece]
            cut.append([J.name(c), round(keep, 3)])
        rec = {"kept": bool(edits), "cut": cut, "refused": refused, "poses": int(len(qs))}
        if edits:
            _write_hulls(asset, J, edits)
        out[jn] = rec
    return out


