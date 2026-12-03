"""G4 cavity reading: voxelise the visuals with the target leaf closed and open; the
cavity is what opening exposes, and G4 asks how much of it the colliders fill. Also the
`Joint` model reader the leaf carve shares. The static checks of both engines read it
without importing the refiner (it lives in `sim` so `verify.newton` need not import
`verify.mujoco`). `mujoco` loads only inside `Joint`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import ConvexHull

from simsure.core import thresholds as T
from simsure.core.static_pure import PRIMITIVE_COLLIDERS, primitive_points


#: cavity lost when more than this share of it is inside a collider at the closed pose
CAVITY_LOST_FRAC = 0.5


CAVITY_NVOX = 128


def _hull(P):
    try:
        return ConvexHull(P)
    except Exception:                                   # noqa: BLE001  flat/too few points
        return None


# ----------------------------------------------------------------------------- MuJoCo
class Joint:
    """One joint (default `j_target`), its leaf subtree, the two collider sets and the
    visual meshes. Every other joint stays at qpos 0 (closed) in :meth:`pose`."""

    def __init__(self, asset: Path, joint: str = "j_target"):
        import mujoco
        self.mj, self.asset, self.joint = mujoco, Path(asset), joint
        self.m = m = mujoco.MjModel.from_xml_path(str(self.asset / "model.xml"))
        self.d = mujoco.MjData(m)
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if jid < 0:
            raise ValueError(f"no {joint}")
        root = int(m.jnt_bodyid[jid])
        self.leaf_b = {root}
        for b in range(m.nbody):                        # bodies are topologically ordered
            if m.body_parentid[b] in self.leaf_b:
                self.leaf_b.add(b)
        self.qadr = int(m.jnt_qposadr[jid])
        self.slide = int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE)
        self.lo, self.hi = (m.jnt_range[jid] if m.jnt_limited[jid] else (0.0, np.pi / 2))
        coll = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
        self.leaf_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.leaf_b and coll(g)]
        self.carc_g = [g for g in range(m.ngeom) if m.geom_bodyid[g] not in self.leaf_b
                       and m.geom_bodyid[g] > 0 and coll(g)]
        self.vis = []
        for g in range(m.ngeom):
            n = self.name(g)
            f = self.asset / "meshes" / f"{n}.obj"
            if n.endswith("_vis") and f.exists():
                self.vis.append((trimesh.load(f, force="mesh", process=False),
                                 int(m.geom_bodyid[g])))
        if not self.vis:
            # A visual-as-collider build has no `_vis` geoms: its colliders are the
            # visuals. Without this `_cavity` would stack an empty list and G4 error.
            self.vis = [(self._body_mesh(g), int(m.geom_bodyid[g]))
                        for g in self.carc_g + self.leaf_g
                        if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)]

    def name(self, g) -> str:
        return self.mj.mj_id2name(self.m, self.mj.mjtObj.mjOBJ_GEOM, g) or ""

    def _body_mesh(self, g) -> trimesh.Trimesh:
        """Mesh geom `g` as a trimesh in its BODY's frame (the frame `_vis` meshes use)."""
        m, mid = self.m, int(self.m.geom_dataid[g])
        R = np.zeros(9)
        self.mj.mju_quat2Mat(R, m.geom_quat[g])
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        return trimesh.Trimesh(self.verts(g) @ R.reshape(3, 3).T + m.geom_pos[g], f,
                               process=False)

    def pose(self, q):
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q
        self.mj.mj_forward(self.m, self.d)

    def grid(self):
        """Linear 37 + log-dense near the closed end: a hinge leaf's edge clips the
        carcass in the first few degrees, between G2's 19 linear samples."""
        f = np.unique(np.concatenate([np.linspace(0, 1, 37), np.geomspace(1e-3, 0.1, 14)]))
        return self.lo + (self.hi - self.lo) * f

    def verts(self, g):
        """Geom `g`'s points in its own frame: a mesh's vertices; a primitive's surface
        sample (`static_pure.primitive_points`, as the Newton `static_usd._surface`).
        A primitive has `geom_dataid` -1, which would index the last mesh."""
        m, t = self.m, int(self.m.geom_type[g])
        if t in PRIMITIVE_COLLIDERS:
            return primitive_points(t, m.geom_size[g])
        if t not in (int(self.mj.mjtGeom.mjGEOM_MESH), int(self.mj.mjtGeom.mjGEOM_SDF)):
            raise ValueError(f"geom {self.name(g)!r}: type {t} (plane/height field) has no "
                             "bounded shape to read")
        mid = int(m.geom_dataid[g])
        return m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)

    def world(self, g):
        return self.verts(g) @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def overlaps(self, q):
        """[(leaf geom, carcass geom, penetration m)] at q."""
        self.pose(q)
        L, C, out = set(self.leaf_g), set(self.carc_g), []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in L and b in C:
                    out.append((a, b, -c.dist))
        return out

    def visual(self, leaf: bool, n=8000):
        """World samples of the leaf's (or carcass's) visual surface at the current pose."""
        P = [np.asarray(trimesh.sample.sample_surface(t, n, seed=0)[0])
             @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b]
             for t, b in self.vis if (b in self.leaf_b) == leaf]
        return np.vstack(P) if P else np.zeros((0, 3))

    def diag(self) -> float:
        V = np.vstack([np.asarray(t.vertices) for t, _ in self.vis]) if self.vis else np.zeros((1, 3))
        return float(np.linalg.norm(np.ptp(V, 0)))


def _inside(P, hulls, pad=0.0):
    """Approximate distance from each point to the union of convex point sets (<= 0 in)."""
    best = np.full(len(P), np.inf)
    for V in hulls:
        h = _hull(V)
        if h is None:
            continue
        box = np.all((P >= V.min(0) - pad) & (P <= V.max(0) + pad), axis=1)
        if box.any():
            eq = h.equations
            best[box] = np.minimum(best[box], (P[box] @ eq[:, :3].T + eq[:, 3]).max(1))
    return best


# ----------------------------------------------------------------------------- G4
def _occupancy(P, lo, p, shape):
    idx = np.floor((P - lo) / p).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    occ = np.zeros(shape, bool)
    occ[tuple(idx[ok].T)] = True
    return occ


def _exterior(occ):
    free = ~ndimage.binary_dilation(occ, iterations=1)
    lab, _ = ndimage.label(free)
    border = np.unique(np.concatenate([lab[[0, -1]].ravel(), lab[:, [0, -1]].ravel(),
                                       lab[:, :, [0, -1]].ravel()]))
    return np.isin(lab, border[border > 0]), free


def cavity(asset: Path) -> dict:
    """The cavity the joint exposes, and how much of it the colliders fill.

    Voxelise the visual surfaces at diag/128 with the leaf closed and open; cavity =
    free space enclosed when closed AND exterior when open, minus a skin. So a block
    with a door painted on has none, a cabinet does. `lost` when more than half of it
    sits inside a collider at the closed pose."""
    return _cavity(Joint(asset))[0]


def _cavity(J: Joint) -> tuple[dict, np.ndarray]:
    """:func:`cavity`'s reading and the cavity voxel centres (world, closed pose)."""
    def pts(q, spacing):
        J.pose(q)
        out = []
        for t, b in J.vis:
            n = int(min(2_000_000, max(2000, t.area / spacing ** 2)))
            s = np.vstack([trimesh.sample.sample_surface(t, n, seed=0)[0], t.vertices])
            out.append(s @ J.d.xmat[b].reshape(3, 3).T + J.d.xpos[b])
        return np.vstack(out)

    allp = np.vstack([pts(J.lo, 1.0), pts(J.hi, 1.0)])
    lo, hi = allp.min(0), allp.max(0)
    p = float(np.linalg.norm(hi - lo)) / CAVITY_NVOX
    lo, hi = lo - 3 * p, hi + 3 * p
    shape = tuple(np.ceil((hi - lo) / p).astype(int) + 1)
    occ0 = _occupancy(pts(J.lo, p / 3), lo, p, shape)
    ext0, free0 = _exterior(occ0)
    ext1, free1 = _exterior(_occupancy(pts(J.hi, p / 3), lo, p, shape))
    cav = free0 & ~ext0 & ext1 & ~ndimage.binary_dilation(occ0, iterations=2)
    centres = (np.argwhere(cav) + 0.5) * p + lo
    # The leaf's own hollow (a lid shell, a screen housing, a spout) is enclosed closed
    # and, in world coordinates, "exposed" once the leaf has moved away: carry each
    # voxel with the leaf's root body to the open pose; still enclosed free space there
    # = the leaf's own interior, not a cavity the joint exposes.
    root = min(J.leaf_b)
    J.pose(J.lo)
    R0, x0 = J.d.xmat[root].reshape(3, 3).copy(), J.d.xpos[root].copy()
    J.pose(J.hi)
    R1, x1 = J.d.xmat[root].reshape(3, 3).copy(), J.d.xpos[root].copy()
    idx = np.floor(((centres - x0) @ R0 @ R1.T + x1 - lo) / p).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    own = np.zeros(len(centres), bool)
    own[ok] = (free1 & ~ext1)[tuple(idx[ok].T)]
    centres = centres[~own]
    out = {"pitch_mm": round(p * 1000, 1), "cavity_L": round(len(centres) * p ** 3 * 1000, 2),
           "cavity_vox": int(len(centres)),
           "leaf_own_L": round(int(own.sum()) * p ** 3 * 1000, 2)}
    if not len(centres):
        return {**out, "fill": None, "lost": False}, centres
    J.pose(J.lo)
    fill = float((_inside(centres, [J.world(g) for g in J.carc_g + J.leaf_g]) <= 0).mean())
    return {**out, "fill": round(fill, 3),
            "lost": fill > CAVITY_LOST_FRAC and len(centres) >= T.G4_MIN_CAVITY_VOX}, centres
