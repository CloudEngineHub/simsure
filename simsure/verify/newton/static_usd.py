"""The static gates on a USD asset, with no MuJoCo anywhere
(`simsure verify --engine newton --static-only`).

`static_record(usd, info)` returns the record `verify.mujoco.multijoint._static` writes
(``{outcome, profile, failed_gates, gates: {code: status}, total_mass_kg, g7}``), which
`simsure.core.criteria` judges, computed from the USD instead of a compiled MjModel:

* **bodies, tree, joints**: UsdPhysics prims (`RigidBodyAPI`, `*Joint` body0 -> body1).
  MuJoCo's body tree is the joint tree; `body_weldid` = walk up through fixed joints.
* **colliders / visuals**: a collider is a Gprim with `CollisionAPI` (collision enabled)
  under a rigid body; a visual is any other renderable Gprim under a body (MuJoCo's
  `contype = conaffinity = 0`). `mjc:group` is read where authored (G3).
* **geometry**: the authored mesh points and faces in world space (`UsdGeom.XformCache`);
  exact repeats are merged first, as MuJoCo's mesh compiler does (`RemoveRepeated`), so
  vertex counts and the vertex cloud the G7 thickness SVD reads match `mesh_vert`. Mesh
  colliders are read as their vertex cloud, which is what MuJoCo's convex hull uses.
  USD primitives (Cube/Sphere/Capsule/Cylinder) map to MuJoCo sizes, z-axis convention.
* **mass, CoM, inertia**: the Newton model `add_usd` builds (`roundtrip.builder`,
  `MESH_MAXHULLVERT`): the masses Newton simulates, from MassAPI or accumulated from the
  colliders exactly as UsdPhysics prescribes (MuJoCo's compile-time inertia from geometry).
* **what the reference ran on**: the MuJoCo record is gated on the canonical model
  `verify.mujoco.canon` writes: root freejoint dropped (the root is welded to the world), the target
  joint = the heaviest-subtree hinge/slide, non-spinners first (`canon.canonicalise`), and
  `convert_info` = the canon fields plus only the object-prior fields
  (`priors.reader.convert_info_fields`). `ship_info` rebuilds that dict, so the profile, M5's
  prior and the outcome read the same inputs.

Thresholds and pass rules are `simsure.core.static_pure` / `simsure.core.thresholds` /
`simsure.core.profiles` (shared with `verify.mujoco.static`); each check below names the function it
mirrors. G2 and S1 are native in `gates` and stay `needs-rollout` here.
This module never imports `mujoco` (`tests/test_newton_static_usd.py` checks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from simsure.core import profiles as P
from simsure.core import static_pure as SP
from simsure.core.criteria import qualname
from simsure.core.static_pure import _G, _na
from simsure.core.findings import Finding

#: a USD joint limit past this (or unauthored) is unlimited (`gates.UNLIMITED`)
UNLIMITED = 1.0e6
#: `canon.SPINNER_RANGE`: the range canon gives an unlimited hinge
SPINNER_RANGE = (0.0, math.pi)
#: subtree masses within this relative band tie for canon's target pick (float32 in USD
#: vs MuJoCo's float64; identical doors are exact ties in both)
MASS_TIE_REL = 1e-6
#: joint kinds
HINGE, SLIDE, FIXED, BALL, FREE, OTHER = "hinge", "slide", "fixed", "ball", "free", "other"
#: where convert_info keeps the axis-fit aspect error (`thresholds.CAVEAT_ASPECT_ERR`)
CAVEAT_KEY = ("axes", "aspect_err")


# --- the asset, read from the USD --------------------------------------------------------
@dataclass
class Shape:
    path: str
    name: str
    body: int                    # 1..nbody; 0 = world (not an object geom)
    collider: bool
    visual: bool
    gtype: int                   # MuJoCo geom type (`static_pure._G`)
    group: int
    size: np.ndarray | None = None      # MuJoCo size convention for a primitive
    verts: np.ndarray | None = None     # mesh: deduplicated vertices, world frame
    faces: np.ndarray | None = None     # mesh: triangles into `verts`
    R: np.ndarray | None = None         # primitive: world rotation (MuJoCo z = its axis)
    p: np.ndarray | None = None         # primitive: world centre


@dataclass
class Joint:
    path: str
    name: str
    kind: str
    parent: int                  # body index, 0 = world
    child: int
    lo: float = -math.inf        # radians (hinge) or metres (slide)
    hi: float = math.inf
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))  # world
    anchor: np.ndarray = field(default_factory=lambda: np.zeros(3))             # world

    @property
    def limited(self) -> bool:
        return max(abs(self.lo), abs(self.hi)) < UNLIMITED


def _rigid(M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R column-convention rotation, t, per-axis scale) of a Gf.Matrix4d (row vectors)."""
    A = np.array(M, float)
    lin, t = A[:3, :3], A[3, :3].copy()
    s = np.linalg.norm(lin, axis=1)
    U, _, Vt = np.linalg.svd(lin / np.maximum(s, 1e-30)[:, None])
    Rrow = U @ Vt
    return Rrow.T, t, s


def _world_pts(M, pts: np.ndarray) -> np.ndarray:
    A = np.array(M, float)
    return pts @ A[:3, :3] + A[3, :3]


def _tris(counts, idx) -> np.ndarray:
    """Fan-triangulate a UsdGeom.Mesh face list."""
    counts = np.asarray(counts, int)
    idx = np.asarray(idx, int)
    if len(counts) and np.all(counts == 3):
        return idx.reshape(-1, 3)
    out, k = [], 0
    for c in counts:
        f = idx[k:k + c]
        out += [(f[0], f[i], f[i + 1]) for i in range(1, c - 1)]
        k += c
    return np.asarray(out, int).reshape(-1, 3)


def _dedupe(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge exact repeated vertices and remap faces (MuJoCo `mjCMesh::RemoveRepeated`)."""
    if not len(v):
        return v, f
    u, inv = np.unique(v, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    return u, (inv[f] if f.size else f)


#: cyclic axis maps: MuJoCo's primitive axis (z) onto the USD prim's `axis` token
_AXIS_PERM = {"Z": np.eye(3), "X": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float),
              "Y": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)}


class UsdAsset:
    """The USD as the static checks need it: bodies (1-based, 0 = world), the joint tree,
    shapes, world poses at rest, and the masses of the Newton model built from it."""

    def __init__(self, usd: str | Path, info: dict | None = None, *, newton: bool = True):
        from pxr import Usd, UsdGeom, UsdPhysics
        self.path = Path(usd)
        self.stage = st = Usd.Stage.Open(str(usd))
        self.info = dict(info or {})
        self.mpu = float(UsdGeom.GetStageMetersPerUnit(st) or 1.0)
        xc = UsdGeom.XformCache()
        prims = [p for p in st.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.body_paths = ["<world>"] + [str(p.GetPath()) for p in prims]
        self.body_names = ["world"] + [p.GetName() for p in prims]
        bid = {p: i for i, p in enumerate(self.body_paths)}
        n = len(self.body_paths)
        self.xmat = np.zeros((n, 3, 3))
        self.xpos = np.zeros((n, 3))
        self.xmat[0] = np.eye(3)
        for i, p in enumerate(prims, 1):
            R, t, _ = _rigid(xc.GetLocalToWorldTransform(p))
            self.xmat[i], self.xpos[i] = R, t * self.mpu

        # --- joints: body0 -> body1; a body with no incoming joint hangs off the world
        self.joints: list[Joint] = []
        self.parent = [0] * n
        self.in_joint: dict[int, Joint] = {}
        for p in st.Traverse():
            if not p.IsA(UsdPhysics.Joint):
                continue
            j = UsdPhysics.Joint(p)
            en = j.GetJointEnabledAttr().Get()
            if en is False:
                continue
            b0 = [str(x) for x in j.GetBody0Rel().GetTargets()]
            b1 = [str(x) for x in j.GetBody1Rel().GetTargets()]
            par, ch = (bid.get(b0[0], 0) if b0 else 0), (bid.get(b1[0], 0) if b1 else 0)
            if ch == 0 and par:
                par, ch = 0, par                 # body1 empty: body0 is the child
            if ch == 0:
                continue
            kind = (HINGE if p.IsA(UsdPhysics.RevoluteJoint) else
                    SLIDE if p.IsA(UsdPhysics.PrismaticJoint) else
                    FIXED if p.IsA(UsdPhysics.FixedJoint) else
                    BALL if p.IsA(UsdPhysics.SphericalJoint) else OTHER)
            # the MJCF name (`gates.mjcf_name`): the record names joints as MuJoCo does
            J = Joint(str(p.GetPath()), p.GetDisplayName() or p.GetName(), kind, par, ch)
            if kind in (HINGE, SLIDE):
                tj = UsdPhysics.RevoluteJoint(p) if kind == HINGE else UsdPhysics.PrismaticJoint(p)
                lo, hi = tj.GetLowerLimitAttr().Get(), tj.GetUpperLimitAttr().Get()
                lo = -math.inf if lo is None or not np.isfinite(lo) else float(lo)
                hi = math.inf if hi is None or not np.isfinite(hi) else float(hi)
                f = math.pi / 180.0 if kind == HINGE else self.mpu
                if abs(lo) < UNLIMITED:
                    lo *= f
                if abs(hi) < UNLIMITED:
                    hi *= f
                J.lo, J.hi = lo, hi
                ax = {"X": 0, "Y": 1, "Z": 2}[str(tj.GetAxisAttr().Get() or "X")]
                pos0 = np.array(j.GetLocalPos0Attr().Get() or (0, 0, 0), float) * self.mpu
                q0 = j.GetLocalRot0Attr().Get()
                Rq = _quat_mat(q0) if q0 is not None else np.eye(3)
                Rb, tb = self.xmat[par], self.xpos[par]
                J.axis = Rb @ Rq[:, ax]
                J.anchor = Rb @ pos0 + tb
            self.joints.append(J)
            if ch not in self.in_joint:
                self.in_joint[ch] = J
                self.parent[ch] = par
        # MuJoCo orders parents before children; keep a topological order for subtrees
        self.children: dict[int, list[int]] = {}
        for b in range(1, n):
            self.children.setdefault(self.parent[b], []).append(b)

        # --- shapes
        self.shapes: list[Shape] = []
        owner_of = {}
        for p in st.Traverse():
            if not p.IsA(UsdGeom.Gprim):
                continue
            q, owner = p, 0
            while q and q.GetPath() != q.GetPath().absoluteRootPath:
                if q.HasAPI(UsdPhysics.RigidBodyAPI):
                    owner = bid[str(q.GetPath())]
                    break
                q = q.GetParent()
            owner_of[str(p.GetPath())] = owner
            col = p.HasAPI(UsdPhysics.CollisionAPI) and \
                UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
            img = UsdGeom.Imageable(p)
            purpose = img.GetPurposeAttr().Get()
            vis_on = img.ComputeVisibility() != UsdGeom.Tokens.invisible
            visual = (not col) and purpose in (None, "default", "render") and vis_on
            if not (col or visual):
                continue
            ga = p.GetAttribute("mjc:group")
            group = int(ga.Get()) if ga and ga.Get() is not None else (
                3 if col and purpose == "guide" else 0)
            sh = self._shape(p, owner, col, visual, group, xc)
            if sh is not None:
                self.shapes.append(sh)

        # --- masses from Newton (what is simulated)
        self.body_mass = np.zeros(n)
        self.body_com = np.zeros((n, 3))
        self.body_inertia = np.zeros((n, 3, 3))
        self.mass_from = "none"
        if newton:
            self._newton_masses(bid)
        self._gbox: dict = {}

    # -- reading
    def _shape(self, p, owner, col, visual, group, xc) -> Shape | None:
        from pxr import UsdGeom
        M = xc.GetLocalToWorldTransform(p)
        if self.mpu != 1.0:
            M = M * _scale_mat(self.mpu)
        name = p.GetName()
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            pts = np.asarray(m.GetPointsAttr().Get() or [], float).reshape(-1, 3)
            if not len(pts):
                return None
            f = _tris(m.GetFaceVertexCountsAttr().Get() or [],
                      m.GetFaceVertexIndicesAttr().Get() or [])
            v, f = _dedupe(_world_pts(M, pts), f)
            return Shape(str(p.GetPath()), name, owner, col, visual, _G.mjGEOM_MESH, group,
                         verts=v, faces=f)
        R, t, s = _rigid(M)
        if p.IsA(UsdGeom.Cube):
            h = 0.5 * float(UsdGeom.Cube(p).GetSizeAttr().Get() or 2.0) * s
            return Shape(str(p.GetPath()), name, owner, col, visual, _G.mjGEOM_BOX, group,
                         size=h, R=R, p=t)
        if p.IsA(UsdGeom.Sphere):
            r = float(UsdGeom.Sphere(p).GetRadiusAttr().Get() or 1.0)
            if np.allclose(s, s[0], rtol=1e-6):
                return Shape(str(p.GetPath()), name, owner, col, visual, _G.mjGEOM_SPHERE,
                             group, size=np.array([r * s[0], 0.0, 0.0]), R=R, p=t)
            return Shape(str(p.GetPath()), name, owner, col, visual, _G.mjGEOM_ELLIPSOID,
                         group, size=r * s, R=R, p=t)
        for cls, gt in ((UsdGeom.Capsule, _G.mjGEOM_CAPSULE),
                        (UsdGeom.Cylinder, _G.mjGEOM_CYLINDER)):
            if p.IsA(cls):
                g = cls(p)
                ax = str(g.GetAxisAttr().Get() or "Z")
                Pm = _AXIS_PERM[ax]                 # MuJoCo frame -> prim frame (columns)
                sm = Pm.T @ s                        # scale along the MuJoCo axes
                r = float(g.GetRadiusAttr().Get() or 0.5) * max(sm[0], sm[1])
                hl = 0.5 * float(g.GetHeightAttr().Get() or 1.0) * sm[2]
                return Shape(str(p.GetPath()), name, owner, col, visual, gt, group,
                             size=np.array([r, hl, 0.0]), R=R @ Pm, p=t)
        if p.IsA(UsdGeom.Plane):
            return Shape(str(p.GetPath()), name, owner, col, visual, _G.mjGEOM_PLANE, group,
                         size=np.zeros(3), R=R, p=t)
        return None

    def _newton_masses(self, bid: dict) -> None:
        import warp as wp

        from simsure.verify.newton import roundtrip as RT
        with wp.ScopedDevice("cpu"):
            b = RT.builder()
            b.add_usd(str(self.path), mesh_maxhullvert=RT.MESH_MAXHULLVERT,
                      load_visual_shapes=False)
            m = b.finalize(device="cpu")
        labels = list(getattr(m, "body_label", None) or getattr(m, "body_key"))
        mass, com, I = m.body_mass.numpy(), m.body_com.numpy(), m.body_inertia.numpy()
        for k, lab in enumerate(labels):
            i = bid.get(str(lab))
            if i is None:
                continue
            self.body_mass[i] = float(mass[k])
            self.body_com[i] = np.asarray(com[k], float)
            self.body_inertia[i] = np.asarray(I[k], float).reshape(3, 3)
        self.mass_from = "newton"

    # -- the `static.asset.Asset` vocabulary
    def bodies(self) -> list[int]:
        return list(range(1, len(self.body_paths)))

    def body_name(self, b: int) -> str:
        return self.body_names[b] if b else "world"

    def roots(self) -> list[int]:
        """`Asset.roots`: bodies hanging off the world (MuJoCo `body_parentid == 0`)."""
        return [b for b in self.bodies() if self.parent[b] == 0]

    def descendants(self, b: int) -> set[int]:
        out, todo = {b}, [b]
        while todo:
            for c in self.children.get(todo.pop(), []):
                if c not in out:
                    out.add(c)
                    todo.append(c)
        return out

    def is_movable(self, b: int) -> bool:
        """`Asset.is_movable`: attached to its parent by a hinge/slide."""
        J = self.in_joint.get(b)
        return J is not None and J.kind in (HINGE, SLIDE)

    def weld_root(self, b: int) -> int:
        """MuJoCo `body_weldid`: walk up while the body has no joint of its own. Canon
        drops the root freejoint, so a root is welded to the world (0) whatever its USD
        joint to the world is."""
        while b:
            if self.parent[b] == 0:
                return 0
            J = self.in_joint.get(b)
            if J is not None and J.kind != FIXED:
                return b
            b = self.parent[b]
        return 0

    def collision_geoms(self, b: int | None = None) -> list[int]:
        return [i for i, s in enumerate(self.shapes)
                if s.collider and s.body > 0 and s.gtype != _G.mjGEOM_PLANE
                and (b is None or s.body == b)]

    def visual_geoms(self) -> list[int]:
        return [i for i, s in enumerate(self.shapes) if s.visual and not s.collider]

    def geom_points_world(self, g: int) -> np.ndarray:
        """`Asset.geom_points_world`: mesh vertices, or a primitive's local-AABB corners."""
        s = self.shapes[g]
        if s.gtype == _G.mjGEOM_MESH:
            return s.verts
        h = _prim_half(s.gtype, s.size)
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        return s.p + (signs * h) @ s.R.T

    def geom_aabb_world(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        if g not in self._gbox:
            pts = self.geom_points_world(g)
            self._gbox[g] = (pts.min(axis=0), pts.max(axis=0))
        return self._gbox[g]

    def body_aabb(self, b: int):
        gs = self.collision_geoms(b)
        if not gs:
            return None
        los, his = zip(*(self.geom_aabb_world(g) for g in gs))
        return np.min(los, axis=0), np.max(his, axis=0)

    def body_aabb_local(self, b: int):
        """`Asset.body_aabb_local`: the body's colliders boxed in its own frame."""
        gs = self.collision_geoms(b)
        if not gs:
            return None
        pts = np.vstack([self.geom_points_world(g) for g in gs])
        loc = (pts - self.xpos[b]) @ self.xmat[b]
        return loc.min(axis=0), loc.max(axis=0)

    def body_extents_local(self, b: int):
        box = self.body_aabb_local(b)
        return None if box is None else box[1] - box[0]

    def collider_volume(self, b: int) -> float:
        box = self.body_aabb(b)
        return 0.0 if box is None else float(np.prod(np.maximum(box[1] - box[0], 1e-6)))

    def subtree_mass(self, b: int) -> float:
        return float(sum(self.body_mass[c] for c in self.descendants(b)))

    def moving_joint(self, b: int) -> str | None:
        """`static.mesh._moving_joint`: the hinge/slide nearest above ``b``."""
        while b:
            J = self.in_joint.get(b)
            if J is not None and J.kind in (HINGE, SLIDE):
                return J.name
            b = self.parent[b]
        return None


def _quat_mat(q) -> np.ndarray:
    """Gf.Quat (real, imaginary) -> column-convention rotation."""
    w = float(q.GetReal())
    x, y, z = (float(c) for c in q.GetImaginary())
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _scale_mat(k: float):
    from pxr import Gf
    return Gf.Matrix4d(Gf.Vec4d(k, k, k, 1.0))


def _prim_half(gtype: int, size: np.ndarray) -> np.ndarray:
    """MuJoCo's `geom_aabb` half-sizes of a primitive (`mjCGeom::ComputeAABB`)."""
    r, h = float(size[0]), float(size[1])
    if gtype == _G.mjGEOM_BOX or gtype == _G.mjGEOM_ELLIPSOID:
        return np.asarray(size[:3], float)
    if gtype == _G.mjGEOM_SPHERE:
        return np.array([r, r, r])
    if gtype == _G.mjGEOM_CAPSULE:
        return np.array([r, r, h + r])
    if gtype == _G.mjGEOM_CYLINDER:
        return np.array([r, r, h])
    return np.zeros(3)


# --- what canon did to the model before the reference gated it --------------------------
def canon_target(a: UsdAsset) -> Joint | None:
    """`canon.canonicalise`'s `j_target`: hinge/slide joints sorted by (spinner, -subtree
    mass, MJCF order); a spinner is an unlimited hinge. USD traversal order is the MJCF
    order (the converter nests bodies as the MJCF does)."""
    rows = [(k, J) for k, J in enumerate(a.joints) if J.kind in (HINGE, SLIDE)]
    if not rows:
        return None
    mass = {k: a.subtree_mass(J.child) for k, J in rows}
    top = max(mass.values()) or 1.0

    def key(kj):
        k, J = kj
        # tie band: quantise the mass so float32 noise cannot reorder equal doors
        q = round(mass[k] / (top * MASS_TIE_REL)) if top > 0 else 0
        return (J.kind == HINGE and not J.limited, -q, k)
    return sorted(rows, key=key)[0][1]


def canon_range(J: Joint) -> tuple[float, float]:
    """(closed, open) of the canon joint, in the USD joint's own coordinate: canon limits an
    unlimited hinge to [0, pi], flips a one-sided [lo, 0] to [0, -lo] (so closed = 0, open
    = lo here), and `sim.cavity.Joint` reads an unlimited slide as (0, pi/2)."""
    if not J.limited:
        return SPINNER_RANGE if J.kind == HINGE else (0.0, math.pi / 2)
    if J.hi <= 1e-12 and J.lo < 0:
        return 0.0, J.lo
    return J.lo, J.hi


def ship_info(a: UsdAsset, info: dict | None, target: Joint | None) -> dict:
    """The `convert_info.json` canon writes for the canonical model the reference gated: canon's own
    fields + the object-prior fields copied from the source info (`info_from`)."""
    from simsure.priors import reader as OP
    src = dict(info or {})
    prior = {k: src.get(k) for k in OP.convert_info_fields(None) if k in src}
    roots = a.roots()
    out = {"carcass_body": a.body_name(roots[0]) if len(roots) == 1 else None,
           "n_articulations": sum(1 for J in a.joints if J.kind in (HINGE, SLIDE)),
           "total_mass_kg": float(a.body_mass[1:].sum()), **prior}
    if target is not None:
        out.update({"target_joint": target.name, "target_body": a.body_name(target.child),
                    "target_joint_type": target.kind, "leaf_spinner":
                    target.kind == HINGE and not target.limited})
    return out


def select_profile_usd(usd_or_stage, info: dict | None) -> str:
    """`profiles.select_profile` on a USD: articulated = a hinge/slide joint exists (canon
    sets `target_joint` iff one does); grounding from the info's prior fields."""
    from pxr import Usd, UsdPhysics
    st = usd_or_stage if isinstance(usd_or_stage, Usd.Stage) else Usd.Stage.Open(str(usd_or_stage))
    art = any((p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint))
              and UsdPhysics.Joint(p).GetJointEnabledAttr().Get() is not False
              for p in st.Traverse())
    return P.read_axes(dict(info or {}), articulated=art).profile


# --- the checks ------------------------------------------------------------------------
def check_a1_tree(a: UsdAsset) -> Finding:
    """`static.tree.check_a1_tree`: one root, URDF-able joints (ball/D6 are not)."""
    roots = a.roots()
    bad = {J.name: ("ball (no URDF equivalent)" if J.kind == BALL else
                    "generic D6 joint (no URDF equivalent)")
           for J in a.joints if J.kind in (BALL, OTHER)}
    detail: dict[str, Any] = {
        "n_bodies": len(a.bodies()), "n_roots": len(roots),
        "roots": [a.body_name(b) for b in roots],
        "n_joints": sum(1 for J in a.joints if J.kind != FIXED and J.parent != 0),
        "n_equality_constraints": 0,
        "movable_links": [a.body_name(b) for b in a.bodies() if a.is_movable(b)]}
    if bad:
        detail["unexportable_joints"] = bad
    passed = len(roots) == 1 and not bad
    if len(roots) != 1:
        detail["failure"] = ("no root body" if not roots else
                             f"{len(roots)} disconnected root bodies — this file holds "
                             "more than one object")
    return Finding("A1_tree", passed, float(len(roots)), None, None, detail=detail)


def check_a1b_hierarchy(a: UsdAsset, info: dict) -> Finding:
    """`static.tree.check_a1b_hierarchy` (diagnostic)."""
    roots = a.roots()
    if len(roots) != 1:
        return _na("A1b_hierarchy", "needs exactly one root body (see A1_tree)")
    root = roots[0]
    boxes: dict[int, list] = {}
    for b in a.bodies():
        box = a.body_aabb(b)
        if box is not None:
            g = _leaf_root(a, b)
            boxes.setdefault(root if g == 0 else g, []).append(box)
    if not boxes:
        return _na("A1b_hierarchy", "no collision geometry to weigh the hierarchy")
    vols = {g: float(np.prod(np.maximum(np.max([h for _, h in bs], axis=0)
                                        - np.min([l for l, _ in bs], axis=0), 1e-6)))
            for g, bs in boxes.items()}
    biggest = max(vols, key=lambda g: vols[g])
    ratio = vols[biggest] / (vols.get(root) or 1e-9)
    J = a.in_joint.get(root)
    detail: dict[str, Any] = {
        "root": a.body_name(root),
        "base_attachment": "free" if J is None or J.kind == FREE else "welded",
        "largest_body": a.body_name(biggest),
        "largest_over_root_volume": round(float(ratio), 2)}
    failures = []
    if biggest != root and ratio > SP.INVERTED_VOL_RATIO:
        failures.append(f"INVERTED: {a.body_name(biggest)} is {ratio:.1f}x the root's "
                        "collider volume and hangs off a movable joint — the carcass is the leaf")
    names = {a.body_name(b): b for b in a.bodies()}
    carc, targ = names.get(info.get("carcass_body") or ""), names.get(info.get("target_body") or "")
    if carc is not None and targ is not None:
        detail["declared_carcass"], detail["declared_target"] = a.body_name(carc), a.body_name(targ)
        if targ == carc:
            failures.append("carcass_body and target_body are the same body")
        elif carc in a.descendants(targ):
            failures.append(f"INVERTED: declared carcass {a.body_name(carc)} is a descendant "
                            f"of the moving {a.body_name(targ)}")
        elif targ not in a.descendants(carc):
            failures.append(f"target {a.body_name(targ)} is not under the carcass "
                            f"{a.body_name(carc)} — the joint is on an unrelated branch")
    if failures:
        detail["failures"] = failures
    return Finding("A1b_hierarchy", not failures, round(float(ratio), 3), None, None,
                   detail=detail)


def _leaf_root(a: UsdAsset, b: int) -> int:
    """`static.mass._weld_root`: nearest self-or-ancestor on a hinge/slide (0 = none)."""
    while b > 0:
        if a.is_movable(b):
            return b
        b = a.parent[b]
    return b


def check_a7_attachment(a: UsdAsset) -> Finding:
    """`static.tree.check_a7_attachment`, per weld composite (`body_weldid` = `weld_root`)."""
    groups: dict[int, list[int]] = {}
    for b in a.bodies():
        groups.setdefault(a.weld_root(b), []).append(b)
    bgeoms = {b: a.collision_geoms(b) for b in a.bodies()}
    cgeoms = {w: [g for b in bs for g in bgeoms[b]] for w, bs in groups.items()}

    def _cbox(w):
        gs = cgeoms.get(w) or []
        if not gs:
            return None
        los, his = zip(*(a.geom_aabb_world(g) for g in gs))
        return np.min(los, axis=0), np.max(his, axis=0)

    detached, orphans, massive_no_collider, welded_mass = {}, {}, {}, {}
    for w, members in groups.items():
        gs = cgeoms[w]
        mass = sum(float(a.body_mass[b]) for b in members)
        if mass > 1e-6 and not gs:
            massive_no_collider[a.body_name(w) if w else "world"] = round(mass, 3)
        elif gs:
            for b in members:
                mb = float(a.body_mass[b])
                if mb > 1e-6 and not bgeoms[b]:
                    welded_mass[a.body_name(b)] = round(mb, 3)
        if not gs:
            continue
        box = _cbox(w)
        diag = float(np.linalg.norm(box[1] - box[0]))
        tol = max(SP.DETACH_TOL_M, 0.05 * diag)
        if w and a.is_movable(w):
            pw = a.weld_root(a.parent[w])
            pbox = _cbox(pw)
            if pbox is not None:
                gap = SP._aabb_gap(box, pbox)
                if gap > tol:
                    detached[a.body_name(w)] = {
                        "gap_mm": round(gap * 1000, 1), "tol_mm": round(tol * 1000, 1),
                        "parent": a.body_name(pw) if pw else "world"}
        boxes = [a.geom_aabb_world(g) for g in gs]
        vols = [float(np.prod(np.maximum(hi - lo, 1e-9))) for lo, hi in boxes]
        clusters = SP._clusters(boxes, tol=0.005)
        if len(clusters) > 1:
            total = sum(vols) or 1e-9
            ranked = sorted(clusters, key=lambda idx: -sum(vols[i] for i in idx))
            stray = [g for g in ranked[1:]
                     if sum(vols[i] for i in g) / total > SP.ORPHAN_VOL_FRAC]
            if stray:
                orphans[a.body_name(w) if w else "world"] = {
                    "n_clusters": len(clusters),
                    "stray_volume_frac": round(sum(sum(vols[i] for i in g) for g in stray)
                                               / total, 3),
                    "stray_geoms": [a.shapes[gs[i]].name for g in stray for i in g][:6]}
    detail: dict[str, Any] = {"n_bodies_checked": len(a.bodies()),
                              "n_composites_checked": len(groups)}
    if detached:
        detail["detached_links"] = detached
    if massive_no_collider:
        detail["mass_without_collider"] = massive_no_collider
    if welded_mass:
        detail["mass_on_welded_body"] = welded_mass
    if orphans:
        detail["disconnected_geometry"] = orphans
    passed = not detached and not massive_no_collider
    return Finding("A7_attachment", passed, float(len(detached)), None, None, detail=detail)


def check_g3_collision_split(a: UsdAsset) -> Finding:
    """`static.mesh.check_g3_collision_split`: colliders exist; no group-2 (visual) mesh
    takes part in contact. Group = `mjc:group`; unauthored, a guide-purpose collider is 3."""
    col, vis = a.collision_geoms(), a.visual_geoms()
    if not col:
        return Finding("G3_collider_split", False, 0.0, None, None,
                       detail={"failure": "no contacting geometry — the asset is a ghost",
                               "n_geoms": len(a.shapes)})
    sh = a.shapes
    unsplit = [sh[g].name for g in col if sh[g].group == 2 and sh[g].gtype == _G.mjGEOM_MESH]
    synth = [sh[g].name for g in col if sh[g].group == 2 and sh[g].gtype != _G.mjGEOM_MESH]
    detail: dict[str, Any] = {
        "n_collision_geoms": len(col), "n_visual_geoms": len(vis),
        "collision_groups": sorted({sh[g].group for g in col}),
        "n_mesh_colliders": sum(1 for g in col if sh[g].gtype == _G.mjGEOM_MESH)}
    if synth:
        detail["visual_primitives_colliding"] = synth[:10]
    if unsplit:
        detail["visual_meshes_colliding"] = unsplit[:10]
        detail["failure"] = ("group-2 (visual) MESH geoms take part in contact — the "
                             "collision/visual split was not applied, so contact runs "
                             "against the render mesh")
    if not vis:
        detail["note"] = "no separate visual geometry (colliders are the visuals)"
    return Finding("G3_collider_split", not unsplit, float(len(col)), None, None, detail=detail)


def check_g5_budget(a: UsdAsset) -> Finding:
    """`static.mesh.check_g5_budget` (diagnostic): <= MAX_HULL_TRIS triangles per hull."""
    per_body: dict[str, int] = {}
    tris, n_prim = [], 0
    for g in a.collision_geoms():
        s = a.shapes[g]
        bn = a.body_name(s.body)
        per_body[bn] = per_body.get(bn, 0) + 1
        if s.gtype == _G.mjGEOM_MESH:
            tris.append((s.name, int(len(s.faces))))
        else:
            n_prim += 1
    if not tris and not n_prim:
        return _na("G5_collider_budget", "no collision geometry")
    over = {n: t for n, t in tris if t > SP.MAX_HULL_TRIS}
    worst = max(tris, key=lambda kv: kv[1], default=("-", 0))
    detail = {"n_collision_geoms": len(tris) + n_prim, "n_primitive_geoms": n_prim,
              "hulls_per_body": per_body, "max_hull_tris": worst[1], "worst_hull": worst[0],
              "total_collision_tris": int(sum(t for _, t in tris)), "budget": SP.MAX_HULL_TRIS}
    if over:
        detail["over_budget"] = dict(sorted(over.items(), key=lambda kv: -kv[1])[:10])
        detail["n_over_budget"] = len(over)
    return Finding("G5_collider_budget", not over, float(worst[1]), None, None, detail=detail)


def check_g7_hygiene(a: UsdAsset) -> Finding:
    """`static.mesh.check_g7_hygiene`: orphaned vertices, wafer hulls (`static_pure.is_wafer`:
    hard 0.1 mm, or < 0.5 mm and < 0.2 % of the object diagonal), duplicated shells. One reading per mesh
    prim: MuJoCo reads one per mesh asset, which only changes counts where geoms share an
    asset, never the verdict."""
    sh = a.shapes
    cg = a.collision_geoms()
    mids = [g for g in cg if sh[g].gtype == _G.mjGEOM_MESH]
    prims = [g for g in cg if sh[g].gtype in SP.PRIMITIVE_COLLIDERS]
    if not mids and not prims:
        return _na("G7_hygiene", "no mesh or primitive colliders")
    boxes = [a.geom_aabb_world(g) for g in cg]
    obj_diag = float(np.linalg.norm(np.max([b[1] for b in boxes], axis=0)
                                    - np.min([b[0] for b in boxes], axis=0))) if boxes else 0.0
    rel_floor = SP.WAFER_REL_FRAC * obj_diag
    degenerate, orphaned, thin = {}, {}, {}
    thinnest = (None, float("inf"))
    for g in mids:
        v, f, nm = sh[g].verts, sh[g].faces, sh[g].name
        if f.size:
            e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
            bad = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1) < SP.DEGENERATE_FACE_AREA
            if int(np.count_nonzero(bad)):
                degenerate[nm] = int(np.count_nonzero(bad))
                lost = set(f.ravel().tolist()) - set(f[~bad].ravel().tolist())
                if lost:
                    orphaned[nm] = len(lost)
        if len(v) >= 4:
            c = v - v.mean(axis=0)
            _, _, vt = np.linalg.svd(c, full_matrices=False)
            t = float(np.ptp(c @ vt.T, axis=0).min())
            if t < thinnest[1]:
                thinnest = (nm, t)
            if SP.is_wafer(t, rel_floor):
                thin[nm] = round(t * 1000, 3)
    for g in prims:
        t = SP.primitive_thickness(sh[g].gtype, sh[g].size)
        if t < thinnest[1]:
            thinnest = (sh[g].name, t)
        if SP.is_wafer(t, rel_floor):
            thin[sh[g].name] = round(t * 1000, 3)
    dup: list[list[str]] = []
    by_body: dict[int, list[int]] = {}
    for g in mids + prims:
        by_body.setdefault(sh[g].body, []).append(g)
    for gs in by_body.values():
        sig: dict[tuple, list[int]] = {}
        for g in gs:
            lo, hi = a.geom_aabb_world(g)
            key = ((("prim", int(sh[g].gtype)) if g in prims else int(len(sh[g].verts))),
                   *np.round((lo + hi) * 0.5, 5), *np.round(hi - lo, 5))
            sig.setdefault(key, []).append(g)
        dup += [[sh[g].name for g in v] for v in sig.values() if len(v) > 1]
    detail: dict[str, Any] = {
        "n_collision_meshes": len(mids), "n_collision_primitives": len(prims),
        "thinnest_hull_mm": round(thinnest[1] * 1000, 3), "thinnest_hull": thinnest[0],
        "n_wafer_hulls": len(thin), "n_degenerate_meshes": len(degenerate),
        "n_orphaned_meshes": len(orphaned), "n_duplicate_shells": len(dup),
        "object_diagonal_m": round(obj_diag, 4),
        "wafer_floor_mm": SP.wafer_floor_mm(rel_floor),
        "wafer_hard_floor_mm": SP.WAFER_HARD_FLOOR_M * 1000,
        "wafer_rel_frac": SP.WAFER_REL_FRAC,
        "thickness_floor_mm": SP.MIN_HULL_THICKNESS_M * 1000}
    if degenerate:
        detail["degenerate_faces"] = dict(sorted(degenerate.items(), key=lambda kv: -kv[1])[:10])
        detail["degenerate_faces_gating"] = False
    if orphaned:
        detail["orphaned_vertices"] = dict(sorted(orphaned.items(), key=lambda kv: -kv[1])[:10])
    if thin:
        detail["wafer_hulls_mm"] = dict(sorted(thin.items(), key=lambda kv: kv[1])[:10])
        geom_of = {}
        for g in mids + prims:
            geom_of.setdefault(sh[g].name, g)
        wb: dict[str, dict] = {}
        for nm, t_mm in thin.items():
            b = sh[geom_of[nm]].body
            row = wb.setdefault(a.body_name(b), {"n": 0, "min_mm": t_mm,
                                                 "joint": a.moving_joint(b)})
            row["n"] += 1
            row["min_mm"] = min(row["min_mm"], t_mm)
        detail["wafer_bodies"] = wb
        detail["wafer_joints"] = sorted({r["joint"] for r in wb.values() if r["joint"]})
        detail["wafer_on_carcass"] = sum(r["n"] for r in wb.values() if not r["joint"])
        detail["wafer_min_mm"] = min(thin.values())
    if dup:
        detail["duplicate_shells"] = dup[:10]
    passed = not orphaned and not thin and not dup
    return Finding("G7_hygiene", passed, float(len(orphaned) + len(thin) + len(dup)),
                   None, None, detail=detail)


def check_m1_scale(a: UsdAsset, info: dict) -> Finding:
    """`static.mesh.check_m1_scale`: longest side of the world collider box in band, or
    in the wider band a size prior confirms (`static_pure.m1_finding`)."""
    gs = a.collision_geoms()
    if not gs:
        return _na("M1_scale", "no collision geometry")
    los, his = zip(*(a.geom_aabb_world(g) for g in gs))
    ext = np.max(his, axis=0) - np.min(los, axis=0)
    return SP.m1_finding(ext, info, lambda: plausibility_measures(a, info))


def _visual_mass(a: UsdAsset) -> dict[str, float]:
    """Per body, the mass authored on its visual prims: MassAPI mass, else density x the
    prim's volume (the geom mass `static.mass._mass_without_visuals` zeroes)."""
    from pxr import UsdPhysics
    out: dict[str, float] = {}
    for g in a.visual_geoms():
        s = a.shapes[g]
        p = a.stage.GetPrimAtPath(s.path)
        if not s.body or not p.HasAPI(UsdPhysics.MassAPI):
            continue
        ma = UsdPhysics.MassAPI(p)
        m = float(ma.GetMassAttr().Get() or 0.0)
        if m <= 0:
            m = float(ma.GetDensityAttr().Get() or 0.0) * _volume(s)
        if m > 0:
            nm = a.body_name(s.body)
            out[nm] = out.get(nm, 0.0) + m
    return out


def _volume(s: Shape) -> float:
    if s.gtype == _G.mjGEOM_MESH:
        try:
            from scipy.spatial import ConvexHull
            return float(ConvexHull(s.verts).volume)
        except Exception:                                            # noqa: BLE001
            return 0.0
    r, h = float(s.size[0]), float(s.size[1])
    if s.gtype == _G.mjGEOM_BOX:
        return float(8 * np.prod(s.size[:3]))
    if s.gtype == _G.mjGEOM_SPHERE:
        return 4 / 3 * math.pi * r ** 3
    if s.gtype == _G.mjGEOM_ELLIPSOID:
        return 4 / 3 * math.pi * float(np.prod(s.size[:3]))
    if s.gtype == _G.mjGEOM_CYLINDER:
        return math.pi * r * r * 2 * h
    if s.gtype == _G.mjGEOM_CAPSULE:
        return math.pi * r * r * 2 * h + 4 / 3 * math.pi * r ** 3
    return 0.0


def check_m2_mass(a: UsdAsset) -> Finding:
    """`static.mass.check_m2_mass`: no body heavier than a solid block of the densest
    material in its own box (`materials.mass_bracket`), and visual geometry weighs
    nothing (body mass vs its colliders' mass, `_visual_mass_leak`)."""
    from simsure.core.materials import mass_bracket
    exact, masses, impossible = {}, {}, {}
    for b in a.bodies():
        mass, nm = float(a.body_mass[b]), a.body_name(b)
        exact[nm] = mass
        masses[nm] = round(mass, 6)
        ext = a.body_extents_local(b)
        if ext is None:
            continue
        _lo, hi = mass_bracket(ext)
        if mass > hi:
            impossible[nm] = {"mass_kg": float(f"{mass:.6g}"), "ceiling_kg": float(f"{hi:.6g}"),
                              "over_by": float(f"{mass / hi:.4g}"),
                              "bbox_m": [float(f"{x:.4g}") for x in ext],
                              "how": "heavier than a solid block of the densest material"}
    detail: dict[str, Any] = {"body_masses_kg": masses,
                              "total_mass_kg": round(float(sum(exact.values())), 3)}
    if impossible:
        detail["physically_impossible"] = impossible
    # `_visual_mass_leak`: what the visual prims weigh. The converter writes each MJCF
    # geom's mass/density onto its prim (MassAPI) and bakes the compiled body mass onto a
    # body whose geoms carry mass, so a visual geom with mass shows as a MassAPI mass or
    # density on a non-collider prim; UsdPhysics counts it only where the body mass is
    # authored (else mass accumulates from colliders alone). Body mass vs its colliders is
    # not the test: an explicit `<inertial>` is authored on the body too (some sources do
    # this) and its colliders may weigh anything.
    vis = _visual_mass(a)
    authored = _authored_body_mass(a)
    leak = {}
    for nm, real in exact.items():
        v = vis.get(nm, 0.0)
        if nm not in authored or v <= 0:
            continue
        c = max(real - v, 0.0)
        if real > c * (1.0 + SP.VISUAL_LEAK_FRAC) + SP.VISUAL_LEAK_ABS_KG:
            leak[nm] = {"with_visuals_kg": float(f"{real:.6g}"),
                        "colliders_only_kg": float(f"{c:.6g}"),
                        "over_by": float(f"{real / max(c, 1e-30):.4g}")}
    detail["visual_mass_check"] = "ok" if not leak else "LEAKING"
    if leak:
        detail["visual_geoms_carry_mass"] = leak
        detail["note"] = ("visual meshes are contributing mass — set mass=0 or "
                          "density=0 on non-contacting geoms")
    return Finding("M2_mass", not impossible and not leak, detail["total_mass_kg"], None, None,
                   detail=detail)


def _authored_body_mass(a: UsdAsset) -> set[str]:
    """Bodies whose mass is authored on the body prim (MassAPI mass > 0)."""
    from pxr import UsdPhysics
    out = set()
    for b in a.bodies():
        p = a.stage.GetPrimAtPath(a.body_paths[b])
        if p.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(p).GetMassAttr().Get()
            if m:
                out.add(a.body_name(b))
    return out


def check_m3_inertia(a: UsdAsset) -> Finding:
    """`static.mass.check_m3_inertia` (diagnostic): positive principal moments, triangle
    inequality, CoM inside the body's own collider box (+ COM_PAD_FRAC)."""
    non_positive, triangle, com_outside = {}, {}, {}
    n = 0
    for b in a.bodies():
        if float(a.body_mass[b]) <= 1e-9:
            continue
        n += 1
        nm = a.body_name(b)
        I = np.linalg.eigvalsh(a.body_inertia[b])
        if not np.all(np.isfinite(I)) or np.any(I <= 0):
            non_positive[nm] = [round(float(x), 9) for x in I]
            continue
        i1, i2, i3 = sorted(I)
        if i1 + i2 < i3 * (1 - 1e-6):
            triangle[nm] = [round(float(x), 9) for x in sorted(I)]
        box = a.body_aabb_local(b)
        if box is not None:
            com = a.body_com[b]
            pad = SP.COM_PAD_FRAC * (box[1] - box[0]) + 1e-6
            if np.any(com < box[0] - pad) or np.any(com > box[1] + pad):
                com_outside[nm] = {"com": [round(float(x), 4) for x in com],
                                   "box_lo": [round(float(x), 4) for x in box[0]],
                                   "box_hi": [round(float(x), 4) for x in box[1]],
                                   "frame": "body"}
    detail: dict[str, Any] = {"n_dynamic_bodies": n}
    if non_positive:
        detail["non_positive_inertia"] = non_positive
    if triangle:
        detail["triangle_inequality_violated"] = triangle
    if com_outside:
        detail["com_outside_body"] = com_outside
    passed = not (non_positive or triangle or com_outside)
    return Finding("M3_inertia", passed, float(len(non_positive) + len(triangle) + len(com_outside)),
                   None, None, detail=detail)


def check_m4_materials(a: UsdAsset) -> Finding:
    """`static.mass.check_m4_materials` reads `part_materials.json` beside the MJCF; the
    canonical model the reference gates has none, so it is n/a there too (diagnostic)."""
    # TODO(hack): M4 is a fixed n/a, never measured on a USD — the reference (the canonical
    # model) has no part_materials.json either, so this matches it — real fix: read the
    # export's part annotation and compare the USD's physics materials — unblock: M4
    # becomes gating, or the release includes part_materials.json beside model.usdc
    return _na("M4_materials", "asset has no part_materials.json")


def plausibility_measures(a: UsdAsset, info: dict) -> dict | None:
    """`static.mass.plausibility_measures` on the USD (size from the visual box)."""
    from simsure.core import thresholds as TH
    gs = a.collision_geoms()
    if not gs:
        return None
    los, his = zip(*(a.geom_aabb_world(g) for g in gs))
    col_ext = np.max(his, axis=0) - np.min(los, axis=0)
    vs = [g for g in a.visual_geoms() if a.shapes[g].gtype != _G.mjGEOM_PLANE]
    if vs:
        vlo, vhi = zip(*(a.geom_aabb_world(g) for g in vs))
        ext, size_from = np.max(vhi, axis=0) - np.min(vlo, axis=0), "visual"
    else:
        ext, size_from = col_ext, "collider"
    floor = TH.M3P_EXTENT_FLOOR_FRAC * float(ext.max())
    vol = float(np.prod(np.maximum(ext, floor)))
    total = float(sum(float(a.body_mass[b]) for b in a.bodies()))
    worst = None
    for b in a.bodies():
        e = a.body_extents_local(b)
        mass = float(a.body_mass[b])
        if e is None or mass <= 0 or float(e.max()) <= 0:
            continue
        v = float(np.prod(np.maximum(e, TH.M3P_EXTENT_FLOOR_FRAC * float(e.max()))))
        rho_b = mass / v
        cap = TH.M3P_BODY_CEILING_FACTOR * TH.m3p_rho_max(v ** (1.0 / 3.0))
        if worst is None or rho_b / cap > worst["over"]:
            worst = {"name": a.body_name(b), "mass_kg": mass, "bbox_m": [float(x) for x in e],
                     "density": rho_b, "ceiling": cap, "over": rho_b / cap}
    out: dict[str, Any] = {
        "size_from": size_from, "extents_m": [float(x) for x in ext],
        "collider_extents_m": [float(x) for x in col_ext], "height_m": float(ext[2]),
        "largest_m": float(ext.max()),
        "collider_over_visual": float(col_ext.max()) / max(float(ext.max()), 1e-9),
        "total_mass_kg": total, "bulk_density": total / vol if vol > 0 else float("nan"),
        "cube_side_m": vol ** (1.0 / 3.0),
        "bulk_density_ceiling": TH.m3p_rho_max(vol ** (1.0 / 3.0))}
    if worst is not None:
        out["worst_body"] = worst
    # `static.mass._prior_size` with no object_prior.json beside the canonical model: the
    # height the converter recorded, plus the declared box, when its info carries them
    size, src = SP.prior_size(None, "arg", info, ext)
    return SP.add_prior_ratios(out, size, src)


def check_m5_plausible(a: UsdAsset, info: dict) -> Finding:
    """`static.mass.check_m5_plausible`: the measures above, judged by `m5_finding`."""
    mz = plausibility_measures(a, info)
    if mz is None:
        return _na("M5_plausible", "no collision geometry")
    return SP.m5_finding(mz)


class _CavityJoint:
    """Duck-typed `sim.cavity.Joint` for `sim.cavity._cavity`: the target joint's leaf
    subtree posed rigidly about its axis, every other joint at rest (qpos 0). `vis` are
    the visual meshes in their body frame (canon's `meshes/<geom>_vis.obj`), else the mesh
    colliders (a build where the visual mesh is the collider)."""

    def __init__(self, a: UsdAsset, J: Joint):
        import trimesh
        self.a, self.J = a, J
        self.lo, self.hi = canon_range(J)
        self.leaf_b = a.descendants(J.child)
        cg = a.collision_geoms()
        self.leaf_g = [g for g in cg if a.shapes[g].body in self.leaf_b]
        self.carc_g = [g for g in cg if a.shapes[g].body not in self.leaf_b]
        self._rest = {g: _surface(a.shapes[g]) for g in cg}
        n = len(a.body_paths)
        self.d = type("D", (), {})()
        self.d.xmat = np.zeros((n, 9))
        self.d.xpos = np.zeros((n, 3))

        def body_mesh(s: Shape) -> trimesh.Trimesh | None:
            if s.gtype == _G.mjGEOM_MESH:
                loc = (s.verts - a.xpos[s.body]) @ a.xmat[s.body]
                return trimesh.Trimesh(loc, s.faces, process=False)
            return None

        vis = [(body_mesh(a.shapes[g]), a.shapes[g].body) for g in a.visual_geoms()
               if a.shapes[g].body > 0]
        vis += [(_prim_trimesh(a, a.shapes[g]), a.shapes[g].body) for g in a.visual_geoms()
                if a.shapes[g].body > 0 and a.shapes[g].gtype != _G.mjGEOM_MESH]
        self.vis = [(t, b) for t, b in vis if t is not None and len(t.faces)]
        if not self.vis:
            self.vis = [(body_mesh(a.shapes[g]), a.shapes[g].body)
                        for g in self.carc_g + self.leaf_g
                        if a.shapes[g].gtype == _G.mjGEOM_MESH]
        self.pose(self.lo)

    def _T(self, q: float) -> tuple[np.ndarray, np.ndarray]:
        """World motion of the leaf at joint coordinate q: x -> R x + t."""
        J, k = self.J, np.asarray(self.J.axis, float)
        k = k / (np.linalg.norm(k) or 1.0)
        if J.kind == SLIDE:
            return np.eye(3), k * q
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K
        return R, J.anchor - R @ J.anchor

    def pose(self, q: float) -> None:
        R, t = self._T(q)
        self._R, self._t = R, t
        for b in range(len(self.a.body_paths)):
            Rb, xb = self.a.xmat[b], self.a.xpos[b]
            if b in self.leaf_b:
                Rb, xb = R @ Rb, R @ xb + t
            self.d.xmat[b], self.d.xpos[b] = Rb.reshape(9), xb

    def world(self, g: int) -> np.ndarray:
        v = self._rest[g]
        if self.a.shapes[g].body in self.leaf_b:
            return v @ self._R.T + self._t
        return v


def _surface(s: Shape) -> np.ndarray:
    """A collider's points in world at rest: mesh vertices; a primitive's surface sample
    (`primitive_points`). `sim.cavity.Joint.world` reads `mesh_vert` at `geom_dataid`,
    which for a primitive is index -1 (the last mesh's vertices). That is not reproduced."""
    if s.gtype == _G.mjGEOM_MESH:
        return s.verts
    return s.p + SP.primitive_points(s.gtype, s.size) @ s.R.T


def _prim_trimesh(a: UsdAsset, s: Shape):
    """A primitive visual as a body-frame trimesh (canon `_body_frame_mesh`)."""
    import trimesh
    if s.gtype == _G.mjGEOM_BOX:
        t = trimesh.creation.box(extents=2 * np.asarray(s.size[:3]))
    elif s.gtype == _G.mjGEOM_SPHERE:
        t = trimesh.creation.icosphere(subdivisions=3, radius=float(s.size[0]))
    elif s.gtype == _G.mjGEOM_CYLINDER:
        t = trimesh.creation.cylinder(radius=float(s.size[0]), height=2 * float(s.size[1]),
                                      sections=32)
    elif s.gtype == _G.mjGEOM_CAPSULE:
        t = trimesh.creation.capsule(radius=float(s.size[0]), height=2 * float(s.size[1]),
                                     count=[16, 16])
    elif s.gtype == _G.mjGEOM_ELLIPSOID:
        t = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        t.apply_scale(np.asarray(s.size[:3]))
    else:
        return None
    w = np.asarray(t.vertices) @ s.R.T + s.p
    loc = (w - a.xpos[s.body]) @ a.xmat[s.body]
    return trimesh.Trimesh(loc, np.asarray(t.faces), process=False)


def check_g4_cavity(a: UsdAsset, target: Joint | None) -> Finding:
    """`static.cavity.check_g4_cavity`: `sim.cavity._cavity` on the canon target joint."""
    if target is None:
        return _na("G4_cavity", "no target joint, so no cavity to expose")
    if not a.collision_geoms():
        return _na("G4_cavity", "no collision geometry, so nothing can fill a cavity (G3 fails it)")
    from simsure.sim import cavity
    cj = _CavityJoint(a, target)
    if not cj.vis:
        return _na("G4_cavity", "no mesh geometry to voxelise (primitive-only model)")
    r = cavity._cavity(cj)[0]
    return Finding("G4_cavity", not r["lost"], float(r["fill"] or 0.0), None, None, detail=r)


# --- the record --------------------------------------------------------------------------
def run_checks(a: UsdAsset, info: dict, target: Joint | None) -> dict[str, Finding]:
    """`static.run.run`: every static check; one crashing costs that check only."""
    checks = {"A1": lambda: check_a1_tree(a), "A1b": lambda: check_a1b_hierarchy(a, info),
              "A7": lambda: check_a7_attachment(a), "G3": lambda: check_g3_collision_split(a),
              "G4": lambda: check_g4_cavity(a, target), "G5": lambda: check_g5_budget(a),
              "G7": lambda: check_g7_hygiene(a), "M1": lambda: check_m1_scale(a, info),
              "M2": lambda: check_m2_mass(a), "M3": lambda: check_m3_inertia(a),
              "M4": lambda: check_m4_materials(a), "M5": lambda: check_m5_plausible(a, info)}
    out: dict[str, Finding] = {}
    for k, fn in checks.items():
        try:
            out[k] = fn()
        except Exception as e:                                          # noqa: BLE001
            out[k] = Finding(k, False, 0.0, None, None,
                             detail={"error": f"{type(e).__name__}: {e}"})
    return out


#: attribute code -> the import path of the check `run_checks` runs for it, the `by` of a
#: decided gate (`profiles.status_for`)
CHECK_NAMES = {k: qualname(fn) for k, fn in {
    "A1": check_a1_tree, "A1b": check_a1b_hierarchy, "A7": check_a7_attachment,
    "G3": check_g3_collision_split, "G4": check_g4_cavity, "G5": check_g5_budget,
    "G7": check_g7_hygiene, "M1": check_m1_scale, "M2": check_m2_mass,
    "M3": check_m3_inertia, "M4": check_m4_materials, "M5": check_m5_plausible}.items()}


def static_record(usd_path: str | Path, info: dict | None,
                  interaction_profile: dict | None = None, *, full: bool = False) -> dict:
    """The `multijoint._static` record for a USD. ``info`` = the asset's
    `sim/fixed_main/convert_info.json`; only its object-prior fields are read, as canon
    reads them. ``interaction_profile`` is accepted for the verifier's call signature and
    not read: the reference profile comes from `convert_info` alone. ``full`` adds the
    findings, axes and diagnostics (`run_profile`'s fields)."""
    from simsure.core.thresholds import CAVEAT_ASPECT_ERR
    a = UsdAsset(usd_path, info)
    target = canon_target(a)
    sinfo = ship_info(a, info, target)
    axes = P.read_axes(sinfo)
    prof = axes.profile
    findings = run_checks(a, sinfo, target)
    gates = {attr: P.status_for(attr, findings, CHECK_NAMES) for attr in P.PROFILES[prof]}
    err = float((sinfo.get("axes") or {}).get("aspect_err") or 0.0)
    rec = {"outcome": "loaded-with-caveat" if err > CAVEAT_ASPECT_ERR else "loaded",
           "profile": prof,
           "failed_gates": [k for k, v in gates.items() if v["status"] == "fail"],
           "gates": {k: v["status"] for k, v in gates.items()},
           "total_mass_kg": sinfo["total_mass_kg"],
           "g7": P.g7_reading({"findings": {k: f.as_dict() for k, f in findings.items()}}),
           "usd": str(usd_path), "mass_from": a.mass_from,
           "target_joint": target.name if target is not None else None,
           "native": "simsure.verify.newton.static_usd (G2/S1: simsure.verify.newton.gates)"}
    if errs := P.error_text(gates):
        rec["error_text"] = errs
    if full:
        na = P.not_applicable(prof)
        rec["axes"] = axes.as_record()
        rec["findings"] = {k: f.as_dict() for k, f in findings.items()}
        rec["diagnostics"] = {k: P.status_for(k, findings, CHECK_NAMES) for k in P.DIAGNOSTIC
                              if k not in gates and k not in na}
        rec["gate_errors"] = [k for k, v in gates.items() if v["status"] == "error"]
    return rec
