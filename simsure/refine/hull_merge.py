"""Hull merge (one of the final steps, `refine.finalize`): fewer, better colliders after
the carve.

Per group of hulls (one body, one part `p<i>`, identical geom attributes):

1. **drop** a hull under `DROP_REL` of the group's volume that sits inside another hull of
   the group (its mass goes to that hull);
2. **merge** neighbouring hulls greedily, cheapest first: the convex hull of the pair may
   add at most `eps` volume over the original hulls it covers (so the error never
   compounds over repeated merges);
3. **caps**: a group over `part_cap` hulls, or an asset over `asset_cap`, keeps merging up
   to `eps_cap`. A cap that cannot be met within `eps_cap` is recorded, not forced.

Never across bodies, parts or differing geom attributes (friction, contact bits, ...).

Clearance (the carve must survive the merge):

* a merge is refused when the new hull reaches any other body's collider hull, at any
  distinct pose of every hinge/slide joint's travel (rest included), deeper than its
  source hulls did (exact LP depth, `_pen`), or takes in a G4 cavity voxel a joint
  exposes that none of its sources held;
* after writing, every pose of that sweep is re-checked in MuJoCo: any body pair whose
  deepest contact grew by more than `GROW_TOL` reverts the merged hulls in it (G2 rest
  overlap, the A4 sweep and the carve's clearance stay what they were).
"""
from __future__ import annotations

import heapq
import re
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

#: max added volume of a merge, relative to the original hulls it covers
MERGE_EPS = 0.05
#: the same bound while a group / the asset is over its cap
MERGE_EPS_CAP = 0.25
PART_CAP = 32
ASSET_CAP = 256
#: drop a hull under this share of its group's volume when inside another hull
DROP_REL = 1e-3
#: a point counts as inside a hull only past this (m): drops, cavity voxels
CLEAR_TOL = 5e-4
#: a contact with another body may grow by at most this (m) = the rest-overlap tolerance
#: of the no-slip clear (`thresholds.REST_OVERLAP_TOL_M`): under no-slip a new 0.15 mm
#: leaf-carcass contact is a lock (a looser 0.5 mm turned verified joints into will_not_open)
GROW_TOL = 1e-4
#: candidate neighbours: AABBs within this share of the group diagonal (>= 1 mm)
NEIGHBOUR_GAP_REL = 0.01
#: vertex limit of a merged hull (G5: <= 255 triangles = 2V - 4)
MAX_VERTS = 120
#: a simplified merged hull must keep this share of its full hull's volume
SIMPLIFY_KEEP = 0.98
#: poses per joint for the keep-out sweep and the MuJoCo re-check
SWEEP_N = 17
REVERT_ROUNDS = 3


def _hull(P):
    try:
        return ConvexHull(P)
    except Exception:                                   # noqa: BLE001 (flat/too few points)
        return None


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / max(np.linalg.norm(q), 1e-12)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _fps(V: np.ndarray, k: int) -> np.ndarray:
    """Farthest-point subsample of V to k points (deterministic)."""
    idx = [int(np.argmax(np.linalg.norm(V - V.mean(0), axis=1)))]
    d = np.linalg.norm(V - V[idx[0]], axis=1)
    while len(idx) < k:
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(V - V[idx[-1]], axis=1))
    return V[idx]


class _Hull:
    """A convex point set: vertices, plane equations, volume, AABB."""
    __slots__ = ("V", "eq", "vol", "lo", "hi")

    def __init__(self, V, h=None):
        h = h if h is not None else _hull(V)
        if h is None:
            raise ValueError("degenerate hull")
        self.V = np.asarray(V, float)[h.vertices]
        self.eq = h.equations
        self.vol = float(h.volume)
        self.lo, self.hi = self.V.min(0), self.V.max(0)

    def depth(self, P) -> np.ndarray:
        """Signed distance-like value per point (< 0 inside)."""
        return (P @ self.eq[:, :3].T + self.eq[:, 3]).max(1)


def _merged(a: list[_Hull]) -> _Hull | None:
    """Hull of the union, simplified to `MAX_VERTS` if it keeps `SIMPLIFY_KEEP` volume."""
    V = np.vstack([h.V for h in a])
    h = _hull(V)
    if h is None:
        return None
    H = _Hull(V, h)
    if len(H.V) <= MAX_VERTS:
        return H
    S = _Hull(_fps(H.V, MAX_VERTS))
    return S if S.vol >= SIMPLIFY_KEEP * H.vol else None


# ----------------------------------------------------------------------------- model
class _Model:
    """model.xml + compiled model: the mergeable collider geoms, grouped."""

    def __init__(self, asset: Path):
        import mujoco
        self.mj = mujoco
        self.asset = Path(asset)
        self.txt = (self.asset / "model.xml").read_text()
        self.m = m = mujoco.MjModel.from_xml_path(str(self.asset / "model.xml"))
        self.geoms: dict[int, dict] = {}      # geom id -> {name, body, hull, mass, line, ...}
        self.groups: dict[tuple, list[int]] = {}
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            line = re.search(rf'^(\s*)<geom name="{re.escape(n)}"([^\n]*)/>\n', self.txt, re.M) \
                if n else None
            if line is None:
                continue                      # not a one-line named geom: left alone
            attrs = line.group(2)
            mesh = re.search(r'\smesh="([^"]+)"', attrs)
            mass = re.search(r'\smass="([^"]+)"', attrs)
            if mesh is None:
                continue
            key_attrs = re.sub(r'\s(name|mesh|pos|quat|euler|axisangle|mass)="[^"]*"', "", attrs)
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            V = v @ _quat_mat(m.geom_quat[g]).T + m.geom_pos[g]           # body frame
            try:
                H = _Hull(V)
            except ValueError:
                continue
            part = re.match(r"(p\d+)_", n)
            b = int(m.geom_bodyid[g])
            key = (b, part.group(1) if part else "", key_attrs, mass is not None)
            self.geoms[g] = {"name": n, "body": b, "hull": H, "line": line.group(0),
                             "indent": line.group(1), "attrs": key_attrs, "mesh": mesh.group(1),
                             "mass": float(mass.group(1)) if mass else None}
            self.groups.setdefault(key, []).append(g)

    def n_colliders(self) -> int:
        m = self.m
        return int(sum(1 for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]))

    def hinge_slide(self) -> list[int]:
        mj, m = self.mj, self.m
        return [j for j in range(m.njnt) if int(m.jnt_type[j]) in
                (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))]

    def poses(self) -> list[np.ndarray]:
        """qpos0, then each hinge/slide over its travel (others at qpos0); the travel of
        an unlimited joint is [0, pi/2] as `sim.cavity.Joint` takes it."""
        m = self.m
        out = [m.qpos0.copy()]
        f = np.unique(np.concatenate([np.linspace(0, 1, SWEEP_N), np.geomspace(1e-3, 0.1, 5)]))
        for j in self.hinge_slide():
            lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (0.0, np.pi / 2))
            for q in lo + (hi - lo) * f:
                p = m.qpos0.copy()
                p[m.jnt_qposadr[j]] = q
                out.append(p)
        return out


def _pen(H: _Hull, V: np.ndarray) -> float:
    """How deep the convex hull of V reaches into H: max over x in hull(V) of the distance
    from x to H's nearest face plane (> 0 inside; < 0 = a lower bound on the gap). One LP:
    exact for crossing slabs, where no vertex of either lies inside the other."""
    from scipy.optimize import linprog
    A, b = H.eq[:, :3], H.eq[:, 3]
    n = len(V)
    r = linprog(np.r_[np.zeros(n), -1.0],
                A_ub=np.c_[A @ V.T, np.ones(len(A))], b_ub=-b,
                A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                bounds=[(0, None)] * n + [(None, None)], method="highs")
    return float(r.x[-1]) if r.status == 0 else float("inf")


def _keepout(M: _Model, bodies: set[int], cavity: bool = True) -> tuple[dict, dict, dict]:
    """Per body X in `bodies`, in X's frame: the other bodies' collider hulls at every
    distinct relative pose over every hinge/slide joint's travel (rest included), as
    (vertices, lo, hi); and the joints' G4 cavity voxel centres (points)."""
    mj, m = M.mj, M.m
    d = mj.MjData(m)
    weld = m.body_weldid
    coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    byb: dict[int, list[np.ndarray]] = {}
    for g in coll:
        if g in M.geoms:
            V = M.geoms[g]["hull"].V
        elif int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            V = v @ _quat_mat(m.geom_quat[g]).T + m.geom_pos[g]
        else:                       # primitive: its box (a box exactly; others bounded)
            s = np.maximum(m.geom_size[g], 1e-4)
            if int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_BOX):
                s = np.full(3, float(m.geom_rbound[g]))
            c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
            V = c @ _quat_mat(m.geom_quat[g]).T + m.geom_pos[g]
        byb.setdefault(int(m.geom_bodyid[g]), []).append(V)
    box = {}
    for X in bodies:
        hs = [v["hull"] for v in M.geoms.values() if v["body"] == X]
        box[X] = (np.min([h.lo for h in hs], 0) - 0.01, np.max([h.hi for h in hs], 0) + 0.01)
    hulls: dict[int, list] = {b: [] for b in bodies}
    seen: dict[tuple, list] = {}
    for q in M.poses():
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        for X in bodies:
            Rx, tx = d.xmat[X].reshape(3, 3), d.xpos[X]
            lo, hi = box[X]
            for Y, Vs in byb.items():
                if weld[Y] == weld[X]:
                    continue
                Rr = Rx.T @ d.xmat[Y].reshape(3, 3)
                tr = (d.xpos[Y] - tx) @ Rx
                # a pose that leaves X and Y where an earlier one had them adds nothing
                sn = seen.setdefault((X, Y), [])
                if any(np.abs(Rr - a).max() < 1e-6 and np.abs(tr - b).max() < 1e-6 for a, b in sn):
                    continue
                sn.append((Rr, tr))
                for V in Vs:
                    Q = V @ Rr.T + tr
                    ql, qh = Q.min(0), Q.max(0)
                    if np.all(ql <= hi) and np.all(lo <= qh):
                        hulls[X].append((Q, ql, qh))
    rec: dict = {"cavity_vox": {}}
    cav: dict[int, list] = {b: [] for b in bodies}
    if cavity:
        from simsure.sim import cavity as sim_cavity
        for j in M.hinge_slide():
            jn = mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j)
            try:
                J = sim_cavity.Joint(M.asset, jn)
                C = sim_cavity._cavity(J)[1]
                J.pose(J.lo)
            except Exception as e:                                  # noqa: BLE001
                rec["cavity_vox"][jn] = f"error: {type(e).__name__}: {e}"[:200]
                continue
            rec["cavity_vox"][jn] = int(len(C))
            if not len(C):
                continue
            for X in bodies:
                cav[X].append((C - J.d.xpos[X]) @ J.d.xmat[X].reshape(3, 3))
    pts = {}
    for X, L in cav.items():
        P = np.vstack(L) if L else np.zeros((0, 3))
        if len(P):
            P = np.unique(np.round(P / CLEAR_TOL), axis=0) * CLEAR_TOL
        pts[X] = P
    return hulls, pts, rec


# ----------------------------------------------------------------------------- greedy
class _Group:
    """One group's clusters: each = source hull ids + its current hull."""

    def __init__(self, key, gids: list[int], M: _Model, keep: np.ndarray, others: list):
        self.key, self.M = key, M
        self.hulls = {g: M.geoms[g]["hull"] for g in gids}
        self.members = {g: [g] for g in gids}          # cluster id -> source geoms
        self.cur = dict(self.hulls)                    # cluster id -> current hull
        self.orig_vol = {g: self.hulls[g].vol for g in gids}
        self.dropped: dict[int, int] = {}              # dropped geom -> cluster it went to
        lo = np.min([h.lo for h in self.hulls.values()], 0)
        hi = np.max([h.hi for h in self.hulls.values()], 0)
        self.gap = max(1e-3, NEIGHBOUR_GAP_REL * float(np.linalg.norm(hi - lo)))
        self.keep = keep                               # cavity points (X frame)
        self.others = others                           # other bodies' hulls (V, lo, hi)
        self.olo = np.array([o[1] for o in others]).reshape(-1, 3)
        self.ohi = np.array([o[2] for o in others]).reshape(-1, 3)
        self.src_pen: dict[tuple[int, int], float] = {}
        self.ver = {g: 0 for g in gids}
        self.heap: list = []

    def drop_inside(self, drop_rel: float) -> None:
        tot = sum(self.orig_vol.values())
        ids = sorted(self.cur, key=lambda g: self.orig_vol[g])
        for g in ids:
            if self.orig_vol[g] >= drop_rel * tot:
                break
            for k in sorted(self.cur, key=lambda c: -self.cur[c].vol):
                if k == g or k not in self.cur:
                    continue
                if np.all(self.cur[k].depth(self.cur[g].V) <= CLEAR_TOL):
                    self.dropped[g] = k
                    del self.cur[g], self.members[g]
                    break

    def _near(self, a: int, b: int) -> bool:
        A, B = self.cur[a], self.cur[b]
        return bool(np.all(A.lo - self.gap <= B.hi) and np.all(B.lo - self.gap <= A.hi))

    def _cost(self, a: int, b: int):
        H = _merged([self.cur[a], self.cur[b]])
        if H is None:
            return None
        base = sum(self.orig_vol[g] for g in self.members[a] + self.members[b])
        return H.vol / max(base, 1e-15) - 1.0, H

    def _clear(self, H: _Hull, src: list[int]) -> bool:
        """H reaches no other body's hull (at any pose) deeper than all its source hulls
        did, by more than `GROW_TOL` (exact, `_pen`), and takes in no cavity voxel none
        of its sources held."""
        tol = GROW_TOL
        if len(self.others):
            near = np.nonzero(np.all(self.olo <= H.hi + tol, 1) & np.all(H.lo - tol <= self.ohi, 1))[0]
            for i in near:
                V = self.others[int(i)][0]
                p = _pen(H, V)
                if p <= -tol:
                    continue
                best = -np.inf
                for g in src:
                    k = (int(i), g)
                    if k not in self.src_pen:
                        S = self.hulls[g]
                        ov = np.all(self.olo[i] <= S.hi + tol) and np.all(S.lo - tol <= self.ohi[i])
                        self.src_pen[k] = _pen(S, V) if ov else -np.inf
                    best = max(best, self.src_pen[k])
                    if best >= p - tol:
                        break
                if p > best + tol:
                    return False
        K, tol = self.keep, CLEAR_TOL
        if not len(K):
            return True
        box = np.all((K >= H.lo - tol) & (K <= H.hi + tol), axis=1)
        if not box.any():
            return True
        P = K[box]
        P = P[H.depth(P) < -tol]
        for g in src:
            if not len(P):
                return True
            P = P[self.hulls[g].depth(P) > tol]
        return not len(P)

    def push_all(self) -> None:
        ids = sorted(self.cur)
        if len(ids) < 2:
            return
        lo = np.array([self.cur[g].lo for g in ids])
        hi = np.array([self.cur[g].hi for g in ids])
        for i, a in enumerate(ids):
            ok = np.all(lo[i] - self.gap <= hi[i + 1:], 1) & np.all(lo[i + 1:] - self.gap <= hi[i], 1)
            for j in np.nonzero(ok)[0]:
                self._push(a, ids[i + 1 + j])

    def _push(self, a: int, b: int) -> None:
        c = self._cost(a, b)
        if c is not None:
            heapq.heappush(self.heap, (c[0], a, b, self.ver[a], self.ver[b]))

    def peek(self):
        """Cheapest live candidate (ratio, a, b) or None."""
        while self.heap:
            r, a, b, va, vb = self.heap[0]
            if a in self.cur and b in self.cur and self.ver[a] == va and self.ver[b] == vb:
                return r, a, b
            heapq.heappop(self.heap)
        return None

    def merge_top(self) -> bool:
        """Merge the cheapest candidate if its new hull is clear; True if merged."""
        r, a, b, _, _ = heapq.heappop(self.heap)
        H = _merged([self.cur[a], self.cur[b]])
        src = self.members[a] + self.members[b]
        if H is None or not self._clear(H, src):
            return False
        self.cur[a] = H
        self.members[a] = src
        del self.cur[b], self.members[b]
        for g, k in self.dropped.items():
            if k == b:
                self.dropped[g] = a
        self.ver[a] += 1
        for c in list(self.cur):
            if c != a and self._near(a, c):
                self._push(min(a, c), max(a, c))
        return True


def _greedy(groups: list[_Group], eps: float, eps_cap: float, part_cap: int,
            asset_cap: int) -> None:
    for G in groups:                                   # 1: every group to eps
        while (t := G.peek()) is not None and t[0] <= eps:
            G.merge_top()
    for G in groups:                                   # 2: groups over the part cap
        while len(G.cur) > part_cap and (t := G.peek()) is not None and t[0] <= eps_cap:
            G.merge_top()
    while sum(len(G.cur) for G in groups) > asset_cap:  # 3: the asset cap, cheapest first
        best = min(((t[0], i) for i, G in enumerate(groups) if (t := G.peek()) is not None),
                   default=None)
        if best is None or best[0] > eps_cap:
            break
        groups[best[1]].merge_top()


# ----------------------------------------------------------------------------- write
def _fresh(taken, stem: str) -> str:
    k, c = 0, stem
    while taken(c):
        k += 1
        c = f"{stem}_{k}"
    return c


def _write(M: _Model, groups: list[_Group], skip: set[int]) -> dict:
    """Rewrite model.xml: each multi-hull cluster -> one geom (its first source geom's
    name and attributes, a new body-frame mesh, the summed mass); dropped hulls go, their
    mass to the hull that held them. Clusters whose source geoms are in `skip` stay as
    they were. Returns {merged geom name: [source geom names]}."""
    from simsure.refine.colliders import clean_hull
    txt = M.txt
    made: dict[str, list[str]] = {}
    gone_meshes: list[str] = []
    touched: set[int] = set()
    for G in groups:
        for c, src in G.members.items():
            drops = [g for g, k in G.dropped.items() if k == c]
            if (len(src) == 1 and not drops) or set(src) & skip:
                continue
            first = M.geoms[src[0]]
            touched.add(first["body"])
            if len(src) > 1:
                h = clean_hull(G.cur[c].V)
                if h is None:
                    continue
                mname = _fresh(lambda n: f'<mesh name="{n}"' in txt, f"{first['name']}_m")
                f = M.asset / "meshes" / (_fresh(lambda n: (M.asset / "meshes" / f"{n}.obj").exists(),
                                                 mname) + ".obj")
                h.export(f)
                txt = txt.replace("</asset>", f'  <mesh name="{mname}" file="{f.name}"/>\n  </asset>', 1)
            else:
                mname = first["mesh"]
            mass, attrs = "", first["attrs"]
            if first["mass"] is not None:
                mass = f' mass="{sum(M.geoms[g]["mass"] for g in src + drops):.6g}"'
            else:
                # density-massed geoms (Objaverse): scale the density so the merged geom
                # weighs what its sources did
                dm = re.search(r'\sdensity="([^"]+)"', attrs)
                vol = G.cur[c].vol if len(src) > 1 else G.hulls[src[0]].vol
                if dm and vol > 0:
                    rho = float(dm.group(1)) * sum(G.hulls[g].vol for g in src + drops) / vol
                    attrs = attrs.replace(dm.group(0), f' density="{rho:.6g}"', 1)
            line = f'{first["indent"]}<geom name="{first["name"]}" mesh="{mname}"{attrs}{mass}/>\n'
            txt = txt.replace(first["line"], line, 1)
            for g in src[1:] + drops:
                txt = txt.replace(M.geoms[g]["line"], "", 1)
                gone_meshes.append(M.geoms[g]["mesh"])
            if len(src) > 1:
                gone_meshes.append(first["mesh"])
                made[first["name"]] = [M.geoms[g]["name"] for g in src]
            if drops:
                made.setdefault(first["name"], [first["name"]])
                made[first["name"]] = made[first["name"]] + [f"drop:{M.geoms[g]['name']}" for g in drops]
    for mn in set(gone_meshes):
        if f'mesh="{mn}"' not in txt:
            txt = re.sub(rf'^\s*<mesh name="{re.escape(mn)}"[^\n]*/>\n', "", txt, count=1, flags=re.M)
    txt = _pin_inertia(M, txt, touched)
    (M.asset / "model.xml").write_text(txt)
    return made


def _pin_inertia(M: _Model, txt: str, bodies: set[int]) -> str:
    """Give each body in `bodies` an explicit `<inertial>` equal to its compiled one before
    the merge, so only contact geometry changes. A merged hull fills a little volume its
    sources did not, which moves the body's COM and inertia; the frictionloss sized from the
    old gravity torque then no longer holds (a verified joint can turn will_not_open with
    no contact change). Bodies that already carry an `<inertial>` keep it."""
    m, mj = M.m, M.mj
    for b in sorted(bodies):
        name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b)
        tag = re.search(rf'^(\s*)<body name="{re.escape(name)}"[^\n]*?(?<!/)>\n', txt, re.M)
        if tag is None:
            continue
        rest = txt[tag.end():]
        nxt = re.search(r"<body\b|</body>", rest)
        if "<inertial" in rest[:nxt.start() if nxt else len(rest)]:
            continue
        f = lambda a: " ".join(f"{float(x):.9g}" for x in a)
        line = (f'{tag.group(1)}  <inertial pos="{f(m.body_ipos[b])}" quat="{f(m.body_iquat[b])}" '
                f'mass="{float(m.body_mass[b]):.9g}" diaginertia="{f(m.body_inertia[b])}"/>\n')
        txt = txt[:tag.end()] + line + txt[tag.end():]
    return txt


def _pair_depth(m, poses: list[np.ndarray]) -> list[dict]:
    """Per pose: {(body a, body b): (deepest penetration m, [geom names])}."""
    import mujoco
    d = mujoco.MjData(m)
    out = []
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        cur: dict = {}
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            k = (min(a, b), max(a, b))
            p = -float(c.dist)
            names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in (c.geom1, c.geom2)]
            if k not in cur or p > cur[k][0]:
                cur[k] = (p, names)
            cur.setdefault(("geoms", k), set()).update((n, p) for n in names)
        out.append(cur)
    return out


def _grown(before: list[dict], after: list[dict], tol: float) -> tuple[list, set[str]]:
    """Body pairs whose deepest contact grew past `tol` at some pose, and the geom
    names in contacts of those pairs deeper than the before-depth + tol."""
    bad, names = [], set()
    for i, (b, a) in enumerate(zip(before, after)):
        for k, v in a.items():
            if k[0] == "geoms":
                continue
            p0 = b.get(k, (0.0, None))[0]
            if v[0] > max(p0, 0.0) + tol:
                bad.append({"pose": i, "bodies": list(k), "before_mm": round(p0 * 1e3, 3),
                            "after_mm": round(v[0] * 1e3, 3)})
                names |= {n for n, p in a.get(("geoms", k), ()) if p > max(p0, 0.0) + tol}
    return bad, names


# ----------------------------------------------------------------------------- entry
def merge_hulls(asset: Path, eps: float = MERGE_EPS, eps_cap: float = MERGE_EPS_CAP,
                part_cap: int = PART_CAP, asset_cap: int = ASSET_CAP,
                drop_rel: float = DROP_REL, cavity: bool = True, verify: bool = True) -> dict:
    """Merge the collider hulls of the model in `asset` in place (module docstring).
    Returns the record: hulls before/after, per group, reverts, seconds."""
    t0 = time.time()
    asset = Path(asset)
    M = _Model(asset)
    n0 = M.n_colliders()
    rec: dict = {"eps": eps, "eps_cap": eps_cap, "part_cap": part_cap, "asset_cap": asset_cap,
                 "drop_rel": drop_rel, "hulls_before": n0}
    if not M.groups or all(len(v) < 2 for v in M.groups.values()):
        return {**rec, "hulls_after": n0, "merged": 0, "dropped": 0,
                "seconds": round(time.time() - t0, 2)}
    bodies = {k[0] for k, v in M.groups.items() if len(v) > 1}
    others, keep, krec = _keepout(M, bodies, cavity=cavity)
    rec.update(krec)
    rec["keepout_hulls"] = int(sum(len(v) for v in others.values()))
    rec["keepout_pts"] = int(sum(len(v) for v in keep.values()))
    groups = [_Group(k, v, M, keep[k[0]], others[k[0]]) for k, v in M.groups.items() if len(v) > 1]
    for G in groups:
        G.drop_inside(drop_rel)
        G.push_all()
    _greedy(groups, eps, eps_cap, part_cap, asset_cap)
    # a body with no other body's hull near it cannot gain a contact: no re-check needed
    # (each compile of a large model costs ~90 s, so compiles are counted: 2 per object)
    verify = verify and rec["keepout_hulls"] > 0
    poses = M.poses() if verify else []
    before = _pair_depth(M.m, poses) if verify else []
    import mujoco
    txt0 = M.txt
    files0 = set((asset / "meshes").iterdir())
    skip: set[int] = set()
    reverts: list = []
    for rnd in range(REVERT_ROUNDS + 1):
        (asset / "model.xml").write_text(txt0)
        for f in set((asset / "meshes").iterdir()) - files0:
            f.unlink(missing_ok=True)
        made = _write(M, groups, skip)
        m1 = mujoco.MjModel.from_xml_path(str(asset / "model.xml"))     # must compile
        if not verify:
            break
        bad, names = _grown(before, _pair_depth(m1, poses), GROW_TOL)
        if not bad:
            break
        hit = {g for G in groups for c, src in G.members.items()
               if M.geoms[src[0]]["name"] in names and len(src) > 1 for g in src}
        if rnd == REVERT_ROUNDS or not hit:
            # revert every merge on the bodies of the grown pairs
            bb = {b for x in bad for b in x["bodies"]}
            hit |= {g for G in groups if G.key[0] in bb for src in G.members.values() for g in src}
        reverts.append({"round": rnd, "grown": bad[:10], "n_grown": len(bad),
                        "reverted": sorted(M.geoms[g]["name"] for g in hit if g in M.geoms)[:50]})
        if not (hit - skip):
            # nothing left to revert: restore the input model
            (asset / "model.xml").write_text(txt0)
            for f in set((asset / "meshes").iterdir()) - files0:
                f.unlink(missing_ok=True)
            made = {}
            m1 = M.m
            rec["restored_input"] = True
            break
        skip |= hit
    # drop the input's hull files the merged model no longer names
    txt = (asset / "model.xml").read_text()
    for f in files0:
        if f.suffix == ".obj" and f'file="{f.name}"' in M.txt and f'file="{f.name}"' not in txt:
            f.unlink(missing_ok=True)
    n1 = int(sum(1 for g in range(m1.ngeom) if m1.geom_contype[g] or m1.geom_conaffinity[g]))
    per: dict[str, list[int]] = {}
    for G in groups:
        name = mujoco.mj_id2name(M.m, mujoco.mjtObj.mjOBJ_BODY, G.key[0])
        e = per.setdefault(f"{name}/{G.key[1] or '-'}", [0, 0])
        e[0] += len(G.hulls)
        if rec.get("restored_input"):
            e[1] += len(G.hulls)
            continue
        for c, src in G.members.items():
            drops = [g for g, k in G.dropped.items() if k == c]
            e[1] += len(src) + len(drops) if set(src) & skip else 1
    rec.update(hulls_after=n1, merged=len([k for k, v in made.items() if
                                             sum(not x.startswith("drop:") for x in v) > 1]),
               dropped=sum(1 for v in made.values() for x in v if x.startswith("drop:")),
               groups=per, reverts=reverts,
               cap_met=bool(n1 <= asset_cap and all(v[1] <= part_cap for v in per.values())),
               seconds=round(time.time() - t0, 2))
    return rec


def fallback_pick(unmerged: dict, merged: dict) -> tuple[str, str]:
    """Which model is released: the merged one unless it fails a gate the unmerged one passes; then the unmerged one (as
    `prim_release` falls back). Each argument is a re-test record
    (`interior_repair.retest`: ``accepted``, ``failed_all``, ``static_failed``,
    ``movable``). A gate failing on merged only, an object that is accepted unmerged and
    not merged, or a joint movable unmerged that the merged release had to weld (its
    opening gate failed) each mean "fails where the unmerged passes".
    Returns (``"merged"`` | ``"unmerged"``, why)."""
    if merged.get("error") or merged.get("accepted") is None:
        return "unmerged", f"merged re-test errored: {str(merged.get('error'))[:120]}"
    if unmerged.get("accepted") and not merged.get("accepted"):
        return "unmerged", f"merged not accepted ({merged.get('failure')})"
    gates = lambda r: (set(r.get("failed_all") or []) | set(r.get("failed_gates") or [])  # noqa: E731
                       | set(r.get("static_failed") or []))
    new = sorted(gates(merged) - gates(unmerged))
    if new:
        return "unmerged", "merged fails " + ",".join(new)
    lost = sorted(set(unmerged.get("movable") or []) - set(merged.get("movable") or []))
    if lost:
        return "unmerged", "merged welds " + ",".join(lost) + " (opening failed)"
    return "merged", "no gate fails merged that passes unmerged"
