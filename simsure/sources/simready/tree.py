"""The kinematic tree of a read package: one root, every body reached once.

Shared by the as-shipped MJCF writer (`to_mjcf`) and the ladder staging (`stage`), so
both see the same tree and the same repairs, recorded the same way:

* a body never reached from the root by a joint (a free part: `handDryer_a01`'s cover)
  is welded to the root -- the gates test the object's declared joints, and a loose part
  is not one (`generic_urdf` welds a declared `floating` joint the same way);
* a joint to the world (`body0` empty) anchors the object; it is dropped and recorded,
  and the gates stand the object on a floor like every other;
* a joint whose `body0` is below its `body1` in the tree is flipped (axis negated, range
  kept): the same motion, seen from the other side;
* a joint whose two ends are the same body (both meshes under one rigid body:
  `serviceTool_brakeCaliper_pistonWindBackKit_a01`) is ignored;
* a second joint between the same two bodies (`climate_shopFan_airMover_a01`: two
  revolutes on the fan) is a duplicate: the first is kept;
* a joint with an empty range (`[0, 0]`: the forklift's masts) is locked: welded; an
  inverted one (`[0.001, 1e-5]`: monitor buttons) is swapped;
* a spherical joint is welded (URDF has no ball joint; 2 in the release);
* a body with two parents (a real linkage: forceps jaw, ladder lock) closes a loop: the
  joint reaching it second is cut from the tree and listed in `Tree.cuts`; `to_mjcf`
  closes it again with an equality constraint, the URDF staging records it.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from simsure.sources.simready.usd_read import Joint, Package, ReadError

ROOT = "__root__"           # the synthetic root of a package with no rigid body
#: re-root at the largest body when its mesh box is this many times the parentless one's
ROOT_BY_SIZE = 4.0


@dataclass
class Edge:
    parent: str
    child: str
    joint: Joint | None     # None = weld (fixed joint, or a free body welded to the root)
    axis: np.ndarray | None = None
    lower: float | None = None
    upper: float | None = None
    flipped: bool = False


@dataclass
class Tree:
    root: str
    edges: list                              # parent before child (BFS order)
    body_T: dict                             # body -> 4x4 world (rigid, scale-free)
    body_scale: dict                         # body -> (3,) scale stripped from its T
    meshes_of: dict                          # body -> [Mesh]
    notes: list = field(default_factory=list)
    cuts: list = field(default_factory=list)  # [Edge]: loop-closing joints left out

    def children(self, b: str) -> list:
        return [e for e in self.edges if e.parent == b]

    def joint_name(self, path: str) -> str:
        """A name unique within the model from the joint's prim leaf (two joints can share
        a leaf name: `tireTool_tire_changer_a01`), stable across both writers."""
        if not hasattr(self, "_jnames"):
            # assigned once, in edge order (BFS, deterministic), not in call order
            self._jnames: dict[str, str] = {}
            for e in self.edges + self.cuts:
                if e.joint is None or e.joint.path in self._jnames:
                    continue
                base = re.sub(r"[^A-Za-z0-9_]", "_", e.joint.path.rsplit("/", 1)[-1]) or "j"
                n, k = base, 1
                while n in self._jnames.values():
                    n, k = f"{base}_{k}", k + 1
                self._jnames[e.joint.path] = n
        return self._jnames[path]


def _rigid(T) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, float)
    s = np.linalg.norm(T[:3, :3], axis=0)
    R = T[:3, :3] / np.where(s > 0, s, 1.0)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, T[:3, 3]
    return out, s


def _aabb_volume(meshes) -> float:
    pts = [(np.c_[m.verts, np.ones(len(m.verts))] @ np.asarray(m.T_world, float).T)[:, :3]
           for m in meshes if len(m.verts)]
    if not pts:
        return 0.0
    v = np.vstack(pts)
    return float(np.prod(v.max(0) - v.min(0)))


def build(p: Package) -> Tree:
    notes: list[str] = []
    bodies = {b.path: b for b in p.bodies}
    body_T, body_scale = {}, {}
    for b in p.bodies:
        body_T[b.path], body_scale[b.path] = _rigid(b.T_world)
        if not np.allclose(body_scale[b.path], 1.0, atol=1e-6):
            notes.append(f"body {b.path} carries scale {np.round(body_scale[b.path], 6).tolist()}")
    meshes_of: dict[str, list] = defaultdict(list)
    for m in p.meshes:
        meshes_of[m.body or (ROOT if not bodies else "")].append(m)
    if not bodies:
        body_T[ROOT], body_scale[ROOT] = np.eye(4), np.ones(3)
        return Tree(ROOT, [], body_T, body_scale, dict(meshes_of),
                    ["no rigid body: the whole package is one body"])

    # undirected adjacency over enabled joints between two bodies
    adj: dict[str, list] = defaultdict(list)
    pairs: dict[frozenset, str] = {}
    for j in p.joints:
        notes += [f"joint {j.path}: {n}" for n in j.notes]     # e.g. body0/body1 frames disagree
        if not j.enabled:
            notes.append(f"joint {j.path} disabled: ignored")
            continue
        if not j.body0 or not j.body1:
            notes.append(f"joint {j.path} ({j.type}) to the world: dropped (the object "
                         f"stands on the test floor)")
            continue
        if j.body0 not in bodies or j.body1 not in bodies:
            notes.append(f"joint {j.path} names a non-body: ignored")
            continue
        if j.body0 == j.body1:
            notes.append(f"joint {j.path} joins {j.body0} to itself: ignored")
            continue
        if j.type not in ("revolute", "prismatic", "fixed", "PhysicsSphericalJoint"):
            raise ReadError("unsupported_joint", f"{j.path}: {j.type}")
        key = frozenset((j.body0, j.body1))
        if key in pairs:
            notes.append(f"joint {j.path} duplicates {pairs[key]} (same two bodies): ignored")
            continue
        pairs[key] = j.path
        adj[j.body0].append((j.body1, j, False))
        adj[j.body1].append((j.body0, j, True))

    # the root: a body that is body1 of no joint (UsdPhysics' body0 = parent, which
    # Isaac Sim's Newton backend requires), reaching the most bodies; ties (a flipped
    # joint makes its child look parentless too) by the largest mesh bounding box,
    # then the heaviest declared mass. `ArticulationRootAPI` is no help: SimReady puts
    # it on `/RootNode`, not on a body.
    has_parent = {j.body1 for js in adj.values() for (_, j, _) in js}
    cands = [b for b in bodies if b not in has_parent] or list(bodies)
    size = {b: _aabb_volume(meshes_of.get(b, [])) for b in bodies}

    def reach(r):
        seen, st = {r}, [r]
        while st:
            for nb, _, _ in adj[st.pop()]:
                if nb not in seen:
                    seen.add(nb)
                    st.append(nb)
        return seen

    root = max(sorted(cands), key=lambda b: (len(reach(b)), size[b], bodies[b].mass or 0.0))
    # A flipped joint makes its child the only parentless body. Its box is then a small
    # fraction of the carcass's: re-root at the largest body when it is over ROOT_BY_SIZE
    # times the chosen one (recorded; counted by the census as `root_by_size`).
    big = max(sorted(bodies), key=lambda b: (size[b], bodies[b].mass or 0.0))
    if big != root and size[big] > ROOT_BY_SIZE * max(size[root], 1e-12):
        notes.append(f"root by size: {big} (box {size[big]:.4g}) over parentless {root} "
                     f"(box {size[root]:.4g})")
        root = big
    edges, cuts, seen, used, queue = [], [], {root}, set(), [root]
    while queue:
        u = queue.pop(0)
        for v, j, rev in adj[u]:
            if id(j) in used:
                continue
            used.add(id(j))
            welded = j.type in ("fixed", "PhysicsSphericalJoint")
            if j.type == "PhysicsSphericalJoint":
                notes.append(f"joint {j.path} spherical: welded (URDF has no ball joint)")
            elif j.type != "fixed" and j.lower is not None and j.upper is not None:
                if abs(j.upper - j.lower) <= 1e-9:
                    welded = True
                    notes.append(f"joint {j.path} range [{j.lower:.6g}, {j.upper:.6g}] is "
                                 f"empty: locked, welded")
                elif j.lower > j.upper:
                    # monitor_a02's buttons: [0.001, 1e-5], a 1 mm press authored backwards
                    notes.append(f"joint {j.path} range [{j.lower:.6g}, {j.upper:.6g}] "
                                 f"inverted: swapped")
                    j.lower, j.upper = j.upper, j.lower
            e = Edge(u, v, None if welded else j)
            if v in seen:
                cuts.append(e)
                notes.append(f"closed loop: joint {j.path} cut ({v} is already reached); "
                             f"MJCF closes it with an equality, URDF cannot")
                continue
            seen.add(v)
            queue.append(v)
            if e.joint is not None:
                a = np.asarray(j.axis_world, float)
                lo, hi = j.lower, j.upper
                if rev:                          # body0 is the child here
                    # body1 = body0 . R(a, q)  <=>  body0 = body1 . R(-a, q): negate the
                    # axis and keep the range (negating both would cancel and drive the
                    # child the reverse of the authored motion; Newton's add_usd agrees)
                    a = -a
                    e.flipped = True
                    notes.append(f"joint {j.path} flipped (body0 is the child)")
                e.axis, e.lower, e.upper = a / (np.linalg.norm(a) or 1.0), lo, hi
            edges.append(e)
    for b in sorted(set(bodies) - seen):
        edges.append(Edge(root, b, None))
        notes.append(f"body {b} has no joint path to the root: welded to it")
    if meshes_of.get(""):
        meshes_of[root] = meshes_of[root] + meshes_of.pop("")
        notes.append("meshes outside every rigid body: attached to the root")
    return Tree(root, edges, body_T, body_scale, dict(meshes_of), notes, cuts)
