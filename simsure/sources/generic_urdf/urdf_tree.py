"""Read a standard URDF into world-frame geometry and joints, by composing every transform.

No layout is special-cased. A link's pose is the product of the joint `<origin>`s from the
root; a visual's pose is its link's pose times its own `<origin>` (and `scale`). That one
reading covers every exporter tested:

* PhysForge — `base -fixed-> part_1 -revolute-> part_k`, global-frame meshes offset into
  the link frame by a visual origin;
* PhysX-Omni and PhysXVerse itself — `parent -joint-> abstract -fixed(-pivot)-> mesh
  link`, global-frame meshes;
* our own export's `fixed/main/model.urdf` — link frames at the joints, rotated geoms.

Everything is evaluated at q = 0.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MOVABLE = ("revolute", "prismatic", "continuous")
#: Joint types the gate battery has no probe for. Refused, never approximated.
UNSUPPORTED = ("planar",)
#: Welded, as `refine.convert` treats them (it has no probe for a free part and
#: `MOVABLE_TYPES` excludes them): a generator's "free" part (PhysX-Omni letter A) is
#: gated attached. Each one is counted in the layout report as `floating_welded`, so a
#: verdict on such an object says what it did not test.
WELDED = ("floating",)


class UnsupportedURDF(ValueError):
    """The URDF cannot be gated faithfully. Raised instead of building something else."""


def rpy_matrix(rpy) -> np.ndarray:
    r, p, y = [float(v) for v in rpy]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el) -> np.ndarray:
    """4x4 from an `<origin xyz rpy>` child of `el` (identity when absent)."""
    T = np.eye(4)
    o = el.find("origin") if el is not None else None
    if o is not None:
        T[:3, :3] = rpy_matrix([float(v) for v in (o.get("rpy") or "0 0 0").split()])
        T[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
    return T


@dataclass
class Visual:
    mesh: Path                  # resolved file on disk
    T_link: np.ndarray          # 4x4, mesh -> link frame (includes `scale`)
    name: str | None = None     # the `<visual name=...>`, if any


@dataclass
class ULink:
    name: str
    visuals: list[Visual] = field(default_factory=list)
    n_collisions: int = 0
    #: `<collision>` meshes on disk, same pose rule as visuals. Read for the `pred` arm
    #: only (`to_source` stages them); every other arm builds its own colliders.
    collisions: list[Visual] = field(default_factory=list)
    #: `<collision>` elements that are primitives or whose mesh file is missing
    collisions_skipped: list[str] = field(default_factory=list)
    T_world: np.ndarray | None = None      # link frame -> world, at q = 0


@dataclass
class UJoint:
    name: str
    type: str
    parent: str
    child: str
    T_origin: np.ndarray        # child link frame in parent link frame, at q = 0
    axis: np.ndarray            # in the joint (= child link) frame
    lower: float | None
    upper: float | None
    declared_type: str | None = None   # what the URDF said, when it was re-typed (WELDED)

    def pivot_world(self, links: dict[str, ULink]) -> np.ndarray:
        return (links[self.parent].T_world @ self.T_origin)[:3, 3]

    def axis_world(self, links: dict[str, ULink]) -> np.ndarray:
        a = (links[self.parent].T_world @ self.T_origin)[:3, :3] @ self.axis
        n = float(np.linalg.norm(a))
        if n < 1e-12:
            raise UnsupportedURDF(f"joint {self.name} has a zero axis")
        return a / n


def _resolve_mesh(filename: str, base: Path) -> Path:
    f = re.sub(r"^package://[^/]+/", "", filename)
    f = re.sub(r"^file://", "", f)
    p = Path(f)
    return p if p.is_absolute() else (base / p).resolve()


def read(urdf: str | Path, *, require_meshes: bool = True
         ) -> tuple[dict[str, ULink], list[UJoint], str]:
    """`(links, joints, root)` with every link's world pose filled in.

    Refuses (UnsupportedURDF) rather than guessing: a link with two parents, a cycle, more
    than one root, a floating/planar joint, a referenced mesh that is not on disk.
    """
    urdf = Path(urdf)
    root_el = ET.parse(urdf).getroot()
    base = urdf.parent
    links: dict[str, ULink] = {}
    for el in root_el.findall("link"):
        ln = ULink(el.get("name"))
        for v in el.findall("visual"):
            m = v.find("geometry/mesh")
            if m is None or not m.get("filename"):
                continue              # primitive visuals carry no mesh to gate
            S = np.eye(4)
            if m.get("scale"):
                S[:3, :3] = np.diag([float(x) for x in m.get("scale").split()])
            path = _resolve_mesh(m.get("filename"), base)
            if require_meshes and not path.exists():
                raise UnsupportedURDF(f"link {ln.name}: mesh {m.get('filename')} not found "
                                      f"(resolved to {path})")
            ln.visuals.append(Visual(path, _origin(v) @ S, v.get("name")))
        ln.n_collisions = len(el.findall("collision"))
        for c in el.findall("collision"):
            m = c.find("geometry/mesh")
            if m is None or not m.get("filename"):
                ln.collisions_skipped.append(f"{c.get('name')}: not a mesh")
                continue
            S = np.eye(4)
            if m.get("scale"):
                S[:3, :3] = np.diag([float(x) for x in m.get("scale").split()])
            path = _resolve_mesh(m.get("filename"), base)
            if not path.exists():
                # never refused: an arm that ignores colliders must still gate this URDF
                ln.collisions_skipped.append(f"{c.get('name')}: {m.get('filename')} not found")
                continue
            ln.collisions.append(Visual(path, _origin(c) @ S, c.get("name")))
        links[ln.name] = ln

    joints: list[UJoint] = []
    for el in root_el.findall("joint"):
        t = declared = el.get("type")
        if t in UNSUPPORTED:
            raise UnsupportedURDF(f"joint {el.get('name')}: type {t!r} has no gate")
        if t in WELDED:
            t = "fixed"
        a = el.find("axis")
        lim = el.find("limit")
        lo = lim.get("lower") if lim is not None else None
        hi = lim.get("upper") if lim is not None else None
        joints.append(UJoint(
            el.get("name"), t, el.find("parent").get("link"), el.find("child").get("link"),
            _origin(el),
            np.array([float(x) for x in (a.get("xyz") if a is not None else "1 0 0").split()]),
            float(lo) if lo not in (None, "") else None,
            float(hi) if hi not in (None, "") else None, declared))

    parent_of: dict[str, UJoint] = {}
    for j in joints:
        for ln in (j.parent, j.child):
            if ln not in links:
                raise UnsupportedURDF(f"joint {j.name} names unknown link {ln!r}")
        if j.child in parent_of:
            raise UnsupportedURDF(f"link {j.child!r} has two parents "
                                  f"({parent_of[j.child].name}, {j.name}); not a tree")
        parent_of[j.child] = j
    roots = [n for n in links if n not in parent_of]
    if len(roots) != 1:
        raise UnsupportedURDF(f"need exactly one root link, found {roots[:5]}")

    kids: dict[str, list[UJoint]] = {}
    for j in joints:
        kids.setdefault(j.parent, []).append(j)
    links[roots[0]].T_world = np.eye(4)
    stack, seen = [roots[0]], {roots[0]}
    while stack:
        p = stack.pop()
        for j in kids.get(p, []):
            if j.child in seen:
                raise UnsupportedURDF(f"cycle through {j.child!r}")
            seen.add(j.child)
            links[j.child].T_world = links[p].T_world @ j.T_origin
            stack.append(j.child)
    if len(seen) != len(links):
        raise UnsupportedURDF(f"{len(links) - len(seen)} links are not reachable from "
                              f"the root {roots[0]!r}")
    return links, joints, roots[0]
