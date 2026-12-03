"""URDF parsing: links, joints, articulations, tree checks."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Link:
    name: str
    mesh_part: int | None = None


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray | None
    lower: float | None
    upper: float | None


@dataclass
class Group:
    root: str
    links: list[Link] = field(default_factory=list)


#: joint types that move. Named because "is this a DOF" is asked in four places.
MOVABLE_TYPES = ("revolute", "prismatic", "continuous")


class DroppedArticulation(ValueError):
    """The source declares movable joints and none of them reaches a mesh this converter
    can find, so building it would silently produce a rigid prop.

    This converter reads PhysXVerse's layout only: ``parent -movable-> pivot link
    -fixed-> mesh link``. A standard URDF, whose joint child carries the mesh directly,
    would lose every joint and fall through to `run_rigid`; the gate then skips `opens`
    (rigid props are never asked it) and could pass an object whose articulation was
    deleted. Refusing is the honest outcome until a generic URDF front end exists.
    """


@dataclass
class Articulation:
    """One articulation, which PhysXVerse may write as a chain of single-DOF joints.

    A compound joint is emitted as a run of axis-labelled, mesh-free `abstract_*`
    links, and only the last one carries the mesh::

        l_2 --revolute(z)--> abstract_z_2_1 --revolute(x)--> abstract_x_2_1
            --revolute(y)--> abstract_2_1 --fixed--> l_1        # l_1 has the geometry

    Treating each of those as a separate joint breaks the converter: target selection
    can land on an intermediate link, and the mesh-child lookup then finds nothing.
    Grouping them into one Articulation makes selection range over articulations rather
    than over single DOFs: a 3-DOF bottle stopper is one thing that moves, not three.
    """
    chain: list[Joint]

    @property
    def head(self) -> Joint:
        return self.chain[0]

    @property
    def terminal(self) -> Joint:
        """The joint whose child link carries the mesh."""
        return self.chain[-1]

    @property
    def n_dof(self) -> int:
        return len(self.chain)


def parse_urdf(path: Path) -> tuple[dict[str, Link], list[Joint]]:
    return parse_urdf_text(Path(path).read_text())


def parse_urdf_text(text: str) -> tuple[dict[str, Link], list[Joint]]:
    """Same parse from a string, for callers that read URDFs straight from an archive."""
    root = ET.fromstring(text)
    links: dict[str, Link] = {}
    for el in root.findall("link"):
        mesh_el = el.find("visual/geometry/mesh")
        part = None
        if mesh_el is not None:
            m = re.search(r"/(\d+)/\d+\.obj$", mesh_el.get("filename"))
            part = int(m.group(1)) if m else None
        links[el.get("name")] = Link(name=el.get("name"), mesh_part=part)

    joints: list[Joint] = []
    for el in root.findall("joint"):
        o = el.find("origin")
        xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()]) if o is not None else np.zeros(3)
        a = el.find("axis")
        axis = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else None
        lim = el.find("limit")
        lo = float(lim.get("lower")) if lim is not None and lim.get("lower") else None
        hi = float(lim.get("upper")) if lim is not None and lim.get("upper") else None
        joints.append(
            Joint(el.get("name"), el.get("type"), el.find("parent").get("link"),
                  el.find("child").get("link"), xyz, axis, lo, hi)
        )
    return links, joints


def check_tree(joints: list[Joint]) -> None:
    """Raise unless the joints form a tree: every link has at most one parent joint and
    no chain returns to a link it left. A generated skeleton that lists one part in two
    groups builds a URDF whose link has two parents (e.g. l_2 -> abstract_2_0 -> l_0 ->
    l_2); every walk of that graph then loops forever and `_subtree_parts` grows
    without bound until the process is killed."""
    parent: dict[str, str] = {}
    for j in joints:
        if j.child in parent:
            raise ValueError(f"malformed URDF: link {j.child!r} has two parent joints "
                             f"({parent[j.child]!r}, {j.parent!r}) -- not a tree")
        parent[j.child] = j.parent
    for start in parent:
        seen, c = {start}, parent[start]
        while c in parent:
            if c in seen:
                raise ValueError(f"malformed URDF: joint cycle through link {c!r}")
            seen.add(c)
            c = parent[c]
