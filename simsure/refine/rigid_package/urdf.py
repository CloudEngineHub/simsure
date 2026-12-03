"""Read an authored URDF package (`model.urdf` + `meshes/`): links with their visual
meshes, joints, the root link, and the target-joint pick.
`sources.objaverse.package` re-exports the parsers for the authored stager.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh


def _resolve_urdf(arg: str) -> Path:
    p = Path(arg)
    if p.is_file():
        return p
    c = list(p.rglob("model.urdf")) or list(p.rglob("*.urdf"))
    if not c:
        raise FileNotFoundError(f"no .urdf under {arg}")
    return c[0]



def _origin_T(el) -> np.ndarray:
    """URDF `<origin xyz rpy>` -> 4x4 (fixed-axis roll-pitch-yaw, URDF convention)."""
    T = np.eye(4)
    if el is None:
        return T
    xyz = [float(v) for v in (el.get("xyz") or "0 0 0").split()]
    r, p, y = [float(v) for v in (el.get("rpy") or "0 0 0").split()]
    T[:3, :3] = trimesh.transformations.euler_matrix(r, p, y, "sxyz")[:3, :3]
    T[:3, 3] = xyz
    return T


def _parse_package(urdf: Path) -> tuple[dict, list[dict], str]:
    """`(links, joints, root)` of an authored URDF, links with their visual mesh files."""
    root = ET.fromstring(urdf.read_text())
    links = {}
    for l in root.findall("link"):
        vis = []
        for v in l.findall("visual"):
            m = v.find("geometry/mesh")
            if m is not None and m.get("filename"):
                vis.append((m.get("filename"), _origin_T(v.find("origin"))))
        links[l.get("name")] = vis
    joints = []
    for j in root.findall("joint"):
        lim = j.find("limit")
        ax = j.find("axis")
        joints.append({
            "name": j.get("name"), "type": j.get("type"),
            "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
            "T": _origin_T(j.find("origin")),
            "axis": np.array([float(v) for v in ((ax.get("xyz") if ax is not None else None)
                                                 or "1 0 0").split()]),
            "lower": float(lim.get("lower", 0.0)) if lim is not None else None,
            "upper": float(lim.get("upper", 0.0)) if lim is not None else None})
    children = {j["child"] for j in joints}
    roots = [n for n in links if n not in children]
    if len(roots) != 1:
        raise RuntimeError(f"authored URDF must have exactly one root link, got {roots}")
    return links, joints, roots[0]


def _pick_authored_target(joints: list[dict], override: str | None) -> dict:
    """The joint to articulate: `override`, else `_pick_target`'s rule on the URDF --
    never a handle/knob joint, a joint named *door* first, then the widest range."""
    movable = [j for j in joints if j["type"] in ("revolute", "prismatic", "continuous")]
    if override:
        for j in movable:
            if j["name"] == override:
                return j
        raise KeyError(f"joint {override!r} not in {[j['name'] for j in movable]}")
    cands = [j for j in movable if not re.search(r"handle|knob", j["name"], re.I)]
    if not cands:
        raise RuntimeError("authored URDF has no movable joint to articulate")
    return max(cands, key=lambda j: ((j["upper"] or 0.0) - (j["lower"] or 0.0))
               + (100.0 if "door" in j["name"].lower() else 0.0))

