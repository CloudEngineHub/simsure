"""Read an emitted URDF back (links, joints, masses, every frame) for the round-trip tests
of `simsure.dataset.urdf.emit`. A verifier that reads only counts and masses cannot see
a joint placed metres from its real axis."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from simsure.dataset.urdf import _I3, _compose, rpy_to_mat


def _xyz(el, attr, default=(0.0, 0.0, 0.0)):
    if el is None or el.get(attr) is None:
        return list(default)
    return [float(x) for x in el.get(attr).split()]


def parse_back(urdf_path: str | Path) -> dict:
    root = ET.parse(str(urdf_path)).getroot()
    links = {}
    for l in root.iter("link"):
        mass, com = 0.0, [0.0, 0.0, 0.0]
        inl = l.find("inertial")
        if inl is not None:
            mel = inl.find("mass")
            if mel is not None:
                mass = float(mel.get("value"))
            com = _xyz(inl.find("origin"), "xyz")
        geoms = {}
        for kind in ("visual", "collision"):
            for g in l.findall(kind):
                o = g.find("origin")
                mesh = g.find("./geometry/mesh")
                geoms[g.get("name") or f"{kind}{len(geoms)}"] = {
                    "kind": kind, "xyz": _xyz(o, "xyz"), "rpy": _xyz(o, "rpy"),
                    "mesh": None if mesh is None else mesh.get("filename")}
        links[l.get("name")] = {
            "mass_kg": mass, "com": com,
            "n_visual": len(l.findall("visual")),
            "n_collision": len(l.findall("collision")),
            "geoms": geoms,
        }
    joints = {}
    for j in root.iter("joint"):
        o = j.find("origin")
        joints[j.get("name")] = {
            "type": j.get("type"),
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "xyz": _xyz(o, "xyz"), "rpy": _xyz(o, "rpy"),
            "axis": _xyz(j.find("axis"), "xyz", (1.0, 0.0, 0.0)),
        }
    return {"name": root.get("name"), "links": links, "joints": joints}


def roots(parsed: dict) -> list[str]:
    """Links with no parent joint. More than one = the URDF is not a tree."""
    children = {j["child"] for j in parsed["joints"].values()}
    return sorted(set(parsed["links"]) - children)


def world_frames(parsed: dict) -> dict[str, tuple]:
    """Each link's `(t, R)` in the root link's frame, at joint value 0. Unreachable links
    are absent."""
    rs = roots(parsed)
    out: dict[str, tuple] = {r: (np.zeros(3), _I3.copy()) for r in rs[:1]}
    by_parent: dict[str, list[dict]] = {}
    for j in parsed["joints"].values():
        by_parent.setdefault(j["parent"], []).append(j)
    stack = list(out)
    while stack:
        p = stack.pop()
        for j in by_parent.get(p, []):
            if j["child"] in out:
                continue                          # a cycle; do not spin on it
            out[j["child"]] = _compose(
                out[p], (np.asarray(j["xyz"], float), rpy_to_mat(j["rpy"])))
            stack.append(j["child"])
    return out
