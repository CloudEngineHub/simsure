"""Readable part names for GRScenes, read off the object's STRUCTURE.

GRScenes ships no part labels at all: groups are `Group_<n>`, meshes `Component_<n>`,
`metadata.json` lists only materials, and the one semantic tag is the whole object's
category. With every name empty, a profiler can only say "whole object", so no GRScenes
part would get a handle, door or drawer intent.

The joint graph says what each part is:

* a part that does not move takes the source's own label where its USD group carries
  one (`Group_tv_screen_00` -> `tv_screen`, on some rigid objects); otherwise the
  carcass (root with the most geometry) is `body` and any other root is `part`;
* a prismatic leaf is a `drawer`, or a `sliding_panel` when it moves sideways (door /
  window objects, or a leaf thin across its slide -- `convert.DEPTH_PANEL_THIN`);
* a revolute leaf is a `dial` when small, a `door` on a vertical hinge, a `lid` on a
  horizontal hinge near the top, a `flap` on a horizontal hinge lower down (oven and
  dishwasher doors), else `rotating_part`; on a window object it is a `sash`.

Several of one kind are numbered top to bottom, then left to right (`drawer_1` is the
top drawer). Handles cannot be named: GRScenes merges each handle into its leaf's mesh
group, so a `handle` part would need re-staging the geometry, not a label.

Names are gate inputs, not just labels. `convert` reads them for the closure /
spinner role fallback, target choice and handle detection, so no name here may match
`convert.HANDLE_RE` (hence `dial`, not `knob`). Applying them to a staged object
changes what its next build sees; `PART_NAMES_RULE` is recorded in the meta so a record
says which rule named it.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

#: Bump when a rule below changes: the name is part of the prompt and of the build.
PART_NAMES_RULE = 1
UP = 1                    # the staged frame is Y-up (usd_source convention 1)
ALIGN = 0.9               # an axis this close to a coordinate axis counts as along it
SMALL_LEAF = 0.15         # a revolute leaf under this share of the object's size: dial
LID_TOP = 0.75            # a horizontal hinge this high up the object: a lid


#: `Group_<label>_<nn>` -- the source's own part label, on some rigid objects
#: (`Group_bicycle_handle_00`, `Group_tv_screen_00`). `default` / `Static` say nothing.
_GROUP_LABEL = re.compile(r"Group_([A-Za-z][A-Za-z_]*?)_?\d*$")
_NOT_A_LABEL = {"default", "static"}


def source_label(usd_group: str) -> str | None:
    """The source's part label from a USD group name, cleaned, or None."""
    m = _GROUP_LABEL.fullmatch(usd_group or "")
    if not m or m.group(1).lower().strip("_") in _NOT_A_LABEL:
        return None
    return m.group(1).lower().strip("_")


def name_parts(boxes: dict[int, tuple], joints: list[dict], carcass: int,
               said: str = "", groups: dict[int, str] | None = None) -> dict[int, str]:
    """``{part label: name}``.

    ``boxes``: ``{label: (lo, hi)}`` in the staged frame. ``joints``: dicts with
    ``type``, ``parent``, ``child`` (labels), ``axis``, ``pivot``. ``said``: the
    category / object name, lower-cased. ``groups``: ``{label: usd group name}``; a
    part that does not move takes the source's label from it when there is one.
    """
    from simsure.refine.convert.roles import DEPTH_PANEL_THIN, SIDEWAYS_SLIDE_CATEGORIES
    lo = np.min([b[0] for b in boxes.values()], axis=0)
    hi = np.max([b[1] for b in boxes.values()], axis=0)
    ext = hi - lo
    window = "window" in said
    sideways = any(w in said for w in SIDEWAYS_SLIDE_CATEGORIES)
    children = {j["child"] for j in joints}
    role: dict[int, str] = {}
    for p in boxes:
        if p == carcass:
            role[p] = "body"
        elif p not in children:
            role[p] = "part"
    for j in joints:
        p = j["child"]
        if p not in boxes:
            continue
        a = np.abs(np.asarray(j["axis"], float))
        a = a / max(float(np.linalg.norm(a)), 1e-12)
        k = int(np.argmax(a))
        b_lo, b_hi = (np.asarray(v, float) for v in boxes[p])
        leaf = b_hi - b_lo
        if j["type"] == "prismatic":
            thin = False
            if k != UP and a[k] >= ALIGN:
                perp = next(i for i in (0, 2) if i != k)
                thin = leaf[perp] / max(ext[perp], 1e-12) <= DEPTH_PANEL_THIN
            role[p] = ("sash" if window else
                       "sliding_panel" if (sideways or thin) else "drawer")
            continue
        if window:
            role[p] = "sash"
        elif float(leaf.max()) < SMALL_LEAF * float(ext.max()):
            role[p] = "dial"
        elif a[UP] >= ALIGN:
            role[p] = "door"
        elif a[UP] <= 1 - ALIGN:
            piv_h = (float(np.asarray(j["pivot"], float)[UP]) - lo[UP]) / max(ext[UP], 1e-12)
            role[p] = "lid" if piv_h >= LID_TOP else "flap"
        else:
            role[p] = "rotating_part"
    for p in boxes:                      # fixed parts: the source's label wins
        if role.get(p) in ("body", "part"):
            role[p] = source_label((groups or {}).get(p, "")) or role[p]

    by: dict[str, list[int]] = defaultdict(list)
    for p, r in role.items():
        by[r].append(p)
    out: dict[int, str] = {}
    for r, ps in by.items():
        if len(ps) == 1:
            out[ps[0]] = r
            continue
        cen = {p: (np.asarray(boxes[p][0]) + np.asarray(boxes[p][1])) / 2 for p in ps}
        for n, p in enumerate(sorted(ps, key=lambda q: (-cen[q][UP], cen[q][0])), 1):
            out[p] = f"{r}_{n}"
    return out


def _staged(d: Path) -> tuple[dict, dict, list[dict], int]:
    """(meta, boxes, joints, carcass) from one staged object directory."""
    import trimesh

    from simsure.refine.convert.urdf import parse_urdf
    meta = json.loads((d / f"{d.name}.json").read_text())
    links, js = parse_urdf(d / f"{d.name}.urdf")
    boxes = {}
    for pt in meta["parts"]:
        p = int(pt["label"])
        m = trimesh.load(d / "partobj" / str(p) / f"{p}.obj", force="mesh",
                         skip_materials=True, process=False)
        boxes[p] = (m.vertices.min(0), m.vertices.max(0))
    # carcass -(dof)-> abstract_n -fixed-> l_<pid>  (usd_source._urdf)
    fixed_child = {j.parent: j.child for j in js if j.type == "fixed"}
    joints = []
    for j in js:
        if j.type == "fixed":
            continue
        leaf = links.get(fixed_child.get(j.child, ""))
        par = links.get(j.parent)
        if leaf is None or leaf.mesh_part is None or par is None:
            continue
        joints.append({"type": j.type, "parent": par.mesh_part,
                       "child": leaf.mesh_part, "axis": j.axis, "pivot": j.origin})
    root = next(j.child for j in js if j.parent == "l_world")
    return meta, boxes, joints, links[root].mesh_part


def relabel(d: Path, apply: bool = False) -> dict:
    """Name one staged object's parts. With ``apply``, rewrite its meta in place
    (temp file + `os.replace`)."""
    meta, boxes, joints, carcass = _staged(Path(d))
    said = " ".join(str(meta.get(k) or "") for k in ("category", "object_name")).lower()
    groups = {int(pt["label"]): pt.get("usd_group", "") for pt in meta["parts"]}
    names = name_parts(boxes, joints, carcass, said, groups)
    if apply:
        for pt in meta["parts"]:
            pt["name"] = names.get(int(pt["label"]), "")
        meta["part_names_rule"] = PART_NAMES_RULE
        tmp = Path(d) / f".{Path(d).name}.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, Path(d) / f"{Path(d).name}.json")
    return names
