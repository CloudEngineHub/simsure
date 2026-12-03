"""Which model body and joint each name of the input URDF became (`simsure refine-urdf`).

The converter renames everything: a link becomes part `p<i>` in a body such as `base` or
`leaf_abstract_1_m`, the tested joint becomes `j_target`, the other movable joints `j_1`,
`j_2`, ... This reads the final `model.xml` (and `convert_info.json` beside it) and the
staging report (`to_source`: `link_parts`, `part_names`, `movable_joints[].pivot_link`) and
maps the user's names onto it, as the verify record's `name_map` does for an authored MJCF.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from simsure.core.fileio import atomic_write

#: written beside the model
FILE = "name_map.json"


def _part_of(geom: str) -> int | None:
    """The part label a converter geom name carries: `p3`, `p3_vis`, `p3_c0`, `p3_gsd12`,
    `handle_col_3_1`."""
    m = re.match(r"p(\d+)(?:_|$)", geom) or re.match(r"handle_col_(\d+)_", geom)
    return int(m.group(1)) if m else None


def name_map(model_xml: str | Path, layout: dict) -> dict:
    """``{"links": {urdf link: [model bodies]}, "joints": {urdf joint: model joint | None},
    "fixed_joints": [urdf joints]}``.

    A link lists the bodies holding its parts' geoms and, for a moving part, the body
    that carries its joint (`leaf_abstract_1` holds `j_target`, its child
    `leaf_abstract_1_m` the geoms); a link with no mesh lists none. A joint maps to the
    joint of the body its moving part hangs from (`leaf_<pivot link>`); None = no movable
    joint in the model: a fixed joint (also in ``fixed_joints``: its child link's parts
    are in its parent's body), a joint welded at rest, or one not built."""
    model_xml = Path(model_xml)
    root = ET.parse(model_xml).getroot()
    geom_body: dict[str, str] = {}
    body_joint: dict[str, str | None] = {}
    parent: dict[str, str | None] = {}
    for b in root.iter("body"):
        for c in b.findall("body"):
            parent[c.get("name")] = b.get("name")
        for g in b.findall("geom"):
            if g.get("name"):
                geom_body[g.get("name")] = b.get("name")
        j = next((j for j in b.findall("joint") if j.get("type") != "free"), None)
        body_joint[b.get("name")] = j.get("name") if j is not None else None

    def joint_body(b: str | None) -> str | None:
        """``b`` or the nearest body above it that carries a joint (None: none does)."""
        while b is not None and body_joint.get(b) is None:
            b = parent.get(b)
        return b
    # geoms named after the part's name, not its label (the handle: `handle_bar`)
    info_p = model_xml.parent / "convert_info.json"
    info = json.loads(info_p.read_text()) if info_p.is_file() else {}
    handle = set(info.get("handle_part_names") or [])
    names = layout.get("part_names") or []
    links = {}
    for link, parts in (layout.get("link_parts") or {}).items():
        bodies = {b for g, b in geom_body.items() if _part_of(g) in parts}
        if any(i < len(names) and names[i] in handle for i in parts) \
                and info.get("handle_geom") in geom_body:
            bodies.add(geom_body[info["handle_geom"]])
        bodies |= {jb for b in bodies if (jb := joint_body(b)) is not None}
        links[link] = sorted(bodies)
    joints = {j["name"]: body_joint.get(f"leaf_{j.get('pivot_link')}")
              for j in layout.get("movable_joints") or []}
    fixed = list(layout.get("fixed_joints") or [])
    for name in [*(layout.get("floating_welded") or []), *fixed]:
        joints.setdefault(name, None)
    return {"links": links, "joints": joints, "fixed_joints": fixed}


def write(model_dir: str | Path, layout: dict) -> dict:
    """:func:`name_map` of `<model_dir>/model.xml`, also written to
    `<model_dir>/name_map.json`."""
    m = name_map(Path(model_dir) / "model.xml", layout)
    # URDF names as written (`Drawer_Ü`, not `Drawer_\u00dc`)
    atomic_write(Path(model_dir) / FILE, json.dumps(m, indent=1, ensure_ascii=False))
    return m
