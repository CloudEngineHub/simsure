"""A SimReady package -> the staged source layout the refinement ladder reads.

The package goes through the same front end every URDF does (`generic_urdf.to_source`):
this module only writes a URDF + sidecar from the USD, so the ladder, gates and verdicts
are the PhysXVerse code path, unmodified. What SimReady provides beyond geometry and
joints is carried where the converter already reads it:

* per part (one part per mesh): the bound physics material's density (`density`,
  g/cm^3 text, read by `source_density`), its dynamic friction (`declared_friction`),
  and the material word parsed from the visual material name (`m_opaque__metal__
  painted_white_a01` -> `metal`);
* per object: the as-released total mass (`declared.mass_kg`, the compiled MuJoCo
  payload's mass, the same number `to_mjcf` builds), which `convert.declared_mass`
  makes the total on every arm, as for UniPhys. Only declared when every collider's
  mass is authored (see `stage`).

The URDF: one link per rigid body. A movable joint's child link sits at the joint
pivot with world-aligned axes, so `urdf_tree` reads the pivot from the link origin and
the axis straight from `<axis>`; meshes are written in their link's frame. Welds
(fixed joints, free bodies) and flips come from `tree.build`, recorded in
`<oid>.json["simready"]["tree_notes"]`.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import trimesh

from simsure.sources.simready import tree as TR
from simsure.sources.simready import usd_read as U

#: bump when the staged layout changes (the completion marker carries it)
STAGE_VERSION = 2   # 2: flipped joints keep their range; declared mass only when fully authored

#: SimReady material names: `m_<opacity>__<class>__<finish...>_<variant>`
_MAT = re.compile(r"^m_[a-z]+__([a-z]+)__")


def material_word(name: str | None) -> str | None:
    m = _MAT.match(name or "")
    return m.group(1) if m else None


def part_name(mesh_path: str) -> str:
    """`/RootNode/Geometry/door_01_obj_00/door_01_mesh_00` -> `door`."""
    leaf = mesh_path.rsplit("/", 1)[-1]
    base = re.sub(r"_(mesh|obj)_\d+$", "", leaf)
    base = re.sub(r"_\d+$", "", base)
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", base).replace("_", " ").lower() or leaf


def object_name(p: U.Package) -> tuple[str, str]:
    """(object_name, category). The wikidata class label if the package carries one,
    else the package name without its variant suffix (`appliance_dishwasher_a01` ->
    `appliance dishwasher`); category = the name's first token."""
    if re.fullmatch(r"D\d{5}", p.name) and p.metadata.get("asset_name"):
        # Palatial: the package name is an id (`D00241`); the name is `asset_name`
        # (`Cupboard`) and the category its semantic class (`furniture`)
        nm = str(p.metadata["asset_name"]).lower()
        return nm, ((p.semantics.get("class") or [None])[0] or nm.split()[0])
    base = re.sub(r"_[a-z]\d{2}$", "", p.name)
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", base).replace("_", " ").lower().split()
    wk = (p.semantics.get("wikidata_class") or [None])[0]
    return (wk or " ".join(words) or p.name), (words[0] if words else "")


def _fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def write_urdf(p: U.Package, d: Path) -> tuple[Path, dict, list[str]]:
    """URDF + per-visual sidecar entries under `d`; returns (urdf, visuals, notes)."""
    t = TR.build(p)
    mpu = p.meters_per_unit
    (d / "meshes").mkdir(parents=True, exist_ok=True)
    origin = {t.root: np.zeros(3)}          # link frame (world-aligned) per body, metres
    for e in t.edges:
        if e.joint is not None:
            origin[e.child] = np.asarray(e.joint.pos_world, float) * mpu
        else:
            origin[e.child] = origin[e.parent]
    links, joints, visuals = [], [], {}
    k = 0
    for b in [t.root] + [e.child for e in t.edges]:
        vis = []
        for m in t.meshes_of.get(b, []):
            if not m.visual:             # a guide collider: the ladder builds its own
                continue
            k += 1
            vname = f"v{k}"
            T = np.asarray(m.T_world, float)
            v = (np.c_[m.verts, np.ones(len(m.verts))] @ T.T)[:, :3] * mpu - origin[b]
            trimesh.Trimesh(v, m.faces, process=False).export(
                d / "meshes" / f"{vname}.obj", file_type="obj")
            vis.append(f'<visual name="{vname}"><origin xyz="0 0 0" rpy="0 0 0"/>'
                       f'<geometry><mesh filename="meshes/{vname}.obj"/></geometry></visual>')
            q = {"name": part_name(m.path)}
            w = material_word(m.visual_material)
            if w:
                q["material"] = w
            if m.density:
                q["density_kg_m3"] = m.density / mpu ** 3
            if m.friction is not None:
                q["declared_friction"] = m.friction
            q["usd_path"] = m.path
            visuals[vname] = q
        links.append(f'  <link name="{_lname(b, t)}">{"".join(vis)}</link>')
    for e in t.edges:
        rel = origin[e.child] - origin[e.parent]
        if e.joint is None:
            joints.append(f'  <joint name="weld_{len(joints)}" type="fixed">'
                          f'<parent link="{_lname(e.parent, t)}"/><child link="{_lname(e.child, t)}"/>'
                          f'<origin xyz="{_fmt(rel)}" rpy="0 0 0"/></joint>')
            continue
        j = e.joint
        kind = j.type
        lim = ""
        if e.lower is not None and e.upper is not None:
            s = 1.0 if kind == "revolute" else mpu
            lim = (f'<limit lower="{e.lower * s:.9g}" upper="{e.upper * s:.9g}" '
                   f'effort="1000" velocity="10"/>')
        elif kind == "revolute":
            kind = "continuous"
        joints.append(f'  <joint name="{t.joint_name(j.path)}" type="{kind}">'
                      f'<parent link="{_lname(e.parent, t)}"/><child link="{_lname(e.child, t)}"/>'
                      f'<origin xyz="{_fmt(rel)}" rpy="0 0 0"/><axis xyz="{_fmt(e.axis)}"/>'
                      f'{lim}</joint>')
    urdf = d / "model.urdf"
    urdf.write_text(f'<robot name="{_safe(p.name)}">\n' + "\n".join(links + joints)
                    + "\n</robot>\n")
    return urdf, visuals, list(t.notes)


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", s.rsplit("/", 1)[-1]) or "x"


def _lname(b: str, t: TR.Tree) -> str:
    return "root" if b == t.root else "b_" + _safe(b)


def stage(pkg: str | Path, out_root: str | Path, oid: str | None = None) -> dict:
    """Write `<out_root>/<oid>/` (the converter's layout); returns the layout report."""
    from simsure.sources.generic_urdf.to_source import to_source
    from simsure.sources.simready import to_mjcf
    pkg = Path(pkg)
    p = U.read(pkg)
    oid = oid or p.name
    work = Path(out_root) / f".{oid}.build"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        urdf, visuals, notes = write_urdf(p, work)
        shipped = to_mjcf.write(p, work / "as_shipped")
        name, cat = object_name(p)
        side = {"object_name": name, "category": cat, "length_scale_to_m": 1.0,
                "visuals": visuals, "inertial": "trusted"}
        rep = to_source(urdf, out_root, oid, sidecar=side)
        info_p = Path(out_root) / oid / f"{oid}.json"
        info = json.loads(info_p.read_text())
        # a total is declared only when every collider's mass is authored: one built from
        # the UsdPhysics default density is ours, not NVIDIA's, and must not override the
        # ladder's own mass model
        if shipped["mass_defaulted_colliders"]:
            info["declared_skipped"] = (f"{shipped['mass_defaulted_colliders']} colliders "
                                        f"author no mass or density")
        else:
            info["declared"] = {"mass_kg": round(float(shipped["mass_kg"]), 6),
                                "mass_from": "the MuJoCo payload as published (to_mjcf)"}
        info["simready"] = {"package": p.name, "root_usd": p.root_usd,
                            "stage_version": STAGE_VERSION, "tree_notes": notes,
                            "to_mjcf_notes": shipped["notes"], "semantics": p.semantics,
                            "license": p.metadata.get("license"),
                            "validation": p.metadata.get("validation"),
                            "asset_type": p.metadata.get("asset_type")}
        tmp = info_p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(info, indent=1, default=float))
        tmp.replace(info_p)
        rep["declared_mass_kg"] = (info.get("declared") or {}).get("mass_kg")
        return rep
    finally:
        shutil.rmtree(work, ignore_errors=True)
