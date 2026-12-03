"""Any standard URDF -> the source layout the gate battery's converter reads
(`simsure refine-urdf`).

Writes `<out>/<oid>/{<oid>.urdf, <oid>.json, partobj/<i>/<i>.obj, layout_report.json}`,
plus, only when the URDF has `<collision>` meshes, `partobj/<i>/collision/<k>.obj` and
`pred_colliders.json` (the URDF's own colliders; no arm reads them).
`refine.convert.build.converter_for(oid, arm, work, src_root=<out>)` then builds it like
any PhysXVerse object: same refinement ladder, same gates, no second copy of either.

**Why a front end and not a second converter.** The refinement ladder (CoACD, masses,
rest pose, joint refinements, ...) is what "sim-verified" means. The only thing
PhysXVerse-specific about it is the input layout, so that is the one thing this
replaces. The converter reads only that layout and refuses anything else
(`DroppedArticulation`).

**The layout it writes.** `+Y` up; every mesh in one global frame; every mesh link at the
world origin; each movable joint as
`rep(parent unit) -joint(origin = pivot)-> abstract_k -fixed(-pivot)-> rep(child unit)`,
where a unit is the set of links joined by fixed joints and `rep` its first mesh link.
Other mesh links of a unit hang off `rep` by `fixed(0)`; a unit with no mesh is just its
pivot link, so a multi-DOF chain survives as a chain. The converter reads joint `xyz` only
(never `rpy`), which is why every frame here is a pure translation and axes are written
in the world frame.

**The sidecar** (`gate_input.json`, optional; everything has a default):

    {"object_name": "armoire", "category": "furniture",
     "length_scale_to_m": 1.0,           # URDF units -> metres (applied after T_to_object)
     "slide_scale_to_m": 1.0,            # prismatic limits -> metres (default: length)
     "T_to_object": [[...4x4...]],       # URDF world -> object frame, +Z up
     "dimension": "60*40*180",           # W*D*H cm, only when the meshes are not metric
     "inertial": "placeholder",          # recorded; mass always comes from density
     "links": {"door": {"name": "door", "material": "wood", "density_kg_m3": 600}},
     "visuals": {"p3_vis": {"name": "handle", "material": "steel"}}}  # per visual, wins

A backbone with its own frame (PhysX-Omni's 64^3 voxel cube) declares it here; this module
holds no backbone-specific code.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import trimesh

from simsure.sources.generic_urdf.urdf_tree import MOVABLE, WELDED, UnsupportedURDF, read

#: Object frame (+Z up) -> the converter's raw frame (+Y up): (x, y, z) -> (x, z, -y).
RAW_FROM_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.asarray(v, float).ravel())


def _load(path: Path) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh", skip_materials=True, process=False)
    if not isinstance(m, trimesh.Trimesh) or len(m.vertices) == 0:
        raise UnsupportedURDF(f"mesh {path} has no triangles")
    return m


class _Frame:
    """URDF world (source units) -> raw frame (metres, +Y up)."""

    def __init__(self, side: dict):
        T = np.asarray(side.get("T_to_object") or np.eye(4), float)
        if T.shape != (4, 4):
            raise UnsupportedURDF("sidecar T_to_object must be 4x4")
        R = T[:3, :3]
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
            raise UnsupportedURDF("sidecar T_to_object must be a proper rotation + "
                                  "translation (scale goes in length_scale_to_m)")
        self.R, self.t = R, T[:3, 3]
        self.s = float(side.get("length_scale_to_m", 1.0))
        self.slide = float(side.get("slide_scale_to_m", self.s))

    def point(self, p: np.ndarray) -> np.ndarray:
        return (RAW_FROM_ZUP @ (self.s * (p @ self.R.T + self.t)).T).T

    def axis(self, a: np.ndarray) -> np.ndarray:
        v = RAW_FROM_ZUP @ self.R @ a
        return v / np.linalg.norm(v)


# TODO(hack): the URDF's own collision meshes are still staged, though the `pred` arm that
# read them is gone — dropping them changes `refine-urdf` output (files + report key) —
# stop staging them — once a `refine-urdf` output change is allowed.
#: Where a part's source hulls go: `partobj/<i>/<PRED_DIR>/<k>.obj`.
PRED_DIR = "collision"
#: The per-object map of those hulls (link, unit, part, file), beside `<oid>.json`.
PRED_FILE = "pred_colliders.json"


def _stage_collisions(links, members, find, parts_of, allv, fr, tmp: Path,
                      root: str) -> dict:
    """Bake every `<collision>` mesh into the raw frame and file it under a part.

    A hull belongs to its link's rigid unit (the body it collides for). Within the unit it
    goes to the part whose visual box is nearest its centroid, so the release mass rule
    (part mass spread over the part's own hulls) still applies. A part left with no hull
    keeps its mass on its visual (`convert._emit_group`). A unit with a visual but no hull
    is listed in `units_without_hulls`.
    """
    boxes = {i: (v.min(0), v.max(0)) for i, v in enumerate(allv)}
    out = {"links": {}, "units": {}, "hulls": [], "collisions_skipped": {}}
    count: dict[int, int] = {}
    for n, ln in links.items():
        if ln.collisions_skipped:
            out["collisions_skipped"][n] = list(ln.collisions_skipped)
        u = find(n)
        cand = [i for m in members[u] for i in parts_of.get(m, [])]
        rows = []
        for c in ln.collisions:
            if not cand:
                out["collisions_skipped"].setdefault(n, []).append(
                    f"{c.name}: its body has no visual mesh")
                continue
            try:
                m = _load(c.mesh).copy()
            except Exception as e:                                   # noqa: BLE001
                # never fatal: arms that ignore colliders must still lay this URDF out
                out["collisions_skipped"].setdefault(n, []).append(f"{c.name}: {e}")
                continue
            m.apply_transform(ln.T_world @ c.T_link)
            m.vertices = fr.point(np.asarray(m.vertices))
            ctr = np.asarray(m.vertices).mean(0)
            # distance from the hull centroid to each candidate part's box; own link first
            own = parts_of.get(n, [])
            i = min(cand, key=lambda i: (float(np.linalg.norm(
                np.maximum(boxes[i][0] - ctr, 0) + np.maximum(ctr - boxes[i][1], 0))),
                i not in own, i))
            k = count.get(i, 0)
            count[i] = k + 1
            d = tmp / "partobj" / str(i) / PRED_DIR
            d.mkdir(exist_ok=True)
            m.export(d / f"{k}.obj", file_type="obj", include_texture=False,
                     include_normals=False)
            row = {"link": n, "unit": u, "part": i, "name": c.name,
                   "file": f"partobj/{i}/{PRED_DIR}/{k}.obj", "src": str(c.mesh)}
            rows.append(row)
            out["hulls"].append(row)
        out["links"][n] = {"unit": u, "parts": parts_of.get(n, []),
                           "n_collisions": ln.n_collisions, "hulls": len(rows)}
    for u, ms in members.items():
        parts = [i for m in ms for i in parts_of.get(m, [])]
        if not parts:
            continue                   # a pivot-only unit: no body to collide
        out["units"][u] = {"links": ms, "parts": parts,
                           "hulls": sum(out["links"][m]["hulls"] for m in ms)}
    out["base_unit"] = find(root)
    out["hulls_total"] = len(out["hulls"])
    out["units_without_hulls"] = sorted(u for u, r in out["units"].items() if not r["hulls"])
    (tmp / PRED_FILE).write_text(json.dumps(out, indent=1))
    return out


def to_source(urdf: str | Path, out_root: str | Path, oid: str,
              sidecar: dict | str | Path | None = None,
              copy_files: list[str | Path] | None = None) -> dict:
    """Write the source layout for `oid` under `out_root`. Returns the layout report."""
    urdf = Path(urdf)
    side = (json.loads(Path(sidecar).read_text()) if isinstance(sidecar, (str, Path))
            else dict(sidecar or {}))
    fr = _Frame(side)
    links, joints, root = read(urdf)
    per_link = side.get("links") or {}

    # --- rigid units: links joined by fixed joints ------------------------------------
    unit = {n: n for n in links}

    def find(n):
        while unit[n] != n:
            unit[n] = unit[unit[n]]
            n = unit[n]
        return n

    for j in joints:
        if j.type == "fixed":
            unit[find(j.child)] = find(j.parent)
    order = list(links)                                   # URDF order, stable
    members: dict[str, list[str]] = {}
    for n in order:
        members.setdefault(find(n), []).append(n)
    mesh_links = [n for n in order if links[n].visuals]
    if not mesh_links:
        raise UnsupportedURDF("no link carries a mesh visual")
    # A part is one visual, not one link: parts are the material unit, and a rigid link
    # may hold several materials (our own export puts a whole vase, ceramic body and silk
    # petals, in one `base` link). Merging per link would give it one density and a
    # wrong mass, and it could topple where the source stands.
    parts_of: dict[str, list[int]] = {}
    part_rows: list[tuple[str, int]] = []
    for n in mesh_links:
        for vi in range(len(links[n].visuals)):
            parts_of.setdefault(n, []).append(len(part_rows))
            part_rows.append((n, vi))
    movable = [j for j in joints if j.type in MOVABLE]

    out = Path(out_root) / oid
    tmp = Path(out_root) / f".{oid}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "partobj").mkdir(parents=True)

    # --- meshes: one part per visual, baked into the raw frame ------------------------
    allv = []
    for i, (n, vi) in enumerate(part_rows):
        v = links[n].visuals[vi]
        m = _load(v.mesh).copy()
        m.apply_transform(links[n].T_world @ v.T_link)
        m.vertices = fr.point(np.asarray(m.vertices))
        (tmp / "partobj" / str(i)).mkdir()
        m.export(tmp / "partobj" / str(i) / f"{i}.obj", file_type="obj",
                 include_texture=False, include_normals=False)
        allv.append(np.asarray(m.vertices))

    # --- `<collision>` meshes (staged, read by no arm; see PRED_DIR) ------------------
    # Written only when the URDF has any, so a URDF without them lays out byte-identically.
    pred = (_stage_collisions(links, members, find, parts_of, allv, fr, tmp, root)
            if any(l.collisions or l.collisions_skipped for l in links.values()) else None)

    # --- the kinematic tree, in the converter's layout ---------------------------------
    L = ['<robot name="{}">'.format(oid), '  <link name="l_world"/>']
    J: list[str] = []
    for i in range(len(part_rows)):
        L.append(f'  <link name="l_{i}"><visual><origin xyz="0 0 0" rpy="0 0 0"/>'
                 f'<geometry><mesh filename="partobj/{i}/{i}.obj"/></geometry>'
                 f'</visual></link>')
    n_fixed = [0]

    def fixed(parent, child, xyz):
        n_fixed[0] += 1
        J.append(f'  <joint name="fixed_{n_fixed[0]}" type="fixed"><parent link="{parent}"/>'
                 f'<child link="{child}"/><origin xyz="{_fmt(xyz)}" rpy="0 0 0"/></joint>')

    report_joints = []
    k = [0]

    def emit(u: str, attach: str, attach_pos: np.ndarray) -> None:
        ml = [i for n in members[u] for i in parts_of.get(n, [])]
        if ml:
            rep = f"l_{ml[0]}"
            fixed(attach, rep, -attach_pos)
            for other in ml[1:]:
                fixed(rep, f"l_{other}", np.zeros(3))
            here, here_pos = rep, np.zeros(3)
        else:
            here, here_pos = attach, attach_pos
        for j in movable:
            if find(j.parent) != u:
                continue
            p = fr.point(j.pivot_world(links)[None])[0]
            a = fr.axis(j.axis_world(links))
            k[0] += 1
            ab = f"abstract_{k[0]}"
            L.append(f'  <link name="{ab}"/>')
            lim = ""
            lo, hi = j.lower, j.upper
            if j.type == "prismatic" and lo is not None and hi is not None:
                lo, hi = lo * fr.slide, hi * fr.slide
            if j.type in ("revolute", "prismatic") and lo is not None and hi is not None:
                lim = f'<limit lower="{lo:.9g}" upper="{hi:.9g}" effort="1000" velocity="10"/>'
            J.append(f'  <joint name="{j.name}" type="{j.type}"><parent link="{here}"/>'
                     f'<child link="{ab}"/><origin xyz="{_fmt(p - here_pos)}" rpy="0 0 0"/>'
                     f'<axis xyz="{_fmt(a)}"/>{lim}</joint>')
            report_joints.append({"name": j.name, "type": j.type, "parent_link": j.parent,
                                  "child_link": j.child, "pivot_link": ab,
                                  "pivot_m": p.round(6).tolist(),
                                  "axis": a.round(6).tolist(), "range": [lo, hi]})
            emit(find(j.child), ab, p)

    if not any(links[n].visuals for n in members[find(root)]):
        raise UnsupportedURDF(f"the root unit ({find(root)!r}) carries no mesh: nothing "
                              f"for the object to stand on")
    emit(find(root), "l_world", np.zeros(3))
    (tmp / f"{oid}.urdf").write_text("\n".join(L + J + ["</robot>"]) + "\n")

    # --- the sidecar the converter reads ----------------------------------------------
    V = np.vstack(allv)
    ext = V.max(0) - V.min(0)                  # raw frame: x, y (up), z
    per_visual = side.get("visuals") or {}
    parts = []
    for i, (n, vi) in enumerate(part_rows):
        vname = links[n].visuals[vi].name
        meta = {**(per_link.get(n) or {}), **(per_visual.get(vname) or {} if vname else {})}
        q = {"label": i, "name": meta.get("name") or vname or n}
        if meta.get("material"):
            q["material"] = meta["material"]
        if meta.get("density_kg_m3"):
            q["density"] = f"{float(meta['density_kg_m3']) / 1000.0:.6g} g/cm^3"
        # Anything else the converter reads per part (`priority_rank`, a dataset's own
        # `density` string, ...) passes through untouched.
        q.update({k: v for k, v in meta.items()
                  if k not in ("name", "material", "density_kg_m3", "label")})
        parts.append(q)
    info = {"object_name": side.get("object_name") or oid,
            "category": side.get("category") or "",
            # W*D*H in cm. Default: from these very meshes, so the converter's scale fit
            # (declared height / mesh height) is exactly 1 because the meshes are already
            # metric. A sidecar `dimension` is passed through instead, for a backbone
            # whose meshes are not metric and whose size is declared (PhysX-Omni's unit
            # voxel cube + `Dimension`): the converter's own fit then sets the scale.
            "dimension": side.get("dimension") or
                         f"{ext[0] * 100:.6g}*{ext[2] * 100:.6g}*{ext[1] * 100:.6g}",
            "parts": parts}
    (tmp / f"{oid}.json").write_text(json.dumps(info, indent=1))

    report = {
        "source_urdf": str(urdf), "oid": oid,
        "links": len(links), "mesh_links": len(mesh_links), "parts": len(part_rows),
        "units": len(members), "movable_joints": report_joints,
        # each URDF link's part labels (`partobj/<i>/`, model geoms `p<i>_*`): `names`
        "link_parts": {n: parts_of.get(n, []) for n in order},
        "part_names": [q["name"] for q in parts],
        "fixed_joints_folded": sum(1 for j in joints if j.type == "fixed"),
        # declared `fixed`: the child link's parts join its parent's body (`names`)
        "fixed_joints": [j.name for j in joints
                         if j.type == "fixed" and j.declared_type not in WELDED],
        # declared `floating` (a free part) and gated welded: the verdict does not test it
        "floating_welded": [j.name for j in joints if j.declared_type == "floating"],
        "collisions_ignored": sum(l.n_collisions for l in links.values()),
        "extent_m": {"x": float(ext[0]), "y_up": float(ext[1]), "z": float(ext[2])},
        "sidecar": {k: side.get(k) for k in ("length_scale_to_m", "slide_scale_to_m",
                                             "inertial") if k in side},
        "parts_without_density": [p["label"] for p in parts if "density" not in p],
        "notes": ["collision elements are ignored: the refiner builds its own colliders "
                  "(step S0 uses each part's visual mesh as its collider)",
                  "URDF <inertial> is ignored: mass = density x volume (default density "
                  "where none is declared)"],
    }
    if pred is not None:
        report["pred_colliders"] = {k: pred[k] for k in (
            "hulls_total", "units_without_hulls", "collisions_skipped")}
        report["notes"].append("collision meshes staged to partobj/<i>/collision/ "
                               "(listed in pred_colliders.json); no arm reads them")
    # Beside the object, verbatim: e.g. `object_prior.json` / `object_grounding.json`,
    # which the gates read to profile the object (standing, mounted, ...).
    for f in copy_files or []:
        shutil.copy2(f, tmp / Path(f).name)
    report["copied"] = [Path(f).name for f in copy_files or []]
    (tmp / "layout_report.json").write_text(json.dumps(report, indent=1))
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    return report


def stage_out(urdf: str, out: Path | None, copy: bool) -> Path:
    """`simsure stage generic_urdf <file.urdf> --out <dir>`: :func:`to_source` into
    `<out>/<stem>/`."""
    if out is None:
        raise ValueError("generic_urdf: give --out")
    urdf = Path(urdf)
    to_source(urdf, out, urdf.stem)
    return out / urdf.stem
