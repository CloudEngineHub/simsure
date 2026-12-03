"""Authored Objaverse packages: emit one from a part split + joints, nest chained joints,
and stage a package into the PhysXVerse layout the converter reads.

`_parse_package` / `_resolve_urdf` live in `simsure.refine.rigid_package.urdf` (the
Objaverse-rigid converter reads them too; refine sits below sources) and are re-exported.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from simsure.refine.rigid_package import ladder as ovj
from simsure.refine.rigid_package.urdf import (  # noqa: F401  (re-exported)
    _origin_T, _parse_package, _resolve_urdf)
from simsure.core.fileio import atomic_json


# ------------------------------------------------------------------------- store helpers
def read(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


# --------------------------------------------------------------------- part split reader
@dataclass
class NodeRange:
    node: str
    geom: str
    start: int
    end: int
    transform: np.ndarray


@dataclass
class SceneMesh:
    mesh: trimesh.Trimesh                    # concatenated, raw frame, process=False
    ranges: list = field(default_factory=list)   # [NodeRange] in face order
    scene: trimesh.Scene | None = None

    def layout_hash(self) -> str:
        h = hashlib.sha1()
        for r in self.ranges:
            h.update(f"{r.node}|{r.geom}|{r.end - r.start};".encode())
        return h.hexdigest()[:16]


def load_scene(glb_path) -> SceneMesh:
    """Concatenate every mesh instance of the GLB in the raw frame, in a fixed order.

    One entry per (node instance, geometry); a multi-material glTF mesh arrives as one
    geometry per primitive, so ranges are also per material."""
    sc = trimesh.load(str(glb_path), force="scene")
    V, F, ranges, off_v, off_f = [], [], [], 0, 0
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry.get(gname)
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        v = trimesh.transform_points(np.asarray(g.vertices, float), np.asarray(T, float))
        V.append(v)
        F.append(np.asarray(g.faces, np.int64) + off_v)
        ranges.append(NodeRange(str(node), str(gname), off_f, off_f + len(g.faces),
                                np.asarray(T, float)))
        off_v += len(v)
        off_f += len(g.faces)
    if not ranges:
        raise ValueError(f"{glb_path}: no triangle geometry")
    mesh = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False)
    return SceneMesh(mesh, ranges, sc)



def _read_parts(parts_json):
    if isinstance(parts_json, dict):
        return parts_json, None
    p = Path(parts_json)
    if p.is_dir():
        p = p / "parts.json"
    return json.loads(p.read_text()), p.parent


def load_face_parts(glb_path, parts_json, faces_npz=None, search_dirs=(),
                    scene: SceneMesh | None = None):
    """(SceneMesh, face_part int array, part_ids list, parts dict), checked for layout.

    ``faces_npz`` defaults to the ``part_faces.npz`` next to ``parts_json`` (a path),
    then to each of ``search_dirs``."""
    parts, pdir = _read_parts(parts_json)
    cands = [Path(faces_npz)] if faces_npz else []
    if pdir is not None:
        cands.append(pdir / "part_faces.npz")
    cands += [Path(d) / "part_faces.npz" for d in search_dirs]
    npz = next((c for c in cands if c.exists()), None)
    if npz is None:
        raise FileNotFoundError(f"part_faces.npz not found (tried {[str(c) for c in cands]})")
    z = np.load(npz)
    sm = scene or load_scene(glb_path)
    if int(z["n_faces"]) != len(sm.mesh.faces) or str(z["layout"]) != sm.layout_hash():
        raise ValueError(f"{npz} was built from a different GLB layout than {glb_path}")
    return sm, z["face_part"].astype(np.int64), [str(s) for s in z["part_ids"]], parts


def part_scene(glb_path, parts_json, part_ids: list[str], faces_npz=None) -> trimesh.Scene:
    """Union of ``part_ids`` as a Scene in the raw frame, keeping per-geometry
    materials/UVs/textures: one geometry per (node, source geometry) that has faces in
    the set, cut with ``submesh`` so face UVs and the material survive."""
    sm, fp, ids, _ = load_face_parts(glb_path, parts_json, faces_npz)
    want = np.isin(fp, [ids.index(i) for i in part_ids])
    out = trimesh.Scene()
    for k, r in enumerate(sm.ranges):
        local = np.where(want[r.start:r.end])[0]
        if not len(local):
            continue
        g = sm.scene.geometry[r.geom]
        sub = g.submesh([local], append=True) if len(local) < len(g.faces) else g.copy()
        sub.apply_transform(r.transform)
        out.add_geometry(sub, node_name=f"{r.node}__{k}", geom_name=f"{r.geom}__{k}")
    return out


# ---------------------------------------------------------------------------------- emit
def joint_name(k: int) -> str:
    """URDF name of the k-th authored joint (0-based); joint 0 keeps the one-joint name."""
    return "joint_base_leaf" if k == 0 else f"joint_base_leaf_{k + 1}"


def emit_package(uid: str, out: Path, *, moving: list[str], parent_parts: list[str],
                 joint: dict | None, scale: float | None,
                 more: list[tuple[list[str], dict]] | None = None,
                 work_root: Path, glb_path: Path) -> Path:
    """Write the authored URDF package `convert_authored` reads.

    ``work_root``: the run root whose `work/<uid>/` holds the part split (`parts.json`,
    `part_faces.npz`). ``glb_path``: the object's GLB.

    In the package convention, which is raw glTF Y-up rotated Rx(+90) to Z-up (the one
    `convert_authored` reads), scaled to metres. The up correction is not applied here: it is passed to `convert_authored(up_axis=...)`,
    which re-stands the package before any collider is built -- applying it twice is
    the easiest way to lay a cabinet back down.

    One visual file per part, each its own `<visual>` in its link. `convert_authored`
    makes one piece per visual file and S0 hulls each piece, so a single merged carcass
    file would make the whole carcass one convex hull at S0, swallowing its drawers and
    doors -- not the PhysXVerse vanilla arm (a hull per part).

    ``more``: further (moving parts, joint) pairs, each its own leaf link on the base
    (`leaf_2`, `joint_base_leaf_2`, ...). No part may be in two leaves or in
    ``parent_parts``. Every leaf hangs off the base: nested mechanisms (a knob on a
    door) are out of scope here.
    """
    out = Path(out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    wd = Path(work_root) / "work" / uid
    pj = wd / "parts.json"          # a path: with a dict, part_faces.npz is not found
    s = float(scale or 1.0)
    Rx = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    T = Rx @ np.diag([s, s, s, 1.0])

    def write_parts(ids, prefix, shift=None):
        files = []
        for pid in ids:
            sc = part_scene(glb_path, pj, [pid])
            if not sc.geometry:
                continue
            sc.apply_transform(T)
            if shift is not None:
                sc.apply_translation(shift)
            f = f"{prefix}_{pid}.glb"
            sc.export(out / "meshes" / f)
            files.append(f)
        return files

    pairs = ([(moving, joint)] if joint is not None and moving else []) + list(more or [])
    seen: set = set()
    for mv, _ in pairs:
        if seen & set(mv) or set(mv) & set(parent_parts):
            raise ValueError(f"emit_package: part sets overlap ({mv})")
        seen |= set(mv)
    base_files = write_parts(parent_parts, "base")
    links = [("base", base_files)]
    jxml = ""
    for k, (mv, jt) in enumerate(pairs):
        leaf = "leaf" if k == 0 else f"leaf_{k + 1}"
        pivot = (T @ np.r_[np.asarray(jt["pivot"], float), 1.0])[:3]
        axis = Rx[:3, :3] @ np.asarray(jt["axis"], float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        links.append((leaf, write_parts(mv, leaf, shift=-pivot)))
        lo, hi = jt["range"]
        if jt["type"] == "prismatic":
            lo, hi = lo * s, hi * s
        jtype = "revolute" if jt["type"] == "revolute" else "prismatic"
        jxml += (f'  <joint name="{joint_name(k)}" type="{jtype}">\n'
                 f'    <parent link="base"/><child link="{leaf}"/>\n'
                 f'    <origin xyz="{pivot[0]:.6f} {pivot[1]:.6f} {pivot[2]:.6f}" '
                 f'rpy="0 0 0"/>\n'
                 f'    <axis xyz="{axis[0]:.6f} {axis[1]:.6f} {axis[2]:.6f}"/>\n'
                 f'    <limit lower="{lo:.6f}" upper="{hi:.6f}" effort="100" '
                 f'velocity="1"/>\n  </joint>\n')
    lxml = ""
    for name, files in links:
        vis = "".join(f'    <visual><origin xyz="0 0 0"/><geometry><mesh '
                      f'filename="./meshes/{f}"/></geometry></visual>\n' for f in files)
        lxml += (f'  <link name="{name}">\n{vis}    <inertial><mass value="1.0"/>'
                 f'<inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>'
                 f'</inertial>\n  </link>\n')
    (out / "model.urdf").write_text(
        f'<?xml version="1.0"?>\n<robot name="{uid[:8]}">\n{lxml}{jxml}</robot>\n')
    atomic_json(out / "pa_info.json", {
        "uid": uid, "moving": moving, "parent_parts": parent_parts, "scale": s,
        "joint_raw": joint, "convention": "raw glTF -> Rx(+90) Z-up, scaled",
        "joints": [{"name": joint_name(k), "moving": mv, "joint_raw": jt}
                   for k, (mv, jt) in enumerate(pairs)],
        "files": {n: f for n, f in links}})
    return out


# ----------------------------------------------------------------------- joints + nesting
AUTHOR = {"qwen": "qwen", "qwen_v3": "qwen_v3", "opus": "opus"}


def joint_reviews(rec: dict) -> dict[str, dict]:
    """{URDF joint name: review} in the record's joint order (= emit order)."""
    out = {}
    for k, j in enumerate(rec.get("joints") or []):
        sol = j.get("sol") or {}
        out[joint_name(k)] = {
            "build": j.get("build"), "author": AUTHOR.get(rec.get("source"), rec.get("source")),
            "author_model": rec.get("author"),
            "reviewer": sol.get("model"), "verdict": sol.get("verdict"),
            "confidence": sol.get("confidence"), "problems": sol.get("problems"),
            "reasoning": sol.get("reasoning"), "first_review": rec.get("first_review"),
            "static_check": (j.get("verify_joint") or {}).get("verdict"),
            "template": j.get("template"), "anchor": j.get("parent")}
    return out



def leaf_name(k: int) -> str:
    return "leaf" if k == 0 else f"leaf_{k + 1}"


def nest(pkg: Path, rec: dict) -> list[str]:
    """Re-parent each joint whose anchor part is moved by another kept joint (a knob on a
    door, a hinge chain of screen panels) onto that joint's leaf, in `pkg/model.urdf`.

    emit_package hangs every leaf off the base; the authors anchored these joints on a
    moving part, so in the all-joints release model the child must ride with its parent.
    Every leaf's frame is its joint's pivot (meshes shifted by -pivot, rpy 0), so the
    nested origin is pivot_child - pivot_parent, both read from the emitted (global) origins.
    Anchor cycles are left flat. Returns the re-parented joint names."""
    import re
    js = rec.get("joints") or []
    owner = {p: k for k, j in enumerate(js) for p in j.get("moving") or []}
    parent = {k: owner[j["parent"]] for k, j in enumerate(js)
              if j.get("parent") in owner and owner[j["parent"]] != k}

    def cyclic(k):
        seen = set()
        while k in parent:
            if k in seen:
                return True
            seen.add(k)
            k = parent[k]
        return False
    parent = {k: m for k, m in parent.items() if not cyclic(k)}
    if not parent:
        return []
    urdf = pkg / "model.urdf"
    txt = urdf.read_text()
    pat = r'(<joint name="{}" type="\w+">\s*<parent link=")base("/><child link="{}"/>\s*<origin xyz=")([^"]+)(")'
    org = {}
    for k in range(len(js)):
        m = re.search(pat.format(joint_name(k), leaf_name(k)), txt)
        if m:
            org[k] = [float(x) for x in m.group(3).split()]
    done = []
    for k, m in parent.items():
        if k not in org or m not in org:
            continue
        rel = " ".join(f"{a - b:.6f}" for a, b in zip(org[k], org[m]))
        txt, n = re.subn(pat.format(joint_name(k), leaf_name(k)),
                         lambda x: f"{x.group(1)}{leaf_name(m)}{x.group(2)}{rel}{x.group(4)}", txt)
        if n:
            done.append(joint_name(k))
    urdf.write_text(txt)
    return done



# --------------------------------------------------------------------------- authored stage
#: Z-up (package) -> Y-up (PhysXVerse): new = R @ old, so new_y = old_z, new_z = -old_y
R_ZUP_TO_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
MOVABLE = ("revolute", "prismatic", "continuous")
KIND = {"revolute": "C", "continuous": "C", "prismatic": "B"}
PRIOR_FILES = ("object_prior.json", "object_grounding.json", "object_travel.json",
               "views.png", "views_meta.json")
STAGE_VERSION = 1


def _f(x: float) -> str:
    return f"{float(x):.7g}"


class StageError(ValueError):
    pass


def _solid_png(rgba) -> bytes:
    import io
    from PIL import Image
    c = tuple(int(round(255 * max(0.0, min(1.0, float(x))))) for x in (list(rgba) + [1.0])[:4])
    b = io.BytesIO()
    Image.new("RGBA", (4, 4), c).save(b, "PNG")
    return b.getvalue()


def _world_transforms(links: dict, joints: list[dict], root: str) -> dict[str, np.ndarray]:
    Tw = {root: np.eye(4)}
    pending = list(joints)
    while pending:
        progressed = False
        for j in list(pending):
            if j["parent"] in Tw:
                Tw[j["child"]] = Tw[j["parent"]] @ j["T"]
                pending.remove(j)
                progressed = True
        if not progressed:
            raise StageError("authored URDF joint tree is disconnected")
    return Tw


def plan(links: dict, joints: list[dict], root: str,
         weld: set | frozenset = frozenset()) -> tuple[dict, list[dict]]:
    """`(group_of_link, movable)`: every link's group (0 = carcass, k = the k-th movable
    joint's rigid subtree) and the movable joints in tree order, each with its group and
    its parent group. Fixed joints, and movable ones named in `weld` (the reviewer's
    vetoes), merge a child into its parent's group. Pure."""
    by_parent: dict[str, list[dict]] = {}
    for j in joints:
        by_parent.setdefault(j["parent"], []).append(j)
    group_of = {root: 0}
    movable, stack = [], [root]
    while stack:
        p = stack.pop(0)
        for j in by_parent.get(p, []):
            if j["type"] in MOVABLE and j["name"] not in weld:
                g = len(movable) + 1
                movable.append({**j, "group": g, "parent_group": group_of[p]})
                group_of[j["child"]] = g
            else:
                group_of[j["child"]] = group_of[p]
            stack.append(j["child"])
    return group_of, movable


def stage(pkg_dir: Path, dst_root: Path, uid: str, *, up_raw=None, prior_dir: Path | None = None,
          meta: dict | None = None, weld: set | frozenset = frozenset()) -> Path:
    """Write the staged object; return `dst_root/uid`. Raises StageError when the package
    cannot be expressed (no mesh, disconnected tree)."""
    urdf = _resolve_urdf(str(pkg_dir))
    src = urdf.parent
    links, joints, root = _parse_package(urdf)
    # A reversed URDF limit (lower > upper, e.g. 0..-1.9 from an authoring agent) is the
    # same reachable travel written backwards. convert_authored tolerates it; PhysXVerse's
    # converter reads "no usable travel" and refuses the joint.
    swapped = []
    for j in joints:
        if j["lower"] is not None and j["upper"] is not None and j["lower"] > j["upper"]:
            j["lower"], j["upper"] = j["upper"], j["lower"]
            swapped.append(j["name"])
    Tw = _world_transforms(links, joints, root)
    # a joint with no travel (lower == upper) is not a mechanism: the converter refuses it
    # as a target ("no usable travel"), so it is welded like a veto
    zero = {j["name"] for j in joints if j["type"] in ("revolute", "prismatic")
            and j["lower"] is not None and j["upper"] is not None
            and abs(j["upper"] - j["lower"]) < 1e-9}
    weld = set(weld) | zero
    group_of, movable = plan(links, joints, root, weld)
    dropped = []

    T_fix = np.eye(4)
    if up_raw is not None:
        T_fix[:3, :3] = ovj.align_to_z(ovj.R_YUP @ ovj.parse_up_axis(up_raw))
    T_yup = np.eye(4)
    T_yup[:3, :3] = R_ZUP_TO_YUP
    T_out = T_yup @ T_fix

    dst = Path(dst_root) / uid
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "partobj").mkdir(parents=True)
    labels_of_group: dict[int, list[int]] = {}
    parts, allv, label = [], [], 0
    for ln in links:                                # URDF order: deterministic labels
        for fname, Tv in links[ln]:
            f = (src / fname).resolve()
            if not f.exists():
                raise StageError(f"visual mesh {fname} of link {ln} missing")
            _, vis = ovj.load_visual_file(f, T_out @ Tw[ln] @ Tv)
            for vp in vis:
                if not len(vp.faces):
                    continue
                if len(np.unique(np.round(np.asarray(vp.vertices, float), 9), axis=0)) < 4:
                    # fewer than 4 distinct points: no hull exists and Qhull raises;
                    # a sliver this small carries no geometry
                    dropped.append({"link": ln, "file": fname, "vertices": len(vp.vertices)})
                    continue
                d = dst / "partobj" / str(label)
                d.mkdir()
                if vp.image_png is not None and vp.uv is not None:
                    ovj._write_obj(d / f"{label}.obj", vp.vertices, vp.faces, vp.uv)
                    (d / "atlas.png").write_bytes(vp.image_png)
                else:
                    # a flat-coloured part (glTF baseColorFactor, no image): PhysXVerse
                    # binds colour only through `atlas.png` + UVs, so without this every
                    # such part would be default grey. A
                    # 4x4 atlas of the part's colour, every UV at its centre.
                    uv = np.full((len(vp.vertices), 2), 0.5)
                    ovj._write_obj(d / f"{label}.obj", vp.vertices, vp.faces, uv)
                    (d / "atlas.png").write_bytes(_solid_png(vp.rgba))
                parts.append({"label": label, "name": ln, "source_file": fname,
                              "rgba": list(vp.rgba)})
                labels_of_group.setdefault(group_of[ln], []).append(label)
                allv.append(vp.vertices)
                label += 1
    if not allv or not labels_of_group.get(0):
        raise StageError("authored package: the carcass has no visual mesh")

    # movable joints whose subtree has a mesh; the rest cannot be emitted
    emitted, skipped = [], []
    for j in movable:
        if labels_of_group.get(j["group"]):
            emitted.append(j)
        else:
            skipped.append({"joint": j["name"], "why": "no mesh in its subtree"})
    g_root = {g: labs[0] for g, labs in labels_of_group.items()}

    L = ["<?xml version='1.0' encoding='utf-8'?>", '<robot name="scene">']
    inertial = ('    <inertial>\n      <origin xyz="0 0 0" rpy="0 0 0" />\n'
                '      <mass value="1.0" />\n'
                '      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0" />\n'
                '    </inertial>')

    def link(name: str, part: int | None = None) -> None:
        L.append(f'  <link name="{name}">')
        L.append(inertial)
        if part is not None:
            L.append('    <visual>\n      <geometry>\n'
                     f'        <mesh filename="./../partobj/{uid}/{part}/{part}.obj" scale="1 1 1" />\n'
                     '      </geometry>\n      <origin xyz="0 0 0" rpy="0 0 0" />\n    </visual>')
        L.append("  </link>")

    def fixed(name: str, parent: str, child: str, xyz="0 0 0") -> None:
        L.append(f'  <joint name="{name}" type="fixed">\n    <parent link="{parent}" />\n'
                 f'    <child link="{child}" />\n    <origin xyz="{xyz}" rpy="0 0 0" />\n  </joint>')

    link("l_world")
    for p in parts:
        link(f"l_{p['label']}", p["label"])
    fixed(f"joint_fixed_world{g_root[0]}", "l_world", f"l_{g_root[0]}")
    for g, labs in labels_of_group.items():
        for a in labs[1:]:
            fixed(f"joint_fixed_{labs[0]}_{a}", f"l_{labs[0]}", f"l_{a}")

    gi: dict[str, object] = {"0": list(labels_of_group[0])}
    jrec = []
    for j in emitted:
        Twc = T_out @ Tw[j["child"]]                # child frame = joint frame, global
        pos = Twc[:3, 3]
        ax = Twc[:3, :3] @ np.asarray(j["axis"], float)
        ax = ax / max(np.linalg.norm(ax), 1e-12)
        parent = f"l_{g_root[j['parent_group']]}"
        piv = f"abstract_{g_root[j['parent_group']]}_{g_root[j['group']]}"
        typ = j["type"]
        link(piv)
        lim = ""
        if typ != "continuous" and j["lower"] is not None and j["upper"] is not None:
            lim = (f'    <limit lower="{_f(j["lower"])}" upper="{_f(j["upper"])}" '
                   'effort="2000.0" velocity="2.0" />\n')
        L.append(f'  <joint name="joint_{typ}_{parent}_{piv}" type="{typ}">\n'
                 f'    <parent link="{parent}" />\n    <child link="{piv}" />\n'
                 f'    <origin xyz="{_f(pos[0])} {_f(pos[1])} {_f(pos[2])}" rpy="0 0 0" />\n'
                 f'    <axis xyz="{_f(ax[0])} {_f(ax[1])} {_f(ax[2])}" />\n{lim}  </joint>')
        fixed(f"joint_fixed_{piv}", piv, f"l_{g_root[j['group']]}",
              f"{_f(-pos[0])} {_f(-pos[1])} {_f(-pos[2])}")
        if lim:
            lo, hi = (j["lower"], j["upper"]) if typ == "prismatic" else \
                (j["lower"] / np.pi, j["upper"] / np.pi)
            gi[str(j["group"])] = [list(labels_of_group[j["group"]]), str(j["parent_group"]),
                                   [*(float(x) for x in ax), *(float(x) for x in pos),
                                    float(lo), float(hi)], KIND[typ]]
        jrec.append({"authored": j["name"], "type": typ, "group": j["group"],
                     "parent_group": j["parent_group"], "labels": labels_of_group[j["group"]],
                     # the authoring run's review of this joint (verdict, reviewer,
                     # confidence), carried for the J1 joint-review gate
                     "review": ((meta or {}).get("joint_reviews") or {}).get(j["name"])})
    L.append("</robot>")
    (dst / f"{uid}.urdf").write_text("\n".join(L) + "\n")

    V = np.vstack(allv)
    ext = V.max(0) - V.min(0)
    meta = meta or {}
    final = {
        "object_name": meta.get("object_name") or uid,
        "category": meta.get("category"),
        # cm, +Y extent last: compute_frame's scale = height / Y extent = 1 (metric package)
        "dimension": "*".join(f"{100.0 * float(x):.6g}" for x in (ext[0], ext[2], ext[1])),
        "parts": [{"label": p["label"], "name": p["name"]} for p in parts],
        "group_info": gi,
        "authored": {"uid": uid, "package": str(src), "stage_version": STAGE_VERSION,
                     "up_raw": up_raw, "joints": jrec, "skipped_joints": skipped,
                     "welded": sorted(weld), "zero_travel": sorted(zero),
                     "limits_swapped": swapped,
                     "dropped_pieces": dropped,
                     "parts": parts},
    }
    tmp = dst / f"{uid}.json.tmp"
    tmp.write_text(json.dumps(final, indent=2))
    os.replace(tmp, dst / f"{uid}.json")
    if prior_dir:
        for f in PRIOR_FILES:
            if (Path(prior_dir) / f).is_file():
                shutil.copy(Path(prior_dir) / f, dst / f)
    return dst
