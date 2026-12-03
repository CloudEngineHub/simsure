"""Read the part graph off a COMPILED MuJoCo model.

The MJCF is the source of truth and this reads it, not the other way round: the gates
ran against a compiled model, so anything we ship must be derivable from that exact
model or the verification does not transfer.

**A part is a geom-name prefix, not a body.** The CoACD state names geoms ``p<N>_vis``
(visual, ``group=2``, ``density=0``) and ``p<N>_c<K>`` (colliders, ``group=3``, carrying
the mass), except a handle part's hulls: ``handle_col_<N>_<K>`` and one ``handle_bar``
with no index. The visual-as-collider state (``converted/``) names them ``p<N>`` (both
roles, carrying the mass) and ``p<N>_hull`` (contacts nothing; display only). Role is
read from the simulator (contacts => collider, group 2 => visual), never from the name,
and an index-less geom is resolved by position or by mesh identity (`extract`,
`owners_by_mesh`). A *rigid* object is a single ``base`` body holding every part's geoms, so
grouping by body would collapse a six-part vase into one part. Parts and bodies are
different units:

* **part** — the material/geometry unit, and what the generator decodes (one visual mesh,
  a set of convex colliders, one material, one mass).
* **body** — the kinematic unit. Joints connect bodies.

Both are emitted, and every adjacency is a typed edge:
parts in different bodies are joined by that body pair's real joint; parts inside one
body are joined by ``fixed`` edges, so the graph is the whole kinematic tree rather than
the articulated subset.

**A link is a third unit, and it is not a body either.** A MuJoCo body with no joint is
*welded* to its parent — a rigid offset inside the same kinematic unit, not a unit of its
own. The converter leans on that: every articulated leaf is emitted as
``<body L pos=P><joint pos="0 0 0"/><body L_m pos=Q>{every geom, all the mass}</body></body>``
and the chained DOFs above the driven one as jointless ``dof<i>_*`` bodies. So `link_map`
folds each jointless body into its nearest jointed ancestor, and `bodies[i]["link"]` /
`joints[i]["parent_link"]` name the result. Exporters must group by link: grouping by body
gives every articulated URDF a second root holding all the geometry.

**Every frame is recorded, none is assumed.** ``body.pos``/``body.quat``, each geom's
``pos``/``quat`` and the joint's ``pos_in_child`` are all kept, because an exporter that
drops them silently places the geometry at the link origin and the hinge at the body
origin. The joint field is deliberately not called ``origin``: MuJoCo's ``jnt_pos`` lives
in the child body frame and is ``0 0 0`` for this converter, while a URDF ``<origin>`` is
the parent→child transform. Writing one as the other puts the hinge metres from the real
axis.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import mujoco

from simsure.verify.mujoco.static.asset import Asset

#: Geom names that carry their part index. `p<N>_vis`/`p<N>_c<K>` (CoACD state),
#: `p<N>`/`p<N>_hull` (visual-as-collider state), `handle_col_<N>_<K>` (a handle
#: part's hulls). `handle_bar` carries none; see `extract` and `owners_by_mesh`.
_OWNER_RES = (re.compile(r"^p(\d+)(?:_vis|_c\d+|_hull)?$"),
              re.compile(r"^handle_col_(\d+)_\d+$"))

#: MuJoCo joint type -> the neutral name. A free joint is the object's grounding, not an
#: articulation, and is reported as `grounding` rather than as an edge.
_JTYPE = {int(mujoco.mjtJoint.mjJNT_HINGE): "revolute",
          int(mujoco.mjtJoint.mjJNT_SLIDE): "prismatic",
          int(mujoco.mjtJoint.mjJNT_BALL): "ball",
          int(mujoco.mjtJoint.mjJNT_FREE): "free"}


def _f(x) -> float:
    return float(f"{float(x):.9g}")


def _v(a) -> list[float]:
    return [_f(x) for x in np.asarray(a, float).ravel()]


def link_map(bodies: list[dict], joints: list[dict]) -> dict[str, str]:
    """body name -> the LINK (kinematic unit) it belongs to.

    A body with no joint is welded to its parent, so it is geometry inside the parent's
    link, not a link of its own. Root bodies and jointed bodies are links; everything else
    folds upward.
    """
    jointed = {j["child"] for j in joints}
    parent = {b["name"]: b.get("parent") for b in bodies}
    out: dict[str, str] = {}
    for name in parent:
        chain = []
        cur = name
        while cur is not None and cur not in out:
            # `parent not in parent` covers a parent outside this graph (the world body),
            # which is a root by any reading.
            if parent.get(cur) is None or parent[cur] not in parent or cur in jointed:
                out[cur] = cur
                break
            chain.append(cur)
            cur = parent[cur]
        top = out.get(cur, cur)
        for c in chain:
            out[c] = top
    return out


def _mesh_file(a: Asset, mesh_name: str) -> str | None:
    """The mesh's FILE, from the XML asset table — the compiled model does not keep it."""
    if a.root is None:
        return None
    for m in a.root.iter("mesh"):
        if m.get("name") == mesh_name:
            return m.get("file") or m.get("name")
    return None


def texture_table(root) -> dict[str, dict]:
    """geom name -> {material, texture file, rgba}, read off the MJCF XML."""
    if root is None:
        return {}
    tex = {t.get("name"): t.get("file") for t in root.iter("texture")}
    mat = {m.get("name"): m for m in root.iter("material")}
    out = {}
    for gel in root.iter("geom"):
        m = mat.get(gel.get("material") or "")
        if m is None or not gel.get("name"):
            continue
        out[gel.get("name")] = {"material": m.get("name"),
                                "texture_file": tex.get(m.get("texture") or ""),
                                "rgba": m.get("rgba")}
    return out


def _texture_of(a: Asset, geom_name: str, mesh_prefix: str) -> dict:
    t = texture_table(a.root).get(geom_name) or {}
    f = t.get("texture_file")
    return {"material": t.get("material"),
            "texture": f"{mesh_prefix}/{f}" if f else None}


def _tri_count(a: Asset, mid: int) -> int:
    return int(len(a.mesh_faces(mid)))


def _owner_from_name(name: str) -> int | None:
    for rx in _OWNER_RES:
        mo = rx.match(name or "")
        if mo:
            return int(mo.group(1))
    return None


def _obj_verts(path: Path) -> np.ndarray | None:
    try:
        v = [ln.split()[1:4] for ln in path.read_text().splitlines() if ln.startswith("v ")]
        return np.asarray(v, float)
    except (OSError, ValueError):
        return None


def owners_by_mesh(asset_dir: str | Path, reference_dir: str | Path) -> dict[str, int]:
    """Owners for the visual geoms whose NAME says nothing, read off a sibling state.

    In the visual-as-collider state (`converted/`) the handle part's one geom is named
    `handle_bar`, not `p<N>`, and it is usually alone in its body, so neither its name
    nor its neighbours give its part. Its mesh is the part's visual mesh, vertex for vertex
    (`fixed/main/meshes/p<N>_vis.obj`), so the owner is the reference visual it equals.
    """
    asset_dir, reference_dir = Path(asset_dir), Path(reference_dir)
    a = Asset.load(asset_dir)
    m = a.model
    ref: dict[int, np.ndarray] = {}
    for f in sorted((reference_dir / "meshes").glob("p*_vis.obj")):
        mo = re.match(r"^p(\d+)_vis$", f.stem)
        v = _obj_verts(f) if mo else None
        if v is not None:
            ref[int(mo.group(1))] = v
    out: dict[str, int] = {}
    for g in range(m.ngeom):
        name = a.geom_name(g)
        mid = int(m.geom_dataid[g])
        if _owner_from_name(name) is not None or mid < 0 or int(m.geom_group[g]) != 2:
            continue
        mesh = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid) or ""
        v = _obj_verts(asset_dir / "meshes" / (_mesh_file(a, mesh) or f"{mesh}.obj"))
        if v is None:
            continue
        hits = [i for i, r in ref.items() if r.shape == v.shape and np.allclose(r, v, atol=1e-6)]
        if len(hits) == 1:
            out[name] = hits[0]
    return out


def extract_state(obj_dir: str | Path, state: str) -> dict:
    """`extract` for one state of an exported object, with the cross-state owner lookup
    `converted/` needs. Every caller goes through this so none forgets the reference."""
    obj_dir = Path(obj_dir)
    d = obj_dir / state
    ref = obj_dir / "fixed" / "main"
    owners = (owners_by_mesh(d, ref) if state != "fixed/main" and (ref / "meshes").is_dir()
              else None)
    return extract(d, owners=owners)


def extract(asset_dir: str | Path, *, mesh_prefix: str = "meshes",
            owners: dict[str, int] | None = None) -> dict:
    """The neutral part graph of one converted asset directory.

    `owners` maps geom name -> part index for geoms whose name does not carry one; see
    `owners_by_mesh`. Anything still unowned is listed in `unassigned_geoms`, never
    dropped quietly.
    """
    a = Asset.load(asset_dir)
    m = a.model
    owners = owners or {}

    # Who owns each geom. The converter emits a part's geoms as one contiguous run
    # inside its body (visual first, then its hulls), so an unnamed HULL belongs to the
    # geom before it. An unnamed VISUAL starts a new run and cannot be inherited.
    owner: dict[int, int] = {}
    unassigned: list[str] = []
    prev_in_body: dict[int, int] = {}
    for g in range(m.ngeom):
        name, b = a.geom_name(g), int(m.geom_bodyid[g])
        idx = owners.get(name, _owner_from_name(name))
        if idx is None and int(m.geom_group[g]) != 2 and b in prev_in_body:
            idx = prev_in_body[b]
        if idx is None:
            unassigned.append(name)
        else:
            owner[g] = idx
            prev_in_body[b] = idx

    # What each geom is, by what it does in the simulator, not by its name: a collider
    # is what MuJoCo contacts, a visual is group 2. The visual-as-collider state has one
    # geom that is both; its `p<N>_hull` twin contacts nothing and is display only.
    parts: dict[int, dict] = {}
    display_only: list[str] = []
    for g, idx in owner.items():
        contacts = bool(int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))
        is_visual = int(m.geom_group[g]) == 2
        if not contacts and not is_visual:
            display_only.append(a.geom_name(g))
            continue
        p = parts.setdefault(idx, {"index": idx, "body": None, "visual": None,
                                   "colliders": [], "mass_kg": 0.0})
        b = int(m.geom_bodyid[g])
        p["body"] = a.body_name(b)
        mid = int(m.geom_dataid[g])
        rec = {"name": a.geom_name(g),
               "mesh": f"{mesh_prefix}/{_mesh_file(a, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid) or '')}"
               if mid >= 0 else None,
               # In the OWNING BODY's frame. Dropping these puts every mesh at the link
               # origin, which is wrong whenever the converter rotates a geom (it does:
               # the carcass geoms carry the object's upright quat).
               "pos": _v(m.geom_pos[g]), "quat": _v(m.geom_quat[g]),
               # The mesh's own frame, and it is not optional. MuJoCo's compiler
               # re-centres mesh vertex data and folds the inverse into `geom_pos` /
               # `geom_quat`, so the compiled geom pose is expressed against vertices
               # that do not exist in the .obj on disk. A URDF points at the original
               # file, so writing the compiled pose straight out applies the recentring
               # a second time (the transform is non-trivial on nearly every asset).
               # `urdf.emit` composes the inverse; see `_mesh_inverse`.
               "mesh_pos": _v(m.mesh_pos[mid]) if mid >= 0 else None,
               "mesh_quat": _v(m.mesh_quat[mid]) if mid >= 0 else None}
        if is_visual:
            # The texture, as the MJCF assigns it (`geom -> material -> texture`).
            p["visual"] = {**rec, **_texture_of(a, a.geom_name(g), mesh_prefix)}
        if contacts:
            c = dict(rec)
            c["n_tris"] = _tri_count(a, mid) if mid >= 0 else 0
            c["friction"] = _f(m.geom_friction[g][0])
            p["colliders"].append(c)

    # Per-part mass: MuJoCo does not keep per-geom mass after compile (it folds into the
    # body), so read the authored `mass=` attribute off the XML instead of inventing one.
    # Summed over every geom the part owns: in the visual-as-collider state the mass
    # sits on the visual. No converted geom carries `density=` instead, and
    # `verify` asserts the part masses add up to the body masses.
    authored: dict[str, float] = {}
    if a.root is not None:
        for gel in a.root.iter("geom"):
            nm, mass = gel.get("name"), gel.get("mass")
            if nm and mass is not None:
                authored[nm] = float(mass)
    for g, idx in owner.items():
        if idx in parts:
            parts[idx]["mass_kg"] += authored.get(a.geom_name(g), 0.0)
    for p in parts.values():
        p["mass_kg"] = _f(p["mass_kg"])

    # A part the converter deliberately left without colliders (every CoACD hull
    # degenerate) ships visual-only and massless. Say so on the part, with the
    # converter's reason, so "no collider, mass 0" reads as a decision and not as an
    # ownership bug.
    ci = Path(asset_dir) / "convert_info.json"
    if ci.exists():
        try:
            notes = json.loads(ci.read_text()).get("notes") or []
        except ValueError:
            notes = []
        for n in notes:
            mo = re.match(r"^part (\d+): (every CoACD hull degenerate); part left "
                          r"non-collidable", n)
            if mo and int(mo.group(1)) in parts and not parts[int(mo.group(1))]["colliders"]:
                parts[int(mo.group(1))]["non_collidable"] = mo.group(2)

    # ---- bodies and the kinematic tree ------------------------------------------
    bodies, joints, grounding = [], [], None
    for b in a.bodies():
        nm = a.body_name(b)
        parent = int(m.body_parentid[b])
        bodies.append({"name": nm,
                       # `None` for a root: body 0 is the WORLD, not a body of this
                       # asset, and a parent name that is in no `bodies` row is a
                       # dangling edge every consumer has to special-case.
                       "parent": a.body_name(parent) if parent not in (b, 0) else None,
                       # Pose of this body IN ITS PARENT's frame, at qpos 0.
                       "pos": _v(m.body_pos[b]), "quat": _v(m.body_quat[b]),
                       "mass_kg": _f(m.body_mass[b]),
                       "ipos": _v(m.body_ipos[b]),
                       "iquat": _v(m.body_iquat[b]),
                       "inertia": _v(m.body_inertia[b])})
        for j in a.joints_of(b):
            jt = _JTYPE.get(int(m.jnt_type[j]), "unknown")
            jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
            if jt == "free":
                grounding = {"type": "free", "joint": jname}
                continue
            lo, hi = (_v(m.jnt_range[j]) if bool(m.jnt_limited[j]) else [None, None])
            joints.append({
                "name": jname, "type": jt,
                "parent": a.body_name(int(m.body_parentid[b])), "child": nm,
                # `axis` and `pos_in_child` are both in the child body's frame. Not a
                # URDF `<origin>`: that is the parent->child link transform and has to be
                # composed from the child body's pose. See the module docstring.
                "axis": _v(m.jnt_axis[j]), "pos_in_child": _v(m.jnt_pos[j]),
                "range": [lo, hi],
                "rest_value": _f(m.qpos0[int(m.jnt_qposadr[j])]),
                "damping": _f(m.dof_damping[int(m.jnt_dofadr[j])]),
                "frictionloss": _f(m.dof_frictionloss[int(m.jnt_dofadr[j])]),
            })

    # Fold the jointless bodies away, so every consumer sees the same link set.
    lmap = link_map(bodies, joints)
    for bd in bodies:
        bd["link"] = lmap.get(bd["name"], bd["name"])
    for p in parts.values():
        p["link"] = lmap.get(p["body"], p["body"])
    for j in joints:
        j["parent_link"] = lmap.get(j["parent"], j["parent"])
        j["child_link"] = lmap.get(j["child"], j["child"])

    # Parts inside one body are rigidly attached: a fixed edge, so the graph is complete
    # rather than articulation-only.
    by_body: dict[str, list[int]] = {}
    for p in sorted(parts.values(), key=lambda p: p["index"]):
        by_body.setdefault(p["body"], []).append(p["index"])
    fixed = []
    for body, idxs in by_body.items():
        for child in idxs[1:]:
            fixed.append({"type": "fixed", "parent_part": idxs[0], "child_part": child,
                          "body": body})

    return {
        "parts": [parts[i] for i in sorted(parts)],
        "bodies": bodies,
        "joints": joints,
        "fixed_edges": fixed,
        "grounding": grounding,
        "links": sorted({b["link"] for b in bodies}),
        "n_parts": len(parts),
        "n_joints": len(joints),
        "n_links": len({b["link"] for b in bodies}),
        "n_colliders": sum(len(p["colliders"]) for p in parts.values()),
        "unassigned_geoms": unassigned,
        "display_only_geoms": display_only,
        "total_mass_kg": _f(sum(float(m.body_mass[b]) for b in a.bodies())),
    }
