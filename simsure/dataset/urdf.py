"""Emit URDF from the part graph — not from the source URDF.

Source URDFs are pipeline inputs, often with placeholder masses. This is the exporter for
the converted state: real masses, audited rest pose, and the CoACD hulls as multiple
`<collision>` elements per link (URDF permits this).

**A URDF link is not a body.** Parts are the material/geometry unit
and several share a body; a *body* is only a link when it carries a joint (or is the
root), because a MuJoCo body with no joint is welded to its parent and is therefore a
rigid offset inside the same link. `partgraph.link_map` does the folding and every body
record carries its `link`. The part→link mapping is recorded in `asset.json` so the three
views stay reconcilable.

*Why folding and not a `fixed` joint.* The converter emits every leaf as
``<body L pos=P><joint/><body L_m pos=Q>{all geoms, all the mass}</body></body>``. One
link per body makes `L_m` a link with no parent joint: a second root. Re-attaching `L_m`
with a `fixed` joint removes the second root but leaves `L` (a revolute link) with zero
mass, and MuJoCo refuses to compile that
URDF outright: *"mass and inertia of moving bodies must be larger than mjMINVAL"*. Folding
is the only form that is both single-rooted and loadable, and it is what the MJCF means:
a jointless body is not a kinematic unit.

**Frames are composed, never assumed.** The MJCF places a body with `pos`+`quat` in its
parent, the joint with `pos` in the child body frame, and each geom with its own
`pos`+`quat`. A URDF `<origin>` on a joint is the parent→child *link* transform, and each
visual/collision `<origin>` is relative to its link. So the link frame is put AT the joint
(origin `body.pos ⊕ body.quat·joint.pos_in_child`, orientation `body.quat`) and everything
inside the link is re-expressed against it. Writing zero origins instead would put every
hinge at the body origin with the axis in the wrong frame.

**What URDF cannot express goes in `urdf_gaps.json`, listed.** Dropping it silently
would make the URDF look equivalent to the MJCF the gates actually ran against.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

_I3 = np.eye(3)


def _quat_to_mat(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = (w * w + x * x + y * y + z * z) ** 0.5 or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _mat_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """URDF uses fixed-axis roll-pitch-yaw (X then Y then Z).

    No gimbal-lock branch. Near `pitch = ±90°` the textbook `roll = atan2(R21, R22)`
    reads entries of size `cos(pitch)`, so float noise of ~1e-16 becomes an angle error
    of `1e-16 / cos(pitch)`; collapsing roll into yaw instead costs `O(cos(pitch))`. Any
    threshold loses one way or the other (at 1e-14 a real collider with
    `cos(pitch) = 3e-12` comes back 2.3e-4 rad off). So yaw is
    read off the first column, and roll is solved from what is left
    (`Ry(p)ᵀ·Rz(y)ᵀ·R`, which is `Rx(roll)` exactly), so roll absorbs whatever noise
    yaw carries and the triple reproduces `R` to float precision at every pitch.
    """
    cp = float(np.hypot(R[0, 0], R[1, 0]))
    pitch = float(np.arctan2(-R[2, 0], cp))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    cy, sy, cpp, spp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Rz_t = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry_t = np.array([[cpp, 0.0, -spp], [0.0, 1.0, 0.0], [spp, 0.0, cpp]])
    M = Ry_t @ Rz_t @ np.asarray(R, float)
    return float(np.arctan2(M[2, 1], M[1, 1])), pitch, yaw


def rpy_to_mat(rpy) -> np.ndarray:
    """The inverse of `_mat_to_rpy`; used by the round-trip verifier."""
    r, p, y = [float(v) for v in rpy]
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                              np.cos(y), np.sin(y))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _inertia_matrix(iquat, diag) -> np.ndarray:
    R = _quat_to_mat(iquat)
    return R @ np.diag([float(d) for d in diag]) @ R.T


def _fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.asarray(v, float).ravel())


def _compose(a: tuple, b: tuple) -> tuple:
    """`a ∘ b`: the pose `b` expressed through `a`. Each is `(t, R)`."""
    return (a[0] + a[1] @ b[0], a[1] @ b[1])


def _pose(d: dict, pos_key: str = "pos", quat_key: str = "quat") -> tuple:
    return (np.asarray(d.get(pos_key) or [0, 0, 0], float),
            _quat_to_mat(d.get(quat_key) or [1, 0, 0, 0]))


def _mesh_inverse(g: dict) -> tuple:
    """`(mesh_pos, mesh_quat)⁻¹` — the compiler's re-centring, undone.

    MuJoCo's compiler rewrites mesh vertex data and records the transform it applied
    in `mesh_pos`/`mesh_quat`, so `v_file = mesh_pos + R_mesh · v_compiled`, and the
    `geom_pos`/`geom_quat` we carry are the pose of the compiled vertices. A URDF
    references the original `.obj`, so emitting the geom pose unchanged re-applies the
    re-centring: a consumer that also re-centres (MuJoCo) does it twice, and one that
    does not (PyBullet) is plain wrong.

    Solving `(p_u, R_u) ∘ v_file  =  (p_g, R_g) ∘ v_compiled` gives

        R_u = R_g · R_meshᵀ            p_u = p_g − R_u · mesh_pos

    which is `(p_g, R_g) ∘ (mesh_pos, R_mesh)⁻¹`. Without it the emitted geometry sits
    up to metres from where the asset's own MJCF puts it.
    """
    if g.get("mesh_pos") is None and g.get("mesh_quat") is None:
        return (np.zeros(3), _I3)          # graph without mesh frames: identity
    t, R = _pose(g, "mesh_pos", "mesh_quat")
    return (-R.T @ t, R.T)


def link_frames(graph: dict) -> tuple[dict, dict, dict]:
    """`(shift, body_in_link, link_of)` — the whole frame bookkeeping in one place.

    * `shift[link]` — where that link's frame sits inside its own body, i.e. the joint
      position. Zero for the root.
    * `body_in_link[body]` — `(t, R)` mapping a point in that body's frame into its
      link's frame.
    * `link_of[body]` — the link a body folds into.
    """
    by_name = {b["name"]: b for b in graph["bodies"]}
    link_of = {b["name"]: b.get("link") or b["name"] for b in graph["bodies"]}
    jnt_of_child: dict[str, dict] = {}
    for j in graph["joints"]:
        if j["child"] in jnt_of_child:
            raise ValueError(
                f"body {j['child']!r} carries more than one joint "
                f"({jnt_of_child[j['child']]['name']}, {j['name']}). URDF allows one "
                "joint per link, so this needs intermediate links; the converter has "
                "never emitted it and it is refused rather than silently flattened.")
        jnt_of_child[j["child"]] = j

    shift = {b["name"]: np.asarray(
        jnt_of_child[b["name"]].get("pos_in_child") or [0, 0, 0], float)
        if b["name"] in jnt_of_child else np.zeros(3)
        for b in graph["bodies"] if link_of[b["name"]] == b["name"]}

    body_in_link: dict[str, tuple] = {}

    def resolve(name: str) -> tuple:
        if name in body_in_link:
            return body_in_link[name]
        b = by_name[name]
        if link_of[name] == name or b.get("parent") not in by_name:   # it is the link body
            body_in_link[name] = (-shift[name], _I3.copy())
        else:
            body_in_link[name] = _compose(resolve(b["parent"]), _pose(b))
        return body_in_link[name]

    for b in graph["bodies"]:
        resolve(b["name"])
    return shift, body_in_link, link_of


def _combined_inertial(members: list[dict], body_in_link: dict) -> dict | None:
    """One `<inertial>` for a link built from several welded bodies.

    URDF allows exactly one per link, so the welded bodies' inertias are composed:
    masses add, the COM is the mass-weighted mean, and each tensor is rotated into the
    link frame and shifted to the common COM by the parallel-axis theorem.
    """
    items = []
    for b in members:
        m = float(b["mass_kg"])
        if m <= 0:
            continue
        t, R = body_in_link[b["name"]]
        c = t + R @ np.asarray(b["ipos"], float)
        Rc = R @ _quat_to_mat(b["iquat"])
        items.append((m, c, Rc @ np.diag([float(d) for d in b["inertia"]]) @ Rc.T))
    if not items:
        return None
    M = sum(m for m, _, _ in items)
    com = sum(m * c for m, c, _ in items) / M
    I = np.zeros((3, 3))
    for m, c, Il in items:
        d = c - com
        I += Il + m * (float(d @ d) * _I3 - np.outer(d, d))
    return {"mass": M, "com": com, "I": I}


def emit(graph: dict, out_path: str | Path, *, name: str,
         mesh_dir: str = "meshes") -> dict:
    """Write `model.urdf` beside the meshes. Returns the gap record."""
    out_path = Path(out_path)
    robot = ET.Element("robot", {"name": name})

    shift, body_in_link, link_of = link_frames(graph)
    by_name = {b["name"]: b for b in graph["bodies"]}
    members: dict[str, list[dict]] = {}
    for b in graph["bodies"]:
        members.setdefault(link_of[b["name"]], []).append(b)
    parts_by_link: dict[str, list[dict]] = {}
    for p in graph["parts"]:
        parts_by_link.setdefault(link_of.get(p["body"], p["body"]), []).append(p)

    for link_name in [b["name"] for b in graph["bodies"] if link_of[b["name"]] == b["name"]]:
        link = ET.SubElement(robot, "link", {"name": link_name})
        inr = _combined_inertial(members[link_name], body_in_link)
        if inr:
            inert = ET.SubElement(link, "inertial")
            ET.SubElement(inert, "origin",
                          {"xyz": _fmt(inr["com"]), "rpy": "0 0 0"})
            ET.SubElement(inert, "mass", {"value": f"{inr['mass']:.9g}"})
            I = inr["I"]
            ET.SubElement(inert, "inertia", {
                "ixx": f"{I[0,0]:.9g}", "ixy": f"{I[0,1]:.9g}", "ixz": f"{I[0,2]:.9g}",
                "iyy": f"{I[1,1]:.9g}", "iyz": f"{I[1,2]:.9g}", "izz": f"{I[2,2]:.9g}"})

        for p in parts_by_link.get(link_name, []):
            bt, bR = body_in_link[p["body"]]
            for kind, g in ([("visual", p["visual"])] if p.get("visual") else []) + \
                           [("collision", c) for c in (p.get("colliders") or [])]:
                if not g or not g.get("mesh"):
                    continue
                el = ET.SubElement(link, kind, {"name": g.get("name") or
                                                f"p{p['index']}_{kind[:3]}"})
                # link <- body <- geom <- the mesh's own frame, undone. The last step
                # is what makes the origin describe the FILE on disk rather than the
                # vertices MuJoCo re-centred. See `_mesh_inverse`.
                t, R = _compose(_compose((bt, bR), _pose(g)), _mesh_inverse(g))
                ET.SubElement(el, "origin", {"xyz": _fmt(t), "rpy": _fmt(_mat_to_rpy(R))})
                geo = ET.SubElement(el, "geometry")
                ET.SubElement(geo, "mesh", {"filename": g["mesh"]})
                if kind == "visual" and g.get("texture"):
                    # The OBJ's own .mtl carries it too (`dataset.v1`); this is
                    # for URDF readers that take the material from the URDF instead.
                    mel = ET.SubElement(el, "material",
                                        {"name": g.get("material") or f"p{p['index']}_mat"})
                    ET.SubElement(mel, "texture", {"filename": g["texture"]})

    for j in graph["joints"]:
        jt = j["type"] if j["type"] in ("revolute", "prismatic") else "fixed"
        lo, hi = j.get("range") or [None, None]
        if jt == "revolute" and (lo is None or hi is None):
            jt = "continuous"                    # URDF's name for an unlimited hinge
        child_body = by_name[j["child"]]
        # parent LINK frame <- parent body <- child body <- the joint inside it
        t, R = _compose(_compose(body_in_link[j["parent"]], _pose(child_body)),
                        (shift[j["child"]], _I3))
        el = ET.SubElement(robot, "joint", {"name": j["name"], "type": jt})
        ET.SubElement(el, "parent", {"link": link_of[j["parent"]]})
        ET.SubElement(el, "child", {"link": j["child"]})
        ET.SubElement(el, "origin", {"xyz": _fmt(t), "rpy": _fmt(_mat_to_rpy(R))})
        # The axis is in the child body frame, which is the child link frame's
        # orientation, so it carries over unchanged.
        ET.SubElement(el, "axis", {"xyz": _fmt(j["axis"])})
        if jt in ("revolute", "prismatic"):
            ET.SubElement(el, "limit", {
                "lower": f"{float(lo):.9g}", "upper": f"{float(hi):.9g}",
                # URDF requires effort/velocity; ours are unmeasured, so they are
                # declared unbounded rather than invented.
                "effort": "1000", "velocity": "10"})
        ET.SubElement(el, "dynamics", {"damping": f"{float(j['damping']):.9g}",
                                       "friction": f"{float(j['frictionloss']):.9g}"})

    ET.indent(robot, space="  ")
    tmp = out_path.with_suffix(".urdf.tmp")
    tmp.write_text('<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode"))
    tmp.replace(out_path)                        # atomic: a failed write must not truncate

    gaps = {
        "note": "Present in the MJCF the gates ran against, not expressible in URDF. "
                "The URDF is therefore NOT the artifact our verdicts were measured on.",
        "floating_base": graph.get("grounding", {}).get("type") == "free"
        if graph.get("grounding") else False,
        "dropped": [],
    }
    if gaps["floating_base"]:
        gaps["dropped"].append({
            "what": "free joint / floating base",
            "why": "URDF has no free joint; the root link is simply unattached. A "
                   "consumer must add a floating base itself or the object is welded "
                   "to the world, which changes every dynamic verdict."})
    folded = sorted(b["name"] for b in graph["bodies"] if link_of[b["name"]] != b["name"])
    if folded:
        gaps["dropped"].append({
            "what": f"{len(folded)} welded MJCF bodies, folded into their link",
            "why": "a MuJoCo body with no joint is a rigid offset, not a kinematic unit. "
                   "Their geometry, mass and inertia are composed into the jointed "
                   "ancestor's link, so the body NAMES are not all in the URDF. "
                   "`asset.json` -> `bodies[].link` maps each one.",
            "bodies": folded})
    gaps["dropped"] += [
        {"what": "<contact><exclude> pairs",
         "why": "the `exclude` repair decouples carcass<->leaf contact; URDF has no "
                "contact-exclusion element, so a URDF consumer gets the un-excluded "
                "model and may see the jam the repair removed."},
        {"what": "solref / solimp per geom",
         "why": "MuJoCo contact softness. No URDF equivalent; defaults will differ."},
        {"what": "per-geom friction triples",
         "why": "URDF puts friction on joints, not collision geometry. The values are "
                "in asset.json per part, and Gazebo/Bullet consumers must apply them."},
        {"what": "joint effort / velocity limits",
         "why": "required by URDF and never measured by us; emitted as 1000 / 10 "
                "placeholders. Do not read them as properties of the asset."},
    ]
    gp = out_path.parent / "urdf_gaps.json"
    gtmp = gp.with_suffix(".json.tmp")
    gtmp.write_text(json.dumps(gaps, indent=2))
    os.replace(gtmp, gp)                         # a failed write truncates
    return gaps

