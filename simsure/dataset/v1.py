"""Export format v1: the generic, training-ready form of one sim-verified object.

    obj = v1.write(state_dir, out_dir, meta)       # one object; see `SCHEMA`

One format for every source and every training pipeline (`docs/DATASET.md`).
Written from the compiled MJCF the gates ran on,
never from a converter's naming: a link is a kinematic unit (jointless bodies folded, as
`partgraph.link_map`), a part is one visual geom (`group 2`), a hull is anything MuJoCo
contacts. Geometry, UVs and the texture binding are MuJoCo's own compiled data, so the
exported meshes are exactly what was simulated.

    <object>/
      asset.json            schema 2.x (`SCHEMA_VERSION`)
      model.urdf            standard URDF: link frames at the joints, meshes in the object frame
      urdf_gaps.json        what the MJCF has that URDF cannot say
      parts/p<i>.obj/.mtl   one textured mesh per part (the material unit; the URDF uses these)
      links/<link>.obj/.mtl the parts of one link in one mesh (the kinematic unit)
      textures/             the images, shared by parts/ and links/
      gate_input.json       sidecar for `simsure refine-urdf`: re-gate from the URDF
      hulls/<link>_<k>.obj  the gated collision hulls
      sim/fixed_main/       the MJCF the verdicts describe, verbatim (hardlinked)
      sim/converted/        the same for the unrepaired state, when there is one
      raw/  images/  images_as_shipped/   hardlinked

**The object frame**: the stable pose (+Z up) at qpos0, metres, origin at the AABB centre
of the visual geometry. `frame.T_object_from_mjcf` maps the shipped MJCF's world into it
(a translation); `frame.T_object_from_source` maps the source's own files into it, fitted
from the source meshes when the adapter supplies them (exact on PhysXVerse: 0.0 mm).

No training normalization is baked in (pipelines disagree: unit cube, 64^3 voxels, ...).
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import mujoco
import numpy as np

from simsure.dataset.partgraph import link_map
from simsure.core.fileio import atomic_write

SCHEMA_VERSION = "2.2"       # 2.2: parts[].friction + links[].hull_friction
UV_CONVENTION = "obj (v up; MuJoCo's compiled v flipped back)"
_TEX_RGB = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)


# --- small helpers ---------------------------------------------------------------------
def _f(x, nd=9) -> float:
    return float(round(float(x), nd))


def _sig(x, n=9) -> float:
    """n significant digits: a tiny part's inertia (~1e-10 kg m^2) must not round to 0 --
    a URDF link with zero inertia behind a joint does not load (MuJoCo: < mjMINVAL)."""
    return float(f"{float(x):.{n}g}")


def _v(a, nd=9) -> list[float]:
    return [_f(x, nd) for x in np.asarray(a, float).ravel()]


def hardlink_tree(src: Path, dst: Path, skip: tuple[str, ...] = ()) -> int:
    """Mirror `src` into `dst` with hardlinks (same filesystem: no bytes copied).
    A hardlink survives deleting the source tree, unlike a symlink."""
    # os.walk follows a symlinked dir (a release model's `meshes -> ../ship/meshes`);
    # `Path.rglob` does not, and left it empty. Files are linked by content.
    n = 0
    for root, dirs, files in os.walk(src, followlinks=True):
        for name in dirs + files:
            p = Path(root) / name
            rel = p.relative_to(src)
            if any(part in skip for part in rel.parts):
                continue
            q = dst / rel
            if name in dirs:
                q.mkdir(parents=True, exist_ok=True)
                continue
            q.parent.mkdir(parents=True, exist_ok=True)
            if q.exists() or q.is_symlink():
                q.unlink()
            try:
                os.link(p.resolve(), q)
            except OSError:                   # another filesystem: fall back to a copy
                shutil.copy2(p, q)
            n += 1
    return n


def _name(m, obj, i) -> str:
    return mujoco.mj_id2name(m, obj, i) or ""


# --- the compiled model, read once -----------------------------------------------------
def urdf_gaps(m) -> list[dict]:
    """What the compiled MJCF uses that `model.urdf` cannot say, measured on the model.
    A plain URDF load (MuJoCo, Bullet, Isaac) runs without these, so its behaviour can
    differ from the verdicts (on a re-gate sample, ~15 % of URDFs creep open under gravity
    where the MJCF holds)."""
    cols = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    out = []
    if m.opt.noslip_iterations:
        out.append({"what": f"noslip_iterations={m.opt.noslip_iterations}",
                    "why": "the solver's no-slip pass (a repair rung) holds leaves that would "
                           "otherwise creep; URDF has no solver options."})
    if m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT:
        out.append({"what": "parent<->child contacts on (filterparent disabled)",
                    "why": "leaf hulls touch their parent's hulls in the MJCF; most URDF loaders "
                           "drop parent-child collisions, so a leaf held by contact can swing."})
    if len({(int(m.geom_contype[g]), int(m.geom_conaffinity[g])) for g in cols}) > 1:
        out.append({"what": "per-hull contype/conaffinity bitmasks",
                    "why": "select which hull pairs collide; URDF has no collision filtering."})
    if m.nexclude:
        out.append({"what": f"{m.nexclude} <contact><exclude> pairs",
                    "why": "decouple carcass<->leaf contact; URDF has no exclusion element."})
    if cols:
        fr, sr, si = m.geom_friction[cols], m.geom_solref[cols], m.geom_solimp[cols]
        if np.ptp(fr, axis=0).max() > 0 or np.abs(fr[0] - [1, 0.005, 0.0001]).max() > 1e-12:
            out.append({"what": "per-geom friction",
                        "why": "URDF has no collision friction; per part in asset.json."})
        if np.ptp(sr, axis=0).max() > 0 or np.ptp(si, axis=0).max() > 0 or \
                np.abs(sr[0] - [0.02, 1]).max() > 1e-12:
            out.append({"what": "per-geom solref/solimp",
                        "why": "MuJoCo contact softness; no URDF equivalent."})
    if m.nv and m.dof_armature.max() > 0:
        out.append({"what": "joint armature", "why": "no URDF field."})
    out.append({"what": "joint effort / velocity limits",
                "why": "required by URDF, never measured: emitted as 1000 / 10 placeholders."})
    return out


# collider name -> its part (the converters' naming, as `refine.friction` reads it)
PART_GEOM = re.compile(r"^(?:p(\d+)_|handle_col_(\d+)_)")


def geom_roles(m) -> tuple[list[int], list[int]]:
    """(visual geoms, hull geoms): a part is a group-2 mesh geom, a hull any mesh geom
    MuJoCo contacts. The hull order is the order of hulls/<link>_<k>.obj."""
    visuals, hulls = [], []
    for g in range(m.ngeom):
        if int(m.geom_dataid[g]) < 0 or int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        if int(m.geom_group[g]) == 2:
            visuals.append(g)
        if int(m.geom_contype[g]) or int(m.geom_conaffinity[g]):
            hulls.append(g)
    return visuals, hulls


def part_index(geom_name: str) -> int | None:
    """The converter's part index of a geom (`p<k>_vis` -> k, `handle_col_<k>_..` -> k)."""
    pm = PART_GEOM.match(geom_name or "")
    return int(pm.group(1) or pm.group(2)) if pm else None


def friction_fields(M: "_Model", hulls: list[int]) -> tuple[dict[str, list[float]], dict[int, float]]:
    """Sliding friction as compiled: {link: [mu per hull, hulls/ order]}, {part index: mu}.
    A part's mu = the most common mu of its non-handle colliders (of its handle colliders
    when it has no other). Parts the collider names do not tie to are absent."""
    m = M.m
    per_link: dict[str, list[float]] = {}
    body: dict[int, list[float]] = {}
    handle: dict[int, list[float]] = {}
    for g in hulls:
        mu = _f(m.geom_friction[g][0], 6)
        per_link.setdefault(M.link_of[int(m.geom_bodyid[g])], []).append(mu)
        name = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        k = part_index(name)
        if k is not None:
            (handle if name.startswith("handle_col_") else body).setdefault(k, []).append(mu)
    part = {}
    for k in set(body) | set(handle):
        vals = body.get(k) or handle[k]
        part[k] = max(sorted(set(vals)), key=vals.count)
    return per_link, part


class _Model:
    def __init__(self, state_dir: Path):
        self.dir = state_dir
        self.m = mujoco.MjModel.from_xml_path(str(state_dir / "model.xml"))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)          # qpos0: rest pose, default articulation
        m = self.m
        root = __import__("xml.etree.ElementTree", fromlist=["x"]).parse(
            state_dir / "model.xml").getroot()
        self.tex_file = {t.get("name"): t.get("file") for t in root.iter("texture")}
        comp = root.find("compiler")
        self.texdir = (comp.get("texturedir") or comp.get("meshdir") or "") if comp is not None else ""
        self.bodies = [{"id": b, "name": _name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}",
                        "parent": int(m.body_parentid[b])} for b in range(1, m.nbody)]
        names = {b["id"]: b["name"] for b in self.bodies}
        self.joints = []
        self.free = None
        for j in range(m.njnt):
            t = int(m.jnt_type[j])
            jn = _name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
            if t == int(mujoco.mjtJoint.mjJNT_FREE):
                self.free = jn
                continue
            b = int(m.jnt_bodyid[j])
            self.joints.append({"id": j, "name": jn, "type": {
                int(mujoco.mjtJoint.mjJNT_HINGE): "revolute",
                int(mujoco.mjtJoint.mjJNT_SLIDE): "prismatic",
                int(mujoco.mjtJoint.mjJNT_BALL): "ball"}.get(t, "unknown"),
                "child": names[b], "parent": names.get(int(m.body_parentid[b]))})
        lm = link_map([{"name": b["name"], "parent": names.get(b["parent"])}
                       for b in self.bodies],
                      [{"child": j["child"]} for j in self.joints])
        self.link_of = {b["id"]: lm[b["name"]] for b in self.bodies}

    def geom_world_mesh(self, g: int):
        """(vertices, faces, uv or None, uv_faces or None) of geom g, in the MJCF world."""
        m, d = self.m, self.d
        mid = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        V = m.mesh_vert[va:va + vn].astype(float)
        F = m.mesh_face[fa:fa + fn].astype(int)
        W = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        ta, tn = int(m.mesh_texcoordadr[mid]), int(m.mesh_texcoordnum[mid])
        if ta < 0 or tn == 0:
            return W, F, None, None
        UV = m.mesh_texcoord[ta:ta + tn].astype(float)
        # MuJoCo flips v when it loads an OBJ (v_compiled = 1 - v_file). Written back
        # unflipped, every textured object would have mirrored textures. OBJ is v-up: undo it.
        UV[:, 1] = 1.0 - UV[:, 1]
        FT = m.mesh_facetexcoord[fa:fa + fn].astype(int)
        return W, F, UV, FT

    def geom_texture(self, g: int) -> str | None:
        mat = int(self.m.geom_matid[g])
        if mat < 0:
            return None
        tid = int(self.m.mat_texid[mat][_TEX_RGB])
        if tid < 0:
            return None
        f = self.tex_file.get(_name(self.m, mujoco.mjtObj.mjOBJ_TEXTURE, tid))
        return str(Path(self.texdir) / f) if f else None

    def geom_rgba(self, g: int) -> list[float]:
        mat = int(self.m.geom_matid[g])
        return _v(self.m.mat_rgba[mat] if mat >= 0 else self.m.geom_rgba[g], 4)


def _umeyama(A: np.ndarray, B: np.ndarray):
    """s, R, t with B ~ s R A + t (least squares)."""
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((B - cb).T @ (A - ca))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / max(((A - ca) ** 2).sum(), 1e-30))
    return s, R, cb - s * R @ ca


#: The source's plain up-map: glTF/PhysXVerse +Y up -> +Z, x kept. `frame.to_source` is
#: measured against it.
PLAIN_Y_UP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
#: Horizontal extents within this ratio make "depth" a coin flip (`frame.depth_tie`).
DEPTH_TIE_RATIO = 0.95


def _depth_axis(state_dir: Path, ext_mjcf) -> tuple[str, bool]:
    """(where depth comes from, whether a 90-degree yaw puts it on X).

    The converter records `axes.depth_from`. A known depth axis is kept and only turned
    onto X, never re-decided: `slide` (read off a drawer's slide; the converter's X) --
    the shallower rule would undo it on near-square washers, fridges and cabinets -- and
    `convention` (the Artiverse ladder's part-role frame; depth on its
    Y). Otherwise, or if the rest pose stood that axis up, depth = the shallower
    horizontal extent."""
    try:
        info = json.loads((state_dir / "convert_info.json").read_text())
    except (OSError, ValueError):
        info = {}
    src = (info.get("axes") or {}).get("depth_from")
    if src in KNOWN_DEPTH_AXIS:
        q = (info.get("rest_pose") or {}).get("quat") or [1.0, 0.0, 0.0, 0.0]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(q, float) / np.linalg.norm(q))
        d = R.reshape(3, 3)[:, KNOWN_DEPTH_AXIS[src]]   # that axis after the rest pose
        if abs(d[2]) < 0.5:                             # still horizontal
            return src, bool(abs(d[1]) > abs(d[0]))
    return "shallower", bool(ext_mjcf[0] > ext_mjcf[1])


#: `convert_info.axes.depth_from` values whose depth axis is known, and which MJCF axis
#: (before the rest pose) it is. "convention" (Artiverse part-role frame, Y) is not trusted:
#: on a sample, 479 of 517 Artiverse slides ended on Y after its yaw.
KNOWN_DEPTH_AXIS = {"slide": 0}
#: asset.json `frame.frame_version`: 2 = depth and front from the moving parts.
FRAME_VERSION = 2
#: front-from-motion: a joint votes when its small opening moves the moving part mostly
#: horizontally; the vote must agree on one signed axis.
MOTION_MIN_AGREE = 0.6


def _front_from_motion(M: "_Model", visuals: list[int]) -> tuple[int, int, float, int] | None:
    """(MJCF horizontal axis 0/1, sign, agreement, votes) of the side the moving parts open
    toward, or None. Each limited joint is moved a little from qpos0 toward its farther limit
    (= opening); the visual centroid of its subtree moves along the slide (drawer) or, for a
    small turn, along the leaf's outward normal (vertical-hinge door, bottom-hinged flap).
    Mostly vertical motion (a lid) does not vote. Votes are unit vectors, one per joint."""
    m, d = M.m, M.d
    q0 = d.qpos.copy()
    sub = {}
    for g in visuals:
        b = int(m.geom_bodyid[g])
        while b > 0:
            sub.setdefault(b, []).append(g)
            b = int(m.body_parentid[b])

    def centroid(gs):
        return np.vstack([M.geom_world_mesh(g)[0] for g in gs]).mean(0)

    vote, n = np.zeros(2), 0
    try:
        for j in M.joints:
            gs = sub.get(int(m.jnt_bodyid[j["id"]]))
            if j["type"] not in ("revolute", "prismatic") or not gs or not m.jnt_limited[j["id"]]:
                continue
            a = int(m.jnt_qposadr[j["id"]])
            lo, hi = (float(x) for x in m.jnt_range[j["id"]])
            far = hi if abs(hi - q0[a]) >= abs(lo - q0[a]) else lo
            span = far - q0[a]
            step = 0.1 if j["type"] == "revolute" else 0.05 * abs(hi - lo)
            if abs(span) < 1e-6 or step <= 0:
                continue
            c0 = centroid(gs)
            d.qpos[:] = q0
            d.qpos[a] = q0[a] + np.sign(span) * min(abs(span), step)
            mujoco.mj_kinematics(m, d)
            dv = centroid(gs) - c0
            d.qpos[:] = q0
            mujoco.mj_kinematics(m, d)
            h = float(np.hypot(dv[0], dv[1]))
            if h < 1e-6 or h < 0.5 * float(np.linalg.norm(dv)):
                continue
            vote += dv[:2] / h
            n += 1
    finally:
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)
    if not n:
        return None
    k = int(np.argmax(np.abs(vote)))
    agree = abs(float(vote[k])) / n
    if agree < MOTION_MIN_AGREE or abs(vote[k]) < 2 * abs(vote[1 - k]):
        return None
    return k, int(np.sign(vote[k])), agree, n


def _yaw_front_to_minus_x(k: int, sign: int) -> float:
    """Yaw (deg) that turns MJCF axis k (sign) onto -X: +X 180, -X 0, +Y 90, -Y -90."""
    return {(0, 1): 180.0, (0, -1): 0.0, (1, 1): 90.0, (1, -1): -90.0}[(k, sign)]


def _frame_convention(meta: dict, ext, yaw: float, fit: dict | None, M, P) -> dict:
    """The horizontal convention fields of `asset.json.frame`.

    `to_source.R_object_from_plain` is the object frame against the source's plain
    Y-up->Z-up map (exact, from `source_fit`); `yaw_deg` is its angle when that is a
    pure rotation about Z (else a rest-pose repair tilted the object: `rest_pose_deg`).
    `front_sign` comes from the moving parts (`motion`: front turned to -X), else from a
    handle that sits on an X face; never guessed.
    """
    lo_h, hi_h = sorted((float(ext[0]), float(ext[1])))
    out = {"convention": "z_up_depth_x" if meta.get("canonical_depth_x") else "mjcf_world",
           "frame_version": FRAME_VERSION,
           "yaw_applied_deg": float(yaw),
           "depth_from": meta.get("_depth_from"),
           "horizontal_extent_m": [_f(ext[0], 6), _f(ext[1], 6)],
           "depth_ratio": _f(lo_h / hi_h if hi_h > 0 else 1.0, 4),
           "depth_tie": bool(hi_h <= 0 or lo_h / hi_h >= DEPTH_TIE_RATIO)}
    sp = meta.get("stable_pose") or {}
    ts = {"plain_map": "source +Y up -> +Z, x kept", "R_object_from_plain": None,
          "yaw_deg": None, "rest_pose_deg": sp.get("rotation_deg"),
          "rest_pose_applied": sp.get("applied")}
    if fit and fit.get("R"):
        Rp = np.asarray(fit["R"], float) @ PLAIN_Y_UP.T
        ts["R_object_from_plain"] = [_v(r, 9) for r in Rp]
        if abs(Rp[2, 2] - 1.0) < 1e-3:
            ts["yaw_deg"] = _f(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0])), 4)
    out["to_source"] = ts
    # front sign from a handle on an X face of the object frame
    h = meta.get("handle") or {}
    out.update(front_sign=None, front_sign_source="none", front_sign_confidence=None)
    mo = meta.get("_motion")
    if mo and meta.get("canonical_depth_x"):
        out.update(front_sign=-1, front_sign_source=f"motion:{mo[3]} joints",
                   front_sign_confidence=_f(mo[2], 3))
        return out
    g = mujoco.mj_name2id(M.m, mujoco.mjtObj.mjOBJ_GEOM, h["geom"]) if h.get("geom") else -1
    if g >= 0 and ext[0] > 0 and ext[1] > 0:
        x, y, _ = P(M.geom_world_mesh(g)[0]).mean(0)
        rx, ry = abs(x) / (ext[0] / 2), abs(y) / (ext[1] / 2)
        if rx >= 0.8 and rx > ry:
            out.update(front_sign=-1 if x < 0 else 1,
                       front_sign_source=f"handle:{h.get('source') or 'unknown'}",
                       front_sign_confidence=_f(min(rx, 1.0), 3))
    return out


# --- the writer ------------------------------------------------------------------------
def write(state_dir: str | Path, out: str | Path, meta: dict) -> dict:
    """Write one object in format v1. Returns the asset record.

    `meta` (all optional except `id`): id, object {name, category, source_id, text},
    part_meta {visual geom name: {name, material, density_kg_m3, mass_kg, source{...}}},
    source_meshes {visual geom name: (N,3) vertices of that part in the SOURCE file, same
    order as the compiled mesh}, source_joints [{name, type, type_letter, pivot, axis,
    range, range_units}] (source frame), joint_meta {mjcf joint: {verified, gates,
    source_name}}, why_not_built {source joint: reason}, verdict, verdict_extra, ladder,
    stable_pose, provenance, urdf_gaps,
    links_to_copy {rel dst: src path}, sim {name: state dir}.
    """
    state_dir, out = Path(state_dir), Path(out)
    M = _Model(state_dir)
    m, d = M.m, M.d
    tmp = out.with_name("." + out.name + ".v1tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for sub in ("links", "parts", "hulls", "textures"):
        (tmp / sub).mkdir(parents=True)

    # geoms by role
    visuals, hulls = geom_roles(m)
    hull_mu, part_mu = friction_fields(M, hulls)
    if not visuals:
        raise ValueError(f"{state_dir}: no visual mesh geoms")

    # the object frame: AABB centre of the visual geometry at qpos0
    allw = np.vstack([M.geom_world_mesh(g)[0] for g in visuals])
    lo, hi = allw.min(0), allw.max(0)
    c = (lo + hi) / 2.0
    ext_mjcf = hi - lo
    # The one horizontal convention for every source (`meta["canonical_depth_x"]`): depth
    # along X, the front at -X. Depth and front come from the moving parts (the side they
    # open toward, frame_version 2); without that signal, a known converter axis, else the
    # shallower horizontal extent (front unknown). Applied here, after the stable pose, so
    # no converter's frame and no rest-pose repair can break it. A yaw about Z only (a
    # multiple of 90 deg): the gated MJCF is untouched, so its verdicts stand.
    mo = _front_from_motion(M, visuals) if meta.get("canonical_depth_x") else None
    if mo:
        depth_from, yaw = "motion", _yaw_front_to_minus_x(mo[0], mo[1])
    else:
        depth_from, yaw90 = _depth_axis(state_dir, ext_mjcf)
        yaw = 90.0 if bool(meta.get("canonical_depth_x")) and yaw90 else 0.0
    meta = {**meta, "_depth_from": depth_from, "_motion": mo}
    cz, sz = (int(round(np.cos(np.radians(yaw)))), int(round(np.sin(np.radians(yaw)))))
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    P = lambda x: (np.asarray(x, float) - c) @ Rz.T                  # noqa: E731
    Vr = lambda v: np.asarray(v, float) @ Rz.T                        # noqa: E731
    ext = np.abs(Rz) @ ext_mjcf

    # links: frame at the joint anchor (identity rotation), root link at the object origin
    link_names = sorted({M.link_of[b["id"]] for b in M.bodies},
                        key=lambda n: [b["name"] for b in M.bodies].index(n))
    joint_of_link = {}
    for j in M.joints:
        joint_of_link.setdefault(j["child"], j)
    # A slide's anchor moves nothing, so sources leave it anywhere (often off the part,
    # at the object origin). Put it at the moving
    # link's visual AABB centre at qpos0: the label then names the part it slides.
    link_pivot = {}
    for L in link_names:
        j = joint_of_link.get(L)
        if j and j["type"] == "prismatic":
            Ws = [M.geom_world_mesh(g)[0] for g in visuals if M.link_of[int(m.geom_bodyid[g])] == L]
            if Ws:
                W = np.vstack(Ws)
                # Rz is a quarter turn about Z or identity, so the AABB centre commutes with it
                link_pivot[L] = P((W.min(0) + W.max(0)) / 2.0)
                continue
        link_pivot[L] = P(d.xanchor[j["id"]]) if j else np.zeros(3)
    body_by_name = {b["name"]: b for b in M.bodies}

    def link_of_geom(g):
        return M.link_of[int(m.geom_bodyid[g])]

    # --- per-link visual OBJ + MTL (one usemtl per part), textures hardlinked -----------
    part_meta = meta.get("part_meta") or {}
    parts, link_parts = [], {L: [] for L in link_names}
    obj_lines = {L: [] for L in link_names}
    mtl_lines = {L: [] for L in link_names}
    vofs = {L: 0 for L in link_names}
    tofs = {L: 0 for L in link_names}
    no_uv = []
    for i, g in enumerate(visuals):
        L = link_of_geom(g)
        gname = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        W, F, UV, FT = M.geom_world_mesh(g)
        Pw = P(W)
        tex = M.geom_texture(g)
        mat = f"part{i}"
        ml = [f"newmtl {mat}", f"Kd {' '.join(f'{x:.4g}' for x in M.geom_rgba(g)[:3])}",
              f"d {M.geom_rgba(g)[3]:.4g}"]
        tex_rel = None
        if tex and UV is not None:
            src = state_dir / tex
            if src.exists():
                dst = tmp / "textures" / Path(tex).name
                if not dst.exists():
                    _link_file(src, dst)
                tex_rel = f"textures/{Path(tex).name}"
                ml.append(f"map_Kd ../{tex_rel}")
        elif tex:
            no_uv.append(gname)

        def body(vo: int, to: int) -> list[str]:
            ol = [f"o {gname}"]
            ol += [f"v {x:.7g} {y:.7g} {z:.7g}" for x, y, z in Pw]
            if UV is not None:
                ol += [f"vt {u:.7g} {v_:.7g}" for u, v_ in UV]
            ol.append(f"usemtl {mat}")
            if UV is not None:
                ol += [f"f {a + vo + 1}/{ta + to + 1} {b + vo + 1}/{tb + to + 1} "
                       f"{c_ + vo + 1}/{tc + to + 1}" for (a, b, c_), (ta, tb, tc) in zip(F, FT)]
            else:
                ol += [f"f {a + vo + 1} {b + vo + 1} {c_ + vo + 1}" for a, b, c_ in F]
            return ol

        # the PART file: the material unit, what the URDF references (one <visual> each)
        atomic_write(tmp / "parts" / f"p{i}.mtl", "\n".join(ml) + "\n")
        atomic_write(tmp / "parts" / f"p{i}.obj", f"mtllib p{i}.mtl\n" + "\n".join(body(0, 0)) + "\n")
        # the LINK file: every part of the link in one mesh (the kinematic unit)
        mtl_lines[L] += ml + [""]
        obj_lines[L] += body(vofs[L], tofs[L])
        tofs[L] += len(UV) if UV is not None else 0
        vofs[L] += len(Pw)
        pm = part_meta.get(gname) or (meta.get("part_meta_by_body") or {}).get(
            _name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))) or {}
        parts.append({"index": i, "geom": gname, "link": L, "mesh": f"parts/p{i}.obj",
                      "name": pm.get("name") or gname, "material": pm.get("material"),
                      "density_kg_m3": pm.get("density_kg_m3"), "mass_kg": pm.get("mass_kg"),
                      **({"non_collidable": pm["non_collidable"]} if pm.get("non_collidable") else {}),
                      "friction": part_mu.get(part_index(gname)),
                      "texture": tex_rel, "source": pm.get("source")})
        link_parts[L].append(i)
    for L in link_names:
        if not obj_lines[L]:
            continue
        atomic_write(tmp / "links" / f"{L}.mtl", "\n".join(mtl_lines[L]) + "\n")
        atomic_write(tmp / "links" / f"{L}.obj",
                     f"mtllib {L}.mtl\n" + "\n".join(obj_lines[L]) + "\n")

    # --- hulls -------------------------------------------------------------------------
    link_hulls = {L: [] for L in link_names}
    for g in hulls:
        L = link_of_geom(g)
        W, F, _, _ = M.geom_world_mesh(g)
        k = len(link_hulls[L])
        rel = f"hulls/{L}_{k}.obj"
        atomic_write(tmp / rel, "\n".join([f"v {x:.7g} {y:.7g} {z:.7g}" for x, y, z in P(W)]
                                          + [f"f {a + 1} {b + 1} {c_ + 1}" for a, b, c_ in F]) + "\n")
        link_hulls[L].append({"file": rel, "geom": _name(m, mujoco.mjtObj.mjOBJ_GEOM, g),
                              "friction": _f(m.geom_friction[g][0], 6)})

    # --- links: mass, COM, inertia (object axes, about the COM) -------------------------
    links = []
    for L in link_names:
        items = []
        for b in M.bodies:
            if M.link_of[b["id"]] != L or m.body_mass[b["id"]] <= 0:
                continue
            bi = b["id"]
            R = Rz @ d.ximat[bi].reshape(3, 3)
            items.append((float(m.body_mass[bi]), P(d.xipos[bi]),
                          R @ np.diag(m.body_inertia[bi]) @ R.T))
        M_ = sum(x[0] for x in items)
        com = sum(x[0] * x[1] for x in items) / M_ if M_ > 0 else link_pivot[L]
        I = np.zeros((3, 3))
        for mass, cc, Il in items:
            dd = cc - com
            I += Il + mass * (float(dd @ dd) * np.eye(3) - np.outer(dd, dd))
        links.append({"name": L, "mesh": f"links/{L}.obj" if obj_lines[L] else None,
                      "hulls": [h["file"] for h in link_hulls[L]],
                      "hull_friction": hull_mu.get(L, []),
                      "parts": link_parts[L], "mass_kg": _sig(M_),
                      "com_obj": _v(com, 7), "inertia_obj": [[_sig(x) for x in r] for r in I],
                      "frame_origin_obj": _v(link_pivot[L], 7)})

    # --- joints: ours (built) and theirs (declared) -------------------------------------
    jmeta = meta.get("joint_meta") or {}
    T_src = None
    fit = None
    srcm = meta.get("source_meshes") or {}
    st = meta.get("source_transform")
    if st and not srcm:
        # a declared transform (the source's own convention), source -> MJCF world. Its
        # quality is measured on the visual AABB it predicts, when a source mesh exists.
        s_, R_ = float(st["scale"]), Rz @ np.asarray(st["R"], float)
        bf = meta.get("source_bounds_file")
        sb = None
        if bf and Path(bf).exists():
            try:
                import trimesh
                sb = np.asarray(trimesh.load(bf, force="scene", skip_materials=True).bounds)
            except Exception:                                       # noqa: BLE001
                sb = None
        if st.get("anchor") == "aabb":
            # no joint to anchor on: put the mapped source AABB centre on the object origin
            t_ = -(s_ * R_ @ sb.mean(0)) if sb is not None else None
        else:
            t_ = P(st["t_mjcf"])
        T_src = (s_, R_, t_) if t_ is not None else None
        fit = {"scale": _f(s_, 9), "R": [_v(r, 9) for r in R_],
               "t": _v(t_, 7) if t_ is not None else None,
               "method": st.get("method"), "max_residual_mm": None}
        if sb is not None and t_ is not None:
            # how well the declared transform explains the geometry: the source file's
            # AABB, mapped, against the shipped visuals' AABB (object frame)
            try:
                corners = np.array([[x, y, z] for x in sb[:, 0] for y in sb[:, 1]
                                    for z in sb[:, 2]])
                mc = s_ * corners @ R_.T + t_
                pred = np.array([mc.min(0), mc.max(0)])
                fit["aabb_residual_mm"] = _f(np.abs(pred - np.array([-ext / 2, ext / 2])).max()
                                             * 1000, 3)
                fit["aabb_note"] = ("source file AABB vs shipped visuals; large when the "
                                    "package dropped parts of the file (rooms, props)")
            except Exception as e:                                  # noqa: BLE001
                fit["aabb_residual_mm"] = None
                fit["aabb_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    cf = meta.get("source_fit_mjcf")
    if cf and not srcm and not st:
        # carried from an earlier release of this object (`reframe`): the source -> MJCF
        # world map that release measured, put through today's object frame
        s_, R_ = float(cf["scale"]), Rz @ np.asarray(cf["R"], float)
        t_ = P(cf["t"])
        fit = {**(cf.get("record") or {}), "scale": _f(s_, 9), "R": [_v(r, 9) for r in R_],
               "t": _v(t_, 7)}
        T_src = (s_, R_, t_) if cf.get("maps_joints") else None
    if srcm:
        A, B = [], []
        for g in visuals:
            gname = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            sv = srcm.get(gname)
            W = M.geom_world_mesh(g)[0]
            if sv is not None and len(sv) == len(W):
                A.append(np.asarray(sv, float))
                B.append(P(W))
        if A:
            A, B = np.vstack(A), np.vstack(B)
            s, R, t = _umeyama(A, B)
            res = float(np.linalg.norm(s * A @ R.T + t - B, axis=1).max())
            fit = {"scale": _f(s, 9), "R": [_v(r, 9) for r in R], "t": _v(t, 7),
                   "max_residual_mm": _f(res * 1000, 4), "n_vertices": int(len(A))}
            T_src = (s, R, t) if res < 1e-3 else None
    joints = []
    for j in M.joints:
        jid = j["id"]
        lo_, hi_ = (float(m.jnt_range[jid][0]), float(m.jnt_range[jid][1])) \
            if bool(m.jnt_limited[jid]) else (None, None)
        rest = float(m.qpos0[int(m.jnt_qposadr[jid])])
        axis = Vr(d.xaxis[jid]) / max(np.linalg.norm(d.xaxis[jid]), 1e-12)
        jm = jmeta.get(j["name"]) or {}
        sign, sign_from = 1.0, None
        canon = None
        if lo_ is not None:
            # + = the direction the gate saw the leaf open, when its record says (the
            # probe drives toward the farther limit from the settled rest, `primary`,
            # else the other way, `reversed`); else the same farther-limit rule on qpos0.
            od = (jm.get("gates") or {}).get("open_drive") or {}
            if od.get("direction") in ("primary", "reversed") and od.get("q_rest") is not None:
                q = float(od["q_rest"])
                primary = 1.0 if hi_ - q >= q - lo_ else -1.0
                sign = primary if od["direction"] == "primary" else -primary
                sign_from = f"probe:{od.get('gate')}:{od['direction']}"
            else:
                sign = 1.0 if abs(rest - lo_) <= abs(rest - hi_) else -1.0
                sign_from = "farther_limit_from_rest"
            canon = sorted([sign * (lo_ - rest), sign * (hi_ - rest)])
        pl, cl = M.link_of[body_by_name[j["parent"]]["id"]] if j["parent"] in body_by_name \
            else None, M.link_of[body_by_name[j["child"]]["id"]]
        piv = link_pivot[cl] if j["type"] == "prismatic" and joint_of_link.get(cl) is j \
            else P(d.xanchor[jid])
        joints.append({
            "name": j["name"], "type": j["type"], "built": True,
            "parent_link": pl, "child_link": cl,
            "axis_obj": _v(axis, 9), "pivot_obj": _v(piv, 7),
            "origin_in_parent": {"xyz": _v(link_pivot[cl] - link_pivot.get(pl, np.zeros(3)), 7),
                                 "rpy": [0.0, 0.0, 0.0]},
            "range": [lo_, hi_], "rest_value": _f(rest),
            "range_canonical": canon, "axis_canonical_obj": _v(sign * axis, 9),
            "to_source": {"sign": sign, "offset": _f(rest)},
            "opening_sign_from": sign_from,
            "damping": _f(m.dof_damping[int(m.jnt_dofadr[jid])], 6),
            "frictionloss": _f(m.dof_frictionloss[int(m.jnt_dofadr[jid])], 6),
            "verified": jm.get("verified"), "gates": jm.get("gates"),
            "source": None, "_source_name": jm.get("source_name"),
            "_verified_reason": jm.get("verified_reason")})
    by_src = {}
    for sj in meta.get("source_joints") or []:
        piv = np.asarray(sj.get("pivot") or [0, 0, 0], float)
        ax = np.asarray(sj.get("axis") or [0, 0, 0], float)
        if T_src:
            s, R, t = T_src
            piv_o, ax_o = s * R @ piv + t, R @ ax
            ax_o = ax_o / max(np.linalg.norm(ax_o), 1e-12)
        else:
            piv_o = ax_o = None
        by_src[sj["name"]] = {"name": sj["name"], "type": sj.get("type"),
                              "type_letter": sj.get("type_letter"),
                              "pivot_obj": _v(piv_o, 7) if piv_o is not None else None,
                              "axis_obj": _v(ax_o, 9) if ax_o is not None else None,
                              "range": sj.get("range"), "range_units": sj.get("range_units")}
    used = set()
    for jr in joints:
        sn = jr.pop("_source_name")
        # why a built joint is not verified (the label writer masks on it)
        why = jr.pop("_verified_reason", None)
        jr["verified_reason"] = (None if jr["verified"] is True else why or
                                 ("failed the gate" if jr["verified"] is False else
                                  "not tested"))
        if sn in by_src:
            src = dict(by_src[sn])
            # the declared joint in this joint's convention (axis = opening direction,
            # range from rest = 0), so source and built compare directly: the source
            # axis is flipped onto the built canonical axis' side, and its range read
            # from the source's zero pose with the same sign
            ax = src.get("axis_obj")
            bc = jr.get("axis_canonical_obj")
            rng = src.get("range") or [None, None]
            if ax is not None and bc is not None:
                sgn = 1.0 if float(np.dot(ax, bc)) >= 0 else -1.0
                src["axis_canonical_obj"] = _v(sgn * np.asarray(ax, float), 9)
                if None not in rng:
                    src["range_canonical"] = sorted([sgn * float(rng[0]), sgn * float(rng[1])])
            jr["source"] = src
            used.add(sn)
    # a multi-joint release model's welded joints: not in the MJCF, listed with their
    # per-joint verdict and why they are welded
    for w in meta.get("welded_joints") or []:
        sn = w.get("source_name")
        src = by_src.get(sn) if sn else None
        if src is not None:
            used.add(sn)
        joints.append({"name": w["name"], "type": (src or {}).get("type"), "built": False,
                       "welded": True, "parent_link": None, "child_link": None,
                       "verified": w.get("verified"), "gates": w.get("gates"),
                       "verified_reason": w.get("verified_reason"), "source": src})
    for sn, sj in by_src.items():
        if sn in used:
            continue
        joints.append({"name": sn, "type": sj["type"], "built": False,
                       "parent_link": None, "child_link": None, "verified": None,
                       "verified_reason": "not built",
                       "why_not_built": (meta.get("why_not_built") or {}).get(sn) or
                                        "declared by the source; this build drives one "
                                        "joint per object and welds or omits the others",
                       "source": sj})

    # --- standard URDF over links/ and hulls/ -------------------------------------------
    _write_urdf(tmp / "model.urdf", meta.get("id", out.name), links, joints, link_pivot)
    # The sidecar `simsure.sources.generic_urdf` reads, so this object can be re-gated
    # from its own URDF with no adapter (per-part material/density by visual name).
    obj_text = meta.get("object") or {}
    atomic_write(tmp / "gate_input.json", json.dumps({
        "object_name": obj_text.get("name") or meta.get("id"),
        "category": obj_text.get("category"),
        "visuals": {f"p{p['index']}": {k: v for k, v in {
            "name": p["name"], "material": p["material"],
            "density_kg_m3": p["density_kg_m3"],
            "priority_rank": (p.get("source") or {}).get("priority_rank")}.items()
            if v is not None} for p in parts}}, indent=1))
    gaps = dict(meta.get("urdf_gaps") or {})
    gaps.setdefault("note", "Present in the MJCF the gates ran against, not expressible "
                            "in URDF. The URDF is NOT the artifact the verdicts describe; "
                            "sim/fixed_main/model.xml is.")
    gaps["floating_base"] = M.free is not None
    gaps["dropped"] = urdf_gaps(M.m)
    atomic_write(tmp / "urdf_gaps.json", json.dumps(gaps, indent=2))

    # --- the record ---------------------------------------------------------------------
    asset = {
        "schema_version": SCHEMA_VERSION,
        "id": meta.get("id"),
        "object": meta.get("object") or {},
        "source": meta.get("source") or {},
        "split": "articulated" if any(j["built"] and j["type"] in ("revolute", "prismatic")
                                      for j in joints) else "rigid",
        "frame": {"up": "+Z", "units": "m", "origin": "AABB centre of the visual geometry",
                  "extent_m": _v(ext, 6),
                  "T_object_from_mjcf": [[*_v(Rz[i], 9), _f(-(Rz @ c)[i], 7)] for i in range(3)]
                  + [[0, 0, 0, 1]],
                  "mjcf_world_aabb_centre": _v(c, 7),
                  "source_fit": fit,
                  **_frame_convention(meta, ext, yaw, fit, M, P),
                  "note": "Z up. With convention `z_up_depth_x` depth is X: the side the "
                          "moving parts open toward is -X (`depth_from: motion`, "
                          "`front_sign: -1`); without moving parts it is a known converter "
                          "axis or the shallower horizontal extent and the front SIGN is "
                          "`front_sign` (unset without evidence). Otherwise X/Y are the "
                          "MJCF world's AABB axes."},
        "appearance": _appearance(tmp / "links", parts),
        "total_mass_kg": _f(sum(l["mass_kg"] for l in links), 7),
        "parts": parts, "links": links, "joints": joints,
        "stable_pose": meta.get("stable_pose"),
        "verdict": meta.get("verdict"),
        **({"verdict_extra": meta["verdict_extra"]} if meta.get("verdict_extra") else {}),
        "ladder": meta.get("ladder"),
        "provenance": {**(meta.get("provenance") or {}), "format": f"v1 schema {SCHEMA_VERSION}"},
        "files": {"urdf": "model.urdf", "gate_sidecar": "gate_input.json",
                  "mjcf": "sim/fixed_main/model.xml", "parts": "parts/", "links": "links/",
                  "hulls": "hulls/", "textures": "textures/", "images": "images/"},
        "no_uv_parts": no_uv,
        # the texture-coordinate convention of parts/ and links/, so a fix-up pass can
        # never flip an object twice
        "uv_convention": UV_CONVENTION,
    }
    atomic_write(tmp / "asset.json", json.dumps(asset, indent=2))

    for name, sd in (meta.get("sim") or {}).items():
        if sd and Path(sd).exists():
            hardlink_tree(Path(sd), tmp / "sim" / name,
                          skip=("model.urdf", "urdf_gaps.json"))
    for rel, sp in (meta.get("links_to_copy") or {}).items():
        if sp and Path(sp).exists():
            (hardlink_tree(Path(sp), tmp / rel) if Path(sp).is_dir()
             else _link_file(Path(sp), tmp / rel))
    if meta.get("render"):
        # the training views, from the shipped MJCF in its stable pose at qpos0 (same
        # cameras as the VLM prior views; `render_views` has the argument)
        from simsure.dataset import render_views
        try:
            asset["images"] = render_views.render_object(tmp / "sim" / "fixed_main",
                                                         tmp / "images")
        except Exception as e:                                      # noqa: BLE001
            asset["images"] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
        atomic_write(tmp / "asset.json", json.dumps(asset, indent=2))
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, out)
    return asset


def _link_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _appearance(links_dir: Path, parts: list[dict]) -> dict:
    """Texture statistics: mean albedo and the fraction of near-black texels (OmniPart
    composites on black, and a dark object vanishes there)."""
    try:
        from PIL import Image
    except ImportError:                                            # pragma: no cover
        return {}
    means, darks = [], []
    for f in sorted({p["texture"] for p in parts if p.get("texture")}):
        try:
            im = np.asarray(Image.open(links_dir.parent / f).convert("RGB")
                            .resize((64, 64)), float) / 255.0
        except Exception:                                          # noqa: BLE001
            continue
        lum = im @ [0.2126, 0.7152, 0.0722]
        means.append(im.reshape(-1, 3).mean(0))
        darks.append(float((lum < 0.1).mean()))
    if not means:
        return {"textured": False}
    return {"textured": True, "albedo_mean": _v(np.mean(means, 0), 4),
            "dark_fraction": _f(np.mean(darks), 4)}


def _write_urdf(path: Path, name: str, links: list[dict], joints: list[dict],
                link_pivot: dict) -> None:
    """Links sit at their joint anchors with the object frame's orientation, so every
    mesh (stored in the object frame) is placed by `origin = -link_pivot`."""
    from xml.etree import ElementTree as ET
    robot = ET.Element("robot", {"name": str(name)})

    def fmt(v):
        return " ".join(f"{float(x):.9g}" for x in v)

    for l in links:
        el = ET.SubElement(robot, "link", {"name": l["name"]})
        p = np.asarray(l["frame_origin_obj"], float)
        if l["mass_kg"] > 0:
            ine = ET.SubElement(el, "inertial")
            ET.SubElement(ine, "origin", {"xyz": fmt(np.asarray(l["com_obj"]) - p),
                                          "rpy": "0 0 0"})
            ET.SubElement(ine, "mass", {"value": f"{l['mass_kg']:.9g}"})
            I = l["inertia_obj"]
            ET.SubElement(ine, "inertia", {
                "ixx": f"{I[0][0]:.9g}", "ixy": f"{I[0][1]:.9g}", "ixz": f"{I[0][2]:.9g}",
                "iyy": f"{I[1][1]:.9g}", "iyz": f"{I[1][2]:.9g}", "izz": f"{I[2][2]:.9g}"})
        # one <visual> per part (the material unit), so a reader that sets mass from
        # material — the generic gate — sees every part, not one merged mesh per link
        for i in l["parts"]:
            v = ET.SubElement(el, "visual", {"name": f"p{i}"})
            ET.SubElement(v, "origin", {"xyz": fmt(-p), "rpy": "0 0 0"})
            ET.SubElement(ET.SubElement(v, "geometry"), "mesh",
                          {"filename": f"parts/p{i}.obj"})
        for k, h in enumerate(l["hulls"]):
            col = ET.SubElement(el, "collision", {"name": f"{l['name']}_c{k}"})
            ET.SubElement(col, "origin", {"xyz": fmt(-p), "rpy": "0 0 0"})
            ET.SubElement(ET.SubElement(col, "geometry"), "mesh", {"filename": h})
    for j in joints:
        if not j.get("built") or not j.get("parent_link"):
            continue
        jt = j["type"] if j["type"] in ("revolute", "prismatic") else "fixed"
        lo, hi = j.get("range") or [None, None]
        if jt == "revolute" and lo is None:
            jt = "continuous"
        el = ET.SubElement(robot, "joint", {"name": j["name"], "type": jt})
        ET.SubElement(el, "parent", {"link": j["parent_link"]})
        ET.SubElement(el, "child", {"link": j["child_link"]})
        ET.SubElement(el, "origin", {"xyz": fmt(j["origin_in_parent"]["xyz"]), "rpy": "0 0 0"})
        ET.SubElement(el, "axis", {"xyz": fmt(j["axis_obj"])})
        if jt in ("revolute", "prismatic"):
            ET.SubElement(el, "limit", {"lower": f"{lo:.9g}", "upper": f"{hi:.9g}",
                                        "effort": "1000", "velocity": "10"})
        ET.SubElement(el, "dynamics", {"damping": f"{j['damping']:.9g}",
                                       "friction": f"{j['frictionloss']:.9g}"})
    ET.indent(robot, space="  ")
    atomic_write(path, '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode"))
