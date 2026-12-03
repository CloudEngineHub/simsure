"""Repairs for the interior defects (`verify.mujoco.interior`) the final steps find, on a
release model (`<asset>/sim/fixed_main`), written to a new dir. The release is never touched.

* ``reseg`` (handle_only, panel_no_box, front_only): move the carcass parts that make up the rest of
  the drawer into the moving link -- the sheet the handle sits on (``sheet_parts``
  covering the leaf, not the carcass face itself) and every part in the leaf's swept
  slot (``slot_parts``) -- re-measuring after each step until the joint reads ``ok``.
* ``split`` (fused): the leaf's two panel groups become two links; a door's second leaf
  gets its own hinge on its far edge with the axis reversed, a drawer's its own slide.
  A part spanning both groups is cut along its mesh components (visual) and the cut
  plane (colliders: each straddling hull is sliced into two convex pieces).
* ``weld`` (no_interior, and every repair that fails or is not tried): the joint is welded
  at rest (`multijoint.release_model`), recorded ``welded: <class>``.

After a reseg/split, rest overlaps between the moved colliders and the carcass are
cleared with the converter's own `colliders.clear_rest_overlap`; a joint that then does
not open gets one `colliders.carve_leaves` pass. Every candidate is re-tested with the
release verifier (:func:`retest`: per-joint A8b/A6b drives on views of the model, then
`perjoint.release_gate` = static profile + object-level dynamic battery, judged by
`criteria.judge_object`) and with the interior test itself.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from simsure.verify.mujoco import interior as I
from simsure.core.fileio import atomic_write


#: half the gap left between the two collider halves of a split part (m): a 6 mm seam;
#: 1.5 mm (`colliders.CARVE_DELTA`) leaves the halves rubbing once the leaves swing
SPLIT_GAP = 0.003


def _copy_model(src: Path, dst: Path) -> Path:
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for f in ("model.xml", "model_noexclude.xml", "convert_info.json"):
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    shutil.copytree(src / "meshes", dst / "meshes")
    return dst


# --- frames ------------------------------------------------------------------------------
def _quat_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def _local(el) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) of an XML element's pos/quat (the only orientation form the converter
    writes; euler/axisangle are refused)."""
    for k in ("euler", "axisangle", "xyaxes", "zaxis"):
        if el.get(k) is not None:
            raise ValueError(f"cannot re-parent a geom with {k}=")
    t = np.array([float(x) for x in (el.get("pos") or "0 0 0").split()])
    q = np.array([float(x) for x in (el.get("quat") or "1 0 0 0").split()])
    return _quat_mat(q), t


def _set_local(el, R, t) -> None:
    el.set("pos", " ".join(f"{x:.9g}" for x in t))
    q = _mat_quat(R)
    if np.abs(q - [1, 0, 0, 0]).max() > 1e-9:
        el.set("quat", " ".join(f"{x:.9g}" for x in q))
    elif "quat" in el.attrib:
        del el.attrib["quat"]


class Xml:
    """model.xml as a tree + the compiled model's body world frames at qpos0."""

    def __init__(self, model_dir: Path):
        import mujoco
        self.dir = Path(model_dir)
        self.tree = ET.parse(self.dir / "model.xml")
        self.root = self.tree.getroot()
        self.parent = {c: p for p in self.root.iter() for c in p}
        self.m = mujoco.MjModel.from_xml_path(str(self.dir / "model.xml"))
        d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, d)
        self.bw = {}
        for b in range(self.m.nbody):
            n = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b)
            self.bw[n] = (d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy())
        self.bodies = {b.get("name"): b for b in self.root.iter("body")}

    def body_of(self, el) -> str:
        p = self.parent[el]
        return p.get("name") if p.tag == "body" else "world"

    def world(self, body: str):
        return self.bw.get(body, (np.eye(3), np.zeros(3)))

    def reparent(self, el, dst_body: str) -> None:
        """Move geom `el` into `dst_body`, keeping its world pose at qpos0."""
        R0, t0 = self.world(self.body_of(el))
        R1, t1 = self.world(dst_body)
        Rl, tl = _local(el)
        Rw, tw = R0 @ Rl, R0 @ tl + t0
        self.parent[el].remove(el)
        self.bodies[dst_body].append(el)
        self.parent[el] = self.bodies[dst_body]
        _set_local(el, R1.T @ Rw, R1.T @ (tw - t1))

    def write(self, f: str = "model.xml") -> None:
        ET.indent(self.root, "  ")
        atomic_write(self.dir / f, ET.tostring(self.root, encoding="unicode") + "\n")


def _geom_body(M: I.Model, joint: str) -> str:
    """The body holding the leaf's visuals (`<leaf>_m` in a converter model)."""
    import mujoco
    leaf = M.subtree(joint)
    cnt: dict = {}
    for g in M.vis:
        b = int(M.m.geom_bodyid[g])
        if b in leaf:
            cnt[b] = cnt.get(b, 0) + 1
    b = max(cnt, key=cnt.get)
    return mujoco.mj_id2name(M.m, mujoco.mjtObj.mjOBJ_BODY, b)


def _part_geoms(X: Xml, M: I.Model, k) -> list:
    return [g for g in X.root.iter("geom")
            if g.get("name") and str(I.part_of(g.get("name"), M.extra)) == str(k)]


# --- reseg -------------------------------------------------------------------------------
#: the sheet a handle sits on is moved only when it is a panel (thin along the opening
#: axis, as a drawer front is) and not the whole carcass face (a one-drawer cabinet's front is
#: ~85 % of it); a deep part is the carcass body itself. A wrong pick is caught by the
#: re-measure (must read `ok`) and the re-test.
RESEG_SHEET_MAX_AREA = 0.9
RESEG_SHEET_MAX_DEPTH = 0.15


def box_modelled(row: dict) -> bool:
    """Re-segment only where the drawer box (the interior) is modelled as its
    own static part -- carcass parts in the leaf's swept slot that form a box (`classify`'s
    box rule: deep enough, covering the footprint) and that a part name can address.
    Without one there is nothing to move front + handle + box together: weld instead."""
    nameable = [k for k in (row.get("slot_parts") or {}) if not str(k).startswith("g")]
    return bool(nameable and row.get("slot_depth", 0) >= I.TH["slot_depth_min"]
                and row.get("slot_cover", 0) >= I.TH["slot_cover_min"])


def reseg_candidates(row: dict) -> list:
    """Carcass parts to move into the leaf for one measured row.

    handle_only: the sheet the handle sits on (a part covering >= 30 % of the handle that
    is not the carcass face itself), plus the slot parts. panel_no_box: the parts in the
    front's swept slot, only when together they form a box (`classify`'s box rule), so a
    rail or divider is not dragged out on its own. A part the regex cannot name ("g<id>")
    is never moved."""
    slot = [k for k in (row.get("slot_parts") or {})]
    if row.get("class") == "handle_only":
        out = [k for k, s in (row.get("sheet_parts") or {}).items()
               if s["cov"] >= 0.3 and s["area_frac"] <= RESEG_SHEET_MAX_AREA
               and s.get("depth", 1.0) <= RESEG_SHEET_MAX_DEPTH]
        out += [k for k in slot if k not in out]
    elif row.get("class") in ("panel_no_box", "front_only"):
        out = slot if row.get("slot_cover", 0) >= I.TH["slot_cover_min"] else []
    else:
        out = []
    return [k for k in out if not str(k).startswith("g")]


def reseg(ship: Path, joint: str, dst: Path, max_rounds: int = 3) -> dict:
    """Move carcass parts into the leaf until the joint measures ``ok`` (or nothing is
    left to move). Writes dst; returns {moved, rounds, row}."""
    _copy_model(ship, dst)
    moved, rounds = [], []
    for _ in range(max_rounds):
        M = I.Model(dst)
        row = I.measure_joint(M, joint)
        row["class"] = I.classify(row)
        rounds.append({"class": row["class"], "depth_ratio": row.get("depth_ratio"),
                       "coverage": row.get("coverage"), "handle_ratio": row.get("handle_ratio"),
                       "interior_frac": row.get("interior_frac")})
        if row["class"] == "ok":
            break
        cand = [k for k in reseg_candidates(row) if k not in moved]
        if not cand:
            break
        X = Xml(dst)
        gb = _geom_body(M, joint)
        n = 0
        for k in cand:
            for el in _part_geoms(X, M, k):
                if M.owner.get(int(M.m.body(X.body_of(el)).id)) is None:
                    X.reparent(el, gb)
                    n += 1
        X.write()
        moved += cand
        if not n:
            break
    else:
        M = I.Model(dst)
        row = I.measure_joint(M, joint)
        row["class"] = I.classify(row)
        rounds.append({"class": row["class"]})
    _sync_info(dst, joint, moved)
    return {"moved_parts": moved, "rounds": rounds, "final_class": rounds[-1]["class"]}


def _sync_info(dst: Path, joint: str, moved) -> None:
    info = json.loads((dst / "convert_info.json").read_text())
    info.setdefault("v8_interior", {})["reseg"] = {"joint": joint, "moved_parts": list(map(str, moved))}
    atomic_write(dst / "convert_info.json", json.dumps(info, indent=1, default=str))


# --- split -------------------------------------------------------------------------------
def _obj_split(src: Path, dst_keep: Path, dst_new: Path, side_of_vertex) -> tuple[int, int]:
    """Split an OBJ by face: faces whose vertices' component lies on side True go to
    dst_new. Keeps every v/vt/vn line so indices and UVs stay valid."""
    lines = src.read_text().splitlines()
    head, faces = [], []
    for ln in lines:
        (faces if ln.startswith("f ") else head).append(ln)
    V = np.array([[float(x) for x in ln.split()[1:4]] for ln in head if ln.startswith("v ")])
    fv = [[int(t.split("/")[0]) - 1 for t in ln.split()[1:]] for ln in faces]
    fv = [[i if i >= 0 else len(V) + i + 1 for i in f] for f in fv]
    # connected components over faces
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.array([(f[i], f[(i + 1) % len(f)]) for f in fv for i in range(len(f))])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    _, lab = connected_components(A, directed=False)
    comp_side = {}
    for c in np.unique(lab):
        comp_side[c] = side_of_vertex(V[lab == c].mean(0))
    keep, new = [], []
    for ln, f in zip(faces, fv):
        (new if comp_side[lab[f[0]]] else keep).append(ln)
    atomic_write(dst_keep, "\n".join(head + keep) + "\n")
    atomic_write(dst_new, "\n".join(head + new) + "\n")
    return len(keep), len(new)


def _slice_hull(path: Path, n_local, d_local):
    """Convex OBJ hull -> (piece with n.x <= d, piece with n.x >= d), each a trimesh or
    None."""
    import trimesh
    h = trimesh.load(path, force="mesh", process=False)
    out = []
    for sgn in (-1, 1):
        try:
            # slice_mesh_plane keeps the side the normal points to
            p = trimesh.intersections.slice_mesh_plane(h, plane_normal=sgn * n_local,
                                                       plane_origin=n_local * d_local, cap=True)
            p = p.convex_hull if p is not None and len(p.faces) else None
            out.append(p if p is not None and p.volume > 1e-9 else None)
        except Exception:                                           # noqa: BLE001
            out.append(None)
    return out


def split(ship: Path, joint: str, row: dict, dst: Path) -> dict:
    """Two leaves from one (module doc). Returns {new_joint, moved, sliced}."""
    import mujoco
    f = row["fused"]
    _copy_model(ship, dst)
    M = I.Model(dst)
    X = Xml(dst)
    m = M.m
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
    M.pose()
    leaf_g = [g for g in M.vis if int(m.geom_bodyid[g]) in M.subtree(joint)]
    fr = I.joint_frame(M, joint, lambda: np.vstack([M.world_verts(g) for g in leaf_g]))
    e = fr[f["axis"]]
    LP = np.vstack([M.world_verts(g) for g in leaf_g])
    x = LP @ e
    x0, W = float(np.percentile(x, 0.5)), I._span(x)
    cut = float(f["cut_abs"]) if "cut_abs" in f else x0 + f["cut_frac"] * W
    jb = int(m.jnt_bodyid[jid])
    pivot = M.d.xpos[jb] + M.d.xmat[jb].reshape(3, 3) @ m.jnt_pos[jid]
    hinge_side_right = (pivot @ e) > cut          # the original leaf keeps the hinge side
    gb = _geom_body(M, joint)
    jb_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, jb)
    # new link: a sibling of the joint body
    jel = next(j for j in X.root.iter("joint") if j.get("name") == joint)
    jbody = X.parent[jel]
    pbody = X.parent[jbody]
    pname = pbody.get("name") if pbody.tag == "body" else "world"
    Rp, tp = X.world(pname)
    new_side = not hinge_side_right               # True = the "right" (> cut) side moves
    far = (float(np.percentile(x, 99.5)) if new_side else float(np.percentile(x, 0.5)))
    near = (float(np.percentile(x, 0.5)) if new_side else float(np.percentile(x, 99.5)))
    if fr["slide"]:
        p_new = pivot.copy()
    else:
        # mirror the source hinge: as far outside the far edge as it sits outside its own
        off = pivot @ e - near
        p_new = pivot + (far - off - pivot @ e) * e
    nj = f"{joint}_split"
    nb = ET.SubElement(pbody, "body", {"name": f"{jb_name}_split"})
    _set_local(nb, np.eye(3), Rp.T @ (p_new - tp))
    a_world = fr["axis"]
    a_new = a_world if fr["slide"] else -a_world
    ja = {k: v for k, v in jel.attrib.items() if k not in ("name", "pos", "axis")}
    ET.SubElement(nb, "joint", {"name": nj, **ja, "pos": "0 0 0",
                                "axis": " ".join(f"{v:.9g}" for v in Rp.T @ a_new)})
    gbn = ET.SubElement(nb, "body", {"name": f"{jb_name}_split_m"})
    _set_local(gbn, np.eye(3), -(Rp.T @ (p_new - tp)))
    X.bodies[nb.get("name")] = nb
    X.bodies[gbn.get("name")] = gbn
    X.parent[nb], X.parent[gbn] = pbody, nb
    # world frame of the new geometry body at rest = the parent's frame
    X.bw[gbn.get("name")] = (Rp, tp)
    on_new = (lambda w: (w @ e > cut) == new_side)
    moved, sliced, comp_split = [], [], []
    groups = {"left": f["left"], "right": f["right"]}
    new_labels = set(groups["right"] if new_side else groups["left"])
    whole_parts = {lab for lab in new_labels if "#" not in lab}
    comp_parts = {lab.split("#")[0] for lab in f["left"] + f["right"] if "#" in lab}
    Rg, tg = X.world(gb)
    next_k = max([int(k) for k in (I.part_of(g.get("name") or "", M.extra)
                                   for g in X.root.iter("geom")) if k is not None] + [0]) + 1
    asset = next(X.root.iter("asset"))
    for el in list(X.bodies[gb]):
        if el.tag != "geom":
            continue
        name = el.get("name") or ""
        k = I.part_of(name, M.extra)
        R0, t0 = X.world(gb)
        Rl, tl = _local(el)
        if str(k) in whole_parts:
            X.reparent(el, gbn.get("name"))
            moved.append(name)
            continue
        vis_name = f"p{k}_vis"
        if vis_name in comp_parts or (k is not None and f"p{k}_vis" in comp_parts):
            mesh_name = el.get("mesh")
            mel = next(a for a in asset.iter("mesh") if a.get("name") == mesh_name)
            mfile = dst / "meshes" / mel.get("file")
            to_world = lambda v: R0 @ (Rl @ v + tl) + t0
            if name.endswith("_vis"):
                nn = f"p{next_k}_vis"
                nfile = dst / "meshes" / f"{nn}.obj"
                # the kept half overwrites the copied file: `sim.cavity.Joint` reads
                # `meshes/<geom name>.obj`, so the name must keep pointing at it
                a, b = _obj_split(mfile, mfile, nfile, lambda c: on_new(to_world(c)))
                comp_split.append([name, a, b])
                if b:
                    ET.SubElement(asset, "mesh", {"name": nn, "file": nfile.name})
                    ng = ET.SubElement(X.bodies[gb], "geom", {**el.attrib, "name": nn, "mesh": nn})
                    X.parent[ng] = X.bodies[gb]
                    X.reparent(ng, gbn.get("name"))
                continue
            # collider hull of a split part: whole side, or sliced at the cut plane
            V = np.array(__import__("trimesh").load(mfile, force="mesh", process=False).vertices)
            Wv = np.array([to_world(v) for v in V])
            side = (Wv @ e > cut)
            if side.all() or (~side).all():
                if on_new(Wv.mean(0)):
                    X.reparent(el, gbn.get("name"))
                    moved.append(name)
                continue
            # plane in mesh-file coords: e.(R0(Rl v + tl) + t0) = cut
            n_loc = Rl.T @ (R0.T @ e)
            d_loc = (cut - e @ t0 - (R0.T @ e) @ tl) / np.linalg.norm(n_loc)
            n_loc = n_loc / np.linalg.norm(n_loc)
            # the two halves keep a SPLIT_GAP between them, so the leaves do not rub
            lo_p = _slice_hull(mfile, n_loc, d_loc - SPLIT_GAP)[0]
            hi_p = _slice_hull(mfile, n_loc, d_loc + SPLIT_GAP)[1]
            mass = float(el.get("mass") or 0)
            vols = [p.volume if p is not None else 0 for p in (lo_p, hi_p)]
            if not sum(vols):
                continue
            pieces = []
            for tag, p, vol in (("lo", lo_p, vols[0]), ("hi", hi_p, vols[1])):
                if p is None:
                    continue
                pn = f"{mesh_name}_{tag}"
                p.export(dst / "meshes" / f"{pn}.obj")
                ET.SubElement(asset, "mesh", {"name": pn, "file": f"{pn}.obj"})
                attrs = {**el.attrib, "name": f"{name}_{tag}", "mesh": pn}
                if mass:
                    attrs["mass"] = f"{mass * vol / sum(vols):.6g}"
                ng = ET.SubElement(X.bodies[gb], "geom", attrs)
                X.parent[ng] = X.bodies[gb]
                pieces.append((tag, ng))
            X.bodies[gb].remove(el)
            for tag, ng in pieces:
                # "hi" = the n.x >= d side = e.x > cut
                if (tag == "hi") == new_side:
                    X.reparent(ng, gbn.get("name"))
            sliced.append(name)
    X.write()
    info = json.loads((dst / "convert_info.json").read_text())
    roles = info.get("joint_roles") or {}
    roles[nj] = roles.get(joint, "closure")
    info["joint_roles"] = roles
    info.setdefault("v8_interior", {})["split"] = {"joint": joint, "new_joint": nj,
                                                   "moved": moved, "sliced": sliced,
                                                   "components": comp_split}
    atomic_write(dst / "convert_info.json", json.dumps(info, indent=1, default=str))
    mujoco.MjModel.from_xml_path(str(dst / "model.xml"))   # must compile
    return {"new_joint": nj, "moved": moved, "sliced": sliced, "components": comp_split}


# --- weld --------------------------------------------------------------------------------
def weld(ship: Path, joint: str, dst: Path, why: str) -> dict:
    from simsure.verify.mujoco import multijoint as MJ
    M = I.Model(ship)
    movable = [j for j in M.joints if j != joint]
    shutil.rmtree(dst, ignore_errors=True)
    rel = MJ.release_model(ship, movable, dst, welded={joint: f"welded: {why}"})
    # meshes is a symlink to `ship`'s: the retest only reads them
    return rel


# --- retest ------------------------------------------------------------------------------
#: build-row fields (`multijoint.build`) a re-test carries over per joint name
BUILD_ROW_KEYS = ("source_name", "n_dof", "target_info", "leaf_role", "leaf_spinner",
                  "continuous", "joint_direction_pick", "handle_geom", "handle_source",
                  "hollow_verified", "matched_by")


def retest(model_dir: Path, work: Path, arm: str, oid: str,
           build_rows: dict | None = None, keep_raw: bool = False) -> dict:
    """The release verifier on a model dir: per-joint drives on views of it
    (`perjoint.sweep_built`), then `perjoint.release_gate` (static profile + dynamic
    battery on the release model), judged by `criteria.judge_object`.

    ``build_rows`` = {joint name: its `multijoint.build` row} (the kept `ship/` model's
    `build.json`, or a fresh build's): each joint's variant decisions (declared
    direction, spinner, chain, target fields) as the release sweep had them. Without
    them a joint is driven from the model alone. ``keep_raw`` adds ``raw`` = {build, sweep,
    release}: the build dict, the per-joint sweep and the full release block (with its
    ``dynamic`` battery), which the verdict alone drops."""
    import mujoco

    from simsure.verify.mujoco import perjoint
    from simsure.core import criteria
    model_dir, work = Path(model_dir), Path(work)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    m = mujoco.MjModel.from_xml_path(str(model_dir / "model.xml"))
    info = json.loads((model_dir / "convert_info.json").read_text())
    roles = info.get("joint_roles") or {}
    js = []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                      int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        row = {"articulation": len(js), "joint": name, "built": True, "source_name": name,
               "range": [float(x) for x in m.jnt_range[j]], "leaf_role": roles.get(name),
               "target_info": {}}
        src = (build_rows or {}).get(name) or {}
        row.update({k: src[k] for k in BUILD_ROW_KEYS if src.get(k) is not None})
        js.append(row)
    b = {"ship_dir": str(model_dir), "joints": js, "n_articulations": len(js),
         "consistent": True, "object_id": oid, "arm": arm}
    sweep = perjoint.sweep_built(oid, b, arm, work / "pj") if js else {"joints": []}
    mj = work / "mj"
    mj.mkdir()
    atomic_write(mj / "build.json", json.dumps(b, default=str))
    rel = perjoint.release_gate(mj, sweep, arm, dst=work / "release")
    v = criteria.judge_object(None, {"perjoint": {"release": rel}}, articulated=bool(js))
    rows = {r["joint"]: {k: r.get(k) for k in ("articulates", "outcome", "decided_by", "error")}
            for r in sweep.get("joints") or []}
    out = {"tier": v.tier, "ship_tier": v.ship_tier, "accepted": bool(v.accepted),
           "failure": v.failure,
           "failed_all": list(v.failed_all or []), "failed_gates": list(v.failed_gates or []),
           "profile": v.profile, "tags": list(v.tags or []),
           "unmeasured": list(v.unmeasured or []), "movable": rel.get("movable"),
           "welded": rel.get("welded"), "rigid": rel.get("rigid"), "joint_rows": rows,
           "static_failed": (rel.get("static") or {}).get("failed_gates"),
           "release_dir": str(work / "release")}
    if keep_raw:
        out["raw"] = {"build": b, "sweep": sweep, "release": rel}
    return out


def _passed(rt: dict, need_joints) -> bool:
    """Verified with every repaired joint still movable (a rigid fallback never passes)."""
    return (rt.get("ship_tier") in ("verified_articulated", "verified_rigid")
            and all(j in (rt.get("movable") or []) for j in need_joints))


def repair_and_retest(asset_dir: Path | None, joint: str, cls: str, work: Path, arm: str,
                      baseline: bool = False, *, ship: Path | None = None,
                      oid: str | None = None, box_rule: bool = False,
                      weld_why: str | None = None, retest_weld: bool = True,
                      build_rows: dict | None = None) -> dict:
    """Re-segment (handle_only, panel_no_box, front_only) or split (fused); re-test; weld
    if that fails. no_interior is welded directly. Returns {attempts, outcome, final_tier,
    model_dir} (``model_dir`` = the repaired or welded model, before the re-test's own welds).

    ``ship`` = the model dir to repair (default ``<asset_dir>/sim/fixed_main``).
    ``box_rule`` (as `refine.finalize` uses it): handle_only / panel_no_box /
    front_only re-segment only when :func:`box_modelled`; else straight to the weld.
    ``weld_why`` overrides the recorded weld reason (default: the class map below)."""
    ship = Path(ship) if ship is not None else Path(asset_dir) / "sim" / "fixed_main"
    oid = oid or Path(asset_dir or ship).name
    work = Path(work)
    attempts = []
    if baseline:
        attempts.append({"repair": "none", **retest(ship, work / "rt_none", arm, oid, build_rows)})
        attempts[-1]["passed"] = _passed(attempts[-1], [joint])
    cand = None
    row0 = None
    if box_rule and cls in ("handle_only", "panel_no_box", "front_only"):
        row0 = I.measure_joint(I.Model(ship), joint)
        row0["class"] = I.classify(row0)
    if row0 is not None and not box_modelled(row0):
        attempts.append({"repair": "reseg", "passed": False,
                         "why": "box not modelled as its own part (USER 11-27)",
                         "class_now": row0["class"]})
    elif cls in ("handle_only", "panel_no_box", "front_only"):
        d = work / "reseg"
        r = reseg(ship, joint, d)
        a = {"repair": "reseg", **r}
        if r["moved_parts"] and r["final_class"] == "ok":
            _clear(d, [joint], a)
            a.update(retest(d, work / "rt_reseg", arm, oid, build_rows))
            a["passed"] = _passed(a, [joint])
            cand = (d, [joint])
        else:
            a["passed"] = False
            a["why"] = "nothing to move" if not r["moved_parts"] else f"still {r['final_class']}"
        attempts.append(a)
    elif cls == "fused":
        M = I.Model(ship)
        row = I.measure_joint(M, joint, cavity=False)
        a = {"repair": "split"}
        if row.get("fused"):
            d = work / "split"
            try:
                r = split(ship, joint, row, d)
                a.update(r)
                M2 = I.Model(d)
                a["after"] = {j: I.classify(I.measure_joint(M2, j))
                              for j in (joint, r["new_joint"])}
                _clear(d, [joint, r["new_joint"]], a)
                a.update(retest(d, work / "rt_split", arm, oid, build_rows))
                a["passed"] = _passed(a, [joint, r["new_joint"]])
                cand = (d, [joint, r["new_joint"]])
            except Exception as e:                                  # noqa: BLE001
                a.update(passed=False, why=f"{type(e).__name__}: {str(e)[:200]}")
        else:
            a.update(passed=False, why="no split found at measure time")
        attempts.append(a)
    if cand and not attempts[-1]["passed"] and _opening_failed(attempts[-1], cand[1]):
        d, js = cand
        from simsure.refine import colliders
        a = {"repair": attempts[-1]["repair"] + "+carve"}
        try:
            a["carve"] = {j: colliders.carve_leaves(d, [j])[j].get("repair_kind") for j in js}
            a.update(retest(d, work / "rt_carve", arm, oid, build_rows))
            a["passed"] = _passed(a, js)
        except Exception as e:                                      # noqa: BLE001
            a.update(passed=False, why=f"{type(e).__name__}: {str(e)[:200]}")
        attempts.append(a)
    if any(a.get("passed") and a["repair"] != "none" for a in attempts):
        ok = next(a for a in attempts if a.get("passed") and a["repair"] != "none")
        md = {"reseg": work / "reseg", "split": work / "split"}[ok["repair"].split("+")[0]]
        nj = next((a.get("new_joint") for a in attempts if a.get("new_joint")), None)
        return {"attempts": attempts, "outcome": ok["repair"], "final_tier": ok["ship_tier"],
                "model_dir": str(md), "new_joint": nj}
    why = weld_why or {"no_interior": "no_interior",
                       "front_only": "no_interior"}.get(cls, f"{cls}_unrepaired")
    d = work / "weld"
    a = {"repair": "weld", "why": why, **weld(ship, joint, d, why)}
    if not retest_weld:
        # the caller re-verifies the finished model once (`refine.finalize`)
        a["passed"] = None
        attempts.append(a)
        return {"attempts": attempts, "outcome": "welded", "final_tier": None,
                "welded": why, "model_dir": str(d)}
    a.update(retest(d, work / "rt_weld", arm, oid, build_rows))
    # D2: an asset whose only movable joint we welded on purpose is verified rigid,
    # not a rigid fallback (`joints_failed` is the release model's tag for joints that
    # failed their drives; this one was welded on purpose and its rigid gates passed)
    if (a.get("ship_tier") == "verified_rigid_fallback" and not a.get("joint_rows")
            and a.get("accepted")):
        a["ship_tier_release"] = a["ship_tier"]
        a["ship_tier"] = "verified_rigid"
    a["passed"] = a.get("ship_tier") in ("verified_articulated", "verified_rigid")
    attempts.append(a)
    return {"attempts": attempts, "outcome": "welded" if a["passed"] else "weld_failed",
            "final_tier": a.get("ship_tier"), "welded": why, "model_dir": str(d)}


def _opening_failed(a: dict, js) -> bool:
    rows = a.get("joint_rows") or {}
    return any((rows.get(j) or {}).get("articulates") is not True for j in js)


def _clear(d: Path, joints, a: dict) -> None:
    from simsure.refine import colliders
    try:
        r = colliders.clear_rest_overlap(d, joints=joints)
        a["rest_clear"] = {"pairs": len(r.get("pairs") or []),
                           "remaining": len(r.get("remaining") or [])}
    except Exception as e:                                          # noqa: BLE001
        a["rest_clear"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
