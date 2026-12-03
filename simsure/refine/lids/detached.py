"""Detached lid variant (one of the final steps, `refine.finalize`): build
``model_detached.xml`` and test it.

Writer (:func:`write_detached`): from the released ``model.xml``, the lid's joint is
replaced by a ``<freejoint>``; the lid subtree becomes a top-level body placed at its
authored (closed) world pose with its colliders, masses and inertials unchanged. The
base stays as released (welded, as in ``model.xml``). Contacts between lid and base are
kept live: ``<exclude>`` pairs naming a lid body are dropped and the lid colliders get
contact bits that meet every base collider's.

Tests (per candidate, each in its own dir under the run root):

* ``base``: the asset with the lid subtree removed, scored on its own profile (rigid
  if no joint is left) -- static gates (`verify.mujoco.profile_run.run_profile`) + G1
  floor settle;
* ``lid``: the lid alone as a rigid ``unposed`` object -- `Rigid-Unposed` static
  gates + G1 in its test pose (most stable face);
* ``pair``: base and lid both free on the floor, dropped and settled
  (`rollouts.primitives.settle`): base G1, lid stays put relative to the base (no slide off, no
  fall in, no tilt, still touching the base, not the floor), and G2 rest overlap
  between lid and base at t=0 and at rest.

The released original is scored with the same static profile, so a gate that already
failed on ``model.xml`` is told apart from one the split broke.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import mujoco

from simsure.refine.lids.detect import model_xml, subtree

LID_FREE = "lid_free"
DETACHED_XML = "model_detached.xml"
ORIENT_ATTRS = ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis")

#: pair settle tolerances (lid pose change relative to the base frame, settle end vs t=0)
SHIFT_FRAC, SHIFT_MIN_M = 0.05, 0.005     # horizontal: share of the lid's smaller xy size
DROP_FRAC, DROP_MIN_M = 0.10, 0.003       # vertical drop: share of the lid's height
RISE_MAX_M = 0.005
CLOSE_MIN_M = 0.0005      # a collider gap above this is closed in the detached file
LID_TILT_MAX_DEG = 10.0


# --- writer ---------------------------------------------------------------------------
def _find_body(root: ET.Element, name: str):
    for parent in root.iter():
        for ch in list(parent):
            if ch.tag == "body" and ch.get("name") == name:
                return parent, ch
    return None, None


def _names(el: ET.Element, tag: str) -> set[str]:
    return {e.get("name") for e in el.iter(tag) if e.get("name")}


def _bits(model, geoms) -> int:
    b = 0
    for g in geoms:
        b |= int(model.geom_contype[g]) | int(model.geom_conaffinity[g])
    return b or 1


def _uncarve(root: ET.Element, lid: ET.Element, meshdir: Path) -> dict:
    """Swap the lid's carved hulls back to the uncarved ones. The carve (the
    ``leaf_carve`` record) trims a moving part's hull where it overlaps the carcass at the
    closed pose -- for a lid that is the very surface it rests on. The split pieces
    ``<h>_s<k>`` of a carved hull ``<h>`` are dropped and their mass goes back on ``<h>``."""
    meshes = {e.get("name"): e for e in root.iter("mesh") if e.get("name")}
    geoms = {e.get("name"): e for e in lid.iter("geom") if e.get("name")}
    parent_of = {c: p for p in lid.iter() for c in p}
    swapped, dropped = [], []
    for gname, g in list(geoms.items()):
        me = meshes.get(g.get("mesh"))
        if me is None or not str(me.get("file", "")).endswith("_carved.obj"):
            continue
        base = re.match(r"^(.*)_s\d+$", gname)
        if base and base.group(1) in geoms:
            h = geoms[base.group(1)]
            if g.get("mass") and h.get("mass"):
                h.set("mass", f"{float(h.get('mass')) + float(g.get('mass')):.8g}")
            parent_of[g].remove(g)
            dropped.append(gname)
            continue
        orig = me.get("file").replace("_carved.obj", ".obj")
        if (meshdir / orig).exists():
            me.set("file", orig)
            swapped.append(gname)
    return {"swapped": swapped, "dropped_pieces": len(dropped)}


def detach_tree(src_xml: Path, joint: str, mode: str = "detached",
                meshdir: str | None = None,
                uncarve: bool = False) -> tuple[ET.ElementTree, dict]:
    """The released model with the lid joint's body handled per ``mode``:

    * ``detached``: lid subtree -> top-level free body at its authored world pose;
    * ``base``: lid subtree deleted;
    * ``lid``: only the lid subtree, as a free top-level body.

    ``meshdir`` rewrites the compiler's mesh/texture dirs (absolute, for copies written
    away from the release dir)."""
    m = mujoco.MjModel.from_xml_path(str(src_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
    if jid < 0:
        raise ValueError(f"joint {joint} not in model")
    b = int(m.jnt_bodyid[jid])
    lid_bodies = subtree(m, b)
    lid_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    lid_g = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in lid_bodies
             and (m.geom_contype[g] or m.geom_conaffinity[g])]
    base_g = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) not in lid_bodies
              and int(m.geom_bodyid[g]) != 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]
    pos, quat = d.xpos[b].copy(), d.xquat[b].copy()

    tree = ET.parse(src_xml)
    root = tree.getroot()
    if meshdir is not None:
        comp = root.find("compiler")
        if comp is None:
            comp = ET.SubElement(root, "compiler")
        for k in ("meshdir", "texturedir"):
            comp.set(k, meshdir)
    note: dict = {"lid_body": lid_name, "joint": joint, "mode": mode,
                  "lid_world_pos": [round(float(x), 6) for x in pos],
                  "lid_world_quat": [round(float(x), 6) for x in quat]}
    world = root.find("worldbody")
    parent, lid = _find_body(root, lid_name)
    if lid is None:
        raise ValueError(f"body {lid_name} not in XML")
    if any(p.get("childclass") for p in root.iter("body")) or lid.get("childclass"):
        # TODO(hack): childclass inheritance is not re-applied to a moved body — the
        # released converters emit none (checked on a sample) — copy the resolved
        # defaults onto the moved body — a model that uses childclass.
        note["childclass_present"] = True
    parent.remove(lid)
    lid_body_names = _names(lid, "body") | {lid_name}
    lid_joint_names = _names(lid, "joint")

    # joint-referencing elements (equality/tendon/actuator/sensor/keyframe) that would
    # dangle once the joint or the lid's DOF layout changes
    dropped = Counter()
    gone_joints = {joint} if mode == "detached" else lid_joint_names
    gone_bodies = set() if mode == "detached" else lid_body_names
    for sect in ("equality", "tendon", "actuator", "sensor", "contact"):
        for s in root.findall(sect):
            for e in list(s.iter()):
                if e is s:
                    continue
                refs = {e.get(k) for k in ("joint", "joint1", "joint2", "body1", "body2",
                                           "body", "objname")} - {None}
                hit = bool(refs & gone_joints) or bool(refs & gone_bodies)
                if sect == "contact" and e.tag == "exclude" and refs & lid_body_names:
                    hit = True                  # keep lid<->base contact live
                if hit:
                    for pp in s.iter():
                        if e in list(pp):
                            pp.remove(e)
                            dropped[f"{sect}.{e.tag}"] += 1
                            break
    for k in root.findall("keyframe"):
        root.remove(k)
        dropped["keyframe"] += 1
    note["dropped"] = dict(dropped)

    if mode in ("detached", "lid") and uncarve:
        note["uncarved"] = _uncarve(root, lid, src_xml.parent / (meshdir or "meshes"))
    if mode in ("detached", "lid"):
        for a in ORIENT_ATTRS:
            lid.attrib.pop(a, None)
        lid.set("pos", " ".join(f"{x:.8g}" for x in pos))
        lid.set("quat", " ".join(f"{x:.8g}" for x in quat))
        for j in list(lid):
            if j.tag == "joint" and j.get("name") == joint:
                lid.remove(j)
        lid.insert(0, ET.Element("freejoint", {"name": LID_FREE}))
        # contact bits: the lid meets every base collider (and the floor's bit 1)
        bits = _bits(m, base_g) | 1
        geoms_by_name = {e.get("name"): e for e in lid.iter("geom") if e.get("name")}
        changed = 0
        for g in lid_g:
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            e = geoms_by_name.get(nm)
            if e is None:
                continue
            ct, ca = int(m.geom_contype[g]), int(m.geom_conaffinity[g])
            meets = all((ct & int(m.geom_conaffinity[h])) or (int(m.geom_contype[h]) & ca)
                        for h in base_g)
            if not meets:
                e.set("contype", str(bits))
                e.set("conaffinity", str(bits))
                changed += 1
        note["lid_contact_bits_changed"] = changed
        if mode == "detached":
            world.append(lid)
        else:
            for ch in list(world):
                world.remove(ch)
            world.append(lid)
    return tree, note


def vertical_gap(m, d, lid_g: list[int], base_g: list[int], max_verts: int = 3000) -> float | None:
    """How far the lid can move straight down before it meets the base, in the current
    pose: min of the downward rays from lid vertices to the base and the upward rays from
    base vertices to the lid (for convex pieces the minimum vertical distance sits at a
    vertex of one of the two). None when nothing lies under the lid. Mutates
    ``m.geom_group``."""
    from simsure.refine.lids.detect import geom_world_verts
    rng = np.random.default_rng(0)

    def verts(gs):
        v = np.concatenate([geom_world_verts(m, d, g) for g in gs])
        return v[rng.choice(len(v), max_verts, replace=False)] if len(v) > max_verts else v

    lv, bv = verts(lid_g), verts(base_g)
    lo, hi = lv.min(0), lv.max(0)
    pad = 0.05 * (hi - lo)
    bv = bv[np.all((bv[:, :2] >= lo[:2] - pad[:2]) & (bv[:, :2] <= hi[:2] + pad[:2]), axis=1)]
    m.geom_group[:] = 0
    m.geom_group[lid_g] = 5
    m.geom_group[base_g] = 4
    GL = np.array([0, 0, 0, 0, 0, 1], np.uint8)
    GB = np.array([0, 0, 0, 0, 1, 0], np.uint8)
    gid = np.zeros(1, np.int32)
    eps = np.array([0.0, 0.0, 1e-4])
    best = None
    for v in lv:
        dist = mujoco.mj_ray(m, d, v - eps, np.array([0.0, 0.0, -1.0]), GB, 1, -1, gid)
        if dist >= 0 and (best is None or dist + 1e-4 < best):
            best = dist + 1e-4
    for v in bv:
        dist = mujoco.mj_ray(m, d, v + eps, np.array([0.0, 0.0, 1.0]), GL, 1, -1, gid)
        if dist >= 0 and (best is None or dist + 1e-4 < best):
            best = dist + 1e-4
    return best


def _split_geoms(m, lid_body: str, collider: bool):
    lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, lid_body)
    lid = subtree(m, lb)
    sel = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) != 0
           and bool(m.geom_contype[g] or m.geom_conaffinity[g]) == collider]
    return ([g for g in sel if int(m.geom_bodyid[g]) in lid],
            [g for g in sel if int(m.geom_bodyid[g]) not in lid])


def close_lid(xml: Path, lid_body: str) -> dict:
    """Seat the lid: the authored joint pose is not always closed (rest-at-jointmin is
    not an invariant; some lids are authored hovering). Lower it by the collider gap.
    Also reads the visual gap: a collider seat deeper than the visual one means the lid's
    colliders let it sink below where it visually rests (a carved lid, ``sink_mm``)."""
    from simsure.refine.lids.detect import geom_world_verts
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lc, bc = _split_geoms(m, lid_body, True)
    lvis, bvis = _split_geoms(m, lid_body, False)
    lv = np.concatenate([geom_world_verts(m, d, g) for g in lc])
    c = vertical_gap(m, d, lc, bc)
    m2 = mujoco.MjModel.from_xml_path(str(xml))
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    v = vertical_gap(m2, d2, lvis, bvis) if lvis and bvis else None
    lh = float(lv[:, 2].max() - lv[:, 2].min())
    out = {"collider_gap_mm": None if c is None else round(c * 1000, 2),
           "visual_gap_mm": None if v is None else round(v * 1000, 2),
           "lid_h_mm": round(lh * 1000, 2)}
    drop = c if (c is not None and c > CLOSE_MIN_M) else 0.0
    out["closed_drop_mm"] = round(drop * 1000, 2)
    out["sink_mm"] = (round((c - v) * 1000, 2) if c is not None and v is not None else None)
    # after closing, does the lid still sit on the opening (its top not below the base
    # top around it)? A lid with no seat drops into the vessel.
    bv = np.concatenate([geom_world_verts(m, d, g) for g in bc])
    lo, hi = lv.min(0), lv.max(0)
    pad = 0.15 * (hi - lo)
    near = bv[np.all((bv[:, :2] >= lo[:2] - pad[:2]) & (bv[:, :2] <= hi[:2] + pad[:2]), axis=1)
              & (bv[:, 2] <= hi[2])]          # not a bail handle arching over the lid
    base_top = float(near[:, 2].max()) if len(near) else None
    out["lid_top_below_rim_mm"] = (None if base_top is None else
                                   round((base_top - (hi[2] - drop)) * 1000, 2))
    return {**out, "drop_m": drop}


def write_detached(release_dir: Path, joint: str, out_path: Path | None = None,
                   uncarve: bool = False, close: bool = True) -> dict:
    """Write ``sim/fixed_main/model_detached.xml`` (or ``out_path``) next to the meshes,
    the lid seated (:func:`close_lid`). Temp file + ``os.replace``; never overwrites
    ``model.xml``. ``release_dir`` may also be a model dir itself (holding
    ``model.xml``: the converter's `lid_mode` option)."""
    src = Path(release_dir) / "model.xml"
    if not src.is_file():
        src = model_xml(release_dir)
    out_path = out_path or src.parent / DETACHED_XML
    meshdir = None if out_path.parent == src.parent else str(src.parent / "meshes")
    tree, note = detach_tree(src, joint, "detached", meshdir, uncarve)
    tmp = out_path.with_suffix(".xml.tmp")
    tree.write(tmp)
    if close:
        cl = close_lid(tmp, note["lid_body"])
        drop = cl.pop("drop_m")
        note["close"] = cl
        if drop > 0:
            _, lid = _find_body(tree.getroot(), note["lid_body"])
            pos = [float(x) for x in lid.get("pos").split()]
            pos[2] -= drop
            lid.set("pos", " ".join(f"{x:.8g}" for x in pos))
            tree.write(tmp)
    os.replace(tmp, out_path)
    return note


def export_field(note: dict, test: dict | None = None) -> dict:
    """The proposed `asset.json` entry (one per detachable joint)."""
    out = {"lid_modes": ["joint", "detached"], "joint": note["joint"],
           "lid_link": note["lid_body"], "files": {
               "joint": "sim/fixed_main/model.xml",
               "detached": f"sim/fixed_main/{DETACHED_XML}"},
           "detached_free_joint": LID_FREE,
           "lid_hulls": "uncarved" if note.get("uncarved", {}).get("swapped") else "as_joint"}
    if test is not None:
        out["detached_verified"] = bool(test.get("all_ok"))
    return out


# --- tests ----------------------------------------------------------------------------
def _write_variant(release_dir: Path, joint: str, mode: str, out_dir: Path,
                   info_patch: dict, uncarve: bool = False) -> dict:
    src = model_xml(release_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tree, note = detach_tree(src, joint, mode, str(src.parent / "meshes"), uncarve)
    tmp = out_dir / "model.xml.tmp"
    tree.write(tmp)
    os.replace(tmp, out_dir / "model.xml")
    info = json.loads((src.parent / "convert_info.json").read_text())
    info.update(info_patch)
    (out_dir / "convert_info.json").write_text(json.dumps(info, indent=1))
    return note


def _remaining_joints(xml: Path) -> list[str]:
    m = mujoco.MjModel.from_xml_path(str(xml))
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)
            if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]


def _profile(d: Path, profile: str | None = None) -> dict:
    from simsure.verify.mujoco.profile_run import run_profile
    r = run_profile(d, profile)
    return {"profile": r["profile"], "static_ok": r["static_gates_passed"],
            "failed": r["failed_gates"], "errors": r["gate_errors"]}


def _g1(d: Path) -> dict:
    from simsure.sim import floor_scene as FS
    r = FS.settle_on_floor(d, pin_joints=True)
    r.pop("metrics", None)
    return r


def _quat_angle_deg(q1, q2) -> float:
    dot = abs(float(np.dot(q1, q2)))
    return float(np.degrees(2 * np.arccos(min(1.0, dot))))


def _lid_in_base(data, bb: int, lb: int):
    """The lid's centre of mass and orientation in the base frame. The CoM, not the body
    origin: a lid body's origin is its joint frame, often at the base's centre far below
    the lid, so a small tilt would read as a large slide."""
    Rb = data.xmat[bb].reshape(3, 3)
    p = Rb.T @ (data.subtree_com[lb] - data.xpos[bb])
    q = np.zeros(4)
    qb_inv = np.zeros(4)
    mujoco.mju_negQuat(qb_inv, data.xquat[bb])
    mujoco.mju_mulQuat(q, qb_inv, data.xquat[lb])
    return p, q


def _pair_pen(model, data, lid_bodies: set[int], base_bodies: set[int]) -> dict:
    worst, nlb, nlf = 0.0, 0, 0
    for c in data.contact[:data.ncon]:
        b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
        lid1, lid2 = b1 in lid_bodies, b2 in lid_bodies
        if lid1 == lid2:
            continue
        other = b2 if lid1 else b1
        if other in base_bodies:
            nlb += 1
            worst = max(worst, -float(c.dist) * 1000.0)
        elif other == 0:
            nlf += 1
    return {"lid_base_pen_mm": round(worst, 2), "n_lid_base": nlb, "n_lid_floor": nlf}


def pair_settle(det_xml: Path, lid_body: str, close: dict | None = None) -> dict:
    """Base and lid free on the floor, both dropped by the same lift, settled. ``close``
    = the writer's :func:`close_lid` reading (the lid is already seated in the file)."""
    from simsure.sim import floor_scene as FS
    from simsure.sim.rollouts import primitives, protocol
    from simsure.core import thresholds as T
    from simsure.sim.records import model_size_L
    spec = mujoco.MjSpec.from_file(str(det_xml))
    base = spec.body("base") or spec.worldbody.first_body()
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in base.joints):
        base.add_freejoint(name=FS.FREE_JOINT)
    spec.worldbody.add_geom(name=FS.FLOOR_GEOM, type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0.0, 0.0, 1.0], friction=list(FS.FLOOR_FRICTION))
    m = spec.compile()
    FS.pin_articulation(m)
    d = mujoco.MjData(m)
    bq = FS.free_joint_qadr(m, FS.FREE_JOINT)
    lq = FS.free_joint_qadr(m, LID_FREE)
    mujoco.mj_forward(m, d)
    zbot = FS.lowest_collider_z(m, d)
    dz = (-zbot + FS.LIFT_M) if zbot is not None else FS.LIFT_M
    d.qpos[bq + 2] += dz
    d.qpos[lq + 2] += dz
    mujoco.mj_forward(m, d)
    bb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    bb = bb if bb >= 0 else 1
    lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, lid_body)
    lid_bodies = subtree(m, lb)
    base_bodies = set(range(1, m.nbody)) - lid_bodies
    L = model_size_L(m, d)
    bar = max(T.G2_REST_MIN_MM, T.G2_REST_FRAC * L * 1000.0)
    pen0 = _pair_pen(m, d, lid_bodies, base_bodies)
    # lid size from its colliders
    from simsure.refine.lids.detect import geom_world_verts
    lv = np.concatenate([geom_world_verts(m, d, g) for g in range(m.ngeom)
                         if int(m.geom_bodyid[g]) in lid_bodies
                         and (m.geom_contype[g] or m.geom_conaffinity[g])])
    lsz = lv.max(0) - lv.min(0)
    p0, q0 = _lid_in_base(d, bb, lb)
    ro = primitives.settle(m, d, seconds=FS.SETTLE_SECONDS, free_qadr=bq, dropped=True)
    met = ro.phase("settle")
    g1 = protocol.g1_reading(met)
    p1, q1 = _lid_in_base(d, bb, lb)
    pen1 = _pair_pen(m, d, lid_bodies, base_bodies)
    dp = p1 - p0
    shift = float(np.linalg.norm(dp[:2]))
    shift_tol = max(SHIFT_MIN_M, SHIFT_FRAC * float(min(lsz[:2])))
    drop_tol = max(DROP_MIN_M, DROP_FRAC * float(lsz[2]))
    tilt = _quat_angle_deg(q0, q1)
    r = {
        "fatal": ro.fatal, "base_g1_rests": g1["rests"], "base_tilt_deg": g1["tilt_deg"],
        "lid_shift_mm": round(shift * 1000, 2), "shift_tol_mm": round(shift_tol * 1000, 2),
        "lid_dz_mm": round(float(dp[2]) * 1000, 2), "drop_tol_mm": round(drop_tol * 1000, 2),
        "lid_tilt_deg": round(tilt, 2), "size_L_m": round(L, 4), "g2_bar_mm": round(bar, 2),
        "pen_t0": pen0, "pen_rest": pen1,
    }
    r["slid_off"] = bool(shift > shift_tol)
    close = close or {}
    r["close"] = close
    below = (close.get("lid_top_below_rim_mm") or 0.0) / 1000.0
    # total sink below the visual seat: the closing drop plus the settle drop, minus
    # the authored visual gap (unknown visual gap -> not measurable, not charged)
    v = close.get("visual_gap_mm")
    sink = (None if v is None else
            (close.get("closed_drop_mm") or 0.0) / 1000.0 - float(dp[2]) - max(v, 0.0) / 1000.0)
    r["sink_total_mm"] = None if sink is None else round(sink * 1000, 2)
    r["sank_below_visual_seat"] = bool(sink is not None and sink > drop_tol)
    r["no_seat"] = bool(below > drop_tol)
    r["fell_in"] = bool(dp[2] < -drop_tol or r["sank_below_visual_seat"] or r["no_seat"])
    r["rose"] = bool(dp[2] > RISE_MAX_M)
    r["tilted"] = bool(tilt > LID_TILT_MAX_DEG)
    r["on_base"] = bool(pen1["n_lid_base"] > 0 and pen1["n_lid_floor"] == 0)
    r["g2_t0_ok"] = bool(pen0["lid_base_pen_mm"] <= bar)
    r["g2_rest_ok"] = bool(pen1["lid_base_pen_mm"] <= bar)
    r["passed"] = bool(ro.fatal is None and g1["rests"] and not r["slid_off"]
                       and not r["fell_in"] and not r["rose"] and not r["tilted"]
                       and r["on_base"] and r["g2_t0_ok"] and r["g2_rest_ok"])
    return r


# --- one candidate --------------------------------------------------------------------
#: lid hull arms: as in the released joint model, and with the closed-pose carve undone
ARMS = ("carved", "uncarved")


def _arm(rel: Path, joint: str, out: Path, arm: str) -> dict:
    unc = arm == "uncarved"
    a: dict = {}
    det = out / f"detached_{arm}" / DETACHED_XML
    det.parent.mkdir(parents=True, exist_ok=True)
    note = write_detached(rel, joint, det, uncarve=unc)
    a["note"] = note
    mm = mujoco.MjModel.from_xml_path(str(det))
    a["detached_nq"] = int(mm.nq)
    ldir = out / f"lid_{arm}"
    _write_variant(rel, joint, "lid", ldir, {"target_joint": None, "support": "loose",
                                             "grounding_class": "unposed"}, unc)
    a["lid"] = _profile(ldir, "Rigid-Unposed")
    a["lid"]["g1"] = _g1(ldir)
    a["pair"] = pair_settle(det, note["lid_body"], note.get("close"))
    a["lid_ok"] = bool(a["lid"]["static_ok"] and a["lid"]["g1"].get("rests"))
    a["pair_ok"] = a["pair"]["passed"]
    return a


def test_one(release_dir: Path, joint: str, out: Path) -> dict:
    t0 = time.time()
    rel = Path(release_dir)
    r: dict = {"dir": str(rel), "joint": joint}
    # the original's static profile as baseline, scored on a copy (meshdir absolute):
    # nothing runs inside a release dir
    odir = out / "orig"
    odir.mkdir(parents=True, exist_ok=True)
    src = model_xml(rel)
    t = ET.parse(src)
    comp = t.getroot().find("compiler")
    for k in ("meshdir", "texturedir"):
        comp.set(k, str(src.parent / "meshes"))
    t.write(odir / "model.xml")
    shutil.copy(src.parent / "convert_info.json", odir / "convert_info.json")
    r["orig"] = _profile(odir)
    # base alone, scored on its own class (rigid when no joint is left)
    bdir = out / "base"
    _write_variant(rel, joint, "base", bdir, {})
    left = _remaining_joints(bdir / "model.xml")
    info = json.loads((bdir / "convert_info.json").read_text())
    if not left:
        info["target_joint"] = None
    elif info.get("target_joint") not in left:
        info["target_joint"] = left[0]
    (bdir / "convert_info.json").write_text(json.dumps(info, indent=1))
    r["base_joints_left"] = len(left)
    r["base"] = _profile(bdir)
    r["base"]["g1"] = _g1(bdir)
    pre = set(r["orig"]["failed"]) | set(r["orig"]["errors"])
    r["base"]["new_failed"] = sorted(set(r["base"]["failed"] + r["base"]["errors"]) - pre)
    r["base_ok"] = bool(not r["base"]["new_failed"] and r["base"]["g1"].get("rests"))
    r["base_ok_strict"] = bool(r["base"]["static_ok"] and r["base"]["g1"].get("rests"))
    # lid alone + pair, per hull arm (the uncarved arm only when the lid has a carve)
    r["arms"] = {"carved": _arm(rel, joint, out, "carved")}
    _, n_unc = detach_tree(src, joint, "lid", str(src.parent / "meshes"), True)
    r["lid_carved"] = bool(n_unc.get("uncarved", {}).get("swapped"))
    if r["lid_carved"]:
        r["arms"]["uncarved"] = _arm(rel, joint, out, "uncarved")
    for arm, a in r["arms"].items():
        a["all_ok"] = bool(r["base_ok"] and a["lid_ok"] and a["pair_ok"])
    # release pick: the as-joint hulls when they pass, else the uncarved ones
    pick = "carved" if r["arms"]["carved"]["all_ok"] or "uncarved" not in r["arms"] \
        else "uncarved"
    r["pick"] = pick
    r["all_ok"] = r["arms"][pick]["all_ok"]
    r["export_field"] = export_field(r["arms"][pick]["note"], r)
    r["seconds"] = round(time.time() - t0, 1)
    return r
