"""One model with every movable group, each joint driven with the others locked on it.

The per-asset build welds all but one articulation into the carcass
(`Converter.multi_joint=False`): a 4-drawer dresser is one drawer and a block.
`refine.multijoint.build` builds the object once with all of them (`multi_joint=True`,
nested leaves inside their parent; its module doc has the build steps). That
all-joints model lives in `ship/` (``ship_dir``). This module tests every joint on it:

* :func:`write_view`: the all-joints model with every joint but one LOCKED (deleted: its
  body welds to its parent at qpos0, or at an open pose for a sequential retest) and
  `convert_info.json` re-pointed at that joint. A locked sibling is its own body, so the
  driven leaf's base<->leaf exclude does not cover it; a leaf nested in the driven one
  rides it and keeps its own contacts. `perjoint` drives each view; :func:`gate` runs
  the export's full battery on each.
* :func:`release_model`: what is released. Every joint that passed its
  per-joint check (`perjoint.joint_passes`) movable, every other one welded at rest;
  none passed = rigid, tagged `joints_failed`. `perjoint.release_gate` judges it.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from simsure.core.fileio import atomic_write

#: all-joints model vs variant group-mass tolerance (relative): rounding of re-split hull masses
MASS_RTOL = 1e-4
MODEL_FILES = ("model.xml", "model_noexclude.xml")
#: why a joint was neither built nor driven: the per-joint sweep budget ran out
BUDGET_WHY = "not measured (budget)"
#: what a per-target build decides about ITS target, copied into the joint's view
TARGET_KEYS = ("leaf_spinner", "leaf_role", "leaf_volume_frac", "leaf_part_names",
               "range_role", "range_widened", "range_implausible", "axis_sign",
               "target_chain_dofs", "target_chain_dropped", "target_chain_dof_index",
               "target_chain_links", "target_priority_rank", "hollow_verified",
               "leaf_carcass_contact", "degenerate_floor_relaxed")


# --- consistency -----------------------------------------------------------------------
def signature(model_xml: Path, decimals: int = 5) -> dict:
    """What must be equal between the all-joints model and a per-joint variant, keyed by
    PHYSICS, not names (a chain target is emitted under different body names than the
    same chain as an extra leaf): each geom by (moving joint, mesh hash, world pos, contact
    bits, group), each moving group's mass, each joint's (type, anchor, axis, the meshes it
    moves) with its range and parent joint."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(model_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = lambda a: tuple(float(x) for x in np.round(np.asarray(a, float), decimals))  # noqa: E731
    jbody = {int(m.jnt_bodyid[j]): j for j in range(m.njnt)
             if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE)}

    def owner(b: int) -> int | None:
        """The body carrying the nearest joint above `b` (None = the carcass)."""
        while b > 0:
            if b in jbody:
                return b
            b = int(m.body_parentid[b])
        return None

    def mesh_hash(g: int) -> str:
        mid = int(m.geom_dataid[g])
        if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH) or mid < 0:
            return ""
        a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        return hashlib.md5(np.round(m.mesh_vert[a:a + n], 6).tobytes()).hexdigest()[:12]

    # A joint is (type, anchor, axis) and what it moves: two doors can share one hinge
    # line, and some objects carry identical copies of a leaf in one place, so the visual
    # geoms' part-index names go in too -- `p<N>_vis` is the source part, stable across
    # builds (hull names are not: a handle's hulls are renamed when it is the target).
    moves: dict[int, list[str]] = {}
    vmoves: dict[int, list[str]] = {}
    for g in range(m.ngeom):
        o = owner(int(m.geom_bodyid[g]))
        if o is not None:
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            h = mesh_hash(g) + (f":{n}" if re.fullmatch(r"p\d+_vis", n) else "")
            moves.setdefault(o, []).append(h)
            if not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):
                vmoves.setdefault(o, []).append(h)
    md5 = lambda xs: hashlib.md5("".join(sorted(xs)).encode()).hexdigest()[:12]  # noqa: E731
    jkey, joints, vkey = {}, {}, {}
    for b, j in jbody.items():
        k = (int(m.jnt_type[j]), r(d.xanchor[j]), r(d.xaxis[j]), md5(moves.get(b, [])))
        jkey[b] = k
        # the same joint by its visuals only: the hollow carve cuts every leaf in the
        # all-joints model but only the target in a variant, so a carved leaf's collider hashes
        # differ between the two
        vkey[b] = k[:3] + (md5(vmoves.get(b, [])),)
        joints[k] = {"range": r(m.jnt_range[j]), "limited": bool(m.jnt_limited[j]),
                     "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)}

    def group(b: int):
        o = owner(b)
        return "base" if o is None else jkey[o]
    geoms, mass = [], {}
    for g in range(m.ngeom):
        geoms.append((str(group(int(m.geom_bodyid[g]))), mesh_hash(g), r(d.geom_xpos[g]),
                      int(m.geom_contype[g]), int(m.geom_conaffinity[g]),
                      int(m.geom_group[g])))
    for b in range(1, m.nbody):
        k = str(group(b))
        mass[k] = mass.get(k, 0.0) + float(m.body_mass[b])
    # the kinematic tree: qpos0 poses cannot tell a nested leaf from a flattened one
    for b, k in jkey.items():
        joints[k]["parent"] = str(group(int(m.body_parentid[b])))

    # The same three, keyed by the visual joint key: what `differences` compares. The
    # collider-hashed key differs for every carved leaf (the carve cuts all leaves in the
    # all-joints model, one in a variant), so the two would never match on it.
    def vgroup(b: int):
        o = owner(b)
        return "base" if o is None else vkey[o]
    vgeoms, vmass, vjoints = [], {}, {}
    for g in range(m.ngeom):
        if not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):
            vgeoms.append((str(vgroup(int(m.geom_bodyid[g]))), mesh_hash(g),
                           r(d.geom_xpos[g]), int(m.geom_group[g])))
    for b in range(1, m.nbody):
        k = str(vgroup(b))
        vmass[k] = vmass.get(k, 0.0) + float(m.body_mass[b])
    for b, j in jbody.items():
        vjoints[str(vkey[b])] = (r(m.jnt_range[j]), bool(m.jnt_limited[j]),
                                 str(vgroup(int(m.body_parentid[b]))))
    return {"n_joints": len(jbody),
            "geoms": sorted(geoms), "mass": {k: round(v, 6) for k, v in mass.items()},
            "vgeoms": sorted(vgeoms), "vmass": {k: round(v, 6) for k, v in vmass.items()},
            "vjoints": vjoints,
            "joints": joints, "jkey_of_body": {
                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): k for b, k in jkey.items()},
            # visual key -> joint key, only where the visual key is unique on the model
            "jkey_of_vkey": {v: jkey[b] for b, v in vkey.items()
                             if list(vkey.values()).count(v) == 1},
            "body_group": {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): group(b)
                           for b in range(1, m.nbody)}}


def differences(a: dict, b: dict) -> list[str]:
    """What differs between the all-joints model and a variant, on what both must share: visual
    geoms, per-group mass and joints (frame, what it moves, range, parent), all keyed by
    the visual joint key. Colliders are not compared: the hollow carve makes them
    target-dependent by design, so comparing them would flag most joints on models whose
    visuals, frames, ranges and mass are identical."""
    out = []
    if a["vgeoms"] != b["vgeoms"]:
        n = len(set(a["vgeoms"]) ^ set(b["vgeoms"]))
        out.append(f"visual geoms differ ({len(a['vgeoms'])} vs {len(b['vgeoms'])}, "
                   f"{n} unmatched)")
    # relative: a carved hull's mass is re-split by volume and printed at 6 significant
    # digits, so a heavy carcass can come back 1e-4 kg off
    ka, kb = set(a["vmass"]), set(b["vmass"])
    if ka != kb or any(abs(a["vmass"][k] - b["vmass"][k]) > MASS_RTOL * max(
            abs(a["vmass"][k]), 1e-9) for k in ka):
        out.append("group masses differ")
    if a["vjoints"] != b["vjoints"]:
        out.append(f"joints differ ({len(a['vjoints'])} vs {len(b['vjoints'])})")
    return out


# --- per-joint views ---------------------------------------------------------------------
def lock_joints_xml(text: str, keep, open_at: dict | None = None,
                    model_xml: Path | None = None) -> tuple[str, list[str]]:
    """Delete every hinge/slide `<joint>` not in ``keep`` (one name or a set; an empty set
    welds them all): its body welds to its parent.

    ``open_at`` = {joint: q} welds those bodies at q instead of qpos0 (a sequential
    retest's opened blocker); their poses come from ``model_xml`` compiled at those q.
    Returns the text and the names of the locked joints."""
    keep = {keep} if isinstance(keep, str) else set(keep)
    root = ET.fromstring(text)
    parent = {c: p for p in root.iter() for c in p}
    js = list(root.iter("joint"))
    bad = [j.get("name") for j in js if (j.get("type") or "hinge") not in ("hinge", "slide")]
    if bad:
        raise ValueError(f"cannot lock non-hinge/slide joints {bad}")
    missing = sorted(keep - {j.get("name") for j in js})
    if missing:
        raise ValueError(f"joints {missing} not in the model")
    poses = _poses_at(model_xml, open_at) if open_at else {}
    locked = []
    for j in js:
        name = j.get("name")
        if name in keep:
            continue
        body = parent[j]
        if name in poses:
            pos, quat = poses[name]
            body.set("pos", " ".join(f"{x:.9g}" for x in pos))
            body.set("quat", " ".join(f"{x:.9g}" for x in quat))
        body.remove(j)
        locked.append(name)
    ET.indent(root, "  ")
    return ET.tostring(root, encoding="unicode") + "\n", locked


def _poses_at(model_xml: Path, q: dict) -> dict:
    """{joint: (pos, quat)} of each joint's body relative to its parent, every joint in
    ``q`` set to its value (the others at qpos0)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(model_xml))
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    for name, v in q.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]] = v
    mujoco.mj_kinematics(m, d)
    out = {}
    for name in q:
        b = int(m.jnt_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)])
        p = int(m.body_parentid[b])
        qpi, rel_p, rel_q = np.zeros(4), np.zeros(3), np.zeros(4)
        mujoco.mju_negQuat(qpi, d.xquat[p])
        mujoco.mju_rotVecQuat(rel_p, d.xpos[b] - d.xpos[p], qpi)
        mujoco.mju_mulQuat(rel_q, qpi, d.xquat[b])
        out[name] = (rel_p, rel_q)
    return out


def _n_hinge_slide(m) -> int:
    import mujoco
    return sum(1 for j in range(m.njnt) if int(m.jnt_type[j]) in (
        int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)))


def _locked_copy(ship_dir: Path, keep: set, dst: Path,
                 open_at: dict | None = None) -> tuple[list[str], int]:
    """`dst` = the all-joints model's files with every hinge/slide not in ``keep`` locked,
    its `meshes/` a symlink to that model's. Returns (locked joints, model joint count);
    asserts locked == n - len(keep)."""
    import mujoco
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    (dst / "meshes").symlink_to((ship_dir / "meshes").resolve())
    locked_by_file = {}
    for f in MODEL_FILES:
        if (ship_dir / f).exists():
            t, locked = lock_joints_xml((ship_dir / f).read_text(), keep, open_at,
                                        ship_dir / f)
            atomic_write(dst / f, t)
            locked_by_file[f] = locked
    n = _n_hinge_slide(mujoco.MjModel.from_xml_path(str(ship_dir / "model.xml")))
    locked = locked_by_file["model.xml"]
    assert len(locked) == n - len(keep), \
        f"locked {len(locked)} of {n} joints, want {n - len(keep)}"
    return locked, n


def _target_fields(m, name: str, joint_rec: dict | None, info: dict) -> dict:
    """The `convert_info` fields that point the per-asset battery at joint ``name`` of
    compiled model ``m``; ``joint_rec`` (its build row) adds its variant's decisions
    (declared direction, spinner, chain)."""
    import mujoco
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[jid]))
    return {**((joint_rec or {}).get("target_info") or {}),
            "target_joint": name, "target_body": body,
            "target_joint_range": [float(x) for x in m.jnt_range[jid]],
            "target_joint_type": "slide" if int(m.jnt_type[jid]) == int(
                mujoco.mjtJoint.mjJNT_SLIDE) else "hinge",
            "handle_body": (f"{body}_m" if mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, f"{body}_m") >= 0 else body),
            "handle_geom": info.get("handle_geom") if name == "j_target" else None}


def write_view(ship_dir: Path, joint_rec: dict, dst: Path,
               open_at: dict | None = None) -> dict:
    """The all-joints model with every joint but ``joint_rec["joint"]`` locked, in ``dst``,
    and its `convert_info.json` pointing at that joint (fields from the joint's own
    variant: declared direction, spinner, chain). Asserts locked == n - 1."""
    import mujoco
    ship_dir, dst = Path(ship_dir), Path(dst)
    name = joint_rec["joint"]
    locked, n = _locked_copy(ship_dir, {name}, dst, open_at)
    info = json.loads((ship_dir / "convert_info.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(dst / "model.xml"))
    assert m.njnt == 1, f"view of {name} has {m.njnt} joints"
    info.pop("multi_joint_build", None)
    info.update(_target_fields(m, name, joint_rec, info),
                view={"joint": name, "locked": locked, "n_joints": n,
                      "open_at": open_at or {}, "ship_dir": str(ship_dir)})
    atomic_write(dst / "convert_info.json", json.dumps(info, indent=1, default=str))
    return info["view"]


#: `convert_info` fields that only describe a movable target; a rigid release drops
#: them with every `target_*` and :data:`TARGET_KEYS` field
#: (`profiles.articulation_kind` routes to rigid on `target_joint`'s absence)
_TARGET_ONLY = ("handle_body", "handle_geom", "joint_direction_pick", "extra_joints")


def release_model(ship_dir: Path, movable, dst: Path, *, joints: list | None = None,
                  welded: dict | None = None) -> dict:
    """The model a multi-joint object is released as: the all-joints model with every
    hinge/slide in ``movable`` free and every other one welded at rest, in ``dst``.

    ``joints`` = the build's joint rows (`build.json`), for the target's variant fields;
    ``welded`` = {joint: why}, recorded. `convert_info.json` points the per-asset
    battery at `j_target` when it is movable, else at the first movable joint (sorted),
    and carries `release` = {movable, welded, rigid, target, tags}. No movable joint:
    every joint is welded and the model is RIGID (no `target_*`, `kinematics: rigid`,
    tag `joints_failed`), judged by the rigid profile."""
    import mujoco
    ship_dir, dst = Path(ship_dir), Path(dst)
    movable = set(movable)
    locked, n = _locked_copy(ship_dir, movable, dst)
    info = json.loads((ship_dir / "convert_info.json").read_text())
    info.pop("multi_joint_build", None)
    m = mujoco.MjModel.from_xml_path(str(dst / "model.xml"))
    assert _n_hinge_slide(m) == len(movable), "release model kept the wrong joints"
    why = dict(welded or {})
    rel = {"movable": sorted(movable),
           "welded": {j: why.get(j, "no per-joint pass") for j in sorted(locked)},
           "rigid": not movable, "n_joints": n, "target": None,
           "tags": [] if movable else ["joints_failed"]}
    if movable:
        tgt = "j_target" if "j_target" in movable else sorted(movable)[0]
        rec = next((r for r in joints or [] if r.get("joint") == tgt), None)
        info.update(_target_fields(m, tgt, rec, info))
        rel["target"] = tgt
        # each movable joint's leaf role (closure / fitting / unknown), from its own
        # variant: A3 tells a handle falling to rest from a door swinging open by it
        info["joint_roles"] = {r["joint"]: r.get("leaf_role") for r in joints or []
                               if r.get("joint") in movable}
    else:
        for k in [k for k in info if k.startswith("target_") or k in TARGET_KEYS
                  or k in _TARGET_ONLY]:
            info.pop(k)
        info["kinematics"] = "rigid"
    info["release"] = rel
    atomic_write(dst / "convert_info.json", json.dumps(info, indent=1, default=str))
    return rel


def owners(model_xml: Path) -> dict[int, str]:
    """{body id: name of the joint that moves it} (absent = carcass), on the all-joints model."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(model_xml))
    jb = {int(m.jnt_bodyid[j]): mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
          for j in range(m.njnt)}
    out = {}
    for b in range(1, m.nbody):
        x = b
        while x > 0 and x not in jb:
            x = int(m.body_parentid[x])
        if x > 0:
            out[b] = jb[x]
    return out


def blockers(ship_dir: Path, view_dir: Path, joint: str, end: float) -> dict:
    """Which LOCKED leaf blocks ``joint``: sweep it kinematically on its view (contacts
    as simulated, excludes kept) from rest to ``end`` and return
    {other joint: penetration growth mm} for every locked leaf it runs into by at least
    S1_PEN_GROWTH_MM. A leaf nested under ``joint`` moves with it and is not a blocker."""
    import mujoco

    from simsure.core import thresholds as T
    from simsure.verify.mujoco.static.contact import subtree
    own = owners(Path(ship_dir) / "model.xml")
    m = mujoco.MjModel.from_xml_path(str(Path(view_dir) / "model.xml"))
    names = {b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)}
    ms = mujoco.MjModel.from_xml_path(str(Path(ship_dir) / "model.xml"))
    by_name = {mujoco.mj_id2name(ms, mujoco.mjtObj.mjOBJ_BODY, b): j for b, j in own.items()}
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
    leaf = subtree(m, int(m.jnt_bodyid[jid]))
    d = mujoco.MjData(m)

    def pen():
        w: dict = {}
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 in leaf) == (b2 in leaf) or c.dist >= 0:
                continue
            other = by_name.get(names[b2 if b1 in leaf else b1])
            if other and other != joint:
                w[other] = max(w.get(other, 0.0), -float(c.dist) * 1000.0)
        return w
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    p0, peak = pen(), {}
    for q in np.linspace(0.0, end, T.S1_SAMPLES)[1:]:
        d.qpos[m.jnt_qposadr[jid]] = q
        mujoco.mj_forward(m, d)
        for k, v in pen().items():
            peak[k] = max(peak.get(k, 0.0), v)
    return {k: round(v - p0.get(k, 0.0), 1) for k, v in peak.items()
            if v - p0.get(k, 0.0) >= T.S1_PEN_GROWTH_MM}


# --- export gate -------------------------------------------------------------------------
def _static(d: Path) -> dict:
    from simsure.core.thresholds import CAVEAT_ASPECT_ERR
    from simsure.core import profiles
    from simsure.verify.mujoco.profile_run import run_profile
    info = json.loads((d / "convert_info.json").read_text())
    err = float((info.get("axes") or {}).get("aspect_err") or 0.0)
    r = run_profile(d)
    out = {"outcome": "loaded-with-caveat" if err > CAVEAT_ASPECT_ERR else "loaded",
           "profile": r["profile"], "failed_gates": r["failed_gates"],
           "gates": {k: v["status"] for k, v in r["gates"].items()},
           "total_mass_kg": info.get("total_mass_kg"), "g7": profiles.g7_reading(r)}
    if errs := profiles.error_text(r["gates"]):
        out["error_text"] = errs
    return out


def _dynamic(d: Path, arm: str) -> dict:
    from simsure.verify.mujoco import dynamic
    from simsure.core.readings import a3_class
    from simsure.core.arms import probe_kwargs
    info = json.loads((d / "convert_info.json").read_text())
    stratum, domain = a3_class(info.get("category"), None, True,
                                       name=info.get("object_name"))
    dyn = dynamic.run_asset(d, True, stratum=stratum, domain=domain,
                            probe_kw=probe_kwargs(arm),
                            profile=dynamic.profile_record(d, info))
    dyn["articulated"] = True
    dyn["tax_stratum"], dyn["domain"] = stratum, domain
    return dyn


def gate(out: Path) -> dict:
    """Per joint: the static + dynamic battery on its view of the all-joints model. Whole
    object: static gates and an all-joints-free floor settle on the all-joints model.
    Writes `out/gates.json`."""
    from simsure.sim import floor_scene
    out = Path(out)
    b = json.loads((out / "build.json").read_text())
    ship = Path(b["ship_dir"])
    res = {"object_id": b["object_id"], "arm": b["arm"], "joints": {}}
    for r in b["joints"]:
        if not r.get("joint"):
            continue
        t = time.time()
        rec: dict = {"articulation": r["articulation"], "joint": r.get("joint")}
        try:
            g = out / f"view_{r['articulation']}"
            rec["view"] = write_view(ship, r, g)
            rec["static"] = _static(g)
            rec["dynamic"] = _dynamic(g, b["arm"])
        except Exception as e:                                        # noqa: BLE001
            rec.setdefault("static", {"outcome": "failed"})
            rec["dynamic"] = {"error": f"{type(e).__name__}: {e}"}
        rec["seconds"] = round(time.time() - t, 1)
        res["joints"][str(r["articulation"])] = rec
    try:
        res["ship_static"] = _static(ship)
    except Exception as e:                                            # noqa: BLE001
        res["ship_static"] = {"outcome": "failed", "error": f"{type(e).__name__}: {e}"}
    try:
        res["all_free"] = floor_scene.settle_on_floor(ship, pin_joints=False)
    except Exception as e:                                            # noqa: BLE001
        res["all_free"] = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    atomic_write(out / "gates.json", json.dumps(res, indent=1, default=str))
    return res

