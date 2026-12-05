"""An authored MuJoCo MJCF -> the asset-dir layout the gates read, physics untouched.

The `generic_urdf` source rebuilds colliders and masses with the refinement steps. This
module does not. It renames
and re-files, so every gate runs on exactly the colliders, masses, inertias, friction,
contact parameters and joint dynamics the author wrote. What it changes, and why:

* **Names the gates key on.** Root body -> ``base``; the target joint -> ``j_target``
  (the hinge/slide whose subtree is heaviest, non-spinners first: the converter's
  `pick_target` needs part semantics we do not have); other hinge/slides -> ``j_<k>``.
  Visual geoms (contype = conaffinity = 0) -> ``<body>_v<k>_vis``, with a body-frame OBJ
  of each at ``meshes/<name>.obj`` for G4's cavity test; colliders -> ``<body>_c<k>``.
  Group 2 = visual, group 3 = collider (G3 reads a group-2 mesh collider as a visual),
  only when the author left `inertiagrouprange` at its default, because groups move
  mass otherwise. Bodies keep their names (wheel detection reads them), except a
  ``robot*`` name (`records` would role it as a robot).
* **Default classes flattened** into explicit attributes (`lock_joints_xml` walks
  every `<joint>` tag and cannot tell a default from a joint).
* **Ranges** one-sided below rest (``[lo, 0]``) are flipped to ``[0, -lo]`` with the
  axis negated: the same motion, in the gates' `+q opens` convention. An unlimited
  hinge is a spinner (no open state): limited to ``[0, pi]`` and marked
  ``leaf_spinner``, exactly as the converter's `joint_range` treats a continuous joint.
* **Removed, each recorded in ``canon_notes``:** the root freejoint (the scenes add
  their own), keyframes, actuators, sensors, tendons, equality constraints (an actuator
  or a weld holding a door shut is not the object), `gravcomp`, and worldbody geoms (a
  floor of the author's would sit inside ours).
* **Options:** `filterparent` disabled, as in every converter build (parent-child
  contact is live: a jammed hinge must show). Gravity, wind, medium density/viscosity
  and the enable flags go back to MuJoCo defaults; the solver, integrator, cone and
  timestep are kept.

Refused (a `CanonError`, recorded as a load failure): no single root body, a ball or
free joint below the root, a model that does not compile.

**Invariant, asserted:** the canonical model compiles to the same body masses, joint
damping/frictionloss/stiffness and geom friction as the authored one (rel 1e-5), or
canonicalisation fails loudly.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import mujoco
import numpy as np

#: hinge/slide -> the joint types the gates drive; anything else below the root refuses
DRIVEN = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
#: `MjSpec.to_xml` writes floats with ~6 significant digits, so an authored mass of
#: 5.22055904 kg comes back 5.22056 (rel 2e-7). A much tighter tolerance refuses models
#: on that rounding alone; 1e-5 is 1,000x below any gate's mass/friction resolution.
RTOL = 1e-5
SPINNER_RANGE = (0.0, np.pi)


class CanonError(RuntimeError):
    """The model cannot be put in the gates' layout. ``kind`` = the closest failure
    reason (`does_not_load`, `bad_tree`)."""

    def __init__(self, kind: str, msg: str):
        super().__init__(msg)
        self.kind = kind


def _safe(name: str, fallback: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]", "_", name or "") or fallback
    return f"part_{s}" if s.lower().startswith("robot") else s


def _class_names(mjcf: Path) -> set[str]:
    """Every named `<default class=...>` in the file, used or not (an unused nested
    class is referenced by no element, so `_flatten_defaults` would never see it)."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(str(mjcf)).getroot()
    except (ET.ParseError, OSError):
        return set()
    return {d.get("class") for d in root.iter("default") if d.get("class")}


def _flatten_defaults(spec, extra: set[str] = frozenset()) -> list[str]:
    """Every element's class -> main, every childclass cleared, the classes (and the
    ``extra`` names, e.g. unused ones) deleted. Each element already holds its resolved
    values, so `to_xml` then writes them."""
    main, names = spec.default, set(extra)
    for coll in (spec.geoms, spec.joints, spec.sites, spec.meshes, spec.materials,
                 spec.cameras, spec.lights, spec.pairs):
        for el in coll:
            if hasattr(el, "classname"):
                names.add(el.classname.name)
                el.classname = main
    for b in spec.bodies[1:]:
        if b.childclass:
            names.add(b.childclass)
        b.childclass = ""
    gone = sorted(names - {"main"})
    for n in gone:
        d = spec.find_default(n)
        if d is not None:
            spec.delete(d)
    return gone


def _inline_main_default(xml: str) -> str:
    """Write the main default class's attributes onto every element that relies on them,
    then drop `<default>`. Flattening the named classes leaves main's: `to_xml` omits an
    attribute equal to main's value, so a missing attribute is main's value. A `<joint>`
    left inside `<default>` would be counted as a joint by `multijoint.lock_joints_xml`,
    which then fails "locked N+1 of N"."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    dflt = root.find("default")
    if dflt is None:
        return xml
    if dflt.find("default") is not None:
        raise RuntimeError("named default classes survived flattening")
    inside = set(dflt.iter())
    for proto in list(dflt):
        for el in root.iter(proto.tag):
            if el in inside:
                continue
            for k, v in proto.attrib.items():
                if k not in el.attrib:
                    el.attrib[k] = v
                    continue
                # `to_xml` also drops a vector's TRAILING components equal to the class
                # default (friction="0.7 0.05" for 0.7 0.05 0.0005); MuJoCo fills those
                # from the class, which is about to be removed, so pad them from it
                mine, dflt_v = el.attrib[k].split(), v.split()
                if 0 < len(mine) < len(dflt_v) and k not in ("name", "class", "type"):
                    el.attrib[k] = " ".join(mine + dflt_v[len(mine):])
    root.remove(dflt)
    ET.indent(root, "  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def _resolve(model_xml: Path, sub: str, file: str) -> Path:
    p = Path(file)
    return p if p.is_absolute() else (model_xml.parent / (sub or "") / p)


def _physics(m) -> dict:
    """What canonicalisation must not change, keyed by NAME-independent order."""
    return {"body_mass": np.asarray(m.body_mass, float).copy(),
            "dof_damping": np.asarray(m.dof_damping, float).copy(),
            "dof_frictionloss": np.asarray(m.dof_frictionloss, float).copy(),
            "jnt_stiffness": np.asarray(m.jnt_stiffness, float).copy(),
            "geom_friction": np.asarray(m.geom_friction, float).copy(),
            "geom_contype": np.asarray(m.geom_contype).copy()}


def _subtree_mass(m, b: int) -> float:
    return float(m.body_subtreemass[b])


def _body_frame_mesh(m, g: int):
    """Geom ``g`` of compiled ``m`` as a trimesh in its BODY's frame."""
    import trimesh
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    R, p = R.reshape(3, 3), np.asarray(m.geom_pos[g], float)
    t, size = int(m.geom_type[g]), np.asarray(m.geom_size[g], float)
    T = mujoco.mjtGeom
    if t == T.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        mesh = trimesh.Trimesh(np.asarray(m.mesh_vert[va:va + vn], float),
                               np.asarray(m.mesh_face[fa:fa + fn], int), process=False)
    elif t == T.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size)
    elif t == T.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    elif t == T.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=32)
    elif t == T.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=[16, 16])
    elif t == T.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        mesh.apply_scale(size)
    else:
        return None
    v = np.asarray(mesh.vertices) @ R.T + p
    return trimesh.Trimesh(v, np.asarray(mesh.faces), process=False)


#: convert_info fields the size checks read, carried from ``info_from``
SIZE_INFO_KEYS = ("vlm_size", "declared_dimension_cm")


def canonicalise(mjcf: str | Path, out: str | Path, oid: str, *,
                 prior_dir: str | Path | None = None, info_from: str | Path | None = None,
                 meta: dict | None = None) -> dict:
    """Write the canonical model to ``out`` (`model.xml`, `meshes/`, `convert_info.json`,
    maybe `model_noexclude.xml`, `canon.json`). Returns `canon.json`'s dict.

    ``prior_dir`` = the dir holding the object's `object_prior.json` (profile:
    standing/mounted/loose); ``info_from`` = a `convert_info.json` to take the same
    prior fields from (a released model); with both, a prior in ``prior_dir`` wins.
    ``meta`` = object_name/category.
    """
    mjcf, out = Path(mjcf).resolve(), Path(out)
    notes: list[str] = []
    try:
        spec = mujoco.MjSpec.from_file(str(mjcf))
        m0 = spec.compile()
    except Exception as e:                                            # noqa: BLE001
        raise CanonError("does_not_load", f"authored model does not compile: {e}") from e

    # --- structure -------------------------------------------------------------------
    roots = [b for b in spec.worldbody.bodies]
    if len(roots) != 1:
        raise CanonError("bad_tree", f"{len(roots)} top-level bodies, want exactly one")
    root = roots[0]
    for j in list(root.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)
            notes.append("removed the root freejoint (the test scenes add their own)")
        else:
            raise CanonError("bad_tree", f"root body has a {j.type} joint {j.name!r}")
    for g in list(spec.worldbody.geoms):
        spec.delete(g)
        notes.append(f"removed worldbody geom {g.name or '(unnamed)'} (world-static)")
    for b in spec.bodies[1:]:
        for j in b.joints:
            if int(j.type) not in DRIVEN:
                raise CanonError("bad_tree", f"{j.type} joint {j.name!r} below the root")
    for coll, what in ((spec.keys, "keyframe"), (spec.actuators, "actuator"),
                       (spec.sensors, "sensor"), (spec.tendons, "tendon"),
                       (spec.equalities, "equality constraint")):
        els = list(coll)
        for el in els:
            spec.delete(el)
        if els:
            notes.append(f"removed {len(els)} {what}(s)")
    for b in spec.bodies[1:]:
        if float(b.gravcomp or 0.0):
            notes.append(f"removed gravcomp={b.gravcomp} on body {b.name!r}")
            b.gravcomp = 0.0
    gone = _flatten_defaults(spec, _class_names(mjcf))
    if gone:
        notes.append(f"flattened default classes {gone}")

    # --- options ---------------------------------------------------------------------
    o, ref = spec.option, mujoco.MjSpec().option
    for k in ("gravity", "wind", "magnetic", "density", "viscosity"):
        if not np.allclose(np.asarray(getattr(o, k), float), np.asarray(getattr(ref, k), float)):
            notes.append(f"option {k} {np.asarray(getattr(o, k)).tolist()} reset to default")
            setattr(o, k, getattr(ref, k))
    if int(o.enableflags):
        notes.append(f"option enableflags {int(o.enableflags)} cleared")
        o.enableflags = 0
    dis = int(o.disableflags) & ~int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    if dis:
        notes.append(f"option disableflags {dis} cleared (gravity, contact, limits ... on)")
    o.disableflags = int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)

    # --- the reference compile: everything the author meant, minus what we removed ---
    try:
        mref = spec.compile()
    except Exception as e:                                            # noqa: BLE001
        raise CanonError("does_not_load", f"does not compile after removals: {e}") from e

    # --- names -----------------------------------------------------------------------
    name_map = {"bodies": {}, "joints": {}, "geoms": {}}
    bodies = list(spec.bodies[1:])
    taken = {"base"}
    for i, b in enumerate(bodies):
        old = b.name or f"body{i + 1}"
        new = "base" if b is root else _safe(old, f"body{i + 1}")
        if b is not root and new in taken:
            new = f"{new}_{i + 1}"
        taken.add(new)
        name_map["bodies"][old] = new
        b.name = new

    driven = []
    for k in range(mref.njnt):
        b = int(mref.jnt_bodyid[k])
        driven.append({"k": k, "spinner": not bool(mref.jnt_limited[k])
                       and int(mref.jnt_type[k]) == int(mujoco.mjtJoint.mjJNT_HINGE),
                       "mass": _subtree_mass(mref, b)})
    target = None
    if driven:
        target = sorted(driven, key=lambda r: (r["spinner"], -r["mass"], r["k"]))[0]["k"]
    rows = []
    sj = list(spec.joints)
    assert len(sj) == mref.njnt, "spec joints and compiled joints disagree"
    n_other = 0
    olds = [j.name or f"joint{k}" for k, j in enumerate(sj)]
    # two passes: a model already named j_target / j_1 (our own exports) whose target
    # canon picks differently would otherwise hit "repeated name 'j_1'" mid-rename
    for k, j in enumerate(sj):
        j.name = f"__canon_tmp_{k}"
    for k, j in enumerate(sj):
        old = olds[k]
        if k == target:
            new = "j_target"
        else:
            n_other += 1
            new = f"j_{n_other}"
        name_map["joints"][old] = new
        j.name = new
        lim = bool(mref.jnt_limited[k])
        lo, hi = (float(x) for x in mref.jnt_range[k])
        is_hinge = int(mref.jnt_type[k]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        spinner = (not lim) and is_hinge
        flipped = False
        # spec values are in the author's angle unit (MJCF default: degrees); the
        # compiled `mref` is always radians
        unit = 180.0 / np.pi if (is_hinge and spec.compiler.degree) else 1.0
        if spinner:
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            j.range = [SPINNER_RANGE[0] * unit, SPINNER_RANGE[1] * unit]
            lo, hi = SPINNER_RANGE
            notes.append(f"{old}: unlimited hinge = spinner, limited to [0, pi] for the "
                         f"gates' bookkeeping (no open test)")
        elif not lim:
            notes.append(f"{old}: unlimited slide kept unlimited; the drives read [0,0]")
        elif hi <= 1e-12 and lo < 0:
            j.axis = [-float(x) for x in j.axis]
            j.range = [0.0, -lo * unit]
            lo, hi = 0.0, -lo
            flipped = True
            notes.append(f"{old}: range [{-hi:.4g}, 0] flipped to [0, {hi:.4g}], axis negated")
        elif lo < 0 < hi:
            notes.append(f"{old}: two-sided range [{lo:.4g}, {hi:.4g}]: the drives try both "
                         f"ways; G4 reads {lo:.4g} as closed")
        if abs(float(mref.qpos0[mref.jnt_qposadr[k]])) > 1e-12:
            notes.append(f"{old}: ref/qpos0 = {float(mref.qpos0[mref.jnt_qposadr[k]]):.4g}, "
                         f"rest is read there")
        rows.append({"articulation": k, "joint": new, "source_name": old, "built": True,
                     "n_dof": 1, "range": [lo, hi], "flipped": flipped,
                     "type": "hinge" if is_hinge else "slide",
                     "leaf_spinner": spinner, "continuous": spinner,
                     "body": bodies[int(mref.jnt_bodyid[k]) - 1].name,
                     "problems": [], "matched_by": "joint",
                     "target_info": {"leaf_spinner": spinner,
                                     **({"range_role": "spinner_unbounded"} if spinner else {})}})

    default_igr = list(spec.compiler.inertiagrouprange) == [0, 5]
    if not default_igr:
        notes.append(f"inertiagrouprange {list(spec.compiler.inertiagrouprange)} is not the "
                     f"default: geom groups kept as authored")
    vis_geoms = []
    for i, b in enumerate(bodies):
        nv = nc = 0
        for g in b.geoms:
            old = g.name
            if not (int(g.contype) or int(g.conaffinity)):
                g.name = f"{b.name}_v{nv}_vis"
                nv += 1
                if default_igr:
                    g.group = 2
                vis_geoms.append(g.name)
            else:
                g.name = f"{b.name}_c{nc}"
                nc += 1
                if default_igr:
                    g.group = 3
            if old:
                name_map["geoms"][old] = g.name

    # excludes and explicit pairs address bodies/geoms by name
    for ex in spec.excludes:
        ex.bodyname1 = name_map["bodies"].get(ex.bodyname1, ex.bodyname1)
        ex.bodyname2 = name_map["bodies"].get(ex.bodyname2, ex.bodyname2)
    for pr in spec.pairs:
        pr.geomname1 = name_map["geoms"].get(pr.geomname1, pr.geomname1)
        pr.geomname2 = name_map["geoms"].get(pr.geomname2, pr.geomname2)
    # skins and flexes name their bodies too (a skinned hose: "unknown body in flex")
    bmap = name_map["bodies"]
    for sk in spec.skins:
        sk.bodyname = [bmap.get(n, n) for n in sk.bodyname]
    for fx in spec.flexes:
        fx.vertbody = [bmap.get(n, n) for n in fx.vertbody]
        fx.nodebody = [bmap.get(n, n) for n in fx.nodebody]

    # --- files -----------------------------------------------------------------------
    if out.exists():
        shutil.rmtree(out)
    (out / "meshes").mkdir(parents=True)
    mdir, tdir = spec.compiler.meshdir, spec.compiler.texturedir
    for i, me in enumerate(spec.meshes):
        if not me.file:
            continue
        src = _resolve(mjcf, mdir, me.file)
        name = f"asset_{i}_{_safe(Path(me.file).stem, 'mesh')}{Path(me.file).suffix}"
        shutil.copy2(src, out / "meshes" / name)
        me.file = str((out / "meshes" / name).resolve())
    for i, tx in enumerate(spec.textures):
        if getattr(tx, "file", ""):
            # an unset texturedir means the model's dir, not meshdir (MuJoCo 3.5: a model
            # with meshdir="meshes" and texture file="meshes/x.png" loads in MuJoCo)
            src = _resolve(mjcf, tdir, tx.file)
            name = f"tex_{i}_{Path(tx.file).name}"
            shutil.copy2(src, out / "meshes" / name)
            tx.file = str((out / "meshes" / name).resolve())
    spec.compiler.meshdir = "meshes"
    spec.compiler.texturedir = "meshes"
    spec.modelname = f"agentic_{oid}"

    # `to_xml` compiles, resolving files against the AUTHOR's dir whatever `modelfiledir`
    # says, so the copies are written absolute and made relative in the text
    xml = _inline_main_default(
        spec.to_xml().replace(f'file="{(out / "meshes").resolve()}/', 'file="'))
    (out / "model.xml").write_text(xml)
    try:
        m1 = mujoco.MjModel.from_xml_path(str(out / "model.xml"))
    except Exception as e:                                            # noqa: BLE001
        raise CanonError("does_not_load", f"canonical model does not compile: {e}") from e
    a, b_ = _physics(mref), _physics(m1)
    for k in a:
        if a[k].shape != b_[k].shape or not np.allclose(a[k], b_[k], rtol=RTOL, atol=1e-15):
            # flips negate the axis, never these; a mismatch is OUR bug, never the asset's
            raise RuntimeError(f"canonicalisation changed {k}: {a[k]} -> {b_[k]}")

    for g in vis_geoms:
        gid = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_GEOM, g)
        mesh = _body_frame_mesh(m1, gid)
        if mesh is not None:
            mesh.export(out / "meshes" / f"{g}.obj")

    if len(list(spec.excludes)):
        s2 = mujoco.MjSpec.from_file(str(out / "model.xml"))
        for ex in list(s2.excludes):
            s2.delete(ex)
        (out / "model_noexclude.xml").write_text(s2.to_xml())
        mujoco.MjModel.from_xml_path(str(out / "model_noexclude.xml"))

    # --- convert_info -----------------------------------------------------------------
    from simsure.priors import reader as OP
    prior_keys = list(OP.convert_info_fields(None))
    if info_from:
        src_info = json.loads(Path(info_from).read_text())
        prior = {k: src_info.get(k) for k in prior_keys if k in src_info}
    else:
        prior = OP.convert_info_fields(None)
    if prior_dir and OP.load(prior_dir) is not None:
        # the prior files win; a dir with none leaves the fields above
        prior.update(OP.info_fields_for(prior_dir))
    # M1/M5 read the size prior: `object_prior.json` beside the model, else
    # `vlm_size.prior_h_m` (+ the source's declared box) in convert_info
    if info_from:
        prior.update({k: src_info[k] for k in SIZE_INFO_KEYS if k in src_info})
    op = Path(prior_dir) / "object_prior.json" if prior_dir else None
    if op is not None and op.is_file():
        shutil.copyfile(op, out / "object_prior.json")
    meta = dict(meta or {})
    d = mujoco.MjData(m1)
    mujoco.mj_forward(m1, d)
    pts = []
    for g in range(m1.ngeom):
        R = d.geom_xmat[g].reshape(3, 3)
        c, h = m1.geom_aabb[g, :3], m1.geom_aabb[g, 3:]
        for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
            pts.append(d.geom_xpos[g] + R @ (c + s * h))
    pts = np.asarray(pts) if pts else np.zeros((1, 3))
    ext = (pts.max(0) - pts.min(0)).tolist()
    info = {"name": oid, "object_id": oid, "source": "agentic_mjcf",
            "object_name": meta.get("object_name") or oid, "category": meta.get("category"),
            "carcass_body": "base", "n_articulations": len(rows),
            "kinematics": "articulated" if rows else "rigid",
            "total_mass_kg": float(m1.body_mass[1:].sum()),
            "masses_kg": {mujoco.mj_id2name(m1, mujoco.mjtObj.mjOBJ_BODY, i):
                          float(m1.body_mass[i]) for i in range(1, m1.nbody)},
            "object_extent_m": ext, "height_m": ext[2], "repairs": [],
            "canon_notes": notes, **prior}
    if rows:
        t = next(r for r in rows if r["joint"] == "j_target")
        info.update({"target_joint": "j_target", "target_body": t["body"],
                     "target_joint_type": t["type"], "target_joint_range": t["range"],
                     "handle_body": t["body"], "handle_geom": None,
                     **t["target_info"]})
        if len(rows) > 1:
            info["extra_joints"] = [r["joint"] for r in rows if r["joint"] != "j_target"]
    (out / "convert_info.json").write_text(json.dumps(info, indent=1, default=str))
    rec = {"object_id": oid, "source_mjcf": str(mjcf), "ship_dir": str(out),
           "name_map": name_map, "joints": rows, "canon_notes": notes,
           "n_articulations": len(rows), "consistent": True, "selected": "j_target"
           if rows else None, "invariant": "body_mass, dof damping/frictionloss, "
           "jnt_stiffness, geom friction/contype equal to the authored compile"}
    (out / "canon.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec
