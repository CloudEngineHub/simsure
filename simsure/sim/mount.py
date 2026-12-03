"""The mount scene: a mounted object (support wall / ceiling / builtin) welded at a mount
face found from geometry, with a plane collider at that face.

Mounted objects are tested as authored: rotating a wall-mounted object makes its leaves
auto-open (A3) far more often.

The scene is the welded model plus one plane per mount face:

* ``wall``    — the BACK face: opposite the side the target leaf opens toward (the
  leaf's motion at rest, horizontal part), snapped to the nearest horizontal hull face
  within SNAP_DEG; with no horizontal opening motion (a lid, a rigid object), the
  largest hull face with a horizontal normal.
* ``ceiling`` — the top face.
* ``builtin`` — back + bottom.

The face comes from geometry because the VLM's wall/builtin answers are unreliable;
the support only picks WHICH faces. Each plane sits GAP_M (A4's sweep tolerance) behind
the asset's extreme along the face normal and is frictionless; a leaf that swings or slides into it is caught
(A4 reads it: :func:`plane_sweep`, and every drive counts it as an asset pair). The base
is welded to the world (a freejoint, if any, is removed), so base<->plane contact is
filtered by MuJoCo's same-weld rule and only the moving parts meet the plane.

N6 (diagnostic): :class:`WeldLoad` reads a force sensor on the base<->world weld; the
peak over the A3 settle must stay <= WELD_LOAD_K · m · g.

    welded_scene(asset_dir)   # what A3 / A4 / A6 / A6b compile: mount scene if mounted
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from simsure.core import mjproto as MP
from simsure.core import thresholds as T
from simsure.core.mjproto import mujoco   # lazy: loaded only by a MuJoCo code path

# lazy: both import MuJoCo at load today; the Newton gates import this module for its
# pure helpers (`_horizontal_faces`, `opening_direction`) only
restpose = MP._LazyModule("simsure.sim.restpose")
profiles = MP._LazyModule("simsure.core.profiles")

#: which faces each mounted support class is welded at
FACES = {"wall": ("back",), "ceiling": ("top",), "builtin": ("back", "bottom")}
#: a hull face counts as horizontal-normal (a wall face) within this of horizontal
HORIZONTAL_DEG = 10.0
#: the opening-derived back direction snaps to a hull face normal within this
SNAP_DEG = 20.0
#: a joint's opening motion counts as horizontal when its horizontal part is at least
#: this fraction of the motion (a lid lifting straight up gives no back direction)
HORIZONTAL_FRAC = 0.5
#: N6: the weld may carry at most this many times the object's weight. Statically it
#: carries exactly 1.0 m·g; a rigid leaf swinging free under gravity adds at most
#: ~3·m_leaf·g at its pivot (a pendulum released from horizontal), m_leaf <= m, so
#: anything above 4 needs an impulsive contact: a slam into a stop or the wall, or
#: the solver pushing out an overlap. Correct mounted assets peak at 1.00-1.01 m·g.
WELD_LOAD_K = 4.0
#: the plane sits this far behind the asset's extreme: the G2/A4 sweep tolerance, so a
#: drive is blocked by the mount exactly where A4 would flag the leaf entering it. A
#: plane at the face itself holds leaves shut on grazes of 2-4 mm, inside A4's
#: tolerance.
GAP_M = T.SWEEP_PENETRATION_MM / 1000.0
PLANE_PREFIX = "_mount_"
WELD_SITE = "_weld_site"
WELD_SENSOR = "_weld_force"
SWEEP_SAMPLES = 24


def _info(asset_dir) -> dict:
    try:
        return json.loads((Path(asset_dir) / "convert_info.json").read_text())
    except (OSError, ValueError):
        return {}


def is_mounted(info: dict | None) -> bool:
    return profiles.test_support(info) in profiles.MOUNTED_SUPPORTS


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _subtree_geoms(model, root: int) -> list[int]:
    inside = {root}
    for b in range(root + 1, model.nbody):
        if int(model.body_parentid[b]) in inside:
            inside.add(b)
    return [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in inside]


def opening_direction(model, data, info: dict) -> np.ndarray | None:
    """Horizontal unit direction the leaves move when they start to open, or None.

    Per hinge/slide joint (the target first, weighted double): displace it 5 % of its
    range toward the end farther from rest and take the leaf geoms' mean displacement.
    At rest a hinged door's centroid moves straight out of the front, a drawer along
    its slide, so this is the front; a lid's motion is mostly vertical and is skipped.
    """
    q0 = np.array(data.qpos)
    target = info.get("target_joint")
    total = np.zeros(3)
    for j in range(model.njnt):
        if int(model.jnt_type[j]) not in MP.HINGE_SLIDE:
            continue
        lo, hi = (float(x) for x in model.jnt_range[j])
        if hi <= lo:
            continue
        adr = int(model.jnt_qposadr[j])
        far = hi if abs(hi - q0[adr]) >= abs(lo - q0[adr]) else lo
        geoms = _subtree_geoms(model, int(model.jnt_bodyid[j]))
        if not geoms:
            continue
        c0 = np.mean(data.geom_xpos[geoms], axis=0)
        data.qpos[adr] = q0[adr] + 0.05 * (far - q0[adr])
        MP.kinematics(model, data)
        v = np.mean(data.geom_xpos[geoms], axis=0) - c0
        data.qpos[:] = q0
        MP.kinematics(model, data)
        h = np.array([v[0], v[1], 0.0])
        if np.linalg.norm(v) < 1e-9 or np.linalg.norm(h) < HORIZONTAL_FRAC * np.linalg.norm(v):
            continue
        w = 2.0 if MP.id2name(model, MP.OBJ_JOINT, j) == target else 1.0
        total += w * _unit(h)
    return None if np.linalg.norm(total) < 1e-9 else _unit(total)


def _horizontal_faces(pts) -> list[tuple[np.ndarray, float]]:
    """(normal, area) of the hull's faces with a horizontal normal, merged by normal."""
    import trimesh
    hull = trimesh.Trimesh(vertices=pts).convex_hull
    sin_h = np.sin(np.radians(HORIZONTAL_DEG))
    cos_dedup = np.cos(np.radians(restpose.DEDUP_DEG))
    faces: list[list] = []
    for n, a in zip(hull.face_normals, hull.area_faces):
        if abs(n[2]) > sin_h:
            continue
        for f in faces:
            if float(np.dot(f[0], n)) > cos_dedup:
                f[1] += float(a)
                break
        else:
            faces.append([np.asarray(n, float), float(a)])
    return [(f[0], f[1]) for f in faces]


def mount_faces(model, data, info: dict, support: str) -> list[dict]:
    """The planes a mounted object is welded at: ``[{"face", "normal", "offset",
    "how"}]``, ``normal`` pointing out of the object into the mount, ``offset`` the
    asset's extreme along it (world frame)."""
    pts, _ = restpose.collider_cloud(model, data, 0)
    if not len(pts):
        return []
    gap = GAP_M
    out = []
    for face in FACES.get(support, FACES["wall"]):
        if face == "top":
            n, how = np.array([0.0, 0.0, 1.0]), "top"
        elif face == "bottom":
            n, how = np.array([0.0, 0.0, -1.0]), "bottom"
        else:
            front = opening_direction(model, data, info)
            horiz = _horizontal_faces(pts)
            if front is not None:
                n, how = -front, "opposite_opening"
                best = max(horiz, key=lambda f: float(np.dot(f[0], n)), default=None)
                if best is not None and float(np.dot(best[0], n)) > np.cos(np.radians(SNAP_DEG)):
                    n, how = best[0], "opposite_opening_snapped"
            elif horiz:
                n, how = max(horiz, key=lambda f: f[1])[0], "largest_horizontal_face"
            else:
                n, how = np.array([1.0, 0.0, 0.0]), "converter_back_+x"
        n = _unit(n)
        out.append({"face": face, "normal": [round(float(x), 4) for x in n],
                    "offset": float(np.max(pts @ n)) + gap, "how": how,
                    "center": np.mean(pts, axis=0)})
    return out


def build_mount_scene(asset_dir, model_xml: str = "model.xml", support: str | None = None):
    """``(model, data, faces)``: the welded model with a plane per mount face and a
    force sensor on the base weld. ``mj_forward`` already called."""
    asset_dir = Path(asset_dir)
    info = _info(asset_dir)
    support = support or profiles.test_support(info)
    spec = mujoco.MjSpec.from_file(str(asset_dir / model_xml))
    base = spec.body("base") or spec.worldbody.first_body()
    if base is None:
        raise ValueError("no base body")
    for i, g in enumerate(spec.geoms):                 # explicit pairs need names
        if not g.name:
            g.name = f"_g{i}"
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    faces = mount_faces(m0, d0, info, support)
    bid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, base.name)
    gid = {mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_GEOM, g): g for g in range(m0.ngeom)}
    moving = [n for n, g in gid.items()
              if (m0.geom_contype[g] or m0.geom_conaffinity[g])
              and int(m0.geom_bodyid[g]) != 0
              and int(m0.body_weldid[m0.geom_bodyid[g]]) != int(m0.body_weldid[bid])]
    for j in list(base.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)                                  # weld it to the world
    for f in faces:
        n = np.asarray(f["normal"], float)
        c = f.pop("center")
        pos = c + (f["offset"] - float(c @ n)) * n
        # a plane's solid side is its local -z: point +z back at the object
        quat = restpose.mat2quat(restpose.rot_between([0.0, 0.0, 1.0], -n))
        name = PLANE_PREFIX + f["face"]
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[0.0, 0.0, 1.0], pos=pos.tolist(), quat=quat.tolist(),
                                contype=0, conaffinity=0)
        # explicit pairs, one per moving collider: MuJoCo's parent filter drops
        # world<->leaf contacts whenever the leaf's parent is welded to the world
        # (the base is), unless the model disables `filterparent`; a declared pair is
        # always included, whatever the bits and filters. condim 1 = frictionless:
        # the plane is there to stop a leaf going into the mount, not to model rubbing
        # (with friction, a 0.5-2 mm graze can hold a leaf shut under A6b)
        for g in moving:
            spec.add_pair(geomname1=name, geomname2=g, condim=1)
    base.add_site(name=WELD_SITE, pos=[0.0, 0.0, 0.0])
    spec.add_sensor(name=WELD_SENSOR, type=mujoco.mjtSensor.mjSENS_FORCE,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=WELD_SITE)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for f in faces:
        f["offset"] = round(f["offset"], 5)
    return model, data, faces


def welded_scene(asset_dir, model_xml: str = "model.xml"):
    """``(model, data)`` for the welded probes (A3, A4/G2, A6, A6b): the mount scene
    for a mounted object, else the model as written."""
    if is_mounted(_info(asset_dir)):
        m, d, _ = build_mount_scene(asset_dir, model_xml)
        return m, d
    m = mujoco.MjModel.from_xml_path(str(Path(asset_dir) / model_xml))
    return m, mujoco.MjData(m)


def describe(asset_dir, model_xml: str = "model.xml") -> dict | None:
    """The mount record for a mounted object (support, faces, how each was found);
    None when not mounted."""
    info = _info(asset_dir)
    if not is_mounted(info):
        return None
    _, _, faces = build_mount_scene(asset_dir, model_xml)
    return {"support": profiles.test_support(info),
            "support_source": "prior" if info.get(profiles.SUPPORT_KEY) in profiles.SUPPORTS
            else "grounding", "faces": faces}


def _plane_geoms(model) -> list[int]:
    return [g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(PLANE_PREFIX)]


def plane_sweep(model, data) -> dict:
    """A4 reading: sweep every hinge/slide through its declared range (kinematic) and
    report how deep a moving part goes past the mount FACE (the plane sits GAP_M
    behind it). ``hits`` when it reaches the plane, i.e. past the G2 sweep tolerance:
    the declared range drives the leaf into the wall / ceiling / floor it is mounted
    on."""
    planes = set(_plane_geoms(model))
    worst, worst_joint, worst_plane = 0.0, None, None
    q0 = np.array(data.qpos)
    for j in range(model.njnt):
        if int(model.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        lo, hi = model.jnt_range[j]
        if hi <= lo:
            continue
        adr = int(model.jnt_qposadr[j])
        for t in np.linspace(lo, hi, SWEEP_SAMPLES):
            data.qpos[:] = q0
            data.qpos[adr] = t
            mujoco.mj_forward(model, data)
            for c in range(data.ncon):
                con = data.contact[c]
                p = con.geom1 if con.geom1 in planes else con.geom2 if con.geom2 in planes else None
                if p is None or -con.dist <= worst:
                    continue
                worst = -float(con.dist)
                worst_joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                worst_plane = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, p)
    data.qpos[:] = q0
    mujoco.mj_forward(model, data)
    mm = worst * 1000.0
    return {"max_pen_mm": round(mm + GAP_M * 1000.0, 2) if mm > 0 else 0.0,
            "past_plane_mm": round(mm, 2), "joint": worst_joint, "plane": worst_plane,
            "hits": bool(mm > 0.1), "tol_mm": GAP_M * 1000.0}


class WeldLoad:
    """N6: an ``on_step`` hook for a rollout in the mount scene that tracks the peak
    force on the base<->world weld; :meth:`reading` normalises it by m·g."""

    def __init__(self, model):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, WELD_SENSOR)
        self.adr = int(model.sensor_adr[sid]) if sid >= 0 else None
        self.mg = float(np.sum(model.body_mass[1:])) * float(np.linalg.norm(model.opt.gravity))
        self.peak = 0.0
        self.end = 0.0

    def __call__(self, i, data):
        if self.adr is not None:
            self.end = float(np.linalg.norm(data.sensordata[self.adr:self.adr + 3]))
            self.peak = max(self.peak, self.end)

    def reading(self) -> dict:
        if self.adr is None or self.mg <= 0:
            return {"n/a": "no mount weld sensor (not a mount scene)"}
        r = self.peak / self.mg
        return {"gate": "N6", "diagnostic": True, "peak_load_mg": round(r, 3),
                "end_load_mg": round(self.end / self.mg, 3), "k": WELD_LOAD_K,
                "passed": bool(r <= WELD_LOAD_K)}
