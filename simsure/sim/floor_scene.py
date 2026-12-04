"""The free-base floor scene: the one place an asset gets a freejoint and a ground.

Our converters WELD the carcass to the world. That is a property of the *harness*, not
of the object (a cupboard is free-standing furniture), and it is what makes every
whole-body gate blind: G1 settle, G6 stability margin, the rest-pose search and A8
free-base articulation all ask what happens to an asset *standing on the floor*, and
all need the same scene. It is built once here so the gates cannot drift apart.

The scene is: the base body given a 6-DOF freejoint, a ground plane at z=0, and the
whole asset lifted so its lowest collider's BOTTOM starts ``lift`` above the floor
(lifting by geom *centre* would leave a tall geom's lower face embedded and MuJoCo
would eject it on step 1: a false "unstable" reading).

The floor also carries an explicit **friction** (:data:`FLOOR_FRICTION`) and can be
**tilted** (:func:`tilt_gravity`) and have the asset's joints **pinned**
(:func:`pin_articulation`). G1 settles pinned: it asks whether the body rests; leaf
drift under gravity is A3, with joints free.

Bounds come from mesh **vertices** for mesh geoms and ``geom_aabb`` for primitives
(exact for those). The AABB of a rotated mesh can read tens of mm low (52 mm on a chest
sitting flat), more than ``thresholds.TUNNEL_M`` (20 mm), which would mark resting
assets as tunnelled. The vertex scan costs a few ms.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np

from simsure.core.mjproto import mujoco   # lazy: loaded only by a MuJoCo code path

from simsure.core import thresholds as T

#: names we add to the scene: reserved, and looked up by name rather than by index so
#: a converter that already emits its own joints cannot shift them out from under us.
FLOOR_GEOM = "_floor"
FREE_JOINT = "_freebase"

#: The floor's own friction, written explicitly instead of inherited from MuJoCo's
#: default. MuJoCo mixes contact friction as the elementwise max of the two geoms, so a
#: floor at mu = 1.0 (the default) would override every material except rubber, and an
#: incline test would report ``atan(1.0) = 45 deg`` for almost every asset: a
#: measurement of the floor.
#:
#: 0.4 is the lowest mu in the material table (`core.materials.MATERIALS`, glass; the
#: range is 0.4 to 1.2). It is at or below every material we can assign, so ``max()``
#: returns the asset's mu and the floor stops deciding. It is not a claim about what the
#: ground is made of. The torsional and rolling terms are picked the same way. This is
#: what makes per-material friction visible at all.
#:
#: Priority stays off the floor. The asset's geoms may carry ``priority`` so their mu
#: wins outright; priority here would pin every contact at the floor's value instead.
FLOOR_FRICTION = (0.4, 0.005, 0.0001)

GRAVITY = T.GRAVITY

LIFT_M = 0.05          # m of clear air under the lowest collider at t=0
SETTLE_SECONDS = 3.0   # s: long enough to fall the lift and come to rest

#: speed below which the asset counts as no longer moving. Used only to MEASURE when a
#: settle converged. `step_until_rest` still runs the full window, because exiting
#: early would change the verdicts.
REST_SPEED = T.REST_SPEED

# a settled asset must not have tipped, skated or sunk. Shared by every free-base gate
# so "rests" means one thing across G1/G6/A8.
TILT_FAIL_DEG = T.TILT_FAIL_DEG
SLIDE_FAIL_M = T.SLIDE_FAIL_M
SINK_FAIL_MM = T.SINK_FAIL_MM

_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                    dtype=float)


def _base_body(spec):
    """The carcass. Prefer the body actually named ``base`` (every converter emits one)
    and fall back to the first body."""
    return spec.body("base") or spec.worldbody.first_body()


def lowest_collider_z(model, data) -> float | None:
    """World z of the lowest point of the asset's colliders, or ``None`` if it has
    none. Geoms flagged for contact in EITHER direction count: a geom with
    ``contype=0 conaffinity=1`` still blocks something, and one flagged only by
    ``conaffinity`` is exactly the PhysXVerse visual-as-collider case.

    Mesh geoms are measured from their vertices: the AABB corners of a rotated hull
    can read tens of mm low, more than ``TUNNEL_M``."""
    zbot = []
    for g in range(model.ngeom):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "") == FLOOR_GEOM:
            continue
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        gx, gm = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
        # Mesh geoms use their vertices, not the AABB corners. The AABB of a rotated
        # hull dips well below the geometry (52 mm on a chest sitting flat with zero
        # penetration, against a 20 mm `TUNNEL_M`), which would read as tunnelling and
        # also inflate the drop height, since `build_floor_scene` lifts by
        # `-zbot + lift`. Matches `support_points`. Primitives keep the AABB, which is
        # exact for them.
        pts = _geom_points(model, g)
        if pts is None:
            c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
            pts = c + _CORNERS * h
        zbot.append(float((gx + pts @ gm.T)[:, 2].min()))
    return min(zbot) if zbot else None


def _geom_points(model, g: int):
    """Local-frame points that bound geom `g` from below, or `None` for a primitive.

    Mesh vertices for a mesh; `None` means "no better answer than the AABB", which is
    exact for a box/sphere/capsule and is what the caller falls back to.
    """
    if int(model.geom_type[g]) != mujoco.mjtGeom.mjGEOM_MESH:
        return None
    mid = int(model.geom_dataid[g])
    if mid < 0:
        return None
    adr = int(model.mesh_vertadr[mid])
    n = int(model.mesh_vertnum[mid])
    if n <= 0:
        return None
    return np.asarray(model.mesh_vert[adr:adr + n], float)


#: ``pose`` value meaning "the asset's own test pose" (see :func:`scene_rotation`)
TEST_POSE = "test"


def scene_rotation(asset_dir, model_xml: str = "model.xml", pose=TEST_POSE):
    """The rotation the floor scene drops the asset in, or None for as authored.

    ``pose``: None = as authored; a 3x3 = that rotation; ``"test"`` = the test pose:
    a ``loose`` object in its most stable pose (:func:`restpose.test_pose`), anything
    else as authored.
    """
    if pose is None:
        return None
    if not isinstance(pose, str):
        return np.asarray(pose, dtype=float).reshape(3, 3)
    if not is_loose(asset_dir):
        return None
    from simsure.sim import restpose
    return restpose.test_pose(asset_dir, model_xml).get("R")


def is_loose(asset_dir) -> bool:
    """Support class ``loose`` (prior, else ``unposed`` grounding;
    :func:`simsure.core.profiles.test_support`), read from ``convert_info.json``."""
    from simsure.core.profiles import test_support
    try:
        info = json.loads((Path(asset_dir) / "convert_info.json").read_text())
    except (OSError, ValueError):
        info = {}
    return test_support(info) == "loose"


def build_floor_scene(asset_dir, model_xml: str = "model.xml", lift: float = LIFT_M,
                      friction=FLOOR_FRICTION, pin_joints: bool = False,
                      pose=TEST_POSE):
    """Compile ``asset_dir/model_xml`` as a free body hovering ``lift`` above a floor,
    in the pose :func:`scene_rotation` picks (a ``loose`` object in its most stable
    pose; everything else as authored).

    Returns ``(model, data)`` with ``mj_forward`` already called, so the caller can
    read the starting pose. Raises ``ValueError`` if the asset has no base body.

    An asset that ALREADY carries a freejoint on its base (the rigid path emits one)
    is left alone rather than given a second.

    ``friction`` is the floor geom's own (:data:`FLOOR_FRICTION`): written, never
    defaulted, because MuJoCo max-mixes it against the asset's.

    ``pin_joints`` holds every non-free DOF at its authored value with a very large
    ``dof_frictionloss``, so what the scene measures is the CARCASS as a rigid shape.
    G6b needs it: an articulated asset on a slope swings its door open under tilted
    gravity, the CoM moves downhill and the asset tips at an angle that describes the
    door, not the footprint. The unpinned run is a different reading and stays separate.

    .. warning::

       Adding the freejoint removes every carcass<->leaf contact unless the model
       disables MuJoCo's parent-child contact filter (``<flag filterparent>``, on by
       default). The filter skips a pair whose welds are parent and child, but only
       when neither weld is the world. A welded carcass has ``body_weldid == 0``, so
       the welded probe sees the contacts; with a freejoint the guard is true and the
       leaf can no longer touch the body it hangs off.

       Every free-base gate is affected (A8, G1, G6, G6b, I2), always in the
       flattering direction: a leaf jammed in a filled cavity is scored as free.

       Filtering is right on a genuine link-and-parent pair, which overlaps at the
       pivot by construction. But here `base` holds every non-target part, so `base`
       <-> leaf is "the rest of the object against the moving assembly", the pair the
       gate exists to measure. MuJoCo cannot tell the two apart, so the model says it.

       The fix lives in the model, not here: the converter
       (`simsure.refine.convert.mjcf_edit.FILTERPARENT`) writes
       ``<option><flag filterparent="disable"/>`` on every asset, so the flag travels
       with the file and every gate that compiles it sees the same contacts. An
       explicit ``<contact><pair>`` would need `n_carcass x n_leaf` pairs, thousands
       on a decomposed cabinet. An asset not written by that converter (a
       hand-written MJCF) still loses these contacts in this scene.
    """
    R = scene_rotation(asset_dir, model_xml, pose)
    src = model_xml
    if R is not None:
        # test on a COPY: the rotation lives in a scratch file next to the meshes for
        # the length of one compile, and is never written into the asset
        from simsure.sim import restpose
        src = f"_pose_{os.getpid()}_{uuid.uuid4().hex[:8]}_{model_xml}"
        a = restpose.apply_rotation(asset_dir, R, model_xml, src, relevel=False)
        if not a.get("ok"):
            raise ValueError(f"test pose: {a.get('reason')}")
    try:
        spec = mujoco.MjSpec.from_file(str(Path(asset_dir) / src))
        base = _base_body(spec)
        if base is None:
            raise ValueError("no base body")
        free = next((j for j in base.joints if j.type == mujoco.mjtJoint.mjJNT_FREE), None)
        if free is None:
            free = base.add_freejoint(name=FREE_JOINT)
        spec.worldbody.add_geom(name=FLOOR_GEOM, type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[0.0, 0.0, 1.0], pos=[0.0, 0.0, 0.0],
                                friction=list(friction))
        model = spec.compile()
    finally:
        if src != model_xml:
            (Path(asset_dir) / src).unlink(missing_ok=True)
    if pin_joints:
        pin_articulation(model)
    data = mujoco.MjData(model)
    qadr = free_joint_qadr(model, free.name)

    # upright FIRST, then measure: an asset authored with a tilted base would otherwise
    # be measured in one orientation and dropped in another.
    data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    zbot = lowest_collider_z(model, data)
    # TRANSLATE, don't assign: a freejoint's qpos starts at the body's authored
    # position, so writing an absolute z would let a nonzero authored base z leak
    # straight into the drop height. x/y are left where the asset was authored.
    # No collider at all: the asset cannot rest on anything. Lift by the nominal gap so
    # the caller still gets a usable scene, and let its gates report the emptiness.
    data.qpos[qadr + 2] += (-zbot + lift) if zbot is not None else lift
    mujoco.mj_forward(model, data)
    return model, data


#: one compiled floor scene per (asset file, mtime, args): the A8b k-sweep asks for the
#: SAME scene once per rung (7 rungs x every joint), and each compile of a decomposed
#: asset is ~3 s.
_SCENE_MEMO: dict = {}


def build_floor_scene_reused(asset_dir, model_xml: str = "model.xml", **kw):
    """:func:`build_floor_scene`, compiled once and handed out as an independent copy:
    a deep-copied ``MjModel`` (a caller may edit model fields, e.g. a pull's gains)
    and a fresh ``MjData`` holding the built scene's state (`mj_copyData`). Identical
    to a fresh build. Keeps only the most recent scene."""
    p = Path(asset_dir) / model_xml
    key = (str(p.resolve()), p.stat().st_mtime_ns, repr(sorted(kw.items())))
    hit = _SCENE_MEMO.get(key)
    if hit is None:
        _SCENE_MEMO.clear()
        hit = _SCENE_MEMO[key] = build_floor_scene(asset_dir, model_xml, **kw)
    import copy
    m0, d0 = hit
    m = copy.deepcopy(m0)
    d = mujoco.MjData(m)
    mujoco.mj_copyData(d, m, d0)
    mujoco.mj_forward(m, d)
    return m, d


#: Static resistance loaded onto a pinned DOF. Large enough that no furniture-scale
#: gravitational torque moves it (a 2,418 kg leaf at a 1 m lever is 2.4e4 N·m), small
#: enough to stay a well-conditioned constraint row. `frictionloss`, not `damping`:
#: damping resists VELOCITY, so a damped joint still ends up open, it just gets there
#: later (`damping=8` still drifts 73 deg in 10 s).
PIN_FRICTIONLOSS = 1.0e6


def pin_articulation(model) -> int:
    """Hold every hinge/slide DOF where it is. Returns how many were pinned.

    Static friction at the DOF, which is a real MuJoCo constraint rather than a
    kinematic freeze, so a pinned asset is still a legal dynamic model. The contacts,
    the solver and the trace all behave normally and only the leaves stop moving. It
    also pins the SETTLED pose rather than the authored one, which deleting the joints
    at compile time would not: an asset whose rest pose differs from its authored pose
    would then be measured standing in a shape it never holds.

    The magnitude alone is not enough. MuJoCo's friction constraint is soft, so a
    huge `frictionloss` still leaves an elastic offset proportional to the load (a
    cabinet under a 25 deg tilt drifts 9 deg with `frictionloss = 1e6` alone, and 1e9
    changes nothing because `solref` sets the residual). Stiffening the constraint
    closes it (0.0005 rad on the same case).
    """
    n = 0
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            adr = int(model.jnt_dofadr[j])
            model.dof_frictionloss[adr] = PIN_FRICTIONLOSS
            model.dof_solref[adr] = [2.0 * model.opt.timestep, 1.0]
            model.dof_solimp[adr] = [0.999, 0.9999, 1e-4, 0.5, 2.0]
            n += 1
    return n


def tilt_gravity(model, angle_deg: float, direction_xy=(1.0, 0.0)) -> None:
    """Tilt the world by ``angle_deg`` by rotating gravity (:func:`simsure.sim.rollouts.primitives.tilt`).
    Same physics as a tilted floor, and the floor plane and settled pose stay put."""
    from simsure.sim.rollouts.primitives import tilt
    tilt(model, angle_deg, direction_xy, GRAVITY)


def floor_friction_effective(model, data) -> float | None:
    """The sliding friction MuJoCo is actually applying at the floor contacts, or
    ``None`` if nothing is touching.

    Read off the contacts rather than off ``geom_friction``, because the mix rule (max,
    unless one geom has ``priority``) is the whole point: the number that decides
    whether an asset slides is the mixed one.
    """
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
    mus = [float(data.contact[c].friction[0]) for c in range(data.ncon)
           if fid in (data.contact[c].geom1, data.contact[c].geom2)]
    return max(mus) if mus else None


def floor_friction_range(model, data) -> tuple[float, float] | None:
    """(lowest, highest) sliding friction at the floor contacts, or ``None`` if nothing
    is touching. An asset with several materials on the floor (a frame at 0.4, legs at
    0.9) can slip as soon as its lowest-friction contacts give, so I2's band spans both."""
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
    mus = [float(data.contact[c].friction[0]) for c in range(data.ncon)
           if fid in (data.contact[c].geom1, data.contact[c].geom2)]
    return (min(mus), max(mus)) if mus else None


def free_joint_qadr(model, name: str = FREE_JOINT) -> int:
    """qpos address of the base freejoint. Looked up by name: assuming index 0 breaks
    the moment a converter emits a joint on the base before ours."""
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                return int(model.jnt_qposadr[j])
        raise ValueError("model has no free joint")
    return int(model.jnt_qposadr[jid])


def tilt_deg(quat) -> float:
    """How far the body's up-axis leaned from vertical, IGNORING yaw. The full
    quaternion angle (2·arccos|w|) would score a pure spin about z as a tilt and
    false-fail an upright-but-rotated asset."""
    q = np.asarray(quat, dtype=float)
    qw, qx, qy, qz = q / (np.linalg.norm(q) + 1e-9)
    cos_tilt = 1.0 - 2.0 * (qx * qx + qy * qy)      # world-z · body-z
    return float(np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0))))


def floor_contacts(model, data) -> np.ndarray:
    """World positions of the current contacts against the floor plane, (n, 3)."""
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
    pts = [data.contact[c].pos.copy() for c in range(data.ncon)
           if fid in (data.contact[c].geom1, data.contact[c].geom2)]
    return np.asarray(pts, dtype=float).reshape(-1, 3)


def support_tol_m(model, data) -> float:
    """A collider point within this of the floor carries load: SUPPORT_TOL_FRAC of the
    object's size (an absolute 5 mm would be 17 % of a 3 cm object's height)."""
    from simsure.sim.records import model_size_L
    return T.SUPPORT_TOL_FRAC * model_size_L(model, data)


def support_points(model, data, tol: float | None = None) -> np.ndarray:
    """The asset's actual FOOTPRINT: every collider point resting within ``tol`` of the
    floor (default :func:`support_tol_m`, size-relative), as (n, 3) world positions.

    Contact points cannot be used for this. MuJoCo reports at most a handful of points
    per geom pair, so a box resting squarely on the plane can come back with three,
    and the hull of three corners of a rectangle is a triangle with half the area,
    which puts a perfectly centred centre of mass "outside" its own support. The
    footprint is geometry, not a solver output, so read it off the geometry.

    Mesh colliders contribute their vertices (MuJoCo convex-hulls them, and a hull's
    contact face is spanned by a subset of those vertices). Primitives contribute their
    local AABB corners, which is exact for a box and a slight over-estimate for a
    rounded shape resting on a tangent point.
    """
    if tol is None:
        tol = support_tol_m(model, data)
    out = []
    for g in range(model.ngeom):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "") == FLOOR_GEOM:
            continue
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        gx, gm = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] >= 0:
            mid = int(model.geom_dataid[g])
            adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            local = model.mesh_vert[adr:adr + num].astype(np.float64)
        else:
            c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
            local = c + _CORNERS * h
        pts = gx + local @ gm.T
        out.append(pts[pts[:, 2] <= tol])
    return np.vstack(out) if any(len(p) for p in out) else np.empty((0, 3))


def floor_penetration_mm(model, data) -> float:
    """Deepest penetration into the floor right now, in mm (0 if resting cleanly)."""
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
    worst = 0.0
    for c in range(data.ncon):
        con = data.contact[c]
        if fid in (con.geom1, con.geom2):
            worst = max(worst, -float(con.dist) * 1000.0)
    return worst


def step_until_rest(model, data, seconds: float = SETTLE_SECONDS,
                    on_step=None) -> bool:
    """Step under gravity for ``seconds`` on the settle primitive
    (:func:`simsure.sim.rollouts.primitives.settle`: fatal monitor, auto-reset off). Returns
    ``exploded``. For callers that only need the state; gates read
    :func:`simsure.sim.rollouts.primitives.settle`'s metrics instead."""
    from simsure.sim.rollouts import primitives
    ro = primitives.settle(model, data, seconds=seconds, free_qadr=None, dropped=False,
                           on_step=on_step)
    return ro.fatal is not None


def settle_on_floor(asset_dir, model_xml: str = "model.xml", *, pin_joints: bool,
                    trace_path=None, pose=TEST_POSE) -> dict:
    """G1. Physical placement test: drop the asset onto the floor and settle under
    gravity. Does it come to rest stably like a real free-standing appliance, or tip /
    slide / sink through? Runs the settle primitive (:func:`simsure.sim.rollouts.primitives.settle`)
    and reads the verdict off its metrics (:func:`simsure.sim.rollouts.protocol.g1_reading`); the
    metrics go on the record under ``metrics``.

    Standing stability only: leaf auto-open under gravity is a separate check (A3,
    :mod:`simsure.sim.a3_settle`, joints free).

    ``pin_joints`` is required. ``True`` is G1: every hinge/slide held at its authored
    value, so the question is the body's rest; a weight-bearing leg that folds under
    load is not a G1 failure. ``False`` lets the joints move.
    """
    from simsure.sim.rollouts import primitives, protocol
    try:
        m, d = build_floor_scene(asset_dir, model_xml, pose=pose, pin_joints=pin_joints)
    except ValueError as e:
        return {"ok": False, "reason": str(e)}
    ro = primitives.settle(m, d, seconds=SETTLE_SECONDS, free_qadr=free_joint_qadr(m),
                         dropped=True, trace_path=trace_path)
    met = ro.phase("settle")
    out = protocol.g1_reading(met)
    out["metrics"] = met
    return out
