"""The dynamic gates, simulated and read by Newton itself: USD -> `add_usd` ->
MuJoCo-Warp on Newton's own collision pipeline, readings off the Newton model and state.
`simsure verify --engine newton` runs it.

Nothing leaves Newton: the scene is the Newton model `add_usd` builds (plus a ground plane
or a fixed base), stepped by `SolverMuJoCo` with `use_mujoco_contacts=False`, so contacts
are Newton's (a raw concave mesh collides as a mesh, not as its hull) and a leaf that jams
in its carcass jams here too.

No MuJoCo calls in this code. The
solver may run MuJoCo-Warp inside; this module and the readers it calls never import
`mujoco`, never build a CPU `MjModel`/`MjData`, never read `solver.mj_model`,
`solver.mj_data` or MuJoCo-Warp's arrays. Every reading comes from the Newton API through
`nview` (`NModel`/`NData`: the Newton model and state in MuJoCo's array layout,
frames from `body_q`, contacts from `CollisionPipeline`'s `Contacts`, Jacobians, mass
diagonal and gravity bias from joint axes / anchors / body inertias); G2/S1/A4 depth is
`convex_depth` (exact EPA, numpy).

What is reused, not re-written: the thresholds (`simsure.core.thresholds`), the per-phase
metric recorder and fatal monitor (`simsure.sim.records.MetricRecorder`,
`rollouts.monitor.FatalMonitor`), every reading and verdict function (`g1_reading`,
`drive_reading`, `k_sweep`/`sweep_fields`, `i2_verdict`, `a3_motion`/`a3_case`,
`isolation_reading`, `readings.n1_reading`) and the kinematic readers (`torque_reference`,
`degenerate_floor`, `model_size_L`, `mass_diag`, `wheels.detect`/`rotating_parts`,
`mount.opening_direction`), which run on `NModel`/`NData` through `simsure.core.mjproto`. What
is ported: the stepping loops (settle, tilt ramp, servo drive, open-and-return); here they
step Newton and edit the Newton model (`notify_model_changed`).

The record is the shape `verify.mujoco.gate_mjcf` writes ({static, dynamic, verdict}), so
`criteria.judge` scores it and `criteria.gate_statuses` lines it up gate by gate against the
reference record. The profile (which gates apply), the support class and the geometry-only
static gates come from the reference record (the MuJoCo gating of the same asset, or a
record built from the release USD + its metadata); A3's rotating-part exemptions and the
driven joint are the reference's when it has them, else computed here.
"""
from __future__ import annotations

import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from simsure.core import mjproto as MP
from simsure.core import readings as RDG
from simsure.core import static_pure as SP
from simsure.core import support_geom as SG
from simsure.core import thresholds as T

#: contact pipeline: Newton's collision pipeline on MuJoCo-Warp (Isaac Sim's Newton
#: backend, `use_mujoco_contacts=False`). MuJoCo's own collision is not offered: its
#: contacts live only in MuJoCo's data, which this module does not read.
CONTACTS = ("newton",)
#: step size: MuJoCo's option default, which is what Newton's export compiles (it never
#: reads an authored timestep) and what the reference MJCF gating uses
DT = 0.002
#: integrator when the USD authors none (`mjc:option:integrator`): Newton/Isaac Sim's
INTEGRATOR_DEFAULT = "implicitfast"
NCONMAX, NJMAX = 20000, 80000
PIN_FRICTIONLOSS = 1.0e6                       # floor_scene.PIN_FRICTIONLOSS
PIN_SOLIMP = (0.999, 0.9999, 1e-4, 0.5, 2.0)   # floor_scene.pin_articulation
GATES = ("G1", "G6", "I2", "A3", "A4", "A8b", "A6b", "A8", "A6", "A5", "G2", "S1")


# --- the scene ------------------------------------------------------------------------
#: `verify.mujoco.canon.SPINNER_RANGE`: the range canon gives an unlimited hinge
SPINNER_RANGE = (0.0, math.pi)
#: a USD joint with no limits compiles to +-1e10 deg; anything past this is "unlimited"
UNLIMITED = 1.0e6


def _canon_range(r: dict) -> None:
    """The reference MuJoCo record is gated on `verify.mujoco.canon`'s model, which bounds
    an unlimited hinge to [0, pi] (a spinner's bookkeeping range, or a leaf that must still
    open) and reads an unlimited slide's drive range as [0, 0]. Mirror that on the drive
    bookkeeping (`lo`/`hi` the servo and the readings use); the simulated joint itself is
    left as authored. Without it the servo aims at q ~ 1e11 rad."""
    if r["limited"] and max(abs(r["lo"]), abs(r["hi"])) < UNLIMITED:
        return
    r["lo"], r["hi"] = SPINNER_RANGE if r["jtype"] == "hinge" else (0.0, 0.0)
    r["canon_range"] = True


def _authored_integrator(stage) -> bool:
    for p in stage.Traverse():
        if p.GetAttribute("mjc:option:integrator").IsValid() and \
                p.GetAttribute("mjc:option:integrator").HasAuthoredValue():
            return True
    return False


def mjcf_name(prim) -> str:
    """The MJCF name of a prim `simsure usd` wrote: mujoco-usd-converter names the prim
    after the MJCF element and keeps the MJCF name as `displayName` when it had to make the
    prim name USD-safe."""
    return prim.GetDisplayName() or prim.GetName()


def joint_names(st) -> dict[str, str]:
    """{joint prim path: MJCF name} for every joint prim on the stage."""
    from pxr import UsdPhysics
    return {str(p.GetPath()): mjcf_name(p) for p in st.Traverse() if p.IsA(UsdPhysics.Joint)}


def mjcf_rename(rows: dict[str, tuple[str, str]]) -> dict[str, str]:
    """{Newton-layout joint name: MJCF name} from ``rows`` ({Newton-layout name: (MJCF
    name, prim path)}). The Newton layout names a joint by its prim path
    (`_obj_Geometry_base_door_j_1`); records use the MJCF name (`j_1`), as MuJoCo's do. A
    name two joints would share keeps its Newton-layout form."""
    want: dict[str, list[str]] = {}
    for long, (short, _path) in rows.items():
        if short:
            want.setdefault(short, []).append(long)
    return {longs[0]: short for short, longs in want.items()
            if len(longs) == 1 and longs[0] != short}


def rename_joints(x, ren: dict[str, str]):
    """``x`` (a record part) with every dict key and string equal to a key of ``ren``
    replaced by its value."""
    if not ren:
        return x
    if isinstance(x, dict):
        return {(ren.get(k, k) if isinstance(k, str) else k): rename_joints(v, ren)
                for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(rename_joints(v, ren) for v in x)
    if isinstance(x, str):
        return ren.get(x, x)
    return x


def open_stage(usd, fix_root: bool = True, variant: str = "Newton"):
    """(stage, defects): the USD in memory. A SimReady package root gets ``variant``
    enabled (default `Newton`; `MuJoCo` loads the convex hulls the MuJoCo arm gates, so
    an engine A/B sees the same colliders) and every other variant set disabled. A stage
    whose joints have no `ArticulationRootAPI` gets one on its default prim (Newton's
    `finalize` refuses joints outside an articulation; PhysX steps them
    maximal-coordinate) and the record says so (`no_articulation_root`)."""
    from pxr import Usd, UsdPhysics
    st = Usd.Stage.Open(str(usd), Usd.Stage.LoadAll)
    dp = st.GetDefaultPrim()
    if dp and dp.IsValid():
        vs = dp.GetVariantSets()
        if variant in vs.GetNames():
            for n in vs.GetNames():
                v = vs.GetVariantSet(n)
                want = "Enabled" if n == variant else "Disabled"
                if want in v.GetVariantNames():
                    v.SetVariantSelection(want)
    defects = []
    if fix_root:
        has_joint = any(p.IsA(UsdPhysics.Joint) for p in st.Traverse())
        has_root = any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in st.Traverse())
        if has_joint and not has_root:
            UsdPhysics.ArticulationRootAPI.Apply(st.GetDefaultPrim())
            defects.append("no_articulation_root")
    return st, defects


def _unweld_lone_root(st) -> list[str]:
    """A floating scene must free the base (`floor_scene`: the base gets a freejoint).
    `add_usd(floating=True)` turns an articulation's world-anchored root joint into a free
    joint, but a lone rigid body welded to the world (a base-fixed MJCF of a rigid
    object, round-tripped) imports as one fixed joint and stays fixed: `joint_q` is
    empty. When every joint in the stage is a world-anchored fixed joint, deactivate
    them, so Newton gives each body its floating base joint. Returns the paths."""
    from pxr import UsdPhysics
    joints = [p for p in st.Traverse() if p.IsA(UsdPhysics.Joint)]
    if not joints:
        return []

    def world_side(p) -> bool:
        j = UsdPhysics.Joint(p)
        for rel in (j.GetBody0Rel(), j.GetBody1Rel()):
            t = rel.GetTargets()
            if not t or not st.GetPrimAtPath(t[0]).HasAPI(UsdPhysics.RigidBodyAPI):
                return True
        return False

    if not all(p.IsA(UsdPhysics.FixedJoint) and world_side(p) for p in joints):
        return []
    for p in joints:
        p.SetActive(False)
    return [str(p.GetPath()) for p in joints]


def weld_usd_joints(st, paths) -> list[str]:
    """The release model's welds (`perjoint.release.welded`, or every joint of a rigid
    release): each named joint prim is deactivated and replaced by a FixedJoint with the
    same bodies, local frames and collisionEnabled. Returns the paths welded."""
    from pxr import UsdPhysics
    done = []
    for path in paths:
        p = st.GetPrimAtPath(str(path))
        if not p or not p.IsValid() or not p.IsA(UsdPhysics.Joint) \
                or p.IsA(UsdPhysics.FixedJoint):
            continue
        j = UsdPhysics.Joint(p)
        f = UsdPhysics.FixedJoint.Define(st, p.GetPath().GetParentPath().AppendChild(
            p.GetName() + "_release_weld"))
        f.CreateBody0Rel().SetTargets(j.GetBody0Rel().GetTargets())
        f.CreateBody1Rel().SetTargets(j.GetBody1Rel().GetTargets())
        for get, make in ((j.GetLocalPos0Attr, f.CreateLocalPos0Attr),
                          (j.GetLocalPos1Attr, f.CreateLocalPos1Attr),
                          (j.GetLocalRot0Attr, f.CreateLocalRot0Attr),
                          (j.GetLocalRot1Attr, f.CreateLocalRot1Attr),
                          (j.GetCollisionEnabledAttr, f.CreateCollisionEnabledAttr)):
            v = get().Get()
            if v is not None:
                make(v)
        p.SetActive(False)
        done.append(str(path))
    return done


def release_reference(ref: dict) -> tuple[dict, list[str] | None]:
    """A multi-joint reference is judged on its release model (`criteria.judge_object`):
    (the reference with the release block's static + dynamic in place of the all-joints
    model's,
    the release's welded reference joint names; None = weld every joint, a rigid
    release). A reference without a release block comes back unchanged with []."""
    from simsure.core import criteria
    rel = criteria.release_block(ref.get("dynamic"))
    if not (rel and isinstance(rel.get("static"), dict) and isinstance(rel.get("dynamic"), dict)):
        return ref, []
    rigid = bool(rel.get("rigid"))
    out = {**ref, "static": rel["static"], "dynamic": rel["dynamic"],
           "n_articulations": 0 if rigid else len(rel.get("movable") or []),
           "release_model": True}
    return out, (None if rigid else list(rel.get("welded") or {}))


RECENTRE_OP = "recentre"


def recentre_mesh_colliders(st) -> int:
    """Move every mesh collider's points onto its own hull centroid and add the centroid
    back as a translate op on the prim: the world geometry is unchanged. Newton's
    pipeline misses contacts for a convex mesh whose prim origin lies far outside its
    hull (a car with its origin ~2.8 m off got no ground contacts and fell through the
    floor; MuJoCo recentres meshes at compile and does not). Instance proxies are read-only and skipped. Returns
    the number recentred."""
    from pxr import Gf, UsdGeom, UsdPhysics, Vt
    from scipy.spatial import ConvexHull
    n = 0
    for p in st.Traverse():
        if not (p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        xf = UsdGeom.Xformable(p)
        if any(RECENTRE_OP in o.GetOpName() for o in xf.GetOrderedXformOps()):
            continue
        pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
        if len(pts) < 4:
            continue
        try:
            c = pts[ConvexHull(pts).vertices].mean(0)
        except Exception:                                          # noqa: BLE001
            continue                                               # flat: leave as is
        if float(np.linalg.norm(c)) < 1e-9:
            continue
        UsdGeom.Mesh(p).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy((pts - c).astype(np.float32)))
        # appended last = applied to the points first: world = ops * T(c) * (p - c)
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, RECENTRE_OP).Set(Gf.Vec3d(*c))
        n += 1
    return n


#: the MPR seed counts as interior from this depth on, as a fraction of the depth of the
#: hull's own vertex mean (an interior point by construction)
SEED_MIN_FRAC = 0.1
SEED_OP = "mprseed"


def _seed_depth(pts) -> tuple[float, float]:
    """(depth of the centre of the points' AABB inside their hull, depth of the hull
    vertices' mean), m; negative = outside."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(pts)
    v = pts[h.vertices]
    E = h.equations

    def depth(x):
        return float(-(E[:, :3] @ x + E[:, 3]).max())
    return depth(0.5 * (v.min(0) + v.max(0))), depth(v.mean(0))


def align_mesh_seeds(st) -> dict:
    """Rotate a mesh collider's local frame onto its hull's principal axes when the
    centre of its local AABB is not well inside the hull (depth below SEED_MIN_FRAC of
    the vertex mean's); the world geometry is unchanged (points ``R^T p``, an orient op
    ``R`` appended last; an authored CoM / principal axes follow). Run after
    :func:`recentre_mesh_colliders`, before :func:`hull_mass_properties`.

    Why: Newton 1.7 seeds MPR for a CONVEX_MESH with that AABB centre
    (`narrow_phase.py`: ``geom.center = 0.5 * (shape_collision_aabb_lower + upper)``)
    and MPR assumes the seed is interior. For a thin hull slanted in its own frame it is
    not, and MPR reports deep contacts between hulls that are apart (5.06 mm apart read
    as 166 mm penetration, which fails A6b). Colliders under a scaled frame are skipped
    (Newton splits a shape transform into rotation and scale) and counted. Returns counts."""
    # TODO(hack): mesh colliders re-framed so Newton's MPR seed (the local AABB centre)
    # lies inside the hull — Newton 1.7/1.8 seeds MPR outside thin slanted hulls and reports
    # deep contacts between separated hulls — real fix: Newton seeds MPR with an interior
    # point (the hull's vertex mean or centroid) — unblock: newton-physics/newton#5803
    # fixed, i.e. a Newton release that reads two separated thin slanted hulls as apart
    # without this re-framing.
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt
    from scipy.spatial import QhullError
    from scipy.spatial.transform import Rotation
    out = {"aligned": 0, "still_outside": 0, "skipped_scaled": 0}
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for p in st.Traverse():
        if not (p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)) \
                or p.IsInstanceProxy():
            continue
        xf = UsdGeom.Xformable(p)
        if any(SEED_OP in o.GetOpName() for o in xf.GetOrderedXformOps()):
            continue
        pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
        if len(pts) < 4:
            continue
        try:
            d0, dm = _seed_depth(pts)
        except (QhullError, ValueError):
            continue                                               # flat: no interior
        if d0 >= SEED_MIN_FRAC * dm:
            continue
        sc = np.linalg.norm(np.asarray(cache.GetLocalToWorldTransform(p).ExtractRotationMatrix(),
                                       float), axis=1)
        if np.abs(sc - 1.0).max() > 1e-4:
            out["skipped_scaled"] += 1
            out["still_outside"] += int(d0 <= 0.0)
            continue
        _, _, Vt_ = np.linalg.svd(pts - pts.mean(0))
        R = Vt_.T if np.linalg.det(Vt_.T) > 0 else Vt_.T @ np.diag([1.0, 1.0, -1.0])
        new = pts @ R                                              # R^T p, row vectors
        d1, _ = _seed_depth(new)
        if d1 <= d0:
            out["still_outside"] += int(d0 <= 0.0)
            continue
        out["still_outside"] += int(d1 <= 0.0)
        UsdGeom.Mesh(p).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(new.astype(np.float32)))
        x, y, z, w = Rotation.from_matrix(R).as_quat()
        # appended last = applied to the points first: world = ops * R * (R^T p)
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, SEED_OP).Set(Gf.Quatd(w, x, y, z))
        if p.HasAPI(UsdPhysics.MassAPI):
            ma = UsdPhysics.MassAPI(p)
            com = ma.GetCenterOfMassAttr().Get()
            if com is not None and all(np.isfinite(com)):
                ma.GetCenterOfMassAttr().Set(Gf.Vec3f(*map(float, R.T @ np.asarray(com, float))))
            pa = ma.GetPrincipalAxesAttr().Get()
            if pa is not None and pa.GetLength() > 0.5:
                Q = Rotation.from_quat([*pa.GetImaginary(), pa.GetReal()]).as_matrix()
                qx, qy, qz, qw = Rotation.from_matrix(R.T @ Q).as_quat()
                ma.GetPrincipalAxesAttr().Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
        out["aligned"] += 1
    return out


def hull_mass_properties(st) -> dict:
    """Author the hull's centre of mass and inertia on every `convexHull` mesh collider
    that carries a mass but leaves them unset. USD computes unset mass properties from
    the collision geometry, i.e. the hull (MuJoCo: `inertia="convex"`); Newton 1.7 takes
    them from the source mesh instead (`_mass_properties._build_from_shape_geometry`), so
    a non-convex collider gets the wrong CoM (a knife's was 2 cm off, enough to change its
    test pose). Mass is kept. Colliders under a scaled frame are left alone and
    counted (`skipped_scaled`): the frame of an authored CoM under scale is ambiguous.
    Returns counts."""
    import trimesh
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation
    out = {"authored": 0, "skipped_scaled": 0}
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for p in st.Traverse():
        if not (p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)
                and p.HasAPI(UsdPhysics.MeshCollisionAPI) and p.HasAPI(UsdPhysics.MassAPI)):
            continue
        if UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() != "convexHull":
            continue
        if not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            continue
        ma = UsdPhysics.MassAPI(p)
        mass = ma.GetMassAttr().Get()
        com = ma.GetCenterOfMassAttr().Get()
        diag = ma.GetDiagonalInertiaAttr().Get()
        if not (mass and np.isfinite(mass) and mass > 0):
            continue
        if com is not None and all(np.isfinite(com)) and diag is not None and any(diag):
            continue
        sc = np.linalg.norm(np.asarray(cache.GetLocalToWorldTransform(p).ExtractRotationMatrix(),
                                       float), axis=1)
        if np.abs(sc - 1.0).max() > 1e-4:
            out["skipped_scaled"] += 1
            continue
        pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
        try:
            hull = trimesh.convex.convex_hull(pts)
            vol = float(hull.volume)
        except Exception:                                          # noqa: BLE001
            continue
        if not vol > 0:
            continue
        inertia = np.asarray(hull.moment_inertia, float) * (float(mass) / vol)
        w, vecs = np.linalg.eigh(inertia)
        if np.linalg.det(vecs) < 0:
            vecs[:, 0] *= -1.0
        x, y, z, qw = Rotation.from_matrix(vecs).as_quat()
        ma.CreateCenterOfMassAttr().Set(Gf.Vec3f(*map(float, hull.center_mass)))
        ma.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, np.clip(w, 1e-12, None))))
        ma.CreatePrincipalAxesAttr().Set(Gf.Quatf(float(qw), float(x), float(y), float(z)))
        out["authored"] += 1
    return out


def _plane_xform(normal, point):
    """A Newton plane transform: local +Z onto unit ``normal``, origin at ``point``.
    Anti-parallel (normal ~ -Z) is a half turn about X, which quat_between_vectors gets
    wrong."""
    import warp as wp
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) or 1.0)
    z = np.array([0.0, 0.0, 1.0])
    c = float(n @ z)
    if c < -1.0 + 1e-9:
        q = wp.quat(1.0, 0.0, 0.0, 0.0)                          # xyzw: pi about X
    else:
        a = np.cross(z, n)
        q = wp.normalize(wp.quat(float(a[0]), float(a[1]), float(a[2]), 1.0 + c))
    return wp.transform(wp.vec3(*map(float, point)), q)


def _add_mount_planes(b, planes) -> None:
    """`mount.build_mount_scene`'s planes in the Newton builder: one static plane per
    mount face, ``normal`` (out of the object into the mount) and ``offset`` (the face's
    extreme along it plus `mount.GAP_M`) as `mount.mount_faces` writes them. The solid
    side faces the object; frictionless (MuJoCo: condim 1); the base's own shapes never
    collide with it (MuJoCo: explicit pairs to the moving colliders only)."""
    import newton
    base = 0
    base_shapes = list(b.body_shapes.get(base, []))
    for f in planes:
        n = np.asarray(f["normal"], float)
        n = n / (np.linalg.norm(n) or 1.0)
        # explicit xform, not `plane=`: Newton derives the plane's rotation with
        # quat_between_vectors(+Z, normal), which is the identity for a -Z normal, so a
        # ceiling plane would face up and swallow the leaf
        sid = b.add_shape_plane(xform=_plane_xform(-n, float(f["offset"]) * n),
                                width=0.0, length=0.0, body=-1,
                                cfg=newton.ModelBuilder.ShapeConfig(mu=0.0),
                                label=f"_mount_{f['face']}")
        for bs in base_shapes:
            b.shape_collision_filter_pairs.append((min(sid, bs), max(sid, bs)))


def native_mount_faces(sim, info: dict, support: str) -> list[dict]:
    """`mount.mount_faces` on this model's geometry and frame (the reference's faces are
    in its own frame, which a SimReady Y-up stage or canon can rotate), with the canon
    drive ranges so `opening_direction` reads the same front. Runs on a copy of the
    Newton-native model view; `mount.opening_direction` and `_horizontal_faces` are the
    MuJoCo verifier's own functions."""
    import copy

    from simsure.sim import mount as MT
    from simsure.verify.newton import nview as NV
    sim.sync()
    mc = copy.copy(sim.m)
    mc.jnt_range = sim.m.jnt_range.copy()
    asset = (sim.m.geom_bodyid != 0).astype(np.int32)
    mc.geom_contype, mc.geom_conaffinity = asset.copy(), asset.copy()
    for r in sim.hs:
        mc.jnt_range[r["jid"]] = (r["lo"], r["hi"])
    md = NV.NData(mc)
    md.refresh(sim.s0)
    # `restpose.collider_cloud(model, data, 0)`: every contact-flagged geom's points
    pts = [md.geom_xpos[g] + mc.geom_local_points(g) @ md.geom_xmat[g].reshape(3, 3).T
           for g in range(mc.ngeom) if mc.geom_contype[g] or mc.geom_conaffinity[g]]
    if not pts:
        return []
    pts = np.vstack(pts)
    out = []
    for face in MT.FACES.get(support, MT.FACES["wall"]):
        if face == "top":
            n, how = np.array([0.0, 0.0, 1.0]), "top"
        elif face == "bottom":
            n, how = np.array([0.0, 0.0, -1.0]), "bottom"
        else:
            front = MT.opening_direction(mc, md, info)
            horiz = MT._horizontal_faces(pts)
            if front is not None:
                n, how = -front, "opposite_opening"
                best = max(horiz, key=lambda f: float(np.dot(f[0], n)), default=None)
                if best is not None and float(np.dot(best[0], n)) > np.cos(np.radians(MT.SNAP_DEG)):
                    n, how = best[0], "opposite_opening_snapped"
            elif horiz:
                n, how = max(horiz, key=lambda f: f[1])[0], "largest_horizontal_face"
            else:
                n, how = np.array([1.0, 0.0, 0.0]), "converter_back_+x"
        n = MT._unit(n)
        out.append({"face": face, "normal": [round(float(x), 4) for x in n],
                    "offset": round(float(np.max(pts @ n)) + MT.GAP_M, 5), "how": how})
    return out


def handle_body(model, m, jbody: int) -> int:
    """The leaf body the probes read (`probe_scenes._resolve`'s ``hbody``): the joint
    body's ``<body>_m`` child when it has one, else the joint body, as
    `multijoint._target_fields` writes ``handle_body`` for every joint. Some exports
    put a leaf's colliders on that welded ``_m`` child, so the joint body alone has no
    geoms: the torque law's spread arm (`probe_scenes._leaf_spread_arm`) would read 0 on
    a leaf whose CoM sits on its axis (a wheel) and ``tau_ref`` fall to ~1e-4 N·m."""
    lab = model.body_label[int(m.mj2nb[jbody])]
    want = lab + "/" + lab.rsplit("/", 1)[-1] + "_m"
    for b in range(1, m.nbody):
        if int(m.body_parentid[b]) == jbody and int(m.body_weldid[b]) == jbody \
                and model.body_label[int(m.mj2nb[b])] == want:
            return b
    return jbody


class Sim:
    """One Newton scene: `add_usd` (+ ground plane, or base fixed to the world),
    `SolverMuJoCo` and the per-step readings.

    ``m``/``d`` (= ``view``) are `nview.NModel`/`NData`: the Newton model and state in
    MuJoCo's array layout, from the Newton API only. After :meth:`step` the data hold the
    new qpos/qvel/qacc and the frames + contacts the step started from (what MuJoCo-Warp's
    data holds after `mj_step`); after :meth:`sync`, all of the current state. Edits go to
    the Newton model and reach the solver through `notify_model_changed`."""

    def __init__(self, usd, *, floating: bool, ground: bool, device: str = "cpu",
                 contacts: str = "newton", floor_mu: float | None = None,
                 strip_filters: bool = False, quat_wxyz=None, lift: float | None = None,
                 variant: str = "Newton", mount_planes=None, parent_f: bool = False,
                 weld: tuple = ()):
        import newton
        import warp as wp

        from simsure.sim import floor_scene
        from simsure.verify.newton import nview as NV
        from simsure.verify.newton.roundtrip import MESH_MAXHULLVERT, builder, finalize
        if contacts not in CONTACTS:
            raise ValueError(f"contacts {contacts!r} not in {CONTACTS}")
        self.contacts_mode, self.device = contacts, device
        st, self.defects = open_stage(usd, variant=variant)
        if floating:
            _unweld_lone_root(st)
        self.recentred = recentre_mesh_colliders(st)
        self.seeds = align_mesh_seeds(st)
        self.hull_mass = hull_mass_properties(st)
        self.welded = weld_usd_joints(st, weld) if weld else []
        self._mjcf_names = joint_names(st)
        integ = None if _authored_integrator(st) else INTEGRATOR_DEFAULT
        with wp.ScopedDevice(device):
            b = builder()
            b.add_usd(st, floating=floating, mesh_maxhullvert=MESH_MAXHULLVERT)
            if strip_filters:
                # G2/S1 ask about overlap with the exclusions removed (static.contact.
                # no_exclude_model): every pair collides, parent-child included
                b.shape_collision_filter_pairs.clear()
            if ground:
                mu = floor_scene.FLOOR_FRICTION[0] if floor_mu is None else floor_mu
                b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=mu))
            if mount_planes:
                _add_mount_planes(b, mount_planes)
            self.model = finalize(b, device)
            if parent_f:
                # N6: the incoming joint wrench of the welded base = the weld's load
                self.model.request_state_attributes("body_parent_f")
            self.solver = newton.solvers.SolverMuJoCo(
                self.model, integrator=integ, use_mujoco_contacts=False,
                nconmax=NCONMAX, njmax=NJMAX)
            self.pipe = newton.CollisionPipeline(self.model)
            self.cbuf = self.pipe.contacts()
            self.s0, self.s1 = self.model.state(), self.model.state()
            self.ctl = self.model.control()
        self.integrator = integ or "authored"
        self.dt = DT
        self.t = 0.0
        self.m = NV.NModel(self.model, timestep=self.dt, cone=_cone(self.model))
        # d = the reading of the current state (MuJoCo's data after `mj_forward`);
        # view = the stepped data (MuJoCo-Warp's after a step): same arrays after a step,
        # but `sync` moves only its qpos/qvel, as `_update_mjc_data` does, so its frames
        # stay those its contacts were found on (`contact_slip_speed` pairs the two)
        self.d, self.view = NV.NData(self.m), NV.NData(self.m)
        self._stepped = False
        self._index()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.s0)
        if floating:
            self._place(quat_wxyz, floor_scene.LIFT_M if lift is None else lift)
        self.sync()

    # -- structure -------------------------------------------------------------------
    def _index(self):
        m = self.m
        self.free_qadr = None
        self.hs = []
        for j, row in enumerate(m.joint_rows):
            t = int(row["type"])
            if t == MP.JNT_FREE:
                self.free_qadr = int(m.jnt_qposadr[j])
                self.free_jid = j
            if t not in MP.HINGE_SLIDE:
                continue
            label = self.model.joint_label[row["newton_joint"]]
            mjcf = self._mjcf_names.get(label)
            base = label.replace("/", "_")
            if mjcf is not None and m.jnt_names[j].startswith(base):
                mjcf += m.jnt_names[j][len(base):]        # a multi-DOF joint's _lin0/_ang1
            self.hs.append({
                "jid": j, "jname": m.jnt_names[j],
                "label": label, "mjcf": mjcf,
                "jtype": "hinge" if t == MP.JNT_HINGE else "slide",
                "qadr": int(m.jnt_qposadr[j]), "dadr": int(m.jnt_dofadr[j]),
                "ndof": int(row["ndof"]),
                "limited": bool(m.jnt_limited[j]),
                "lo": float(m.jnt_range[j, 0]), "hi": float(m.jnt_range[j, 1]),
                "hbody": handle_body(self.model, m, int(m.jnt_bodyid[j])), "hgeom": -1,
                "actuate_dof": True})
            _canon_range(self.hs[-1])
        self.base_bid = 1 if m.nbody > 1 else 0
        self.base_name = m.body_names[self.base_bid]
        self._jf0 = self.model.joint_friction.numpy().copy()
        mj = getattr(self.model, "mujoco", None)
        self._srf0 = mj.solreffriction.numpy().copy() if mj is not None and \
            hasattr(mj, "solreffriction") else None
        self._sif0 = mj.solimpfriction.numpy().copy() if mj is not None and \
            hasattr(mj, "solimpfriction") else None

    def joint(self, name: str) -> dict | None:
        """The hinge/slide whose MuJoCo-layout or USD name ends with ``name`` (a
        reference record's joint name, e.g. `j_target`)."""
        for r in self.hs:
            for n in (r["jname"], r["label"]):
                if n and (n == name or n.endswith("/" + name) or n.endswith("_" + name)):
                    return r
        return None

    # -- state -----------------------------------------------------------------------
    def _place(self, quat_wxyz, lift: float):
        """Upright (or the reference's test pose), lowest collider ``lift`` above z=0,
        x/y as authored: `floor_scene.build_floor_scene`."""
        import newton
        q = self.model.joint_q.numpy()
        w, x, y, z = (1.0, 0.0, 0.0, 0.0) if quat_wxyz is None else quat_wxyz
        q[3:7] = [x, y, z, w]                          # Newton free joint: xyzw
        self.s0.joint_q.assign(q)
        newton.eval_fk(self.model, self.s0.joint_q, self.s0.joint_qd, self.s0)
        self.sync()
        zbot = lowest_collider_z(self.m, self.d)
        q[2] += (-zbot + lift) if zbot is not None else lift
        self.s0.joint_q.assign(q)
        newton.eval_fk(self.model, self.s0.joint_q, self.s0.joint_qd, self.s0)

    def sync(self):
        """Newton state -> the readings, all of the current state (qpos, frames, energy);
        the contacts stay those of the last collide (as MuJoCo-Warp's data kept them).
        ``view`` takes the new qpos/qvel only (see ``__init__``)."""
        if not self._stepped:
            self.d.refresh(self.s0, t=self.t)
            self._view_follows()
            return
        v = self.view
        v._cache = dict(v._cache)
        self.d.refresh(self.s0, t=self.t)
        v.qpos, v.qvel, v.time = self.d.qpos, self.d.qvel, self.d.time

    def _view_follows(self):
        self.view.__dict__.update(self.d.__dict__)

    def qpos0(self) -> np.ndarray:
        """MuJoCo's ``qpos0``: the model's authored coordinates in the qpos layout."""
        import newton
        st = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, st)
        return self.d._to_mj(self.model.joint_q.numpy().astype(float),
                             np.zeros(self.model.joint_dof_count),
                             st.body_q.numpy().astype(float),
                             np.zeros((self.model.body_count, 6)))[0]

    def snapshot(self):
        return (self.s0.joint_q.numpy().copy(), self.s0.joint_qd.numpy().copy(), self.t)

    def restore(self, snap):
        import newton
        q, qd, t = snap
        self.s0.joint_q.assign(q)
        self.s0.joint_qd.assign(qd)
        newton.eval_fk(self.model, self.s0.joint_q, self.s0.joint_qd, self.s0)
        self.t = t
        self.effort(None)
        for st in (self.s0, self.s1):
            if st.body_f is not None:
                st.body_f.zero_()
        self.sync()

    def zero_joint_vel(self, rows=None):
        qd = self.s0.joint_qd.numpy()
        for r in rows if rows is not None else self.hs:
            qd[r["ndof"]] = 0.0
        self.s0.joint_qd.assign(qd)

    def step(self):
        qvel_prev = self.d.mj_qvel(self.s0)
        self.pipe.collide(self.s0, self.cbuf)
        self.solver.step(self.s0, self.s1, self.ctl, self.cbuf, self.dt)
        self.s0, self.s1 = self.s1, self.s0
        self.t += self.dt
        # s1 is now the state the step started from: its frames and the contacts the
        # pipeline found on it are what MuJoCo-Warp's data held after the step
        self.d.refresh(self.s0, self.s1, contacts=self.cbuf,
                       contact_body_q=self.s1.body_q.numpy().astype(float),
                       qvel_prev=qvel_prev, dt=self.dt, t=self.t)
        self._view_follows()
        self._stepped = True
        self._count_overflow()

    def _count_overflow(self):
        """MuJoCo-Warp drops contacts / constraint rows past its buffers instead of
        warning: count them as MuJoCo's CONTACTFULL / CNSTRFULL (FatalMonitor reads them)."""
        n = int(self.d.ncon)
        if n >= NCONMAX:
            self.d.warning[1].number += 1
        # TODO(hack): constraint rows estimated as 4 per contact (condim 3, pyramidal) + one
        # per frictional DOF — MuJoCo-Warp's `nefc` is solver data this module may not
        # read — real fix: Newton exposes the solver's constraint count (or overflow
        # flag) — unblock: a Newton SolverMuJoCo observable for nefc / buffer overflow.
        if 4 * n + int(np.count_nonzero(self.m.dof_frictionloss)) >= NJMAX:
            self.d.warning[2].number += 1

    # -- model edits -----------------------------------------------------------------
    def _notify(self, flag):
        import newton
        self.solver.notify_model_changed(getattr(newton.ModelFlags, flag))

    def pin(self, rows=None, on: bool = True):
        """`floor_scene.pin_articulation`: frictionloss PIN_FRICTIONLOSS, friction solref
        (2 dt, 1), stiff solimp on ``rows`` (default every hinge/slide); ``on=False``
        restores the authored values."""
        rows = self.hs if rows is None else rows
        jf = self.model.joint_friction.numpy()
        mj = self.model.mujoco
        srf = mj.solreffriction.numpy() if self._srf0 is not None else None
        sif = mj.solimpfriction.numpy() if self._sif0 is not None else None
        for r in rows:
            k = r["ndof"]
            jf[k] = PIN_FRICTIONLOSS if on else self._jf0[k]
            if srf is not None:
                srf[k] = (2.0 * self.dt, 1.0) if on else self._srf0[k]
            if sif is not None:
                sif[k] = PIN_SOLIMP if on else self._sif0[k]
        self.model.joint_friction.assign(jf)
        if srf is not None:
            mj.solreffriction.assign(srf)
        if sif is not None:
            mj.solimpfriction.assign(sif)
        self._notify("JOINT_DOF_PROPERTIES")
        for r in rows:
            self.m.dof_frictionloss[r["dadr"]] = jf[r["ndof"]]

    def gravity(self, g3):
        """World gravity (the tilt ramp turns it, `rollouts.primitives.tilt`)."""
        self.model.gravity.assign(np.asarray([g3], np.float32))
        self._notify("MODEL_PROPERTIES")
        self.m.opt.gravity[:] = g3

    def contact_solref(self, tc: float):
        """Every shape's contact solref = (tc, 1) (`rollouts.primitives.scale_contacts`)."""
        mj = self.model.mujoco
        s = mj.solref.numpy()
        s[:] = (tc, 1.0)
        mj.solref.assign(s)
        self._notify("SHAPE_PROPERTIES")

    def weld_force(self) -> float | None:
        """|linear incoming joint wrench| on the welded base (N), when the Sim was built
        with ``parent_f``: the force the base<->world weld carries (`mount.WeldLoad`)."""
        f = getattr(self.s0, "body_parent_f", None)
        if f is None:
            return None
        jp, jc = self.model.joint_parent.numpy(), self.model.joint_child.numpy()
        roots = jc[jp == -1]
        if not len(roots):
            return None
        return float(np.linalg.norm(f.numpy()[int(roots[0])][:3]))

    def handle_col(self, R):
        """World handle point and its Jacobian column on R's DOF, at the current state
        (`probe_scenes._actuator`)."""
        from simsure.sim import probe_scenes as PS
        self.sync()
        p = PS._handle_point(self.m, self.d, R)
        return p, self.d.jacp(p, R["hbody"])[:, R["dadr"]].copy()

    def handle_force(self, R, F=None, p=None):
        """`probe_scenes._apply_at_handle`: force ``F`` at world point ``p`` on R's body,
        as Newton's ``body_f`` (world force at the CoM, torque about it). ``F=None`` = off."""
        f = np.zeros((self.model.body_count, 6), np.float32)
        if F is not None:
            nb = int(self.m.mj2nb[R["hbody"]])
            com = np.asarray(self.d.xipos[R["hbody"]], float)
            f[nb, :3] = F
            f[nb, 3:] = np.cross(np.asarray(p, float) - com, F)
        for st in (self.s0, self.s1):
            if st.body_f is not None:
                st.body_f.assign(f)

    def effort(self, rows_u):
        """Generalized effort at DOFs: [(row, u)] or None (all off)."""
        f = np.zeros(self.model.joint_dof_count, np.float32)
        for r, u in rows_u or ():
            if u is not None:
                f[r["ndof"]] = u
        self.ctl.joint_f.assign(f)


def _cone(model) -> int:
    """The friction cone the solver uses: the model's `mjc:option:cone`, else Newton's
    default (pyramidal). This is `SolverMuJoCo`'s own resolution."""
    mj = getattr(model, "mujoco", None)
    if mj is not None and hasattr(mj, "cone"):
        return int(mj.cone.numpy()[0])
    return MP.CONE_PYRAMIDAL


# --- geometry off the model view (MjModel or nview.NModel) ----------------------------
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def _geom_local_points(m, g):
    if int(m.geom_type[g]) == MP.GEOM_MESH and int(m.geom_dataid[g]) >= 0:
        mid = int(m.geom_dataid[g])
        a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        if n > 0:
            return np.asarray(m.mesh_vert[a:a + n], float)
    c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
    return c + _CORNERS * h


def _asset_colliders(m):
    """Contact-flagged geoms not on the world body (the floor is the world's)."""
    return [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) != 0
            and (m.geom_contype[g] or m.geom_conaffinity[g])]


def lowest_collider_z(m, d) -> float | None:
    """`floor_scene.lowest_collider_z` (the floor excluded by body, not by name)."""
    zs = [float((d.geom_xpos[g] + _geom_local_points(m, g)
                 @ np.asarray(d.geom_xmat[g]).reshape(3, 3).T)[:, 2].min())
          for g in _asset_colliders(m)]
    return min(zs) if zs else None


def support_points(m, d, tol: float) -> np.ndarray:
    """`floor_scene.support_points`: collider points within ``tol`` of the floor."""
    out = []
    for g in _asset_colliders(m):
        p = d.geom_xpos[g] + _geom_local_points(m, g) @ np.asarray(d.geom_xmat[g]).reshape(3, 3).T
        out.append(p[p[:, 2] <= tol])
    return np.vstack(out) if any(len(p) for p in out) else np.empty((0, 3))


def support_state(m, d, tol: float) -> dict:
    """`probe_scenes.support_state` on :func:`support_points`."""
    from simsure.sim import probe_scenes as PS
    pts = support_points(m, d, tol)
    com = np.asarray(d.subtree_com[0], float)
    g = np.asarray(m.opt.gravity, float)
    z0 = float(pts[:, 2].mean()) if len(pts) else 0.0
    t = (com[2] - z0) / max(-g[2], 1e-9)
    proj = com[:2] + t * g[:2]
    poly = SG.hull_2d(pts[:, :2]) if len(pts) else np.empty((0, 2))
    margin = SG.polygon_margin(poly, proj) if len(poly) else float("-inf")
    return {"pts": pts, "com": com, "poly": poly, "margin": margin,
            "mass": float(m.body_subtreemass[0]), "com_height": float(com[2] - z0),
            "weakest_xy": (SG.weakest_direction(poly, proj) if len(poly) >= 2
                           else np.array([1.0, 0.0]))}


def _floor_contact_ids(m, v):
    n = int(v.ncon)
    if not n:
        return []
    g = np.asarray(v.contact.geom[:n])
    b = np.asarray(m.geom_bodyid)[g]
    # touching only: Newton also hands over speculative contacts up to `rigid_gap`
    # (dist > 0, up to several cm) that MuJoCo never reports; counted, points sliding
    # above the floor would read as slip on I2
    d = np.asarray(v.contact.dist[:n])
    return [i for i in range(n) if (b[i, 0] == 0) != (b[i, 1] == 0) and d[i] <= 0.0]


def floor_friction_effective(m, v) -> float | None:
    """`floor_scene.floor_friction_effective`: the sliding friction the solver applies at
    the floor contacts (Newton's mix, read off the converted contacts)."""
    ids = _floor_contact_ids(m, v)
    return max(float(v.contact.friction[i][0]) for i in ids) if ids else None


def floor_friction_range(m, v) -> tuple[float, float] | None:
    """`floor_scene.floor_friction_range`: (lowest, highest) floor contact friction."""
    ids = _floor_contact_ids(m, v)
    if not ids:
        return None
    mus = [float(v.contact.friction[i][0]) for i in ids]
    return min(mus), max(mus)


def floor_pen_now_mm(m, v) -> float:
    ids = _floor_contact_ids(m, v)
    return max([-float(v.contact.dist[i]) * 1000.0 for i in ids] + [0.0])


def contact_slip_speed(sim) -> float:
    """`rollouts.primitives.contact_slip_speed` on the free base."""
    m, v = sim.m, sim.view
    b = int(m.jnt_bodyid[sim.free_jid])
    a = int(m.jnt_dofadr[sim.free_jid])
    qv = np.asarray(v.qvel, float)
    lin = qv[a:a + 3]
    w = np.asarray(v.xmat[b]).reshape(3, 3) @ qv[a + 3:a + 6]
    x = np.asarray(v.xpos[b], float)
    best = 0.0
    for i in _floor_contact_ids(m, v):
        vp = lin + np.cross(w, np.asarray(v.contact.pos[i], float) - x)
        best = max(best, float(np.hypot(vp[0], vp[1])))
    return best


def leaf_on_floor(sim, bid: int) -> bool:
    """`probe_scenes.body_on_floor`."""
    m, v = sim.m, sim.view
    for i in _floor_contact_ids(m, v):
        g1, g2 = (int(x) for x in v.contact.geom[i])
        other = g2 if int(m.geom_bodyid[g1]) == 0 else g1
        if int(m.geom_bodyid[other]) == bid:
            return True
    return False


# --- the rollout loop (rollouts.monitor.run, stepping Newton) -------------------------
def run(sim, phases, *, free: bool, dropped: bool = False, target: dict | None = None,
        size_L: float | None = None, on_step=None):
    """`rollouts.monitor.run`: phases in order, `MetricRecorder` per segment, `FatalMonitor`
    online. ``phase.control(m, view, i)`` runs before each step."""
    from simsure.sim.rollouts import monitor
    from simsure.sim.records import MetricRecorder
    sim.m.opt.timestep = sim.dt
    v = sim.view
    fq = sim.free_qadr if free else None
    mon = monitor.FatalMonitor(sim.m, v, free_qadr=fq, dropped=dropped and fq is not None)
    rec = MetricRecorder(sim.m, base_body=sim.base_name, free_qadr=fq,
                         target_joint=target["jname"] if target else None, size_L=size_L)
    steps, stop = 0, False
    for ph in phases:
        if ph.when is not None and not ph.when():
            continue
        rec.mark(ph.name, seconds=ph.seconds, data=v)
        for i in range(int(round(ph.seconds / sim.dt))):
            if ph.control is not None:
                ph.control(sim.m, v, i)
            sim.step()
            steps += 1
            rec.capture(v)
            if mon.check(v) is not None:
                rec.set_fatal(mon.fatal)
                break
            if on_step is not None and on_step(i, v) is True:
                stop = True
                break
            if ph.until is not None and ph.until(sim.m, v, i):
                break
        if mon.fatal is not None or stop:
            break
    return monitor.Rollout(metrics=rec.metrics(), fatal=mon.fatal, steps=steps,
                      issues=[mon.fatal] if mon.fatal else [])


def settle(sim, seconds: float, *, dropped: bool, free: bool, on_step=None, size_L=None):
    from simsure.sim.rollouts import monitor
    ro = run(sim, [monitor.Phase("settle", seconds)], free=free, dropped=dropped,
             on_step=on_step, size_L=size_L)
    sim.sync()
    return ro


def settle_pinned(sim, seconds: float, *, dropped: bool, free: bool):
    """`rollouts.primitives.settle_pinned`: every hinge/slide pinned, settle, unpin, zero their
    velocities."""
    sim.pin(on=True)
    try:
        ro = settle(sim, seconds, dropped=dropped, free=free)
    finally:
        sim.pin(on=False)
    sim.zero_joint_vel()
    sim.sync()
    return ro


def _tilt_vec(angle_deg, direction_xy, g=T.GRAVITY):
    d = np.asarray(direction_xy, float)[:2]
    n = float(np.linalg.norm(d))
    d = d / n if n > 1e-12 else np.array([1.0, 0.0])
    a = np.radians(float(angle_deg))
    return g * np.array([np.sin(a) * d[0], np.sin(a) * d[1], -np.cos(a)])


def _up_wxyz(q):
    w, x, y, z = np.asarray(q, float) / (np.linalg.norm(q) + 1e-12)
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def tilt_ramp(sim, *, angles, dwell_s, direction_xy, margin_fn=None, slip_speed=None,
              phase="ramp", stop_on_event=True, size_L=None):
    """`rollouts.primitives.tilt_ramp`: gravity stepped through ``angles`` (eased over half a
    dwell); tipped = margin < 0 at a dwell end or lean > RAMP_FALL_DEG; slid = a floor
    contact point faster than ``slip_speed``."""
    from simsure.sim.rollouts import monitor
    angles = [float(a) for a in angles]
    n = max(1, int(round(dwell_s / sim.dt)))
    fq = sim.free_qadr
    v = sim.view
    p0 = np.array(v.qpos[fq:fq + 3])
    st = {"mode": None, "angle": None, "held": 0.0, "lean_max": 0.0, "slide": 0.0}
    up0 = _up_wxyz(v.qpos[fq + 3:fq + 7])
    g = np.asarray(sim.m.opt.gravity, float)
    a_prev = [float(np.degrees(np.arccos(np.clip(-g[2] / max(float(np.linalg.norm(g)),
                                                            1e-9), -1.0, 1.0))))]
    half = max(1, n // 2)

    def control(m, d, i):
        k, j = divmod(i, n)
        if k >= len(angles):
            return
        if j == 0 and k > 0:
            a_prev[0] = angles[k - 1]
        if j <= half:
            sim.gravity(_tilt_vec(a_prev[0] + (angles[k] - a_prev[0]) * j / half,
                                  direction_xy))

    def on_step(i, d):
        up = _up_wxyz(d.qpos[fq + 3:fq + 7])
        lean = float(np.degrees(np.arccos(np.clip(float(up @ up0), -1.0, 1.0))))
        st["lean_max"] = max(st["lean_max"], lean)
        if (i + 1) % n:
            if lean > T.RAMP_FALL_DEG and st["mode"] is None:
                st["mode"], st["angle"] = "tipped", angles[i // n]
                return stop_on_event
            return None
        a = angles[i // n]
        slide = float(np.linalg.norm(np.asarray(d.qpos[fq:fq + 2]) - p0[:2]))
        st["slide"] = max(st["slide"], slide)
        if st["mode"] is None:
            if margin_fn is not None and margin_fn() < 0.0:
                st["mode"], st["angle"] = "tipped", a
            elif slip_speed is not None and contact_slip_speed(sim) > slip_speed:
                st["mode"], st["angle"] = "slid", a
            else:
                st["held"] = a
            if st["mode"] is not None and stop_on_event:
                return True
        return None

    seconds = n * len(angles) * sim.dt
    try:
        ro = run(sim, [monitor.Phase(phase, seconds, control)], free=True, size_L=size_L,
                 on_step=on_step)
    finally:
        sim.gravity(_tilt_vec(0.0, (1.0, 0.0)))
    mode = st["mode"] or ("aborted" if ro.fatal else "held")
    ro.readings = {
        "mode": mode, "angle_deg": st["angle"],
        "tip_deg": st["angle"] if mode == "tipped" else None,
        "slip_deg": st["angle"] if mode == "slid" else None,
        "held_deg": st["held"], "max_deg": angles[-1] if angles else 0.0,
        "dwell_s": round(n * sim.dt, 4), "lean_max_deg": round(st["lean_max"], 2),
        "slide_m": round(st["slide"], 4),
        "direction_xy": [round(float(x), 4) for x in np.asarray(direction_xy, float)[:2]]}
    sim.sync()
    return ro


# --- G1, G6, I2, N5: the floor battery ------------------------------------------------
def floor_battery(sim, support: str, info: dict | None = None) -> dict:
    """`rollouts.battery.floor_battery` on a Newton floor scene (free base, ground plane at
    FLOOR_FRICTION): settle, wheel detection (`wheels.detect` on the model view, the
    settled pose), the roll diagnostic for wheeled objects, the ramp. ``info`` is the
    asset's convert_info (target joint, spinner flag) as `wheels.detect` reads it."""
    from simsure.sim import floor_scene
    from simsure.sim import wheels as W
    from simsure.sim import probe_scenes as PS
    from simsure.sim.rollouts import protocol
    sim.pin(on=True)
    ro = settle(sim, floor_scene.SETTLE_SECONDS, dropped=True, free=True)
    met = next(m for m in ro.metrics if m.get("phase") == "settle")
    g1 = protocol.g1_reading(met)
    g1["metrics"] = met
    settle_pen = protocol.floor_pen_end_mm(met)
    L = float(met.get("size_L") or 0.0)
    out = {"G1": g1}
    n5 = {"ok": True, "gate": "N5", "diagnostic": True, "source": "settle+ramp",
          "settle_floor_pen_mm": PS._r(settle_pen, 1)}
    if ro.fatal is not None:
        out["G6"] = {"ok": True, "passed": False, "reason": "settle aborted",
                     "fatal": ro.fatal, "support": support, "gate": "G6"}
        out["I2"] = {"ok": True, "gate": "I2", "passed": None,
                     "reason": "settle aborted", "fatal": ro.fatal}
        out["N5"] = {**n5, "fatal": ro.fatal, "tunnelled": None, "sank": None,
                     "passed": False}
        sim.pin(on=False)
        return out

    sim.sync()
    wh = W.detect(sim.m, sim.d, info or {})
    # scale contacts, re-pin at the new dt, re-settle at 0 deg
    dt0 = sim.dt
    sim.dt = T.ramp_dt(L, dt0)
    tc = T.solref_tc(L, sim.dt)
    sim.contact_solref(tc)
    scale = {"dt": sim.dt, "dt_model": dt0, "solref_tc": round(tc, 6), "size_L": round(L, 4)}
    sim.pin(on=True)
    q0 = np.array(sim.view.qpos)
    zmin = {"z": np.inf}

    def rest(phase):
        return tilt_ramp(sim, angles=[0.0], dwell_s=T.RAMP_REST_S, direction_xy=(1.0, 0.0),
                         phase=phase, stop_on_event=False, size_L=L)

    phases = [rest("ramp_rest")]
    # roll (wheeled only; diagnostic): wheels and swivels unpinned on a ROLL_DEG slope
    roll = None
    if wh["status"] == "wheels":
        names = set(wh["wheel_joints"] + wh["swivel_joints"])
        free_rows = [r for r in sim.hs if r["jname"] in names]
        wrows = [r for r in sim.hs if r["jname"] in set(wh["wheel_joints"])]
        sim.pin(free_rows, on=False)
        sim.sync()
        rdir = W.roll_direction(sim.m, sim.d, wh["wheel_joints"])
        wq0 = {r["jname"]: float(sim.view.qpos[r["qadr"]]) for r in wrows}
        r_ = tilt_ramp(sim, angles=[T.ROLL_DEG], dwell_s=T.ROLL_SECONDS, direction_xy=rdir,
                       phase="roll", stop_on_event=False, size_L=L)
        phases.append(r_)
        turned = max([abs(float(sim.view.qpos[r["qadr"]]) - wq0[r["jname"]]) for r in wrows],
                     default=0.0)
        travel = float(r_.readings["slide_m"])
        roll = {"slope_deg": T.ROLL_DEG, "seconds": T.ROLL_SECONDS,
                "direction_xy": r_.readings["direction_xy"],
                "travel_m": round(travel, 4), "need_m": round(T.ROLL_MIN_FRAC * L, 4),
                "wheel_turn_rad": round(turned, 3),
                "lean_max_deg": r_.readings["lean_max_deg"], "fatal": r_.fatal,
                "diagnostic": True,
                "passed": bool(r_.fatal is None and travel >= T.ROLL_MIN_FRAC * L
                               and r_.readings["lean_max_deg"] < T.TILT_FAIL_DEG)}
        sim.pin(free_rows, on=True)
        if r_.fatal is None:
            phases.append(rest("roll_rest"))
    tol = T.SUPPORT_TOL_FRAC * L
    fatal = next((p.fatal for p in phases if p.fatal is not None), None)
    st = support_state(sim.m, sim.d, tol)
    margin = None if not np.isfinite(st["margin"]) else float(st["margin"])
    analytic = SG.analytic_tip_deg(margin, st["com_height"])
    mu = floor_friction_effective(sim.m, sim.view)
    mu_range = floor_friction_range(sim.m, sim.view)
    band = PS._friction_band(mu_range, sim.m.opt.cone)
    ramp = None
    if fatal is None and len(st["poly"]) >= 3 and margin is not None and margin > 0:
        top = max(analytic or 0.0, band[1] if band else 0.0) + T.RAMP_PAST_DEG
        angles = T.ramp_angles(min(T.RAMP_MAX_DEG, top))

        def margin_fn():
            sim.sync()
            z = lowest_collider_z(sim.m, sim.d)
            if z is not None:
                zmin["z"] = min(zmin["z"], z)
            return support_state(sim.m, sim.d, tol)["margin"]

        ramp = tilt_ramp(sim, angles=angles, dwell_s=T.ramp_dwell_s(st["com_height"]),
                         direction_xy=st["weakest_xy"], margin_fn=margin_fn,
                         slip_speed=T.RAMP_SLIP_SPEED_NORM * np.sqrt(T.GRAVITY * L),
                         size_L=L)
        phases.append(ramp)
        fatal = ramp.fatal
    rr = ramp.readings if ramp is not None else {}
    measured = rr.get("tip_deg")
    tip = analytic if analytic is not None else measured
    mounted = support in T.MOUNTED_SUPPORT
    wheeled = wh["status"] == "wheels"
    thr = (None if mounted else
           T.TIP_MIN_DEG["floor"] if wheeled else T.TIP_MIN_DEG.get(support,
                                                                  T.TIP_MIN_DEG["floor"]))
    if mounted:
        passed, why = None, "mounted: no tip question"
    elif fatal is not None:
        passed, why = False, "ramp aborted"
    elif len(st["poly"]) < 3:
        passed, why = False, "no support polygon"
    elif margin is None or margin <= 0:
        passed, why = False, "CoM outside its support"
    else:
        passed, why = bool(tip is not None and tip >= thr), None
    leaf_drift = max([abs(float(sim.view.qpos[r["qadr"]] - q0[r["qadr"]])) for r in sim.hs]
                     + [0.0])
    g6 = {"ok": True, "gate": "G6", "reading": "critical_tilt_deg",
          "tip_deg": PS._r(tip), "critical_tilt_deg": PS._r(tip), "min_tip_deg": thr,
          "support": support, "analytic_tip_deg": analytic, "ramp_tip_deg": measured,
          "ramp_mode": rr.get("mode"), "ramp_held_deg": rr.get("held_deg"),
          "ramp_lean_max_deg": rr.get("lean_max_deg"),
          "ramp_agrees": (None if analytic is None or measured is None
                          else bool(abs(measured - analytic) <= T.RAMP_STEP_DEG + 1.0)),
          "margin_m": None if margin is None else round(margin, 4),
          "com_over_support": bool(margin is not None and margin > 0),
          "com_height_m": round(st["com_height"], 4),
          "support_vertices": int(len(st["poly"])),
          "support_area_m2": round(SG._poly_area(st["poly"]), 5),
          "support_tol_m": round(tol, 5), "total_mass_kg": round(st["mass"], 4),
          "direction_xy": rr.get("direction_xy"), "dwell_s": rr.get("dwell_s"),
          "leaf_drift": round(leaf_drift, 4), "scale": scale,
          "wheels": {**{k: wh.get(k) for k in ("status", "wheel_joints", "swivel_joints",
                                              "fused_hulls", "vlm_mobility")},
                     "roll": roll if roll is not None else (
                         {"n/a": "wheels fused: fewer than two can turn"}
                         if wh["status"] == "wheels_fused" else None),
                     "parked": wheeled},
          "fatal": fatal, "passed": passed,
          "metrics": [m for p in phases for m in p.metrics]}
    if why:
        g6["reason"] = why
    out["G6"] = g6
    slip, mode = rr.get("slip_deg"), rr.get("mode")
    i2 = {"ok": True, "gate": "I2", "reading": "slip_onset_deg", "slip_deg": slip,
          "mu_effective": mu, "mu_min": None if mu_range is None else mu_range[0],
          "cone": "elliptic" if sim.m.opt.cone else "pyramidal",
          "friction_band_deg": None if band is None else [PS._r(band[0]), PS._r(band[1])],
          "mode": mode, "held_deg": rr.get("held_deg"), "max_deg": rr.get("max_deg")}
    if ramp is None:
        i2["n/a"] = (f"no ramp: {why or 'object not standing'}"
                     + (" (G6 fails it)" if passed is False else ""))
    elif band is None or ramp.fatal is not None:
        i2["passed"] = None
        i2["reason"] = "no floor contact" if band is None else "ramp aborted (N5 carries it)"
    else:
        i2["tip_deg"] = rr.get("tip_deg")
        i2["verdict"] = RDG.i2_verdict(mode, slip, rr.get("held_deg"), rr.get("tip_deg"), band)
        i2["tol_deg"] = T.I2_SLIP_TOL_DEG
        i2["passed"] = i2["verdict"] == "consistent"
    out["I2"] = i2
    pen = max([settle_pen] + [protocol.floor_pen_max_mm(m) for p in phases for m in p.metrics])
    zfin = lowest_collider_z(sim.m, sim.d)
    zlow = min(zmin["z"], zfin if zfin is not None else np.inf)
    tunnelled = bool(np.isfinite(zlow) and zlow < -T.n5_tunnel_m(L))
    sank = bool(pen > T.n5_sink_mm(L))
    n5.update(floor_pen_mm=PS._r(pen, 1),
              lowest_z_m=None if not np.isfinite(zlow) else round(float(zlow), 4),
              tunnelled=tunnelled, sank=sank, fatal=fatal,
              sink_limit_mm=round(T.n5_sink_mm(L), 1),
              tunnel_limit_m=round(T.n5_tunnel_m(L), 4),
              passed=not (tunnelled or sank or fatal is not None))
    out["N5"] = n5
    sim.pin(on=False)
    sim.dt = dt0
    return out


# --- A3: the welded settle ------------------------------------------------------------
def a3_settle(sim, *, roles: dict | None = None, exempt: dict | None = None,
              weld: dict | None = None) -> dict:
    """`a3_settle._settle`: base welded, every joint free, SETTLE_SECONDS; per joint drift,
    creep and motion (which way it went, whether it fell)."""
    # A mounted object comes in as the mount scene (Sim built with `mount_planes` and
    # `parent_f`): the wall/ceiling planes stop a leaf going into the mount, and the
    # base weld's peak load over the settle is N6 (`mount.WeldLoad`, ``weld`` out).
    # Known gap, not a hack: MuJoCo-Warp has no noslip, so leaves held only by
    # frictionloss can creep here where MuJoCo (noslip_iterations=10) holds them.
    from simsure.core import readings as S
    from simsure.sim import a3_settle as A3S
    m = sim.m
    exempt = dict(exempt or {})
    roles = dict(roles or {})
    q0 = np.array(sim.view.qpos)
    rows = sim.hs
    qadr = np.array([r["qadr"] for r in rows], int)
    dt = sim.dt
    fit_from = int(round(A3S.SETTLE_SECONDS / dt)) - max(int(round(T.A3_CREEP_FIT_S / dt)), 3)
    every = max(1, int(round(1.0 / (S.A3_SAMPLE_HZ * dt))))
    ts, qs, ta, qa = [], [], [0.0], [q0[qadr].copy()]
    sim.sync()
    # potential energy and the gravity bias at the start (velocities are zero there)
    pe0, bias0 = float(sim.d.energy[0]), sim.d.gravity_bias()

    load = {"peak": 0.0, "end": 0.0}

    def step(i, d):
        if weld is not None:
            f = sim.weld_force()
            if f is not None:
                load["end"] = f
                load["peak"] = max(load["peak"], f)
        if i >= fit_from:
            ts.append((i + 1) * dt)
            qs.append(np.array(d.qpos)[qadr].copy())
        if (i + 1) % every == 0:
            ta.append((i + 1) * dt)
            qa.append(np.array(d.qpos)[qadr].copy())

    ro = settle(sim, A3S.SETTLE_SECONDS, dropped=False, free=False, on_step=step)
    pe1 = float(sim.d.energy[0])
    if weld is not None:
        from simsure.sim import mount as MT
        mg = float(np.sum(m.body_mass[1:])) * float(np.linalg.norm(m.opt.gravity))
        if sim.weld_force() is None or mg <= 0:
            weld.update({"n/a": "no weld wrench (Sim built without parent_f)"})
        else:
            r_ = load["peak"] / mg
            weld.update({"gate": "N6", "diagnostic": True, "peak_load_mg": round(r_, 3),
                         "end_load_mg": round(load["end"] / mg, 3), "k": MT.WELD_LOAD_K,
                         "passed": bool(r_ <= MT.WELD_LOAD_K), "source": "body_parent_f"})
    exploded = ro.fatal is not None
    qv = np.asarray(sim.view.qvel)
    final_speed = float(np.max(np.abs(qv))) if m.nv else 0.0
    q1 = np.asarray(sim.view.qpos)
    drift, max_drift, worst_joint, worst_ratio, any_ratio = {}, 0.0, None, 0.0, 0.0
    for r in rows:
        d = abs(float(q1[r["qadr"]] - q0[r["qadr"]]))
        nm = r["jname"]
        drift[nm] = d
        ratio = d / S._drift_thresh(m.jnt_type[r["jid"]])
        any_ratio = max(any_ratio, ratio)
        if nm in exempt:
            continue
        if ratio > worst_ratio:
            worst_ratio, max_drift, worst_joint = ratio, d, nm
    auto_opens = worst_ratio > 1.0
    names = [r["jname"] for r in rows]
    creep = {"creep_ratio": None, "creep_joint": None, "creep_rate": None}
    if not exploded and rows:
        creep = S.creep_reading(
            ts, np.array(qs).reshape(len(qs), len(rows)), q0[qadr],
            [(r["lo"], r["hi"]) if r["limited"] else (np.nan, np.nan) for r in rows],
            [S._drift_thresh(m.jnt_type[r["jid"]]) for r in rows],
            [nm in exempt for nm in names], A3S.SETTLE_SECONDS)
        if creep["creep_joint"] is not None:
            creep["creep_joint"] = names[creep["creep_joint"]]
    creeps = (not auto_opens) and (creep["creep_ratio"] or 0.0) > 1.0
    motion = {}
    QA = np.array(qa).reshape(len(qa), len(rows)) if rows else None
    for k, r in enumerate(rows):
        nm = r["jname"]
        bar = S._drift_thresh(m.jnt_type[r["jid"]])
        if drift.get(nm, 0.0) <= 0.5 * bar and nm != creep.get("creep_joint"):
            continue
        lo, hi = (r["lo"], r["hi"]) if r["limited"] else (None, None)
        sg = S.open_sign(float(q0[r["qadr"]]), lo, hi)
        motion[nm] = S.a3_motion(
            ta, QA[:, k], float(q0[r["qadr"]]), lo, hi, bar, role=roles.get(nm),
            tau_open=None if sg is None else float(-bias0[r["dadr"]] * sg),
            frictionloss=float(sim._jf0[r["ndof"]]), d_pe=pe1 - pe0,
            window_s=A3S.SETTLE_SECONDS)
        motion[nm]["case"] = S.a3_case(motion[nm])
    return {"exploded": exploded, "fatal": ro.fatal, "final_speed": final_speed,
            "settled": (not exploded) and final_speed < A3S.SETTLE_VEL_THRESH,
            "window_s": A3S.SETTLE_SECONDS, "max_joint_drift": max_drift,
            "max_drift_ratio": round(worst_ratio, 3), "worst_drift_joint": worst_joint,
            "joint_drift": {k: round(v, 4) for k, v in drift.items()},
            "auto_opens": bool(auto_opens), **creep,
            "creep_horizon_s": T.A3_CREEP_HORIZON_S, "auto_opens_creep": bool(creeps),
            "auto_opens_any": bool(any_ratio > 1.0), "exempt_joints": exempt,
            "metrics": next((x for x in ro.metrics if x.get("phase") == "settle"), None),
            "motion": motion, "pe_J": [round(pe0, 6), round(pe1, 6)]}


# --- drives: A6b / A8b / A5 -----------------------------------------------------------
def drive(sim, R, *, effort: float, sign: float, q_rest: float, free: bool,
          full: bool = True, lock_others: bool = True, on_step=None):
    """`rollouts.primitives.drive` at the DOF: the velocity-limited servo, phases open / hold /
    return / settle. Other hinges/slides are pinned (`lock_others`; MuJoCo's drive gives
    them a zero-width range, here a frictionloss pin as `settle_pinned` uses). ``M_jj``
    is read once at the start pose: with the others pinned the driven subtree is one
    rigid body, whose inertia about its own axis does not depend on q or the base."""
    from simsure.sim.rollouts import monitor
    from simsure.sim.mj_compat import mass_diag
    from simsure.sim.records import model_size_L
    qadr, dadr = R["qadr"], R["dadr"]
    lo, hi = R["lo"], R["hi"]
    q0 = float(q_rest)
    sign = 1.0 if sign > 0 else -1.0
    avail = abs((hi if sign > 0 else lo) - q0)
    sim.sync()
    L0 = model_size_L(sim.m, sim.d)
    Mjj = mass_diag(sim.m, sim.d, dadr)
    others = [r for r in sim.hs if r["jid"] != R["jid"]]
    if lock_others and others:
        sim.pin(others, on=True)
    vmax = max(avail, 1e-9) / T.DRIVE_OPEN_TIME_S
    # handle (A6/A8): ``effort`` is newtons at the handle point, applied along the
    # point's Jacobian column; the limit is force x current arm (`PS._actuator`)
    handle = R.get("actuate_dof", True) is False
    e_lim = float(effort)
    tol = T.DRIVE_REACH_FRAC * avail
    q_hold = q0 + sign * T.DRIVE_HOLD_FRAC * avail
    dt = sim.dt

    def servo(goal):
        acc = {"I": 0.0}

        def control(m, d, i):
            if i == 0:
                acc["I"] = 0.0
            lim = e_lim
            if handle:
                p, c = sim.handle_col(R)
                n2 = float(c @ c)
                lim = e_lim * float(np.sqrt(n2))
            err = float(np.clip((goal - d.qpos[qadr]) / T.DRIVE_TAU_S, -vmax, vmax)
                        - d.qvel[dadr])
            acc["I"] = float(np.clip(acc["I"] + lim / (vmax * T.DRIVE_RAMP_S) * err * dt,
                                     -lim, lim))
            u = float(np.clip(Mjj * err / T.DRIVE_TAU_V_S + acc["I"], -lim, lim))
            if handle:
                sim.handle_force(R, c * (u / n2) if n2 > 1e-18 else None, p)
            else:
                sim.effort([(R, u)])
        return control

    def off(m, d, i):
        if i == 0:
            sim.effort(None)
            if handle:
                sim.handle_force(R)

    st = {"peak": 0.0, "back": 0.0, "lean": 0.0, "slide": 0.0}
    fq = sim.free_qadr if free else None
    if fq is not None:
        v = sim.view
        up0, xy0 = _up_wxyz(v.qpos[fq + 3:fq + 7]), np.array(v.qpos[fq:fq + 2])

    def hook(i, d):
        x = (float(d.qpos[qadr]) - q0) * sign
        st["peak"], st["back"] = max(st["peak"], x), max(st["back"], -x)
        if fq is not None:
            c = float(np.clip(_up_wxyz(d.qpos[fq + 3:fq + 7]) @ up0, -1.0, 1.0))
            st["lean"] = max(st["lean"], float(np.degrees(np.arccos(c))))
            st["slide"] = max(st["slide"], float(np.linalg.norm(
                np.asarray(d.qpos[fq:fq + 2]) - xy0)))
        if on_step is not None:
            on_step(i, d)

    opened = lambda: st["peak"] >= T.OPEN_FRAC * avail        # noqa: E731
    go_on = lambda: full and opened()                          # noqa: E731
    phases = [
        monitor.Phase("open", T.DRIVE_OPEN_S, servo(q_hold),
                 until=lambda m, d, i: abs(d.qpos[qadr] - q_hold) <= tol),
        monitor.Phase("hold", T.DRIVE_HOLD_S, servo(q_hold), when=go_on),
        monitor.Phase("return", T.DRIVE_RETURN_S, servo(q0), when=go_on,
                 until=lambda m, d, i: (abs(d.qpos[qadr] - q0) <= tol
                                        and abs(d.qvel[dadr]) <= T.DRIVE_REACH_FRAC * vmax)),
        monitor.Phase("settle", T.DRIVE_SETTLE_S, off, when=go_on)]
    try:
        ro = run(sim, phases, free=free, target=R, size_L=L0, on_step=hook)
    finally:
        sim.effort(None)
        if handle:
            sim.handle_force(R)
        if lock_others and others:
            sim.pin(others, on=False)
    sim.sync()
    v = sim.view
    ro.extra = {"joint": R["jname"], "sign": sign, "q_rest": q0, "avail": avail,
                "range": [lo, hi], "vmax": vmax, "travel_peak": st["peak"],
                "travel_back": st["back"], "q_end": float(v.qpos[qadr]), "size_L0": L0,
                "size_L_end": model_size_L(sim.m, sim.d), "dt": dt}
    if fq is not None:
        ro.extra.update(max_lean_deg=st["lean"], max_slide_m=st["slide"],
                        end_lean_deg=float(np.degrees(np.arccos(np.clip(
                            _up_wxyz(v.qpos[fq + 3:fq + 7]) @ up0, -1.0, 1.0)))),
                        end_slide_m=float(np.linalg.norm(np.asarray(v.qpos[fq:fq + 2]) - xy0)))
    return ro


def open_and_return(sim, R, force: float, q_rest: float, *, free: bool, on_step=None,
                    on_rewind=None, lock_others: bool = True) -> dict:
    """`rollouts.protocol.open_and_return` (no `try_both_directions`: `opens_flipped` is a
    diagnostic and never decides a gate)."""
    from simsure.sim import probe_scenes as PS
    from simsure.sim.rollouts import protocol
    span = float(R["hi"] - R["lo"])
    sim.sync()
    floor = PS.degenerate_floor(sim.m, sim.d, R)
    degenerate = span < floor
    small = (not degenerate) and span < (PS.DEGENERATE_HINGE_RAD if R["jtype"] == "hinge"
                                         else PS.DEGENERATE_SLIDE_M)
    s0 = sim.snapshot()
    kw = dict(effort=force, q_rest=q_rest, free=free, on_step=on_step,
              lock_others=lock_others)

    def rewind():
        sim.restore(s0)
        if on_rewind is not None:
            on_rewind()

    primary = 1.0 if R["hi"] - q_rest >= q_rest - R["lo"] else -1.0
    ro = drive(sim, R, sign=primary, **kw)
    rd, direction, retried = protocol.drive_reading(ro), "primary", False
    other = (q_rest - R["lo"]) if primary > 0 else (R["hi"] - q_rest)
    if not rd["opened"] and not rd["diverged"] \
            and other >= max(floor, T.REVERSE_MIN_SPAN_FRAC * span):
        rewind()
        ro2 = drive(sim, R, sign=-primary, **kw)
        rd2, retried = protocol.drive_reading(ro2), True
        if rd2["opened"] or rd2["open_fraction"] > rd["open_fraction"]:
            ro, rd, direction = ro2, rd2, "reversed"
    opened = bool(rd["opened"] and not degenerate)
    outcome = ("degenerate" if degenerate else "diverged" if rd["diverged"]
               else ("opened" if rd["clean"] else "opened_unclean") if opened else "stuck")
    return {"q_rest": q_rest, "avail": float(rd["avail"]), "peak": float(rd["peak"]),
            "open_fraction": float(rd["open_fraction"]), "opened": opened,
            "outcome": outcome, "stuck": outcome == "stuck",
            "degenerate_range": bool(degenerate), "small_travel": bool(small),
            "span": span, "degenerate_floor": round(floor, 5),
            "direction": direction, "direction_retried": retried,
            "axis_flipped": False, "flip_recovered": False, "opens_flipped": None,
            "declared_direction": None, "opposite_travel": None,
            "travel_back": rd["travel_back"], "q_end": float(rd["q_end"]),
            "returned": rd["returned"], "simulatable": rd["clean"],
            "diverged": rd["diverged"], "fatal": rd["fatal"],
            "qacc_sustained_s": rd["qacc_sustained_s"], "settled": rd["settled"],
            "pen_growth_mm": rd["pen_growth_mm"], "pen_growth_pair": rd["pen_growth_pair"],
            "a4": rd["a4"], "n1": rd["n1"], "gates": rd["gates"],
            **{k: rd[k] for k in ("max_lean_deg", "max_slide_m", "end_lean_deg",
                                  "end_slide_m") if k in rd},
            "metrics": ro.metrics}


def _torque_ref(sim, R) -> dict:
    from simsure.sim import probe_scenes as PS
    sim.sync()
    return PS.torque_reference(sim.m, sim.d, R)


def a6b(sim, R, *, ks=None) -> dict:
    """`force_probe.probe_dof`: welded base, pinned settle (DT_SETTLE), then the k sweep
    at the DOF, every rung from the same settled pose."""
    from simsure.sim import probe_scenes as PS
    from simsure.sim.rollouts import protocol
    ks = protocol.K_SWEEP if ks is None else ks
    settle_pinned(sim, PS.DT_SETTLE, dropped=False, free=False)
    ref = _torque_ref(sim, R)
    q_rest = float(sim.view.qpos[R["qadr"]])
    start = sim.snapshot()
    out = {"gate": "A6b", "joint": R["jname"], "joint_type": R["jtype"],
           "range": [R["lo"], R["hi"]], "leaf_mass_kg": round(ref["leaf_mass_kg"], 3),
           **PS.torque_fields(ref, applied=False), "k_max": float(max(ks)),
           "k_sweep": [float(x) for x in ks]}
    if ref["tau_ref"] <= 0.0:
        out.update(verdict=T.A6B_NA, k_open=None, k_diverged=None, margin_k=None,
                   opened=None, articulates_dof=None, trials=[],
                   na_reason=("leaf_mass_unmeasurable" if ref["leaf_mass_kg"] <= 0.0
                              else "zero_reference_torque"))
        return out

    def trial(k, last):
        sim.restore(start)
        res = open_and_return(sim, R, float(k) * ref["tau_ref"], q_rest, free=False)
        return {"k": round(float(k), 4), "torque_Nm": round(float(k) * ref["tau_ref"], 4),
                **protocol.drive_fields(res)}

    sw = protocol.k_sweep(trial, ks)
    out.update(protocol.sweep_fields(sw), articulates_dof=sw["verdict"] == T.A6B_OPENS)
    return out


def a8b(sim, R, *, support: str, ks=None) -> dict:
    """`freebase_probe.probe_freebase_dof`: free base on the floor, pinned landing
    (SETTLE_SECONDS), the k sweep at the DOF; a clean open that tipped (unless `loose`)
    or skated the carcass is `carcass_moved`."""
    from simsure.sim import floor_scene
    from simsure.sim import probe_scenes as PS
    from simsure.sim.rollouts import protocol
    from simsure.sim.records import model_size_L
    ks = protocol.K_SWEEP if ks is None else ks
    tip_excused = support == "loose"
    out = {"gate": "A8b", "joint": R["jname"], "k_max": float(max(ks)),
           "k_sweep": [float(x) for x in ks], "support": support,
           "tip_excused": tip_excused}
    st = settle_pinned(sim, floor_scene.SETTLE_SECONDS, dropped=False, free=True)
    fq = sim.free_qadr
    sim.sync()
    skate_m = T.a8_skate_m(model_size_L(sim.m, sim.d))
    settle = {"exploded": st.fatal is not None,
              "tilt_deg": round(floor_scene.tilt_deg(np.asarray(sim.view.qpos[fq + 3:fq + 7])), 1),
              "floor_pen_mm": round(floor_pen_now_mm(sim.m, sim.view), 1),
              "n_floor_contacts": len(_floor_contact_ids(sim.m, sim.view))}
    ref = _torque_ref(sim, R)
    q_rest = float(sim.view.qpos[R["qadr"]])
    start = sim.snapshot()
    if ref["tau_ref"] <= 0.0:
        why = "leaf_mass_unmeasurable" if ref["leaf_mass_kg"] <= 0.0 else "zero_reference_torque"
        out.update(verdict="n/a", k_open=None, k_diverged=None, k_carcass_moved=None,
                   margin_k=None, opened=None, articulates_free_dof=None, trials=[],
                   na_reason=why, **{"n/a": why})
        return out
    runs = {}

    def trial(k, last):
        sim.restore(start)
        floor = {"steps": 0, "on": 0}

        def on_step(_i, d):
            floor["steps"] += 1
            floor["on"] += leaf_on_floor(sim, R["hbody"])

        res = open_and_return(sim, R, float(k) * ref["tau_ref"], q_rest, free=True,
                              on_step=on_step,
                              on_rewind=lambda: floor.update(steps=0, on=0))
        tipped = bool(res["max_lean_deg"] > floor_scene.TILT_FAIL_DEG)
        skated = bool(res["max_slide_m"] > skate_m)
        frac = floor["on"] / max(floor["steps"], 1)
        run_ = {"settle": settle, "drive": "dof", "force_N": round(float(k) * ref["tau_ref"], 2),
                "force_law": "torque", "force_law_status": "ok", "force_k": round(float(k), 4),
                **PS.torque_fields({**ref, "torque_Nm": float(k) * ref["tau_ref"]}),
                "leaf_mass_kg": round(float(ref["leaf_mass_kg"]), 6),
                **protocol.drive_fields(res),
                "max_lean_deg": round(res["max_lean_deg"], 1),
                "end_lean_deg": round(res["end_lean_deg"], 1),
                "max_slide_m": round(res["max_slide_m"], 3),
                "end_slide_m": round(res["end_slide_m"], 3),
                "tipped": tipped, "skated": skated, "skate_m": round(skate_m, 4),
                "leaf_on_floor_frac": round(frac, 3),
                "floor_blocked": bool(frac > 0.5 and not res["opened"]
                                      and not res["degenerate_range"]),
                "range_too_small": bool(res["degenerate_range"])}
        runs[k] = run_
        return {"k": k, "torque_Nm": run_.get("torque_applied_Nm"), **run_}

    sw = protocol.k_sweep(trial, ks, still=lambda t: not ((t["tipped"] and not tip_excused)
                                                    or t["skated"]))
    win = runs.get((sw["win"] or {}).get("k"), {})
    k_moved = sw["k"]["moved"]
    out.update({k: v for k, v in win.items() if k != "metrics"}, **protocol.sweep_fields(sw),
               k_carcass_moved=None if k_moved is None else round(k_moved, 4),
               articulates_free_dof=sw["verdict"] == T.A6B_OPENS)
    return out


def _handle_row(sim, R, info: dict) -> dict:
    """`probe_scenes._resolve`'s handle fields on this model: the handle geom named by
    convert_info (matched by suffix: Newton prefixes the USD path), else the free edge
    (the leaf geom farthest from the axis). Drive at the handle, not the DOF."""
    m = sim.m
    R = dict(R, actuate_dof=False, hgeom=-1, fallback_local=None)
    hg = info.get("handle_geom")
    if hg:
        for g in range(m.ngeom):
            n = MP.id2name(m, MP.OBJ_GEOM, g) or ""
            if n == hg or n.endswith("_" + hg) or n.endswith("/" + hg):
                R["hgeom"], R["hbody"] = g, int(m.geom_bodyid[g])
                break
    if R["hgeom"] < 0:
        anchor = np.asarray(m.jnt_pos[R["jid"]], float)
        axis = np.asarray(m.jnt_axis[R["jid"]], float)
        axis = axis / (np.linalg.norm(axis) or 1.0)
        best, best_d = None, -1.0
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != R["hbody"]:
                continue
            q = np.asarray(m.geom_pos[g], float)
            r = (q - anchor) - np.dot(q - anchor, axis) * axis
            if float(np.linalg.norm(r)) > best_d:
                best, best_d = q, float(np.linalg.norm(r))
        if best is not None and best_d > 1e-4:
            R["fallback_local"] = best
    return R


def handle_pull(sim, R, info: dict, *, free: bool, support: str | None = None) -> dict:
    """**A6** (welded, `force_probe.probe`) / **A8** (free base on the floor,
    `freebase_probe.probe_freebase`'s primary pull): the torque-law force at the handle
    rim, one drive with the direction retry. Diagnostic: no verdict reads either."""
    from simsure.sim import floor_scene
    from simsure.sim import probe_scenes as PS
    from simsure.sim.records import model_size_L
    gate = "A8" if free else "A6"
    if free:
        st = settle_pinned(sim, floor_scene.SETTLE_SECONDS, dropped=False, free=True)
    else:
        st = settle_pinned(sim, PS.DT_SETTLE, dropped=False, free=False)
    sim.sync()
    R = _handle_row(sim, R, info)
    q_rest = float(sim.view.qpos[R["qadr"]])
    PS.setup_pull(sim.m, sim.d, R)
    pf = PS.pull_force(sim.m, sim.d, R)
    head = {"gate": gate, "diagnostic": True, **PS.pull_fields(info, R),
            "force_law": "torque", "settle_fatal": st.fatal}
    key = "articulates_free" if free else "articulates"
    if pf["na_reason"] is not None:
        return {**head, "n/a": pf["na_reason"], "na_reason": pf["na_reason"], key: None,
                **PS.torque_fields(pf["torque"], applied=False)}
    skate_m = T.a8_skate_m(model_size_L(sim.m, sim.d)) if free else None
    res = open_and_return(sim, R, float(pf["force"]), q_rest, free=free)
    out = {**head, "force_N": round(float(pf["force"]), 3),
           "leaf_mass_kg": round(float(pf["m_leaf"]), 6), **PS.torque_fields(pf["torque"]),
           **{k: res[k] for k in ("outcome", "opened", "open_fraction", "peak", "avail",
                                  "direction", "returned", "simulatable", "fatal")}}
    ok = bool(res["opened"] and res["simulatable"])
    if free:
        tip_excused = support == "loose"
        tipped = bool(res.get("max_lean_deg", 0.0) > floor_scene.TILT_FAIL_DEG)
        skated = bool(res.get("max_slide_m", 0.0) > skate_m)
        moved = (tipped and not tip_excused) or skated
        out.update(base="free", max_lean_deg=round(float(res.get("max_lean_deg", 0.0)), 2),
                   max_slide_m=round(float(res.get("max_slide_m", 0.0)), 4),
                   skate_m=round(skate_m, 4), tipped=tipped, skated=skated,
                   tip_excused=tip_excused, articulates_free=ok and not moved,
                   articulates_free_soft=ok and moved,
                   ported="primary pull only (no tip retest, alt rest poses or mirror)")
    else:
        out["articulates"] = ok
    return out


def a5(make_welded, rows: list[dict], opened: dict, exempt: dict | None = None) -> dict:
    """`perjoint.isolation`: each joint that opened alone is driven with the others free
    (welded base, effort = its own k_open, else the top rung); the others' excursions,
    net of their drift in one undriven settle as long as a full drive."""
    from simsure.sim import probe_scenes as PS
    from simsure.sim.rollouts import primitives, protocol
    if len(rows) < 2:
        return {"n/a": "single joint"}
    exempt = dict(exempt or {})
    sim = make_welded()
    settle_pinned(sim, PS.DT_SETTLE, dropped=False, free=False)
    start = sim.snapshot()
    base = primitives.JointWatch()
    base.bind(sim.m, sim.view, None)
    settle(sim, T.DRIVE_OPEN_S + T.DRIVE_HOLD_S + T.DRIVE_RETURN_S + T.DRIVE_SETTLE_S,
           dropped=False, free=False, on_step=base)
    out, per = {}, {}
    for r in rows:
        name = r["jname"]
        if not opened.get(name):
            per[name] = {"n/a": "joint does not open alone"}
            continue
        w = primitives.JointWatch()
        res, k = None, None
        for k in dict.fromkeys(x for x in (opened[name].get("k_open"), max(protocol.K_SWEEP)) if x):
            sim.restore(start)
            ref = _torque_ref(sim, r)
            w.bind(sim.m, sim.view, name)
            res = open_and_return(sim, r, float(k) * ref["tau_ref"],
                                  float(sim.view.qpos[r["qadr"]]), free=False,
                                  on_step=w, on_rewind=w.reset, lock_others=False)
            if res["opened"]:
                break
        if not res or not res["opened"]:
            per[name] = {"n/a": "did not open with the others free", "k": k,
                         "outcome": res and res["outcome"]}
            continue
        rd = protocol.isolation_reading(w, exempt, base, primitives.chain_children(sim.m, name),
                                  primitives.chain_carriers(sim.m, name))
        per[name] = {**{key: rd[key] for key in ("passed", "n_counted", "worst", "worst_disp",
                                                 "worst_ratio", "worst_type", "drive_steps")},
                     "k": k}
        if rd["passed"] is not None:
            out[name] = per[name]
    if not out:
        return {"n/a": "no joint opens alone, or every neighbour is exempt or a chain child",
                "per_joint": per}
    worst = max(out, key=lambda j: out[j]["worst_ratio"])
    return {"passed": all(v["passed"] for v in out.values()), "n_driven": len(out),
            "worst_driven": worst, "worst_other": out[worst]["worst"],
            "worst_disp": out[worst]["worst_disp"], "worst_ratio": out[worst]["worst_ratio"],
            "per_joint": per}


# --- G2 / S1: overlap read off Newton's contacts --------------------------------------
def _convex(m, d, g):
    """Geom ``g`` as a world-frame convex shape for `convex_depth`: a mesh geom's
    vertices (MuJoCo, like Newton's convex path, collides a mesh as its hull), else the
    primitive."""
    from simsure.verify.newton.convex_depth import Convex
    R = np.asarray(d.geom_xmat[g], float).reshape(3, 3)
    x = np.asarray(d.geom_xpos[g], float)
    if int(m.geom_type[g]) == MP.GEOM_MESH and int(m.geom_dataid[g]) >= 0:
        return Convex(x + _geom_local_points(m, g) @ R.T)
    return Convex(gtype=int(m.geom_type[g]), size=m.geom_size[g], pos=x, rot=R)


def _pair_pen_mm(sim, split=None) -> tuple[float, list | None, float]:
    """Deepest penetration (mm) between two asset bodies in the current pose, and the
    body pair; ``split`` (a body set) counts only pairs across it. Also returns the depth
    Newton's own contact reported for that reading, for the record.

    Newton finds which geom pairs touch; the depth is re-measured per pair, exactly
    (`convex_depth.penetration_depth`, EPA on the same hulls). Newton's convex-convex
    narrow phase is MPR (geometry/collision_convex.py, `solve_mpr.core`), whose depth is
    measured along the centre-to-centre portal ray, not the minimum separating distance:
    on elongated hulls it over-reads (a thin clock hand: 24.7 mm vs 2.78 mm exact). G2/S1
    ask for the minimum, so they need the exact measure; the dynamics still use Newton's
    contacts."""
    from simsure.verify.newton.convex_depth import penetration_depth
    v = sim.view
    n = int(v.ncon)
    m, d = sim.m, sim.d
    worst, pair, worst_mpr = 0.0, None, 0.0
    seen = {}
    for i in range(n):
        g1, g2 = (int(x) for x in v.contact.geom[i])
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if b1 == 0 or b2 == 0 or b1 == b2:
            continue
        if split is not None and (b1 in split) == (b2 in split):
            continue
        worst_mpr = max(worst_mpr, -float(v.contact.dist[i]) * 1000.0)
        k = (min(g1, g2), max(g1, g2))
        if k not in seen:
            seen[k] = penetration_depth(_convex(m, d, g1), _convex(m, d, g2)) * 1000.0
        p = seen[k]
        if p > worst:
            worst = p
            pair = sorted(MP.id2name(m, MP.OBJ_BODY, b) or str(b) for b in (b1, b2))
    return worst, pair, worst_mpr


def _contacts_at(sim, qpos_mj=None):
    """Contacts (and frames) at a kinematic pose without stepping: set the pose (a
    MuJoCo-layout ``qpos``, default the current one), `eval_fk`, collide."""
    import newton
    if qpos_mj is not None:
        sim.s0.joint_q.assign(sim.d.to_newton_q(qpos_mj).astype(np.float32))
    newton.eval_fk(sim.model, sim.s0.joint_q, sim.s0.joint_qd, sim.s0)
    sim.pipe.collide(sim.s0, sim.cbuf)
    sim.d.refresh(sim.s0, contacts=sim.cbuf,
                  contact_body_q=sim.s0.body_q.numpy().astype(float), t=sim.t)
    sim._view_follows()


def g2_rest(sim) -> dict:
    """`static.contact.rest_overlap` on Newton's contacts (exclusions stripped: build the
    Sim with `strip_filters=True`): deepest body-body penetration at the authored pose
    against max(G2_REST_MIN_MM, G2_REST_FRAC L)."""
    from simsure.sim.records import model_size_L
    _contacts_at(sim)
    worst, pair, mpr = _pair_pen_mm(sim)
    L = model_size_L(sim.m, sim.d)
    bar = max(T.G2_REST_MIN_MM, T.G2_REST_FRAC * L * 1000.0)
    return {"rest_pen_mm": round(worst, 2), "pair": pair, "size_L_m": round(L, 4),
            "bar_mm": round(bar, 2), "ok": bool(worst <= bar), "contacts": "newton",
            "depth": "convex_depth (exact EPA)", "newton_mpr_pen_mm": round(mpr, 2)}


def a4_sweep(sim, mounted: bool = False) -> dict:
    """`a3_settle._sweep` (+ `mount.plane_sweep` when mounted) on Newton's contacts: every
    hinge/slide alone through its range (SWEEP_SAMPLES poses, the rest at the authored
    pose), deepest body-body penetration (exact depth, `_pair_pen_mm`) and, mounted,
    how far a moving part goes past the mount face; a mount-plane contact counts toward
    the worst as in `a3_settle._sweep`. Build the Sim with ``strip_filters=True``: MuJoCo's
    scene (`mount.welded_scene` + `live_contacts`, filterparent off) keeps only
    ``<exclude>`` pairs, and the round trip cannot tell those from the contact-bit pairs
    it writes as filteredPairs. A4 records penetration only; no verdict reads it
    (`criteria.NO_DECIDER`), here as in MuJoCo."""
    from simsure.sim import mount as MT
    from simsure.core import readings as S
    from simsure.sim import a3_settle as A3S
    sim.sync()
    q0 = np.array(sim.d.qpos)
    worst, worst_pair = 0.0, None
    plane = {"worst": 0.0, "joint": None, "plane": None}
    planes = {g for g in range(sim.m.ngeom) if int(sim.m.geom_bodyid[g]) == 0
              and int(sim.m.geom_type[g]) == MP.GEOM_PLANE}
    n_swept = 0
    for r in sim.hs:
        if r["hi"] <= r["lo"]:
            continue
        n_swept += 1
        for t in np.linspace(r["lo"], r["hi"], A3S.SWEEP_SAMPLES):
            q = q0.copy()
            q[r["qadr"]] = t
            _contacts_at(sim, q)
            pen, pair, _ = _pair_pen_mm(sim)
            if pen > worst:
                worst, worst_pair = pen, pair
            if mounted and planes:
                v = sim.view
                for i in range(int(v.ncon)):
                    g1, g2 = (int(x) for x in v.contact.geom[i])
                    pg = g1 if g1 in planes else g2 if g2 in planes else None
                    if pg is None:
                        continue
                    d_ = -float(v.contact.dist[i])
                    if d_ > plane["worst"]:
                        plane.update(worst=d_, joint=r["jname"],
                                     plane=MP.id2name(sim.m, MP.OBJ_GEOM, pg))
                    if d_ * 1000.0 > worst:      # `a3_settle._sweep` counts every contact
                        worst = d_ * 1000.0
                        worst_pair = [MP.id2name(sim.m, MP.OBJ_GEOM, pg), r["jname"]]
    _contacts_at(sim, q0)
    out = {"max_penetration_mm": round(worst, 3), "worst_pair": worst_pair, "n_swept": n_swept,
           "contacts": "newton", "depth": "convex_depth on Newton's pairs",
           "swept_model": "no_exclude (strip_filters)"}
    if mounted:
        mm = plane["worst"] * 1000.0
        out["mount_plane"] = {"max_pen_mm": round(mm + MT.GAP_M * 1000.0, 2) if mm > 0 else 0.0,
                              "past_plane_mm": round(mm, 2), "joint": plane["joint"],
                              "plane": plane["plane"], "hits": bool(mm > 0.1),
                              "tol_mm": MT.GAP_M * 1000.0}
    return out


# `static.contact.subtree` / `_collider_verts` on the model view (`verify.mujoco.static`
# needs an MjModel); the primitive sample is the shared pure one (`static_pure`).
def _subtree(m, b: int) -> set[int]:
    """``b`` and every body under it (parents come before children)."""
    out = {int(b)}
    for c in range(int(b) + 1, m.nbody):
        if int(m.body_parentid[c]) in out:
            out.add(c)
    return out


_PRIMITIVES = SP.PRIMITIVE_COLLIDERS
primitive_points = SP.primitive_points


def _collider_verts(m, d, bodies: set[int], max_n: int | None = None) -> np.ndarray:
    """World points of the contact-flagged mesh and primitive geoms on ``bodies``
    (seeded sample): mesh vertices, and a surface sample of each primitive."""
    out = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in bodies:
            continue
        if not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):
            continue
        mid, gt = int(m.geom_dataid[g]), int(m.geom_type[g])
        if gt == MP.GEOM_MESH and mid >= 0:
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            v = m.mesh_vert[a:a + n]
        elif gt in _PRIMITIVES:
            v = primitive_points(gt, m.geom_size[g])
        else:
            continue
        out.append(v @ np.asarray(d.geom_xmat[g]).reshape(3, 3).T + d.geom_xpos[g])
    v = np.vstack(out) if out else np.zeros((0, 3))
    if max_n and len(v) > max_n:
        v = v[np.random.default_rng(0).choice(len(v), max_n, replace=False)]
    return v


def s1_inward(sim, R, q_end: float) -> dict:
    """`static.contact.s1_inward` with the contact term read off Newton's contacts (the
    hull and depth terms are geometry, from the same collider vertices)."""
    from scipy.spatial import ConvexHull, Delaunay, QhullError
    m, d = sim.m, sim.d
    qa = R["qadr"]
    leaf = _subtree(m, int(m.jnt_bodyid[R["jid"]]))
    rest = set(range(1, m.nbody)) - leaf
    q0 = np.array(sim.qpos0())
    if sim.free_qadr is not None:
        q0[sim.free_qadr:sim.free_qadr + 7] = np.asarray(sim.view.qpos)[sim.free_qadr:sim.free_qadr + 7]

    def pose(q):
        qq = q0.copy()
        qq[qa] = q
        _contacts_at(sim, qq)

    pose(0.0)
    car = _collider_verts(m, d, rest)
    try:
        hull = ConvexHull(car) if len(car) >= 4 else None
        tri = Delaunay(car[hull.vertices]) if hull is not None else None
    except QhullError:
        hull = None
    if hull is None:
        return {"n/a": "carcass has no collider volume to be inside of", "q_end": q_end}
    L = float(np.linalg.norm(car.max(0) - car.min(0)))

    def inside():
        lv = _collider_verts(m, d, leaf, T.S1_MAX_VERTS)
        if not len(lv):
            return None
        ins = tri.find_simplex(lv) >= 0
        depth = -(lv @ hull.equations[:, :3].T + hull.equations[:, 3]).max(1)
        return float(ins.mean()), float(np.percentile(np.where(ins, depth, 0.0), 95)) * 1000

    r0, p0 = inside(), _pair_pen_mm(sim, leaf)[0]
    if r0 is None:
        return {"n/a": "leaf has no mesh or primitive colliders", "q_end": q_end}
    p_max, dep_max, r1 = p0, r0[1], r0
    for q in np.linspace(0.0, q_end, T.S1_SAMPLES)[1:]:
        pose(float(q))
        p_max = max(p_max, _pair_pen_mm(sim, leaf)[0])
        r1 = inside()
        dep_max = max(dep_max, r1[1])
    pose(0.0)
    dh, dp, dd = r1[0] - r0[0], p_max - p0, dep_max - r0[1]
    deep = dp >= T.S1_PEN_GROWTH_MM or dd >= T.S1_DEPTH_FRAC * L * 1000
    return {"q_end": round(float(q_end), 4), "in_hull_rest": round(r0[0], 3),
            "in_hull_end": round(r1[0], 3), "pen_rest_mm": round(p0, 1),
            "pen_max_mm": round(p_max, 1), "depth_rest_mm": round(r0[1], 1),
            "depth_max_mm": round(dep_max, 1), "size_L_m": round(L, 4),
            "inward": bool(dh > T.S1_HULL_FRAC and deep), "contacts": "newton"}


def s1_cavity_relax(r: dict, usd, info: dict, R: dict) -> dict:
    """`static.contact.check_s1_inward`'s cavity relax on a native S1 reading: an inward leaf
    whose contact penetration did not grow (no collision) and that closes no cavity at rest
    (`sim.cavity._cavity` from q = 0 to ``q_end`` under `G4_MIN_CAVITY_VOX` voxels) is a
    fold-in part or rests open, so it is not inward. An unmeasurable cavity keeps the fail."""
    if "n/a" in r or not r.get("inward") or (
            r["pen_max_mm"] - r["pen_rest_mm"] >= T.S1_PEN_GROWTH_MM):
        return r
    try:
        from simsure.sim import cavity
        from simsure.verify.newton import static_usd as SU
        a = SU.UsdAsset(usd, info, newton=False)   # geometry only
        J = next(j for j in a.joints if j.path == R.get("label") or j.name == R.get("jname"))
        CJ = SU._CavityJoint(a, J)
        CJ.lo, CJ.hi = 0.0, float(r["q_end"])
        out = cavity._cavity(CJ)[0]
        cav = {k: out[k] for k in ("cavity_vox", "cavity_L", "pitch_mm") if k in out}
    except Exception as e:                                              # noqa: BLE001
        cav = {"error": repr(e)[:200], "cavity_vox": 1 << 30}
    r["rest_cavity"] = cav
    if cav.get("cavity_vox", 0) < int(T.G4_MIN_CAVITY_VOX):
        r["inward_relaxed"] = "no cavity closed at rest: fold-in or rests open"
        r["inward"] = False
    return r


# --- one object -----------------------------------------------------------------------
def _ref_profile(ref: dict) -> tuple[dict, dict, bool, str]:
    """(static, dynamic, articulated, profile) the reference was judged on: its release
    model for a multi-joint object (`criteria.judge_object`)."""
    from simsure.core import criteria
    static, dynamic = ref.get("static") or {}, ref.get("dynamic") or {}
    art = bool(ref.get("n_articulations"))
    prof = criteria.judged_profile(static, dynamic, art)
    return static, dynamic, art, prof


def _gated(prof: str) -> set[str]:
    from simsure.core import profiles as P
    return set(P.PROFILES[P.resolve_profile(prof)])


def _info(ref: dict) -> dict:
    """The asset's convert_info: ``ref["convert_info"]`` when the caller names it (a
    pruned run), else the file next to the reference's mjcf."""
    p = Path(ref.get("convert_info") or Path(ref.get("mjcf") or "").parent / "convert_info.json")
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _test_quat(dyn: dict):
    tp = dyn.get("test_pose") if isinstance(dyn, dict) else None
    q = (tp or {}).get("quat")
    return q if isinstance(q, (list, tuple)) and len(q) == 4 else None


def gate_usd(usd, ref: dict, *, device: str = "cpu", contacts: str = "newton",
             gates=GATES, joints: list[str] | None = None, variant: str = "Newton") -> dict:
    """The native battery on ``usd``, scored against the reference record ``ref`` (the
    MuJoCo gating of the same asset: its profile, support class, test pose, static
    gates). Returns a `gate_mjcf`-shaped record plus `native` provenance."""
    from simsure.core import readings as RD
    from simsure.core import criteria
    from simsure.core.progress import step
    ref, weld_ref = release_reference(ref)
    static, rdyn, art, prof = _ref_profile(ref)
    codes = _gated(prof)
    support = T.support_class({"support": rdyn.get("support"),
                               "grounding_class": rdyn.get("grounding_class")})
    info = _info(ref)
    roles = dict(info.get("joint_roles") or {})
    if info.get("target_joint"):
        roles.setdefault(info["target_joint"], info.get("leaf_role"))
    # A3/A5 rotating-part exemptions: the reference's when it measured A3, else this
    # model's own (`wheels.rotating_parts`, below)
    a3_ref = rdyn.get("A3_auto_actuation")
    exempt_from = "reference" if isinstance(a3_ref, dict) and "exempt_joints" in a3_ref \
        else "native"
    exempt_ref = (a3_ref or {}).get("exempt_joints") or {}
    t0 = time.time()
    dyn = {k: rdyn.get(k) for k in ("grounding_class", "grounding_source", "support",
                                    "profile", "leaf_spinner", "range_role",
                                    "articulated", "n_articulations", "test_pose")
           if k in rdyn}
    secs, defects = {}, []
    jrows: dict[str, tuple[str, str]] = {}      # Newton-layout joint name -> (MJCF, path)

    def na(code):
        return {"n/a": f"{code} is not gated for profile {prof}", "profile": prof}

    def timed(name, fn):
        t = time.time()
        try:
            dyn[name] = fn()
        except Exception as e:                                        # noqa: BLE001
            dyn[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}",
                         "traceback": traceback.format_exc()[-1500:]}
        secs[name] = round(time.time() - t, 2)

    weld_paths: tuple = ()

    def make(floating, ground, **kw):
        s = Sim(usd, floating=floating, ground=ground, device=device, contacts=contacts,
                variant=variant, weld=weld_paths,
                **kw)
        for x in s.defects:
            if x not in defects:
                defects.append(x)
        for r in s.hs:
            jrows.setdefault(r["jname"], (r["mjcf"], r["label"]))
        return s

    def jn(r):
        return r.get("mjcf") or r["jname"]

    if weld_ref is None or weld_ref:
        # the release model's welds, found on the unwelded model (names via name_map)
        hs0 = make(False, False).hs
        jm0 = ref_joint_map(ref, hs0)
        want = None if weld_ref is None else {jm0.get(w) or _name_hit(hs0, w) for w in weld_ref}
        weld_paths = tuple(r["label"] for r in hs0 if r["label"]
                           and (want is None or r["jname"] in want))
        missing = [] if weld_ref is None else [w for w in weld_ref
                                               if (jm0.get(w) or _name_hit(hs0, w)) is None]
        if missing:
            defects.append(f"release_weld_unmatched:{','.join(missing)}")
    hs = make(False, False).hs if art else []
    jmap = ref_joint_map(ref, hs)
    # G1, G6, I2, N5: one floor scene. N5 (contact sanity) runs for every profile,
    # mounted included, as `dynamic._n5`: without it a mounted rigid object has no
    # rollout and N1 reads "no rollout ran" (unmeasured) where the reference passes
    if {"G1", "G6", "I2"} & set(gates):
        fb = {}
        step("floor scene: G1, G6, I2, N5")

        def floor():
            if not fb:
                fb.update(floor_battery(make(True, True, quat_wxyz=_test_quat(rdyn)),
                                        support, info=_wheel_info(info, rdyn, jmap, hs)))
            return fb

        for code, key in (("G1", "G1_floor_settle"), ("G6", "G6_stability"),
                          ("I2", "I2_slip")):
            if code in gates:
                timed(key, (lambda c=code: floor()[c]) if code in codes
                      else (lambda c=code: na(c)))
        timed("N5_contact", lambda: floor()["N5"])
    rows = [r for r in hs if joints is None or r["jname"] in joints
            or any(r["jname"].endswith(j) for j in joints)]
    # the reference drove its target alone: drive the same joint, not every joint
    rj = ref_drive_joint(rdyn) if joints is None else None
    tgt = (jmap.get(rj) or _name_hit(hs, rj)) if rj else None
    if tgt is not None:
        rows = [r for r in rows if r["jname"] == tgt]
    # mounted: every welded probe runs in the mount scene (`mount.welded_scene`)
    mounted = bool(art) and support in T.MOUNTED_SUPPORT
    planes = None
    if mounted:
        try:
            planes = native_mount_faces(make(False, False), _wheel_info(info, rdyn, jmap, hs),
                                        support)
            dyn["mount"] = {"support": support, "faces": planes,
                            "faces_from": "native: mount.mount_faces on this model"}
        except Exception as e:                                        # noqa: BLE001
            dyn["mount"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}

    def welded(**kw):
        return make(False, False, mount_planes=planes, **kw)
    if art and exempt_from == "native":
        try:
            exempt_ref = native_exemptions(make(False, False), _wheel_info(info, rdyn, jmap, hs))
        except Exception as e:                                        # noqa: BLE001
            exempt_ref = {}
            defects.append(f"rotating_parts_error:{type(e).__name__}")
    if art:
        if "A3" in gates:
            step("A3 settle" + (" + N6" if mounted else ""))
            n6 = {} if mounted else None
            timed("A3_auto_actuation",
                  (lambda: a3_settle(welded(parent_f=mounted), roles=_remap(roles, hs, jmap),
                                     exempt=_remap(exempt_ref, hs, jmap), weld=n6))
                  if "A3" in codes else (lambda: na("A3")))
            if n6:
                dyn["N6_weld_load"] = n6
            if isinstance(dyn.get("A3_auto_actuation"), dict):
                dyn["A3_auto_actuation"]["exempt_from"] = exempt_from
        if "A4" in gates:
            # A4: no verdict reads it (`criteria.NO_DECIDER`); recorded as MuJoCo does
            step("A4 sweep")
            timed("G2_A4_sweep", lambda: a4_sweep(welded(strip_filters=True), mounted))
        opened, per = {}, []
        for i, r in enumerate(rows):
            step(f"opening {jn(r)} ({i + 1}/{len(rows)}): A8b, A6b")
            row = {"joint": r["jname"], "jtype": r["jtype"]}
            if "A8b" in gates and "A8b" in codes:
                t = time.time()
                try:
                    s = make(True, True, quat_wxyz=_test_quat(rdyn))
                    row["A8b"] = a8b(s, s.joint(r["jname"]), support=support)
                except Exception as e:                                # noqa: BLE001
                    row["A8b"] = {"error": f"{type(e).__name__}: {str(e)[:300]}",
                                  "traceback": traceback.format_exc()[-1500:]}
                row["A8b_s"] = round(time.time() - t, 2)
            elif "A8b" in gates:
                row["A8b"] = na("A8b")
            a8_open = (row.get("A8b") or {}).get("articulates_free_dof") is True
            if "A6b" in gates and "A6b" in codes and not a8_open:
                t = time.time()
                try:
                    s = welded()
                    row["A6b"] = a6b(s, s.joint(r["jname"]))
                except Exception as e:                                # noqa: BLE001
                    row["A6b"] = {"error": f"{type(e).__name__}: {str(e)[:300]}",
                                  "traceback": traceback.format_exc()[-1500:]}
                row["A6b_s"] = round(time.time() - t, 2)
            elif "A6b" in gates:
                row["A6b"] = na("A6b") if "A6b" not in codes else {
                    "not_run": "A8b already opened it free-standing, the harder scene",
                    "fallback_for": "A8_free_base"}
            win = next((x for x in (row.get("A8b"), row.get("A6b"))
                        if isinstance(x, dict) and (x.get("articulates_free_dof")
                                                    or x.get("articulates_dof"))), None)
            if win is not None:
                opened[r["jname"]] = win
            per.append(row)
        if len(rows) == 1 and ({"A6", "A8"} & set(gates)):
            r0 = rows[0]
            free_open = (per[0].get("A8b") or {}).get("articulates_free_dof") is True
            from simsure.core import profiles as PR
            measured = set(PR.MEASURED.get(PR.resolve_profile(prof), ()))
            if "A8" in gates and "A8" not in measured:
                # MuJoCo runs a diagnostic only where `profiles.MEASURED` lists it
                dyn["A8_free_base"] = na("A8")
            elif "A8" in gates:
                step("A8 free-base probe")

                def _a8():
                    s = make(True, True, quat_wxyz=_test_quat(rdyn))
                    return handle_pull(s, s.joint(r0["jname"]), info, free=True,
                                       support=support)
                timed("A8_free_base", _a8)
                free_open = free_open or (dyn.get("A8_free_base") or {}).get(
                    "articulates_free") is True
            if "A6" in gates and "A6" not in measured:
                dyn["A6_force_probe"] = na("A6")
            elif "A6" in gates:
                if free_open:
                    dyn["A6_force_probe"] = {"not_run": "a free-base probe opened it",
                                             "diagnostic": True}
                else:
                    step("A6 force probe")

                    def _a6():
                        s = welded()
                        return handle_pull(s, s.joint(r0["jname"]), info, free=False)
                    timed("A6_force_probe", _a6)
        if len(rows) == 1:
            if "A8b" in gates:
                dyn["A8b_free_dof"] = per[0].get("A8b")
                secs["A8b_free_dof"] = per[0].get("A8b_s")
            if "A6b" in gates:
                dyn["A6b_joint_dof"] = per[0].get("A6b")
                secs["A6b_joint_dof"] = per[0].get("A6b_s")
        elif rows:
            # every joint movable, each driven alone: opening = any joint opens (the
            # release model's `opens_perjoint`)
            dyn["perjoint_native"] = per
            dyn["opens_perjoint"] = {"passed": bool(opened), "movable": sorted(opened)}
            for g, key in (("A8b", "A8b_free_dof"), ("A6b", "A6b_joint_dof")):
                if g in gates:
                    dyn[key] = {"per_joint": True, "see": "perjoint_native"}
        if "A5" in gates:
            if "A5" in codes and len(rows) >= 2:
                step("A5 isolation")
            timed("A5_isolation", (lambda: a5(welded, rows, opened,
                                              _remap(exempt_ref, hs, jmap)))
                  if "A5" in codes and len(rows) >= 2 else
                  (lambda: {"n/a": "single joint"} if len(rows) < 2 else na("A5")))
    else:
        for g, key in (("A3", "A3_auto_actuation"), ("A6b", "A6b_joint_dof"),
                       ("A8b", "A8b_free_dof"), ("A5", "A5_isolation")):
            dyn[key] = {"n/a": "not articulated"}
    st = dict(static)
    st["gates"] = dict(static.get("gates") or {})
    if "G2" in gates:
        step("G2 contacts at rest")
        t = time.time()
        try:
            g2 = g2_rest(make(False, False, strip_filters=True))
            st["g2_native"] = g2
            st["gates"]["G2"] = "pass" if g2["ok"] else "fail"
        except Exception as e:                                        # noqa: BLE001
            st["g2_native"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        secs["G2"] = round(time.time() - t, 2)
    if "S1" in gates and art and rows:
        step("S1 inward")
        t = time.time()
        try:
            s = make(False, False, strip_filters=True)
            tj = info.get("target_joint") or "j_target"
            R = s.joint(jmap.get(tj) or tj) or s.joint(rows[0]["jname"]) or s.hs[0]
            q_end = R["hi"] if R["hi"] >= -R["lo"] else R["lo"]
            s1 = s1_cavity_relax(s1_inward(s, R, q_end), usd, info, R)
            st["s1_native"] = s1
            if "n/a" not in s1:
                st["gates"]["S1"] = "fail" if s1["inward"] else "pass"
        except Exception as e:                                        # noqa: BLE001
            st["s1_native"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        secs["S1"] = round(time.time() - t, 2)
    dyn["N1_divergence"] = RD.n1_reading(dyn)
    dyn["_seconds"] = secs
    # joints by their MJCF names, as the MuJoCo record names them (no verdict reads a name)
    ren = mjcf_rename(jrows)
    st, dyn = rename_joints(st, ren), rename_joints(dyn, ren)
    import dataclasses
    v = criteria.judge(st, dyn, articulated=art)
    return {"object_id": ref.get("object_id"), "usd": str(usd), "arm": "newton_native",
            "criteria": criteria.qualname(criteria.judge), "n_articulations": len(rows) if art else 0,
            "static": st, "dynamic": dyn, "verdict": dataclasses.asdict(v),
            "native": {"device": device, "contacts": contacts, "defects": defects,
                       "reference": ref.get("arm"), "reference_mjcf": ref.get("mjcf"),
                       "release_model": bool(ref.get("release_model")),
                       "welded": list(weld_paths),
                       "joint_paths": {ren.get(k, k): p for k, (_m, p) in sorted(jrows.items())},
                       "static_from": "reference (geometry gates); G2/S1 native",
                       "seconds": round(time.time() - t0, 1)}}


def native_exemptions(sim, info: dict) -> dict:
    """{joint: why} in the A3 ``rotating_part`` class on this model at its rest pose
    (`wheels.rotating_parts`, as `a3_settle._settle` computes them on the MuJoCo side), when
    the profile exempts that class for A3 (`profiles.GATE_EXEMPT_PART_CLASSES`)."""
    from simsure.sim import wheels as W
    from simsure.core import profiles as PR
    if W.ROTATING_PART not in PR.GATE_EXEMPT_PART_CLASSES.get("A3", ()):
        return {}
    sim.sync()
    return W.rotating_parts(sim.m, sim.d, info)


def _name_hit(hs: list[dict], name: str) -> str | None:
    return next((r["jname"] for r in hs if r["jname"] == name or r["jname"].endswith("_" + name)
                 or (r["label"] or "").endswith("/" + name)), None)


def ref_joint_map(ref: dict, hs: list[dict]) -> dict:
    """Reference joint name -> this model's MuJoCo joint name. A SimReady reference is
    gated on canon's renamed model (`name_map.joints`: source name -> `j_target` /
    `j_<n>`), so `j_target` must be looked up through it; a reference on our own MJCF,
    round-tripped, keeps its names."""
    out = {}
    for old, new in ((ref.get("name_map") or {}).get("joints") or {}).items():
        hit = _name_hit(hs, old)
        if hit is not None:
            out[new] = hit
    return out


def _remap(d: dict, hs: list[dict], jmap: dict | None = None) -> dict:
    """Reference joint names (`j_target`) -> this model's MuJoCo joint names."""
    out = {}
    for k, v in (d or {}).items():
        out[(jmap or {}).get(k) or _name_hit(hs, k) or k] = v
    return out


def _wheel_info(info: dict, rdyn: dict, jmap: dict, hs: list[dict]) -> dict:
    """convert_info as `wheels.detect` reads it, its target joint named as this model
    names it, and the reference's spinner flag when convert_info has none (SimReady)."""
    out = dict(info or {})
    tj = out.get("target_joint") or ("j_target" if "j_target" in jmap else None)
    if tj:
        out["target_joint"] = jmap.get(tj) or _name_hit(hs, tj) or tj
    if out.get("leaf_spinner") is None and rdyn.get("leaf_spinner") is not None:
        out["leaf_spinner"] = rdyn["leaf_spinner"]
    return out


def ref_drive_joint(rdyn: dict) -> str | None:
    """The joint the reference drove alone (A8b/A6b on the target), or None when it
    drove every joint (a release model's `opens_perjoint`) or none."""
    if isinstance(rdyn.get("opens_perjoint"), dict):
        return None
    for k in ("A8b_free_dof", "A6b_joint_dof"):
        x = rdyn.get(k)
        if isinstance(x, dict) and x.get("joint") and "not_run" not in x:
            return x["joint"]
    return None
