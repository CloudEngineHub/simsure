"""MuJoCo-free verification of one released USD: build the reference the battery needs
from the USD and its export metadata (no MJCF, no MuJoCo run), then run the Newton
battery (`gates.gate_usd`) and the USD static gates (`static_usd`).

Inputs: the release USD (`<asset>/model.usdc`, release welds baked in) and the asset's
export dir (`<asset>`: `sim/fixed_main/convert_info.json`, or `convert_info.json` in
`<asset>` itself as in `examples/`; `interaction_profile.json`, `asset.json`). What a MuJoCo run would hand over is computed
here on the Newton model:

* profile / support / grounding: `profiles.read_axes(convert_info)` (pure);
* articulated: the USD's active movable joints;
* test pose of a `loose` object: `restpose.stable_poses` on the Newton collider cloud
  (`collider_cloud`, the same points `restpose.collider_cloud` reads from an MjModel);
* A3 exemptions and the drive joint: computed natively inside `gates.gate_usd` when the
  reference does not carry them.

MuJoCo-Warp inside Newton's solver is fine; this module and what it calls must not
import `mujoco` (tests/test_newton_verify.py blocks the import).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: GeoType -> local AABB half extents from `shape_scale` (Newton 1.x: capsule/cylinder/
#: cone along local z, scale = (radius, half_height, -))
_HALF = {
    "SPHERE": lambda s: (s[0], s[0], s[0]),
    "BOX": lambda s: (s[0], s[1], s[2]),
    "CAPSULE": lambda s: (s[0], s[0], s[1] + s[0]),
    "CYLINDER": lambda s: (s[0], s[0], s[1]),
    "CONE": lambda s: (s[0], s[0], s[1]),
    "ELLIPSOID": lambda s: (s[0], s[1], s[2]),
}
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def _read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


def model_dir(asset_dir) -> Path:
    """Where an asset dir keeps its model and `convert_info.json`: `sim/fixed_main/` of an
    exported asset, else the dir itself (an example: `model.xml` next to
    `convert_info.json`)."""
    fm = Path(asset_dir) / "sim" / "fixed_main"
    return fm if fm.is_dir() else Path(asset_dir)


def export_inputs(export_dir) -> dict:
    """The export metadata the verifier reads: convert_info (prior answers, joint roles),
    the interaction profile and asset.json. A missing convert_info is an error: the
    profile, support and test pose come from it, and reading it as {} would judge the
    object under the default profile without saying so. The other two read as {}."""
    e = Path(export_dir)
    ci = model_dir(e) / "convert_info.json"
    if not ci.is_file():
        raise FileNotFoundError(f"no convert_info.json in {e} or {e / 'sim' / 'fixed_main'}")
    return {"convert_info_path": str(ci), "convert_info": _read_json(ci),
            "interaction_profile": _read_json(e / "interaction_profile.json"),
            "asset": _read_json(e / "asset.json")}


def _stage(usd, floating: bool = True):
    """The stage as `gates.Sim` opens it (lone world weld freed, mesh colliders
    recentred on their hulls and re-framed for the MPR seed, hull mass properties), so
    the cloud is the geometry the battery simulates."""
    from simsure.verify.newton import gates
    st, defects = gates.open_stage(usd)
    if floating:
        gates._unweld_lone_root(st)
    gates.recentre_mesh_colliders(st)
    gates.align_mesh_seeds(st)
    gates.hull_mass_properties(st)
    return st, defects


def movable_joints(usd) -> list[str]:
    """Active, non-fixed USD joint paths: the release model's movable joints."""
    from pxr import UsdPhysics
    st, _ = _stage(usd, floating=False)
    return [str(p.GetPath()) for p in st.Traverse()
            if p.IsA(UsdPhysics.Joint) and p.IsActive()
            and not p.IsA(UsdPhysics.FixedJoint)
            and (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint))]


def _model(usd):
    import newton
    import warp as wp
    from simsure.verify.newton.roundtrip import MESH_MAXHULLVERT, builder, finalize
    st, _ = _stage(usd)
    with wp.ScopedDevice("cpu"):
        b = builder()
        b.add_usd(st, floating=True, mesh_maxhullvert=MESH_MAXHULLVERT)
        m = finalize(b, "cpu")
        s = m.state()
        newton.eval_fk(m, m.joint_q, m.joint_qd, s)
    return m, s


def _root_body(m) -> int:
    """The body the floating base joint moves (the MJCF's `base`)."""
    import newton
    jt = m.joint_type.numpy()
    free = np.flatnonzero(jt == int(newton.JointType.FREE))
    if len(free):
        return int(m.joint_child.numpy()[free[0]])
    return 0


def _tf(q7) -> tuple[np.ndarray, np.ndarray]:
    """(p, R) of a warp transform (p xyz, q xyzw)."""
    p, (x, y, z, w) = np.asarray(q7[:3], float), np.asarray(q7[3:7], float)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return p, R


def collider_cloud(usd) -> tuple[np.ndarray, np.ndarray]:
    """``(points, com)`` in the base body's frame, metres, at the authored joint pose:
    `restpose.collider_cloud` read off the Newton model. Mesh colliders give their
    vertices (scaled), primitives their local AABB corners; every shape flagged to
    collide counts. CoM = mass-weighted CoM of every body (MuJoCo's base
    `subtree_com`)."""
    import newton
    m, s = _model(usd)
    bq = s.body_q.numpy()
    flags = m.shape_flags.numpy()
    sb, stf = m.shape_body.numpy(), m.shape_transform.numpy()
    ssc, sty = m.shape_scale.numpy(), m.shape_type.numpy()
    names = {int(getattr(newton.GeoType, k)): k for k in dir(newton.GeoType) if k.isupper()}
    out = []
    for i in range(m.shape_count):
        if not flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES) or sb[i] < 0:
            continue
        kind = names.get(int(sty[i]))
        if kind in ("MESH", "CONVEX_MESH"):
            src = m.shape_source[i]
            local = np.asarray(src.vertices, float) * np.asarray(ssc[i], float)
        elif kind in _HALF:
            local = _CORNERS * np.abs(np.asarray(_HALF[kind](ssc[i]), float))
        else:
            continue
        ps, Rs = _tf(stf[i])
        pb, Rb = _tf(bq[sb[i]])
        out.append(pb + (ps + local @ Rs.T) @ Rb.T)
    root = _root_body(m)
    p0, R0 = _tf(bq[root])
    mass, com = m.body_mass.numpy(), m.body_com.numpy()
    wc = np.array([_tf(bq[b])[0] + _tf(bq[b])[1] @ com[b] for b in range(m.body_count)])
    c = (mass[:, None] * wc).sum(0) / mass.sum() if mass.sum() > 0 else wc[root]
    if not out:
        return np.empty((0, 3)), (c - p0) @ R0
    return (np.vstack(out) - p0) @ R0, (c - p0) @ R0


def test_pose(usd, info: dict) -> dict | None:
    """The test pose `restpose.test_pose` gives a `loose` object, from the Newton
    collider cloud; None for any other support class (tested as authored)."""
    from simsure.sim import restpose
    from simsure.core import profiles
    if profiles.test_support(info) != "loose":
        return None
    pts, com = collider_cloud(usd)
    poses = restpose.stable_poses(pts, com)
    out = {"n_poses": len(poses), "from": "newton_collider_cloud"}
    best = restpose.most_stable_pose(poses)
    if best is None:
        out.update(ok=False, test_pose_from="authored", quat=[1.0, 0.0, 0.0, 0.0],
                   rotation_deg=0.0)
        return out
    out.update(ok=True, test_pose_from="stable")
    out.update({k: v for k, v in restpose._pose_summary(best).items()
                if k in ("quat", "rotation_deg", "prob", "tip_deg", "source",
                         "margin_m", "com_height_m", "area_m2")})
    out["rank"] = next(i for i, q in enumerate(poses) if q is best)
    return out


def build_reference(usd, export_dir, *, static: dict | None = None) -> dict:
    """The reference record `gates.gate_usd` reads, with no MuJoCo in it: profile and
    support from convert_info, articulation from the USD, the test pose on Newton
    geometry, the USD static record (``static``; computed when None)."""
    from simsure.core import profiles
    x = export_inputs(export_dir)
    info = x["convert_info"]
    movable = movable_joints(usd)
    axes = profiles.read_axes(info, articulated=bool(movable))
    dyn = {"grounding_class": info.get(profiles.GROUNDING_KEY),
           "grounding_source": info.get(profiles.GROUNDING_SOURCE_KEY),
           "support": info.get(profiles.SUPPORT_KEY),
           "prior_source": info.get("prior_source"),
           "leaf_spinner": info.get("leaf_spinner"), "range_role": info.get("range_role"),
           "profile": axes.profile, "articulated": bool(movable),
           "n_articulations": len(movable)}
    from simsure.core.progress import step
    tp = None
    if profiles.test_support(info) == "loose":
        step("test pose")
        tp = test_pose(usd, info)
    if tp is not None:
        dyn["test_pose"] = tp
    if static is None:
        step("static tests")
        from simsure.verify.newton import static_usd
        static = static_usd.static_record(usd, info, x["interaction_profile"])
    return {"arm": "usd_native", "object_id": Path(export_dir).name, "usd": str(usd),
            "export_dir": str(export_dir), "convert_info": x["convert_info_path"],
            "n_articulations": len(movable), "movable_joints": movable,
            "static": static, "dynamic": dyn}


def verify(usd, export_dir, *, device: str = "cpu") -> dict:
    """One object, end to end without MuJoCo: the reference, then the Newton battery."""
    from simsure.verify.newton import gates
    ref = build_reference(usd, export_dir)
    rec = gates.gate_usd(usd, ref, device=device)
    rec["reference_native"] = {k: ref[k] for k in ("arm", "n_articulations",
                                                   "movable_joints", "convert_info")}
    rec["reference_native"]["test_pose"] = ref["dynamic"].get("test_pose")
    return rec
