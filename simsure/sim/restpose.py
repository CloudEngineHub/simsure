"""Rest poses: the stable resting faces of an asset, and rotating an asset in its MJCF.

* :func:`test_pose` -- the pose a ``loose`` object is tested in: its most stable resting
  face (:func:`stable_poses`, :func:`most_stable_pose`). A rotation for the floor scene;
  never written into the asset.
* :func:`rest_set` -- G1's rest set: the other stable poses, settled and recorded.
* :func:`apply_rotation` -- bake a rigid rotation into the MJCF (`floor_scene`).
* :func:`standing_rest_pose` -- the rest-pose step of the release pipeline: a standing
  asset that does not settle as authored is turned onto a nearby support face
  (:func:`find_rest_pose`, faces from :func:`rest_pose_faces`), written into the MJCF.

Rigid rotation only. No rescale, no re-articulation, no per-part translation: the
rotation is applied to the direct children of the ``base`` body (every geom's ``pos`` /
orientation and every child body's ``pos`` / ``quat``), which is a rotation of the whole
asset about the base origin. A joint's ``axis`` and ``pos`` are expressed in its own
body's frame, so they ride along and no joint attribute is touched. The base's
``pos.z`` is then re-levelled so the lowest collider sits on z=0, the convention the
converter emits.

Why not ``trimesh.poses.compute_stable_poses`` alone? Its 4x4 builds its own x axis
from the support normal, so it adds yaw on top of the tilt and spins the asset off the
converter's depth-along-X convention. :func:`stable_poses` uses it with the yaw
stripped, unioned with our own support-face enumeration (:func:`stable_candidates`).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# mujoco and floor_scene (which imports mujoco) are imported inside the MJCF functions:
# the pose search (`stable_poses`, `most_stable_pose`, `_pose_summary`) must import
# without mujoco for the MuJoCo-free Newton verifier (`simsure.verify.newton`).
from simsure.core.support_geom import _poly_area, hull_2d, polygon_margin

# A support face must carry the CoM far enough inside its own boundary, and be big
# enough, to be something an object stands on rather than a knife edge the hull happens
# to expose. Both floors are a fraction of the asset's own bounding DIAMETER: an
# absolute floor is simultaneously meaningless for a 2 m wardrobe and fatal for a 3 cm
# ring.
MARGIN_FRAC = 0.01     # of the collider bounding diameter
AREA_FRAC = 0.02       # ditto; the floor is a patch this fraction across, squared
MIN_MARGIN_M = 1e-3
MIN_AREA_M2 = 1e-6
#: two support normals within this are the same face (the hull triangulates flat faces)
DEDUP_DEG = 2.0


_ORI_ATTRS = ("quat", "axisangle", "euler", "xyaxes", "zaxis")


# --- small rotation helpers ---------------------------------------------------
def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def rot_between(a, b) -> np.ndarray:
    """The MINIMAL rotation taking unit ``a`` to unit ``b``.

    Minimal matters: any rotation that puts the support normal down would make the asset
    rest, but one carrying gratuitous yaw would also spin the object away from the
    converter's "depth along X, front at -X" convention, which downstream placement
    and grasping key on. Rotating about ``a x b`` adds no yaw of its own.
    """
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    # test 1+c, not |a x b|: for a nearly antiparallel pair the cross product is still
    # ~1e-8 long while 1+c has already reached 1e-16, and Rodrigues divides by it.
    if np.linalg.norm(v) < 1e-9 or 1.0 + c < 1e-9:
        if c > 0:
            return np.eye(3)
        # antiparallel: any perpendicular axis, 180 deg
        p = _unit(np.cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9
                  else np.cross(a, [0.0, 1.0, 0.0]))
        return 2.0 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=float)
    return np.eye(3) + K + K @ K / (1.0 + c)


def mat2quat(R) -> np.ndarray:
    """(w, x, y, z) of rotation ``R``: a numpy port of `mju_mat2Quat` (same branch on
    the largest component, same sign), so it needs no mujoco."""
    m = np.asarray(R, dtype=float).reshape(9)
    q = np.zeros(4)
    if m[0] + m[4] + m[8] > 0:
        q[0] = 0.5 * np.sqrt(1 + m[0] + m[4] + m[8])
        q[1] = 0.25 * (m[7] - m[5]) / q[0]
        q[2] = 0.25 * (m[2] - m[6]) / q[0]
        q[3] = 0.25 * (m[3] - m[1]) / q[0]
    elif m[0] > m[4] and m[0] > m[8]:
        q[1] = 0.5 * np.sqrt(1 + m[0] - m[4] - m[8])
        q[0] = 0.25 * (m[7] - m[5]) / q[1]
        q[2] = 0.25 * (m[1] + m[3]) / q[1]
        q[3] = 0.25 * (m[2] + m[6]) / q[1]
    elif m[4] > m[8]:
        q[2] = 0.5 * np.sqrt(1 - m[0] + m[4] - m[8])
        q[0] = 0.25 * (m[2] - m[6]) / q[2]
        q[1] = 0.25 * (m[1] + m[3]) / q[2]
        q[3] = 0.25 * (m[5] + m[7]) / q[2]
    else:
        q[3] = 0.5 * np.sqrt(1 - m[0] - m[4] + m[8])
        q[0] = 0.25 * (m[3] - m[1]) / q[3]
        q[1] = 0.25 * (m[2] + m[6]) / q[3]
        q[2] = 0.25 * (m[5] + m[7]) / q[3]
    n = float(np.linalg.norm(q))
    return q / n if n > 0 else np.array([1.0, 0.0, 0.0, 0.0])


def quat2mat(q) -> np.ndarray:
    """Rotation matrix of (w, x, y, z) ``q``, as `mju_quat2Mat` (identity for a zero
    quaternion's degenerate case is not needed: callers pass unit quaternions)."""
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=float))
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z]])


def up_turn_deg(R) -> float:
    """How far rotation ``R`` tips the authored up axis (+z), in degrees. Yaw is free."""
    return float(np.degrees(np.arccos(np.clip(np.asarray(R, float)[2, 2], -1.0, 1.0))))


def rot_angle_deg(R) -> float:
    c = (float(np.trace(np.asarray(R, dtype=float))) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# --- the asset's collision geometry, in the base body's own frame --------------


def collider_cloud(model, data, bid: int) -> tuple[np.ndarray, np.ndarray]:
    """``(points, com)`` in the base body's frame, both in metres.

    Points are the *contact* geometry only, read the same way
    :func:`floor_scene.support_points` reads a footprint: mesh geoms contribute their
    vertices (MuJoCo convex-hulls them, so the hull's contact face is spanned by a
    subset of them), primitives their local AABB corners. Geoms flagged for contact in
    either direction count (some sources flag the visual mesh itself).

    The CoM is MuJoCo's ``subtree_com``, i.e. the mass distribution the model under
    test actually has. Substituting the hull centroid would repair a different object.
    """
    import mujoco
    from simsure.sim import floor_scene
    Rb = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)
    xb = np.asarray(data.xpos[bid], dtype=float)
    out = []
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] >= 0:
            mid = int(model.geom_dataid[g])
            adr, num = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            local = model.mesh_vert[adr:adr + num].astype(np.float64)
        else:
            c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
            local = c + floor_scene._CORNERS * h
        gm = np.asarray(data.geom_xmat[g], dtype=float).reshape(3, 3)
        out.append(np.asarray(data.geom_xpos[g], dtype=float) + local @ gm.T)
    if not out:
        return np.empty((0, 3)), np.zeros(3)
    pts = (np.vstack(out) - xb) @ Rb
    com = (np.asarray(data.subtree_com[bid], dtype=float) - xb) @ Rb
    return pts, com


def stable_candidates(pts, com, min_margin: float | None = None,
                      min_area: float | None = None) -> list[dict]:
    """Every statically stable resting face of the collision hull.

    For each distinct outward normal ``n`` of the convex hull, the support plane is the
    one touching the hull's extreme points along ``n``; the support polygon is the hull
    of those points. The face is a resting face iff the centre of mass, projected along
    ``n``, lands inside that polygon — that is the definition, and it is the same
    CoM-in-support-polygon test G6 applies to a settled asset (same
    :func:`hull_2d` / :func:`polygon_margin`, so "stable" means one thing here and there).

    Returned per candidate: the rotation ``R`` that puts ``n`` straight down by the
    smallest angle, plus the margin, the area, the CoM height above the face, and how
    far the asset would have to turn from the pose it was authored in.

    ``min_margin`` / ``min_area`` default to a fraction of the asset's own size — see
    ``MARGIN_FRAC``.
    """
    import trimesh

    pts = np.asarray(pts, dtype=float)
    if len(pts) < 4:
        return []
    hull = trimesh.Trimesh(vertices=pts).convex_hull
    V = np.asarray(hull.vertices, dtype=float)
    N = np.asarray(hull.face_normals, dtype=float)
    if not len(V) or not len(N):
        return []
    # A flat face arrives as many coplanar triangles; group them so one face is one
    # candidate. Group by a ROUNDED key but keep the EXACT normal as the representative:
    # a rounded normal is up to 0.25 deg off, which across a 0.7 m face lifts three of
    # its four corners clean out of the support band below and hides the face entirely.
    _, idx = np.unique(np.round(N, 2), axis=0, return_index=True)
    N = N[np.sort(idx)]

    diam = float(np.linalg.norm(np.ptp(V, axis=0)))
    if min_margin is None:
        min_margin = max(MIN_MARGIN_M, MARGIN_FRAC * diam)
    if min_area is None:
        min_area = max(MIN_AREA_M2, (AREA_FRAC * diam) ** 2)
    cos_dedup = np.cos(np.radians(DEDUP_DEG))
    kept: list[dict] = []
    for n in N:
        f = _face(V, n, com)
        if f is None or f["_margin"] < min_margin or f["_area"] < min_area:
            continue
        if any(float(np.dot(n, k["normal"])) > cos_dedup for k in kept):
            continue
        kept.append(f)
    return kept


def _face(V, n, com) -> dict | None:
    """The resting face of hull vertices ``V`` with outward normal ``n``: its support
    polygon (vertices within a size-relative band of the plane), the CoM margin inside
    it, its area, the CoM height above it, and the minimal rotation putting ``n``
    straight down. None when the CoM does not project inside the face."""
    n = _unit(n)
    d = V @ n
    dmax = float(d.max())
    eps = max(1e-4, 1e-3 * float(np.ptp(V, axis=0).max()))   # this close carries load
    sup = V[d > dmax - eps]
    if len(sup) < 3:
        return None
    u = np.cross(n, [0.0, 0.0, 1.0])
    u = _unit(u if np.linalg.norm(u) > 1e-6 else np.cross(n, [1.0, 0.0, 0.0]))
    v = np.cross(n, u)                     # (u, v, n) right-handed -> hull_2d is CCW
    s2 = np.c_[sup @ u, sup @ v]
    c2 = np.array([float(com @ u), float(com @ v)])
    # cheap reject first: outside the support's bounding box, it cannot be inside the
    # polygon, and this kills the great majority of hull triangles.
    if not (s2[:, 0].min() <= c2[0] <= s2[:, 0].max()
            and s2[:, 1].min() <= c2[1] <= s2[:, 1].max()):
        return None
    poly = hull_2d(s2)
    if len(poly) < 3:
        return None
    margin, area = float(polygon_margin(poly, c2)), float(_poly_area(poly))
    if margin < 0:
        return None
    R = rot_between(n, [0.0, 0.0, -1.0])
    h = dmax - float(com @ n)
    return {
        "normal": n, "R": R, "_margin": margin, "_area": area,
        # 6 dp, not 4: a 2 cm prop's resting face is ~1e-5 m^2 and would round to 0
        "margin_m": round(margin, 5),
        "area_m2": round(area, 6),
        "com_height_m": round(h, 4),
        # the quasi-static tip angle of this face: atan(margin / CoM height)
        "tip_deg": round(float(np.degrees(np.arctan2(margin, max(h, 1e-9)))), 2),
        "rotation_deg": round(rot_angle_deg(R), 1),
        "support_points": int(len(sup)),
        "support_vertices": int(len(poly)),
    }


# --- the test pose of a `loose` object, and G1's rest set --------------------
#: the rest set settles every stable pose at least this probable (trimesh's quasi-static
#: drop probability), up to REST_SET_MAX_POSES of them, the test pose first.
POSE_MIN_PROB = 0.05
REST_SET_MAX_POSES = 4
#: two poses this close in probability (p >= POSE_TIE_FRAC * p_top) tie, and the larger
#: tip angle atan(margin/h) wins. A flat object's two broad faces come out of trimesh
#: at about 0.48 each, a coin flip that should not pick the test pose.
POSE_TIE_FRAC = 0.9


def stable_poses(pts, com) -> list[dict]:
    """Every resting face of the collider hull, most probable first.

    ``trimesh.poses.compute_stable_poses`` (quasi-static drop probability) with its
    yaw stripped -- only the rotation taking the support normal to -z is kept, see the
    module docstring -- UNION :func:`stable_candidates`, whose size floors miss thin
    parts (scissors) but which catches faces trimesh's sampling does not list. A face
    only :func:`stable_candidates` found carries probability 0. Each pose: ``normal``,
    ``R``, ``prob``, ``tip_deg``, margin/area/height, ``source`` (trimesh / hull).
    """
    import trimesh

    pts = np.asarray(pts, dtype=float)
    if len(pts) < 4:
        return []
    try:
        hull = trimesh.Trimesh(vertices=pts).convex_hull
        V = np.asarray(hull.vertices, dtype=float)
    except Exception:                                               # noqa: BLE001
        return []
    cos_dedup = np.cos(np.radians(DEDUP_DEG))
    out: list[dict] = []

    def add(n, prob, source):
        for p in out:
            if float(np.dot(_unit(n), p["normal"])) > cos_dedup:
                p["prob"] = max(p["prob"], prob)
                return
        f = _face(V, n, com)
        if f is not None:
            out.append({**f, "prob": float(prob), "source": source})

    # trimesh rejection-samples the COM until one lies strictly inside the hull; with
    # sigma = 0 it redraws the same point forever when the COM is on or outside the hull
    # (seen on small props such as nuts and fruit). Such a COM gets the hull candidates
    # only.
    inside = bool(np.all(np.einsum("ij,ij->i", np.asarray(com, float) - hull.triangles_center,
                                   hull.face_normals) < 0))
    try:
        Ts, Ps = (trimesh.poses.compute_stable_poses(hull, center_mass=com, sigma=0.0,
                                                     n_samples=1, threshold=0.0)
                  if inside else ([], []))
    except Exception:                                               # noqa: BLE001
        Ts, Ps = [], []
    for Tm, p in zip(Ts, Ps):
        # the mesh-frame normal trimesh puts face down; its own yaw is discarded
        add(np.asarray(Tm)[:3, :3].T @ np.array([0.0, 0.0, -1.0]), float(p), "trimesh")
    for c in stable_candidates(pts, com):
        add(c["normal"], 0.0, "hull")
    out.sort(key=lambda p: (-p["prob"], -p["tip_deg"]))
    return out


def most_stable_pose(poses: list[dict]) -> dict | None:
    """The most stable resting face: the highest quasi-static drop
    probability (trimesh); poses within POSE_TIE_FRAC of the top tie, and the larger
    tip angle atan(margin/h) wins. None when there is no pose."""
    if not poses:
        return None
    top = max(p["prob"] for p in poses)
    tied = [p for p in poses if p["prob"] >= POSE_TIE_FRAC * top]
    return max(tied, key=lambda p: (p["tip_deg"], p["prob"]))


_TEST_POSE_CACHE: dict = {}


def _pose_summary(p: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()
            if k not in ("R", "normal", "_margin", "_area")} | {
        "quat": [round(float(x), 6) for x in mat2quat(p["R"])],
        "normal": [round(float(x), 4) for x in p["normal"]]}


def test_pose(asset_dir, model_xml: str = "model.xml") -> dict:
    """The pose a `loose` object is tested in: its most stable resting face
    (:func:`most_stable_pose` over :func:`stable_poses`). A rotation for the floor
    scene to build with (``floor_scene.build_floor_scene``); never written into the
    asset. Loose = no designed upright, so the authored pose is arbitrary: testing it
    as authored would let a shield authored on its edge rest there and tip at 0.6 deg.

    Returns ``{"ok", "R", "test_pose_from", "quat", "rotation_deg", "prob", "tip_deg",
    "source", "rank", "poses": [summaries, most probable first]}``. With no resting
    face ``ok`` is False and the object is tested as authored (``R`` None,
    ``test_pose_from: "authored"``). Cached per file version.
    """
    import mujoco
    p = Path(asset_dir) / model_xml
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    if key in _TEST_POSE_CACHE:
        return _TEST_POSE_CACHE[key]
    m = mujoco.MjModel.from_xml_path(str(p))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    pts, com = collider_cloud(m, d, bid if bid >= 0 else 1)
    poses = stable_poses(pts, com)
    out = {"n_poses": len(poses), "poses": [_pose_summary(q) for q in poses]}
    best = most_stable_pose(poses)
    if best is None:
        out.update(ok=False, R=None, test_pose_from="authored",
                   quat=[1.0, 0.0, 0.0, 0.0], rotation_deg=0.0)
    else:
        out.update(ok=True, R=best["R"], test_pose_from="stable")
        out.update({k: v for k, v in _pose_summary(best).items()
                    if k in ("quat", "rotation_deg", "prob", "tip_deg", "source",
                             "margin_m", "com_height_m", "area_m2")})
        out["rank"] = next(i for i, q in enumerate(poses) if q is best)
    _TEST_POSE_CACHE[key] = out
    return out


def rest_set(asset_dir, model_xml: str = "model.xml", top: dict | None = None) -> dict:
    """``G1.rest_set``, a diagnostic for `loose` objects: settle the test pose plus the
    stable poses with probability >= POSE_MIN_PROB (at most REST_SET_MAX_POSES in all,
    the test pose first). The verdict is G1's, in the test pose (:func:`test_pose`);
    the others are recorded. ``top`` is the G1 reading already taken in the test pose
    (reused, so the test pose is not settled twice)."""
    from simsure.sim import floor_scene
    tp = test_pose(asset_dir, model_xml)
    if not tp["ok"]:
        return {"ok": False, "reason": "no stable resting face found"}
    test_row = next(q for q in tp["poses"] if q["quat"] == tp["quat"])
    rows = [test_row] + [q for q in tp["poses"]
                         if q["prob"] >= POSE_MIN_PROB and q["quat"] != tp["quat"]]
    out_rows = []
    for i, q in enumerate(rows[:REST_SET_MAX_POSES]):
        if i == 0 and top is not None:
            s = top
        else:
            s = floor_scene.settle_on_floor(asset_dir, model_xml, pin_joints=True,
                                               pose=quat2mat(q["quat"]))
        out_rows.append({"test_pose": i == 0, "prob": q["prob"], "tip_deg": q["tip_deg"],
                         "rotation_deg": q["rotation_deg"], "quat": q["quat"],
                         "rests": bool(s.get("rests")), "tilt_deg": s.get("tilt_deg"),
                         "fatal": s.get("fatal")})
    return {"ok": True, "test_rests": out_rows[0]["rests"],
            "test_pose_from": tp["test_pose_from"],
            "n_poses": len(out_rows), "n_rest": sum(r["rests"] for r in out_rows),
            "min_prob": POSE_MIN_PROB, "poses": out_rows}


# --- baking the rotation into the MJCF ----------------------------------------
def _read_ori(el: ET.Element, deg: bool) -> np.ndarray:
    """This element's orientation as a 3x3, whichever MJCF spelling it used."""
    if (q := el.get("quat")) is not None:
        return quat2mat([float(x) for x in q.split()])
    if (a := el.get("axisangle")) is not None:
        w = [float(x) for x in a.split()]
        ang = np.radians(w[3]) if deg else w[3]
        ax = _unit(w[:3])
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
    if (e := el.get("euler")) is not None:
        w = [float(x) for x in e.split()]
        if deg:
            w = list(np.radians(w))
        R = np.eye(3)
        for ax, ang in zip("xyz", w):        # default eulerseq, intrinsic
            c, s = np.cos(ang), np.sin(ang)
            Ri = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
                  "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                  "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ax]
            R = R @ np.array(Ri, dtype=float)
        return R
    if (z := el.get("zaxis")) is not None:
        return rot_between([0.0, 0.0, 1.0], [float(x) for x in z.split()])
    if (xy := el.get("xyaxes")) is not None:
        w = [float(x) for x in xy.split()]
        x = _unit(w[:3])
        y = _unit(np.asarray(w[3:]) - np.dot(w[3:], x) * x)
        return np.column_stack([x, y, np.cross(x, y)])
    return np.eye(3)


def _write_ori(el: ET.Element, R: np.ndarray) -> None:
    """Replace whatever spelling was there with a single ``quat``."""
    for a in _ORI_ATTRS:
        el.attrib.pop(a, None)
    q = mat2quat(R)
    if np.linalg.norm(q - np.array([1.0, 0, 0, 0])) > 1e-12:
        el.set("quat", " ".join(f"{float(x):.9g}" for x in q))


def _vec(el: ET.Element, attr: str) -> np.ndarray | None:
    v = el.get(attr)
    return None if v is None else np.array([float(x) for x in v.split()], dtype=float)


def _set_vec(el: ET.Element, attr: str, v) -> None:
    el.set(attr, " ".join(f"{float(x):.9g}" for x in np.asarray(v).ravel()))


def _find_base(root: ET.Element) -> ET.Element | None:
    """The carcass body, chosen exactly as :func:`floor_scene._base_body` chooses it:
    the body named ``base``, else the first body in the worldbody."""
    for b in root.iter("body"):
        if b.get("name") == "base":
            return b
    wb = root.find("worldbody")
    return None if wb is None else wb.find("body")


#: elements inside a body whose pose is expressed in that body's frame. `joint` and
#: `freejoint` are deliberately absent: a joint on the BASE describes how the base moves
#: relative to the world, not where the asset's own geometry sits, so rotating the
#: contents must leave it alone. Joints on CHILD bodies ride along with their body's
#: quat and are never rewritten — which is what keeps every joint axis correct.
_POSED = ("geom", "body", "site", "camera", "light", "inertial")


def apply_rotation(asset_dir, R, model_xml: str = "model.xml",
                   out_xml: str | None = None, relevel: bool = True) -> dict:
    """Bake the rigid rotation ``R`` into the asset and re-level it on z=0
    (``relevel=False`` skips the re-level and the compile it needs: the floor scene
    lifts the asset itself).

    Rewrites the direct children of the base body only. Returns what it touched, or
    ``{"ok": False, "reason": ...}`` for a model whose base carries an element this
    cannot rotate (``<frame>``, ``<composite>``, …) — corrupting such an asset silently
    would be far worse than declining it.
    """
    import mujoco
    asset_dir = Path(asset_dir)
    out_xml = out_xml or model_xml
    R = np.asarray(R, dtype=float)
    tree = ET.parse(asset_dir / model_xml)
    root = tree.getroot()
    base = _find_base(root)
    if base is None:
        return {"ok": False, "reason": "no base body"}
    comp = root.find("compiler")
    deg = not (comp is not None and comp.get("angle", "degree") == "radian")

    # measure BEFORE editing: the re-levelling shift is read off the compiled original
    # and the same rotation applied to its points, so nothing has to be written, compiled
    # and re-written just to find the new floor line.
    pts = np.empty((0, 3))
    if relevel:
        m = mujoco.MjModel.from_xml_path(str(asset_dir / model_xml))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, base.get("name") or "")
        bid = bid if bid >= 0 else 1        # unnamed base: body 1, since 0 is the world
        pts, _ = collider_cloud(m, d, bid)
        Rb = np.asarray(d.xmat[bid], dtype=float).reshape(3, 3)
        Rp = np.asarray(d.xmat[int(m.body_parentid[bid])], dtype=float).reshape(3, 3)

    touched = {"geom": 0, "body": 0, "other": 0}
    for el in list(base):
        if el.tag in ("joint", "freejoint"):
            continue
        if el.tag not in _POSED:
            return {"ok": False, "reason": f"base carries un-rotatable <{el.tag}>"}
        if el.tag == "inertial" and el.get("fullinertia") is not None:
            return {"ok": False, "reason": "base <inertial> uses fullinertia"}
        if (p := _vec(el, "pos")) is not None:
            _set_vec(el, "pos", R @ p)
        if (ft := _vec(el, "fromto")) is not None and len(ft) == 6:
            _set_vec(el, "fromto", np.concatenate([R @ ft[:3], R @ ft[3:]]))
        # an isotropic diaginertia is rotation-invariant, but write the frame anyway:
        # it is correct for both cases and costs nothing.
        _write_ori(el, R @ _read_ori(el, deg))
        touched[el.tag if el.tag in touched else "other"] += 1

    # re-level: the converter's convention is that the lowest collider sits on z=0, and
    # the rotation just moved it. Expressed in the PARENT's frame, so a nested base is
    # shifted by the right vector rather than by a world one.
    pos0 = _vec(base, "pos")
    pos0 = np.zeros(3) if pos0 is None else pos0
    pos1 = pos0.copy()
    if len(pts):
        zbot = float((np.asarray(d.xpos[bid]) + (pts @ R.T) @ Rb.T)[:, 2].min())
        pos1 = pos0 + Rp.T @ np.array([0.0, 0.0, -zbot])
        _set_vec(base, "pos", pos1)
    tree.write(asset_dir / out_xml, encoding="unicode", xml_declaration=False)
    return {"ok": True, "touched": touched,
            "base_pos_before": [round(float(x), 6) for x in pos0],
            "base_pos_after": [round(float(x), 6) for x in pos1]}


# --- the rest-pose step: straighten a standing asset that does not settle ----------
#: below this the chosen rotation is the pose the asset is already in: nothing is written
IDENTITY_DEG = 0.5
#: the support classes the step runs on (`profiles.test_support`): the `standing` ones.
#: A mounted asset keeps its mount; a loose one is tested in its most stable pose
#: (:func:`test_pose`) and never rotated in the file.
STANDING_SUPPORTS = ("floor", "tabletop")
#: the model files the step rotates when present: the main model and its no-exclude twin
#: (`properties.write_noexclude`), so the two stay the same asset
MODEL_FILES = ("model.xml", "model_noexclude.xml")


def rest_pose_faces(pts, com, max_turn_deg: float | None = None,
                    max_tries: int | None = None) -> tuple[list[dict], dict]:
    """The support faces the rest-pose step settles, in the order it tries them.

    1. every face of the collider hull whose support polygon holds the CoM
       (:func:`stable_candidates`: a resting face);
    2. minus those that turn the authored up axis (+z) more than ``max_turn_deg``
       (default ``thresholds.REST_POSE_MAX_TURN_DEG``): the step straightens, it never
       lays an object down or flips it;
    3. largest face first (ties: the smaller turn), at most ``max_tries`` (default
       ``thresholds.REST_POSE_MAX_TRIES``).

    Returns ``(faces, counts)``. Each face carries ``R`` (the minimal rotation putting
    its normal straight down) and ``up_turn_deg``; ``counts`` = ``{"candidates",
    "rejected_over_max_turn"}``. Pure geometry, no mujoco."""
    from simsure.core import thresholds as T
    max_turn_deg = T.REST_POSE_MAX_TURN_DEG if max_turn_deg is None else max_turn_deg
    max_tries = T.REST_POSE_MAX_TRIES if max_tries is None else max_tries
    cands = stable_candidates(pts, com)
    for c in cands:
        c["up_turn_deg"] = round(up_turn_deg(c["R"]), 2)
    near = [c for c in cands if up_turn_deg(c["R"]) <= max_turn_deg + 1e-6]
    near.sort(key=lambda c: (-c["_area"], c["rotation_deg"]))
    return near[:max_tries], {"candidates": len(cands),
                              "rejected_over_max_turn": len(cands) - len(near)}


def _settle(asset_dir, model_xml: str, R=None) -> dict:
    """G1's settle (joints pinned), as authored or turned by ``R``. The floor scene
    rotates a scratch copy; the asset file is not written."""
    from simsure.sim import floor_scene
    return floor_scene.settle_on_floor(asset_dir, model_xml, pin_joints=True, pose=R)


def _num(x, nd: int = 2):
    return None if x is None else round(float(x), nd)


def find_rest_pose(asset_dir, model_xml: str = "model.xml", *,
                   model_files: tuple[str, ...] = MODEL_FILES,
                   max_turn_deg: float | None = None, max_tries: int | None = None,
                   apply: bool = True) -> dict:
    """Straighten an asset that does not settle as authored, in place.

    Settle the asset as authored (G1's settle, joints pinned). If it rests, nothing
    changes (``method: "already_rests"``). Else settle it turned onto each face of
    :func:`rest_pose_faces` in turn and keep the first that rests: its rotation is
    written into every file of ``model_files`` present in ``asset_dir``
    (:func:`apply_rotation`, re-levelled onto z=0), and the written model is settled
    again (``rests_after``). If no face rests, or none is within the turn bound, the
    asset is left untouched (``method: "none"``) and fails G1 as it would have.
    ``apply=False`` reports the choice without writing.

    Returns the record `convert_info.rest_pose` carries: ``ok``, ``applied``,
    ``method`` (already_rests | hull | none), ``quat`` (w, x, y, z of the rotation
    applied; identity if none), ``rotation_deg``, ``up_turn_deg``, ``tilt_before_deg``,
    ``tilt_after_deg``, ``rests_before``, ``rests_after``, ``candidates``,
    ``rejected_over_max_turn``, ``max_turn_deg``, ``trials`` (one row per settled face)
    and ``reason`` when nothing was written."""
    import mujoco
    from simsure.core import thresholds as T
    asset_dir = Path(asset_dir)
    max_turn_deg = T.REST_POSE_MAX_TURN_DEG if max_turn_deg is None else max_turn_deg
    rep: dict = {"ok": True, "applied": False, "method": None,
                 "quat": [1.0, 0.0, 0.0, 0.0], "rotation_deg": 0.0, "up_turn_deg": 0.0,
                 "max_turn_deg": max_turn_deg, "candidates": 0,
                 "rejected_over_max_turn": 0, "trials": []}
    before = _settle(asset_dir, model_xml)
    if not before.get("ok"):
        rep.update(ok=False, reason=before.get("reason") or "cannot build a floor scene")
        return rep
    rep.update(tilt_before_deg=_num(before.get("tilt_deg")),
               rests_before=bool(before.get("rests")))
    if before.get("rests"):
        rep.update(method="already_rests", tilt_after_deg=rep["tilt_before_deg"],
                   rests_after=True)
        return rep

    m = mujoco.MjModel.from_xml_path(str(asset_dir / model_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    pts, com = collider_cloud(m, d, bid if bid >= 0 else 1)
    untouched = {"tilt_after_deg": rep["tilt_before_deg"], "rests_after": False}
    if not len(pts):
        rep.update(method="none", reason="no collision geometry", **untouched)
        return rep
    faces, counts = rest_pose_faces(pts, com, max_turn_deg, max_tries)
    rep.update(counts)
    chosen = None
    for f in faces:
        s = _settle(asset_dir, model_xml, f["R"])
        rep["trials"].append({"rotation_deg": f["rotation_deg"],
                              "up_turn_deg": f["up_turn_deg"], "area_m2": f["area_m2"],
                              "margin_m": f["margin_m"],
                              "tilt_deg": _num(s.get("tilt_deg")),
                              "rests": bool(s.get("rests"))})
        if s.get("rests"):
            chosen = f
            break
    if chosen is None:
        rep.update(method="none", **untouched,
                   reason=(f"no face rested ({len(faces)} settled)" if faces else
                           f"no resting face within {max_turn_deg:g} deg of the "
                           "authored up"))
        return rep
    R = chosen["R"]
    rep.update(method="hull", quat=[round(float(x), 6) for x in mat2quat(R)],
               rotation_deg=round(rot_angle_deg(R), 2),
               up_turn_deg=round(up_turn_deg(R), 2),
               **{k: chosen[k] for k in ("area_m2", "margin_m", "com_height_m")})
    if rep["rotation_deg"] < IDENTITY_DEG:
        # the face it already stands on, so the file as authored still does not rest
        rep.update(quat=[1.0, 0.0, 0.0, 0.0], **untouched,
                   reason=f"the resting face is the authored one (within {IDENTITY_DEG} "
                          "deg); file untouched")
        return rep
    if not apply:
        rep.update(tilt_after_deg=rep["trials"][-1]["tilt_deg"], rests_after=True,
                   reason="apply=False: rotation reported only")
        return rep
    for f in model_files:
        if not (asset_dir / f).is_file():
            continue
        a = apply_rotation(asset_dir, R, f)
        if not a.get("ok"):
            # `apply_rotation` declines before it writes, and the files share one base,
            # so this can only stop on the first file, before anything changed
            raise RuntimeError(f"rest pose: cannot rotate {f}: {a.get('reason')}")
        if f == model_xml:
            rep.update(base_pos_before=a["base_pos_before"],
                       base_pos_after=a["base_pos_after"])
    rep["applied"] = True
    after = _settle(asset_dir, model_xml)
    rep.update(tilt_after_deg=_num(after.get("tilt_deg")),
               rests_after=bool(after.get("rests")))
    return rep


def standing_rest_pose(asset_dir, info: dict | None, *,
                       model_files: tuple[str, ...] = MODEL_FILES) -> dict:
    """The rest-pose step on a built model: :func:`find_rest_pose` for a standing asset
    (support ``floor`` / ``tabletop`` by `profiles.test_support` of ``info``, the
    asset's convert_info or prior fields). Any other asset is left as built and recorded
    as ``skipped``. A search that raises leaves the model as built and is recorded
    (``error``): a failed step never loses the asset."""
    from simsure.core.profiles import test_support
    support = test_support(info)
    if support not in STANDING_SUPPORTS:
        return {"ok": True, "applied": False, "method": None, "support": support,
                "skipped": "the rest-pose step re-poses standing (floor / tabletop) "
                           "assets only"}
    try:
        rep = find_rest_pose(asset_dir, model_files=model_files)
    except Exception as e:                                          # noqa: BLE001
        rep = {"ok": False, "applied": False, "method": None,
               "error": f"{type(e).__name__}: {str(e)[:300]}"}
    rep["support"] = support
    return rep


def record_fields(info: dict | None) -> dict:
    """The per-record `rest_*` fields, read off `convert_info.rest_pose` (all None where
    the step did not run)."""
    rp = (info or {}).get("rest_pose") or {}
    return {"rest_pose_applied": rp.get("applied"), "rest_pose_method": rp.get("method"),
            "rest_tilt_before": rp.get("tilt_before_deg"),
            "rest_tilt_after": rp.get("tilt_after_deg"),
            "rest_rotation_deg": rp.get("rotation_deg")}
