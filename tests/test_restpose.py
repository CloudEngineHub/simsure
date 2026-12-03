"""Rest poses: the rotation helpers, the support-face search, `apply_rotation` is RIGID,
and the rest-pose step (face selection, first face that rests, standing only)."""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from simsure.sim import floor_scene, restpose
from tests.toy_asset import make_toy_asset, write_asset

# a rigid prop authored lying on a slanted face: a 40 deg wedge under a tall box, so the
# box's own +z is 40 deg off the only face it can stand on. Dropped as authored it flops.
TIPPED_XML = """
<mujoco model="tipped_block">
  <compiler angle="degree"/>
  <option timestep="0.005"/>
  <worldbody>
    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
      <geom name="block" type="box" size="0.15 0.15 0.30" pos="0 0 0.30"
            euler="0 40 0" rgba="0.6 0.5 0.4 1" mass="8"/>
    </body>
  </worldbody>
</mujoco>
"""

FRAME_XML = """
<mujoco model="framed">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
      <frame pos="0 0 0.2">
        <geom name="block" type="box" size="0.2 0.2 0.2" mass="4"/>
      </frame>
    </body>
  </worldbody>
</mujoco>
"""

RIGID_INFO = {"name": "block", "source": "synthetic-test", "kinematics": "rigid"}

UPRIGHT_XML = """
<mujoco model="upright_block">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <body name="base" pos="0 0 0">
      <freejoint name="root"/>
      <geom name="block" type="box" size="0.2 0.15 0.10" pos="0 0 0.10"
            rgba="0.6 0.5 0.4 1" mass="8"/>
    </body>
  </worldbody>
</mujoco>
"""

#: an 8 x 8 x 60 cm stick authored 10 deg off its end: it tips (critical angle ~7.6 deg),
#: so it falls as authored, and a 10 deg straightening (inside the 15 deg bound) stands
#: it up
SLIGHT_XML = (TIPPED_XML.replace('size="0.15 0.15 0.30"', 'size="0.04 0.04 0.30"')
                        .replace('euler="0 40 0"', 'euler="0 10 0"'))


def _rot(axis, deg):
    return restpose.quat2mat(
        np.concatenate([[np.cos(np.radians(deg) / 2)],
                        restpose._unit(axis) * np.sin(np.radians(deg) / 2)]))


def _cloud(asset_dir, xml="model.xml"):
    """Collider points + CoM in the base body's own frame."""
    m = mujoco.MjModel.from_xml_path(str(Path(asset_dir) / xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    return restpose.collider_cloud(m, d, bid)


def _joint_axis_world(asset_dir, jname, xml="model.xml", q=0.0):
    m = mujoco.MjModel.from_xml_path(str(Path(asset_dir) / xml))
    d = mujoco.MjData(m)
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
    d.qpos[m.jnt_qposadr[jid]] = q
    mujoco.mj_forward(m, d)
    return np.asarray(d.xaxis[jid], dtype=float).copy()


def _box_pts(hx, hy, hz):
    return np.array([[sx * hx, sy * hy, sz * hz]
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)


# --- rotation helpers ---------------------------------------------------------
def test_the_rotation_helpers_are_proper_minimal_and_invertible():
    a, b = restpose._unit([1.0, 2.0, 3.0]), np.array([0.0, 0.0, -1.0])
    R = restpose.rot_between(a, b)
    np.testing.assert_allclose(R @ a, b, atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0)

    # the degenerate pairs: identical and opposite vectors
    z = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(restpose.rot_between(z, z), np.eye(3), atol=1e-12)
    Rz = restpose.rot_between(z, -z)
    np.testing.assert_allclose(Rz @ z, -z, atol=1e-9)
    assert np.linalg.det(Rz) == pytest.approx(1.0)

    # quat <-> matrix roundtrip, and the reported angle
    Q = _rot([1.0, -2.0, 0.5], 37.0)
    np.testing.assert_allclose(restpose.quat2mat(restpose.mat2quat(Q)), Q, atol=1e-12)
    assert restpose.rot_angle_deg(Q) == pytest.approx(37.0, abs=1e-6)


# --- support-plane enumeration ------------------------------------------------
def test_a_resting_face_needs_the_com_over_it_and_a_real_footprint():
    """The definition of a candidate."""
    pts = _box_pts(0.3, 0.2, 0.1)
    c = restpose.stable_candidates(pts, np.zeros(3))
    assert len(c) == 6
    # 2 x each of the three face areas: 0.24, 0.12, 0.08 m^2
    assert sorted(round(x["area_m2"], 4) for x in c) == [0.08, 0.08, 0.12, 0.12,
                                                        0.24, 0.24]
    assert all(x["margin_m"] > 0 for x in c)

    # shift the CoM past one face's edge and that face stops being a candidate
    off = restpose.stable_candidates(pts, np.array([0.35, 0.0, 0.0]))
    assert not any(abs(x["normal"][2]) > 0.9 for x in off)     # both flat faces gone
    assert any(abs(x["normal"][0]) > 0.9 for x in off)         # the end faces remain

    # a knife edge is not a footprint
    sliver = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0005, 0.0005, 0.0],
                       [0.0005, 0.0002, 0.4]])
    assert restpose.stable_candidates(sliver, sliver.mean(0)) == []

    # ... but a small prop keeps its faces, because the floors scale
    tiny = _box_pts(0.004, 0.004, 0.010)          # 8 x 8 x 20 mm
    assert len(restpose.stable_candidates(tiny, np.zeros(3))) == 6
    assert restpose.stable_candidates(tiny, np.zeros(3),
                                      min_margin=0.005, min_area=1e-4) == []


# --- apply_rotation is a RIGID rotation of the whole asset --------------------
def test_apply_rotation_is_a_rigid_rotation_of_the_whole_asset(tmp_path):
    d = make_toy_asset(tmp_path / "toy")
    m0 = mujoco.MjModel.from_xml_path(str(d / "model.xml"))
    pts0, com0 = _cloud(d)
    j0 = ET.tostring(ET.parse(d / "model.xml").getroot().iter("joint").__next__())
    ax0 = _joint_axis_world(d, "door_hinge")

    def leaf_pts(q):
        """The handle's position in the base body's frame at hinge angle q."""
        m = mujoco.MjModel.from_xml_path(str(d / "model.xml"))
        dd = mujoco.MjData(m)
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge")
        dd.qpos[m.jnt_qposadr[jid]] = q
        mujoco.mj_forward(m, dd)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "handle_bar")
        return (np.asarray(dd.geom_xpos[gid]) - np.asarray(dd.xpos[bid])) \
            @ np.asarray(dd.xmat[bid]).reshape(3, 3)

    swing0 = {q: leaf_pts(q) for q in (0.0, 0.7, 1.5)}

    R = _rot([0.2, -0.7, 0.4], 47.0)
    assert restpose.apply_rotation(d, R)["ok"]

    # every collider point and the CoM move by exactly R
    pts1, com1 = _cloud(d)
    np.testing.assert_allclose(pts1, pts0 @ R.T, atol=1e-7)
    np.testing.assert_allclose(com1, R @ com0, atol=1e-7)

    # nothing was resized or reweighed, and every pairwise distance survives
    m1 = mujoco.MjModel.from_xml_path(str(d / "model.xml"))
    np.testing.assert_allclose(m1.geom_size, m0.geom_size, atol=0)
    np.testing.assert_allclose(m1.body_mass, m0.body_mass, atol=1e-12)
    for i in (0, 3, 7, 11):
        np.testing.assert_allclose(np.linalg.norm(pts1 - pts1[i], axis=1),
                                   np.linalg.norm(pts0 - pts0[i], axis=1), atol=1e-7)

    # the <joint> element is byte-identical and its WORLD axis is R @ old
    assert ET.tostring(ET.parse(d / "model.xml").getroot().iter("joint").__next__()) == j0
    np.testing.assert_allclose(_joint_axis_world(d, "door_hinge"), R @ ax0, atol=1e-7)
    # and the whole articulated motion is the same motion, rotated — not just at q=0
    for q, p in swing0.items():
        np.testing.assert_allclose(leaf_pts(q), R @ p, atol=1e-7)

    # the rotation can be undone exactly
    restpose.apply_rotation(d, R.T)
    np.testing.assert_allclose(_cloud(d)[0], pts0, atol=1e-7)

    # on an asset carrying euler=, the rotation COMPOSES with it rather than
    # replacing it, and survives the degree/radian compiler setting; -40 deg exactly
    # undoes the authored euler, so the block is axis-aligned again ...
    t = write_asset(tmp_path / "tip", "block", TIPPED_XML, RIGID_INFO)
    tp0, _ = _cloud(t)
    Rt = _rot([0.0, 1.0, 0.0], -40.0)
    restpose.apply_rotation(t, Rt)
    tp1, _ = _cloud(t)
    np.testing.assert_allclose(tp1, tp0 @ Rt.T, atol=1e-7)
    np.testing.assert_allclose(np.ptp(tp1, axis=0), [0.3, 0.3, 0.6], atol=1e-6)
    # ... and the base is re-levelled onto z=0
    mt = mujoco.MjModel.from_xml_path(str(t / "model.xml"))
    dt = mujoco.MjData(mt)
    mujoco.mj_forward(mt, dt)
    assert floor_scene.lowest_collider_z(mt, dt) == pytest.approx(0.0, abs=1e-6)

    # a <frame> base is DECLINED, and nothing is written
    f = write_asset(tmp_path / "frame", "framed", FRAME_XML, RIGID_INFO)
    before = (f / "model.xml").read_text()
    r = restpose.apply_rotation(f, _rot([1.0, 0.0, 0.0], 20.0))
    assert not r["ok"] and "frame" in r["reason"]
    assert (f / "model.xml").read_text() == before


def test_stable_poses_returns_when_the_com_is_outside_the_hull():
    """trimesh's COM sampler never returns for a COM on/outside the hull (sigma = 0): the
    hull candidates answer instead of a hang (SimReady nuts hung 24 h)."""
    import signal
    pts = np.array([[x, y, z] for x in (0, .1) for y in (0, .1) for z in (0, .02)], float)

    def _hang(*_):
        raise TimeoutError("stable_poses hung")
    signal.signal(signal.SIGALRM, _hang)
    signal.alarm(20)
    try:
        out = restpose.stable_poses(pts, np.array([0.05, 0.05, 0.5]))   # COM far above
        inside = restpose.stable_poses(pts, np.array([0.05, 0.05, 0.01]))
    finally:
        signal.alarm(0)
    assert all(p["source"] == "hull" for p in out)
    assert any(p["source"] == "trimesh" for p in inside)


# --- the rest-pose step: which faces it tries ------------------------------------
def test_rest_pose_faces_keeps_only_faces_that_hold_the_com():
    """A face is tried only if the CoM projects inside its support polygon."""
    R = _rot([0.0, 1.0, 0.0], 10.0)                 # a box authored 10 deg off its base
    pts = _box_pts(0.3, 0.2, 0.1) @ R.T
    faces, n = restpose.rest_pose_faces(pts, np.zeros(3))
    assert n == {"candidates": 6, "rejected_over_max_turn": 5}
    assert len(faces) == 1 and faces[0]["up_turn_deg"] == pytest.approx(10.0, abs=0.01)
    np.testing.assert_allclose(faces[0]["R"] @ R, np.eye(3), atol=1e-9)   # undoes the tilt
    # the CoM moved past the base's edge: the base no longer holds it, so it is not tried
    off, n_off = restpose.rest_pose_faces(pts, R @ np.array([0.35, 0.0, 0.0]))
    assert off == [] and n_off["candidates"] < 6


def test_rest_pose_faces_only_straightens():
    """Faces that turn the authored up more than REST_POSE_MAX_TURN_DEG are dropped."""
    from simsure.core.thresholds import REST_POSE_MAX_TURN_DEG
    assert REST_POSE_MAX_TURN_DEG == 15.0
    for deg, kept in ((14.0, 1), (16.0, 0), (45.0, 0)):
        pts = _box_pts(0.3, 0.2, 0.1) @ _rot([1.0, 0.0, 0.0], deg).T
        faces, n = restpose.rest_pose_faces(pts, np.zeros(3))
        assert len(faces) == kept, deg
        assert n["rejected_over_max_turn"] == 6 - kept
        assert all(f["up_turn_deg"] <= REST_POSE_MAX_TURN_DEG for f in faces)
    # the bound is a parameter: lifted, the 45 deg box offers all six faces
    pts = _box_pts(0.3, 0.2, 0.1) @ _rot([1.0, 0.0, 0.0], 45.0).T
    assert len(restpose.rest_pose_faces(pts, np.zeros(3), max_turn_deg=180.0)[0]) == 6


def test_rest_pose_faces_tries_at_most_six_largest_first(monkeypatch):
    """Up to REST_POSE_MAX_TRIES faces, largest first (ties: the smaller turn)."""
    from simsure.core.thresholds import REST_POSE_MAX_TRIES
    assert REST_POSE_MAX_TRIES == 6

    def cand(deg, area):
        R = _rot([0.0, 1.0, 0.0], deg)
        return {"R": R, "normal": R.T @ [0.0, 0.0, -1.0], "_area": area,
                "area_m2": area, "rotation_deg": deg, "margin_m": 0.01}
    near = [cand(d, a) for d, a in ((2, .1), (4, .9), (6, .5), (8, .5), (10, .3), (11, .2),
                                    (12, .8), (13, .05), (14, .6))]
    far = [cand(40, 5.0), cand(90, 9.0)]            # the two largest, but too far
    monkeypatch.setattr(restpose, "stable_candidates", lambda pts, com: near + far)
    faces, n = restpose.rest_pose_faces(np.zeros((8, 3)), np.zeros(3))
    assert n == {"candidates": 11, "rejected_over_max_turn": 2}
    assert [(f["rotation_deg"], f["_area"]) for f in faces] == [
        (4, .9), (12, .8), (14, .6), (6, .5), (8, .5), (10, .3)]
    assert len(restpose.rest_pose_faces(np.zeros((8, 3)), np.zeros(3), max_tries=2)[0]) == 2


# --- the rest-pose step: which face it keeps ------------------------------------
def _scripted(monkeypatch, faces_deg, rests_at):
    """`rest_pose_faces` -> faces turning `faces_deg` about y; `_settle` -> the authored
    pose never rests, a turned one rests iff its angle is in `rests_at`, and the written
    model rests. Returns the settle log."""
    faces = [{"R": _rot([0.0, 1.0, 0.0], d), "rotation_deg": d, "up_turn_deg": d,
              "area_m2": 0.1, "margin_m": 0.01, "com_height_m": 0.1} for d in faces_deg]
    monkeypatch.setattr(restpose, "rest_pose_faces",
                        lambda pts, com, *a, **k: (faces, {"candidates": len(faces),
                                                           "rejected_over_max_turn": 0}))
    log = []

    def settle(asset_dir, model_xml, R=None):
        if R is None:
            log.append("authored")
            ok = len(log) > 1 and any(isinstance(x, float) and x in rests_at for x in log)
            return {"ok": True, "rests": ok, "tilt_deg": 0.0 if ok else 30.0}
        deg = round(restpose.rot_angle_deg(R), 6)
        log.append(deg)
        return {"ok": True, "rests": deg in rests_at, "tilt_deg": 0.0 if deg in rests_at else 30.0}
    monkeypatch.setattr(restpose, "_settle", settle)
    return log


def test_find_rest_pose_keeps_the_first_face_that_rests(tmp_path, monkeypatch):
    d = write_asset(tmp_path / "b", "block", UPRIGHT_XML, RIGID_INFO)
    (d / "model_noexclude.xml").write_text((d / "model.xml").read_text())
    pts0, _ = _cloud(d)
    log = _scripted(monkeypatch, [4.0, 8.0, 12.0], rests_at={8.0, 12.0})
    r = restpose.find_rest_pose(d)
    # settled as authored, then 4 (falls) and 8 (rests); 12 is never tried; then the
    # written model once more
    assert log == ["authored", 4.0, 8.0, "authored"]
    assert r["applied"] and r["method"] == "hull" and r["rests_after"]
    assert r["rotation_deg"] == pytest.approx(8.0) and len(r["trials"]) == 2
    assert [t["rests"] for t in r["trials"]] == [False, True]
    # the 8 deg face is what was written, into both model files
    R8 = _rot([0.0, 1.0, 0.0], 8.0)
    np.testing.assert_allclose(_cloud(d)[0], pts0 @ R8.T, atol=1e-7)
    np.testing.assert_allclose(_cloud(d, "model_noexclude.xml")[0], pts0 @ R8.T, atol=1e-7)
    np.testing.assert_allclose(restpose.quat2mat(r["quat"]), R8, atol=1e-5)


def test_find_rest_pose_writes_nothing_when_no_face_rests(tmp_path, monkeypatch):
    d = write_asset(tmp_path / "b", "block", UPRIGHT_XML, RIGID_INFO)
    before = (d / "model.xml").read_text()
    log = _scripted(monkeypatch, [4.0, 8.0, 12.0], rests_at=set())
    r = restpose.find_rest_pose(d)
    assert log == ["authored", 4.0, 8.0, 12.0]
    assert not r["applied"] and r["method"] == "none" and r["rests_after"] is False
    assert r["quat"] == [1.0, 0.0, 0.0, 0.0] and len(r["trials"]) == 3
    assert (d / "model.xml").read_text() == before


# --- the rest-pose step on real settles --------------------------------------------
def test_rest_pose_step_straightens_a_standing_asset_and_nothing_else(tmp_path):
    # a stick 10 deg off its end falls as authored; the step stands it up
    s = write_asset(tmp_path / "stick", "block", SLIGHT_XML, RIGID_INFO)
    assert not floor_scene.settle_on_floor(s, pin_joints=True)["rests"]
    r = restpose.standing_rest_pose(s, {"support": "floor"})
    assert r["applied"] and r["rests_after"] and r["support"] == "floor"
    assert r["rotation_deg"] == pytest.approx(10.0, abs=0.5)
    assert r["tilt_before_deg"] > floor_scene.TILT_FAIL_DEG > r["tilt_after_deg"]
    assert floor_scene.settle_on_floor(s, pin_joints=True)["rests"]
    # ... and running it again changes nothing
    xml1 = (s / "model.xml").read_text()
    again = restpose.standing_rest_pose(s, {"support": "floor"})
    assert again["method"] == "already_rests" and not again["applied"]
    assert (s / "model.xml").read_text() == xml1

    # an asset that rests as authored is not touched
    u = write_asset(tmp_path / "up", "block", UPRIGHT_XML, RIGID_INFO)
    before = (u / "model.xml").read_text()
    ur = restpose.standing_rest_pose(u, {})            # no prior: scored as standing
    assert ur["method"] == "already_rests" and ur["support"] == "floor"
    assert (u / "model.xml").read_text() == before

    # a block that rests only 40-50 deg away is left as authored: it fails G1
    t = write_asset(tmp_path / "tip", "block", TIPPED_XML, RIGID_INFO)
    before = (t / "model.xml").read_text()
    tr = restpose.standing_rest_pose(t, {"support": "tabletop"})
    assert tr["method"] == "none" and not tr["applied"] and tr["trials"] == []
    assert tr["rejected_over_max_turn"] == tr["candidates"] > 0
    assert (t / "model.xml").read_text() == before

    # mounted and unposed assets are never re-posed
    for support in ("wall", "ceiling", "builtin", "loose"):
        m = write_asset(tmp_path / support, "block", SLIGHT_XML, RIGID_INFO)
        before = (m / "model.xml").read_text()
        mr = restpose.standing_rest_pose(m, {"support": support})
        assert mr["skipped"] and not mr["applied"] and mr["support"] == support
        assert (m / "model.xml").read_text() == before
    assert restpose.standing_rest_pose(
        write_asset(tmp_path / "g", "block", SLIGHT_XML, RIGID_INFO),
        {"grounding_class": "mounted"})["skipped"]


def test_record_fields_read_the_step_record():
    assert restpose.record_fields({"rest_pose": None}) == {
        "rest_pose_applied": None, "rest_pose_method": None, "rest_tilt_before": None,
        "rest_tilt_after": None, "rest_rotation_deg": None}
    rec = {"applied": True, "method": "hull", "tilt_before_deg": 80.0,
           "tilt_after_deg": 0.1, "rotation_deg": 10.0}
    assert restpose.record_fields({"rest_pose": rec}) == {
        "rest_pose_applied": True, "rest_pose_method": "hull", "rest_tilt_before": 80.0,
        "rest_tilt_after": 0.1, "rest_rotation_deg": 10.0}
