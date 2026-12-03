"""The loose test pose (restpose.test_pose, floor_scene pose), G8, the mount
scene (mount.py), S4 gating and the profile changes."""
import json

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("trimesh")

from simsure.sim import floor_scene, mount, restpose  # noqa: E402
from simsure.core import profiles
from simsure.sim.rollouts import battery  # noqa: E402
from simsure.sim.rollouts import primitives

# A flat "tool" authored on its thin edge and leaning 20 deg: a slab 0.30 x 0.10 x
# 0.02 m (tips at ~11 deg), so it falls over when dropped as authored.
_SLAB = """<mujoco><worldbody><body name="base" pos="0 0 0">
  <freejoint name="root"/>
  <geom type="box" size="0.15 0.01 0.05" euler="20 0 0" mass="0.3"/>
</body></worldbody></mujoco>"""
# the same slab authored upright on its edge: it rests as authored, so it is TESTED so
_SLAB_UP = _SLAB.replace(' euler="20 0 0"', "")

# A wall cabinet: back panel at +x, door hinged at the -x front edge, range 0..270 deg
# (past ~250 deg the door swings round into the wall behind it).
_CAB = """<mujoco><option timestep="0.002"/><worldbody>
  <body name="base" pos="0 0 1.5">
    <geom name="back" type="box" size="0.01 0.3 0.3" pos="0.2 0 0" mass="2"/>
    <geom name="side1" type="box" size="0.2 0.01 0.3" pos="0 0.29 0" mass="1"/>
    <geom name="side2" type="box" size="0.2 0.01 0.3" pos="0 -0.29 0" mass="1"/>
    <body name="door" pos="-0.215 0.3 0">
      <joint name="hinge" type="hinge" axis="0 0 -1" range="0 270"/>
      <geom name="door" type="box" size="0.005 0.3 0.3" pos="0 -0.3 0" mass="1"/>
    </body>
  </body></worldbody></mujoco>"""


def _asset(tmp_path, xml, info):
    d = tmp_path / "a"
    d.mkdir()
    (d / "model.xml").write_text(xml)
    (d / "convert_info.json").write_text(json.dumps(info))
    return d


def test_test_support_prior_then_grounding():
    assert profiles.test_support({"support": "ceiling", "grounding_class": "standing"}) == "ceiling"
    assert profiles.test_support({"support": "unknown", "grounding_class": "unposed"}) == "loose"
    assert profiles.test_support({"grounding_class": "mounted"}) == "wall"
    assert profiles.test_support({}) == "floor"


def test_loose_slab_tested_lying_flat(tmp_path):
    d = _asset(tmp_path, _SLAB, {"grounding_class": "unposed"})
    tp = restpose.test_pose(d)
    assert tp["ok"] and tp["test_pose_from"] == "stable"
    assert tp["prob"] > 0.3
    m, dd = floor_scene.build_floor_scene(d)
    g = int(m.body_geomadr[1]); z = dd.geom_xpos[g][2] - floor_scene.lowest_collider_z(m, dd)
    assert abs(z - 0.01) < 1e-6                         # lying on its 30 x 10 cm face
    assert not floor_scene.settle_on_floor(d, pose=None, pin_joints=True)["rests"]
    assert floor_scene.settle_on_floor(d, pin_joints=True)["rests"]
    assert sorted(p.name for p in d.iterdir()) == ["convert_info.json", "model.xml"]


def test_loose_resting_on_edge_still_tested_most_stable(tmp_path):
    """The shield case. A loose slab authored upright on its edge
    rests there, but loose has no designed upright, so it is tested on its broad face."""
    d = _asset(tmp_path, _SLAB_UP, {"grounding_class": "unposed"})
    assert floor_scene.settle_on_floor(d, pose=None, pin_joints=True)["rests"]
    tp = restpose.test_pose(d)
    assert tp["ok"] and tp["test_pose_from"] == "stable" and tp["R"] is not None
    m, dd = floor_scene.build_floor_scene(d)
    g = int(m.body_geomadr[1]); z = dd.geom_xpos[g][2] - floor_scene.lowest_collider_z(m, dd)
    assert abs(z - 0.01) < 1e-6                         # on its 30 x 10 cm face
    g6 = battery.floor_battery(d)["G6"]
    edge = 5.7                                           # atan(0.01 / 0.05): on its edge
    assert g6["tip_deg"] > 3 * edge, g6
    g8 = restpose.rest_set(d, top=floor_scene.settle_on_floor(d, pin_joints=True))
    assert g8["test_rests"] and g8["test_pose_from"] == "stable" and g8["n_poses"] >= 2


def test_standing_asset_keeps_authored_pose(tmp_path):
    d = _asset(tmp_path, _SLAB, {"grounding_class": "standing"})
    assert floor_scene.scene_rotation(d) is None


def test_g8_reuses_top_and_records_rest(tmp_path):
    d = _asset(tmp_path, _SLAB, {"grounding_class": "unposed"})
    top = floor_scene.settle_on_floor(d, pin_joints=True)
    g8 = restpose.rest_set(d, top=top)
    assert g8["test_rests"] is True and g8["poses"][0]["test_pose"]
    assert all(p["prob"] >= restpose.POSE_MIN_PROB for p in g8["poses"][1:])
    assert g8["n_poses"] >= 2


def _R(deg):
    t = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])


def test_most_stable_pose_most_probable_then_tip_angle():
    """The most probable face, however far from the authored up; a near-tie
    (within POSE_TIE_FRAC) goes to the larger tip angle."""
    flipped = {"prob": 0.44, "tip_deg": 30.0, "R": _R(154)}
    near = {"prob": 0.26, "tip_deg": 12.0, "R": _R(24)}
    rare = {"prob": 0.02, "tip_deg": 40.0, "R": _R(0)}
    assert restpose.most_stable_pose([near, flipped, rare]) is flipped
    a = {"prob": 0.48, "tip_deg": 10.0, "R": _R(0)}
    b = {"prob": 0.477, "tip_deg": 20.0, "R": _R(180)}           # AKSU's two broad faces
    assert restpose.most_stable_pose([a, b]) is b
    assert restpose.most_stable_pose([]) is None


def test_mount_scene_back_plane_catches_door(tmp_path):
    d = _asset(tmp_path, _CAB, {"target_joint": "hinge", "grounding_class": "mounted"})
    m, dd, faces = mount.build_mount_scene(d)
    assert [f["face"] for f in faces] == ["back"]
    assert faces[0]["normal"][0] > 0.99                      # back = +x, opening is -x
    sw = mount.plane_sweep(m, dd)
    assert sw["hits"] and sw["joint"] == "hinge"
    w = mount.WeldLoad(m)
    primitives.settle(m, dd, seconds=0.5, free_qadr=None, dropped=False, on_step=w)
    r = w.reading()
    assert 0.9 < r["end_load_mg"] < 1.1 and r["passed"]


def test_welded_scene_plain_when_not_mounted(tmp_path):
    d = _asset(tmp_path, _CAB, {"target_joint": "hinge", "grounding_class": "standing"})
    m, _ = mount.welded_scene(d)
    assert not mount._plane_geoms(m)


def test_ceiling_and_builtin_faces(tmp_path):
    d = _asset(tmp_path, _CAB, {"target_joint": "hinge", "support": "builtin"})
    _, _, faces = mount.build_mount_scene(d)
    assert [f["face"] for f in faces] == ["back", "bottom"]
    _, _, faces = mount.build_mount_scene(d, support="ceiling")
    assert faces[0]["normal"] == [0.0, 0.0, 1.0]


def test_loose_g1_runs_in_the_test_pose(tmp_path):
    """G8 is part of G1. A loose slab authored leaning on its edge falls over
    as authored; the floor battery's G1 settles it in its test pose, so it rests."""
    d = _asset(tmp_path, _SLAB, {"grounding_class": "unposed"})
    assert floor_scene.scene_rotation(d) is not None
    g1 = battery.floor_battery(d)["G1"]
    assert g1["rests"] is True, g1
    assert "G8" not in profiles.PROFILES["Rigid-Unposed"]
    assert "G8" not in profiles.not_applicable("Rigid-Standing")


def test_profiles_a8b_unposed():
    assert "A8b" in profiles.PROFILES["Articulated-Unposed"]
    assert "A8" not in profiles.PROFILES["Articulated-Unposed"]
    assert "N6" in profiles.DIAGNOSTIC
    mounted = profiles.PROFILES["Articulated-Mounted"]
    assert {"A3", "A4", "A6b"} <= set(mounted)
    assert "A6" in profiles.MEASURED["Articulated-Mounted"]
    assert not {"G1", "G6", "I2", "A8", "A8b"} & set(mounted)
