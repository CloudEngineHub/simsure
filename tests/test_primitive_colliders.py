"""G7 and S1 read primitive colliders, not only meshes: an all-box cabinet is judged,
not excused."""
from __future__ import annotations

import json

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from simsure.core import static_pure as SP  # noqa: E402
from simsure.verify.mujoco.static import asset as static_asset, contact as static_contact
from simsure.verify.mujoco.static import mesh as static_mesh


def _cabinet(tmp_path, *, door_half_x=0.01, axis_z=1.0, extra="", door="box"):
    """Open-front box cabinet (front at +x), door hinged at its +y edge. +q swings the
    door outward when ``axis_z`` = -1... see `_q_outward`; ``door`` picks its type."""
    geom = {"box": f'type="box" size="{door_half_x} .2 .2" pos="0 -.2 0"',
            "capsule": 'type="capsule" size=".015 .2" pos="0 -.2 0"',
            "cylinder": 'type="cylinder" size=".2 .01" pos="0 -.2 0" euler="0 90 0"'}[door]
    xml = f"""<mujoco><compiler angle="radian"/><worldbody>
  <body name="base" pos="0 0 .25">
    <geom name="back" type="box" size=".02 .2 .2" pos="-.18 0 0"/>
    <geom name="left" type="box" size=".2 .02 .2" pos="0 -.18 0"/>
    <geom name="right" type="box" size=".2 .02 .2" pos="0 .18 0"/>
    <geom name="top" type="box" size=".2 .2 .02" pos="0 0 .18"/>
    <geom name="bottom" type="box" size=".2 .2 .02" pos="0 0 -.18"/>{extra}
    <body name="door" pos=".215 .2 0">
      <joint name="j_target" type="hinge" axis="0 0 {axis_z}" range="0 1.5"/>
      <geom name="panel" {geom}/>
    </body>
  </body></worldbody></mujoco>"""
    d = tmp_path / "asset"
    d.mkdir(parents=True)
    (d / "model.xml").write_text(xml)
    (d / "convert_info.json").write_text(json.dumps({"target_joint": "j_target"}))
    return static_asset.Asset.load(d)


def test_primitive_points_cover_the_shape():
    G = mujoco.mjtGeom
    p = SP.primitive_points(int(G.mjGEOM_BOX), np.array([.1, .2, .3]))
    assert np.allclose(np.abs(p).max(0), [.1, .2, .3])
    c = SP.primitive_points(int(G.mjGEOM_CAPSULE), np.array([.05, .2, 0]))
    assert np.isclose(c[:, 2].max(), .25) and np.isclose(np.hypot(c[:, 0], c[:, 1]).max(), .05)
    y = SP.primitive_points(int(G.mjGEOM_CYLINDER), np.array([.05, .2, 0]))
    assert np.isclose(np.abs(y[:, 2]).max(), .2)
    assert SP.primitive_thickness(int(G.mjGEOM_CYLINDER), np.array([.2, .01, 0])) == pytest.approx(.02)


def test_g7_judges_an_all_primitive_object(tmp_path):
    f = static_mesh.check_g7_hygiene(_cabinet(tmp_path))
    assert f.passed is True and "n/a" not in f.detail
    assert f.detail["n_collision_meshes"] == 0 and f.detail["n_collision_primitives"] == 6


def test_g7_fails_a_wafer_box_and_says_where(tmp_path):
    f = static_mesh.check_g7_hygiene(_cabinet(tmp_path, door_half_x=0.00004))   # 0.08 mm
    assert f.passed is False and "panel" in f.detail["wafer_hulls_mm"]
    assert f.detail["wafer_joints"] == ["j_target"] and f.detail["wafer_on_carcass"] == 0


def test_g7_fails_a_duplicate_primitive(tmp_path):
    f = static_mesh.check_g7_hygiene(_cabinet(
        tmp_path, extra='\n    <geom name="back2" type="box" size=".02 .2 .2" pos="-.18 0 0"/>'))
    assert f.passed is False and f.detail["n_duplicate_shells"] == 1


@pytest.mark.parametrize("door", ["box", "capsule", "cylinder"])
def test_s1_reads_primitive_colliders(tmp_path, door):
    # +z axis at the +y edge: +q swings the free edge (-y) toward +x, i.e. outward
    out = static_contact.check_s1_inward(_cabinet(tmp_path / "out", axis_z=1.0, door=door))
    assert "n/a" not in out.detail and out.passed is True, out.detail
    inn = static_contact.check_s1_inward(_cabinet(tmp_path / "in", axis_z=-1.0, door=door))
    assert inn.passed is False and inn.detail["inward"], inn.detail
