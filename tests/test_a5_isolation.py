"""A5 joint isolation: one joint driven with the carcass welded and the others FREE
(`force_probe.welded_rollout(watch=...)`), read by `rollouts.protocol.isolation_reading`."""
from __future__ import annotations

import json

import pytest

from simsure.sim.rollouts import primitives, protocol
from simsure.core import thresholds as T

pytest.importorskip("mujoco")

XML = """
<mujoco><compiler angle="radian"/><option timestep="0.002"/><worldbody>
  <body name="base"><geom type="box" size=".2 .2 .2" mass="5"/>
    <body name="door_a" pos="-.2 -.21 0">
      <joint name="ja" type="hinge" axis="0 0 -1" range="0 1.5" frictionloss="0.05"/>
      <geom type="box" size=".1 .005 .19" pos=".1 0 0" mass="1"/>
    </body>
    <body name="door_b" pos=".2 {by} 0">
      <joint name="jb" type="hinge" axis="0 0 1" range="0 1.5" frictionloss="0.05"/>
      <geom type="box" size="{bh} .005 .19" pos="-{bh} 0 0" mass="1"/>
    </body>
  </body>
</worldbody></mujoco>"""


def _drive(tmp_path, by, bh, exempt=None):
    from simsure.verify.mujoco import force_probe
    (tmp_path / "model.xml").write_text(XML.format(by=by, bh=bh))
    (tmp_path / "convert_info.json").write_text(
        json.dumps({"target_joint": "ja", "target_body": "door_a"}))
    w = primitives.JointWatch()
    r = force_probe.welded_rollout(tmp_path, joint="ja", at_dof=True, force_k=5.0, watch=w)
    assert r["res"]["opened"], r["res"]["outcome"]
    return protocol.isolation_reading(w, exempt)


def test_independent_doors_pass(tmp_path):
    rd = _drive(tmp_path, by=-.21, bh=.09)
    assert rd["passed"] is True and rd["n_counted"] == 1 and rd["worst"] == "jb"
    assert rd["others"]["jb"]["max_disp"] < T.a5_tol("hinge")


def test_touching_doors_fail_and_name_the_pushed_door(tmp_path):
    rd = _drive(tmp_path, by=-.222, bh=.125)
    assert rd["passed"] is False and rd["worst"] == "jb"
    assert rd["worst_ratio"] > 1.0


def test_exempt_neighbour_is_recorded_not_counted(tmp_path):
    rd = _drive(tmp_path, by=-.222, bh=.125, exempt={"jb": "wheel"})
    assert rd["passed"] is None and rd["n_counted"] == 0
    assert rd["others"]["jb"]["exempt"] == "wheel"


def test_a5_block_reads_the_perjoint_sweep():
    from simsure.verify.mujoco import release_model as D
    assert "n/a" in D.a5_block({"articulated": False})
    assert "n/a" in D.a5_block({"articulated": True, "n_articulations": 1})
    a5 = {"passed": False, "worst_other": "j_1"}
    assert D.a5_block({"articulated": True, "n_articulations": 2,
                       "perjoint": {"A5": a5}}) == a5


def _watch(peak, steps=10):
    import numpy as np
    w = primitives.JointWatch()
    w.names, w.types = ["s"], ["slide"]
    w.hist = [np.array([peak * (i + 1) / steps]) for i in range(steps)]
    w.max = w.hist[-1]
    return w


def test_own_drift_is_subtracted_and_a_drifting_joint_counts_on_its_net():
    # 103869 (PhysX-Mobility, S14): a drawer sags 9 mm whichever joint is driven (tol 5 mm)
    rd = protocol.isolation_reading(_watch(0.0045), baseline=_watch(0.004))
    assert rd["passed"] is True and rd["others"]["s"]["max_disp"] == pytest.approx(0.0005)
    rd = protocol.isolation_reading(_watch(0.02), baseline=_watch(0.019))
    assert rd["passed"] is True and rd["others"]["s"]["drifting"]
    # net 0.011 m = 2.2x: inside the 3x bar; net 0.024 m = 4.8x fails
    assert protocol.isolation_reading(_watch(0.03), baseline=_watch(0.019))["passed"] is True
    assert protocol.isolation_reading(_watch(0.03), baseline=_watch(0.006))["passed"] is False
    assert protocol.isolation_reading(_watch(0.02), baseline=_watch(0.0))["passed"] is False


BOOM = """
<mujoco><compiler angle="radian"/><option timestep="0.002"/><worldbody>
  <body name="base"><geom type="box" size=".1 .1 .1" mass="5"/>
    <body name="arm1" pos="0 0 .12">
      <joint name="j1" type="hinge" axis="0 -1 0" range="0 1.2" frictionloss="0.02"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".01" mass=".5"/>
      <body name="arm2" pos=".3 0 0">
        <joint name="j2" type="hinge" axis="0 1 0" range="-1.5 1.5" frictionloss="0.002"/>
        <geom type="capsule" fromto="0 0 0 .25 0 0" size=".01" mass=".3"/>
      </body>
    </body>
  </body>
</worldbody></mujoco>"""


def test_a_nested_child_rides_on_the_driven_joint_and_is_not_counted(tmp_path):
    """A joint nested under the driven one (a lamp boom's second link)
    moves with it through the chain. It is recorded in `chain_children`, not counted;
    two touching doors (separate parts) still fail."""
    import mujoco
    from simsure.verify.mujoco import force_probe
    (tmp_path / "model.xml").write_text(BOOM)
    (tmp_path / "convert_info.json").write_text(
        json.dumps({"target_joint": "j1", "target_body": "arm1"}))
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "model.xml"))
    assert primitives.chain_children(m, "j1") == {"j2"} and primitives.chain_children(m, "j2") == set()
    w = primitives.JointWatch()
    r = force_probe.welded_rollout(tmp_path, joint="j1", at_dof=True, force_k=5.0, watch=w)
    assert r["res"]["opened"], r["res"]["outcome"]
    assert protocol.isolation_reading(w)["passed"] is False      # the child does swing
    rd = protocol.isolation_reading(w, children=primitives.chain_children(m, "j1"))
    assert rd["passed"] is None and rd["n_counted"] == 0
    assert rd["chain_children"] == ["j2"] and rd["others"]["j2"]["chain_child"]
    # separate parts are never chain children: the touching doors still fail
    (tmp_path / "model.xml").write_text(XML.format(by=-.222, bh=.125))
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "model.xml"))
    assert primitives.chain_children(m, "ja") == set()
    assert _drive(tmp_path, by=-.222, bh=.125)["passed"] is False
