"""The floor scene: G1 settles with every hinge/slide pinned (A3 stays free), and
`build_floor_scene_reused` is an independent copy that rolls out exactly like a fresh
build (the A8b k-sweep reuses one compile per rung)."""
from __future__ import annotations

import mujoco
import numpy as np

from simsure.sim import a3_settle, floor_scene, mount
from simsure.sim.rollouts import battery

XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.32">
      <geom name="slab" type="box" size="0.12 0.1 0.02" mass="4" group="3"/>
      <geom name="fixed_leg" type="box" size="0.02 0.1 0.15" pos="-0.1 0 -0.17"
            mass="0.3" group="3"/>
      <body name="leg" pos="0.1 0 -0.02">
        <joint name="knee" type="hinge" axis="0 1 0" range="-1.6 1.6"
               frictionloss="1e-4"/>
        <geom name="hinged_leg" type="box" size="0.02 0.1 0.15" pos="0.05 0 -0.15"
              mass="0.3" priority="1" condim="1" group="3"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def _toy(tmp_path):
    d = tmp_path / "toy"
    d.mkdir()
    (d / "model.xml").write_text(XML)
    return d


def test_g1_pins_a_load_bearing_leg_that_folds_when_free(tmp_path):
    d = _toy(tmp_path)
    free = floor_scene.settle_on_floor(d, pin_joints=False)
    assert not free["rests"] and free["leaf_drift"] > 1.0 and free["tilt_deg"] > 20
    pinned = floor_scene.settle_on_floor(d, pin_joints=True)
    assert pinned["rests"] and pinned["leaf_drift"] < 0.01 and pinned["tilt_deg"] < 1
    g1 = battery.floor_battery(d)["G1"]
    assert g1["rests"] and g1["leaf_drift"] < 0.01


def test_a3_settle_still_runs_joints_free(tmp_path):
    d = _toy(tmp_path)
    m, dd = mount.welded_scene(d)
    a3 = a3_settle._settle(m, dd)
    # welded base: the leg swings until it meets the slab (~0.06 rad); pinned it is ~0
    assert a3["joint_drift"]["knee"] > 0.03


# --- the reused compile ------------------------------------------------------------
HINGED_BOX = """<mujoco><worldbody>
<body name="base"><geom type="box" size=".2 .2 .2" mass="5"/>
 <body name="door" pos=".2 0 0"><joint name="h" type="hinge" axis="0 0 1" range="0 1.5"/>
  <geom type="box" size=".01 .2 .2" pos="0 .2 0" mass="1"/></body>
</body></worldbody></mujoco>"""


def _roll(m, d, n=300):
    d.qfrc_applied[-1] = 0.5
    for _ in range(n):
        mujoco.mj_step(m, d)
    return np.array(d.qpos)


def test_reused_scene_matches_fresh_and_is_independent(tmp_path):
    (tmp_path / "model.xml").write_text(HINGED_BOX)
    m0, d0 = floor_scene.build_floor_scene(tmp_path)
    m1, d1 = floor_scene.build_floor_scene_reused(tmp_path)
    m2, d2 = floor_scene.build_floor_scene_reused(tmp_path)
    assert np.array_equal(d0.qpos, d1.qpos)
    m1.geom_friction[:, 0] = 0.0                    # editing one copy ...
    assert m2.geom_friction[0, 0] == m0.geom_friction[0, 0]   # ... leaves the next alone
    assert np.array_equal(_roll(m0, d0), _roll(m2, d2))
    m3, d3 = floor_scene.build_floor_scene_reused(tmp_path)  # the memo is untouched by the rollouts
    assert np.array_equal(d3.qpos, floor_scene.build_floor_scene(tmp_path)[1].qpos)
