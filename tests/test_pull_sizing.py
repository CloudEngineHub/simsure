"""The handle pull is sized on the torque left after the joint's own resistance,
capped by the free carcass, and every drive starts from one pinned settle."""
import json

import mujoco
import numpy as np
import pytest

from simsure.sim import floor_scene
from simsure.verify.mujoco import freebase_probe as fb
from tests.toy_asset import make_freestanding_toy, write_asset
from simsure.sim import probe_scenes as PS
from simsure.sim.rollouts import primitives, protocol
from simsure.core import thresholds as T

INFO = {"target_joint": "j", "handle_body": "leaf", "handle_geom": None,
        "source": "unittest"}


def _lid(frictionloss=0.0, damping=0.0, mass=2.0):
    """A flat leaf on a horizontal hinge (gravity loads the joint), welded."""
    v = " ".join(f"{0.2 + sx * 0.2} {sy * 0.02} {sz * 0.01}"
                 for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
    xml = f"""
    <mujoco><compiler angle="radian"/>
      <asset><mesh name="leafm" vertex="{v}"/></asset>
      <worldbody>
        <geom name="carcass" type="box" size="0.05 0.05 0.3" pos="-0.1 0 0.3"/>
        <body name="leaf" pos="0 0 0.6">
          <joint name="j" type="hinge" axis="0 1 0" range="-1.57 1.57"
                 frictionloss="{frictionloss}" damping="{damping}"/>
          <geom name="leaf_g" type="mesh" mesh="leafm" mass="{mass}"/>
        </body>
      </worldbody>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    R = PS._resolve(m, INFO)
    PS._pick_rim_point(m, d, R)
    return m, d, R


def test_the_pull_is_hold_plus_move_and_move_is_what_is_left():
    """HOLD = frictionloss + |gravity torque|; MOVE = max(k tau_ref, margin x need),
    need = 2 I theta / t^2 (no damping term). A pull of k tau_ref alone can sit below
    frictionloss + gravity, so a gravity-loaded lid never lifts."""
    fl, c = 0.4, 0.3
    m, d, R = _lid(frictionloss=fl, damping=c)
    t = PS.torque_force(m, d, R)
    theta = T.DRIVE_HOLD_FRAC * 1.57
    e = np.zeros(m.nv)
    e[R["dadr"]] = 1.0
    Me = np.zeros(m.nv)
    mujoco.mj_mulM(m, d, Me, e)                  # M[dadr, dadr]; `d.qM` is gone in MuJoCo 3.15
    inertia = float(Me[R["dadr"]])
    need = 2 * inertia * theta / T.DRIVE_OPEN_S ** 2
    assert t["tau_g"] > 0 and t["tau_frictionloss"] == pytest.approx(fl)
    assert t["tau_hold"] == pytest.approx(fl + t["tau_g"])
    assert t["tau_need"] == pytest.approx(need, rel=1e-9)
    assert t["tau_move"] == pytest.approx(max(PS.K_TORQUE_DEFAULT * t["tau_ref"],
                                              T.PULL_MOVE_MARGIN * need))
    assert t["torque_Nm"] == pytest.approx(t["tau_hold"] + t["tau_move"])
    assert t["force_N"] == pytest.approx(t["torque_Nm"] / t["pull_arm_m"])
    # what is left after the joint's resistance is never less than k tau_ref
    assert t["torque_Nm"] - fl - t["tau_g"] >= PS.K_TORQUE_DEFAULT * t["tau_ref"] - 1e-12

    # damping is not sized for: it leaves the pull unchanged
    t0 = PS.torque_force(*_lid(frictionloss=fl))
    assert PS.torque_force(*_lid(frictionloss=fl, damping=50.0))["torque_Nm"] == \
        pytest.approx(t0["torque_Nm"])

    # every term scales with the leaf: still scale-free (mass x 10 -> torque x 10)
    t1 = PS.torque_force(*_lid(frictionloss=0.0, damping=0.0, mass=1.0))["torque_Nm"]
    t10 = PS.torque_force(*_lid(frictionloss=0.0, damping=0.0, mass=10.0))["torque_Nm"]
    assert t10 / t1 == pytest.approx(10.0, rel=1e-6)

    # and the pull lifts the lid that k tau_ref alone leaves shut (welded, A6)
    m, d, R = _lid(frictionloss=fl)
    res = protocol.open_and_return(m, d, R, PS.torque_force(m, d, R)["force_N"],
                                   float(d.qpos[R["qadr"]]))
    assert res["opened"]


def test_the_free_carcass_caps_the_pull_at_half_its_tip_or_slide_force(tmp_path):
    asset = make_freestanding_toy(tmp_path)
    m, d = floor_scene.build_floor_scene(asset)
    primitives.settle_pinned(m, d, seconds=1.0)
    info = json.loads((asset / "convert_info.json").read_text())
    R = PS._resolve(m, info)
    PS.setup_pull(m, d, R)
    cap = PS.carcass_pull_cap(m, d, R)
    s = PS.support_state(m, d)
    W = s["mass"] * PS.GRAVITY
    assert s["margin"] > 0 and cap["pull_height_m"] > 0
    assert cap["tip_N"] == pytest.approx(W * s["margin"] / cap["pull_height_m"])
    assert cap["cap_N"] == pytest.approx(
        T.PULL_CARCASS_FRAC * min(cap["tip_N"], cap["slide_N"]))

    # A8 applies it: a 20 kg carcass whose door needs a pull above the cap is held to it
    run = fb._freebase_rollout(asset, info, None, "model.xml", force_k=200.0)
    assert run["pull_capped"] and run["force_N"] == pytest.approx(run["carcass_cap_N"],
                                                                  abs=0.01)
    assert not run["tipped"]


def _free_flap(tmp_path, name, damping):
    """A carcass on the floor with a flap authored horizontal on a horizontal hinge:
    with the joint free and no damping, it falls during the settle."""
    xml = f"""
<mujoco model="{name}"><compiler angle="radian"/><option timestep="0.002"/>
  <worldbody><body name="base" pos="0 0 0">
    <geom name="carcass" type="box" size="0.3 0.3 0.3" pos="0 0 0.3" mass="30"/>
    <body name="leaf" pos="0.3 0 0.6">
      <joint name="j" type="hinge" axis="0 1 0" range="-1.57 1.57" damping="{damping}"/>
      <geom name="leaf_g" type="box" size="0.15 0.2 0.01" pos="0.16 0 0" mass="1"/>
    </body>
  </body></worldbody>
</mujoco>"""
    return write_asset(tmp_path, name, xml, {**INFO, "name": name})


def test_every_drive_starts_from_the_same_pinned_settle(tmp_path):
    a = _free_flap(tmp_path, "undamped", 0.0)
    m, d = floor_scene.build_floor_scene(a)
    floor_scene.step_until_rest(m, d, 1.0)                     # a free (unpinned) settle
    assert abs(d.qpos[m.jnt_qposadr[1]]) > 0.5                 # it fell
    m, d = floor_scene.build_floor_scene(a)
    fl0 = m.dof_frictionloss.copy()
    primitives.settle_pinned(m, d, seconds=1.0)
    assert abs(d.qpos[m.jnt_qposadr[1]]) < 0.01                # held at the authored q
    assert np.array_equal(m.dof_frictionloss, fl0)             # and released after
    assert d.qvel[m.jnt_dofadr[1]] == 0.0

    q0 = {}
    for name, c in (("undamped", 0.0), ("damped", 5.0)):
        asset = _free_flap(tmp_path, name, c)
        run = fb._freebase_rollout(asset, {**INFO, "name": name}, None, "model.xml",
                                   force_k=1.0, drive_at_dof=True)
        q0[name] = run["q_rest"]
    assert q0["undamped"] == pytest.approx(q0["damped"], abs=0.01)
    assert abs(q0["undamped"]) < 0.01
