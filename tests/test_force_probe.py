"""force_probe application-point selection on synthetic door/drawer models:
rim pick (handle vs leaf-rim fallback), free-edge fallback, Jacobian direction."""
from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from simsure.sim.probe_scenes import _handle_point, _jac_dir, _pick_rim_point, _resolve
from simsure.sim import probe_scenes as PS


def _box_verts(cx, cy, cz, hx, hy, hz):
    return " ".join(f"{cx + sx * hx} {cy + sy * hy} {cz + sz * hz}"
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))


def _door_xml(handle_x: float) -> str:
    """Vertical-hinge door: leaf spans x in [0, 0.4], hinge axis +Z through x=0.
    The handle is a small mesh box centred at handle_x."""
    return f"""
    <mujoco>
      <asset>
        <mesh name="leafm" vertex="{_box_verts(0.2, 0.01, 0.25, 0.2, 0.01, 0.25)}"/>
        <mesh name="handm" vertex="{_box_verts(handle_x, 0.04, 0.25, 0.02, 0.02, 0.03)}"/>
      </asset>
      <worldbody>
        <geom name="carcass" type="box" size="0.05 0.05 0.5" pos="-0.15 0 0.25" group="3"/>
        <body name="leaf">
          <joint name="j" type="hinge" axis="0 0 1" range="0 1.57"/>
          <geom name="leaf_g" type="mesh" mesh="leafm" group="3"/>
          <geom name="handle_bar" type="mesh" mesh="handm" group="3"/>
          <inertial pos="0.2 0 0.25" mass="2" diaginertia="0.1 0.1 0.1"/>
        </body>
      </worldbody>
    </mujoco>"""


DRAWER_XML = f"""
    <mujoco>
      <asset>
        <mesh name="frontm" vertex="{_box_verts(0.2, -0.22, 0.3, 0.2, 0.01, 0.1)}"/>
        <mesh name="handm" vertex="{_box_verts(0.2, -0.25, 0.38, 0.03, 0.02, 0.02)}"/>
      </asset>
      <worldbody>
        <body name="leaf">
          <joint name="j" type="slide" axis="0 -1 0" range="0 0.3"/>
          <geom name="front" type="mesh" mesh="frontm" group="3"/>
          <geom name="handle_bar" type="mesh" mesh="handm" group="3"/>
          <inertial pos="0.2 -0.1 0.3" mass="2" diaginertia="0.1 0.1 0.1"/>
        </body>
      </worldbody>
    </mujoco>"""

INFO = {"target_joint": "j", "handle_body": "leaf", "handle_geom": "handle_bar"}


def _setup(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    R = _resolve(model, INFO)
    return model, data, R


class _FakeModel:
    """The two attributes `leaf_mass` reads. Lets the force law be tested at a mass
    without building a body that weighs it."""
    def __init__(self, m):
        self.jnt_bodyid = [0]
        self.body_subtreemass = [m]


def _wrong_sign_asset(tmp_path):
    """The free-standing toy with the hinge axis reversed: +q now drives the leaf INTO
    the carcass, which is exactly what a mis-inferred `joint_spec` sign produces."""
    import toy_asset as T
    xml = (T.FREE_TOY_XML.replace("{HALF_H}", "0.35").replace("{LEAF_Z}", "0.05")
           .replace('axis="0 0 -1"', 'axis="0 0 1"'))
    return T.write_asset(tmp_path, "wrong_sign", xml, {**T.INFO, "name": "wrong_sign"})


# ---- where the force is applied, and in which direction ----------------------
def test_the_pull_point_maximises_the_moment_arm_however_the_leaf_is_built():
    from simsure.sim.probe_scenes import lower_pull_point

    # a far handle is kept, at its far edge
    model, data, R = _setup(_door_xml(handle_x=0.35))
    _pick_rim_point(model, data, R)
    assert R.get("pull_point") is None            # stayed on the handle geom
    assert R["rim_arm"] == pytest.approx(0.37, abs=0.02)
    assert _handle_point(model, data, R)[0] > 0.3     # far edge, max moment arm

    # the hinge direction is tangential: no radial component, nothing along the axis
    d = _jac_dir(model, data, R)
    assert abs(d[2]) < 1e-9
    rel = _handle_point(model, data, R) - data.xanchor[R["jid"]]
    assert abs(np.dot(d, rel)) < 1e-9
    assert abs(d[1]) > 0.9                        # dominated by +/-Y at a +X point

    # pulling low keeps the arm and drops the height
    arm_before, z_before = R["rim_arm"], _handle_point(model, data, R)[2]
    z = lower_pull_point(model, data, R)
    assert z is not None and z < z_before
    assert R["rim_arm"] >= arm_before             # no torque given up to get there
    assert R["pull_point"] == "low_rim" and R["pull_height_m"] == pytest.approx(z)
    assert _handle_point(model, data, R)[2] == pytest.approx(z, abs=1e-9)

    # a hinge-side latch is rejected for the leaf's far rim
    m2, d2, R2 = _setup(_door_xml(handle_x=0.05))
    _pick_rim_point(m2, d2, R2)
    assert R2.get("pull_point") == "leaf_rim"
    assert R2["rim_arm"] == pytest.approx(0.4, abs=0.02)

    # no handle at all: the free edge, off the hinge line
    m3 = mujoco.MjModel.from_xml_string(
        _door_xml(0.35).replace('"handle_bar"', '"not_a_handle"'))
    d3 = mujoco.MjData(m3)
    mujoco.mj_forward(m3, d3)
    R3 = _resolve(m3, INFO)
    assert R3["hgeom"] < 0 and R3["fallback_local"] is not None
    assert np.linalg.norm(_handle_point(m3, d3, R3)[:2]) > 0.1

    # equal arms: the axial mid of the shaft beats a decorative tip
    bar = _box_verts(0.35, 0.04, 0.25, 0.02, 0.02, 0.20)      # shaft z in [0.05, 0.45]
    spike = "0.374 0.04 0.60"          # strictly max arm, within the 2% band
    m4, d4, R4 = _setup(_door_xml(0.35).replace(
        _box_verts(0.35, 0.04, 0.25, 0.02, 0.02, 0.03), spike + " " + bar))
    _pick_rim_point(m4, d4, R4)
    assert 0.40 <= _handle_point(m4, d4, R4)[2] <= 0.50   # max arm AND nearest mid
    assert R4["rim_arm"] == pytest.approx(0.37, abs=0.02)

    # a prismatic joint: the direction is exactly the slide axis, and the low pull
    # takes the drawer front's bottom edge
    m5 = mujoco.MjModel.from_xml_string(DRAWER_XML)
    d5 = mujoco.MjData(m5)
    mujoco.mj_forward(m5, d5)
    R5 = _resolve(m5, INFO)
    assert R5["jtype"] == "slide"
    np.testing.assert_allclose(np.abs(_jac_dir(m5, d5, R5)), [0, 1, 0], atol=1e-9)
    assert _handle_point(m5, d5, R5)[2] == pytest.approx(0.38, abs=1e-6)
    assert lower_pull_point(m5, d5, R5) == pytest.approx(0.2, abs=1e-6)


# --------------------------------------------------- force scales with the leaf
def test_the_pull_is_a_constant_force_to_weight_ratio_between_two_clamps(tmp_path):
    from toy_asset import make_toy_asset

    d = make_toy_asset(tmp_path)
    model = mujoco.MjModel.from_xml_path(str(d / "model.xml"))
    R = _resolve(model, json.loads((d / "convert_info.json").read_text()))

    # the toy door is ~4 kg (slab + handle): below the reference, so 20 N stands
    f, m = PS.test_force(model, R)
    assert m == pytest.approx(4.1, rel=0.05)
    assert f == pytest.approx(PS.REFERENCE_FORCE_N)
    # subtree mass, not the joint body's own (set-2 hangs the geoms in a child body)
    assert PS.leaf_mass(model, R) == pytest.approx(
        float(model.body_subtreemass[int(model.jnt_bodyid[R["jid"]])]))

    # above the reference mass: a constant ratio, then a hard cap
    f24, m24 = PS.test_force(_FakeModel(24.0), {"jid": 0})
    assert m24 == 24.0
    assert f24 == pytest.approx(PS.REFERENCE_FORCE_N * 24.0 / PS.REFERENCE_MASS_KG)
    assert PS.test_force(_FakeModel(5000.0), {"jid": 0})[0] == PS.MAX_TEST_FORCE_N

    # the light-leaf law is opt-in ...
    light = _FakeModel(0.2)
    assert PS.test_force(light, {"jid": 0})[0] == pytest.approx(PS.REFERENCE_FORCE_N)
    assert PS.test_force(light, {"jid": 0}, light_leaf_scaling=True)[0] < \
        PS.REFERENCE_FORCE_N

    # ... and under it force/weight no longer explodes as the leaf gets lighter
    # (constant only ABOVE the MIN_TEST_FORCE_N knee at 2 N, i.e. 0.6 kg: below it the
    # pull is smaller than the numerical noise of a contact-rich settle)
    ratios = [PS.test_force(_FakeModel(mm), {"jid": 0}, light_leaf_scaling=True)[0] / mm
              for mm in (1.0, 2.0, 6.0, 20.0)]
    assert max(ratios) == pytest.approx(min(ratios), rel=1e-9)
    # and it agrees with the unscaled law exactly at and above the reference mass
    for mm in (6.0, 20.0):
        assert PS.test_force(_FakeModel(mm), {"jid": 0}, light_leaf_scaling=True)[0] == \
            pytest.approx(PS.test_force(_FakeModel(mm), {"jid": 0})[0])
    # both clamps survive the new law
    kw = dict(light_leaf_scaling=True)
    assert PS.test_force(_FakeModel(1e-6), {"jid": 0}, **kw)[0] == PS.MIN_TEST_FORCE_N
    assert PS.test_force(_FakeModel(5000.0), {"jid": 0}, **kw)[0] == PS.MAX_TEST_FORCE_N

    # the free-edge doubling cannot escape the cap
    assert PS.free_edge_force(20.0) == pytest.approx(40.0)
    assert PS.free_edge_force(PS.MAX_TEST_FORCE_N) == PS.MAX_TEST_FORCE_N
    assert PS.free_edge_force(200.0) == PS.MAX_TEST_FORCE_N


# ---- both-direction retry (the joint sign is OUR inference) ----
def test_the_direction_retry_recovers_a_wrong_sign_hinge_and_changes_nothing_else(
        tmp_path):
    import toy_asset as T
    from simsure.verify.mujoco.force_probe import probe
    from simsure.sim.probe_scenes import flip_joint_direction
    from toy_asset import make_toy_asset

    # -- the flip itself
    model, data, R = _setup(_door_xml(handle_x=0.35))
    data.qpos[R["qadr"]] = 0.3
    mujoco.mj_forward(model, data)
    q_rest = 0.3
    axis0 = np.array(model.jnt_axis[R["jid"]], dtype=float)
    rng0 = np.array(model.jnt_range[R["jid"]], dtype=float)
    tip0 = _handle_point(model, data, R).copy()

    q1 = flip_joint_direction(model, data, R, q_rest)
    assert q1 == pytest.approx(-q_rest)
    np.testing.assert_allclose(model.jnt_axis[R["jid"]], -axis0, atol=1e-12)
    # same pose in space, and the same travel available toward each limit
    np.testing.assert_allclose(_handle_point(model, data, R), tip0, atol=1e-9)
    lo, hi = model.jnt_range[R["jid"]]
    assert (hi - q1) == pytest.approx(rng0[1] - q_rest)
    assert (q1 - lo) == pytest.approx(q_rest - rng0[0])
    # applying it twice restores the model exactly
    flip_joint_direction(model, data, R, q1)
    np.testing.assert_allclose(model.jnt_axis[R["jid"]], axis0, atol=1e-12)
    np.testing.assert_allclose(model.jnt_range[R["jid"]], rng0, atol=1e-12)
    assert data.qpos[R["qadr"]] == pytest.approx(q_rest)

    # -- the gate never flips. A wrong-sign leaf FAILS and the flipped axis is
    #    driven once more as a diagnostic, after the verdict
    d = _wrong_sign_asset(tmp_path / "wrong")
    plain = probe(d, write=False)
    assert not plain["opened"] and plain["open_fraction"] < 0.1
    assert plain["outcome"] == "stuck" and plain["opens_flipped"] is None
    retried = probe(d, write=False, try_both_directions=True)
    assert not retried["opened"] and retried["outcome"] == "stuck"
    assert retried["opens_flipped"] is True and not retried["axis_flipped"]
    assert retried["open_fraction"] == pytest.approx(plain["open_fraction"])
    assert retried["open_fraction_flipped"] > 0.667
    probe(d, try_both_directions=True)
    art = json.loads((d / "force_probe.json").read_text())
    assert art["opens_flipped"] is True and not art["flip_recovered"]

    # -- an asset that opens first try is not probed twice
    ok = probe(make_toy_asset(tmp_path / "ok"), write=False, try_both_directions=True)
    assert ok["opened"]
    assert not ok["direction_retried"] and ok["opens_flipped"] is None
    assert "open_fraction_flipped" not in ok

    # -- a jammed leaf opens neither way, and the diagnostic leaves the verdict alone.
    #    Jammed by a stop in front of it, not by joint friction: the handle pull pays
    #    the joint's frictionloss, so a high-friction joint is not a jam.
    jam_xml = (T.FREE_TOY_XML.replace("{HALF_H}", "0.35").replace("{LEAF_Z}", "0.05")
               .replace('<option timestep="0.005"/>',
                        '<option timestep="0.005"><flag filterparent="disable"/></option>')
               .replace('<body name="door"',
                        '<geom name="stop" type="box" size="0.02 0.25 0.3" '
                        'pos="0.36 -0.05 0.4" mass="1"/>\n      <body name="door"'))
    jam = T.write_asset(tmp_path / "jam", "jammed", jam_xml,
                        {**T.INFO, "name": "jammed"})
    jplain = probe(jam, write=False)
    jretried = probe(jam, write=False, try_both_directions=True)
    assert not jplain["opened"] and not jretried["opened"]
    assert jretried["opens_flipped"] is False
    assert jretried["open_fraction"] == pytest.approx(jplain["open_fraction"])
    assert jretried["q_rest"] == pytest.approx(jplain["q_rest"])
    np.testing.assert_allclose(jretried["range"], jplain["range"])


# ---- the artifact a batch driver reads ---------------------------------------
def test_the_probe_persists_its_verdict_with_the_force_that_produced_it(tmp_path):
    from simsure.verify.mujoco.force_probe import probe
    from toy_asset import make_toy_asset

    synth = tmp_path / "synth"
    synth.mkdir()
    (synth / "model.xml").write_text(_door_xml(0.35))
    (synth / "convert_info.json").write_text(json.dumps(
        {"target_joint": "j", "handle_body": "leaf", "handle_geom": "handle_bar",
         "source": "unittest"}))
    v = probe(synth)
    art = json.loads((synth / "force_probe.json").read_text())
    assert art["articulates"] == v["articulates"]
    assert "verifier" not in art and "open_fraction" in art and "gates" in art
    # robot-only findings are not on the corpus path
    assert "robot_contact" not in art["gates"] and "grasp" not in art["gates"]

    d = make_toy_asset(tmp_path / "toy")
    tv = probe(d)
    assert tv["force_source"] == "torque_law" and tv["force_law"] == "torque"
    assert probe(d, force_law="legacy_flat", write=False)["force_source"] == \
        "scaled_to_leaf_mass"
    assert tv["leaf_mass_kg"] > 0 and tv["force_N"] > 0
    assert tv["force_per_weight"] == pytest.approx(
        tv["force_N"] / (tv["leaf_mass_kg"] * 9.81), rel=1e-3)
    assert probe(d, force=37.0)["force_source"] == "explicit"

    # low_pull is off by default, and the record says where the pull landed. The toy
    # is built from primitive boxes, not meshes, so there are no vertices to choose
    # among: the point is left where _resolve put it, and the field says so.
    assert probe(d, write=False)["pull_height_m"] is None
    probe(d, low_pull=True)
    assert json.loads((d / "force_probe.json").read_text())["pull_point"] == "handle"
