"""Wheels: detection, the roll test, the parked tip test, fused wheels, and the
A3 `rotating_part` exemption."""
import json

import mujoco

from simsure.sim import wheels as W
from simsure.sim import a3_settle
from simsure.sim.rollouts import battery


def _cart(tmp_path, name="cart", jointed=True, limited=False):
    """A 0.6 x 0.4 x 0.3 m box on four r = 0.06 m wheels with axles along y."""
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    rng = ' range="-3.14 3.14"' if limited else ""
    wheels = ""
    for i, (x, y) in enumerate(((0.25, 0.22), (0.25, -0.22), (-0.25, 0.22), (-0.25, -0.22))):
        j = f'<joint name="axle{i}" type="hinge" axis="0 1 0"{rng}/>' if jointed else ""
        wheels += (f'<body name="w{i}" pos="{x} {y} -0.15">{j}'
                   f'<geom type="cylinder" size="0.06 0.02" euler="1.5708 0 0" mass="0.5"'
                   f' friction="1.0 0.005 0.0001"/></body>')
    (d / "model.xml").write_text(f"""
    <mujoco><compiler angle="radian"/>
      <worldbody><body name="base" pos="0 0 0.21">
        <geom name="deck" type="box" size="0.3 0.2 0.08" mass="8" friction="1.0 0.005 0.0001"/>
        {wheels}
      </body></worldbody>
    </mujoco>""")
    (d / "convert_info.json").write_text(json.dumps({"name": name}))
    return d


def _model(d):
    m = mujoco.MjModel.from_xml_path(str(d / "model.xml"))
    dd = mujoco.MjData(m)
    mujoco.mj_forward(m, dd)
    return m, dd


def test_wheels_are_found_from_joints_and_round_low_geometry(tmp_path):
    m, d = _model(_cart(tmp_path))
    w = W.detect(m, d)
    assert w["status"] == "wheels" and sorted(w["wheel_joints"]) == [f"axle{i}" for i in range(4)]
    # a full-turn range counts as continuous too
    m2, d2 = _model(_cart(tmp_path, "lim", limited=True))
    assert W.detect(m2, d2)["status"] == "wheels"
    # no joints: the round low hulls are wheels fused into the body
    m3, d3 = _model(_cart(tmp_path, "fused", jointed=False))
    w3 = W.detect(m3, d3)
    assert w3["status"] == "wheels_fused" and len(w3["fused_hulls"]) == 4
    # the VLM's mobility answer alone is enough to call a jointless object wheeled
    box = tmp_path / "box"
    box.mkdir()
    (box / "model.xml").write_text('<mujoco><worldbody><body name="base">'
                                   '<geom type="box" size="0.2 0.2 0.2"/></body></worldbody></mujoco>')
    mb, db = _model(box)
    assert W.detect(mb, db)["status"] == "none"
    assert W.detect(mb, db, {"mobility": "wheels"})["status"] == "wheels_fused"


def test_a_cart_rolls_with_wheels_free_and_is_parked_with_them_locked(tmp_path):
    fb = battery.floor_battery(_cart(tmp_path))
    wh = fb["G6"]["wheels"]
    assert wh["status"] == "wheels" and wh["parked"] is True
    assert wh["roll"]["passed"] is True and wh["roll"]["travel_m"] >= wh["roll"]["need_m"]
    assert wh["roll"]["wheel_turn_rad"] > 0.5
    # parked: the floor-class threshold, whatever the support class says
    assert fb["G6"]["min_tip_deg"] == 10.0
    fused = battery.floor_battery(_cart(tmp_path, "fused", jointed=False))["G6"]["wheels"]
    assert fused["status"] == "wheels_fused" and "n/a" in fused["roll"]


def test_a3_records_but_does_not_count_a_turning_wheel(tmp_path):
    """The exemption is a named, profile-driven class."""
    from simsure.core import profiles
    assert profiles.GATE_EXEMPT_PART_CLASSES["A3"] == (W.ROTATING_PART,)
    m, d = _model(_cart(tmp_path))
    d.qvel[:] = 0.0
    # spin one wheel: welded base, no floor, the wheel keeps turning under its own speed
    adr = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "axle0")]
    d.qvel[adr] = 2.0
    r = a3_settle._settle(m, d)
    assert r["joint_drift"]["axle0"] > 1.0
    assert r["auto_opens_any"] is True and r["auto_opens"] is False
    assert r["exempt_class"] == "rotating_part" and r["exempt_joints"]["axle0"] in (
        "continuous", "wheel")
    assert r["window_s"] >= 10.0

