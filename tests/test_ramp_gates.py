"""The tilt ramp: G6's critical tilt angle, I2's slip onset, the wheel roll, and the
floor friction they need."""
from __future__ import annotations

import numpy as np
import pytest

from simsure.sim import floor_scene
from simsure.core import thresholds as T
from simsure.sim import probe_scenes as PS
from simsure.sim.rollouts import battery


def _box_asset(tmp_path, name, hx, hy, hz, friction=1.5, mass=10.0):
    """A rigid box standing on its own base, with a chosen friction."""
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.xml").write_text(f"""
    <mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="base" pos="0 0 {hz}">
          <geom name="box" type="box" size="{hx} {hy} {hz}" mass="{mass}"
                friction="{friction} 0.005 0.0001" group="3"/>
        </body>
      </worldbody>
    </mujoco>""")
    return d


def _cabinet(tmp_path, name="cab"):
    """A carcass with a door on a vertical hinge — the case that makes pinning matter:
    tilted gravity swings the door open, the CoM moves downhill, and the asset tips at
    an angle that describes the door rather than the footprint."""
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.xml").write_text("""
    <mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="base" pos="0 0 0.3">
          <geom name="carcass" type="box" size="0.2 0.2 0.3" mass="20"
                friction="1.5 0.005 0.0001" group="3"/>
          <body name="leaf" pos="-0.2 0.2 0">
            <joint name="j" type="hinge" axis="0 0 1" range="0 1.5"/>
            <geom name="door" type="box" size="0.2 0.01 0.28" pos="0.2 0 0" mass="3"
                  friction="1.5 0.005 0.0001" group="3"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    return d


# --- the floor's friction -------------------------------------------------------

def test_the_floor_no_longer_decides_every_contact_and_the_tilt_is_a_rotation_of_g(
        tmp_path):
    from simsure.core.materials import MATERIALS

    d = _box_asset(tmp_path, "mu06", 0.2, 0.2, 0.2, friction=0.6)
    model, data = floor_scene.build_floor_scene(d)
    floor_scene.step_until_rest(model, data, 2.0)
    assert floor_scene.floor_friction_effective(model, data) == pytest.approx(0.6)
    # explicit, not inherited: the value is in the model rather than in MuJoCo's default
    fid = [g for g in range(model.ngeom)
           if model.geom(g).name == floor_scene.FLOOR_GEOM][0]
    assert model.geom_friction[fid][0] == pytest.approx(floor_scene.FLOOR_FRICTION[0])

    mus = [float(m.friction[0]) for m in MATERIALS.values()]
    assert mus and floor_scene.FLOOR_FRICTION[0] <= min(mus) + 1e-9
    # and the torsional/rolling terms too, for the same reason
    for i in (1, 2):
        assert floor_scene.FLOOR_FRICTION[i] <= min(
            float(m.friction[i]) for m in MATERIALS.values()) + 1e-9

    class _Opt:
        gravity = np.zeros(3)

    class _M:
        opt = _Opt()

    floor_scene.tilt_gravity(_M(), 30.0, (1.0, 0.0))
    g = _M.opt.gravity
    assert float(np.linalg.norm(g)) == pytest.approx(floor_scene.GRAVITY)
    assert g[0] == pytest.approx(floor_scene.GRAVITY * 0.5)          # sin 30
    assert g[2] == pytest.approx(-floor_scene.GRAVITY * np.cos(np.radians(30)))
    floor_scene.tilt_gravity(_M(), 0.0)
    assert _M.opt.gravity[2] == pytest.approx(-floor_scene.GRAVITY)


# --- G6: the critical tilt angle, scale-free --------------------------------------

@pytest.mark.parametrize("H", [0.03, 0.1, 1.0])
def test_the_critical_tilt_angle_is_the_boxs_own_at_every_size(tmp_path, H):
    for t, ok in ((8.0, False), (13.0, True)):
        half = (H / 2) * np.tan(np.radians(t))
        d = _box_asset(tmp_path, f"b{t}", half, half, H / 2, friction=1.5)
        g6 = battery.floor_battery(d, support="floor")["G6"]
        assert g6["passed"] is ok, (H, t, g6)
        assert g6["tip_deg"] == pytest.approx(t, abs=1.0)
        assert g6["ramp_mode"] == "tipped" and g6["ramp_agrees"] is True
        assert g6["scale"]["solref_tc"] == pytest.approx(
            T.solref_tc(g6["scale"]["size_L"], g6["scale"]["dt"]), rel=1e-3)
        if H < T.SMALL_L_M:
            assert g6["scale"]["dt"] < g6["scale"]["dt_model"]


def test_tip_or_slip_whichever_comes_first_and_the_pinning_holds(tmp_path):
    """A flat slippery slab slides at its friction angle and never reveals a tip angle;
    G6 then rests on the support-polygon angle. Pinning keeps a door shut on the
    ramp; unpinned, tilted gravity swings it."""
    slab = battery.floor_battery(_box_asset(tmp_path, "slab", 0.3, 0.3, 0.05, friction=0.5))
    assert slab["G6"]["ramp_mode"] == "slid" and slab["G6"]["ramp_tip_deg"] is None
    assert slab["G6"]["tip_deg"] == slab["G6"]["analytic_tip_deg"] > 70.0
    i2 = slab["I2"]
    assert i2["mu_effective"] == pytest.approx(0.5)
    assert i2["slip_deg"] == pytest.approx(np.degrees(np.arctan(0.5)), abs=2.5)
    assert i2["verdict"] == "consistent" and i2["passed"] is True

    cab = battery.floor_battery(_cabinet(tmp_path))
    assert cab["G6"]["leaf_drift"] < 0.02                  # pinned: radians
    d = _cabinet(tmp_path, "cab2")
    free_model, free_data = floor_scene.build_floor_scene(d, pin_joints=False)
    floor_scene.step_until_rest(free_model, free_data, 2.0)
    q0f = free_data.qpos.copy()
    floor_scene.tilt_gravity(free_model, 25.0, (0.0, 1.0))
    floor_scene.step_until_rest(free_model, free_data, 1.5)
    assert PS._leaf_drift(free_model, free_data, q0f) > 0.05


# --- I2: slip onset against the friction angle -------------------------------------

@pytest.mark.parametrize("H", [0.01, 0.2, 1.0])
def test_slip_onset_is_the_friction_angle_at_every_size(tmp_path, H):
    """Slip = sliding SPEED at a dwell end, not distance: soft-contact creep below the
    friction angle summed over a ramp read as a slip at 21 deg on a 1 cm mu=1 slab.
    No more "must slide at 45 deg", no more "exploded" on the slope."""
    d = _box_asset(tmp_path, f"s{H}", H / 2, H / 2, H / 8, friction=1.0, mass=500 * H ** 3 / 4)
    i2 = battery.floor_battery(d)["I2"]
    assert i2["mode"] == "slid"
    assert 44.0 <= i2["slip_deg"] <= 47.0
    assert i2["passed"] is True


def test_the_friction_band_follows_the_engines_cone():
    import mujoco
    lo, hi = PS._friction_band(1.0, mujoco.mjtCone.mjCONE_PYRAMIDAL)
    assert hi == pytest.approx(45.0) and lo == pytest.approx(np.degrees(np.arctan(1 / np.sqrt(2))))
    assert PS._friction_band(1.0, mujoco.mjtCone.mjCONE_ELLIPTIC) == (pytest.approx(45.0),) * 2
    assert PS._friction_band(None, 0) is None


def test_the_ramp_schedule_and_dwell_scale_with_the_object():
    a = T.ramp_angles(34.0)
    assert a[:3] == [1.0, 2.0, 3.0] and a[-1] == 34.0 and 31.0 not in a
    assert T.ramp_dwell_s(1.0) == pytest.approx(3 * np.sqrt(1.0 / T.GRAVITY))
    assert T.ramp_dwell_s(0.001) == T.RAMP_DWELL_MIN_S
    assert T.support_class({"grounding_class": "unposed"}) == "loose"
    assert T.support_class({"grounding_class": "standing", "support": "tabletop"}) == "tabletop"
    assert T.support_class({}) == "floor"
    # one rule with the scene: an `unknown` answer falls back to grounding
    from simsure.core import profiles
    assert T.support_class({"support": "unknown", "grounding_class": "unposed"}) == "loose"
    assert T.support_class({"support": "unknown"}) == "floor"
    for info in ({"support": "wall"}, {"grounding_class": "mounted"}, {"support": "loose"}):
        assert T.support_class(info) == profiles.test_support(info)


def test_i2_na_when_the_object_cannot_stand(tmp_path, monkeypatch):
    """CoM outside the support polygon after the settle (a toppled object) -> no ramp.
    G6 fails it; I2 is `n/a` with the reason, not an unmeasured `passed: None`."""
    real = PS.support_state
    monkeypatch.setattr(PS, "support_state",
                        lambda m, d, tol: {**real(m, d, tol), "margin": -0.01})
    fb = battery.floor_battery(_box_asset(tmp_path, "b", 0.1, 0.1, 0.1), support="floor")
    assert fb["G6"]["passed"] is False and fb["G6"]["reason"] == "CoM outside its support"
    assert fb["I2"]["n/a"] == "no ramp: CoM outside its support (G6 fails it)"
    assert "passed" not in fb["I2"]


def test_mixed_floor_friction_spans_the_band(tmp_path):
    """A slab of one material (0.4) with a small foot of another (0.9), each with priority
    over the floor, slips near the slab's angle. The band runs from the lowest contact
    friction to the highest, so I2 passes; a band from the highest alone ([32.5, 42])
    failed it, as it failed released assets after the per-material friction stamp."""
    d = tmp_path / "mixed"
    d.mkdir()
    (d / "model.xml").write_text("""
    <mujoco>
      <worldbody>
        <body name="base" pos="0 0 0.05">
          <geom name="slab" type="box" size="0.2 0.2 0.05" mass="10"
                friction="0.4 0.005 0.0001" priority="1" group="3"/>
          <geom name="foot" type="box" size="0.02 0.02 0.05" pos="0.18 0.18 0" mass="0.1"
                friction="0.9 0.005 0.0001" priority="1" group="3"/>
        </body>
      </worldbody>
    </mujoco>""")
    i2 = battery.floor_battery(d)["I2"]
    assert i2["mu_min"] == pytest.approx(0.4) and i2["mu_effective"] == pytest.approx(0.9)
    lo, hi = i2["friction_band_deg"]
    assert lo == pytest.approx(np.degrees(np.arctan(0.4 / np.sqrt(2))), abs=0.1)
    assert hi == pytest.approx(np.degrees(np.arctan(0.9)), abs=0.1)
    assert i2["mode"] == "slid" and lo <= i2["slip_deg"] < 32.5
    assert i2["passed"] is True


def test_the_band_over_a_friction_range():
    import mujoco
    lo, hi = PS._friction_band((0.4, 0.9), mujoco.mjtCone.mjCONE_PYRAMIDAL)
    assert lo == pytest.approx(np.degrees(np.arctan(0.4 / np.sqrt(2))))
    assert hi == pytest.approx(np.degrees(np.arctan(0.9)))
    assert PS._friction_band((0.5, 0.5), 0) == PS._friction_band(0.5, 0)
