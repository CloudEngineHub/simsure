"""The drive primitive (`simsure.sim.rollouts.primitives.drive` + `drive_reading`)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from simsure.sim.rollouts import monitor, primitives, protocol
from simsure.core import thresholds as T

mujoco = pytest.importorskip("mujoco")

TWO_HINGE = """
<mujoco><compiler angle="radian"/><option timestep="0.002"/><worldbody>
  <body name="base"><geom type="box" size=".2 .2 .2"/>
    <body name="door" pos=".23 -.2 0">
      <joint name="j" type="hinge" axis="0 0 -1" range="0 1.5" damping="0.05"/>
      <geom type="box" size=".01 .2 .2" pos="0 .2 0" mass="1"/>
    </body>
    <body name="flap" pos="-.23 -.2 0">
      <joint name="k" type="hinge" axis="0 0 1" range="-1.5 1.5"/>
      <geom type="box" size=".01 .2 .2" pos="0 .2 0" mass="1"/>
    </body>
  </body>
</worldbody></mujoco>"""


def _dof_apply(dadr):
    def apply(d, u):
        d.qfrc_applied[dadr] = 0.0 if u is None else u
    return apply


def _setup():
    m = mujoco.MjModel.from_xml_string(TWO_HINGE)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_a_drive_opens_at_a_capped_speed_holds_returns_and_locks_the_rest():
    m, d = _setup()
    vmax = 1.5 / T.DRIVE_OPEN_TIME_S
    speeds, sib = [], []

    def hook(i, x):
        speeds.append(abs(float(x.qvel[0])))
        sib.append(abs(float(x.qpos[1])))

    ro = primitives.drive(m, d, joint="j", apply=_dof_apply(0), effort=5.0, sign=+1,
                        on_step=hook)
    r = protocol.drive_reading(ro)
    assert [x["phase"] for x in ro.metrics] == ["open", "hold", "return", "settle"]
    assert r["opened"] and r["clean"] and r["returned"]
    assert r["open_fraction"] == pytest.approx(T.DRIVE_HOLD_FRAC, abs=0.03)
    # velocity-limited both ways: never much faster than vmax, and the return lands
    # slowly instead of slamming the closed stop
    assert max(speeds) < 1.25 * vmax
    ret = ro.phase("return")
    assert speeds[sum(x["steps"] for x in ro.metrics[:3]) - 1] < 0.1 * vmax
    assert ret["steps"] < T.DRIVE_RETURN_S / m.opt.timestep        # ended at rest
    # the other joint is locked, and unlocked again afterwards
    assert max(sib) < 1e-3
    assert tuple(m.jnt_range[1]) == (-1.5, 1.5)
    assert r["a4"]["rezero"] is True and r["n1"]["ok"]


def test_a_blocked_drive_is_stuck_with_signed_travel_and_one_segment():
    """Driving `k` toward -q swings its flap into the carcass: it must not read as
    opening however far it is pushed the other way (travel is signed)."""
    m, d = _setup()
    ro = primitives.drive(m, d, joint="k", apply=_dof_apply(1), effort=5.0, sign=-1)
    r = protocol.drive_reading(ro)
    assert [x["phase"] for x in ro.metrics] == ["open"]
    assert not r["opened"] and r["open_fraction"] < 0.1 and r["settled"] is None
    # the effort limit, not the gain, is what pushed: a stalled servo reaches it
    assert r["travel_back"] >= 0.0


def test_the_effort_is_a_limit_not_a_level():
    """A sound leaf follows the same trajectory at any sufficient limit, so a high k
    rung does not mean a harder, faster slam (the A6b/A8b k-sweep)."""
    outs = []
    for e in (2.0, 50.0):
        m, d = _setup()
        ro = primitives.drive(m, d, joint="j", apply=_dof_apply(0), effort=e, sign=+1)
        outs.append(protocol.drive_reading(ro))
    assert outs[0]["opened"] and outs[1]["opened"]
    assert outs[0]["open_fraction"] == pytest.approx(outs[1]["open_fraction"], abs=0.01)
    assert not outs[1]["diverged"]


def _ro(metrics, **extra):
    x = {"sign": 1.0, "q_rest": 0.0, "avail": 1.0, "travel_peak": 0.95,
         "travel_back": 0.0, "q_end": 0.0, "size_L0": 1.0, "size_L_end": 1.0,
         "dt": 0.002}
    x.update(extra)
    return monitor.Rollout(metrics=metrics, fatal=None, steps=0, extra=x)


def _seg(phase, pen=None, steps=500, above=0, sp=0.0, dp=0.0):
    return {"phase": phase, "steps": steps, "fatal": None, "qacc_steps_above": above,
            "pen_mm": pen or {}, "tail_rms_speed_norm": sp, "tail_disp_norm": dp}


def test_every_reading_is_a_rescore_of_stored_metrics():
    # 20 mm of static overlap at frame 0 is not the drive's; 5 mm of growth passes,
    # and a one-step glitch (max) that was never held does not count
    pen = {"base-leaf": {"start": 20.0, "max": 800.0, "held": 25.0, "end": 20.0}}
    r = protocol.drive_reading(_ro([_seg("open", pen), _seg("hold"), _seg("return"),
                                    _seg("settle", pen)]))
    assert r["pen_growth_mm"] == pytest.approx(5.0) and r["clean"]
    assert r["a4"]["rezero"] is True
    deep = {"base-leaf": {"start": 0.0, "max": 30.0, "held": 30.0, "end": 9.0}}
    r = protocol.drive_reading(_ro([_seg("open", deep), _seg("settle", deep)]))
    assert not r["clean"] and r["gates"]["penetration"] is False
    assert r["a4"]["pen_growth_mm"] == 30.0 and r["a4"]["rezero"] is False
    # sustained, not a spike — QACC_SUSTAINED_S of steps above the bar diverges
    n = int(T.QACC_SUSTAINED_S / 0.002)
    assert not protocol.drive_reading(_ro([_seg("open", above=n)]))["diverged"]
    assert protocol.drive_reading(_ro([_seg("open", above=n + 5)]))["diverged"]
    # the rest test is windowed and size-normalised
    assert protocol.rest_reading(_seg("settle", sp=T.REST_SPEED_NORM * 0.5)) is True
    assert protocol.rest_reading(_seg("settle", sp=T.REST_SPEED_NORM * 2)) is False
    assert protocol.rest_reading(_seg("settle", dp=T.REST_DISP_NORM * 2)) is False
    # N1
    assert not protocol.drive_reading(_ro([_seg("open")], size_L_end=11.0))["clean"]


def test_a_real_drive_rescores_identically_from_json():
    m, d = _setup()
    ro = primitives.drive(m, d, joint="j", apply=_dof_apply(0), effort=5.0, sign=+1)
    again = monitor.Rollout(metrics=json.loads(json.dumps(ro.metrics)), fatal=ro.fatal,
                             steps=ro.steps, extra=json.loads(json.dumps(ro.extra)))
    a, b = protocol.drive_reading(ro), protocol.drive_reading(again)
    assert {k: v for k, v in a.items()} == {k: v for k, v in b.items()}
    assert np.isfinite(a["open_fraction"])
