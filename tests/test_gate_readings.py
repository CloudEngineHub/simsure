"""Release checks I2, rigid-fallback tier, N1, A3, G7 and A5, and the base-build mass
source."""
from __future__ import annotations

import numpy as np
import pytest

from simsure.core import criteria
from research_fixtures import _dyn, _static


# --- I2 ---------------------------------------------------------------------------
def test_i2_reads_the_onset_bracket_with_a_5_deg_tolerance():
    from simsure.core import thresholds as T
    from simsure.core.readings import i2_verdict
    assert T.I2_SLIP_TOL_DEG == 5.0
    band = (19.47, 26.57)
    # slipped at 30, held at 29: onset in (29, 30], inside hi + 5 -> consistent
    assert i2_verdict("slid", 30.0, 29.0, None, band) == "consistent"
    # held past hi + tol: it stuck
    assert i2_verdict("slid", 34.0, 32.0, None, band) == "sticks"
    # was already slipping below lo - tol: it skated
    assert i2_verdict("slid", 14.0, 13.0, None, band) == "skates"
    assert i2_verdict("slid", 15.0, 14.0, None, band) == "consistent"
    # tipped first: the bracket's low end decides
    assert i2_verdict("tipped", None, 31.0, 32.0, band) == "consistent"
    assert i2_verdict("tipped", None, 33.0, 34.0, band) == "sticks"
    assert i2_verdict("held", None, 40.0, None, band) == "sticks"
    # a 3 deg tolerance on slip's top end would fail the first case
    assert i2_verdict("slid", 30.0, None, None, band, tol=3.0) == "sticks"


def test_criteria_rejudges_a_stored_i2_record():
    d = _dyn()
    d["I2_slip"] = {"passed": False, "verdict": "sticks", "mode": "slid", "slip_deg": 30.0,
                    "held_deg": 29.0, "friction_band_deg": [19.47, 26.57]}
    assert criteria.judge(_static(), d, articulated=True).accepted
    d["I2_slip"].update(slip_deg=34.0, held_deg=32.0)
    v = criteria.judge(_static(), d, articulated=True)
    assert not v.accepted and "I2" in v.failed_gates
    # no reading to re-judge: the stored answer stands
    d["I2_slip"] = {"passed": False}
    assert "I2" in criteria.judge(_static(), d, articulated=True).failed_gates


# --- rigid fallback tier --------------------------------------------------------------
def test_ship_tier_keeps_the_rigid_fallback_apart():
    from research_fixtures import _release
    v = criteria.judge_object(_static(), _dyn(), articulated=True)
    assert v.tier == "verified" and v.ship_tier == "verified_articulated"
    v = criteria.judge_object(_static(), _dyn(opens=False), articulated=False)
    assert v.ship_tier == "verified_rigid"
    rec = {**_dyn(opens=False), "perjoint": {"release": _release(rigid=True)}}
    v = criteria.judge_object(_static(), rec, articulated=True)
    assert v.tier == "verified" and v.ship_tier == "verified_rigid_fallback"
    assert v.as_record()["ship_tier"] == "verified_rigid_fallback"
    v = criteria.judge_object(_static(), _dyn(opens=False), articulated=True)
    assert v.ship_tier == "partial" == v.tier
    assert criteria.judge_object(None, None, articulated=True).ship_tier == "no_record"
    assert set(criteria.SHIP_TIERS) >= {"verified_articulated", "verified_rigid",
                                        "verified_rigid_fallback"}


# --- N1 ---------------------------------------------------------------------------------
_CNSTRFULL = {"code": "physics.warning.cnstrfull", "severity": "fail",
              "detail": {"warnings": ["CNSTRFULL"], "step": 52}}


def test_n1_cnstrfull_is_not_divergence():
    from simsure.core.readings import memory_full, n1_reading
    rec = {"G1_floor_settle": {"rests": True, "fatal": _CNSTRFULL}}
    r = n1_reading(rec)
    assert r["passed"] is None and r["n_memory_full"] == 1 and "arena" in r["reason"]
    assert memory_full(rec)
    rec["G6_stability"] = {"fatal": {"code": "physics.qacc.explode"}}
    r = n1_reading(rec)
    assert r["passed"] is False and r["gates"] == ["G6_stability"]
    assert n1_reading({"G1_floor_settle": {"rests": True}})["passed"] is True
    assert not memory_full({"G1_floor_settle": {"rests": True}})
    # a fatal inside a sweep's trials counts; an object with only n/a gates is undecided
    boom = {"code": "physics.warning.BADQACC"}
    r = n1_reading({"A6b_joint_dof": {"trials": [{"k": 1, "fatal": None},
                                                 {"k": 2, "fatal": boom}]}})
    assert r["passed"] is False and r["gates"] == ["A6b_joint_dof"] and r["fatal"] == boom
    assert n1_reading({"A8_free_base": {"n/a": "x"}})["passed"] is None
    # criteria re-reads a stored record: CNSTRFULL alone is not_measured, not diverges
    d = _dyn()
    d["G1_floor_settle"]["fatal"] = _CNSTRFULL
    d["N1_divergence"] = {"passed": False, "fatal": _CNSTRFULL}
    v = criteria.judge(_static(), d, articulated=True)
    assert "N1" not in v.failed_gates and "N1" in v.unmeasured


def test_arena_is_sized_from_the_hulls_and_raised(tmp_path):
    from simsure.core import mjcf_text
    from simsure.refine.convert import mjcf_edit
    from simsure.verify.mujoco.dynamic import raise_memory
    from simsure.core import thresholds as T
    assert mjcf_text.arena_mb(1) == T.ARENA_MIN_MB
    assert mjcf_text.arena_mb(517) > 244            # PhysX-Mobility 100412 used 244 MB
    assert mjcf_text.arena_mb(100000) == T.ARENA_MAX_MB
    xml = ('<mujoco model="m">\n  <option noslip_iterations="10"/>\n  <worldbody>'
           '<geom name="a" type="box" size="1 1 1" group="3"/></worldbody>\n</mujoco>')
    out = mjcf_text.with_memory(xml, 100)
    assert mjcf_text.model_memory_mb(out) == 100 and out.count("<size") == 1
    assert mjcf_text.model_memory_mb(mjcf_text.with_memory(out, 300)) == 300
    assert mjcf_text.model_memory_mb(xml) is None
    mujoco = pytest.importorskip("mujoco")
    (tmp_path / "model.xml").write_text(out)
    assert raise_memory(tmp_path, 4) == (100.0, 400)
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "model.xml"))
    assert m.narena == 400 * 2 ** 20
    # the gate: noslip on the frictionloss arm also sizes the arena
    from simsure.core.arms import Repairs
    assert mjcf_text.model_memory_mb(mjcf_edit.noslip_option(xml, Repairs(frictionloss=True))) \
        == T.ARENA_MIN_MB


# --- A3 ---------------------------------------------------------------------------------
def _traj(q_end, q0=0.0, n=201, t_stop=1.0, overshoot=0.0):
    t = np.linspace(0.0, 10.0, n)
    q = q0 + (q_end - q0) * np.clip(t / t_stop, 0, 1)
    if overshoot:
        q = q + overshoot * np.exp(-((t - t_stop) ** 2) / 0.05)
    return t, q


def test_a3_motion_and_cases():
    from simsure.core import readings
    bar = 0.087
    # a door at q0=0 with range [0, 1.57] swings open to 1.0 and stops; it fell
    t, q = _traj(1.0)
    m = readings.a3_motion(t, q, 0.0, 0.0, 1.57, bar, role="closure", d_pe=-0.5, window_s=10)
    assert m["toward"] == "open" and m["stopped"] and m["monotone"]
    assert readings.a3_case(m) == "falls_open"
    # the same fall on a handle is a gravity rest
    assert readings.a3_case({**m, "role": "fitting"}) == "gravity_rest"
    # a lid authored ajar (q0=0.5 in [0, 1.57]: open is up) dropping shut
    t, q = _traj(0.02, q0=0.5)
    m = readings.a3_motion(t, q, 0.5, 0.0, 1.57, bar, role="closure", d_pe=-0.2, window_s=10)
    assert m["toward"] == "closed" and m["at_limit"] == "closed_end"
    assert readings.a3_case(m) == "settles_closed"
    # still moving at the end: creeps
    t, q = _traj(1.0, t_stop=9.8)
    m = readings.a3_motion(t, q, 0.0, 0.0, 1.57, bar, role="fitting", d_pe=-0.1, window_s=10)
    assert readings.a3_case(m) == "creeps_open"
    # opened while the potential energy rose: pushed (contact), not gravity
    t, q = _traj(0.5)
    m = readings.a3_motion(t, q, 0.0, 0.0, 1.57, bar, role="fitting", d_pe=0.01, window_s=10)
    assert readings.a3_case(m) == "pushed_open"
    # a bounce is not a monotone fall
    t, q = _traj(0.5, overshoot=0.3)
    m = readings.a3_motion(t, q, 0.0, 0.0, 1.57, bar, role="fitting", d_pe=-0.1, window_s=10)
    assert not m["monotone"] and readings.a3_case(m) == "swings_open"
    assert readings.open_sign(0.0, None, None) is None and readings.open_sign(1.5, 0.0, 1.57) == -1
    assert readings.a3_case({"toward": None, "d_pe_J": 0.0}) == "still"


def test_a3_rule_on_records():
    from simsure.core import readings
    t, q = _traj(1.0)
    fall = readings.a3_motion(t, q, 0.0, 0.0, 1.57, 0.087, role="fitting", d_pe=-0.5,
                       window_s=10)
    a3 = {"auto_opens": True, "auto_opens_creep": False, "exempt_joints": {},
          "motion": {"j_target": fall}, "stratum": None, "domain": None}
    assert readings.a3_defect_v2(a3) is False
    assert criteria._a3_status(a3) == "pass"
    a3["motion"]["j_target"] = {**fall, "role": "closure"}
    assert readings.a3_defect_v2(a3) is True and criteria._a3_status(a3) == "fail"
    # an older record (no motion) keeps the drift rule
    old = {"auto_opens": True, "stratum": None, "domain": None}
    assert readings.a3_defect_v2(old) is None and criteria._a3_status(old) == "fail"


# --- G7 ---------------------------------------------------------------------------------
def test_g7_locates_wafers_on_their_moving_joint(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    from simsure.core import profiles
    from simsure.verify.mujoco.static import mesh as static_mesh
    xml = """<mujoco><worldbody>
      <body name="base"><geom name="carcass" type="box" size=".2 .2 .2"/>
        <body name="door" pos=".25 0 0"><joint name="j_target" type="hinge" axis="0 0 1"
            range="0 1.5"/>
          <body name="panel"><geom name="sliver" type="box" size=".00002 .2 .2"/></body>
        </body></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    assert static_mesh._moving_joint(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                                  "panel")) == "j_target"
    assert static_mesh._moving_joint(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                                  "base")) is None
    r = {"findings": {"G7": {"detail": {"n_wafer_hulls": 1, "wafer_joints": ["j_target"],
                                        "wafer_on_carcass": 0, "other": 1}}}}
    assert profiles.g7_reading(r) == {"n_wafer_hulls": 1, "wafer_joints": ["j_target"],
                                      "wafer_on_carcass": 0}
    assert profiles.g7_reading({}) is None


def test_g7_leaf_wafers_are_excused_when_it_opens():
    leaf = {"n_wafer_hulls": 3, "n_duplicate_shells": 0, "n_orphaned_meshes": 0,
            "wafer_on_carcass": 0, "wafer_joints": ["j_target"], "wafer_min_mm": 0.4}
    s = {**_static(g7="fail"), "g7": leaf}
    assert criteria.judge(s, _dyn(), articulated=True).accepted
    # it must open
    v = criteria.judge(s, _dyn(opens=False), articulated=True)
    assert "G7" in v.failed_gates
    # a carcass wafer, a duplicate shell or a sub-hard-floor sliver still fails
    for bad in ({"wafer_on_carcass": 1}, {"n_duplicate_shells": 1},
                {"wafer_min_mm": 0.05}, {"wafer_joints": []}):
        s = {**_static(g7="fail"), "g7": {**leaf, **bad}}
        assert "G7" in criteria.judge(s, _dyn(), articulated=True).failed_gates, bad
    # no reading (a pre-rework record): no excuse; a rigid object: no opening, no excuse
    assert "G7" in criteria.judge(_static(g7="fail"), _dyn(),
                                  articulated=True).failed_gates
    s = {**_static(g7="fail"), "g7": leaf}
    assert "G7" in criteria.judge(s, _dyn(), articulated=False).failed_gates


# --- A5 ---------------------------------------------------------------------------------
def test_a5_bar_is_three_times_the_tolerance():
    from simsure.core import thresholds as T
    assert T.A5_RATIO_MAX == 3.0
    d = _dyn()
    d["A5_isolation"] = {"passed": False, "worst_ratio": 2.6}
    assert criteria.judge(_static(), d, articulated=True).accepted
    d["A5_isolation"] = {"passed": False, "worst_ratio": 4.8}
    assert "A5" in criteria.judge(_static(), d, articulated=True).failed_gates


def test_a5_does_not_count_the_joints_that_carry_the_driven_leaf():
    mujoco = pytest.importorskip("mujoco")
    from simsure.sim.rollouts import primitives, protocol
    xml = """<mujoco><worldbody><body name="base"><geom type="box" size=".1 .1 .1"/>
      <body name="arm"><joint name="j_arm" type="hinge"/><geom type="box" size=".1 .02 .02"/>
        <body name="head"><joint name="j_head" type="hinge"/><geom type="sphere" size=".03"/>
        </body></body>
      <body name="drawer"><joint name="j_drawer" type="slide"/><geom type="box" size=".05 .05 .05"/>
      </body></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    assert primitives.chain_carriers(m, "j_head") == {"j_arm"}
    assert primitives.chain_carriers(m, "j_arm") == set() == primitives.chain_carriers(m, "j_drawer")
    assert primitives.chain_children(m, "j_arm") == {"j_head"}

    class W:                                # a JointWatch stand-in: peak excursions
        names, types = ["j_arm", "j_drawer"], ["hinge", "slide"]
        max, hist = np.array([1.0, 0.012]), [0] * 10
    rd = protocol.isolation_reading(W(), carriers={"j_arm"})
    assert rd["carriers"] == ["j_arm"] and rd["n_counted"] == 1
    assert rd["passed"] is True                # 12 mm drag = 2.4x, inside the 3x bar
    W.max = np.array([1.0, 0.02])
    assert protocol.isolation_reading(W(), carriers={"j_arm"})["passed"] is False
    assert protocol.isolation_reading(W())["worst"] == "j_arm"     # counted without the carrier
