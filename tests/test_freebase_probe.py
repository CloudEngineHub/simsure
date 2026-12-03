"""A8 free-base articulation + G6 stability margin, and the floor scene they share."""
import json

import mujoco
import numpy as np
import pytest

from simsure.sim import floor_scene
from simsure.verify.mujoco import freebase_probe as fb
from simsure.core import readings as RD
from tests.toy_asset import (make_freestanding_toy, make_topheavy_asset, make_toy_asset,
                             write_asset)
from simsure.sim import probe_scenes as PS
from simsure.sim.rollouts import battery

SQUARE = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])   # CCW


# --- the shared floor scene ---------------------------------------------------
def test_the_floor_scene_frees_the_base_once_and_lifts_by_the_collider_bottom(tmp_path):
    """Every A8/G6 rollout starts here, so all four ways of getting the drop wrong are
    pinned together."""
    m, d = floor_scene.build_floor_scene(make_toy_asset(tmp_path / "plain"))
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, floor_scene.FLOOR_GEOM) >= 0
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, floor_scene.FREE_JOINT)
    assert jid >= 0 and m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
    # the LOWEST COLLIDER starts the nominal gap above the floor
    assert floor_scene.lowest_collider_z(m, d) == pytest.approx(floor_scene.LIFT_M, abs=1e-6)

    # a base authored high up is TRANSLATED down, not assigned an absolute z
    high = """
<mujoco model="high_base">
  <compiler angle="radian"/><option timestep="0.005"/>
  <worldbody><body name="base" pos="0 0 3.0">
    <geom name="b" type="box" size="0.2 0.2 0.2" pos="0 0 0" mass="5"/>
  </body></worldbody>
</mujoco>"""
    m2, d2 = floor_scene.build_floor_scene(
        write_asset(tmp_path / "hi", "high_base", high, {"name": "high_base"}))
    assert floor_scene.lowest_collider_z(m2, d2) == pytest.approx(floor_scene.LIFT_M,
                                                                 abs=1e-6)

    # an asset that already has a freejoint gets it REUSED, not doubled
    own = """
<mujoco model="already_free">
  <compiler angle="radian"/><option timestep="0.005"/>
  <worldbody><body name="base" pos="0 0 0.5">
    <freejoint name="own_free"/>
    <geom name="b" type="box" size="0.2 0.2 0.2" mass="5"/>
  </body></worldbody>
</mujoco>"""
    m3, d3 = floor_scene.build_floor_scene(
        write_asset(tmp_path / "free", "already_free", own, {"name": "already_free"}))
    assert sum(1 for j in range(m3.njnt)
               if m3.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE) == 1
    assert floor_scene.lowest_collider_z(m3, d3) == pytest.approx(floor_scene.LIFT_M,
                                                                 abs=1e-6)

    # and the footprint is read off the geometry, which recovers more of it than the
    # contact list does
    floor_scene.step_until_rest(m, d, floor_scene.SETTLE_SECONDS)
    geo = PS.hull_2d(floor_scene.support_points(m, d)[:, :2])
    con = floor_scene.floor_contacts(m, d)
    # the toy carcass is 0.50 x 0.44 -> 0.22 m^2, and the door leaf sits flush with it
    assert PS._poly_area(geo) >= 0.20
    assert PS._poly_area(geo) >= PS._poly_area(PS.hull_2d(con[:, :2]))


# --- G6, and the support-polygon math it rides on -----------------------------
def test_g6_support_polygon_math_and_the_gate_that_rides_on_it(tmp_path):
    """The geometry and the verdict together, so a change to either cannot silently move the
    other."""
    # -- the polygon math
    hull = PS.hull_2d(np.vstack([SQUARE, [[0.0, 0.0], [0.5, 0.2]]]))
    assert len(hull) == 4                                  # interior points dropped
    x, y = hull[:, 0], hull[:, 1]
    assert np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) > 0    # CCW
    assert PS.polygon_margin(SQUARE, [0.0, 0.0]) == pytest.approx(1.0)
    assert PS.polygon_margin(SQUARE, [0.6, 0.0]) == pytest.approx(0.4)
    assert PS.polygon_margin(SQUARE, [1.5, 0.0]) == pytest.approx(-0.5)   # outside
    # one or two contact points is a point or a knife edge — not a footprint
    assert PS.polygon_margin(np.array([[0.0, 0.0]]), [0.0, 0.0]) <= 0.0
    assert PS.polygon_margin(np.array([[-1.0, 0.0], [1.0, 0.0]]), [0.0, 0.0]) <= 0.0
    np.testing.assert_allclose(PS.weakest_direction(SQUARE, [0.6, 0.0]),
                               [1.0, 0.0], atol=1e-9)      # nearest edge is x=+1

    # -- the gate passes a wide stable cabinet: its critical tilt angle (how far it
    #    tilts before it tips) clears the floor-class 10 deg ...
    fbat = battery.floor_battery(make_toy_asset(tmp_path / "wide"))
    rep = fbat["G6"]
    assert rep["ok"] and rep["passed"] and rep["support"] == "floor"
    assert rep["com_over_support"] and rep["margin_m"] > 0.0
    assert rep["tip_deg"] >= rep["min_tip_deg"] == 10.0
    assert rep["tip_deg"] == rep["analytic_tip_deg"]       # the ramp confirms, not decides

    # -- and it really can go RED: below 10 deg of tilt it tips
    bad = fb.stability_report(make_topheavy_asset(tmp_path / "tall"))
    assert bad["ok"] and bad["passed"] is False
    assert bad["tip_deg"] is not None and bad["tip_deg"] < 10.0
    # a loose (unposed) object is held to 5 deg, not 10
    loose = battery.floor_battery(make_topheavy_asset(tmp_path / "tall2"), support="loose")["G6"]
    assert loose["min_tip_deg"] == 5.0 and loose["tip_deg"] == bad["tip_deg"]
    assert battery.floor_battery(make_topheavy_asset(tmp_path / "tall3"),
                                  support="mounted")["G6"]["passed"] is None

    # -- an asset with no base body is reported, not crashed on
    empty = write_asset(tmp_path / "empty", "empty",
                        '<mujoco model="empty"><worldbody/></mujoco>', {"name": "empty"})
    assert fb.stability_report(empty) == {"ok": False, "reason": "no base body"}


# --- A8 -----------------------------------------------------------------------
def test_a8_free_base_is_a_strictly_harder_bar_than_the_welded_probe(tmp_path):
    """The gate's whole reason to exist, plus the fields a batch filters on."""
    from simsure.verify.mujoco import force_probe

    good = make_freestanding_toy(tmp_path / "good")
    v = fb.probe_freebase(good)
    assert v["opened"] and v["articulates_free"]
    assert not v["tipped"] and not v["skated"]
    assert v["max_lean_deg"] < floor_scene.TILT_FAIL_DEG

    # the verdict lands next to the model, without the bulky verifier summary
    saved = json.loads((good / "freebase_probe.json").read_text())
    assert saved["base"] == "free" and "articulates_free" in saved
    assert "verifier" not in saved

    # the direction fields are always present, so a batch can filter on them without
    # knowing which arm produced the record
    assert v["axis_flipped"] is False and v["direction_retried"] is False
    assert v["flip_recovered"] is False
    # and asking for the retry on an asset that opens first try changes nothing
    both = fb.probe_freebase(good, try_both_directions=True)
    assert both["opened"] and not both["direction_retried"]
    assert both["articulates_free"] == v["articulates_free"]

    # the plain toy: welded opens, free does not, because the leaf is on the floor
    plain = make_toy_asset(tmp_path / "plain")
    assert force_probe.probe(plain)["opened"]
    p = fb.probe_freebase(plain)
    assert not p["opened"] and not p["articulates_free"]
    assert p["leaf_on_floor_frac"] > 0.5 and p["floor_blocked"]
    # the toy's door has a real range, so the floor/range split leaves it intact
    assert isinstance(p["range_too_small"], bool) and not p["range_too_small"]


def test_the_record_describes_the_run_that_decided_it(tmp_path, monkeypatch):
    # -- physics: a 400 N limit opens the toy without moving it, and is not retested
    big = fb.probe_freebase(make_freestanding_toy(tmp_path / "yank"), force=400.0)
    assert big["opened"] and not (big["tipped"] or big["skated"])
    assert big["verdict_from"] == "probe_force" and big["tip_retest"] is None

    # -- a fair pull is not retested, and the primary mirror is still filled in
    fair = fb.probe_freebase(make_freestanding_toy(tmp_path / "fair"))
    assert fair["tip_retest"] is None and fair["verdict_from"] == "probe_force"
    assert not fair["force_sensitive"]
    for k in fb.PRIMARY_MIRROR:
        assert f"primary_{k}" in fair, k
        assert fair[f"primary_{k}"] == fair[k], k
    assert fair["articulates_free"] and fair["articulates_free_soft"]
    assert not fair["soft_only_pass"]

    # -- layout: the primary pull tipped the carcass, the fair retest decides and
    #    opened while the carcass still slid (the soft-verdict case)
    def scripted(asset_dir, info, force, model_xml, **kw):
        retest = force is not None
        return {**fair, "force_N": float(force or 99.0),
                "force_per_asset_weight": 0.1 if retest else 0.9,
                "tipped": not retest, "skated": retest, "opened": retest,
                "open_fraction": 0.95 if retest else 0.2,
                "max_lean_deg": 2.0 if retest else 40.0, "max_slide_m": 0.3,
                "simulatable": True, "settle_exploded": False,
                # an uncapped pull (explicit/legacy force): only those are retested
                "carcass_cap_N": None}

    monkeypatch.setattr(fb, "_freebase_rollout", scripted)
    lv = fb.probe_freebase(make_freestanding_toy(tmp_path / "light"))
    assert lv["verdict_from"] == "retest"
    assert lv["tip_retest"]["force_N"] == pytest.approx(
        fb.TIP_RETEST_FRAC * lv["total_mass_kg"] * PS.GRAVITY, rel=1e-3)
    for k in ("force_N", "open_fraction", "opened", "max_lean_deg", "max_slide_m",
              "tipped", "skated", "simulatable", "leaf_on_floor_frac",
              "floor_blocked", "range_too_small"):
        assert lv[k] == lv["tip_retest"][k], k
    # the primary pull is not lost, only prefixed
    assert lv["primary_force_N"] != lv["force_N"]
    assert lv["primary_tipped"] == lv["tipped_at_probe_force"] is True
    assert lv["opened"] and lv["skated"]
    assert not lv["articulates_free"]            # the hard verdict is unchanged
    assert lv["articulates_free_soft"] and lv["soft_only_pass"]
    monkeypatch.undo()

    # -- softening tipping must not soften articulation: a pinned leaf fails both
    pinned = fb.probe_freebase(make_toy_asset(tmp_path / "pinned"))
    assert not pinned["opened"]
    assert not pinned["articulates_free"] and not pinned["articulates_free_soft"]
    assert not pinned["soft_only_pass"]


def test_the_rescorers_split_floor_blocked_from_a_range_too_small():
    """`opened` goes False for two unrelated reasons, and only one of them is the floor."""
    sink = {"leaf_on_floor_frac": 0.581, "opened": False, "open_fraction": 1.877,
            "floor_blocked": True}
    assert RD.range_too_small_from_record(sink)
    assert not RD.floor_blocked_from_record(sink)

    pinned = {"leaf_on_floor_frac": 0.9, "opened": False, "open_fraction": 0.014,
              "floor_blocked": True}
    assert not RD.range_too_small_from_record(pinned)
    assert RD.floor_blocked_from_record(pinned)

    # new records carry the answer; the `open_fraction` inference is only the
    # fallback for records written before the split
    assert RD.range_too_small_from_record({"range_too_small": True, "opened": True,
                                           "open_fraction": 0.0})
    assert not RD.range_too_small_from_record({"range_too_small": False, "opened": False,
                                               "open_fraction": 9.9})
    # `degenerate_range` is the name the full (non-compact) rollout dict uses
    assert RD.range_too_small_from_record({"degenerate_range": True})

    # and the rescorer is inert where the flag never fired
    assert not RD.floor_blocked_from_record({"floor_blocked": False,
                                             "opened": False, "open_fraction": 9.9})
    assert not RD.floor_blocked_from_record({})
    assert not RD.floor_blocked_from_record(None)
