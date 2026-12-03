"""A3 `auto_opens`: the drift is always measured, and is a defect whatever the class."""
from __future__ import annotations

import mujoco

from simsure.sim import a3_settle
from simsure.core import readings


def _model(joint: str, axis: str, damping: float = 0.0):
    """A single unheld leaf on one joint, base welded to the world — the exact scene
    `_settle` scores: nothing touches it, so any motion is gravity alone."""
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <!-- angle="radian" is load-bearing: MuJoCo's default is DEGREES, and a +-1 deg
           hinge can never reach the 5 deg A3 threshold (pinned in the test below). -->
      <compiler angle="radian"/>
      <option timestep="0.002"/>
      <worldbody>
        <body name="base" pos="0 0 1">
          <geom name="carcass" type="box" size="0.3 0.2 0.3" mass="20"/>
          <body name="leaf" pos="0.3 0 0">
            <joint name="j" type="{joint}" axis="{axis}" range="-1 1"
                   damping="{damping}"/>
            <geom name="front" type="box" size="0.01 0.2 0.3" pos="0.3 0 0" mass="2"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")


def _settle(model, **kw):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return a3_settle._settle(model, data, **kw)


# --- the unit bug -------------------------------------------------------------

def test_each_joint_type_is_judged_against_its_own_units():

    # a vertical slide with nothing holding it drops
    s = _settle(_model("slide", "0 0 1"), stratum="furniture-like")
    assert s["max_joint_drift"] > readings.AUTO_OPEN_SLIDE_M
    assert s["auto_opens"] and s["auto_opens_is_defect"]

    # a vertical hinge has no gravity torque about its own axis: it must read clean, or
    # every gate downstream is measuring noise
    s = _settle(_model("hinge", "0 0 1"))
    assert not s["auto_opens"] and s["max_drift_ratio"] < 1.0

    # ...and the horizontal one, which gravity does load, must be caught
    s = _settle(_model("hinge", "0 1 0"))
    assert s["auto_opens"], "a horizontal hinge under gravity alone must trip A3"
    assert s["max_drift_ratio"] > 1.0
    assert s["max_joint_drift"] > readings.AUTO_OPEN_HINGE_RAD

    # the units, pinned directly, so a future edit that drops `angle="radian"` fails
    # here rather than silently making the assertions above vacuous again
    lo, hi = _model("hinge", "0 1 0").jnt_range[0]
    assert hi - lo > 2 * readings.AUTO_OPEN_HINGE_RAD, (
        f"compiled range [{lo:.5f}, {hi:.5f}] rad cannot reach the "
        f"{readings.AUTO_OPEN_HINGE_RAD} rad threshold — the fixture is in DEGREES")

    # on a mixed asset, comparing raw numbers always names the hinge: radians are
    # numerically larger than the metres a slide moves
    mixed = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.002"/>
      <worldbody>
        <body name="base" pos="0 0 1">
          <geom name="carcass" type="box" size="0.3 0.2 0.3" mass="20"/>
          <body name="drawer" pos="0.3 0 0">
            <joint name="slide_j" type="slide" axis="0 0 1" range="-1 1"/>
            <geom name="front" type="box" size="0.01 0.2 0.3" pos="0.3 0 0" mass="2"/>
          </body>
          <body name="door" pos="-0.3 0 0">
            <joint name="hinge_j" type="hinge" axis="0 0 1" range="-1 1" damping="50"/>
            <geom name="leaf" type="box" size="0.01 0.2 0.3" pos="-0.3 0 0" mass="2"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    s = _settle(mixed)
    # the vertical hinge is heavily damped and gravity gives it no torque anyway; the
    # free slide falls. The worst joint must be the slide despite the smaller number.
    assert s["worst_drift_joint"] == "slide_j"
    assert s["max_drift_ratio"] > 1.0


# --- no class exemption ----------------------------------------------------------
#
# A drift is a defect on every object, including a wheel that turns on its own. A class
# name is a poor proxy for which joint moved, and the records cannot tell that either:
# `worst_drift_joint` is the generic `j_target` on every asset and the stored ranges are
# converter defaults.

def test_the_class_is_recorded_but_no_longer_decides():
    """`auto_opens` is the MEASUREMENT and is unchanged; only the policy moved."""
    for stratum, domain in (("furniture-like", "storage"),
                            ("mechanism", "vehicles"),   # a turning wheel IS a defect
                            ("rigid", "decor"),
                            (None, None)):
        assert readings.auto_open_is_defect(stratum, True, domain) is True
        assert readings.auto_open_is_defect(stratum, False, domain) is False

    s = _settle(_model("slide", "0 0 1"), stratum="mechanism", domain="vehicles")
    assert s["auto_opens"] and s["max_joint_drift"] > 0
    assert s["auto_opens_is_defect"]
    assert s["stratum"] == "mechanism" and s["domain"] == "vehicles"

    s = _settle(_model("slide", "0 0 1"))
    assert s["stratum"] is None
    assert s["auto_opens"] and s["auto_opens_is_defect"]


# --- classifying the category string ------------------------------------------

def test_camelcase_categories_are_split_before_classifying():
    for cat, stratum in (("StorageFurniture", "furniture-like"),
                         ("WashingMachine", "furniture-like"),
                         ("Refrigerator", "furniture-like"),
                         ("FoldingChair", "furniture-like"),
                         ("Car", "mechanism"),
                         ("Door", "mechanism")):
        assert readings.classify_category(cat)[0] == stratum, cat

    assert readings.classify_category(None) == (None, None)
    assert readings.classify_category("")[0] is None
    assert readings.auto_open_is_defect(*readings.classify_category(None)[:1], True) is True
