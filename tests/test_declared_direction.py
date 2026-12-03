"""Whose annotation is the verdict resting on — theirs, or one we supplied?"""
from __future__ import annotations

import numpy as np
import pytest

from simsure.core import arms
from simsure.refine.convert import build, roles, urdf
from simsure.sim import probe_scenes as PS
from simsure.sim.rollouts import protocol
from simsure.refine.convert.build import BuildLog

mujoco = pytest.importorskip("mujoco")


# --- the classifier ---------------------------------------------------------------
@pytest.mark.parametrize("lo,hi,want", [
    (0.0, 1.57, "one_sided"),
    (-1.57, 0.0, "one_sided"),
    (-1.57, 1.57, "symmetric"),
    (-1.0, 1.4, "symmetric"),
    (-0.8, 1.5, "symmetric"),           # 2:1 still reads as ambiguous
    (-0.1, 1.57, "lopsided"),
    (None, None, "absent"),
    (None, 1.5, "absent"),
    (0.0, 0.0, "zero"),
])
def test_declared_direction(lo, hi, want):
    assert roles._declared_direction(lo, hi) == want


# --- the flip respects what the annotation permits ----------------------------------
def _door(qpos=0.3, rng=(-0.2, 1.2)):
    # `angle="radian"`: MuJoCo's XML default is DEGREES, so a bare range="0 1.2" is
    # 1.2 degrees and every clamp assertion below would be comparing radians to a
    # number 57x smaller. The converter emits radians for the same reason.
    xml = f"""
    <mujoco><compiler angle="radian"/><worldbody>
      <body name="base"><geom type="box" size=".3 .3 .3"/>
        <body name="leaf" pos=".3 0 0">
          <joint name="j" type="hinge" axis="0 0 1" range="{rng[0]} {rng[1]}"
                 limited="true"/>
          <geom type="box" size=".3 .02 .3" pos=".3 0 0"/>
        </body>
      </body>
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j")
    # `hbody`/`hgeom`/`dadr` are what the force application path reads; the flip tests
    # never apply a force, but `open_and_return` runs the whole protocol.
    R = {"jid": jid, "qadr": int(model.jnt_qposadr[jid]),
         "dadr": int(model.jnt_dofadr[jid]), "jtype": "hinge",
         "lo": rng[0], "hi": rng[1],
         "hbody": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leaf"),
         "hgeom": -1, "fallback_local": np.array([0.3, 0.0, 0.0])}
    data.qpos[R["qadr"]] = qpos
    mujoco.mj_forward(model, data)
    return model, data, R


def test_the_flip_is_clamped_to_the_declared_travel_on_that_side():
    """The flip must not carry the kept magnitude across: a joint permitted 0.2 rad the
    other way is not driven 1.2."""
    model, data, R = _door(qpos=0.0, rng=(0.0, 1.2))
    q = PS.flip_joint_direction(model, data, R, 0.0, opposite_travel=0.2)
    lo, hi = model.jnt_range[R["jid"]]
    assert max(abs(hi - q), abs(q - lo)) == pytest.approx(0.2, abs=1e-9)


def test_an_unclamped_flip_still_carries_the_full_range():
    """`opposite_travel=None` is the pre-fix behaviour, kept for a probe run against a
    model with no convert_info — and it must be reachable only that way."""
    model, data, R = _door(qpos=0.0, rng=(0.0, 1.2))
    PS.flip_joint_direction(model, data, R, 0.0, opposite_travel=None)
    lo, hi = model.jnt_range[R["jid"]]
    assert (hi - lo) == pytest.approx(1.2)


def test_the_flip_refuses_where_the_annotation_declares_zero_travel():
    model, data, R = _door(qpos=0.0, rng=(0.0, 1.2))
    with pytest.raises(ValueError, match="zero travel"):
        PS.flip_joint_direction(model, data, R, 0.0, opposite_travel=0.0)


def test_the_flip_still_leaves_the_pose_untouched():
    """The property the rung's correctness rests on: only the DIRECTION the leaf
    sweeps may change, or the retry is scored from a different configuration."""
    model, data, R = _door(qpos=0.3)
    before = data.qpos[R["qadr"]]
    axis0 = np.array(model.jnt_axis[R["jid"]], dtype=float)
    q = PS.flip_joint_direction(model, data, R, 0.3, opposite_travel=0.2)
    np.testing.assert_allclose(model.jnt_axis[R["jid"]], -axis0, atol=1e-12)
    assert q == pytest.approx(-before)


# --- the converter records whose annotation it is -----------------------------------
def _spec(lower, upper, **repairs):
    """`joint_spec` on a bare hinge, with no meshes involved."""
    conv = build.Converter.__new__(build.Converter)
    conv.log = BuildLog()
    conv.repairs = arms.Repairs(**repairs)
    conv.group_range = lambda dof: None
    conv._joint_role = lambda dof: "closure"
    conv.meta = {"dimension": "200*60*180"}      # a wardrobe: nothing here is micro
    dof = urdf.Joint(name="j", type="revolute" if lower is not None else "continuous",
                  parent="a", child="b", origin=np.zeros(3),
                  axis=np.array([0.0, 0, 1]), lower=lower, upper=upper)
    return build.Converter.joint_spec(conv, dof, np.eye(3), 1.0)


def test_a_one_sided_joint_carries_zero_opposite_travel():
    s = _spec(0.0, 1.57)
    assert s["declared_direction"] == "one_sided"
    assert s["opposite_travel"] == 0.0
    assert s["range_is_ours"] is False


def test_a_two_sided_joint_carries_the_smaller_side():
    """The side the flip would drive into is the one `joint_spec` discards."""
    s = _spec(-0.4, 1.2)
    assert s["opposite_travel"] == pytest.approx(0.4)
    assert s["hi"] == pytest.approx(1.2)


def test_the_negative_side_wins_when_it_is_larger_and_the_axis_flips():
    s = _spec(-1.2, 0.4)
    assert s["axis_sign"] == -1.0
    assert s["hi"] == pytest.approx(1.2)
    assert s["opposite_travel"] == pytest.approx(0.4)


def test_a_continuous_joint_is_marked_as_our_annotation():
    """The +/-180 fallback rides on EVERY arm including vanilla, so a verdict scored
    against it is scored against a range we supplied."""
    s = _spec(None, None)
    assert s["declared_direction"] == "absent"
    assert s["range_source"] == "assumed_180"
    assert s["range_is_ours"] is True
    # `absent` is not zero permitted travel: nothing for the flip to contradict
    assert s["opposite_travel"] > 0.0


def test_the_joint_range_rung_is_recorded_as_ours():
    s = _spec(None, None, joint_range=True)
    assert s["range_source"] == "rung:joint_range"
    assert s["range_is_ours"] is True


def test_opposite_travel_is_scaled_with_the_slide():
    """Slide ranges are in metres after scaling; an unscaled allowance would clamp a
    drawer to a number in mesh units."""
    conv = build.Converter.__new__(build.Converter)
    conv.log = BuildLog()
    conv.repairs = arms.Repairs()
    conv.group_range = lambda dof: None
    conv._joint_role = lambda dof: "closure"
    dof = urdf.Joint(name="j", type="prismatic", parent="a", child="b",
                  origin=np.zeros(3), axis=np.array([1.0, 0, 0]),
                  lower=-0.4, upper=1.0)
    s = build.Converter.joint_spec(conv, dof, np.eye(3), 0.5)
    assert s["hi"] == pytest.approx(0.5)
    assert s["opposite_travel"] == pytest.approx(0.2)


# --- the gate never flips; the flipped axis is a diagnostic ----------------
def _blocked(rng=(0.0, 1.2), **extra):
    """A door the probe cannot open (zero force), so every search branch runs."""
    model, data, R = _door(qpos=0.0, rng=rng)
    R.update(jname="j", **extra)
    return model, data, R


@pytest.mark.parametrize("extra", [
    {"declared_direction": "one_sided", "opposite_travel": 0.0},
    {"declared_direction": "lopsided", "opposite_travel": 0.05},
    {}])
def test_the_gate_never_flips_and_the_diagnostic_restores_the_joint(extra):
    """A leaf that will not open its declared way FAILS (`stuck`); `opens_flipped` says
    what the reversed axis would have done, and the joint comes back bit-identical, so
    nothing after the diagnostic divides by a mirrored span."""
    model, data, R = _blocked(**extra)
    rng0 = np.array(model.jnt_range[R["jid"]], dtype=float)
    axis0 = np.array(model.jnt_axis[R["jid"]], dtype=float)
    out = protocol.open_and_return(model, data, R, 0.0, 0.0, try_both_directions=True)
    assert out["outcome"] == "stuck" and out["opened"] is False
    assert out["axis_flipped"] is False and out["flip_recovered"] is False
    assert out["opens_flipped"] is False
    assert out["declared_direction"] == extra.get("declared_direction")
    np.testing.assert_allclose(model.jnt_range[R["jid"]], rng0, atol=1e-12)
    np.testing.assert_allclose(model.jnt_axis[R["jid"]], axis0, atol=1e-12)
    assert (R["lo"], R["hi"]) == pytest.approx(tuple(rng0))
    # without the opt-in, no diagnostic rollout at all
    assert protocol.open_and_return(model, data, R, 0.0, 0.0)["opens_flipped"] is None


def test_the_in_range_reverse_is_tried_only_with_real_travel_that_way():
    model, data, R = _blocked(rng=(-0.6, 1.2))
    assert protocol.open_and_return(model, data, R, 0.0, 0.0)["direction_retried"] is True
    model, data, R = _blocked(rng=(-0.1, 1.2))
    assert protocol.open_and_return(model, data, R, 0.0, 0.0)["direction_retried"] is False


# --- a small range is not automatically a defect -------------------------------------
# Example: a 25x5x18 cm toy pistol with one movable part named `Trigger`, declaring
# 5.2 mm of slide. That is correct; widening it to 10 cm (40 % of the gun's length) or
# failing it as `range_too_small` are both wrong.

@pytest.mark.parametrize("name,want", [
    ("Trigger", "micro"),
    ("Safety Switch", "micro"),
    ("Magazine Release", "micro"),
    ("Cabinet Door", "closure"),
    ("Door Latch", "closure"),          # a latch ON a door is the door's question
    ("Caster Wheel", "spinner"),
    ("Main Body / Frame", "unknown"),
])
def test_the_part_name_decides_the_role(name, want):
    conv = build.Converter.__new__(build.Converter)
    conv.log = BuildLog()
    conv._fixed_child = lambda c: None
    conv._subtree_parts = lambda c: ["p"]
    conv.part_meta = {"p": {"name": name}}
    dof = urdf.Joint(name="j", type="revolute", parent="a", child="b",
                  origin=np.zeros(3), axis=np.array([0.0, 0, 1]),
                  lower=0.0, upper=0.1)
    assert build.Converter._joint_role(conv, dof) == want


def _micro_spec(lower, upper, dimension="25*5*18", part="Trigger", jtype="prismatic",
                scale=1.0, **repairs):
    conv = build.Converter.__new__(build.Converter)
    conv.log = BuildLog()
    conv.repairs = arms.Repairs(**repairs)
    conv.group_range = lambda dof: None
    conv._fixed_child = lambda c: None
    conv._subtree_parts = lambda c: ["p"]
    conv.part_meta = {"p": {"name": part}}
    conv.meta = {"dimension": dimension}
    dof = urdf.Joint(name="j", type=jtype, parent="a", child="b", origin=np.zeros(3),
                  axis=np.array([1.0, 0, 0]), lower=lower, upper=upper)
    return build.Converter.joint_spec(conv, dof, np.eye(3), scale)


@pytest.mark.parametrize("part", ["Trigger", "Slide Assembly"])
def test_a_millimetre_part_keeps_its_range_whatever_its_name(part):
    """The part name does not matter; the probe's floor does."""
    s = _micro_spec(0.0, 0.0052, part=part, joint_range=True)
    assert s["range_widened"] is False
    assert "clears the probe's degeneracy floor" in s["range_exempt"]
    assert s["hi"] == pytest.approx(0.0052)
    if part == "Trigger":
        assert s["micro_actuator"] is True


@pytest.mark.parametrize("hi,part,jtype,dim,floor", [
    (0.001, "Drawer", "prismatic", "200*60*180", 0.002),          # 1 mm < 2 mm slide floor
    (0.05, "Cabinet Door", "revolute", "80*40*200", np.deg2rad(3.0)),  # 2.9 deg < 3 deg
])
def test_an_under_floor_range_is_raised_to_the_probe_floor_only(hi, part, jtype, dim,
                                                                floor):
    """Raised to the floor, not widened (widened slides gain a defect on most joints),
    and recorded as our range."""
    s = _micro_spec(0.0, hi, dimension=dim, part=part, jtype=jtype, joint_range=True)
    assert s["range_widened"] is False and s["range_floored"]
    assert s["hi"] == pytest.approx(floor * roles.DEGENERATE_FLOOR_MARGIN)
    assert s["range_exempt"] is None
    assert s["range_is_ours"] is True


def test_nothing_is_exempted_when_the_rung_is_off_or_the_range_is_large():
    """An exemption is recorded, not implied by absence: a large range was never
    considered, and with the rung off nothing is."""
    big = _micro_spec(0.0, 0.5, part="Drawer", dimension="200*60*180",
                      joint_range=True)
    assert big["range_widened"] is False and big["range_exempt"] is None
    s = _micro_spec(0.0, 0.0052)
    assert s["range_widened"] is None and s["range_exempt"] is None


# --- and the scorer stops calling a working trigger a defect --------------------------
def test_the_degeneracy_floor_is_relative_for_a_small_object():
    """5 cm is a wiggle on a 2 m dresser and half the length of a 20 cm pistol."""
    assert PS.degenerate_threshold("slide", extent_m=0.25) == pytest.approx(0.005)
    assert PS.degenerate_threshold("slide", extent_m=2.0) == pytest.approx(0.04)
    # ...and it never EXCEEDS the absolute floor, whatever the object's size
    assert PS.degenerate_threshold("slide", extent_m=50.0) == PS.DEGENERATE_SLIDE_M
    # no context = the absolute floor, so stored rates are not re-baselined
    assert PS.degenerate_threshold("slide") == PS.DEGENERATE_SLIDE_M
    assert PS.degenerate_threshold("hinge") == PS.DEGENERATE_HINGE_RAD


def _slide(span, leaf_len=0.25):
    xml = f"""
    <mujoco><worldbody>
      <body name="base"><geom type="box" size=".3 .3 .3"/>
        <body name="leaf" pos=".4 0 0">
          <joint name="j" type="slide" axis="1 0 0" range="0 {span}" limited="true"/>
          <geom type="box" size="{leaf_len / 2} .02 .02"/>
        </body>
      </body>
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    R = PS._resolve(model, {"target_joint": "j", "handle_body": "leaf"})
    return model, data, R


def test_degeneracy_is_judged_once_on_the_declared_span():
    """Hinge >= 3 deg; slide >= max(2 mm, 5 % of the leaf's extent along the
    axis). A 5 cm trigger's floor is 2.5 mm, so its declared 5.2 mm articulates,
    flagged `small_travel` (under the converter's 5 cm line)."""
    model, data, R = _slide(0.0052, leaf_len=0.05)
    assert PS.degenerate_floor(model, data, R) == pytest.approx(0.0025, rel=1e-6)
    out = protocol.open_and_return(model, data, R, 5.0, 0.0)
    assert out["outcome"] != "degenerate" and out["small_travel"] is True
    assert out["degenerate_range"] is False
    model, data, R = _slide(0.0015, leaf_len=0.01)          # under the 2 mm floor
    assert PS.degenerate_floor(model, data, R) == pytest.approx(0.002)
    out = protocol.open_and_return(model, data, R, 5.0, 0.0)
    assert out["outcome"] == "degenerate" and out["opened"] is False
    # a hinge: 3 degrees, whatever the object's size or part name
    model, data, R = _door(qpos=0.0, rng=(0.0, 0.04))
    R["jname"] = "j"
    assert PS.degenerate_floor(model, data, R) == pytest.approx(np.radians(3.0))
    assert protocol.open_and_return(model, data, R, 0.0, 0.0)["outcome"] == "degenerate"


# --- the flip stays inside what the annotation permits, on BOTH sides ----------------
def _flipped_reach(rng, q_rest, opposite_travel):
    """(lo', hi') after a flip, and the same interval mapped back to the ORIGINAL
    coordinate, which is where the annotation is stated."""
    model, data, R = _door(qpos=q_rest, rng=rng)
    PS.flip_joint_direction(model, data, R, q_rest, opposite_travel=opposite_travel)
    lo, hi = (float(v) for v in model.jnt_range[R["jid"]])
    return (lo, hi), (-hi, -lo)


@pytest.mark.parametrize("rng,q_rest,opposite_travel", [
    ((0.0, 1.2), 0.8, 0.2),      # reproduced: flipped to [-1.6, -0.6], i.e. 1.6 the
                                 # wrong way against a declared upper of 1.2
    ((0.0, 1.2), 0.5, 1.0),      # reproduced: the "clamp" WIDENED the range to 1.5
    ((0.0, 1.2), 0.0, 0.2),
    ((0.0, 1.2), 1.2, 0.3),      # an asset authored open
])
def test_the_flip_never_reaches_past_what_the_annotation_declares(rng, q_rest,
                                                                  opposite_travel):
    _, (orig_lo, orig_hi) = _flipped_reach(rng, q_rest, opposite_travel)
    assert orig_lo >= -opposite_travel - 1e-9
    assert orig_hi <= rng[1] + 1e-9


def test_an_allowance_larger_than_the_joint_is_capped_at_its_own_span():
    assert _flipped_reach((0.0, 1.2), 0.5, 9.0) == _flipped_reach((0.0, 1.2), 0.5, 1.2)
    (lo, hi), _ = _flipped_reach((0.0, 1.2), 0.5, 1.0)
    assert hi == pytest.approx(1.0)            # the allowance, not the kept magnitude
    assert lo == pytest.approx(-0.5)           # rest: the forward side is not re-offered


def test_the_flip_does_not_re_drive_the_direction_already_tried():
    """`_open_attempt` drives toward the FARTHER limit. The clamp must not make the
    farther limit after a flip the forward one, or the retry repeats the attempt that
    just failed and scores it against a smaller `avail`."""
    model, data, R = _door(qpos=0.8, rng=(0.0, 1.2))
    q = PS.flip_joint_direction(model, data, R, 0.8, opposite_travel=0.2)
    # the rest pose is one end of the flipped range: there is nothing to drive back into
    assert min(abs(R["hi"] - q), abs(q - R["lo"])) == pytest.approx(0.0, abs=1e-9)
    # ...and the far end is the side the forward attempt did NOT try
    far = R["hi"] if abs(R["hi"] - q) > abs(q - R["lo"]) else R["lo"]
    assert -far < 0.0          # in the original coordinate, past the closed position


# --- the relaxed degeneracy floor is the RUNG's, not the asset's ---------------------
def _info(**kw):
    base = {"target_joint": "j", "handle_body": "leaf", "handle_geom": None,
            "object_extent_m": 2.0, "target_joint_micro_actuator": True}
    base.update(kw)
    return base


@pytest.mark.parametrize("relaxed,armed", [(False, False), (None, False), (True, True)])
def test_only_the_armed_record_carries_the_relaxed_floor(relaxed, armed):
    """S0 must not move: a vanilla spec, or a stored record written before the key
    existed (`None`), keeps the absolute floor; only the rung's record relaxes it."""
    model, data, R = _door(qpos=0.0, rng=(0.0, 1.2))
    kw = {} if relaxed is None else {"degenerate_floor_relaxed": relaxed}
    got = PS._resolve(model, _info(**kw), "j")
    if armed:
        assert got["micro_actuator"] is True
        assert got["extent_m"] == pytest.approx(2.0)
    else:
        assert got["micro_actuator"] is None and got["extent_m"] is None


@pytest.mark.parametrize("q_rest", [0.05, -0.03])
def test_a_leaf_that_settled_off_zero_flips_from_where_it_rests(q_rest):
    """The production case the `q_rest == 0` test cannot see."""
    (lo, hi), (olo, ohi) = _flipped_reach((0.0, 1.2), q_rest, 0.2)
    assert (lo, hi) == pytest.approx((-q_rest, 0.2))
    assert (lo, hi) != pytest.approx((-2 * q_rest, -q_rest + 0.2))   # not the unclamped form
    assert olo >= -0.2 - 1e-9 and ohi <= 1.2 + 1e-9                  # the invariant


def test_range_widened_records_false_and_changes_no_decision():
    """`range_widened` is False when the range repair ran (nothing here widens), None when
    it did not. A floored micro part keeps `micro_actuator`, and the range audit does not
    count False as a widen."""
    from simsure.refine.range_audit import classify
    s = _micro_spec(0.0, 0.0005, part="Trigger", joint_range=True)   # 0.5 mm: under floor
    assert s["range_widened"] is False and s["range_floored"]
    assert s["micro_actuator"] is True
    assert _micro_spec(0.0, 0.0005, part="Trigger")["range_widened"] is None
    row = {"joint": "j_target", "type": "prismatic", "src_range": [0.0, 0.0005],
           "range": [0.0, 0.0005], "range_widened": False}
    assert "widened" not in classify(row)["kinds"]
