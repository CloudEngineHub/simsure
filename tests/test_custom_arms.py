"""Arm names: the named arms (`core.arms.NAMED_ARMS`: `S0`, the release pipeline
`RELEASE_ARM`, `release_v7`), `prim_release`, and custom arms
`<named arm>-<repair>[+<repair>...]` = that arm with those repairs off
(`core.arms.arm_repairs`), for leave-one-out runs and the release pipeline's prefixes."""
import dataclasses

import pytest

from simsure.core import arms as AR
from simsure.refine.convert import build as CB
from simsure.core.arms import RELEASE_ARM


def test_named_arms_resolve_to_themselves():
    for a, reps in AR.NAMED_ARMS.items():
        assert AR.arm_repairs(a) is reps
    assert AR.arm_repairs("S0") == AR.Repairs()
    assert AR.arm_repairs("rho_hull") is None and AR.arm_repairs("S99-coacd") is None
    assert AR.arm_repairs("prim_release") is None, "read from PRIM_ARMS"


def test_minus_one_and_minus_two():
    top = AR.RELEASE_ARM
    one = AR.arm_repairs(f"{top}-frictionloss")
    assert one == dataclasses.replace(AR.NAMED_ARMS[top], frictionloss=False)
    two = AR.arm_repairs(f"{top}-thicken+hollow")
    assert not two.thicken and not two.hollow and two.coacd and two.frictionloss
    assert set(two.as_record()["repairs"]) == (
        set(AR.NAMED_ARMS[top].as_record()["repairs"]) - {"thicken", "hollow"})


@pytest.mark.parametrize("bad", ["release_v6-hndle", "release_v6-friction",
                                 "release_v6-coacd+coacd", "release_v6-handle",
                                 "release_v6-exclude", "S0-coacd"])
def test_bad_custom_arm_raises(bad):
    with pytest.raises(KeyError):
        AR.arm_repairs(bad)


def test_release_v7_is_release_v6_plus_friction():
    """`release_v7` = `release_v6` plus per-material friction."""
    v6, v7 = AR.arm_repairs("release_v6"), AR.arm_repairs("release_v7")
    assert v7.friction and not v6.friction
    assert dataclasses.replace(v7, friction=False) == v6
    assert AR.release_arms() == (AR.RELEASE_ARM, "prim_release")


def test_release_arm_repair_set():
    """The release pipeline: coacd, thicken, hollow, rest_pose, joint_range +
    joint_direction, frictionloss."""
    reps = AR.arm_repairs(RELEASE_ARM)
    on = {k for k, v in reps.__dict__.items() if v}
    assert on == {"coacd", "thicken", "hollow", "rest_pose", "joint_range",
                  "joint_direction", "frictionloss"}
    assert reps.as_record() == {"repairs": sorted(on), "ladder_order": "v6"}
    assert [set(s) for s in AR.RELEASE_STEPS] == [
        {"coacd"}, {"thicken"}, {"hollow"}, {"rest_pose"},
        {"joint_range", "joint_direction"}, {"frictionloss"}]
    # a custom arm can switch it off
    assert not AR.arm_repairs(f"{RELEASE_ARM}-rest_pose").rest_pose


def test_wired_into_converter_and_probe(tmp_path, monkeypatch):
    class Stub:
        def __init__(self, *a, repairs=None, prim_colliders=False, **k):
            self.repairs, self.prim = repairs, prim_colliders
    monkeypatch.setattr(CB, "Converter", Stub)
    top = RELEASE_ARM
    cv = CB.converter_for("x", f"{top}-frictionloss", tmp_path, tmp_path)
    assert cv.repairs == dataclasses.replace(AR.NAMED_ARMS[top], frictionloss=False)
    assert CB.converter_for("x", top, tmp_path, tmp_path).repairs == AR.arm_repairs(top)
    prim = CB.converter_for("x", "prim_release", tmp_path, tmp_path)
    assert prim.prim and prim.repairs == AR.PRIM_ARMS["prim_release"]
    with pytest.raises(KeyError):
        CB.converter_for("x", "rho_shell", tmp_path, tmp_path)
    # `prim_release` is not a named arm, so it gets the plain probes
    assert AR.probe_kwargs("prim_release") == {"try_both_directions": False}


def test_release_model_built_only_at_the_release_arms(tmp_path, monkeypatch):
    """The release model is built at the release arms only, never on a variant of them
    (the joint-fix prefix `release_v6-frictionloss`) or on S0."""
    from simsure.refine import multijoint
    from simsure.verify.mujoco import perjoint
    monkeypatch.setattr(multijoint, "sweep_object", lambda *a, **k: {"joints": []})
    monkeypatch.setattr(perjoint, "release_gate", lambda mj, sweep, arm: {"arm": arm})
    monkeypatch.delenv("SIMSURE_RUN_KEEP_MODELS", raising=False)
    top = RELEASE_ARM
    for arm, want in ((top, True), ("prim_release", True), (f"{top}-frictionloss", False),
                      ("release_v7", False), ("S0", False)):
        out = multijoint.run_perjoint("x", arm, tmp_path, tmp_path)
        assert ("release" in out) is want, arm
    out = multijoint.run_perjoint("x", f"{top}-frictionloss", tmp_path, tmp_path,
                                  release=True)
    assert out["release"]["arm"] == f"{top}-frictionloss", "explicit release=True"
