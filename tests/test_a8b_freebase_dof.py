"""A8b — joint-DOF torque with the carcass free."""
from __future__ import annotations

import json

import pytest

from simsure.core import readings as RD
from simsure.sim import probe_scenes as PS
from simsure.verify.mujoco import freebase_probe as fb
from simsure.sim.probe_scenes import K_TORQUE_DEFAULT
from simsure.sim.rollouts.protocol import K_SWEEP
from simsure.core import thresholds as T


def test_a8b_shares_a6bs_verdicts_and_sweeps_the_default_k():
    """A mapping table between two ladders is a thing to get wrong; there isn't one."""
    assert (fb.A8B_OPENS, fb.A8B_DIVERGED, fb.A8B_NEEDS_MORE_THAN_K_MAX, fb.A8B_NA) == (
        T.A6B_OPENS, T.A6B_DIVERGED, T.A6B_NEEDS_MORE_THAN_K_MAX, T.A6B_NA)
    assert any(abs(k - K_TORQUE_DEFAULT) < 0.005 for k in K_SWEEP), K_SWEEP


#: A cupboard door on a VERTICAL hinge: gravity exerts no torque about it, so it holds
#: shut through the landing settle and the DOF torque alone can open it (a lid would
#: fall open in the settle and leave the pass path untested). It opens OUTWARD and
#: CLEARS the carcass, or the drive never scores an opening. `angle="radian"` matters:
#: MuJoCo's default is degrees, which makes `range="0 1.57"` a degenerate range.
HINGE_XML = """
<mujoco model="cupboard">
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <freejoint name="root"/>
      <geom name="carcass" type="box" size="0.20 0.20 0.20" mass="8"/>
      <body name="leaf_m" pos="0.23 -0.20 0">
        <joint name="j_target" type="hinge" axis="0 0 -1" range="0 1.57"/>
        <geom name="lid" type="box" size="0.01 0.20 0.20" pos="0 0.20 0" mass="1"/>
        <geom name="handle" type="box" size="0.02 0.02 0.02" pos="0.03 0.37 0"
              mass="0.05"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

INFO = {"target_body": "leaf_m", "target_joint": "j_target",
        "handle_geom": "handle", "handle_source": "test", "name": "lidbox"}


@pytest.fixture
def asset(tmp_path):
    (tmp_path / "model.xml").write_text(HINGE_XML)
    (tmp_path / "convert_info.json").write_text(json.dumps(INFO))
    return tmp_path


def test_a_dof_drive_reports_a_torque_and_a_handle_drive_is_untouched(asset):
    run = fb._freebase_rollout(asset, INFO, None, "model.xml", drive_at_dof=True,
                               force_k=1.0)
    assert run["drive"] == "dof"
    assert run["force_per_asset_weight"] is None
    # Both, not `or`: a torque record must not describe itself as a handle pull
    # (`pull_point: "handle"` with a `force_N` that is really N.m).
    assert run["pull_point"] == "dof"
    assert run.get("rim_arm_m") is None

    handle = fb._freebase_rollout(asset, INFO, None, "model.xml")
    assert handle["drive"] == "handle"
    if handle.get("force_law_status") == "ok":
        assert isinstance(handle["force_per_asset_weight"], float)


def test_a8b_opens_a_sound_hinge_and_only_a_clean_open_carries_a_margin(
        asset, monkeypatch):
    v = fb.probe_freebase_dof(asset, write=True)
    assert v["gate"] == "A8b"
    assert v["verdict"] == fb.A8B_OPENS, (
        f"a sound vertical-axis door did not open: {v['verdict']} "
        f"(best_open_fraction={v.get('best_open_fraction')})")
    assert v["k_open"] in K_SWEEP
    assert v["margin_k"] == v["k_open"]
    assert v["articulates_free_dof"] is True
    assert v["opened"] is True
    assert not v.get("tipped") and not v.get("skated"), (
        "an internal DOF torque exerts no net force on the asset; the carcass should "
        "not have gone anywhere")
    assert isinstance(v.get("settle"), dict) and "tilt_deg" in v["settle"]
    assert (asset / "a8b_freebase_dof.json").exists()
    assert not (asset / "freebase_probe.json").exists(), \
        "A8b must not overwrite A8's verdict file"

    curve = fb.probe_freebase_dof(asset, write=False, ks=(0.34, 0.68, 1.0))
    assert curve["trials"], "the k curve is the gate's output, not a by-product"
    ks = [t["k"] for t in curve["trials"]]
    assert ks == sorted(ks), "the ladder must be climbed in order"
    for t in curve["trials"]:
        assert {"k", "torque_Nm", "opened", "tipped", "skated"} <= set(t)

    # a k that did not cleanly open must not read as a margin something met
    monkeypatch.setattr(fb, "K_SWEEP", (0.001,))
    weak = fb.probe_freebase_dof(asset, write=False, ks=(0.001,))
    assert weak["verdict"] != fb.A8B_OPENS
    assert weak["margin_k"] is None
    assert weak["articulates_free_dof"] is False

    monkeypatch.setattr(PS, "torque_reference",
                        lambda *a, **k: {"tau_ref": 0.0, "tau_g": 0.0, "tau_floor": 0.0,
                                         "r_cg": 0.0, "leaf_mass_kg": 0.0})
    na = fb.probe_freebase_dof(asset, write=False)
    assert na["verdict"] == fb.A8B_NA
    assert na["articulates_free_dof"] is None
    assert na["margin_k"] is None
    assert na["na_reason"] == "leaf_mass_unmeasurable"
    # the KEY, not just the verdict string: `RD.gate_na` looks for exactly this,
    # and without it an unmeasurable leaf stays in A8b's denominator as a failure.
    assert "n/a" in na
    assert RD.gate_na({"A8b_free_dof": na}, "A8b_free_dof")
    assert RD.gate_absent({"A8b_free_dof": na}, "A8b_free_dof")


@pytest.mark.parametrize("info,passes", [
    ({"support": "loose"}, True), ({"grounding_class": "unposed"}, True),
    ({"support": "floor"}, False), ({"support": "tabletop"}, False)])
def test_a8b_records_a_loose_objects_tip_and_fails_a_standing_ones(
        tmp_path, monkeypatch, info, passes):
    """A loose object lying in its stable pose may tip when the leaf swings; that is
    recorded, not failed. A skate still fails."""
    def roll(*a, **k):
        return {"outcome": "opened", "open_fraction": 1.0, "opened": True,
                "tipped": True, "skated": False, "max_lean_deg": 40.0}
    monkeypatch.setattr(fb, "_freebase_rollout", roll)
    v = fb.probe_freebase_dof(tmp_path, info=info, ks=(1.0,), write=False)
    assert v["articulates_free_dof"] is passes and v["tipped"] is True
    assert v["tip_excused"] is passes
    assert v["verdict"] == (fb.A8B_OPENS if passes else fb.A8B_CARCASS_MOVED)

    monkeypatch.setattr(fb, "_freebase_rollout",
                        lambda *a, **k: {**roll(), "tipped": False, "skated": True})
    v = fb.probe_freebase_dof(tmp_path, info=info, ks=(1.0,), write=False)
    assert v["verdict"] == fb.A8B_CARCASS_MOVED
