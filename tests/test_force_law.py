"""The probe force law, and A6b."""
from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from simsure.sim import probe_scenes as PS
from simsure.verify.mujoco import force_probe as FP
from simsure.core import thresholds as T


# --- fixtures: a door whose hinge feels gravity, and one whose hinge does not ----
def _box_verts(cx, cy, cz, hx, hy, hz):
    return " ".join(f"{cx + sx * hx} {cy + sy * hy} {cz + sz * hz}"
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))


def _lid_xml(mass: float = 2.0, half_w: float = 0.2, axis: str = "0 1 0",
             rng: str = "-1.57 1.57") -> str:
    return f"""
    <mujoco>
      <compiler angle="radian"/>
      <asset>
        <mesh name="leafm" vertex="{_box_verts(half_w, 0, 0, half_w, 0.02, 0.01)}"/>
      </asset>
      <worldbody>
        <geom name="carcass" type="box" size="0.05 0.05 0.3" pos="-0.1 0 0.3" group="3"/>
        <body name="leaf" pos="0 0 0.6">
          <joint name="j" type="hinge" axis="{axis}" range="{rng}"/>
          <geom name="leaf_g" type="mesh" mesh="leafm" mass="{mass}" group="3"/>
        </body>
      </worldbody>
    </mujoco>"""


INFO = {"target_joint": "j", "handle_body": "leaf", "handle_geom": None,
        "source": "unittest"}


def _setup(xml, info=INFO):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    R = PS._resolve(model, info)
    return model, data, R


def _asset(tmp_path, xml, name="lid", info=INFO):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.xml").write_text(xml)
    (d / "convert_info.json").write_text(json.dumps(info))
    return d


# --- the law is scale-free, calibrated, and defined on every DOF ----------------

def test_the_torque_law_is_scale_free_where_both_laws_it_replaces_are_not():
    """Double the mass, double the torque — at 1 g and at 10 tonnes alike."""
    ratios = []
    masses = (0.001, 0.02, 0.5, 6.0, 60.0, 2418.0)
    torques = []
    for m in masses:
        model, data, R = _setup(_lid_xml(mass=m))
        t = PS.torque_force(model, data, R)["torque_Nm"]
        torques.append(t)
        ratios.append(t / m)
    assert max(ratios) == pytest.approx(min(ratios), rel=1e-9)
    # ... and doubling the mass doubles it, with no knee anywhere in the range
    for (ma, ta), (mb, tb) in zip(zip(masses, torques), zip(masses[1:], torques[1:])):
        assert tb / ta == pytest.approx(mb / ma, rel=1e-9)

    # (the legacy laws, flat below their knees, are pinned in test_force_probe)
    # `k` is calibrated, not chosen: on a 6 kg uniform panel pulled at its free rim
    # (`L_arm = 2 * r_cg`) the law delivers exactly the fixed-force law's 20 N, so both
    # laws agree at the reference mass.
    model, data, R = _setup(_lid_xml(mass=PS.REFERENCE_MASS_KG, axis="0 0 1"))
    PS._pick_rim_point(model, data, R)                         # as `probe` does
    t = PS.torque_force(model, data, R)
    assert t["pull_arm_m"] == pytest.approx(2 * t["r_cg"], rel=0.05)
    assert t["force_N"] == pytest.approx(PS.REFERENCE_FORCE_N, rel=0.05)

    # `qfrc_bias` is EXACTLY zero when gravity has no component along the DOF — a truly
    # vertical hinge, and every horizontal slide. 876 objects (25 % of the articulated
    # corpus) are in that class, and `k * |qfrc_bias|` alone applies nothing to any of
    # them, so the floor term is what makes them measurable.
    model, data, R = _setup(_lid_xml(axis="0 0 1"))
    t = PS.torque_force(model, data, R)
    assert t["tau_g"] == pytest.approx(0.0, abs=1e-9)
    assert t["tau_floor"] > 0 and t["tau_ref"] == t["tau_floor"]
    assert t["force_N"] > 0
    # ...and on a horizontal hinge gravity is the larger of the two, so the floor is a
    # floor rather than a replacement
    model, data, R = _setup(_lid_xml(axis="0 1 0"))
    t = PS.torque_force(model, data, R)
    assert t["tau_g"] > 0
    assert t["tau_ref"] == max(t["tau_g"], t["tau_floor"])

    # a prismatic DOF's generalized force IS a force, so `r_cg` and `L_arm` are both
    # exactly 1 and `F = k * tau_ref` with nothing special-cased
    model, data, R = _setup("""
    <mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="leaf">
          <joint name="j" type="slide" axis="0 -1 0" range="0 0.3"/>
          <geom name="front" type="box" size="0.2 0.01 0.1" pos="0 -0.2 0.3"
                mass="3" group="3"/>
        </body>
      </worldbody>
    </mujoco>""")
    t = PS.torque_force(model, data, R)
    assert R["jtype"] == "slide"
    assert t["r_cg"] == 1.0 and t["pull_arm_m"] == pytest.approx(1.0)
    assert t["tau_g"] == pytest.approx(0.0, abs=1e-9)      # horizontal slide: exactly 0
    assert t["force_N"] == pytest.approx(PS.K_TORQUE_DEFAULT * 3 * PS.GRAVITY, rel=1e-6)

    # and only ONE law may be in force in a population, named once
    torque = {"force_law": "torque", "force_source": "torque_law"}
    legacy = {"force_law": "legacy_flat", "force_source": "scaled_to_leaf_mass"}
    assert PS.assert_one_force_law([torque, dict(torque)]) == "torque"
    with pytest.raises(ValueError):
        PS.assert_one_force_law([torque, legacy])
    # a record from before the torque law carries no `force_law` at all and must still
    # collide loudly
    with pytest.raises(ValueError):
        PS.assert_one_force_law([torque, {"force_source": "scaled_to_leaf_mass"}])
    # an explicit-newton run is law-free by construction and never triggers it
    PS.assert_one_force_law([torque, {"force_source": "explicit"}])
    # `light_leaf_scaling=True` and `force_law=` are two spellings of one choice; only
    # one of them reaches the record, so disagreeing about it is refused up front
    with pytest.raises(ValueError):
        PS.resolve_force_law("torque", True)
    assert PS.resolve_force_law(None, True) == PS.FORCE_LAW_LEGACY_LIGHT
    assert PS.resolve_force_law(None, None) == PS.FORCE_LAW_TORQUE
    with pytest.raises(ValueError):
        PS.resolve_force_law("no_such_law", None)


# --- unmeasurable mass ----------------------------------------------------------

def test_an_unmeasurable_leaf_reports_n_a_and_no_newton_floor_is_substituted(
        tmp_path, monkeypatch):
    model, data, R = _setup(_lid_xml(mass=1e-6))
    f = PS.torque_force(model, data, R)["force_N"]
    assert 0 < f < PS.MIN_TEST_FORCE_N
    model, data, R = _setup(_lid_xml(mass=5000.0))
    assert PS.torque_force(model, data, R)["force_N"] > PS.MAX_TEST_FORCE_N

    monkeypatch.setattr(PS, "leaf_mass", lambda model, R: 0.0)
    xml = _lid_xml(axis="0 0 1")
    model, data, R = _setup(xml)
    t = PS.torque_force(model, data, R)
    assert t["force_N"] is None and t["na_reason"] == "leaf_mass_unmeasurable"

    v = FP.probe(_asset(tmp_path, xml, "massless"))
    assert v["force_law_status"] == "n/a" and v["force_N"] is None
    # None, not False: an unanswerable question is not a defect
    assert v["articulates"] is None and v["opened"] is None
    assert v["na_reason"] == "leaf_mass_unmeasurable"
    # the artifact says so too, so a batch reader never has to guess
    assert json.loads((tmp_path / "massless" / "force_probe.json").read_text())[
        "force_law_status"] == "n/a"


# --- the lever reaches the record, and A8 is the same instrument ----------------

def _cabinet_xml() -> str:
    """A carcass named `base` with a door on it — what A8 needs, since
    `build_floor_scene` gives the BASE the freejoint and a bare leaf would end up with
    seven DOFs."""
    return f"""
    <mujoco>
      <compiler angle="radian"/>
      <asset>
        <mesh name="doorm" vertex="{_box_verts(0.2, 0, 0, 0.2, 0.01, 0.28)}"/>
      </asset>
      <worldbody>
        <body name="base" pos="0 0 0.3">
          <geom name="carcass" type="box" size="0.2 0.2 0.3" mass="20" group="3"/>
          <body name="leaf" pos="-0.2 0.2 0">
            <joint name="j" type="hinge" axis="0 0 1" range="0 1.5"/>
            <geom name="leaf_g" type="mesh" mesh="doorm" mass="3" group="3"/>
          </body>
        </body>
      </worldbody>
    </mujoco>"""


def test_the_pull_lever_is_recorded_and_a8_runs_the_same_law_and_n_a_policy(
        tmp_path, monkeypatch):
    from simsure.verify.mujoco import freebase_probe as FB

    d = _asset(tmp_path, _lid_xml(axis="0 0 1"), "lever", {**INFO, "source": "physxverse"})
    v = FP.probe(d)
    assert v["rim_arm_m"] is not None and v["rim_arm_m"] > 0
    assert v["pull_arm_m"] == pytest.approx(v["rim_arm_m"])
    # the far rim of a 0.4 m panel, not its centroid
    assert v["rim_arm_m"] == pytest.approx(0.4, abs=0.02)
    assert json.loads((d / "force_probe.json").read_text())["rim_arm_m"] is not None

    d8 = _asset(tmp_path, _cabinet_xml(), "a8", {**INFO, "source": "physxverse"})
    v8 = FB.probe_freebase(d8)
    assert v8["force_law"] == "torque" and v8["force_source"] == "torque_law"
    assert v8["rim_arm_m"] is not None and v8["pull_arm_m"] > 0

    legacy = FB.probe_freebase(d8, force_law="legacy_flat")
    assert legacy["force_law"] == "legacy_flat"
    assert legacy["force_N"] != v8["force_N"]

    # `leaf_mass` alone is not enough here: on a floor the base settles a hair off
    # vertical, so the hinge picks up a tiny nonzero `qfrc_bias` and `tau_ref` is no
    # longer 0. Zeroing the reference itself is the state the policy is about.
    monkeypatch.setattr(PS, "torque_reference", lambda model, data, R: {
        "tau_g": 0.0, "tau_floor": 0.0, "r_cg": 0.0, "leaf_mass_kg": 0.0,
        "tau_ref": 0.0})
    na = FB.probe_freebase(d8)
    assert na["force_law_status"] == "n/a" and na["force_N"] is None
    assert na["na_reason"] == "leaf_mass_unmeasurable"
    assert na["articulates_free"] is None and na["articulates_free_soft"] is None


# --- A6b ------------------------------------------------------------------------

def test_a6b_drives_the_dof_and_keeps_its_not_opened_verdicts_apart(tmp_path,
                                                                    monkeypatch):
    # authored horizontal and opening UP only (-q lifts the +x leaf): every drive
    # starts at the authored q, so a range open downward would fall open
    d = _asset(tmp_path, _lid_xml(axis="0 1 0", rng="-1.57 0"), "a6b_lid")
    v = FP.probe_dof(d)
    assert v["verdict"] == T.A6B_OPENS
    assert v["margin_k"] == v["k_open"] and 1.0 <= v["k_open"] <= 4.0
    assert v["torque_ref_Nm"] > 0
    # the sweep stops as soon as it opens: nothing above k_open was paid for
    assert max(t["k"] for t in v["trials"]) == v["k_open"]
    assert json.loads((d / "a6b_dof_probe.json").read_text())["k_open"] == v["k_open"]

    model, data, R = _setup(_lid_xml(axis="0 1 0"))
    R["actuate_dof"] = True
    apply, limit = PS._actuator(model, R, 20.0)
    apply(data, 20.0)
    assert np.all(data.xfrc_applied == 0.0)          # nothing was applied at a body
    assert data.qfrc_applied[R["dadr"]] == 20.0 and limit == 20.0
    apply(data, None)
    assert data.qfrc_applied[R["dadr"]] == 0.0       # and it is cleared when off

    # a jammed joint: its declared range is real but a block sits in the way, so no
    # torque in the sweep opens it and nothing explodes either.
    jammed = f"""
    <mujoco>
      <compiler angle="radian"/>
      <asset>
        <mesh name="leafm" vertex="{_box_verts(0.2, 0, 0, 0.2, 0.02, 0.01)}"/>
      </asset>
      <worldbody>
        <geom name="block" type="box" size="0.3 0.3 0.02" pos="0.2 0 0.63" group="3"/>
        <geom name="floorblock" type="box" size="0.3 0.3 0.02" pos="0.2 0 0.57" group="3"/>
        <body name="leaf" pos="0 0 0.6">
          <joint name="j" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
          <geom name="leaf_g" type="mesh" mesh="leafm" mass="2" group="3"/>
        </body>
      </worldbody>
    </mujoco>"""
    jv = FP.probe_dof(_asset(tmp_path, jammed, "jammed"), ks=(0.5, 1.0, 2.0))
    assert jv["verdict"] in (T.A6B_NEEDS_MORE_THAN_K_MAX, T.A6B_DIVERGED)
    if jv["verdict"] == T.A6B_NEEDS_MORE_THAN_K_MAX:
        # the ceiling is reported as a ceiling, never as a measured margin
        assert jv["k_open"] is None and jv["margin_k"] is None
        assert jv["k_max"] == 2.0 and len(jv["trials"]) == 3
        assert jv["k_diverged"] is None

    monkeypatch.setattr(PS, "leaf_mass", lambda model, R: 0.0)
    na = FP.probe_dof(_asset(tmp_path, _lid_xml(axis="0 0 1"), "a6b_massless"))
    assert na["verdict"] == T.A6B_NA and na["k_open"] is None
    assert na["articulates_dof"] is None and na["trials"] == []
