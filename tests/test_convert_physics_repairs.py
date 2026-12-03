"""The physics repairs: the prior's part mass, frictionloss (damping zero), friction."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from simsure.core import materials, arms
from simsure.refine.convert import build, mjcf_edit
from simsure.sim import probe_scenes as PS
from simsure.refine.convert.build import BuildLog

from payload import ANY, SRC

_G = 9.81


def _strip(xml: str, attrs: str) -> str:
    """Drop the named attributes AND normalise the whitespace before `/>`."""
    return re.sub(r"\s+/>", "/>", re.sub(r'\s*(?:' + attrs + r')="[^"]*"', "", xml))


def test_the_release_arms_pay_the_coacd_bill():
    """A wrong `uses_coacd` gives a CoACD arm too small a per-object budget."""
    for arm in ("release_v6", "release_v7", "prim_release", "release_v6-frictionloss"):
        assert arms.uses_coacd(arm) is True
    assert arms.uses_coacd("S0") is False
    assert arms.uses_coacd("release_v6-coacd") is False


# --- S12: the floor term, on the joints where gravity says nothing ------------

def _bare(out: Path, xml: str) -> build.Converter:
    """A Converter carrying only what `_joint_resistance` reads, on a hand-written
    model. No asset, no CoACD — the sizing law is what is under test."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.xml").write_text(xml)
    c = object.__new__(build.Converter)
    c.log = BuildLog()
    c.out = out
    c.frictionloss_k = 1.0      # no extra scale: the sizing constants apply once
    return c


_SLIDE = """<mujoco>
  <worldbody>
    <body name="base">
      <body name="drawer" pos="0 0 0.5">
        <joint name="j_target" type="slide" axis="1 0 0" range="0 0.4" limited="true"/>
        <geom name="d" type="box" size="0.2 0.15 0.1" mass="5" group="3"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_VERTICAL_HINGE = """<mujoco>
  <worldbody>
    <body name="base">
      <body name="door" pos="0 0 0.5">
        <joint name="j_target" type="hinge" axis="0 0 1" range="0 1.5" limited="true"/>
        <geom name="d" type="box" size="0.01 0.3 0.5" pos="0 0.3 0" mass="6" group="3"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_HORIZONTAL_HINGE = """<mujoco>
  <worldbody>
    <body name="base">
      <body name="lid" pos="0 0 0.5">
        <joint name="j_target" type="hinge" axis="0 1 0" range="0 1.5" limited="true"/>
        <geom name="d" type="box" size="0.3 0.2 0.01" pos="0.3 0 0" mass="6" group="3"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_a_horizontal_slide_gets_friction_from_the_floor_term(tmp_path):
    """`qfrc_bias` on a horizontal slide is **exactly** 0.0 — gravity has no component
    along the DOF — so `k · |qfrc_bias|` sets zero friction and a 1 N nudge moves the
    drawer 33 cm in 2 s. 1,311 of 9,174 joints are prismatic."""
    c = _bare(tmp_path / "slide", _SLIDE)
    c.repairs = arms.Repairs(frictionloss=True)
    out = c._joint_resistance(_SLIDE)

    rec, = c.log.joint_resistance
    assert rec["type"] == "slide"
    assert rec["tau_gravity"] == 0.0, "the degeneracy this floor exists for is gone"
    assert rec["sized_by"] == "floor"
    # r_cg = 1 m by units on a slide: the generalized force IS a force, so the floor is
    # the leaf's own weight.
    assert rec["tau_floor"] == pytest.approx(5.0 * _G, rel=1e-3)
    assert rec["frictionloss"] == pytest.approx(
        mjcf_edit.FRICTIONLOSS_K_FLOOR * 5.0 * _G, rel=1e-3)
    assert rec["frictionloss"] > 0, "S12 is inert on the population it was built for"
    assert f'frictionloss="{rec["frictionloss"]:.6g}"' in out
    # 5 kg: under FRICTIONLOSS_FLOOR_MAX_N, so the cap does not move it
    assert rec["floor_capped"] is False
    # friction only: any damping on the tag is cleared
    assert "damping" not in rec and 'damping="0"' in out


def test_a_truly_vertical_hinge_gets_friction_from_the_floor_term(tmp_path):
    """The other half of the same degeneracy: a 6 kg panel on a vertical hinge gives
    `τ_g = 0.0`; tilt the axis 5° and it gives 1.537."""
    c = _bare(tmp_path / "vhinge", _VERTICAL_HINGE)
    c.repairs = arms.Repairs(frictionloss=True)
    c._joint_resistance(_VERTICAL_HINGE)
    rec, = c.log.joint_resistance
    assert rec["tau_gravity"] == 0.0
    assert rec["sized_by"] == "floor"
    assert rec["r_cg_m"] > 0.0, (
        "a door symmetric about its own hinge has a CoM arm of ~0; a lever that can "
        "vanish puts the floor term back at zero on exactly the doors it exists for")
    assert rec["frictionloss"] == pytest.approx(
        mjcf_edit.FRICTIONLOSS_K_FLOOR * 6.0 * _G * rec["r_cg_m"], rel=1e-2)


def test_gravity_still_wins_where_gravity_actually_loads_the_joint(tmp_path):
    """The floor is a FLOOR, not a replacement."""
    c = _bare(tmp_path / "hhinge", _HORIZONTAL_HINGE)
    c.repairs = arms.Repairs(frictionloss=True)
    c._joint_resistance(_HORIZONTAL_HINGE)
    rec, = c.log.joint_resistance
    assert rec["tau_gravity"] > 1.0
    assert rec["sized_by"] == "gravity"
    assert rec["tau_ref"] == pytest.approx(rec["tau_gravity"])


def test_friction_sizing_cannot_manufacture_the_failure_it_is_measured_by():
    """The friction constants and the probe's `k` live in different modules; the
    relationship between them is the invariant."""
    # degenerate joints (tau_g == 0): friction above A6's pull would fail A6 by itself
    assert mjcf_edit.FRICTIONLOSS_K_FLOOR < PS.K_TORQUE_DEFAULT
    # gravity-loaded joints: friction must hold the leaf against its own weight (A3)
    assert mjcf_edit.FRICTIONLOSS_K_GRAVITY >= 1.0


def _scaled(xml: str, mass: float) -> str:
    return re.sub(r'mass="[^"]*"', f'mass="{mass:g}"', xml)


@pytest.mark.parametrize("mass", [30.0, 60.0])
def test_a_heavy_drawer_floor_is_capped_at_the_rim_force(tmp_path, mass):
    """The floor is linear in mass (0.34 m g), so a 30 kg drawer would get 100 N of pure
    friction. It stops at FRICTIONLOSS_FLOOR_MAX_N; a slide's rim arm is 1."""
    xml = _scaled(_SLIDE, mass)
    c = _bare(tmp_path / "slide", xml)
    c.repairs = arms.Repairs(frictionloss=True)
    c._joint_resistance(xml)
    rec, = c.log.joint_resistance
    assert rec["floor_capped"] is True
    assert rec["rim_arm_m"] == 1.0
    assert rec["frictionloss"] == pytest.approx(mjcf_edit.FRICTIONLOSS_FLOOR_MAX_N, rel=1e-3)
    assert mjcf_edit.FRICTIONLOSS_K_FLOOR * mass * _G > mjcf_edit.FRICTIONLOSS_FLOOR_MAX_N


def test_a_heavy_vertical_door_floor_is_capped_as_a_force_at_its_far_rim(tmp_path):
    """A 60 kg door 0.6 m wide: the floor would ask 0.34 * 60 g * 0.3 / 0.6 = 100 N at
    the rim. Capped, the rim force is exactly FRICTIONLOSS_FLOOR_MAX_N (torque-aware:
    the cap scales with the lever, not a flat torque)."""
    xml = _scaled(_VERTICAL_HINGE, 60.0)
    c = _bare(tmp_path / "vhinge", xml)
    c.repairs = arms.Repairs(frictionloss=True)
    c._joint_resistance(xml)
    rec, = c.log.joint_resistance
    assert rec["floor_capped"] is True
    assert rec["rim_arm_m"] == pytest.approx(0.6, abs=0.02)
    assert rec["frictionloss"] / rec["rim_arm_m"] == pytest.approx(
        mjcf_edit.FRICTIONLOSS_FLOOR_MAX_N, rel=1e-3)


def test_the_cap_never_touches_the_gravity_hold(tmp_path):
    """A 60 kg lid: friction must still beat its gravity torque (A3), cap or not."""
    xml = _scaled(_HORIZONTAL_HINGE, 60.0)
    c = _bare(tmp_path / "hhinge", xml)
    c.repairs = arms.Repairs(frictionloss=True)
    c._joint_resistance(xml)
    rec, = c.log.joint_resistance
    assert rec["friction_term"] == "gravity"
    assert rec["frictionloss"] == pytest.approx(
        mjcf_edit.FRICTIONLOSS_K_GRAVITY * rec["tau_gravity"], rel=1e-3)
    assert rec["frictionloss"] / rec["rim_arm_m"] > mjcf_edit.FRICTIONLOSS_FLOOR_MAX_N


def test_frictionloss_floor_is_uncapped_without_a_rim():
    fl, capped = mjcf_edit.frictionloss_floor(1000.0, 0.0)
    assert capped is False and fl == pytest.approx(mjcf_edit.FRICTIONLOSS_K_FLOOR * 1000.0)


def test_the_rewrite_replaces_a_tuned_value_rather_than_appending_one():
    """MuJoCo takes the LAST of a repeated attribute, so appending would leave the
    model's real value depending on attribute order."""
    tag = ('<joint name="j_target" type="hinge" damping="8" frictionloss="1.0" '
           'range="0 1"/>')
    out = mjcf_edit._set_joint_attrs(tag, "j_target", 2.5, 0.0)
    assert out.count("frictionloss=") == 1 and out.count("damping=") == 1
    assert 'frictionloss="2.5"' in out and 'damping="0"' in out
    # a joint that was not named is untouched
    assert mjcf_edit._set_joint_attrs(tag, "j_other", 2.5, 0.0) == tag


# --- the external prior ------------------------------------------------------

def _prior_conv(prior, src=None):
    """A bare converter whose parts 0-4 ship no density, so the prior applies; with no
    `prior`, it reads `object_prior.json` from `src`."""
    c = object.__new__(build.Converter)
    c.log = BuildLog()
    c.repairs = arms.Repairs()
    c.src = src
    c._prior_arg = prior
    c._prior_cache = None
    c.notes = []
    c.part_meta = {i: {"name": f"P{i}"} for i in range(5)}
    return c


def test_the_prior_is_a_no_op_when_the_asset_has_none(tmp_path):
    """No prior must be bit-identical to no prior code, or the delta measures which
    objects happened to ship a file."""
    c = _prior_conv(None, src=tmp_path)       # no object_prior.json here
    assert c._prior() == {}
    assert c._prior_mass(0, 3.0) == 3.0
    assert c.log.vlm_prior_parts == []


def test_the_prior_is_keyed_by_the_finaljson_label():
    """`part_meta` is keyed by `label`, so a VLM answer needs no id mapping of its own
    — and JSON turns an int key into a string, which is the trap."""
    c = _prior_conv({"parts": {"3": {"mass_kg": 7.5}}})
    assert c._prior_mass(3, 1.0) == 7.5       # int part index, string JSON key
    assert c._prior_mass(4, 1.0) == 1.0       # a part the prior does not name
    rec, = c.log.vlm_prior_parts
    assert rec["part"] == 3 and rec["via"] == "mass_kg" and rec["ratio"] == 7.5


def test_a_size_answer_scales_the_mass_by_the_cube():
    """Sources ship a real density and no volume, so mass goes as s³
    and a VLM is far better at 'doll's house or house' than at kilograms."""
    c = _prior_conv({"parts": {"0": {"size_scale": 2.0}}})
    assert c._prior_mass(0, 1.0) == pytest.approx(8.0)
    assert c.log.vlm_prior_parts[0]["via"] == "size_scale"


def test_the_prior_never_overrides_a_source_density():
    """The prior's part mass applies only to a part whose source ships NO density; a
    part with a source density keeps it."""
    c = _prior_conv({"parts": {"0": {"mass_kg": 7.5}, "1": {"mass_kg": 2.0}}})
    c.part_meta = {0: {"name": "Door", "density": "0.6 g/cm^3"}, 1: {"name": "Lid"}}
    assert c._prior_mass(0, 1.0) == 1.0
    assert c.log.vlm_prior_parts == []
    assert c._prior_mass(1, 1.0) == 2.0
    assert c.log.vlm_prior_parts[0]["base"] is True


def test_the_prior_does_not_re_introduce_a_mass_clamp():
    """The prior mass is used as given, not clamped to a plausible range."""
    c = _prior_conv({"parts": {"0": {"mass_kg": 3650.0}, "1": {"mass_kg": 0.01}}})
    assert c._prior_mass(0, 1.0) == 3650.0
    assert c._prior_mass(1, 1.0) == 0.01


def test_a_malformed_prior_is_an_abstention_not_a_crash(tmp_path):
    (tmp_path / build.Converter.PRIOR_FILE).write_text("{not json")
    c = _prior_conv(None, src=tmp_path)
    assert c._prior() == {}
    assert any("vlm_prior: prior unreadable" in n for n in c.notes)


# --- S14: friction from the material class ------------------------------------

def test_the_material_friction_replaces_the_global_constant():
    c = object.__new__(build.Converter)
    c.log = BuildLog()
    c.repairs = arms.Repairs()
    c.meta = {"category": "Furniture - Wardrobe/Closet"}
    c.part_meta = {0: {"name": "Door", "material": "Glass"},
                   1: {"name": "Door", "material": "Wood"}}
    assert c._friction_attr(0, False, False) == ' friction="1.0 0.02 0.001"'
    assert "priority" not in c._friction_attr(0, False, False)

    c.repairs = arms.Repairs(friction=True)
    glass = materials.get("glass").friction
    assert c._friction_attr(0, False, False) == (
        f' friction="{glass[0]:g} {glass[1]:g} {glass[2]:g}" priority="{mjcf_edit.GEOM_PRIORITY}"')
    # two different declared materials must not land on the same mu, or the rung
    # carries no information
    assert c._friction_attr(0, False, False) != c._friction_attr(1, False, False)


def test_the_priority_goes_on_the_object_and_never_on_the_floor(tmp_path):
    """Priority on the floor would pin every contact at the floor's μ — the same defect
    facing the other way."""
    import mujoco
    from simsure.sim import floor_scene
    (tmp_path / "model.xml").write_text(
        '<mujoco><worldbody><body name="base"><geom type="box" size=".1 .1 .1"/>'
        '</body></worldbody></mujoco>')
    model, _ = floor_scene.build_floor_scene(tmp_path)
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor_scene.FLOOR_GEOM)
    assert model.geom_priority[fid] == 0, "the floor would win the friction mix"


def test_the_material_falls_back_through_the_declared_string_then_the_name():
    c = object.__new__(build.Converter)
    c.log = BuildLog()
    c.repairs = arms.Repairs(friction=True)
    c.meta = {"category": "Refrigerator"}
    c.part_meta = {0: {"name": "Body", "material": "Steel"},
                   1: {"name": "Glass Shelf", "material": ""},
                   2: {"name": "Object006", "material": None}}
    assert c._material_for(0, True, False) == ("steel", "declared_material")
    assert c._material_for(1, True, False)[0] == "glass"      # from the part name
    assert c._material_for(2, True, False)[0] == "steel"      # from the asset category


# --- end to end on a real asset ----------------------------------------------

#: name -> arm: the release pipeline without friction or frictionloss, with friction, and
#: with both (`release_v7`).
ARMS = {"bare": "release_v7-friction+frictionloss", "friction": "release_v7-frictionloss",
        "frictionloss": "release_v7"}


@pytest.fixture(scope="module")
def ladder(tmp_path_factory):
    oid = ANY
    root = tmp_path_factory.mktemp("ladder")
    built = {}
    for key, arm in ARMS.items():
        conv = build.converter_for(oid, arm, root / arm, SRC)
        info = conv.run()
        built[key] = (conv, info, (conv.out / "model.xml").read_text())
    return built


@pytest.mark.slow
def test_frictionloss_changes_the_joint_tag_and_only_the_joint_tag(ladder):
    lo, hi = ladder["friction"][2], ladder["frictionloss"][2]
    assert lo != hi
    # the rung turns on no-slip, which sizes the arena (`<size memory>`, convert.with_memory)
    def rung(x):
        return re.sub(r"\n\s*<size/>", "", _strip(x, "frictionloss|damping|noslip_iterations|memory"))
    assert rung(hi) == rung(lo), "the frictionloss rung moved something other than joint resistance"
    rec = ladder["frictionloss"][1]["joint_resistance"]
    assert rec and all(r["frictionloss"] > 0 for r in rec)


@pytest.mark.slow
def test_friction_changes_only_the_surface_friction(ladder):
    lo, hi = ladder["bare"][2], ladder["friction"][2]
    assert _strip(hi, "friction|priority") == _strip(lo, "friction|priority"), (
        "the friction rung moved something other than surface friction")
    assert 'priority="1"' in hi and 'priority=' not in lo
    assert 'friction="1.0 0.02 0.001"' not in hi


@pytest.mark.slow
def test_the_non_mass_rungs_record_themselves_and_leave_mass_alone(ladder):
    """friction / frictionloss must not move mass, or a mass change could not be
    attributed."""
    base = ladder["bare"][1]["masses_kg"]
    for repair in ("friction", "frictionloss"):
        info = ladder[repair][1]
        assert info["masses_kg"] == base, f"{repair} moved the mass"
        assert "vlm_prior_parts" in info and "joint_resistance" in info
        assert repair in info["repairs"], f"{ARMS[repair]} does not record {repair}"


def test_every_collision_geom_names_its_source_part(tmp_path):
    """Hull -> part traceability is by geom NAME (`p<part>_c<k>`); if that naming goes,
    nothing downstream can tell which part a hull came from."""
    oid = ANY
    conv = build.converter_for(oid, "S0", tmp_path, SRC)
    conv.run()
    xml = (conv.out / "model.xml").read_text()
    info = json.loads((conv.out / "convert_info.json").read_text())
    # the vanilla arms use the visual mesh per part, so the per-part naming is `p<n>`
    assert 'name="p' in xml, "no per-part geom naming in the emitted model"
    assert info.get("collider_kind"), "convert_info does not record how colliders were made"
