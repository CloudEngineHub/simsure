"""The contract between `refine.convert` and the MJCF it emits."""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import pytest

from simsure.core import arms as AR
from simsure.refine.convert import build as CB, roles, urdf as U
from simsure.core.arms import Repairs

from payload import CABINET, COACD_ASSET, DESK, SRC, WARDROBE

#: the visual-as-collider arm (the asset as shipped). ~0.1-1 s/object on these assets.
VANILLA_ARMS = ("S0",)
#: CoACD alone, and the release pipeline. Guarded on `uses_coacd` rather than hardcoded,
#: so a renamed arm cannot silently demote this to a second vanilla build.
COACD_ARMS = tuple(a for a in ("release_v6-thicken+hollow+joint_range+joint_direction"
                               "+frictionloss", "release_v6") if AR.uses_coacd(a))

VANILLA_CASES = [(oid, arm) for oid in (CABINET, DESK, WARDROBE) for arm in VANILLA_ARMS]
COACD_CASES = [pytest.param(COACD_ASSET, arm, marks=pytest.mark.slow,
                            id=f"{COACD_ASSET[:8]}-{arm}-coacd")
               for arm in COACD_ARMS]
ALL_CASES = [pytest.param(o, a, id=f"{o[:8]}-{a}") for o, a in VANILLA_CASES] + COACD_CASES

#: a door/drawer swinging or sliding through its full declared range moves its geometry
#: by much more than this. Set well below the smallest measured travel of the four
#: chosen assets (0.25 m) so the test fails on a mis-wired joint, not on a tight one.
MIN_LEAF_TRAVEL_M = 0.05


@dataclass
class Built:
    oid: str
    arm: str
    info: dict          # what `run()` returned
    recorded: dict      # what convert_info.json actually holds on disk
    model: mujoco.MjModel
    out: Path


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    """Convert once per (object, arm) and hand every test the same compiled model."""
    root = tmp_path_factory.mktemp("mjcf_contract")
    cache: dict[tuple[str, str], Built] = {}

    def _build(oid: str, arm: str) -> Built:
        key = (oid, arm)
        if key not in cache:
            conv = CB.converter_for(oid, arm, root / arm, src_root=SRC)
            info = conv.run()
            recorded = json.loads((conv.out / "convert_info.json").read_text())
            model = mujoco.MjModel.from_xml_path(str(conv.out / "model.xml"))
            cache[key] = Built(oid, arm, info, recorded, model, conv.out)
        return cache[key]

    return _build


# ---- helpers -----------------------------------------------------------------

def _bid(m: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)


def _gid(m: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)


def _jnt_names(m: mujoco.MjModel) -> list[str]:
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]


def _body_names(m: mujoco.MjModel) -> list[str]:
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]


def _geoms_of(m: mujoco.MjModel, body: int) -> list[int]:
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]


def _carries_contact(m: mujoco.MjModel, g: int) -> bool:
    """A geom MuJoCo can actually collide with, as opposed to a render-only proxy."""
    return bool(m.geom_contype[g]) or bool(m.geom_conaffinity[g])


def _aabb_centres(m: mujoco.MjModel, q: float) -> np.ndarray:
    """World position of every geom's local AABB centre at joint value ``q``."""
    d = mujoco.MjData(m)
    if m.nq:
        d.qpos[0] = q
    mujoco.mj_forward(m, d)
    out = np.empty((m.ngeom, 3))
    for g in range(m.ngeom):
        out[g] = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g][:3]
    return out


def _leaf_bodies(m: mujoco.MjModel, b: Built) -> tuple[int, int]:
    """(pivot body carrying `j_target`, mesh body carrying its geoms)."""
    pivot = _bid(m, b.recorded["target_body"])
    mesh = _bid(m, b.recorded["target_body"] + "_m")
    return pivot, mesh


# ---- 0. the premise ----------------------------------------------------------

def _movable(oid: str) -> list[str]:
    root = ET.parse(SRC / oid / f"{oid}.urdf").getroot()
    return [j.get("type") for j in root.findall("joint")
            if j.get("type") in U.MOVABLE_TYPES]


def test_the_staged_payload_is_what_these_tests_assume(build, tmp_path):
    """If this fails the rest of the file is testing something else's output."""
    for oid in (CABINET, DESK, WARDROBE, COACD_ASSET):
        d = SRC / oid
        assert (d / f"{oid}.urdf").is_file(), f"{oid} has no URDF"
        assert (d / f"{oid}.json").is_file(), f"{oid} has no metadata"
        assert list((d / "partobj").glob("*/*.obj")), f"{oid} ships no part meshes"
    assert COACD_ARMS, "no arm in this build decomposes; the CoACD half is untested"
    # each object carries the property its constant in `payload` names
    assert build(CABINET, "S0").recorded["handle_geom"] == "handle_bar", (
        "CABINET records no handle: the handle_bar half of the handle test is untested")
    assert _movable(DESK) == ["prismatic"], "DESK is not a single drawer"
    assert len(_movable(WARDROBE)) == 4, "WARDROBE no longer has four movable groups"
    scout = CB.Converter(COACD_ASSET, tmp_path, src_root=SRC, repairs=Repairs())
    assert all(scout.source_density(p) for p in scout.part_meta), (
        "a COACD_ASSET part ships no density: the mass oracle would price it differently "
        "from the converter")


# ---- 1. one joint, named, of the recorded type -------------------------------

@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_one_movable_joint_named_j_target_of_the_recorded_type(build, oid, arm):
    b = build(oid, arm)
    m = b.model
    assert _jnt_names(m) == ["j_target"], (
        f"{oid}/{arm}: expected exactly one joint named j_target, got {_jnt_names(m)}")
    assert m.nq == 1 and m.nv == 1, f"{oid}/{arm}: nq={m.nq} nv={m.nv}, expected 1 DOF"

    want = {"hinge": mujoco.mjtJoint.mjJNT_HINGE, "slide": mujoco.mjtJoint.mjJNT_SLIDE}
    recorded = b.recorded["target_joint_type"]
    assert recorded in want, f"{oid}/{arm}: unknown recorded joint type {recorded!r}"
    assert m.jnt_type[0] == want[recorded], (
        f"{oid}/{arm}: convert_info says {recorded} but the model compiled a "
        f"{mujoco.mjtJoint(m.jnt_type[0]).name}")
    assert b.recorded["target_joint"] == "j_target"

    # the joint has to hang off the leaf pivot, not off the carcass
    pivot, _ = _leaf_bodies(m, b)
    assert m.jnt_bodyid[0] == pivot, (
        f"{oid}/{arm}: j_target is on body "
        f"{_body_names(m)[m.jnt_bodyid[0]]}, not on the recorded target_body")


# ---- 2. range is rebaselined so +q opens -------------------------------------

@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_joint_range_is_rebaselined_closed_at_zero_and_limited(build, oid, arm):
    """`joint_spec` rebaselines every joint to `[0, travel]` and flips the axis so `+q`
    opens."""
    b = build(oid, arm)
    m = b.model
    lo, hi = (float(v) for v in m.jnt_range[0])
    assert lo == 0.0, f"{oid}/{arm}: rest pose is not q=0; jnt_range[0]={lo}"
    assert hi > 0.0, f"{oid}/{arm}: joint has no travel in +q; jnt_range[1]={hi}"
    assert bool(m.jnt_limited[0]), f"{oid}/{arm}: finite range but jnt_limited is 0"

    rec_lo, rec_hi = (float(v) for v in b.recorded["target_joint_range"])
    # `run()` formats the range with %.6g, so the compiled value carries six
    # significant digits (half-ulp ~ 3e-6 relative) while convert_info keeps the
    # double. Anything looser than that would let a genuinely different range through.
    assert (lo, pytest.approx(hi, rel=1e-5)) == (rec_lo, rec_hi), (
        f"{oid}/{arm}: model range {(lo, hi)} != recorded {(rec_lo, rec_hi)}")

    if b.recorded["target_joint_type"] == "hinge":
        assert hi <= 2 * math.pi + 1e-9, f"{oid}/{arm}: hinge travels {hi} rad"
        # `range_implausible` is the converter's own verdict on a door that swings
        # further than 180 deg; it must agree with the range it emitted.
        assert bool(b.recorded["range_implausible"]) == bool(hi - lo > 1.05 * math.pi), (
            f"{oid}/{arm}: range_implausible={b.recorded['range_implausible']} "
            f"but the emitted hinge span is {hi - lo:.3f} rad")
    else:
        # slides are converted to metres by `joint_spec`; a drawer is not 5 m deep
        assert 1e-3 < hi < 2.0, f"{oid}/{arm}: slide range {hi} m is not a drawer"


# ---- 3. body topology --------------------------------------------------------

@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_leaf_hangs_off_a_base_that_is_welded_to_the_world(build, oid, arm):
    b = build(oid, arm)
    m = b.model
    names = _body_names(m)
    assert "base" in names, f"{oid}/{arm}: no body named base; bodies={names}"
    base = _bid(m, "base")
    assert m.body_parentid[base] == 0, f"{oid}/{arm}: base is not a child of world"
    assert m.body_jntnum[base] == 0, (
        f"{oid}/{arm}: base carries {m.body_jntnum[base]} joint(s). The articulated "
        f"build welds the carcass; the freejoint is A8/floor_scene's job to add")

    pivot, mesh = _leaf_bodies(m, b)
    assert pivot >= 0, f"{oid}/{arm}: recorded target_body missing from the model"
    assert mesh >= 0, f"{oid}/{arm}: recorded target_body has no _m mesh child"
    assert b.recorded["handle_body"] == b.recorded["target_body"] + "_m"

    chain, node = [], mesh
    while node > 0:
        chain.append(names[node])
        node = int(m.body_parentid[node])
    assert "base" in chain, f"{oid}/{arm}: leaf parent chain {chain} never reaches base"
    assert chain.index(b.recorded["target_body"]) < chain.index("base"), (
        f"{oid}/{arm}: the leaf mesh does not sit below the joint body; chain={chain}")


@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_run_returns_exactly_the_record_it_wrote_to_disk(build, oid, arm):
    b = build(oid, arm)
    assert set(b.info) == set(b.recorded), (
        f"{oid}/{arm}: keys differ between the returned record and convert_info.json: "
        f"{set(b.info) ^ set(b.recorded)}")
    for k in ("name", "mode", "object_id", "target_joint", "target_joint_type",
              "target_body", "handle_body", "handle_geom", "handle_source",
              "collider_kind", "collision_hulls", "n_articulations",
              "target_chain_dofs", "range_implausible"):
        assert b.info[k] == b.recorded[k], (
            f"{oid}/{arm}: {k} -- run() returned {b.info[k]!r}, disk holds "
            f"{b.recorded[k]!r}")
    assert [float(v) for v in b.info["target_joint_range"]] == \
           [float(v) for v in b.recorded["target_joint_range"]]


# ---- 4. mass -----------------------------------------------------------------

@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_every_colliding_body_has_finite_positive_mass(build, oid, arm):
    """A zero-mass body with contact geoms is a MuJoCo singularity, and a NaN one poisons
    the whole rollout."""
    b = build(oid, arm)
    m = b.model
    for bd in range(1, m.nbody):
        if not any(_carries_contact(m, g) for g in _geoms_of(m, bd)):
            continue
        mass = float(m.body_mass[bd])
        assert math.isfinite(mass) and mass > 0, (
            f"{oid}/{arm}: body {_body_names(m)[bd]} carries contact geoms but has "
            f"mass {mass}")
        assert np.all(np.isfinite(m.body_inertia[bd])), (
            f"{oid}/{arm}: body {_body_names(m)[bd]} has a non-finite inertia")


@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_total_mass_matches_what_convert_info_recorded(build, oid, arm):
    """`masses_kg` is the number every mass-plausibility gate (M2) and every report quotes."""
    b = build(oid, arm)
    m = b.model
    masses = b.recorded["masses_kg"]
    assert masses, f"{oid}/{arm}: convert_info recorded no masses at all"
    assert "__as_shipped__" not in masses, (
        f"{oid}/{arm}: no group mass was recorded; the model carries "
        f"{float(m.body_mass.sum())} kg")
    recorded_total = float(sum(masses.values()))
    total = float(m.body_mass.sum())
    assert math.isfinite(total) and total > 0, f"{oid}/{arm}: total mass {total}"
    # masses_kg rounds each group to 3 dp, so the tolerance scales with group count
    assert total == pytest.approx(recorded_total, rel=1e-4,
                                  abs=1e-3 * max(len(masses), 1)), (
        f"{oid}/{arm}: model total {total} kg != recorded {recorded_total} kg "
        f"({masses})")


# ---- 5. the joint moves the LEAF ---------------------------------------------

@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_driving_the_target_joint_moves_the_leaf_and_only_the_leaf(build, oid, arm):
    """The assertion this file exists for."""
    b = build(oid, arm)
    m = b.model
    _, mesh = _leaf_bodies(m, b)
    base = _bid(m, "base")

    closed = _aabb_centres(m, 0.0)
    opened = _aabb_centres(m, float(m.jnt_range[0][1]))
    moved = np.linalg.norm(opened - closed, axis=1)

    leaf_geoms = _geoms_of(m, mesh)
    base_geoms = _geoms_of(m, base)
    assert leaf_geoms, f"{oid}/{arm}: the leaf body carries no geoms at all"
    assert base_geoms, f"{oid}/{arm}: the carcass carries no geoms at all"

    assert moved[leaf_geoms].max() > MIN_LEAF_TRAVEL_M, (
        f"{oid}/{arm}: driving j_target through its full range "
        f"({float(m.jnt_range[0][1]):.3f}) moved the leaf's geometry by at most "
        f"{moved[leaf_geoms].max() * 1e3:.1f} mm")
    assert float(moved[base_geoms].max()) == 0.0, (
        f"{oid}/{arm}: the carcass moved {moved[base_geoms].max() * 1e3:.3f} mm when "
        f"only the leaf should have; j_target is driving the wrong body")


# ---- 6. colliders ------------------------------------------------------------

@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_collider_kind_matches_the_geoms_that_actually_carry_contact(build, oid, arm):
    """Group numbers are viz_collision's contract: 2 = what you see, 3 = what MuJoCo
    touches."""
    b = build(oid, arm)
    m = b.model
    kind = b.recorded["collider_kind"]
    live = {int(m.geom_group[g]) for g in range(m.ngeom) if _carries_contact(m, g)}
    inert = {int(m.geom_group[g]) for g in range(m.ngeom) if not _carries_contact(m, g)}
    assert live, f"{oid}/{arm}: nothing in this model can collide with anything"

    if kind == "implicit_convex_hull_per_part":
        assert AR.uses_coacd(arm) is False, f"{arm} decomposes but recorded {kind}"
        assert live == {2}, f"{oid}/{arm}: visual-as-collider, but contact is on {live}"
        assert inert <= {3}, f"{oid}/{arm}: unexpected inert groups {inert}"
        # the group-3 hulls are the honest render of what is really collided with
        assert b.recorded["collision_hulls"] == sum(
            1 for g in range(m.ngeom) if m.geom_group[g] == 3)
    elif kind == "coacd":
        assert AR.uses_coacd(arm) is True, f"{arm} is vanilla but recorded {kind}"
        assert live == {3}, f"{oid}/{arm}: CoACD arm, but contact is on {live}"
        assert inert <= {2}, f"{oid}/{arm}: unexpected inert groups {inert}"
        assert b.recorded["collision_hulls"] == sum(
            1 for g in range(m.ngeom) if m.geom_group[g] == 3)
    else:
        pytest.fail(f"{oid}/{arm}: unknown collider_kind {kind!r}")

    for g in range(m.ngeom):
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH, (
            f"{oid}/{arm}: geom {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)} "
            f"is a primitive; every PhysXVerse geom is a mesh")


# ---- 7. handle ---------------------------------------------------------------

@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_handle_bar_exists_exactly_when_a_handle_was_recorded(build, oid, arm):
    b = build(oid, arm)
    m = b.model
    _, mesh = _leaf_bodies(m, b)
    gid = _gid(m, "handle_bar")

    if b.recorded["handle_geom"] is None:
        assert gid < 0, (
            f"{oid}/{arm}: convert_info records no handle, but the model has a "
            f"handle_bar geom")
        assert b.recorded["handle_source"] in ("none", "none_convex_hull_absorbed")
        return

    assert b.recorded["handle_geom"] == "handle_bar", (
        f"{oid}/{arm}: handle_geom is {b.recorded['handle_geom']!r}; the opener only "
        f"looks for handle_bar")
    assert gid >= 0, f"{oid}/{arm}: handle recorded but no handle_bar geom in the model"
    assert m.geom_bodyid[gid] == mesh, (
        f"{oid}/{arm}: handle_bar is on body {_body_names(m)[m.geom_bodyid[gid]]}, "
        f"not on the leaf {b.recorded['target_body']}_m -- a handle that does not "
        f"move with the door is not a handle")
    assert _carries_contact(m, gid), (
        f"{oid}/{arm}: handle_bar cannot be collided with, so it cannot be grasped")
    assert b.recorded["handle_source"] not in ("none", "none_convex_hull_absorbed")


# ---- 8. no NaNs --------------------------------------------------------------

@pytest.mark.parametrize("oid,arm", ALL_CASES)
def test_forward_kinematics_stay_finite_across_the_whole_range(build, oid, arm):
    """A NaN here is not cosmetic: it propagates into every settle, every penetration
    sweep and every screenshot, and it is silent -- MuJoCo reports no error.
    """
    b = build(oid, arm)
    m = b.model
    hi = float(m.jnt_range[0][1])
    for q in (0.0, 0.5 * hi, hi):
        d = mujoco.MjData(m)
        d.qpos[0] = q
        mujoco.mj_forward(m, d)
        for field in ("qpos", "xpos", "xquat", "geom_xpos", "xipos"):
            arr = np.asarray(getattr(d, field))
            assert np.all(np.isfinite(arr)), f"{oid}/{arm}: non-finite {field} at q={q}"
    assert np.all(np.isfinite(m.body_mass)) and np.all(np.isfinite(m.body_pos))


# ---- 9. the multi-DOF chain --------------------------------------------------
#
# No staged asset declares a multi-DOF chain (every articulation is 1 DOF), so the
# fixture below synthesises one by re-parenting a real desk's drawer behind an extra
# revolute joint; only the URDF's joint graph changes. A synthetic fixture proves the
# converter's behaviour on the shape of the input, not that the corpus contains it.

SYNTH_LINK = "abstract_chain_synth"
SYNTH_JOINT = "joint_revolute_synth"


def _two_dof_source(tmp_path: Path) -> Path:
    src = tmp_path / "src" / DESK
    (src).mkdir(parents=True, exist_ok=True)
    (src / f"{DESK}.json").write_text((SRC / DESK / f"{DESK}.json").read_text())
    link = src / "partobj"
    if not link.exists():
        link.symlink_to(SRC / DESK / "partobj")

    root = ET.fromstring((SRC / DESK / f"{DESK}.urdf").read_text())
    mov = [j for j in root.findall("joint") if j.get("type") in U.MOVABLE_TYPES]
    assert len(mov) == 1, f"fixture asset changed: {len(mov)} movable joints"
    prism = mov[0]
    parent_link = prism.find("parent").get("link")

    el = ET.SubElement(root, "link")
    el.set("name", SYNTH_LINK)
    new = ET.SubElement(root, "joint")
    new.set("name", SYNTH_JOINT)
    new.set("type", "revolute")
    ET.SubElement(new, "parent").set("link", parent_link)
    ET.SubElement(new, "child").set("link", SYNTH_LINK)
    o = ET.SubElement(new, "origin")
    o.set("xyz", "0 0 0")
    o.set("rpy", "0 0 0")
    ET.SubElement(new, "axis").set("xyz", "0.0 0.0 1.0")
    lim = ET.SubElement(new, "limit")
    lim.set("lower", "0.0")
    lim.set("upper", "0.6")
    lim.set("effort", "2000.0")
    lim.set("velocity", "2.0")
    prism.find("parent").set("link", SYNTH_LINK)

    (src / f"{DESK}.urdf").write_bytes(ET.tostring(root))
    return tmp_path / "src"


def test_every_dof_of_a_chain_is_drivable_in_its_own_build(tmp_path):
    """One link per declared DOF, rigidly connected, and ONE driven joint per build."""
    root = _two_dof_source(tmp_path)
    scout = CB.Converter(DESK, tmp_path / "scout", src_root=root, repairs=Repairs())
    arts = scout.articulations()
    trials = scout.dof_trials(arts)
    assert len(trials) == 2, f"2-DOF chain offered {len(trials)} trials"

    seen_axes, bodies = [], []
    for ai, di, _label in trials:
        conv = CB.Converter(DESK, tmp_path / f"out{ai}_{di}", src_root=root, repairs=Repairs())
        conv.target_index, conv.target_dof_index = ai, di
        info = conv.run()
        m = mujoco.MjModel.from_xml_path(str(conv.out / "model.xml"))

        assert info["target_chain_dofs"] == 2
        assert info["target_chain_dof_index"] == di
        assert m.njnt == 1 and m.nq == 1 and m.nv == 1, (
            f"a per-DOF build must drive exactly one joint, got {_jnt_names(m)}")
        assert _jnt_names(m) == ["j_target"]
        seen_axes.append(int(m.jnt_type[0]))
        bodies.append(m.nbody)

        # the driven DOF must move the leaf, and the carcass must not move at all
        geoms = _geoms_of(m, _bid(m, info["target_body"] + "_m"))
        base_geoms = _geoms_of(m, _bid(m, "base"))
        closed = _aabb_centres(m, 0.0)
        opened = _aabb_centres(m, float(m.jnt_range[0][1]))
        assert not np.allclose(closed[geoms], opened[geoms]), (
            f"DOF {di} does not move the leaf")
        assert np.array_equal(closed[base_geoms], opened[base_geoms]), (
            f"DOF {di} moved the carcass")

    assert sorted(seen_axes) == sorted(
        [int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)]), (
        "the per-DOF builds do not reproduce the declared revolute+prismatic pair")
    # the deeper DOF sits behind one more rigid link, which is the whole point: the
    # chain is emitted, not summed away into a single offset
    assert bodies[1] == bodies[0] + 1, (
        f"driving the second DOF did not add an intermediate link: nbody={bodies}")


# ---- the CoACD branch must honour the declared mass model ----------------------
#
# Writing `density=rho` per hull lets MuJoCo integrate solid hull volume (about 4x the
# declared mass on a cabinet). `total mass matches convert_info` cannot catch it:
# `group_mass` is accumulated with the same formula the geom attribute uses, so the record
# and the model move together. It proves self-consistency, not that the declared model
# owns the total.


@pytest.mark.slow
@pytest.mark.parametrize("oid,arm", COACD_CASES)
def test_coacd_hulls_carry_an_explicit_mass_not_a_density(oid, arm, build):
    """Explicit hull masses, asserted directly on the emitted XML."""
    b = build(oid, arm)
    xml = (b.out / "model.xml").read_text()
    hull_geoms = [ln for ln in xml.splitlines() if 'group="3"' in ln and "mesh=" in ln]
    assert hull_geoms, "no CoACD hull geoms emitted; this is not a CoACD arm"
    collidable = [ln for ln in hull_geoms if 'contype="0"' not in ln]
    assert collidable, "no collidable hulls"
    assert all("mass=" in ln for ln in collidable), (
        "a collision hull carries no explicit mass: MuJoCo is deriving it from "
        "density x SOLID hull volume, which is the mass model F1 removed")
    assert not any("density=" in ln for ln in collidable), (
        "a collision hull still carries density=; density and the declared mass model "
        "cannot both own the total")


@pytest.mark.slow
@pytest.mark.parametrize("oid,arm", COACD_CASES)
def test_body_mass_matches_the_declared_mass_model_independently(oid, arm, build):
    """An INDEPENDENT oracle: recompute what `mass_model` says each part weighs and
    compare against the compiled bodies. This is what self-consistency cannot fake."""
    from simsure.refine import mass_model

    b = build(oid, arm)
    conv = CB.converter_for(oid, arm, b.out.parent / "_oracle", src_root=SRC)
    conv.run()

    want = 0.0
    for part in conv.part_meta:
        mesh = conv.mesh(part)
        if mesh is None:
            continue
        want += mass_model.part_mass(
            mesh, conv.part_meta[part].get("material", ""),
            conv.part_meta[part].get("density", ""), conv.s,
            fallback_density=roles.DEFAULT_DENSITY, model=roles.MASS_MODEL)

    got = float(b.model.body_mass.sum())
    if b.recorded["declared_mass_kg"]:
        # A source that ships its own object mass (UniPhys) has every mass scaled to it
        # after the build (`_impose_declared_total`); the mass model only splits it. Check
        # the scale, then judge the mass model on the compiled model before it.
        assert got == pytest.approx(b.recorded["declared_mass_kg"], rel=1e-3)
        got = float(b.recorded["mass_before_declared_kg"])
    assert want > 0
    # Not every part reaches a body (degenerate parts are dropped), so the model may be
    # lighter — but it must never be HEAVIER than the declared model allows, which is
    # exactly what solid-hull density integration does.
    assert got <= want * 1.05, (
        f"compiled mass {got:.1f} kg exceeds what the '{roles.MASS_MODEL}' model allows "
        f"({want:.1f} kg): the CoACD branch is not honouring the declared mass model")
    assert got >= want * 0.30, (
        f"compiled mass {got:.1f} kg is far below the declared {want:.1f} kg")


# ---- the vanilla de-repair, asserted on the emitted XML ------------------------
#
# No arm emits a contact exclude: carcass<->leaf contact stays live.


def _excludes(out: Path) -> list[str]:
    xml = (out / "model.xml").read_text()
    return [ln.strip() for ln in xml.splitlines() if "<exclude " in ln]


@pytest.mark.parametrize("oid,arm", [pytest.param(o, a, id=f"{o[:8]}-{a}")
                                     for o, a in VANILLA_CASES])
def test_a_vanilla_arm_emits_no_contact_exclude(oid, arm, build):
    b = build(oid, arm)
    assert not _excludes(b.out), (
        f"{arm} emitted {_excludes(b.out)}; the vanilla baseline is being repaired")
    assert b.recorded["leaf_carcass_contact"] == "live_as_shipped"

