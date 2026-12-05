"""`verify.mujoco.canon` / `gate_mjcf`: an authored MJCF gated as authored (canon
invariants; one slow e2e)."""
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from simsure.verify.mujoco import canon

#: a cabinet as an agent might write it: default classes, degrees, a door that opens
#: toward -q, a primitive visual with density 0, an excluded pair, a freejoint, an
#: actuator and gravcomp on the door
CABINET = """<mujoco model="agent cabinet">
  <option gravity="0 0 -5"/>
  <default>
    <default class="vis"><geom contype="0" conaffinity="0" density="0" rgba=".8 .7 .6 1"/></default>
    <default class="col"><geom friction="0.5 0.01 0.001" density="600" group="1"/>
      <joint damping="0.4" frictionloss="0.02"/></default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="Cabinet Body" pos="0 0 0.4" childclass="col">
      <freejoint/>
      <geom name="shell_back" type="box" size=".2 .02 .4" pos="0 .18 0"/>
      <geom name="shell_left" type="box" size=".02 .2 .4" pos="-.18 0 0"/>
      <geom name="shell_right" type="box" size=".02 .2 .4" pos=".18 0 0"/>
      <geom name="look" class="vis" type="box" size=".2 .2 .4"/>
      <body name="door" pos="-.2 -.2 0" gravcomp="1">
        <joint name="hinge" type="hinge" axis="0 0 1" range="-100 0"/>
        <geom name="panel" type="box" size=".2 .01 .38" pos=".2 0 0"/>
        <geom name="panel_look" class="vis" type="cylinder" size=".01 .38" pos=".38 -.02 0"/>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="Cabinet Body" body2="door"/></contact>
  <actuator><position joint="hinge" kp="10"/></actuator>
</mujoco>
"""


@pytest.fixture()
def cabinet(tmp_path):
    p = tmp_path / "agent" / "model.xml"
    p.parent.mkdir()
    p.write_text(CABINET)
    out = tmp_path / "ship"
    rec = canon.canonicalise(p, out, "cab1", meta={"object_name": "cabinet"})
    return p, out, rec


def test_canon_names_and_notes(cabinet):
    _, out, rec = cabinet
    m = mujoco.MjModel.from_xml_path(str(out / "model.xml"))
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)}
    assert names == {"base", "door"}
    assert m.njnt == 1 and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, 0) == "j_target"
    assert m.nu == 0 and m.ngeom == 6                       # floor gone, actuator gone
    notes = " ".join(rec["canon_notes"])
    for want in ("freejoint", "actuator", "gravcomp", "worldbody geom", "gravity",
                 "flipped", "flattened"):
        assert want in notes, want
    assert rec["name_map"]["bodies"]["Cabinet Body"] == "base"
    assert 'class="' not in (out / "model.xml").read_text()


def test_canon_range_flip_and_flags(cabinet):
    _, out, _ = cabinet
    m = mujoco.MjModel.from_xml_path(str(out / "model.xml"))
    lo, hi = m.jnt_range[0]
    assert lo == 0.0 and np.isclose(hi, np.deg2rad(100))     # degrees resolved, flipped
    assert np.allclose(m.jnt_axis[0], [0, 0, -1])
    assert m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
    assert np.allclose(m.opt.gravity, [0, 0, -9.81])
    assert m.body_gravcomp[2] == 0.0


def test_canon_physics_unchanged(cabinet):
    p, out, _ = cabinet
    s = mujoco.MjSpec.from_file(str(p))
    m0 = s.compile()
    m1 = mujoco.MjModel.from_xml_path(str(out / "model.xml"))
    assert np.allclose(m0.body_mass, m1.body_mass, rtol=1e-12)
    assert np.allclose(m0.dof_damping[6:], m1.dof_damping)        # 6 = the freejoint
    assert np.allclose(m0.dof_frictionloss[6:], m1.dof_frictionloss)
    assert np.allclose(m0.geom_friction[1:], m1.geom_friction)  # floor (geom 0) removed


def test_canon_visuals_baked_and_grouped(cabinet):
    _, out, _ = cabinet
    m = mujoco.MjModel.from_xml_path(str(out / "model.xml"))
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if n.endswith("_vis"):
            assert m.geom_group[g] == 2 and (out / "meshes" / f"{n}.obj").exists()
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
        else:
            assert m.geom_group[g] == 3 and "_c" in n
    # the cylinder visual sits at +0.38 in x of the door frame
    import trimesh
    v = trimesh.load(out / "meshes" / "door_v0_vis.obj", force="mesh").vertices
    assert np.isclose(v[:, 0].mean(), 0.38, atol=1e-3)


def test_canon_noexclude_and_info(cabinet):
    _, out, _ = cabinet
    assert "<exclude" in (out / "model.xml").read_text()
    assert "<exclude" not in (out / "model_noexclude.xml").read_text()
    info = json.loads((out / "convert_info.json").read_text())
    assert info["target_joint"] == "j_target" and info["target_body"] == "door"
    assert info["carcass_body"] == "base" and info["kinematics"] == "articulated"
    assert info["leaf_spinner"] is False


def test_canon_keeps_the_size_prior(tmp_path):
    """M1/M5 read the size prior from the canonical copy: `vlm_size` (and the declared
    box) from ``info_from``, `object_prior.json` from ``prior_dir``. Dropping them failed
    released assets over 6 m on M1 with `prior_from: none`."""
    p = tmp_path / "agent" / "model.xml"
    p.parent.mkdir()
    p.write_text(CABINET)
    vs = {"used": False, "declared_h_m": 7.0, "prior_h_m": 6.5}
    (p.parent / "convert_info.json").write_text(json.dumps(
        {"vlm_size": vs, "declared_dimension_cm": "700*300*700"}))
    pri = tmp_path / "priors"
    pri.mkdir()
    (pri / "object_prior.json").write_text("{}")
    out = tmp_path / "o"
    canon.canonicalise(p, out, "x", prior_dir=pri, info_from=p.parent / "convert_info.json")
    info = json.loads((out / "convert_info.json").read_text())
    assert info["vlm_size"] == vs and info["declared_dimension_cm"] == "700*300*700"
    assert (out / "object_prior.json").read_text() == "{}"


def test_canon_refuses_two_roots(tmp_path):
    p = tmp_path / "m.xml"
    p.write_text('<mujoco><worldbody><body><geom size=".1"/></body>'
                 '<body pos="1 0 0"><geom size=".1"/></body></worldbody></mujoco>')
    with pytest.raises(canon.CanonError) as e:
        canon.canonicalise(p, tmp_path / "o", "x")
    assert e.value.kind == "bad_tree"


def test_canon_spinner(tmp_path):
    p = tmp_path / "m.xml"
    p.write_text('<mujoco><compiler angle="radian"/><worldbody><body name="c">'
                 '<geom type="box" size=".1 .1 .1"/><body name="wheel" pos=".1 0 0">'
                 '<joint name="spin" axis="1 0 0" limited="false"/>'
                 '<geom type="cylinder" size=".05 .01"/></body></body></worldbody></mujoco>')
    rec = canon.canonicalise(p, tmp_path / "o", "x")
    assert rec["joints"][0]["leaf_spinner"] is True
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "o" / "model.xml"))
    assert m.jnt_limited[0] and np.isclose(m.jnt_range[0][1], np.pi)


def test_canon_unused_nested_default(tmp_path):
    """A named class no element uses must be removed too (an agent's switch:
    "named default classes survived flattening")."""
    p = tmp_path / "m.xml"
    p.write_text('<mujoco><default><default class="vis"><geom contype="0" conaffinity="0"/>'
                 '<default class="unused"><geom rgba="1 0 0 1"/></default></default></default>'
                 '<worldbody><body name="c"><geom type="box" size=".1 .1 .1"/>'
                 '<geom class="vis" type="sphere" size=".05"/></body></worldbody></mujoco>')
    canon.canonicalise(p, tmp_path / "o", "x")
    assert "<default" not in (tmp_path / "o" / "model.xml").read_text()


def test_canon_skin_bodies_renamed(tmp_path):
    """A skin names bodies; renaming the root to `base` must rename them in the skin."""
    p = tmp_path / "m.xml"
    verts = " ".join(f"{x} {y} {z}" for x in (0, .1) for y in (0, .1) for z in (0, .1))
    p.write_text('<mujoco><worldbody><body name="main_body"><geom type="box" size=".1 .1 .1"/>'
                 '<body name="tip" pos=".2 0 0"><joint type="hinge" axis="0 0 1" range="0 1"/>'
                 '<geom type="sphere" size=".02"/></body></body></worldbody>'
                 f'<deformable><skin name="s" vertex="{verts}" face="0 1 2 1 3 2">'
                 '<bone body="main_body" bindpos="0 0 0" bindquat="1 0 0 0" vertid="0 1 2 3" '
                 'vertweight="1 1 1 1"/><bone body="tip" bindpos=".2 0 0" bindquat="1 0 0 0" '
                 'vertid="4 5 6 7" vertweight="1 1 1 1"/></skin></deformable></mujoco>')
    canon.canonicalise(p, tmp_path / "o", "x")
    mujoco.MjModel.from_xml_path(str(tmp_path / "o" / "model.xml"))


def test_canon_renames_a_model_already_in_our_joint_names(tmp_path):
    """Our own exports name joints j_target / j_1. When canon's target pick (heaviest
    subtree) is the second joint, renaming the first to j_1 must not collide with the
    second's old name ("repeated name 'j_1'")."""
    p = tmp_path / "m.xml"
    p.write_text('<mujoco><compiler angle="radian"/><worldbody><body name="c">'
                 '<geom type="box" size=".2 .2 .2"/>'
                 '<body name="light" pos=".2 0 0"><joint name="j_target" axis="0 0 1" range="0 1"/>'
                 '<geom type="box" size=".01 .1 .1" density="100"/></body>'
                 '<body name="heavy" pos="-.2 0 0"><joint name="j_1" axis="0 0 1" range="0 1"/>'
                 '<geom type="box" size=".05 .2 .2" density="2000"/></body>'
                 '</body></worldbody></mujoco>')
    rec = canon.canonicalise(p, tmp_path / "o", "x")
    assert rec["name_map"]["joints"] == {"j_target": "j_1", "j_1": "j_target"}
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "o" / "model.xml"))
    assert {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, k) for k in range(m.njnt)} == {"j_target", "j_1"}


def test_canon_inlines_main_default(tmp_path):
    """A main-class `<default><joint>` must not survive: joint locking counts every
    `<joint>` tag (13/80 pilot release models failed "locked N+1 of N")."""
    from simsure.verify.mujoco.multijoint import lock_joints_xml
    p = tmp_path / "m.xml"
    p.write_text('<mujoco><compiler angle="radian"/><default>'
                 '<joint damping="0.24" frictionloss="0.1"/><geom friction="0.65 0.01 0.001"/>'
                 '</default><worldbody><body name="c"><geom type="box" size=".2 .2 .2"/>'
                 '<body name="d" pos=".2 0 0"><joint name="h" axis="0 0 1" range="0 1.5"/>'
                 '<geom type="box" size=".01 .2 .2" pos="0 .2 0" friction="0.7 0.05 0.001"/>'
                 '</body></body></worldbody></mujoco>')
    canon.canonicalise(p, tmp_path / "o", "x")
    text = (tmp_path / "o" / "model.xml").read_text()
    assert "<default" not in text
    m0 = mujoco.MjModel.from_xml_path(str(p))
    m1 = mujoco.MjModel.from_xml_path(str(tmp_path / "o" / "model.xml"))
    assert np.allclose(m0.dof_damping, m1.dof_damping)
    assert np.allclose(m0.dof_frictionloss, m1.dof_frictionloss)
    assert np.allclose(m0.geom_friction, m1.geom_friction)
    _, locked = lock_joints_xml(text, set())
    assert len(locked) == 1


#: every geom a box collider: no mesh, so nothing for G4 to voxelise
BOX_CABINET = """<mujoco model="boxcab">
  <compiler angle="radian"/>
  <worldbody>
    <body name="body">
      <freejoint/>
      <geom type="box" size="0.25 0.2 0.01" pos="0 0 0.01" mass="2"/>
      <geom type="box" size="0.25 0.2 0.01" pos="0 0 0.79" mass="2"/>
      <geom type="box" size="0.01 0.2 0.4" pos="-0.24 0 0.4" mass="2"/>
      <geom type="box" size="0.01 0.2 0.4" pos="0.24 0 0.4" mass="2"/>
      <geom type="box" size="0.25 0.01 0.4" pos="0 0.19 0.4" mass="2"/>
      <body name="door" pos="-0.25 -0.215 0.4">
        <joint name="hinge" type="hinge" axis="0 0 -1" range="0 1.57" damping="0.1"/>
        <geom type="box" size="0.25 0.01 0.39" pos="0.25 0 0" mass="1"/>
        <geom type="box" size="0.01 0.015 0.06" pos="0.45 -0.025 0" mass="0.05"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _box_cabinet(tmp_path) -> Path:
    p = tmp_path / "boxcab" / "model.xml"
    p.parent.mkdir()
    p.write_text(BOX_CABINET)
    return p


def test_primitive_only_cabinet_verifies_with_g4_na(tmp_path):
    from simsure.verify.mujoco import gate_mjcf as gate
    r = gate.gate_mjcf(_box_cabinet(tmp_path), "boxcab", tmp_path / "out")
    assert r["static"]["gates"]["G4"] == "n/a"
    assert "error_text" not in r["static"]
    assert r["verdict"]["tier"] == "verified", r["verdict"]


def test_errored_gate_keeps_its_text_in_the_record(tmp_path, monkeypatch):
    from simsure.verify.mujoco import gate_mjcf as gate
    from simsure.verify.mujoco.static import run as static_run

    def boom(_):
        raise RuntimeError("synthetic")
    monkeypatch.setitem(static_run.CHECKS, "G4", boom)
    r = gate.gate_mjcf(_box_cabinet(tmp_path), "boxcab", tmp_path / "out")
    assert r["static"]["gates"]["G4"] == "error"
    assert r["static"]["error_text"] == {"G4": "RuntimeError: synthetic"}


def test_record_names_the_judge_that_exists(tmp_path):
    """`criteria` is the import path of the judge, and it imports."""
    import importlib
    from simsure.core import criteria
    from simsure.verify.mujoco import gate_mjcf as gate
    p = tmp_path / "m.xml"
    p.write_text('<mujoco><worldbody><body><geom size=".1"/></body>'
                 '<body pos="1 0 0"><geom size=".1"/></body></worldbody></mujoco>')
    r = gate.gate_mjcf(p, "two_roots", tmp_path / "out")
    assert r["criteria"] == "simsure.core.criteria.judge_object"
    mod, name = r["criteria"].rsplit(".", 1)
    assert getattr(importlib.import_module(mod), name) is criteria.judge_object


#: an exported release asset dir, e.g. GRUtopia `c_016e82cbde23fa6840907536f52d9d83`
SHIPPED_ASSET = os.environ.get("SIMSURE_TEST_SHIPPED_ASSET")


@pytest.mark.slow
@pytest.mark.skipif(not SHIPPED_ASSET, reason="SIMSURE_TEST_SHIPPED_ASSET unset")
def test_gate_shipped_single_joint(tmp_path):
    """A corpus release model (verified, one joint) gated as authored at its arm."""
    from simsure.verify.mujoco import gate_mjcf as gate
    SHIPPED = Path(SHIPPED_ASSET) / "sim" / "fixed_main"
    r = gate.gate_mjcf(SHIPPED / "model.xml", "c_016e82cb", tmp_path, arm="S11",
                       info_from=SHIPPED / "convert_info.json")
    assert r["verdict"]["tier"] == "verified", r["verdict"]


def test_a_canonical_copy_that_does_not_compile_is_a_does_not_load_record(tmp_path,
                                                                          monkeypatch):
    """A released UniPhys model whose moving part weighs ~0 kg loads as authored but not
    as the canonical copy: verify writes a failed `does_not_load` record, no traceback."""
    from simsure.verify.mujoco.gate_mjcf import gate_mjcf
    p = tmp_path / "agent" / "model.xml"
    p.parent.mkdir()
    p.write_text(CABINET)
    real = canon.mujoco.MjModel.from_xml_path

    def load(path, *a, **k):
        if Path(path).parent.name == "ship":
            raise ValueError("Error: mass and inertia of moving bodies must be larger "
                             "than mjMINVAL")
        return real(path, *a, **k)
    monkeypatch.setattr(canon.mujoco.MjModel, "from_xml_path", load)
    rec = gate_mjcf(p, "x", tmp_path / "out")
    assert rec["verdict"]["failure"] == "does_not_load"
    assert "does not compile" in rec["static"]["error"]
