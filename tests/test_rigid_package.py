"""The Objaverse-rigid converter (`refine.rigid_package`): PhysXVerse's arms, the author
route, and its UV-carrying visual mesh."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from objaverse_fixtures import make_authored_package, textured_visuals_have_uvs
from simsure.core import arms as PX
from simsure.refine.rigid_package import convert as IPC
from simsure.refine.rigid_package import ladder as OC


# --------------------------------------------------------------------- the arms
def test_repairs_for_resolves_named_and_custom_arms():
    assert OC.repairs_for() == (PX.Repairs(), "S0")
    for arm in (*PX.NAMED_ARMS, f"{PX.RELEASE_ARM}-frictionloss"):
        rp, name = OC.repairs_for(arm)
        assert name == arm and rp == PX.arm_repairs(arm)
    assert OC.repairs_for(PX.RELEASE_ARM)[0].coacd     # the export's release arm, by name
    with pytest.raises(KeyError):
        OC.repairs_for("S11")


def test_a_rigid_record_names_the_repairs_that_did_nothing():
    rec = OC.repairs_record(PX.arm_repairs("release_v7"), "release_v7", rigid=True)
    assert rec["repairs_na"] == ["frictionloss", "hollow", "joint_direction", "joint_range"]
    assert rec["repairs_probe_side"] == ["joint_direction"]
    assert rec["arm"] == "release_v7" and rec["ladder_order"] == "v6"


@pytest.mark.parametrize("up", ["+X", "-X", "+Y", "-Y", "+Z", "-Z", (0.0, 0.0, 2.0)])
def test_up_rotation_takes_the_answer_to_world_z(up):
    R = OC.up_rotation(up)
    assert np.allclose(R @ OC.parse_up_axis(up), [0, 0, 1])
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)


def test_up_axis_default_is_the_gltf_convention():
    assert np.allclose(OC.up_rotation(None), OC.R_YUP)


# --------------------------------------------------------------------- widen_range
def test_a_widened_range_is_never_longer_than_one_the_converter_would_accept():
    assert OC.HINGE_WIDEN < OC.HINGE_MAX
    assert OC.SLIDE_WIDEN_FRAC < OC.SLIDE_MAX_FRAC


def test_widen_range_lengthens_short_travel_only():
    notes: list[str] = []
    assert OC.widen_range("hinge", np.deg2rad(12.0), 0.5, notes) == pytest.approx(OC.HINGE_WIDEN)
    assert OC.widen_range("hinge", np.deg2rad(53.0), 0.5, notes) == pytest.approx(np.deg2rad(53.0))
    assert OC.widen_range("slide", 0.028, 0.60, notes) == pytest.approx(0.36)
    # a small leaf has nothing longer to offer: the authored travel stays
    assert OC.widen_range("slide", 0.028, 0.04, notes) == pytest.approx(0.028)
    assert len(notes) == 2


# --------------------------------------------------------------------- author route
@pytest.fixture()
def pkg(tmp_path):
    return make_authored_package(tmp_path / "pa_urdf")


def _root(d):
    return ET.fromstring((Path(d) / "model.xml").read_text())


def test_s0_colliders_are_the_part_meshes_not_a_box_shell(pkg, tmp_path):
    info = IPC.convert_authored(pkg, tmp_path / "out")
    assert info["repairs"] == [] and info["arm"] == "S0"
    assert info["source"] == "objaverse_rigid"             # the CLI source name
    assert info["ladder_order"] == "v6"
    assert info["collider_kind"] == "implicit_convex_hull_per_part"
    root = _root(tmp_path / "out")
    names = [g.get("name") or "" for g in root.iter("geom")]
    assert not any(n.startswith(("door_slab", "carcass_panel")) for n in names)
    cols = [g for g in root.iter("geom") if g.get("contype") != "0"]
    assert cols and all(g.get("type") == "mesh" for g in cols)
    assert root.find("contact") is None                    # no exclude on S0
    assert info["target_joint"] == "j_target"
    assert info["target_joint_range"] == pytest.approx([0.0, 1.4])


def test_authored_visuals_have_uvs_and_never_the_collision_mesh(pkg, tmp_path):
    IPC.convert_authored(pkg, tmp_path / "out")
    root = _root(tmp_path / "out")
    assert textured_visuals_have_uvs(tmp_path / "out" / "model.xml") == []
    vis = [g for g in root.iter("geom") if g.get("group") == "2"]
    assert vis and all(g.get("material") for g in vis)
    files = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    assert not any("_collision" in files[g.get("mesh")] for g in vis)


def test_same_arm_same_rules_as_the_reuse_route(pkg, tmp_path):
    arm = "release_v7-coacd+thicken+hollow+rest_pose+joint_range+joint_direction"
    info = IPC.convert_authored(pkg, tmp_path / "out", arm=arm)
    assert info["repairs"] == ["friction", "frictionloss"]
    assert info["leaf_carcass_contact"] == "live_as_shipped"
    root = _root(tmp_path / "out")
    assert root.find("contact/exclude") is None
    assert float(root.find(".//joint[@name='j_target']").get("frictionloss")) > 0


def test_collision_hulls_counts_the_finished_model_after_the_rest_clear(pkg, tmp_path):
    """A door sunk 5 mm into the carcass at rest: the rest-overlap clear re-splits its
    hull after emit, so the record must count the written model, not the emit."""
    for mod in ("coacd", "manifold3d", "igl"):          # the carve: the [refine] extra
        pytest.importorskip(mod)
    import mujoco
    from simsure.refine.convert import mjcf_edit
    u = pkg / "model.urdf"
    u.write_text(u.read_text().replace("0.262000", "0.255000"))
    arm = "release_v7-coacd+thicken+hollow+rest_pose+joint_range+joint_direction"
    info = IPC.convert_authored(pkg, tmp_path / "out", arm=arm)
    assert info["rest_overlap_cleared"]["joints"]["j_target"]["method"].endswith("_carve")
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "out" / "model.xml"))
    n = sum(1 for g in range(m.ngeom) if m.geom_group[g] == 3)
    assert n > 2                                     # emit wrote one hull per part
    assert info["collision_hulls"] == n == mjcf_edit.collision_hulls(tmp_path / "out" / "model.xml")


def test_author_up_axis_restands_the_package(pkg, tmp_path):
    a = IPC.convert_authored(pkg, tmp_path / "a", name="m")
    IPC.convert_authored(pkg, tmp_path / "b", name="m", up_axis="+Y")   # default
    c = IPC.convert_authored(pkg, tmp_path / "c", name="m", up_axis="+X")
    assert (tmp_path / "a" / "model.xml").read_text() == \
        (tmp_path / "b" / "model.xml").read_text()
    za = np.ptp([v for v in _heights(tmp_path / "a")])
    zc = np.ptp([v for v in _heights(tmp_path / "c")])
    assert za == pytest.approx(1.0, abs=0.02) and zc == pytest.approx(0.6, abs=0.02)
    assert a["total_mass_kg"] == pytest.approx(c["total_mass_kg"], rel=1e-3)


def _heights(d):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(Path(d) / "model.xml"))
    dd = mujoco.MjData(m)
    mujoco.mj_forward(m, dd)
    zs = []
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = (dd.geom_xmat[g].reshape(3, 3) @ v.T).T + dd.geom_xpos[g]
        zs.extend(w[:, 2].tolist())
    return zs


def test_author_rigid_selects_a_rigid_profile(pkg, tmp_path):
    from simsure.verify.mujoco import dynamic
    info = IPC.convert_authored(pkg, tmp_path / "out", rigid=True)
    assert "target_joint" not in info and info["kinematics"] == "rigid"
    assert (_root(tmp_path / "out").find(".//freejoint")) is not None
    assert dynamic.profile_record(tmp_path / "out")["profile"].startswith("Rigid-")
    assert textured_visuals_have_uvs(tmp_path / "out" / "model.xml") == []


def test_rigid_joint_repairs_are_recorded_na(pkg, tmp_path):
    """Joint-side repairs are recorded as n/a on a rigid object, never silently "on"."""
    arm = "release_v7-coacd+thicken+hollow+rest_pose+joint_range+joint_direction"
    info = IPC.convert_authored(pkg, tmp_path / "out", arm=arm, rigid=True)
    assert info["repairs_na"] == ["frictionloss"]
    assert info["friction_source"] == "material"


# --------------------------------------------------------------------- the g4 driver
def test_g4_rigid_without_a_package_says_why(tmp_path):
    from simsure.refine.rigid_package import build as B
    (tmp_path / "work" / "u1").mkdir(parents=True)
    res = B.g4_rigid("u1", tmp_path, tmp_path / "converted", record_path=tmp_path / "g4.json")
    assert res == {"ok": False, "why": "no package at pkg_rigid"}
    assert (tmp_path / "g4.json").is_file()


def test_meta_of_reads_the_intake_row(tmp_path):
    import json
    from simsure.refine.rigid_package import build as B
    (tmp_path / "intake").mkdir()
    (tmp_path / "intake" / "routes.json").write_text(json.dumps({"routed": {"u1": {
        "name": "Old Chest", "synsets": [{"name": "chest.n.02"}, {"name": "box.n.01"}],
        "animationCount": 0}}}))
    m = B.meta_of("u1", tmp_path)
    assert m == {"uid": "u1", "title": "Old Chest", "synsets": ["box.n.01", "chest.n.02"],
                 "animated": False}
    assert B.meta_of("missing", tmp_path)["title"] == ""
