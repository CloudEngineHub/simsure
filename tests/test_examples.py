"""The README's example assets load; the full verify/refine runs are slow tests."""
from pathlib import Path

import mujoco
import pytest

from simsure.sources.generic_urdf.to_source import to_source

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CABINET = EXAMPLES / "cabinet_mjcf" / "cabinet.xml"
DRAWER = EXAMPLES / "drawer_urdf" / "drawer.urdf"


def test_the_example_mjcf_compiles_with_one_hinge():
    m = mujoco.MjModel.from_xml_path(str(CABINET))
    assert m.njnt == 1 and m.jnt_type[0] == mujoco.mjtJoint.mjJNT_HINGE


def test_the_example_urdf_becomes_one_slide(tmp_path):
    rep = to_source(DRAWER, tmp_path / "src", "drawer")
    assert [j["name"] for j in rep["movable_joints"]] == ["drawer_slide"]


@pytest.mark.slow
def test_the_example_mjcf_verifies(tmp_path):
    from simsure.verify.mujoco.gate_mjcf import gate_mjcf
    rec = gate_mjcf(CABINET, "cabinet", tmp_path)
    assert rec["verdict"]["tier"] == "verified", rec["verdict"]


@pytest.mark.slow
def test_the_example_urdf_refines_to_verified(tmp_path):
    pytest.importorskip("coacd")
    from simsure.sources.generic_urdf.gate import gate_urdf
    rec = gate_urdf(DRAWER, "drawer", tmp_path)
    assert rec["verdict"]["verified"], rec["verdict"]


@pytest.mark.slow
def test_refine_urdf_runs_the_full_release_pipeline(tmp_path, capsys):
    """`refine-urdf` default = `refine --arm release`: stamp + final steps, named as the
    user's asset (`urdf_*`, source generic_urdf), not as a PhysXVerse one."""
    pytest.importorskip("coacd")
    import json
    from simsure import cli
    assert cli.main(["refine-urdf", str(DRAWER), "--out", str(tmp_path)]) == 0
    rel = json.loads((tmp_path / "release.json").read_text())
    assert rel["steps"][0] == "release_v6" and "friction_stamp" in rel["steps"]
    info = json.loads((tmp_path / "model" / "convert_info.json").read_text())
    assert rel["source"] == info["source"] == "generic_urdf" and info["name"].startswith("urdf_")
