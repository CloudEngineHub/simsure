"""The example assets load; the full verify/refine runs are slow tests.

`examples/README.md` lists each example with its profile and result; `MODELS` is the
same list, checked."""
import json
from pathlib import Path

import mujoco
import pytest

from simsure.sources.generic_urdf.to_source import to_source

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CABINET = EXAMPLES / "cabinet_mjcf" / "cabinet.xml"
DRAWER = EXAMPLES / "drawer_urdf" / "drawer.urdf"

#: example dir -> (profile, tier, failed tests) of `simsure verify <dir>/model.xml`
MODELS = {
    "park_bench_rigid_standing": ("Rigid-Standing", "verified", []),
    "screwdriver_rigid_unposed": ("Rigid-Unposed", "verified", []),
    "wall_lamp_rigid_mounted": ("Rigid-Mounted", "verified", []),
    "fridge_articulated_standing": ("Articulated-Standing", "verified", []),
    "sunglasses_articulated_unposed": ("Articulated-Unposed", "verified", []),
    "door_articulated_mounted": ("Articulated-Mounted", "verified", []),
    "bedside_cabinet_raw": ("Articulated-Standing", "partial", ["G2", "A3", "A6b|A8b"]),
    "bedside_cabinet_refined": ("Articulated-Standing", "verified", []),
}
HAND_BUILT = ("cabinet_mjcf", "drawer_urdf")


def test_the_example_mjcf_compiles_with_one_hinge():
    m = mujoco.MjModel.from_xml_path(str(CABINET))
    assert m.njnt == 1 and m.jnt_type[0] == mujoco.mjtJoint.mjJNT_HINGE


def test_the_example_urdf_becomes_one_slide(tmp_path):
    rep = to_source(DRAWER, tmp_path / "src", "drawer")
    assert [j["name"] for j in rep["movable_joints"]] == ["drawer_slide"]


def test_every_example_is_listed_and_credited():
    dirs = {p.name for p in EXAMPLES.iterdir() if p.is_dir()}
    assert dirs == set(MODELS) | set(HAND_BUILT)
    readme = (EXAMPLES / "README.md").read_text()
    notice = (EXAMPLES / "NOTICE.md").read_text()
    for name in dirs:
        assert f"`{name}`" in readme, f"{name}: not in examples/README.md"
    for name in MODELS:
        assert f"`{name}`" in notice, f"{name}: no credit in examples/NOTICE.md"


@pytest.mark.parametrize("name", sorted(MODELS))
def test_the_example_models_compile(name):
    m = mujoco.MjModel.from_xml_path(str(EXAMPLES / name / "model.xml"))
    assert m.ngeom > 0
    assert (EXAMPLES / name / "convert_info.json").is_file()


@pytest.mark.parametrize("name", sorted(MODELS))
def test_the_example_build_records_name_a_cli_source(name):
    """`convert_info.json`'s `source` is a name `simsure` commands take."""
    from simsure.sources.base import SPECS
    info = json.loads((EXAMPLES / name / "convert_info.json").read_text())
    assert info["source"] in SPECS, info["source"]


@pytest.mark.slow
def test_the_example_mjcf_verifies(tmp_path):
    from simsure.verify.mujoco.gate_mjcf import gate_mjcf
    rec = gate_mjcf(CABINET, "cabinet", tmp_path)
    assert rec["verdict"]["tier"] == "verified", rec["verdict"]


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(MODELS))
def test_the_example_verdicts(name, tmp_path):
    """`simsure verify examples/<name>/model.xml` gives the README's result."""
    from simsure import cli
    profile, tier, failed = MODELS[name]
    code = cli.main(["verify", str(EXAMPLES / name / "model.xml"), "--out", str(tmp_path)])
    v = json.loads((tmp_path / f"{name}.json").read_text())["verdict"]
    assert (v["profile"], v["tier"], v["failed_gates"]) == (profile, tier, failed), v
    assert code == (0 if tier == "verified" else 3)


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
    from simsure import cli
    assert cli.main(["refine-urdf", str(DRAWER), "--out", str(tmp_path)]) == 0
    rel = json.loads((tmp_path / "release.json").read_text())
    assert rel["steps"][0] == "release_v6" and "friction_stamp" in rel["steps"]
    info = json.loads((tmp_path / "model" / "convert_info.json").read_text())
    assert rel["source"] == info["source"] == "generic_urdf" and info["name"].startswith("urdf_")
