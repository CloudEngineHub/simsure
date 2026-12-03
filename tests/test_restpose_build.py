"""The rest-pose step in a build: the converter re-poses a standing asset that does not
settle as authored, records it, and the re-posed model is what G1 then judges.

The staged fixtures (`tests/fixtures/staged`) built at `release_v6` all settle as
authored (the step finds nothing to do on them), so the asset is synthetic: an
8 x 8 x 60 cm stick authored 10 deg off its end, as a URDF staged by the generic URDF
front end."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from simsure.core.arms import Repairs, arm_repairs
from simsure.refine.convert.build import Converter
from simsure.sim import floor_scene, restpose
from simsure.sources.generic_urdf.to_source import to_source


def _box_obj(hx: float, hy: float, hz: float) -> str:
    v = [(x, y, z) for x in (-hx, hx) for y in (-hy, hy) for z in (0.0, 2 * hz)]
    f = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    return ("".join(f"v {x} {y} {z}\n" for x, y, z in v)
            + "".join(f"f {a} {b} {c}\nf {a} {c} {d}\n" for a, b, c, d in f))


def _stage(tmp: Path, tilt_deg: float) -> Path:
    """A one-link URDF stick (z-up, the visual tilted about x), staged as source `o`."""
    import math
    (tmp / "in" / "m").mkdir(parents=True)
    (tmp / "in" / "m" / "stick.obj").write_text(_box_obj(0.04, 0.04, 0.30))
    (tmp / "in" / "model.urdf").write_text(
        '<robot name="stick"><link name="base"><visual>'
        f'<origin xyz="0 0 0" rpy="{math.radians(tilt_deg)} 0 0"/>'
        '<geometry><mesh filename="m/stick.obj"/></geometry></visual></link></robot>')
    to_source(tmp / "in" / "model.urdf", tmp / "src", "o",
              {"object_name": "floor lamp", "links": {"base": {"material": "wood"}}})
    return tmp / "src"


def _build(src: Path, out: Path, repairs: Repairs) -> tuple[Path, dict]:
    c = Converter("o", out, src_root=src, repairs=repairs, release="generic_urdf",
                  prefix="urdf")
    info = c.run()
    return Path(c.out), info


def test_the_build_re_poses_a_standing_asset_that_does_not_settle(tmp_path):
    src = _stage(tmp_path, 10.0)
    # without the step the built stick falls over: G1 fails
    d0, info0 = _build(src, tmp_path / "off", Repairs())
    assert info0["rest_pose"] is None
    assert not floor_scene.settle_on_floor(d0, pin_joints=True)["rests"]

    # with it, the build turns it ~10 deg onto its end and records what it did
    d1, info1 = _build(src, tmp_path / "on", Repairs(rest_pose=True))
    rp = info1["rest_pose"]
    assert "rest_pose" in info1["repairs"]
    assert rp["applied"] and rp["method"] == "hull" and rp["support"] == "floor"
    assert rp["rotation_deg"] == pytest.approx(10.0, abs=1.0)
    assert rp["up_turn_deg"] <= 15.0 and rp["rests_after"]
    assert any(n.startswith("rest pose: turned") for n in info1["notes"])
    # the file on disk is the re-posed model, and G1 judges that model
    on_disk = json.loads((d1 / "convert_info.json").read_text())
    assert on_disk["rest_pose"]["quat"] == rp["quat"]
    assert floor_scene.settle_on_floor(d1, pin_joints=True)["rests"]
    assert restpose.record_fields(on_disk) == {
        "rest_pose_applied": True, "rest_pose_method": "hull",
        "rest_tilt_before": rp["tilt_before_deg"], "rest_tilt_after": rp["tilt_after_deg"],
        "rest_rotation_deg": rp["rotation_deg"]}


def test_the_release_arm_runs_the_step_and_leaves_resting_assets_alone(tmp_path):
    assert arm_repairs("release_v6").rest_pose
    src = _stage(tmp_path, 0.0)
    d, info = _build(src, tmp_path / "out", Repairs(rest_pose=True))
    assert info["rest_pose"]["method"] == "already_rests"
    assert not info["rest_pose"]["applied"]


@pytest.mark.parametrize("support", ["wall", "loose"])
def test_the_build_never_re_poses_mounted_or_unposed_assets(tmp_path, monkeypatch, support):
    # the VLM prior's support answer, as the converter reads it
    fields = Converter._prior_fields
    monkeypatch.setattr(Converter, "_prior_fields",
                        lambda self: {**fields(self), "support": support})
    src = _stage(tmp_path, 10.0)
    d, info = _build(src, tmp_path / "out", Repairs(rest_pose=True))
    assert info["support"] == support
    assert info["rest_pose"]["skipped"] and not info["rest_pose"]["applied"]
    assert not floor_scene.settle_on_floor(d, pin_joints=True, pose=None)["rests"]
