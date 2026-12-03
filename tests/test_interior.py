"""Synthetic cuboid-mesh models for two refine/verify steps.

- `verify.mujoco.interior`: a drawer with its box passes, a front panel alone is
  front_only, a handle on a static front is handle_only and the re-segment repair turns
  it into a whole drawer, two doors on one hinge read fused and split into two hinges.
- `refine.lids.mode` (`lid_mode=joint|detached`) on a pot: the option resolves from its
  argument / env, `detached` writes a compiling `model_detached.xml` with the lid on
  `lid_free` and a `lift_off` interaction, `joint` writes no file, and the converter hook
  applies it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from simsure.refine.convert.build import BuildLog

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("trimesh")

from simsure.refine.lids import mode as LM  # noqa: E402
from simsure.verify.mujoco import interior as I  # noqa: E402

# carcass: x in [-0.25, 0.25] (front at +x), y in [-0.3, 0.3], z in [0, 0.6]; 2 cm walls
CARCASS = {
    0: ((-0.25, -0.23), (-0.3, 0.3), (0.0, 0.6)),     # back
    1: ((-0.25, 0.25), (-0.3, -0.28), (0.0, 0.6)),    # left
    2: ((-0.25, 0.25), (0.28, 0.3), (0.0, 0.6)),      # right
    3: ((-0.25, 0.25), (-0.3, 0.3), (0.58, 0.6)),     # top
    4: ((-0.25, 0.25), (-0.3, 0.3), (0.0, 0.02)),     # bottom
}
FRONT = ((0.23, 0.25), (-0.27, 0.27), (0.03, 0.57))
BOX = {
    11: ((-0.2, 0.23), (-0.26, 0.26), (0.04, 0.05)),  # box bottom
    12: ((-0.2, 0.23), (-0.26, -0.25), (0.05, 0.45)), # box sides
    13: ((-0.2, 0.23), (0.25, 0.26), (0.05, 0.45)),
    14: ((-0.21, -0.2), (-0.26, 0.26), (0.05, 0.45)), # box back
}
HANDLE = ((0.25, 0.28), (-0.06, 0.06), (0.29, 0.31))

def _cuboid(path: Path, b) -> None:
    (x0, x1), (y0, y1), (z0, z1) = b
    V = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    F = [(1, 2, 4), (1, 4, 3), (5, 7, 8), (5, 8, 6), (1, 5, 6), (1, 6, 2),
         (3, 4, 8), (3, 8, 7), (1, 3, 7), (1, 7, 5), (2, 6, 8), (2, 8, 4)]
    path.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in V) +
                    "".join(f"f {a} {b} {c}\n" for a, b, c in F))


def _model(d: Path, base: dict, leaf: dict, joint: str, info: dict | None = None,
           option: str = '<option><flag filterparent="disable"/></option>',
           mass: float = 0.1) -> Path:
    (d / "meshes").mkdir(parents=True)
    assets, geoms = [], {"base": [], "leaf": []}
    for side, parts in (("base", base), ("leaf", leaf)):
        for k, b in parts.items():
            _cuboid(d / "meshes" / f"p{k}_vis.obj", b)
            assets.append(f'<mesh name="p{k}_vis" file="p{k}_vis.obj"/>')
            geoms[side].append(f'<geom name="p{k}_vis" type="mesh" mesh="p{k}_vis" '
                               f'contype="0" conaffinity="0" group="2" density="0"/>'
                               f'<geom name="p{k}_c0" type="mesh" mesh="p{k}_vis" group="3" mass="{mass}"/>')
    xml = f"""<mujoco><compiler angle="radian" meshdir="meshes" autolimits="true"/>
{option}
<asset>{''.join(assets)}</asset>
<worldbody><body name="base">{''.join(geoms['base'])}
<body name="leaf">{joint}<body name="leaf_m">{''.join(geoms['leaf'])}</body></body>
</body></worldbody></mujoco>"""
    (d / "model.xml").write_text(xml)
    (d / "convert_info.json").write_text(json.dumps(
        info or {"joint_roles": {"j_target": "closure"}}))
    return d


SLIDE = '<joint name="j_target" type="slide" axis="1 0 0" range="0 0.3"/>'


def test_drawer_with_box_is_ok(tmp_path):
    d = _model(tmp_path / "m", CARCASS, {5: FRONT, **BOX}, SLIDE)
    r = I.measure(d, ["j_target"])[0]
    assert r["kind"] == "drawer" and r["class"] == "ok", r


def test_front_panel_alone_is_front_only(tmp_path):
    d = _model(tmp_path / "m", CARCASS, {5: FRONT}, SLIDE)
    r = I.measure(d, ["j_target"])[0]
    assert r["class"] == "front_only", r


def test_front_with_box_left_behind_is_panel_no_box(tmp_path):
    d = _model(tmp_path / "m", {**CARCASS, **BOX}, {5: FRONT}, SLIDE)
    r = I.measure(d, ["j_target"])[0]
    assert r["class"] == "panel_no_box", r


def test_handle_only_and_reseg(tmp_path):
    from simsure.refine import interior_repair as IR
    d = _model(tmp_path / "m", {**CARCASS, 5: FRONT, **BOX}, {10: HANDLE}, SLIDE)
    r = I.measure(d, ["j_target"])[0]
    assert r["class"] == "handle_only", r
    out = IR.reseg(d, "j_target", tmp_path / "fixed")
    assert out["final_class"] == "ok", out
    assert {5, 11, 12, 13, 14} <= set(out["moved_parts"]), out
    M = I.Model(tmp_path / "fixed")
    leaf = M.subtree("j_target")
    moved = {M.gpart[g] for g in M.vis if int(M.m.geom_bodyid[g]) in leaf}
    assert moved == {5, 10, 11, 12, 13, 14}


def test_fused_doors_split(tmp_path):
    from simsure.refine import interior_repair as IR
    left = ((0.23, 0.25), (-0.28, -0.005), (0.03, 0.57))
    right = ((0.23, 0.25), (0.005, 0.28), (0.03, 0.57))
    hinge = '<joint name="j_target" type="hinge" pos="0.25 -0.285 0.3" axis="0 0 -1" range="0 1.6"/>'
    d = _model(tmp_path / "m", CARCASS, {5: left, 6: right}, hinge)
    M = I.Model(d)
    r = I.measure_joint(M, "j_target")
    assert r["kind"] == "door" and r["fused"], r
    assert I.classify(r) == "fused"
    s = IR.split(d, "j_target", r, tmp_path / "split")
    M2 = I.Model(tmp_path / "split")
    assert set(M2.joints) == {"j_target", "j_target_split"}
    for j in M2.joints:
        r2 = I.measure_joint(M2, j)
        assert r2["kind"] == "door" and I.classify(r2) == "ok", (j, r2)
    # the new leaf opens outward about the far edge: its pivot sits at +y
    m = M2.m
    b = m.jnt_bodyid[m.joint("j_target_split").id]
    assert M2.d.xpos[b][1] > 0.25, s
    assert np.isclose(abs(m.jnt_axis[m.joint("j_target_split").id][2]), 1.0)


# --- lid mode ----------------------------------------------------------------------
# pot: 20 x 20 cm, 15 cm high, 1 cm walls; lid 22 x 22 x 1 cm resting on the rim
POT = {
    0: ((-0.10, 0.10), (-0.10, 0.10), (0.00, 0.01)),
    1: ((-0.10, -0.09), (-0.10, 0.10), (0.01, 0.15)),
    2: ((0.09, 0.10), (-0.10, 0.10), (0.01, 0.15)),
    3: ((-0.09, 0.09), (-0.10, -0.09), (0.01, 0.15)),
    4: ((-0.09, 0.09), (0.09, 0.10), (0.01, 0.15)),
}
LID = {5: ((-0.11, 0.11), (-0.11, 0.11), (0.1505, 0.1605))}

def _pot(d: Path) -> Path:
    return _model(d, POT, LID, '<joint name="j_target" type="slide" axis="0 0 1" range="0 0.1"/>',
                  info={"interactions": [{"part": "Body", "action": "pick_up"}]},
                  option="", mass=0.2)


def test_resolve(monkeypatch):
    monkeypatch.delenv("SIMSURE_REFINE_LID_MODE", raising=False)
    assert LM.resolve() == "joint"
    assert LM.resolve("detached") == "detached"
    monkeypatch.setenv("SIMSURE_REFINE_LID_MODE", "detached")
    assert LM.resolve() == "detached"
    with pytest.raises(ValueError):
        LM.resolve("loose")


def test_detached_writes_free_lid_and_interaction(tmp_path):
    d = _pot(tmp_path / "m")
    before = (d / "model.xml").read_text()
    rec = LM.apply(d, "detached", ["j_target"])
    assert (d / "model.xml").read_text() == before            # model.xml untouched
    m = mujoco.MjModel.from_xml_path(str(d / LM.DETACHED_XML))
    free = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lid_free")
    assert free >= 0 and m.jnt_type[free] == mujoco.mjtJoint.mjJNT_FREE
    info = json.loads((d / "convert_info.json").read_text())
    assert info["lid_mode"] == "detached"
    assert info["lids"][0]["lid_modes"] == ["joint", "detached"]
    lift = [it for it in info["interactions"] if it["action"] == "lift_off"]
    assert len(lift) == 1 and lift[0]["joint"] == "j_target" and lift[0]["lid_mode"] == "detached"
    assert {"part": "Body", "action": "pick_up"} in info["interactions"]   # prior entries kept
    assert rec["lids"][0]["files"]["detached"] == LM.DETACHED_XML
    # re-applying replaces, never duplicates, the lid entry
    LM.apply(d, "detached", ["j_target"])
    info = json.loads((d / "convert_info.json").read_text())
    assert sum(it["action"] == "lift_off" for it in info["interactions"]) == 1


def test_joint_mode_writes_no_file(tmp_path):
    d = _pot(tmp_path / "m")
    LM.apply(d, "joint", ["j_target"])
    assert not (d / LM.DETACHED_XML).exists()
    info = json.loads((d / "convert_info.json").read_text())
    assert info["lid_mode"] == "joint" and info["lids"] == [{"joint": "j_target", "lid_modes": ["joint"]}]


def test_detect_finds_the_pot_lid(tmp_path):
    d = _pot(tmp_path / "m")
    assert LM.detect(d, {"5": "Lid", "0": "Pot"}, "cooking pot") == ["j_target"]


def test_converter_hook(tmp_path):
    from simsure.refine.convert import build
    d = _pot(tmp_path / "m")
    c = object.__new__(build.Converter)
    c.log = BuildLog()
    c.lid_mode, c.lid_joints, c.lid_rec, c.notes = "detached", [], None, []
    c.part_meta = {5: {"name": "Lid"}, 0: {"name": "Pot"}}
    c.meta = {"object_name": "cooking pot", "category": "Cookware"}
    info = c.apply_lid_mode(d)
    assert info["lid_mode"] == "detached" and (d / LM.DETACHED_XML).exists()
    c2 = object.__new__(build.Converter)
    c2.log = BuildLog()
    c2.lid_mode, c2.lid_joints = "joint", []
    assert c2.apply_lid_mode(d) is None
