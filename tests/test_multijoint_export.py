"""Multi-joint export: one model with every leaf free, each joint gated with the others
locked."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
trimesh = pytest.importorskip("trimesh")

from simsure.core import arms
from simsure.refine.convert import build
from simsure.refine import multijoint as RMJ  # noqa: E402
from simsure.verify.mujoco import multijoint as MJ  # noqa: E402

OID = "nest0001"


def _box(path: Path, centre, extents):
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=extents,
                         transform=trimesh.transformations.translation_matrix(centre)
                         ).export(path)


def _nested_object(root: Path, names=("body", "drawer", "cap", "door")) -> Path:
    """Carcass, a drawer sliding out of it, a knob hinged on the drawer (nested), and a
    door hinged on the carcass. PhysXVerse layout: global-frame meshes,
    parent -movable(pivot)-> abstract -fixed(-pivot)-> mesh link."""
    d = root / OID
    _box(d / "partobj/0/0.obj", (0, 0, 0.5), (1.0, 1.0, 1.0))        # carcass
    _box(d / "partobj/1/1.obj", (0.55, 0, 0.3), (0.1, 0.8, 0.2))     # drawer front
    _box(d / "partobj/2/2.obj", (0.62, 0, 0.3), (0.04, 0.04, 0.04))  # knob on the drawer
    _box(d / "partobj/3/3.obj", (0.55, 0, 0.75), (0.1, 0.8, 0.4))    # door
    links = "<link name='l_world'/>" + "".join(
        f"<link name='l_{i}'><visual><geometry><mesh filename='partobj/{i}/{i}.obj'/>"
        f"</geometry></visual></link><link name='abstract_{i}'/>" for i in range(4))

    def mov(name, typ, parent, i, pivot, axis, lo, hi):
        p = " ".join(map(str, pivot))
        n = " ".join(str(-x) for x in pivot)
        return (f"<joint name='{name}' type='{typ}'><parent link='{parent}'/>"
                f"<child link='abstract_{i}'/><origin xyz='{p}'/>"
                f"<axis xyz='{' '.join(map(str, axis))}'/><limit lower='{lo}' upper='{hi}'/>"
                f"</joint><joint name='f{i}' type='fixed'><parent link='abstract_{i}'/>"
                f"<child link='l_{i}'/><origin xyz='{n}'/></joint>")
    joints = ("<joint name='w' type='fixed'><parent link='l_world'/><child link='l_0'/>"
              "<origin xyz='0 0 0'/></joint>"
              + mov("drawer", "prismatic", "l_0", 1, (0.55, 0, 0.3), (1, 0, 0), 0, 0.4)
              + mov("knob", "revolute", "l_1", 2, (0.62, 0, 0.3), (1, 0, 0), 0, 1.5)
              + mov("door", "revolute", "l_0", 3, (0.55, 0.4, 0.75), (0, 0, 1), 0, 1.5))
    (d / f"{OID}.urdf").write_text(f"<robot name='n'>{links}{joints}</robot>")
    (d / f"{OID}.json").write_text(json.dumps(
        {"object_name": "nest", "category": "cabinet", "dimension": "100*100*100",
         "parts": [{"label": i, "name": n, "material": "wood", "density": "0.6 g/cm^3"}
                   for i, n in enumerate(names)]}))
    return root


def _build(tmp_path, **kw) -> Path:
    src = _nested_object(tmp_path / "src")
    c = build.Converter(OID, tmp_path / "out", src_root=src,
                    repairs=arms.Repairs(), **kw)
    c.run()
    return c.out / "model.xml"


def _geom_world(m, d, part: int) -> np.ndarray:
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"p{part}")
    return d.geom_xpos[g].copy()


def test_a_nested_leaf_rides_its_parent_and_keeps_its_rest_pose(tmp_path):
    xml = _build(tmp_path, multi_joint=True)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)}
    assert len(names) == 3, names
    mujoco.mj_forward(m, d)
    knob0 = _geom_world(m, d, 2)

    # the welded build places every part where the source does; the nested one must too
    # (pairwise distances: the two builds are framed and rest-posed separately)
    flat = _build(tmp_path / "flat", multi_joint=False)
    mf = mujoco.MjModel.from_xml_path(str(flat))
    df = mujoco.MjData(mf)
    mujoco.mj_forward(mf, df)
    dist = lambda mm, dd: np.array([[np.linalg.norm(_geom_world(mm, dd, a) - _geom_world(mm, dd, b))  # noqa: E731
                                     for b in range(4)] for a in range(4)])
    assert np.allclose(dist(m, d), dist(mf, df), atol=1e-6), "nesting moved a part"

    # slide the drawer: the knob must come with it
    drawer = next(j for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE))
    d.qpos[m.jnt_qposadr[drawer]] = 0.3
    mujoco.mj_forward(m, d)
    moved = _geom_world(m, d, 2) - knob0
    assert np.linalg.norm(moved) == pytest.approx(0.3, abs=1e-6), (
        f"the knob did not ride the drawer (moved {moved}); nested leaves are flattened")


def test_locking_keeps_the_driven_joint_and_counts_the_rest():
    t = ('<mujoco><worldbody><body name="a">\n  <joint name="j_target" type="hinge"/>\n'
         '  <body name="b">\n    <joint name="j_1"\n       type="slide" range="0 1"/>\n'
         '    <body name="c"><joint name="j_12"/></body></body></body></worldbody></mujoco>')
    out, locked = MJ.lock_joints_xml(t, "j_1")
    assert sorted(locked) == ["j_12", "j_target"] and 'name="j_1"' in out
    assert "j_target" not in out and "j_12" not in out


def test_signature_sees_a_flattened_tree(tmp_path):
    """Same geoms, same qpos0 poses, different kinematic tree: must differ."""
    nested = MJ.signature(_build(tmp_path / "a", multi_joint=True))
    xml = _build(tmp_path / "b", multi_joint=True)
    # flatten: move the knob's leaf body out of the drawer, to the carcass, same pose
    import xml.etree.ElementTree as ET
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    root = ET.parse(xml).getroot()
    parent = {c: p for p in root.iter() for c in p}
    knob = next(b for b in root.iter("body") if b.get("name") == "leaf_abstract_2")
    pos = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "leaf_abstract_2")]
    base = next(b for b in root.iter("body") if b.get("name") == "base")
    bpos = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")]
    parent[knob].remove(knob)
    base.append(knob)
    knob.set("pos", " ".join(f"{x:.9g}" for x in pos - bpos))
    xml.write_text(ET.tostring(root, encoding="unicode"))
    flat = MJ.signature(xml)
    assert nested["geoms"] == flat["geoms"], "the flattening changed qpos0 geometry"
    assert MJ.differences(nested, flat), "signature cannot tell a flattened tree"


def test_a_leaf_with_target_only_colliders_still_matches_by_its_visuals(tmp_path):
    import xml.etree.ElementTree as ET
    xml = _build(tmp_path / "a", multi_joint=True)
    ship = MJ.signature(xml)
    root = ET.parse(xml).getroot()
    m = mujoco.MjModel.from_xml_path(str(xml))
    door = next(b for b in root.iter("body") if b.get("name") == "leaf_abstract_3")
    col = [g for g in door.iter("geom") if g.get("name") and int(m.geom_contype[
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g.get("name"))])]
    assert col, "the door leaf has no collider geom to carve"
    # "carve" it: another collider mesh in its place, so its hash differs
    other = next(g.get("mesh") for g in root.iter("geom")
                 if g.get("mesh") and g.get("mesh") != col[0].get("mesh"))
    col[0].set("mesh", other)
    xml.write_text(ET.tostring(root, encoding="unicode"))
    var = MJ.signature(xml)
    door_s = ship["jkey_of_body"]["leaf_abstract_3"]
    door_v = var["jkey_of_body"]["leaf_abstract_3"]
    assert door_v != door_s and door_v not in ship["joints"]
    vv = next(v for v, k in var["jkey_of_vkey"].items() if k == door_v)
    assert ship["jkey_of_vkey"][vv] == door_s
    # ...and a carve alone is not a difference (visuals, frames, ranges and mass all match)
    assert MJ.differences(ship, var) == []
    # while a changed range still is
    jn = next(j for j in root.iter("joint") if j.get("range"))
    lo, hi = (float(x) for x in jn.get("range").split())
    jn.set("range", f"{lo} {hi * 0.5}")
    xml.write_text(ET.tostring(root, encoding="unicode"))
    assert MJ.differences(ship, MJ.signature(xml))


def test_build_gives_every_leaf_its_own_variant_and_exclude(tmp_path):
    src = _nested_object(tmp_path / "src")
    # S0 = visual-as-collider, no CoACD: fast and deterministic
    b = RMJ.build(OID, "S0", src, tmp_path / "mj", cfor=build.converter_for)
    assert b["consistent"], [j.get("problems") for j in b["joints"]]
    assert b["n_joints_shipped"] == 3
    assert sorted(j["joint"] for j in b["joints"]) == sorted(
        ["j_target", "j_1", "j_2"])
    for j in b["joints"]:
        v = MJ.write_view(Path(b["ship_dir"]), j, tmp_path / f"view_{j['articulation']}")
        m = mujoco.MjModel.from_xml_path(str(tmp_path / f"view_{j['articulation']}" / "model.xml"))
        assert m.njnt == 1 and len(v["locked"]) == 2, f"view of {j['source_name']}"
    assert not list((tmp_path / "mj").glob("v*")), "variant dirs are scratch"
    info = json.loads((Path(b["ship_dir"]) / "convert_info.json").read_text())
    assert info["multi_joint_build"]["n_joints_shipped"] == 3


def test_a_nested_leaf_does_not_take_the_targets_handle(tmp_path):
    """The target's handle parts are its SUBTREE, which includes a leaf nested in it: a
    knob named like a handle must not become a second `handle_bar` beside the drawer's
    own, which stops the model compiling."""
    src = _nested_object(tmp_path / "src", names=("body", "drawer handle", "knob", "door"))
    c = build.Converter(OID, tmp_path / "out", src_root=src,
                    repairs=arms.Repairs(), multi_joint=True)
    info = c.run()
    m = mujoco.MjModel.from_xml_path(str(c.out / "model.xml"))
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, info["target_body"])
    on_target = {tb, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, info["target_body"] + "_m")}
    handles = [g for g in range(m.ngeom)
               if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("handle_")]
    assert handles, "the drawer's own handle lost its name"
    assert all(int(m.geom_bodyid[g]) in on_target for g in handles), \
        "a handle-named geom sits on a leaf other than the target"
