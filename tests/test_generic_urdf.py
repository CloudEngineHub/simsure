"""The generic URDF front end: any standard URDF -> the source layout the ladder reads."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simsure.sources.generic_urdf.to_source import RAW_FROM_ZUP, to_source
from simsure.sources.generic_urdf.urdf_tree import UnsupportedURDF, rpy_matrix
from simsure.refine.convert.build import Converter
from simsure.refine.convert.urdf import Link, parse_urdf

_BOX = "".join(f"v {x} {y} {z}\n" for x in (0, 0.2) for y in (0, 0.1) for z in (0, 0.3)) + \
       "f 1 2 3\nf 2 4 3\nf 5 6 7\nf 6 8 7\nf 1 2 5\nf 2 6 5\n"


def _verts(p: Path) -> np.ndarray:
    return np.array([l.split()[1:4] for l in p.read_text().splitlines()
                     if l.startswith("v ")], float)


def _write(d: Path, body: str) -> Path:
    (d / "m").mkdir(parents=True, exist_ok=True)
    for n in ("a", "b", "c"):
        (d / "m" / f"{n}.obj").write_text(_BOX)
    (d / "model.urdf").write_text(f'<robot name="t">{body}</robot>')
    return d / "model.urdf"


def _vis(mesh, xyz="0 0 0", rpy="0 0 0"):
    return (f'<visual><origin xyz="{xyz}" rpy="{rpy}"/><geometry>'
            f'<mesh filename="m/{mesh}.obj"/></geometry></visual>')


class _Arts:
    """Just enough of Converter to ask what it would articulate."""
    articulations = Converter.articulations
    _fixed_child = Converter._fixed_child

    def __init__(self, urdf: Path):
        self.links, self.joints = parse_urdf(urdf)
        self.notes = []


# a standard, link-frame URDF: rotated link, offset visual, rotated joint
STANDARD = (
    '<link name="base">' + _vis("a") + '</link>'
    '<link name="door">' + _vis("b", "0.01 0.02 0.03", "0 0 0.3") + '</link>'
    '<joint name="hinge" type="revolute"><parent link="base"/><child link="door"/>'
    '<origin xyz="0.2 0.05 0.1" rpy="0.1 0.2 0.3"/><axis xyz="0 0 1"/>'
    '<limit lower="0" upper="1.5"/></joint>')


def test_a_standard_urdf_becomes_one_articulation_the_converter_can_drive(tmp_path):
    rep = to_source(_write(tmp_path / "in", STANDARD), tmp_path / "src", "o")
    s = _Arts(tmp_path / "src" / "o" / "o.urdf")
    arts = s.articulations()
    assert len(arts) == 1 and s.dropped_dofs == []
    assert rep["movable_joints"][0]["name"] == "hinge"


def test_meshes_and_the_pivot_land_where_forward_kinematics_puts_them(tmp_path):
    to_source(_write(tmp_path / "in", STANDARD), tmp_path / "src", "o")
    T_joint = np.eye(4)
    T_joint[:3, :3], T_joint[:3, 3] = rpy_matrix([0.1, 0.2, 0.3]), [0.2, 0.05, 0.1]
    T_vis = np.eye(4)
    T_vis[:3, :3], T_vis[:3, 3] = rpy_matrix([0, 0, 0.3]), [0.01, 0.02, 0.03]
    box = _verts(tmp_path / "in" / "m" / "b.obj")
    want = (T_joint @ T_vis @ np.c_[box, np.ones(len(box))].T).T[:, :3] @ RAW_FROM_ZUP.T
    got = _verts(tmp_path / "src" / "o" / "partobj" / "1" / "1.obj")
    assert np.allclose(got, want, atol=1e-7)
    # the converter composes joint xyz down the chain: abstract link = pivot
    _, joints = parse_urdf(tmp_path / "src" / "o" / "o.urdf")
    hinge = next(j for j in joints if j.name == "hinge")
    assert np.allclose(hinge.origin, RAW_FROM_ZUP @ [0.2, 0.05, 0.1], atol=1e-8)
    assert np.allclose(hinge.axis, RAW_FROM_ZUP @ rpy_matrix([0.1, 0.2, 0.3])[:, 2], atol=1e-8)
    back = next(j for j in joints if j.parent == hinge.child)
    assert back.type == "fixed" and np.allclose(back.origin, -hinge.origin)


def test_the_physxverse_layout_is_a_special_case_of_the_same_reading(tmp_path):
    """Global-frame meshes, `abstract -fixed(-pivot)-> mesh`: already valid URDF. Told its
    frame is +Y up, the front end reproduces it exactly."""
    body = ('<link name="l_world"/><link name="l_0">' + _vis("a") + '</link>'
            '<link name="abstract_0_1"/><link name="l_1">' + _vis("b") + '</link>'
            '<joint name="w" type="fixed"><parent link="l_world"/><child link="l_0"/></joint>'
            '<joint name="h" type="revolute"><parent link="l_0"/><child link="abstract_0_1"/>'
            '<origin xyz="0.2 0.1 0"/><axis xyz="0 1 0"/><limit lower="0" upper="1"/></joint>'
            '<joint name="f" type="fixed"><parent link="abstract_0_1"/><child link="l_1"/>'
            '<origin xyz="-0.2 -0.1 0"/></joint>')
    T = np.eye(4)
    T[:3, :3] = RAW_FROM_ZUP.T                 # +Y-up input -> +Z-up object frame
    to_source(_write(tmp_path / "in", body), tmp_path / "src", "o",
              {"T_to_object": T.tolist()})
    assert np.allclose(_verts(tmp_path / "src" / "o" / "partobj" / "1" / "1.obj"),
                       _verts(tmp_path / "in" / "m" / "b.obj"), atol=1e-9)
    _, joints = parse_urdf(tmp_path / "src" / "o" / "o.urdf")
    h = next(j for j in joints if j.name == "h")
    assert np.allclose(h.origin, [0.2, 0.1, 0]) and np.allclose(h.axis, [0, 1, 0])


def test_a_two_dof_chain_through_a_meshless_link_stays_a_chain(tmp_path):
    body = ('<link name="base">' + _vis("a") + '</link><link name="mid"/>'
            '<link name="lid">' + _vis("b") + '</link>'
            '<joint name="slide" type="prismatic"><parent link="base"/><child link="mid"/>'
            '<origin xyz="0 0 0.3"/><axis xyz="0 0 1"/><limit lower="0" upper="0.1"/></joint>'
            '<joint name="turn" type="revolute"><parent link="mid"/><child link="lid"/>'
            '<origin xyz="0.1 0 0"/><axis xyz="1 0 0"/><limit lower="0" upper="1"/></joint>')
    to_source(_write(tmp_path / "in", body), tmp_path / "src", "o")
    arts = _Arts(tmp_path / "src" / "o" / "o.urdf").articulations()
    assert len(arts) == 1 and arts[0].n_dof == 2


def test_links_welded_by_fixed_joints_hang_off_one_representative(tmp_path):
    body = ('<link name="base">' + _vis("a") + '</link><link name="leg">' + _vis("c") + '</link>'
            '<joint name="weld" type="fixed"><parent link="base"/><child link="leg"/>'
            '<origin xyz="0.5 0 0"/></joint>')
    rep = to_source(_write(tmp_path / "in", body), tmp_path / "src", "o")
    assert rep["units"] == 1 and rep["mesh_links"] == 2
    got = _verts(tmp_path / "src" / "o" / "partobj" / "1" / "1.obj")
    assert np.allclose(got, (_verts(tmp_path / "in" / "m" / "c.obj") + [0.5, 0, 0]) @ RAW_FROM_ZUP.T)


def test_the_declared_size_makes_the_converters_scale_exactly_one(tmp_path):
    to_source(_write(tmp_path / "in", STANDARD), tmp_path / "src", "o")
    info = json.loads((tmp_path / "src" / "o" / "o.json").read_text())
    V = np.vstack([_verts(f) for f in (tmp_path / "src" / "o" / "partobj").glob("*/*.obj")])
    H = float(info["dimension"].split("*")[2]) / 100.0
    assert abs(H / (V[:, 1].max() - V[:, 1].min()) - 1.0) < 1e-5


def test_sidecar_semantics_reach_the_converter(tmp_path):
    to_source(_write(tmp_path / "in", STANDARD), tmp_path / "src", "o",
              {"object_name": "cabinet", "dimension": "60*40*90",
               "links": {"door": {"name": "door", "material": "wood", "density_kg_m3": 600}}})
    info = json.loads((tmp_path / "src" / "o" / "o.json").read_text())
    assert info["object_name"] == "cabinet" and info["dimension"] == "60*40*90"
    door = next(p for p in info["parts"] if p["name"] == "door")
    assert door["material"] == "wood" and door["density"] == "0.6 g/cm^3"


def test_each_visual_is_its_own_part_so_materials_survive(tmp_path):
    """Our export puts a whole rigid vase (ceramic body + silk petals) in one link; one
    part per LINK gave it one density and 0.67 kg against the corpus's 1.28 kg."""
    body = ('<link name="base"><visual name="p0_vis"><geometry><mesh filename="m/a.obj"/>'
            '</geometry></visual><visual name="p1_vis"><geometry><mesh filename="m/b.obj"/>'
            '</geometry></visual></link>')
    rep = to_source(_write(tmp_path / "in", body), tmp_path / "src", "o",
                    {"links": {"base": {"material": "plastic"}},
                     "visuals": {"p1_vis": {"name": "Vase", "material": "Ceramic",
                                            "density": "2.4 g/cm^3", "priority_rank": 1}}})
    info = json.loads((tmp_path / "src" / "o" / "o.json").read_text())
    assert rep["parts"] == 2 and rep["units"] == 1
    p0, p1 = info["parts"]
    assert p0["material"] == "plastic" and p0["name"] == "p0_vis"
    assert p1 == {"label": 1, "name": "Vase", "material": "Ceramic",
                  "density": "2.4 g/cm^3", "priority_rank": 1}


@pytest.mark.parametrize("body,match", [
    ('<link name="a">' + _vis("a") + '</link><link name="b">' + _vis("b") + '</link>'
     '<link name="c"/>'
     '<joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint>'
     '<joint name="j2" type="fixed"><parent link="c"/><child link="b"/></joint>', "two parents"),
    ('<link name="a">' + _vis("a") + '</link><link name="b">' + _vis("b") + '</link>'
     '<joint name="f" type="planar"><parent link="a"/><child link="b"/></joint>', "planar"),
    ('<link name="a"><visual><geometry><mesh filename="m/nope.obj"/></geometry></visual></link>',
     "not found"),
    ('<link name="a"/><link name="b">' + _vis("b") + '</link>'
     '<joint name="h" type="revolute"><parent link="a"/><child link="b"/>'
     '<axis xyz="0 0 1"/></joint>', "root unit"),
])
def test_what_cannot_be_gated_faithfully_is_refused(tmp_path, body, match):
    with pytest.raises(UnsupportedURDF, match=match):
        to_source(_write(tmp_path / "in", body), tmp_path / "src", "o")


def test_gate_one_writes_the_a5_block_like_the_corpus_runners(tmp_path, monkeypatch):
    """Without `A5_isolation` the export reads A5 `not_measured` and fails every
    multi-joint generated object."""
    from simsure.sources.generic_urdf import gate
    from simsure.refine import multijoint
    from simsure.verify.mujoco import static_tier as corpus, dynamic
    (tmp_path / "w" / "x").mkdir(parents=True)
    (tmp_path / "w" / "x" / "convert_info.json").write_text(json.dumps(
        {"target_joint": "j", "n_articulations": 2, "category": "cabinet"}))
    monkeypatch.setattr(corpus, "_record_arm", lambda *a: {"outcome": "ok", "name": "x"})
    monkeypatch.setattr(dynamic, "run_asset", lambda *a, **k: {})
    monkeypatch.setattr(dynamic, "profile_record", lambda *a: None)
    seen = {}

    def fake_sweep(oid, arm, work, src_root, **k):
        seen.update(k)
        return {"A5": {"passed": True, "worst_ratio": 0.1}}
    monkeypatch.setattr(multijoint, "run_perjoint", fake_sweep)
    rec = gate.gate_one("o", "release_v6", tmp_path / "src", tmp_path / "w", True)
    d = rec["dynamic"]
    assert d["n_articulations"] == 2
    assert d["A5_isolation"] == {"passed": True, "worst_ratio": 0.1}
    assert seen["keep_dst"] == tmp_path / "w" / "kept"     # never the corpus keep root


#: a door with a knob fixed to it, and a drawer: the drawer is welded in the one-target
#: build, and the knob is the door's handle (geom `handle_bar`, not `p2`). The fixed
#: joint's name is not ASCII.
TWO_JOINTS = (
    '<link name="carcass">' + _vis("a") + '</link>'
    '<link name="door">' + _vis("b", "0 0.3 0") + '</link>'
    '<link name="knob">' + _vis("c", "0 0.6 0") + '</link>'
    '<link name="drawer">' + _vis("c", "0.5 0 0") + '</link>'
    '<joint name="door_hinge" type="revolute"><parent link="carcass"/><child link="door"/>'
    '<origin xyz="0 0.3 0"/><axis xyz="0 0 1"/><limit lower="0" upper="1.5"/></joint>'
    '<joint name="knöb/fix" type="fixed"><parent link="door"/><child link="knob"/></joint>'
    '<joint name="drawer_slide" type="prismatic"><parent link="carcass"/>'
    '<child link="drawer"/><origin xyz="0.5 0 0"/><axis xyz="1 0 0"/>'
    '<limit lower="0" upper="0.1"/></joint>')


def test_the_name_map_says_what_each_urdf_name_became(tmp_path):
    from simsure.sources import base
    from simsure.sources.generic_urdf import names
    rep = to_source(_write(tmp_path / "in", TWO_JOINTS), tmp_path / "src", "o")
    with base.activated("generic_urdf"):
        info = base.spec("generic_urdf").converter_for("o", "S0", tmp_path / "w",
                                                       tmp_path / "src").run()
    md = tmp_path / "w" / info["name"]
    m = names.write(md, rep)
    # a moving link lists the body with its joint and the body with its geoms; the
    # fixed joint is listed (no model joint), its child's parts in the parent's bodies
    door = ["leaf_abstract_1", "leaf_abstract_1_m"]
    assert m == {"links": {"carcass": ["base"], "door": door, "knob": door,
                           "drawer": ["base"]},
                 "joints": {"door_hinge": "j_target", "drawer_slide": None, "knöb/fix": None},
                 "fixed_joints": ["knöb/fix"]}
    text = (md / names.FILE).read_text(encoding="utf-8")
    assert json.loads(text) == m and '"knöb/fix"' in text and "\\u" not in text


def test_refine_urdf_writes_and_prints_the_name_map(tmp_path, monkeypatch, capsys):
    from simsure import cli
    from simsure.runner import release_run
    md = tmp_path / "out" / "model"

    def fake(source, oid, out, **kw):
        from simsure.core import progress
        progress.step("release_v6: build")
        md.mkdir(parents=True)
        (md / "model.xml").write_text(
            '<mujoco><worldbody><body name="base"><geom name="p0_vis" size=".1"/>'
            '<body name="leaf_abstract_1"><joint name="j_target"/>'
            '<body name="leaf_abstract_1_m"><geom name="p1_c0" size=".1"/>'
            '</body></body></body></worldbody></mujoco>')
        rec = {"steps": ["release_v6"], "model_dir": str(md),
               "verdict": {"accepted": True, "ship_tier": "verified_articulated"}}
        (out / "release.json").write_text(json.dumps(rec))
        return rec
    monkeypatch.setattr(cli, "EXTRA_MODULES", {k: ("json",) for k in cli.EXTRA_MODULES})
    monkeypatch.setattr(release_run, "release", fake)
    body = STANDARD.replace('"base"', '"carcass"')
    assert cli.main(["refine-urdf", str(_write(tmp_path / "in", body)),
                     "--out", str(tmp_path / "out")]) == 0
    want = {"links": {"carcass": ["base"], "door": ["leaf_abstract_1", "leaf_abstract_1_m"]},
            "joints": {"hinge": "j_target"}, "fixed_joints": []}
    assert json.loads((md / "name_map.json").read_text()) == want
    assert json.loads((tmp_path / "out" / "release.json").read_text())["name_map"] == want
    got = capsys.readouterr()
    assert f"names: {md / 'name_map.json'}" in got.out
    assert got.err.startswith("[model 0:00] release_v6: build")     # labelled by the URDF
