"""The PhysX-Mobility front end: the release switch, and the restaging it selects."""
from __future__ import annotations

import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh

from simsure.sources import base as sources
from simsure.sources.physxmobility import fetch as pmf
from simsure.sources.physxverse import fetch as pxf
from simsure.refine.convert.urdf import parse_urdf_text
from simsure.core.arms import Repairs
from simsure.refine.convert.build import BuildLog


# --------------------------------------------------------------------------- #
# a two-part, four-OBJ object with a hinge, written into a real zip
# --------------------------------------------------------------------------- #
def _obj(box: trimesh.Trimesh) -> bytes:
    return trimesh.exchange.obj.export_obj(box, include_texture=False).encode()


URDF = """<?xml version='1.0' encoding='utf-8'?>
<robot name="scene">
  <link name="l_world"/>
  <link name="l_1">
    <inertial><mass value="1.0"/></inertial>
    <visual><geometry><mesh filename="./../partseg/77/objs/original-1.obj"/></geometry></visual>
    <visual><geometry><mesh filename="./../partseg/77/objs/original-2.obj"/></geometry></visual>
  </link>
  <link name="abstract_1_0"><inertial><mass value="1.0"/></inertial></link>
  <link name="l_0">
    <inertial><mass value="1.0"/></inertial>
    <visual><geometry><mesh filename="./../partseg/77/objs/original-3.obj"/></geometry></visual>
  </link>
  <joint name="joint_fixed_world1" type="fixed">
    <parent link="l_world"/><child link="l_1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="joint_revolute_l_1_abstract_1_0" type="revolute">
    <parent link="l_1"/><child link="abstract_1_0"/>
    <origin xyz="0.4 -0.1 0.02" rpy="0 0 0"/>
    <axis xyz="0.0 -1.0 0.0"/>
    <limit lower="-0.0" upper="1.57" effort="2000.0" velocity="2.0"/>
  </joint>
  <joint name="joint_fixed_abstract_1_0" type="fixed">
    <parent link="abstract_1_0"/><child link="l_0"/>
    <origin xyz="-0.4 0.1 -0.02" rpy="0 0 0"/>
  </joint>
</robot>
"""

META = {
    "object_name": "Test Cabinet",
    "category": "Storage Furniture",
    "dimension": "100*40*80",
    "parts": [
        {"label": 0, "name": "Door", "material": "Wood", "density": "0.7 g/cm^3",
         "priority_rank": 1, "obj": ["original-3"]},
        {"label": 1, "name": "Frame", "material": "Wood", "density": "0.7 g/cm^3",
         "priority_rank": 2, "obj": ["original-1", "original-2"]},
    ],
    "group_info": {"0": [1], "1": [[0], "0", [0.0, -1.0, 0.0, 0.4, -0.1, 0.02, 0.0, 1.0], "C"]},
}


@pytest.fixture()
def archive(tmp_path, monkeypatch) -> Path:
    """A synthetic PhysX-Mobility zip with one object, `77`."""
    z = tmp_path / "PhysX-Mobility.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("PhysX_mobility/finaljson/77.json", json.dumps(META))
        zf.writestr("PhysX_mobility/urdf/77.urdf", URDF)
        for i, ext in ((1, 0.2), (2, 0.3), (3, 0.4)):
            box = trimesh.creation.box(extents=(ext, ext, ext))
            zf.writestr(f"PhysX_mobility/partseg/77/objs/original-{i}.obj", _obj(box))
            # their unreferenced convex collider, shipped beside two of the three
            if i != 2:
                zf.writestr(f"PhysX_mobility/partseg/77/objs/original-{i}.obj.convex.stl",
                            box.export(file_type="stl"))
    monkeypatch.setenv("SIMSURE_SOURCES_PHYSXMOBILITY_ARCHIVE", str(z))
    pmf._ZIP = None                      # the per-process handle must not outlive it
    yield z
    pmf._ZIP = None


# --------------------------------------------------------------------------- #
# the release switch
# --------------------------------------------------------------------------- #
def _release(monkeypatch, name: str) -> None:
    """Run the rest of the test with ``name``'s release active, as `sources.activated`
    sets it for a command (restored at teardown)."""
    from simsure import config
    monkeypatch.setitem(config._overrides, "run.source", sources.spec(name).release)


def test_no_release_is_active_outside_a_command():
    from simsure import config
    assert config.load().run.source is None
    with sources.activated("physxmobility"):
        assert config.load().run.source == "physxmobility"


def test_the_physxmobility_dataset_stages_with_its_own_stager(archive, tmp_path):
    """PhysX-Mobility's runner `Dataset` stages through `physxmobility.fetch` (never via
    `physxverse.fetch`) and records its objects as `physxverse`."""
    ds = sources.get("physxmobility")
    assert ds.name == "physxverse"
    root = ds.stage("77", tmp_path / "fallback")
    assert (Path(root) / "77" / "77.json").exists()
    assert ds.is_staged("77") is (pmf.raw_cache_dir() is not None)


def test_the_two_releases_do_not_share_a_stage_store(monkeypatch):
    monkeypatch.delenv("SIMSURE_SOURCES_PHYSXVERSE_CACHE", raising=False)
    monkeypatch.delenv("SIMSURE_SOURCES_PHYSXMOBILITY_CACHE", raising=False)
    a, b = pxf.raw_cache_dir(), pmf.raw_cache_dir()
    assert a is not None and b is not None and a != b


# --------------------------------------------------------------------------- #
# the restage itself
# --------------------------------------------------------------------------- #
def test_parts_merge_into_one_mesh_per_part(archive, tmp_path):
    dest = pmf.fetch_object("77", tmp_path / "out")
    notes = json.loads((dest / "stage_notes.json").read_text())

    assert notes["parts"]["1"]["merged"] == 2, "the two-OBJ part must merge to one mesh"
    assert notes["parts"]["0"]["merged"] == 1
    for label in ("0", "1"):
        obj = dest / "partobj" / label / f"{label}.obj"
        assert obj.exists(), f"part {label} has no merged mesh"
    # the merged frame carries BOTH source boxes, not just the first
    frame = trimesh.load(dest / "partobj" / "1" / "1.obj", force="mesh", process=False)
    assert len(frame.faces) == 24, "a merge that drops a source OBJ is silent otherwise"
    # their finaljson is copied verbatim; the unpacked raw sources are scratch
    assert json.loads((dest / "77.json").read_text()) == META
    assert not (dest / ".src").exists()


def test_staged_layout_is_readable_by_the_shared_urdf_parser(archive, tmp_path):
    """The whole point: `parse_urdf_text` must find one mesh and its part id."""
    dest = pmf.fetch_object("77", tmp_path / "out")
    links, joints = parse_urdf_text((dest / "77.urdf").read_text())

    assert links["l_0"].mesh_part == 0
    assert links["l_1"].mesh_part == 1
    assert links["abstract_1_0"].mesh_part is None, "the chain link carries no mesh"
    # every link that had visuals now has exactly one
    root = ET.fromstring((dest / "77.urdf").read_text())
    for el in root.findall("link"):
        assert len(el.findall("visual")) <= 1


def test_kinematics_pass_through_untouched(archive, tmp_path):
    """Their annotation is the thing under test; the rewrite may not perturb it."""
    dest = pmf.fetch_object("77", tmp_path / "out")
    _, before = parse_urdf_text(URDF)
    _, after = parse_urdf_text((dest / "77.urdf").read_text())

    assert [j.name for j in before] == [j.name for j in after]
    for b, a in zip(before, after):
        assert (b.type, b.parent, b.child, b.lower, b.upper) == \
               (a.type, a.parent, a.child, a.lower, a.upper)
        assert np.allclose(b.origin, a.origin)
        assert (b.axis is None) == (a.axis is None)
        if b.axis is not None:
            assert np.allclose(b.axis, a.axis)


def test_shipped_convex_colliders_are_staged_but_unreferenced(archive, tmp_path):
    """Their `.obj.convex.stl` is the third arm's input; nothing may cite it yet."""
    dest = pmf.fetch_object("77", tmp_path / "out")
    assert (dest / "partobj" / "0" / "convex" / "original-3.stl").exists()
    assert (dest / "partobj" / "1" / "convex" / "original-1.stl").exists()
    # original-2 ships none, and a partial part must not claim full coverage
    assert not (dest / "partobj" / "1" / "convex" / "original-2.stl").exists()
    notes = json.loads((dest / "stage_notes.json").read_text())
    assert notes["parts"]["1"]["convex"] == 1 and notes["parts"]["1"]["source_objs"] == 2

    urdf = (dest / "77.urdf").read_text()
    assert ".stl" not in urdf, "staging them is not wiring them up"


def test_a_link_spanning_two_parts_is_loud(archive, tmp_path):
    """Never seen in the source data, so if it ever happens it must raise."""
    with pytest.raises(ValueError, match="spans part labels"):
        pmf.rewrite_urdf(URDF, "77", {"original-1": 1, "original-2": 0,
                                      "original-3": 0})


def test_an_object_with_no_geometry_fails_at_the_stage(tmp_path, monkeypatch):
    """A half-staged object must not reach the converter as a FileNotFoundError there."""
    z = tmp_path / "empty.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("PhysX_mobility/finaljson/77.json", json.dumps(META))
        zf.writestr("PhysX_mobility/urdf/77.urdf", URDF)
    monkeypatch.setenv("SIMSURE_SOURCES_PHYSXMOBILITY_ARCHIVE", str(z))
    pmf._ZIP = None
    try:
        with pytest.raises(FileNotFoundError, match="merged no geometry"):
            pmf.fetch_object("77", tmp_path / "out")
    finally:
        pmf._ZIP = None


def test_index_lists_only_objects_with_both_files(archive):
    meta, urdf = pmf.load_index()
    assert set(meta) == set(urdf) == {"77"}
    assert meta["77"]["category"] == "Storage Furniture"


def test_asset_name_carries_the_release(monkeypatch):
    """The source's converter names and records the asset as its release, whatever
    `[run] source` says."""
    from simsure.refine.convert import build
    seen = []
    monkeypatch.setattr(build, "converter_for",
                        lambda *a, **kw: seen.append((kw["release"], kw["prefix"])))
    _release(monkeypatch, "physxverse")
    sources.get("physxmobility").converter_for("77", "S0", Path("o"), Path("s"))
    sources.spec("physxverse").converter_for("77", "S0", Path("o"), Path("s"))
    sources.spec("grutopia").converter_for("77", "S0", Path("o"), Path("s"))
    assert seen == [("physxmobility", "pxm"), ("physxverse", "px"), ("physxverse", "px")]


# --------------------------------------------------------------------------- #
# the prior addresses parts by NAME, and PhysX-Mobility repeats names
# --------------------------------------------------------------------------- #
def test_repeated_part_names_are_counted_not_silently_collapsed(archive, tmp_path,
                                                               monkeypatch):
    from simsure.refine.convert.build import Converter

    _release(monkeypatch, "physxmobility")
    dest = pmf.fetch_object("77", tmp_path / "out")

    c = Converter("77", tmp_path / "build", src_root=dest.parent, repairs=Repairs())
    assert c._prior_name_collisions == {}, "this fixture's two parts have distinct names"

    # now give both parts the same name, as their keyboards and remotes do
    meta = json.loads((dest / "77.json").read_text())
    for part in meta["parts"]:
        part["name"] = "Drawer"
    (dest / "77.json").write_text(json.dumps(meta))

    c2 = Converter("77", tmp_path / "build2", src_root=dest.parent, repairs=Repairs())
    assert c2._prior_name_collisions == {"drawer": 2}
    # the single-label lookup is still last-wins...
    assert c2._name_lookup() == {"drawer": "1"}
    # ...but a prior keyed by the repeated name fans its mass out to every matching
    # part (ten identical buttons weigh what one button weighs)
    assert c2._name_labels() == {"drawer": ["0", "1"]}
    assert c2._to_labels({"Drawer": {"mass_kg": 4.0}}) == {
        "0": {"mass_kg": 4.0}, "1": {"mass_kg": 4.0}}
    assert c2._prior_name_fanout == {"Drawer": 2}
    # and a hand-written prior keyed by LABEL still passes through
    assert c._to_labels({"1": {"mass_kg": 2.0}}) == {"1": {"mass_kg": 2.0}}


# --------------------------------------------------------------------------- #
# building an arm
# --------------------------------------------------------------------------- #
#: CoACD alone, and CoACD + thicken: the release pipeline's first two steps.
COACD_ARM = "release_v6-thicken+hollow+joint_range+joint_direction+frictionloss"
THICKEN_ARM = "release_v6-hollow+joint_range+joint_direction+frictionloss"


def _build(oid, arm, archive_dir, out, monkeypatch):
    from simsure.refine.convert import build as CB

    _release(monkeypatch, "physxmobility")
    c = CB.converter_for(oid, arm, out, src_root=archive_dir.parent)
    return c, c.run()


def _flat_quad():
    """A single zero-thickness quad: dropped as degenerate by a vanilla arm."""
    return trimesh.Trimesh(
        vertices=np.array([[0, 0, 0], [0.3, 0, 0], [0.3, 0.3, 0], [0, 0.3, 0]], float),
        faces=np.array([[0, 1, 2], [0, 2, 3]]), process=False)


def _needle():
    """Sub-mm in two axes: a one-axis slab alone stays planar and unloadable."""
    rng = np.random.default_rng(1)
    return trimesh.Trimesh(vertices=rng.random((30, 3)) * [0.3, 2e-4, 1e-4],
                           process=False).convex_hull


def test_the_staged_meshes_resolve_although_the_urdf_path_does_not(archive, tmp_path,
                                                                   monkeypatch):
    """The rewritten URDF names `./../partobj/<oid>/<label>/<label>.obj` (PhysXVerse's
    form); the stage writes `partobj/<label>/`. The converter takes only the part id from
    the URDF and opens the staged file, so both parts build with their merged meshes."""
    import mujoco
    dest = pmf.fetch_object("77", tmp_path / "out")
    assert "./../partobj/77/1/1.obj" in (dest / "77.urdf").read_text()
    assert not (dest / "partobj" / "77").exists()
    _, info = _build("77", "S0", dest, tmp_path / "b", monkeypatch)
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "b" / info["name"] / "model.xml"))
    # part 1 (the frame) merges two boxes: its visual has both boxes' 24 faces
    frame = trimesh.load(dest / "partobj" / "1" / "1.obj", force="mesh", process=False)
    assert len(frame.faces) == 24 and m.nmesh >= 2 and m.njnt >= 1


# --------------------------------------------------------------------------- #
# the empty leaf is a NAMED defect, not a MuJoCo string
# --------------------------------------------------------------------------- #
def test_an_empty_leaf_raises_a_named_defect(archive, tmp_path, monkeypatch):
    """A 0.26 mm button dropped as degenerate can be the leaf's ONLY geometry."""
    from simsure.refine.convert import build as CB, roles

    dest = pmf.fetch_object("77", tmp_path / "out")
    _flat_quad().export(dest / "partobj" / "0" / "0.obj")     # the door (moving leaf)

    _release(monkeypatch, "physxmobility")
    # a vanilla arm: no `thicken`, so the part is dropped rather than extruded
    c = CB.converter_for("77", "S0", tmp_path / "b", src_root=dest.parent)
    with pytest.raises(roles.LeafGeometryDropped, match="no geometry"):
        c.run()


@pytest.mark.parametrize("leaf", [_flat_quad, _needle])
def test_the_thicken_rung_recovers_an_empty_leaf(archive, tmp_path, monkeypatch, leaf):
    """On PhysX-Mobility the `thicken` rung is a LOAD rung, not a mass rung: it decides
    whether button-heavy objects exist at all. A flat leaf and a sub-mm needle (which a
    one-axis slab left planar, `LeafGeometryDropped`) must both build."""
    pytest.importorskip("coacd")
    dest = pmf.fetch_object("77", tmp_path / "out")
    leaf().export(dest / "partobj" / "0" / "0.obj")
    _, info = _build("77", THICKEN_ARM, dest, tmp_path / "b", monkeypatch)  # must NOT raise
    assert any("slab" in str(d.get("repair", "")) for d in info["degenerate_parts"])


def test_thicken_opens_every_sub_mm_axis():
    """A needle (sub-mm in two axes) and a speck (in three) become loadable hulls; a
    part thin in one axis gets exactly the one-axis slab, so nothing else moves.
    A one-axis slab alone left needle leaves planar and unloadable."""
    from simsure.refine import meshprep as mp

    rng = np.random.default_rng(0)
    for ext in ([0.05, 2e-4, 1e-4], [3e-4, 2e-4, 1e-4]):
        m = trimesh.PointCloud(rng.random((40, 3)) * ext).convex_hull
        assert mp.degenerate(m) is not None
        out = mp.thicken(m)
        assert out is not None and mp.degenerate(out) is None
        assert out.extents.min() >= mp.MIN_THICKNESS

    slab = trimesh.PointCloud(rng.random((40, 3)) * [0.3, 0.2, 1e-4]).convex_hull
    v = np.asarray(slab.vertices, float)
    old = trimesh.Trimesh(vertices=np.vstack([v + [0, 0, 3e-3], v - [0, 0, 3e-3]]),
                          process=False).convex_hull
    assert np.allclose(np.sort(mp.thicken(slab).vertices, axis=0),
                       np.sort(old.vertices, axis=0))


def test_a_coacd_crash_falls_back_to_gsd(archive, tmp_path, monkeypatch):
    """CoACD segfaulting (exit -11, deterministic on 43 PhysX-Mobility objects) is
    handled like a timeout: GSD hulls, recorded with `crash_exit`."""
    pytest.importorskip("coacd")
    from simsure.refine import meshprep as mp

    def boom(verts, faces, kw, budget_s):
        raise mp.CoacdCrash(-11, len(verts), len(faces))
    monkeypatch.setattr(mp, "_run_coacd", boom)
    monkeypatch.setenv("SIMSURE_CACHE_HULLS", "off")
    mp.clear_cache()
    dest = pmf.fetch_object("77", tmp_path / "out")
    _, info = _build("77", COACD_ARM, dest, tmp_path / "b", monkeypatch)
    crashes = [t for t in info["coacd_timeouts"] if t.get("crash_exit") == -11]
    assert crashes and all(t["fallback"] == "gsd" and t["gsd_hulls"] > 0
                           for t in crashes)


def test_only_a_signal_is_a_coacd_crash(monkeypatch):
    """A segfault is `CoacdCrash`; a Python error in the child stays a loud
    RuntimeError, so a broken env never silently becomes GSD everywhere."""
    import subprocess

    from simsure.refine import meshprep as mp

    for code, exc in ((-11, mp.CoacdCrash), (1, RuntimeError)):
        monkeypatch.setattr(subprocess, "run", lambda *a, _c=code, **k:
                            subprocess.CompletedProcess(a, _c, b"", b"x"))
        with pytest.raises(exc) as e:
            mp._run_coacd(np.zeros((4, 3)), np.zeros((1, 3), int), {}, 5.0)
        assert isinstance(e.value, mp.CoacdCrash) == (code < 0)


def test_a_massless_moving_body_gets_the_floor_inertial(tmp_path):
    """Every collider hull dropped leaves only a density-0 visual, and MuJoCo refused
    the model (mjMINVAL, 5 PhysX-Mobility objects). The floor compiles; a body with a
    massed geom gets nothing."""
    import mujoco

    from simsure.refine import mass_model
    from simsure.refine.convert import build as CB

    assert mass_model.MIN_INERTIA_KGM2 > mujoco.mjMINVAL
    c = CB.Converter.__new__(CB.Converter)
    c.log = BuildLog()
    c.notes = []
    vis = '<geom type="box" size=".01 .01 .01" contype="0" conaffinity="0" density="0"/>'
    assert c._floor_inertial("g", [vis, '<geom type="box" size=".01 .01 .01"/>']) == ""
    inert = c._floor_inertial("g", [vis])
    assert inert and c.notes
    xml = (f'<mujoco><worldbody><body><joint type="hinge"/>{inert}{vis}'
           f'</body></worldbody></mujoco>')
    mujoco.MjModel.from_xml_string(xml)            # must compile
    with pytest.raises(ValueError, match="mjMINVAL"):
        mujoco.MjModel.from_xml_string(xml.replace(inert, ""))


def test_a_part_with_no_image_keeps_its_flat_kd(tmp_path):
    """A single flat-colour source OBJ (no image, no UVs) gives no atlas -- 3,099 of
    PM's 4,010 atlas-less parts. Its Kd goes to `colour.json` so the converter binds it
    instead of grey. (Several flat OBJs already pack into an atlas via concatenate.)"""
    objs = tmp_path / "objs"
    objs.mkdir()
    (objs / "a.mtl").write_text("newmtl m_a\nKd 0.86 0.08 0.23\n")
    (objs / "a.obj").write_text("mtllib a.mtl\nusemtl m_a\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                "f 1 2 3\n")
    note = pmf._merge_part(objs, ["a"], tmp_path / "out" / "0")
    assert note["textured"] is False
    assert not (tmp_path / "out" / "0" / "atlas.png").exists()
    c = json.loads((tmp_path / "out" / "0" / "colour.json").read_text())
    assert np.allclose(c["rgb"], [0.86, 0.08, 0.23], atol=0.003) and c["source"] == "a.mtl"
