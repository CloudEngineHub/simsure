"""Collider repair: GSD keeps a cavity, the carve clears the leaf and
respects the cover rule, G4 sees a filled cavity, and `exclude` is off the default climb."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

pytest.importorskip("coacd")             # the [refine] extra
pytest.importorskip("manifold3d")

from simsure.refine import colliders  # noqa: E402
from simsure.sim import cavity as sim_cavity  # noqa: E402

_XML = """<mujoco><compiler angle="radian" meshdir="meshes"/>
<option><flag filterparent="disable"/></option>
<asset>{assets}</asset>
<worldbody><body name="base">
{carc}
  <body name="door">
    {joint}
    <geom name="p1_c0" type="mesh" mesh="p1_c0"/>
    <geom name="p1_vis" type="mesh" mesh="p1_vis" contype="0" conaffinity="0" group="2"/>
  </body></body></worldbody></mujoco>
"""


def _open_box(size=(1.0, 0.6, 0.4), t=0.02):
    """Five slabs: a cabinet with its front (+y) open."""
    x, y, z = size
    slabs = [((x, t, z), (0, -y / 2 + t / 2, 0)), ((t, y, z), (-x / 2 + t / 2, 0, 0)),
             ((t, y, z), (x / 2 - t / 2, 0, 0)), ((x, y, t), (0, 0, -z / 2 + t / 2)),
             ((x, y, t), (0, 0, z / 2 - t / 2))]
    return [trimesh.creation.box(e, trimesh.transformations.translation_matrix(c)) for e, c in slabs]


_HINGE = '<joint name="j_target" type="hinge" axis="0 0 -1" pos="0.5 0.3 0" range="0 1.5"/>'
_SLIDE = '<joint name="j_target" type="slide" axis="0 1 0" range="0 0.4"/>'


def _asset(tmp_path, solid_carcass=False, overlap=0.01, joint=_HINGE, leaf=None):
    """A cabinet whose door (front face at y=0.3) is authored `overlap` into it; `leaf`
    replaces the door (a drawer, with `joint=_SLIDE`)."""
    d = tmp_path / "meshes"
    d.mkdir(parents=True)
    carc = [trimesh.creation.box((1.0, 0.6, 0.4))] if solid_carcass else _open_box()
    names = []
    for i, h in enumerate(carc):
        h.export(d / f"p0_c{i}.obj")
        names.append(f"p0_c{i}")
    trimesh.util.concatenate(_open_box()).export(d / "p0_vis.obj")
    door = trimesh.creation.box((1.0, 0.02, 0.4))
    door.apply_translation((0.0, 0.31 - overlap, 0.0))
    door = door if leaf is None else leaf
    door.export(d / "p1_c0.obj")
    door.export(d / "p1_vis.obj")
    assets = "".join(f'<mesh name="{n}" file="{n}.obj"/>' for n in names + ["p0_vis", "p1_c0", "p1_vis"])
    geoms = "\n".join(f'  <geom name="{n}" type="mesh" mesh="{n}"/>' for n in names)
    geoms += '\n  <geom name="p0_vis" type="mesh" mesh="p0_vis" contype="0" conaffinity="0" group="2"/>'
    (tmp_path / "model.xml").write_text(_XML.format(assets=assets, carc=geoms, joint=joint))
    return tmp_path


def _sweep_pen(asset, joint="j_target"):
    J = sim_cavity.Joint(asset, joint)
    return max((p for q in J.grid() for *_, p in J.overlaps(q)), default=0.0)


def test_gsd_keeps_an_open_box_hollow():
    box = trimesh.creation.box((0.4, 0.4, 0.4))
    open_box = trimesh.Trimesh(box.vertices, box.faces[box.face_normals[:, 2] < 0.5])
    hulls = colliders.gsd_hulls(open_box, max_hulls=64)
    assert hulls and not any(h.contains(np.zeros((1, 3)))[0] for h in hulls)


def test_gsd_keeps_a_solid_block_in_few_hulls():
    """A closed block is material inside, so it is not shredded into shells."""
    assert len(colliders.gsd_hulls(trimesh.creation.box((0.4, 0.4, 0.4)))) <= 2


def test_the_carve_clears_the_leaf_and_records_the_pairs(tmp_path):
    a = _asset(tmp_path, overlap=0.002)
    assert _sweep_pen(a) > 0
    # the hinge is buried in the side wall, so the convex clip costs ~8 % of the door
    r = colliders.carve(a, min_cover=0.9)
    assert r["kept"] and r["carved_pairs"] and all(p[0] == "p1_c0" for p in r["carved_pairs"])
    assert 0.9 <= r["leaf_cover"] < 1.0
    assert _sweep_pen(a) == 0.0


def test_splitting_the_leaf_hull_never_loses_cover_and_still_clears(tmp_path):
    """Halving a hull before clipping confines each cut to the pieces that meet the
    carcass: never less cover than one clip, and the leaf still clears."""
    one = colliders.carve(_asset(tmp_path / "one", overlap=0.002), min_cover=0.0,
                          carcass=False, split=False)
    a = _asset(tmp_path / "split", overlap=0.002)
    many = colliders.carve(a, min_cover=0.0, carcass=False, split=True)
    assert many["n_pieces"] > 1 and many["leaf_cover"] >= one["leaf_cover"]
    assert _sweep_pen(a) == 0.0


def test_a_carve_that_would_delete_the_leaf_is_reverted(tmp_path):
    a = _asset(tmp_path, overlap=0.005)
    before = (a / "model.xml").read_text()
    r = colliders.carve(a, min_cover=1.01, carcass=False)   # no carve can satisfy this
    assert not r["kept"] and (a / "model.xml").read_text() == before


def test_a_nested_body_never_loses_every_collider(tmp_path, monkeypatch):
    """Carving a parent leaf must not delete every hull of a nested body (its subtree is
    in `leaf_b`): a body with zero mass stops the model compiling. It keeps its hulls
    uncarved."""
    import mujoco
    a = _asset(tmp_path, overlap=0.002)
    knob = trimesh.creation.box((0.12, 0.04, 0.1))
    knob.apply_translation((0.45, 0.3, 0.0))          # inside the right side wall
    knob.export(a / "meshes" / "p2_c0.obj")
    t = (a / "model.xml").read_text()
    t = t.replace('<mesh name="p1_vis" file="p1_vis.obj"/>',
                  '<mesh name="p1_vis" file="p1_vis.obj"/><mesh name="p2_c0" file="p2_c0.obj"/>')
    t = t.replace('contype="0" conaffinity="0" group="2"/>\n  </body>',
                  'contype="0" conaffinity="0" group="2"/>\n'
                  '    <body name="knob"><geom name="p2_c0" type="mesh" mesh="p2_c0" mass="0.5"/>'
                  '</body>\n  </body>')
    (a / "model.xml").write_text(t)
    real = colliders._clip
    monkeypatch.setattr(colliders, "_clip", lambda J, lg, *k: [] if J.name(lg) == "p2_c0"
                        else real(J, lg, *k))
    r = colliders._carve(a, 0.0005, 0.0)
    assert r.get("spared_bodies") == ["knob"], r
    m = mujoco.MjModel.from_xml_path(str(a / "model.xml"))
    assert m.body("knob").mass[0] > 0.4
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "p2_c0") >= 0


def test_a_hull_carved_away_leaves_its_mass_on_the_body(tmp_path):
    """A fully carved geom must not take its mass with it. The body's surviving geoms
    carry it, pro rata."""
    import mujoco
    a = _asset(tmp_path, overlap=0.002)
    hull = trimesh.creation.box((0.2, 0.02, 0.2))
    hull.apply_translation((0.3, 0.3, 0.0))
    hull.export(a / "meshes" / "p1_c1.obj")
    t = (a / "model.xml").read_text()
    t = t.replace('<geom name="p1_c0" type="mesh" mesh="p1_c0"/>',
                  '<geom name="p1_c0" type="mesh" mesh="p1_c0" mass="3"/>\n'
                  '    <geom name="p1_c1" type="mesh" mesh="p1_c1" mass="1"/>')
    t = t.replace('<mesh name="p1_c0" file="p1_c0.obj"/>',
                  '<mesh name="p1_c0" file="p1_c0.obj"/><mesh name="p1_c1" file="p1_c1.obj"/>')
    (a / "model.xml").write_text(t)
    door = lambda: mujoco.MjModel.from_xml_path(str(a / "model.xml")).body("door").mass[0]  # noqa: E731
    before = door()
    J = sim_cavity.Joint(a)
    gone = next(g for g in range(J.m.ngeom) if J.name(g) == "p1_c1")
    colliders._write_hulls(a, J, {gone: []})
    assert "p1_c1" not in (a / "model.xml").read_text().split("<worldbody>")[1]
    assert abs(door() - before) < 1e-6


def test_a_carved_box_collider_becomes_mesh_hulls(tmp_path):
    """A primitive carved in two (its own points, `Joint.verts`) is written as mesh
    geoms with mesh assets, and the model still compiles."""
    import mujoco
    a = _asset(tmp_path, overlap=0.002)
    t = (a / "model.xml").read_text().replace(
        '<geom name="p1_c0" type="mesh" mesh="p1_c0"/>',
        '<geom name="p1_c0" type="box" size=".5 .01 .2" pos="0 .3 0" mass="2"/>')
    (a / "model.xml").write_text(t)
    J = sim_cavity.Joint(a)
    g = next(g for g in range(J.m.ngeom) if J.name(g) == "p1_c0")
    V = J.verts(g)
    halves = [trimesh.convex.convex_hull(V[V[:, 0] <= 0]), trimesh.convex.convex_hull(V[V[:, 0] >= 0])]
    colliders._write_hulls(a, J, {g: halves})
    m = mujoco.MjModel.from_xml_path(str(a / "model.xml"))
    gs = [k for k in range(m.ngeom) if (m.geom(k).name or "").startswith("p1_c0")]
    assert len(gs) == 2 and all(m.geom_type[k] == mujoco.mjtGeom.mjGEOM_MESH for k in gs)
    import re
    w = (a / "model.xml").read_text().split("<worldbody>")[1]
    assert sum(float(x) for x in re.findall(r'name="p1_c0[^"]*"[^>]*mass="([^"]+)"', w)) == \
        pytest.approx(2.0)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    W = np.vstack([m.mesh_vert[m.mesh_vertadr[m.geom_dataid[k]]:m.mesh_vertadr[m.geom_dataid[k]]
                                + m.mesh_vertnum[m.geom_dataid[k]]]
                   @ d.geom_xmat[k].reshape(3, 3).T + d.geom_xpos[k] for k in gs])
    assert np.allclose(W.min(0), (-.5, .29, -.2), atol=1e-5)
    assert np.allclose(W.max(0), (.5, .31, .2), atol=1e-5)


def test_carcass_gsd_reopens_a_drawer_channel_a_solid_hull_filled(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMSURE_CACHE_HULLS", str(tmp_path / "cache"))
    drawer = trimesh.util.concatenate(_open_box((0.9, 0.3, 0.5)))  # open +y, turned to +z
    drawer.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    drawer.apply_translation((0.0, 0.05, 0.0))
    a = _asset(tmp_path / "a", solid_carcass=True, overlap=0.0, joint=_SLIDE, leaf=drawer)
    assert _sweep_pen(a) > 0.05
    r = colliders.gsd_carcass(a)
    assert [p["part"] for p in r["parts"]] == [0] and r["cavity_lost_before"]
    assert _sweep_pen(a) == 0.0


def test_carcass_gsd_cuts_a_channel_through_a_closed_shell(tmp_path, monkeypatch):
    """A drawer inside a CLOSED shell (a rifle bolt in its receiver): the winding test
    calls the inside material, so plain GSD returns one block. The leaf's sweep is
    never material, so the shell keeps its walls and the drawer's channel opens."""
    monkeypatch.setenv("SIMSURE_CACHE_HULLS", str(tmp_path / "cache"))
    bolt = trimesh.creation.box((0.9, 0.3, 0.3))
    bolt.apply_translation((0.0, -0.05, 0.0))               # travels inside the shell
    a = _asset(tmp_path / "a", solid_carcass=True, overlap=0.0,
               joint=_SLIDE.replace("0 0.4", "0 0.1"), leaf=bolt)
    trimesh.creation.box((1.0, 0.6, 0.4)).export(a / "meshes" / "p0_vis.obj")
    assert _sweep_pen(a) > 0.05
    r = colliders.gsd_carcass(a)
    assert r["parts"] and r["parts"][0]["hulls_after"] > 1
    assert _sweep_pen(a) < 0.01


def test_carcass_gsd_never_adds_collider_volume(tmp_path, monkeypatch):
    """With no sweep to clear (a door outside a closed box), GSD's one block holds more
    than the CoACD slabs it would replace: the slabs stay."""
    monkeypatch.setenv("SIMSURE_CACHE_HULLS", str(tmp_path / "cache"))
    a = _asset(tmp_path / "a", overlap=0.005)
    trimesh.creation.box((1.0, 0.6, 0.4)).export(a / "meshes" / "p0_vis.obj")
    before = (a / "model.xml").read_text()
    r = colliders.gsd_carcass(a)
    assert r["parts"] and all("skipped" in p for p in r["parts"])
    assert (a / "model.xml").read_text() == before


def test_g4_fails_a_cavity_filled_by_a_solid_carcass_hull(tmp_path):
    from simsure.verify.mujoco.static import run as static_run
    hollow = static_run.run(_asset(tmp_path / "h", overlap=0.0), ["G4"])["G4"]
    solid = static_run.run(_asset(tmp_path / "s", solid_carcass=True, overlap=0.0), ["G4"])["G4"]
    assert hollow.passed and hollow.detail["cavity_L"] > 0
    assert not solid.passed and solid.detail["fill"] > sim_cavity.CAVITY_LOST_FRAC


def test_g4_reads_an_s0_build_whose_colliders_are_the_visuals(tmp_path):
    """An S0 visual-as-collider build has no `_vis` geoms."""
    import re
    from simsure.verify.mujoco.static import run as static_run
    for name, one_mesh in (("slabs", False), ("one", True)):
        a = _asset(tmp_path / name, overlap=0.0)
        xml = re.sub(r'\s*<geom name="p\d_vis"[^>]*/>', "", (a / "model.xml").read_text())
        if one_mesh:
            trimesh.util.concatenate(_open_box()).export(a / "meshes" / "p0_c0.obj")
            xml = re.sub(r'\s*<geom name="p0_c[1-9]"[^>]*/>', "", xml)
        (a / "model.xml").write_text(xml)
        J = sim_cavity.Joint(a)
        assert len(J.vis) == len(J.carc_g) + len(J.leaf_g)
        g4 = static_run.run(a, ["G4"])["G4"]
        assert "error" not in (g4.detail or {}), g4.detail
        assert g4.passed is (not one_mesh), (name, g4.detail)


def _shell_lid_on_block(tmp_path):
    """A solid block (no cavity) with a CLOSED hollow shell lid hinged on its top edge:
    the lid's own interior is enclosed in both poses, so opening exposes nothing."""
    d = tmp_path / "meshes"
    d.mkdir(parents=True)
    trimesh.creation.box((0.6, 0.6, 0.4)).export(d / "p0_c0.obj")
    trimesh.creation.box((0.6, 0.6, 0.4)).export(d / "p0_vis.obj")
    outer = trimesh.creation.box((0.6, 0.6, 0.2))
    inner = trimesh.creation.box((0.5, 0.5, 0.1))
    inner.invert()
    lid = trimesh.util.concatenate([outer, inner])
    lid.apply_translation((0.0, 0.0, 0.3))
    lid.export(d / "p1_c0.obj")
    lid.export(d / "p1_vis.obj")
    assets = "".join(f'<mesh name="{n}" file="{n}.obj"/>' for n in ("p0_c0", "p0_vis", "p1_c0", "p1_vis"))
    carc = ('  <geom name="p0_c0" type="mesh" mesh="p0_c0"/>\n'
            '  <geom name="p0_vis" type="mesh" mesh="p0_vis" contype="0" conaffinity="0" group="2"/>')
    joint = '<joint name="j_target" type="hinge" axis="1 0 0" pos="0 -0.3 0.2" range="0 1.8"/>'
    (tmp_path / "model.xml").write_text(_XML.format(assets=assets, carc=carc, joint=joint))
    return tmp_path


def test_g4_drops_the_leafs_own_hollow(tmp_path):
    from simsure.verify.mujoco.static import run as static_run
    g4 = static_run.run(_shell_lid_on_block(tmp_path), ["G4"])["G4"]
    assert g4.passed, g4.detail
    assert g4.detail["leaf_own_L"] > 0 and g4.detail["cavity_vox"] < 50


def test_g4_needs_a_cavity_above_the_size_floor(tmp_path, monkeypatch):
    """A few stray voxels must not fail G4: `lost` needs `T.G4_MIN_CAVITY_VOX`."""
    from simsure.core import thresholds as T
    a = _asset(tmp_path, solid_carcass=True, overlap=0.0)
    r = sim_cavity.cavity(a)
    assert r["lost"] and r["cavity_vox"] >= T.G4_MIN_CAVITY_VOX
    monkeypatch.setattr(T, "G4_MIN_CAVITY_VOX", r["cavity_vox"] + 1)
    r2 = sim_cavity.cavity(a)
    assert not r2["lost"] and r2["fill"] == r["fill"]


def test_gsd_is_computed_once_per_shape(monkeypatch, tmp_path):
    """A timed-out part reaches GSD on every arm and DOF trial; uncached that makes a
    run 3-8x slower per object."""
    monkeypatch.setenv("SIMSURE_CACHE_HULLS", str(tmp_path))    # not the shared store
    calls = []
    real = colliders._decompose
    monkeypatch.setattr(colliders, "_decompose", lambda *a, **k: calls.append(1) or real(*a, **k))
    box = trimesh.creation.box((0.3, 0.2, 0.25))
    a = colliders.gsd_hulls(box)
    box.apply_translation((1.0, 0, 0))
    b = colliders.gsd_hulls(box)
    assert len(calls) == 1 and len(a) == len(b)
    assert np.allclose(np.vstack([h.vertices for h in b]).mean(0)[0], 1.0, atol=0.05)


def test_g4_is_na_when_the_model_has_no_collision_geometry(tmp_path):
    """As shipped (S0) a source may carry no collider at all. G4 must answer n/a there:
    `sim_cavity.cavity` must not crash on the empty point set (every GRUtopia articulated
    object at S0). G3 is what fails the missing colliders."""
    import re
    from simsure.verify.mujoco.static import run as static_run
    a = _asset(tmp_path, overlap=0.0)
    xml = (a / "model.xml").read_text()
    xml = re.sub(r"<geom (?![^>]*contype)", '<geom contype="0" conaffinity="0" ', xml)
    (a / "model.xml").write_text(xml)
    g4 = static_run.run(a, ["G4"])["G4"]
    assert g4.passed and "n/a" in g4.detail


def test_carcass_yield_clears_a_refused_carve_and_leaves_the_leaf_whole(tmp_path, monkeypatch):
    """The leaf carve costs ~10 % of the door (refused at 0.99): the carcass gives way
    instead, the door keeps all its collider and still clears."""
    monkeypatch.setattr(colliders, "CARCASS_YIELD", False)
    a = _asset(tmp_path / "off", overlap=0.005)
    assert not colliders.carve(a, min_cover=0.99, carcass=False)["kept"]
    monkeypatch.setattr(colliders, "CARCASS_YIELD", True)
    a = _asset(tmp_path / "on", overlap=0.005)
    r = colliders.carve(a, min_cover=0.99, carcass=False)
    assert r["kept"] and r["carcass_yield"]["kept"] and r["leaf_cover"] == 1.0
    assert r["carcass_yield"]["carcass_cover"] >= 1.0 - colliders.CARCASS_MAX_LOSS
    assert _sweep_pen(a) == 0.0


def test_a_refused_carcass_yield_leaves_the_asset_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(colliders, "CARCASS_YIELD", True)
    monkeypatch.setattr(colliders, "CARCASS_MAX_LOSS", -1.0)      # no carcass cut passes
    a = _asset(tmp_path, overlap=0.005)
    xml, files = (a / "model.xml").read_text(), sorted((a / "meshes").iterdir())
    r = colliders.carve(a, min_cover=0.99, carcass=False)
    assert not r["kept"] and not r["carcass_yield"]["kept"]
    assert (a / "model.xml").read_text() == xml and sorted((a / "meshes").iterdir()) == files


def test_no_carcass_yield_when_the_door_mesh_runs_through_the_cabinet(tmp_path, monkeypatch):
    """A door hinged to swing INTO the cabinet passes through its walls mesh-to-mesh: the
    carcass must not give way (it would carve a path through a real wall)."""
    monkeypatch.setattr(colliders, "CARCASS_YIELD", True)
    inward = '<joint name="j_target" type="hinge" axis="0 0 1" pos="0.5 0.3 0" range="0 1.5"/>'
    a = _asset(tmp_path, overlap=0.005, joint=inward)
    assert colliders.visual_pierce(sim_cavity.Joint(a)) > colliders.YIELD_MAX_PIERCE
    assert colliders.visual_passthrough(sim_cavity.Joint(a)) > colliders.YIELD_MAX_SINK
    xml = (a / "model.xml").read_text()
    r = colliders.carve(a, min_cover=0.99, carcass=False)
    assert not r["kept"] and not r["carcass_yield"]["kept"]
    assert (a / "model.xml").read_text() == xml
    # the outward door of the yield test does not run through the cabinet
    out = _asset(tmp_path / "out", overlap=0.005)
    assert colliders.visual_pierce(sim_cavity.Joint(out)) <= colliders.YIELD_MAX_PIERCE


def test_a_pin_sliding_into_a_solid_wall_sinks_but_does_not_pierce(tmp_path):
    """A pin whose bore the mesh does not model enters the wall and stays: it sinks into
    the carcass's mesh but goes through no wall, so the yield may carve its bore."""
    pin = trimesh.creation.box((0.05, 0.01, 0.01))
    pin.apply_translation((0.455, 0.0, 0.0))                 # tip at the right wall's inner face
    a = _asset(tmp_path, leaf=pin, joint='<joint name="j_target" type="slide" axis="1 0 0" range="0 0.015"/>')
    J = sim_cavity.Joint(a)
    assert colliders.visual_pierce(J) <= colliders.YIELD_MAX_PIERCE
    assert colliders.visual_passthrough(J) > colliders.YIELD_MAX_SINK


def _two_door_asset(tmp_path, overlap=0.005, meet=0.0):
    """The cabinet with TWO half doors, each authored `overlap` into the front edge and
    hinged on its own side (left `j_target`, right `j_1`): each needs its own carve.
    `meet` > 0.002 makes the doors overlap each other at the middle."""
    d = tmp_path / "meshes"
    d.mkdir(parents=True)
    carc = _open_box()
    for i, h in enumerate(carc):
        h.export(d / f"p0_c{i}.obj")
    trimesh.util.concatenate(carc).export(d / "p0_vis.obj")
    e = meet / 2 - 0.001
    for k, s in ((1, -1), (2, 1)):
        door = trimesh.creation.box((0.5 + e, 0.02, 0.4))
        door.apply_translation((s * (0.5 - e) / 2, 0.31 - overlap, 0.0))
        door.export(d / f"p{k}_c0.obj")
        door.export(d / f"p{k}_vis.obj")
    names = [f"p0_c{i}" for i in range(len(carc))] + ["p0_vis"]
    names += [f"p{k}_{s}" for k in (1, 2) for s in ("c0", "vis")]
    vis = ' contype="0" conaffinity="0" group="2"'
    # one geom per line: `_write_hulls` rewrites geoms line by line, as the converter writes them
    g = lambda n: f'\n  <geom name="{n}" type="mesh" mesh="{n}"{vis if n.endswith("vis") else ""}/>\n'  # noqa: E731
    xml = ('<mujoco><compiler angle="radian" meshdir="meshes"/>'
           '<option><flag filterparent="disable"/></option><asset>'
           + "".join(f'<mesh name="{n}" file="{n}.obj"/>' for n in names)
           + '</asset><worldbody><body name="base">'
           + "".join(g(n) for n in names if n.startswith("p0"))
           + '<body name="left"><joint name="j_target" type="hinge" axis="0 0 1" '
             'pos="-0.5 0.3 0" range="0 1.5"/>' + g("p1_c0") + g("p1_vis") + "</body>"
           + '<body name="right"><joint name="j_1" type="hinge" axis="0 0 -1" '
             'pos="0.5 0.3 0" range="0 1.5"/>' + g("p2_c0") + g("p2_vis") + "</body>"
           + "</body></worldbody></mujoco>")
    (tmp_path / "model.xml").write_text(xml)
    return tmp_path


def test_every_leaf_of_a_multi_joint_model_is_carved(tmp_path):
    """The release model carves every leaf, not just the target. Target-only leaves the
    other door stuck in the frame; `carve_leaves` clears both, each under its own rule."""
    a = _two_door_asset(tmp_path / "target_only")
    colliders.carve(a, min_cover=0.85)
    assert _sweep_pen(a, "j_target") == 0.0 and _sweep_pen(a, "j_1") > 1e-3   # the other door stays stuck
    a = _two_door_asset(tmp_path / "all")
    recs = colliders.carve_leaves(a, ["j_target", "j_1"], min_cover=0.85)
    assert {r["repair_kind"] for r in recs.values()} <= {"carve", "yield"}, recs
    assert _sweep_pen(a, "j_target") == 0.0 and _sweep_pen(a, "j_1") == 0.0


def test_a_sibling_that_yields_keeps_its_own_cover_rule(tmp_path):
    """Doors overlapping at the middle: the left door's yield cuts the right door too,
    so the right door's own leaf cover must hold, or the yield is refused."""
    a = _two_door_asset(tmp_path / "strict", meet=0.01)
    y = colliders.carve_carcass(a, joint="j_target", min_cover=1.01)
    assert not y["kept"] and y["reason"].startswith("sibling j_1"), y
    a = _two_door_asset(tmp_path / "ok", meet=0.01)
    y = colliders.carve_carcass(a, joint="j_target", min_cover=0.5)
    assert y["kept"] and 0.5 <= y["sibling_cover"]["j_1"] < 1.0, y


def test_a_hull_carved_twice_gets_fresh_names_and_files(tmp_path):
    """Two leaves' carves can cut the same carcass hull (one yield, then another): the
    second must not repeat `<geom>_s1` (MuJoCo refuses the model) nor overwrite the
    first's file (its revert point names it)."""
    import mujoco
    a = _asset(tmp_path)
    for _ in range(2):
        J = sim_cavity.Joint(a)
        g = next(g for g in J.carc_g if J.name(g) == "p0_c0")
        V = J.verts(g)
        lo, hi = V.min(0), V.max(0)
        m = (lo[0] + hi[0]) / 2
        halves = [trimesh.creation.box(bounds=[lo, [m, hi[1], hi[2]]]),
                  trimesh.creation.box(bounds=[[m, lo[1], lo[2]], hi])]
        _, new = colliders._write_hulls(a, J, {g: halves})
        assert all(f.exists() for f in new)
    mujoco.MjModel.from_xml_path(str(a / "model.xml"))
    assert len(list((a / "meshes").glob("p0_c0*_carved*.obj"))) == 4   # 2 per carve, none overwritten


def test_segment_crossings_in_blocks_equal_one_block(monkeypatch):
    """Bounded blocks (one dense block can reach 63 GB) change no result."""
    rng = np.random.default_rng(0)
    M = trimesh.util.concatenate([trimesh.creation.icosphere(subdivisions=3),
                                  trimesh.creation.box((4, 4, 0.01))])   # big faces too
    O, D = rng.uniform(-1.5, 1.5, (3000, 3)), rng.normal(0, 0.05, (3000, 3))
    monkeypatch.setattr(colliders, "_CROSS_PAIRS", 10**12)
    a = colliders._segment_crossings(O, D, M)
    monkeypatch.setattr(colliders, "_CROSS_PAIRS", 777)
    b = colliders._segment_crossings(O, D, M)
    assert np.isfinite(a[0]).any() and np.isfinite(a[1]).any()
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# --- prim_boxes: a solid block is one box; an open carcass splits into panels that
# leave its cavity empty; leaf boxes shrink by the inset ---------------------------
def _open_carcass(w=0.6, h=0.8, d=0.4):
    """A zero-thickness box shell with its +z (front) face removed: ONE connected
    component whose box is mostly cavity, as a cabinet carcass mesh often is."""
    b = trimesh.creation.box(extents=(w, h, d))
    front = b.face_normals[:, 2] > 0.9
    m = trimesh.Trimesh(b.vertices, b.faces[~front], process=False)
    return m.subdivide().subdivide()


def test_solid_block_is_one_box():
    out = colliders.prim_boxes(trimesh.creation.box(extents=(0.3, 0.2, 0.1)))
    assert len(out) == 1
    assert np.allclose(sorted(out[0].extents), [0.1, 0.2, 0.3], atol=1e-6)


def test_open_carcass_keeps_its_cavity_empty():
    m = _open_carcass()
    out = colliders.prim_boxes(m, min_side=0.003)
    assert out is not None and 3 <= len(out) <= colliders.PRIM_MAX_PANELS
    centre = m.bounds.mean(0)
    assert not any(np.all((b.bounds[0] < centre) & (centre < b.bounds[1])) for b in out)


def test_inset_shrinks_and_min_side_holds():
    out = colliders.prim_boxes(trimesh.creation.box(extents=(0.3, 0.2, 0.002)),
                               min_side=0.004, inset=0.001)
    e = sorted(out[0].extents)
    assert np.isclose(e[0], 0.004) and np.isclose(e[2], 0.298)


def _swing_asset(root):
    """Carcass VISUAL = a 0.1 m plate; its COLLIDER = a coarse 1 m box (what a merged
    CoACD hull of a fragmented part looks like). A 0.4 m arm hinged beside it swings
    0.3 m into the collider box, never into the visual plate."""
    import json
    (root / "meshes").mkdir(parents=True)

    def obj(name, centre, ext):
        m = trimesh.creation.box(extents=ext)
        m.apply_translation(centre)
        m.export(root / "meshes" / f"{name}.obj")
    obj("c_col", (0.5, 0.0, 0.5), (1.0, 1.0, 1.0))
    obj("c_vis", (0.05, 0.0, 0.5), (0.1, 1.0, 1.0))
    obj("l_col", (0.0, 0.2, 0.0), (0.04, 0.4, 0.04))     # leaf frame = hinge
    obj("l_vis", (0.0, 0.2, 0.0), (0.04, 0.4, 0.04))
    xml = """<mujoco model="swing"><compiler angle="radian" meshdir="meshes"/><asset>
  <mesh name="c_col" file="c_col.obj"/><mesh name="c_vis" file="c_vis.obj"/>
  <mesh name="l_col" file="l_col.obj"/><mesh name="l_vis" file="l_vis.obj"/>
</asset><worldbody><body name="base">
  <geom name="c_col" type="mesh" mesh="c_col" mass="5"/>
  <geom name="c_vis" type="mesh" mesh="c_vis" contype="0" conaffinity="0" mass="0"/>
  <body name="leaf" pos="1.1 0.05 0.5">
    <joint name="j_target" type="hinge" axis="0 0 1" range="0 1.5708" limited="true"/>
    <geom name="l_col" type="mesh" mesh="l_col" mass="1"/>
    <geom name="l_vis" type="mesh" mesh="l_vis" contype="0" conaffinity="0" mass="0"/>
  </body></body></worldbody></mujoco>"""
    (root / "model.xml").write_text(xml)
    (root / "convert_info.json").write_text(json.dumps({"target_joint": "j_target"}))
    return root


def test_sweep_clear_cuts_the_carcass_hull_out_of_the_leaf_path(tmp_path):
    import mujoco
    a = _swing_asset(tmp_path / "swing")
    J = sim_cavity.Joint(a, "j_target")
    J.pose(J.hi)
    assert mujoco.mj_geomDistance(J.m, J.d, J.leaf_g[0], J.carc_g[0], 0.05, None) < -0.1
    rec = colliders.prim_sweep_clear(a, ["j_target"])["j_target"]
    assert rec["kept"] and len(rec["cut"]) == 1, rec
    J = sim_cavity.Joint(a, "j_target")
    for q in np.linspace(J.lo, J.hi, 9):
        J.pose(float(q))
        assert mujoco.mj_geomDistance(J.m, J.d, J.leaf_g[0], J.carc_g[0], 0.05, None) >= 0.0
    assert 0.6 < rec["cut"][0][1] < 0.8             # ~0.7 of the box kept
