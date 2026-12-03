"""`sim.cavity.Joint` reads primitive colliders as their own shape. A primitive has
`geom_dataid` -1; read as a mesh index that is the LAST mesh's vertices, so G4 measured
another geom's points in the primitive's place."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

mujoco = pytest.importorskip("mujoco")

from simsure.sim import cavity  # noqa: E402

_XML = """<mujoco><compiler angle="radian" meshdir="meshes"/>
<asset><mesh name="p0_vis" file="p0_vis.obj"/><mesh name="p1_vis" file="p1_vis.obj"/>
  <mesh name="p1_c0" file="p1_c0.obj"/></asset>
<worldbody><body name="base">
  {carcass}
  <geom name="p0_vis" type="mesh" mesh="p0_vis" contype="0" conaffinity="0" group="2"/>
  <body name="door">
    <joint name="j_target" type="hinge" axis="0 0 -1" pos="0.5 0.3 0" range="0 1.5"/>
    <geom name="p1_c0" type="mesh" mesh="p1_c0" group="3"/>
    <geom name="p1_vis" type="mesh" mesh="p1_vis" contype="0" conaffinity="0" group="2"/>
  </body></body></worldbody></mujoco>
"""

#: five box slabs: a 1 x 0.6 x 0.4 cabinet open at +y (the door's side)
_OPEN = ('<geom name="p0_c{i}" type="box" size="{h}" pos="{c}" group="3"/>', [
    ((.5, .01, .2), (0, -.29, 0)), ((.01, .3, .2), (-.49, 0, 0)), ((.01, .3, .2), (.49, 0, 0)),
    ((.5, .3, .01), (0, 0, -.19)), ((.5, .3, .01), (0, 0, .19))])
#: one solid box filling the whole cabinet: a collider that holds the door shut
_SOLID = '<geom name="p0_c0" type="box" size=".5 .3 .2" group="3"/>'


def _cabinet(root, solid: bool):
    """A mesh-visual cabinet with box colliders; the door is a mesh (the last mesh is the
    door's thin collider, what the primitives were read as)."""
    d = root / "meshes"
    d.mkdir(parents=True)
    slabs = [trimesh.creation.box(2 * np.array(h), trimesh.transformations.translation_matrix(c))
             for h, c in _OPEN[1]]
    trimesh.util.concatenate(slabs).export(d / "p0_vis.obj")
    door = trimesh.creation.box((1.0, 0.02, 0.4))
    door.apply_translation((0.0, 0.31, 0.0))
    door.export(d / "p1_vis.obj")
    door.export(d / "p1_c0.obj")
    fmt = lambda v: " ".join(map(str, v))  # noqa: E731
    carcass = _SOLID if solid else "\n  ".join(
        _OPEN[0].format(i=i, h=fmt(h), c=fmt(c)) for i, (h, c) in enumerate(_OPEN[1]))
    (root / "model.xml").write_text(_XML.format(carcass=carcass))
    return root


def _geom(J, name):
    return next(g for g in range(J.m.ngeom) if J.name(g) == name)


@pytest.mark.parametrize("xml, half", [
    ('type="box" size=".1 .2 .3"', (.1, .2, .3)),
    ('type="sphere" size=".1"', (.1, .1, .1)),
    ('type="capsule" size=".05 .2"', (.05, .05, .25)),
    ('type="cylinder" size=".05 .2"', (.05, .05, .2)),
    ('type="ellipsoid" size=".1 .2 .3"', (.1, .2, .3))])
def test_verts_of_a_primitive_is_its_own_surface(tmp_path, xml, half):
    a = _cabinet(tmp_path, solid=True)
    t = (a / "model.xml").read_text().replace(
        _SOLID, f'<geom name="prim" {xml} pos="5 0 0" euler="0 0 1.5707963"/>\n  {_SOLID}')
    (a / "model.xml").write_text(t)
    J = cavity.Joint(a)
    J.pose(0.0)
    g = _geom(J, "prim")
    assert np.allclose(np.abs(J.verts(g)).max(0), half, atol=1e-6)
    W = J.world(g)                  # rotated 90 deg about z: x and y extents swap
    assert np.allclose((W.min(0) + W.max(0)) / 2, (5, 0, 0), atol=1e-6)
    assert np.allclose(np.ptp(W, 0) / 2, (half[1], half[0], half[2]), atol=1e-6)


def test_mesh_verts_are_unchanged(tmp_path):
    J = cavity.Joint(_cabinet(tmp_path, solid=True))
    g = _geom(J, "p1_c0")
    m = J.m
    mid = int(m.geom_dataid[g])
    want = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    assert np.array_equal(J.verts(g), want.astype(float))


def test_g4_sees_a_solid_box_collider_fill_the_cavity(tmp_path):
    """The regression: the solid box was read as the door's thin slab, so G4 passed a
    cabinet whose box collider fills the whole cavity."""
    from simsure.verify.mujoco.static import run as static_run
    hollow = static_run.run(_cabinet(tmp_path / "h", solid=False), ["G4"])["G4"]
    solid = static_run.run(_cabinet(tmp_path / "s", solid=True), ["G4"])["G4"]
    assert hollow.passed and hollow.detail["cavity_vox"] >= 64 and hollow.detail["fill"] < 0.1
    assert not solid.passed and solid.detail["fill"] > cavity.CAVITY_LOST_FRAC


def test_primitive_points_match_the_newton_reader(tmp_path):
    """Both engines read a primitive collider as the same points (`static_usd._surface`)."""
    from simsure.verify.newton import static_usd as S
    J = cavity.Joint(_cabinet(tmp_path, solid=False))
    J.pose(0.0)
    for g in J.carc_g:
        s = S.Shape(path="", name=J.name(g), body=1, collider=True, visual=False,
                    gtype=int(J.m.geom_type[g]), group=3, size=J.m.geom_size[g].copy(),
                    R=J.d.geom_xmat[g].reshape(3, 3).copy(), p=J.d.geom_xpos[g].copy())
        assert np.allclose(J.world(g), S._surface(s))
