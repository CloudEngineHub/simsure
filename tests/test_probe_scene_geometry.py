"""Two shared-gate rules: a rotated mesh is bounded by its vertices, not its AABB, and
the CoM lever arm on a near-centred leaf falls back to the leaf's spread."""
from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from simsure.sim import floor_scene
from simsure.sim import probe_scenes as PS


def _rotated_slab_model(quat: str) -> str:
    """A TETRAHEDRON as a mesh, optionally rotated."""
    return f"""<mujoco>
      <asset>
        <mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
      </asset>
      <worldbody>
        <body name="base" pos="0 0 1" quat="{quat}">
          <geom name="g" type="mesh" mesh="tet" group="3"/>
        </body>
      </worldbody>
    </mujoco>"""


def _zbot(xml):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return floor_scene.lowest_collider_z(m, d), m, d


def test_a_rotated_mesh_is_bounded_by_its_vertices_not_its_aabb():
    """Vertex bottom and AABB bottom differ by centimetres on a rotated hull."""
    # cos(22.5°), sin(22.5°) -> 45° about x
    zbot, m, d = _zbot(_rotated_slab_model("0.92388 0.38268 0 0"))

    g = 0
    c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                        for sz in (-1, 1)], float)
    R = d.geom_xmat[g].reshape(3, 3)
    aabb_zbot = float((d.geom_xpos[g] + (c + corners * h) @ R.T)[:, 2].min())

    assert zbot > aabb_zbot + 0.01, (
        f"vertex bound {zbot:.4f} should sit well above the AABB bound {aabb_zbot:.4f}; "
        "if these agree the mesh branch is not being taken")
    # and the vertex answer is the true one
    verts = np.asarray(m.mesh_vert[:m.mesh_vertnum[0]], float)
    true_zbot = float((d.geom_xpos[g] + verts @ R.T)[:, 2].min())
    assert zbot == pytest.approx(true_zbot, abs=1e-9)


@pytest.mark.parametrize("xml,want", [
    (_rotated_slab_model("1 0 0 0"), 1.0),          # unrotated: the tet's lowest vertex
    ("""<mujoco><worldbody><body name="base" pos="0 0 1">
       <geom name="g" type="box" size="0.5 0.5 0.25"/></body></worldbody></mujoco>""",
     0.75),                                          # a primitive: its AABB is exact
], ids=["unrotated_mesh", "box"])
def test_an_unrotated_mesh_and_a_primitive_give_their_true_bottom(xml, want):
    assert _zbot(xml)[0] == pytest.approx(want, abs=1e-6)


# --------------------------------------------------------------------------- cg arm

def _hinged_leaf(com_offset: float) -> str:
    """A 0.5 m-long leaf on a hinge, with its mass placed `com_offset` off the axis."""
    return f"""<mujoco>
      <worldbody>
        <body name="base">
          <geom name="b" type="box" size="0.05 0.05 0.05"/>
          <body name="leaf" pos="0 0 0">
            <joint name="j_target" type="hinge" axis="0 0 1" pos="0 0 0"/>
            <geom name="l" type="box" size="0.5 0.02 0.3" pos="{com_offset} 0 0"
                  mass="5" group="3"/>
          </body>
        </body>
      </worldbody>
    </mujoco>"""


def _arm(com_offset):
    m = mujoco.MjModel.from_xml_string(_hinged_leaf(com_offset))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_target")
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "leaf")
    return PS.leaf_cg_arm(m, d, {"jid": jid, "jtype": "hinge",
                                 "hbody": bid, "hgeom": -1})


@pytest.mark.parametrize("offset", [0.0, 0.001])
def test_a_centred_or_millimetre_offset_leaf_uses_the_spread(offset):
    """A 1 mm offset passes an `r > 1e-6` test but must not become the lever on a
    0.5 m leaf; that is what produced centi-newton pulls."""
    assert _arm(offset) > 0.05


def test_a_real_offset_is_kept():
    """A CoM genuinely off-axis is the physical lever and must NOT be overridden."""
    assert _arm(0.4) == pytest.approx(0.4, rel=0.15)
