"""The free-base scene loses carcass<->leaf contact to MuJoCo's parent filter; the
converter disables the filter in the model so welded and free scenes agree."""
from __future__ import annotations

import mujoco
import pytest

from simsure.sim import floor_scene

#: carcass and leaf overlapping by 20 mm, the leaf a DIRECT child of the carcass --
#: the shape `refine.convert` emits for every articulated asset.
_JAMMED = """<mujoco model="t">
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <geom name="b" type="box" size="0.1 0.1 0.1" group="3" mass="1"/>
      <body name="leaf" pos="0.18 0 0">
        <joint name="j_target" type="hinge" axis="0 0 1" range="0 1.5" limited="true"/>
        <geom name="l" type="box" size="0.1 0.1 0.1" group="3" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

#: the same model as the converter emits it
_FIXED = _JAMMED.replace(
    "<worldbody>", '<option><flag filterparent="disable"/></option>\n  <worldbody>')


def _ncon(model, data):
    mujoco.mj_forward(model, data)
    return int(data.ncon)


@pytest.fixture()
def asset(tmp_path):
    (tmp_path / "model.xml").write_text(_JAMMED)
    return tmp_path


def test_with_the_flag_the_welded_and_free_scenes_agree(asset):
    """Without the flag the freejoint gives `base` its own weld and the parent filter
    hides the jam; with it, welded and free see the SAME contacts, because which one
    the harness uses is our choice and not a property of the asset."""
    m, d = floor_scene.build_floor_scene(asset)
    assert int(m.body_weldid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")]) != 0
    assert _ncon(m, d) == 0, "the parent filter no longer hides the jam: is the flag still needed?"

    (asset / "model.xml").write_text(_FIXED)
    m = mujoco.MjModel.from_xml_path(str(asset / "model.xml"))
    welded = _ncon(m, mujoco.MjData(m))
    mf, df = floor_scene.build_floor_scene(asset)
    assert welded > 0
    assert _ncon(mf, df) == welded


_BOX_OBJ = "".join(f"v {x} {y} {z}\n" for x in (0, 0.2) for y in (0, 0.1) for z in (0, 0.3)) + \
    "f 1 3 2\nf 2 3 4\nf 5 6 7\nf 6 8 7\nf 1 2 5\nf 2 6 5\nf 3 7 4\nf 4 7 8\n" \
    "f 1 5 3\nf 3 5 7\nf 2 4 6\nf 4 8 6\n"
_LINK = ('<link name="{n}"><visual><origin xyz="{xyz}"/><geometry>'
         '<mesh filename="m/box.obj"/></geometry></visual></link>')
_URDFS = {
    "articulated": _LINK.format(n="base", xyz="0 0 0") + _LINK.format(n="door", xyz="0 -0.12 0")
    + '<joint name="hinge" type="revolute"><parent link="base"/><child link="door"/>'
      '<origin xyz="0 0 0"/><axis xyz="0 0 1"/><limit lower="0" upper="1.5"/></joint>',
    "rigid": _LINK.format(n="base", xyz="0 0 0"),
}


@pytest.mark.parametrize("kind", sorted(_URDFS))
def test_the_converter_disables_the_filter_in_the_model(tmp_path, kind):
    """In the MODEL, not in the probe. A probe-side flag would fix A8 and leave
    G1/G6/G6b/I2 still blind, and they all compile the same file. Both build paths
    (articulated and rigid) carry it: a rigid prop goes through G1/G6/G6b/I2 too."""
    from simsure.refine.convert.build import converter_for
    from simsure.sources.generic_urdf.to_source import to_source
    src = tmp_path / "in"
    (src / "m").mkdir(parents=True)
    (src / "m" / "box.obj").write_text(_BOX_OBJ)
    (src / "model.urdf").write_text(f'<robot name="t">{_URDFS[kind]}</robot>')
    to_source(src / "model.urdf", tmp_path / "src", "o")
    info = converter_for("o", "S0", tmp_path / "out", tmp_path / "src").run()
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "out" / info["name"] / "model.xml"))
    assert bool(info.get("target_joint")) == (kind == "articulated")
    assert m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT


def test_the_flag_adds_no_OTHER_contact(asset):
    (asset / "model.xml").write_text(_FIXED)
    m, d = floor_scene.build_floor_scene(asset)
    mujoco.mj_forward(m, d)
    assert d.ncon > 0, "nothing to check: the flag is not doing anything here"
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    leaf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "leaf")
    for c in range(d.ncon):
        pair = {int(m.geom_bodyid[d.contact[c].geom1]),
                int(m.geom_bodyid[d.contact[c].geom2])}
        assert pair == {base, leaf}, f"unexpected contact pair {pair}"
