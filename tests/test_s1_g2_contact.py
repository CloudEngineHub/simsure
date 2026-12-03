"""S1 inward and G2 at rest: the static, contact-live readings.

S1 relaxation: an inward stroke fails only when the leaf closes a real cavity at rest, or
drives into carcass colliders. Fold-in parts and leaves that rest open pass."""
from __future__ import annotations

import json

import pytest

mujoco = pytest.importorskip("mujoco")
trimesh = pytest.importorskip("trimesh")

from simsure.core import arms as AR  # noqa: E402
from simsure.refine.convert import build as CB  # noqa: E402
from tests.test_perjoint import OID, _object  # noqa: E402
from simsure.verify.mujoco.static import asset as static_asset  # noqa: E402
from simsure.verify.mujoco.static import contact as static_contact  # noqa: E402

BODY = ("body", (0, 0, 0.5), (1.0, 1.0, 1.0))


def _door(tmp_path, axis_z: float, **rep):
    """A front door hinged at its +y edge with a symmetric declared range; ``axis_z``
    -1 makes +q swing it into the carcass."""
    src = _object(tmp_path / "src", [BODY, ("door", (0.53, 0, 0.5), (0.04, 0.8, 0.8))],
                  [("door", "revolute", 0, 1, (0.53, 0.4, 0.5), (0, 0, axis_z), -1.5, 1.5)])
    c = CB.Converter(OID, tmp_path / "out", src_root=src,
                    repairs=AR.Repairs(**rep))
    return c.run(), c.out


def test_an_inward_door_fails_s1_and_the_rung_reverses_it_at_convert_time(tmp_path):
    info, out = _door(tmp_path / "a", -1.0)
    f = static_contact.check_s1_inward(static_asset.Asset.load(out))
    assert f.passed is False and f.detail["inward"], f.detail
    assert info["joint_direction_pick"] is None

    info, out = _door(tmp_path / "b", -1.0, joint_direction=True)
    pick = info["joint_direction_pick"]["j_target"]
    assert pick["declared"]["inward"] and pick["reverse"]["inward"] is False
    assert pick["picked"] == "reverse" and info["axis_sign"] == -1.0
    assert info["target_joint_range"] == [0.0, 1.5]
    assert static_contact.check_s1_inward(static_asset.Asset.load(out)).passed is True


def test_an_outward_door_is_left_alone(tmp_path):
    info, out = _door(tmp_path, +1.0, joint_direction=True)
    assert info["joint_direction_pick"]["j_target"]["picked"] == "declared"
    assert static_contact.check_s1_inward(static_asset.Asset.load(out)).passed is True


def test_g2_fails_a_leaf_resting_inside_its_carcass_and_passes_one_that_touches(tmp_path):
    def build(x, sub):
        src = _object(tmp_path / sub / "src", [BODY, ("drawer", (x, 0, 0.3), (0.1, 0.6, 0.2))],
                      [("drawer", "prismatic", 0, 1, (x, 0, 0.3), (1, 0, 0), 0, 0.4)])
        c = CB.Converter(OID, tmp_path / sub / "out", src_root=src,
                        repairs=AR.Repairs())
        c.run()
        return c.out
    deep = static_contact.check_g2_rest_overlap(static_asset.Asset.load(build(0.47, "deep")))
    assert deep.passed is False and deep.value > deep.detail["bar_mm"] > 5.0
    assert "base" in deep.detail["pair"]
    ok = static_contact.check_g2_rest_overlap(static_asset.Asset.load(build(0.55, "touch")))
    assert ok.passed is True
    assert json.dumps(ok.as_dict())


# --- S1 relaxation on mesh-box assets ---------------------------------------------
def _asset(tmp_path, name, carcass, leaf, hinge, axis, q_hi):
    """MJCF with mesh-box colliders: ``carcass``/``leaf`` = [(centre, extents)] in world,
    leaf hinged at ``hinge`` about ``axis`` over [0, q_hi]."""
    d = tmp_path / name
    (d / "meshes").mkdir(parents=True)
    assets, cg, lg = [], [], []
    for tag, boxes, out, off in (("c", carcass, cg, (0, 0, 0)), ("l", leaf, lg, hinge)):
        for i, (c, e) in enumerate(boxes):
            m = trimesh.creation.box(extents=e)
            m.apply_translation([c[k] - off[k] for k in range(3)])
            m.export(d / "meshes" / f"{tag}{i}.obj")
            assets.append(f'<mesh name="{tag}{i}" file="meshes/{tag}{i}.obj"/>')
            out.append(f'<geom type="mesh" mesh="{tag}{i}" mass="1"/>')
    h = " ".join(map(str, hinge))
    xml = f"""<mujoco model="{name}"><compiler angle="radian"/><asset>{''.join(assets)}</asset><worldbody>
  <body name="base">{''.join(cg)}
    <body name="leaf" pos="{h}">
      <joint name="j_target" type="hinge" axis="{' '.join(map(str, axis))}" range="0 {q_hi}" limited="true"/>
      {''.join(lg)}
    </body>
  </body></worldbody></mujoco>"""
    (d / "model.xml").write_text(xml)
    (d / "convert_info.json").write_text(json.dumps({"name": name, "target_joint": "j_target"}))
    return static_asset.Asset.load(d)


def test_fold_in_arm_passes(tmp_path):
    """Two parallel plates (a spectacle frame and a rear bar); the arm folds between
    them: inside the carcass hull, touching nothing, closing no cavity."""
    carcass = [((0.0, 0.0, 0.5), (0.02, 1.0, 0.2)), ((0.4, 0.0, 0.5), (0.02, 1.0, 0.2))]
    leaf = [((-0.2, 0.45, 0.5), (0.4, 0.02, 0.05))]   # sticks out the front at rest
    a = _asset(tmp_path, "fold", carcass, leaf, (0.0, 0.45, 0.5), (0, 0, 1), 3.0)
    f = static_contact.check_s1_inward(a)
    assert f.passed, f.detail
    assert f.detail.get("inward_relaxed"), f.detail


def test_door_into_a_hollow_box_still_fails(tmp_path):
    """Five walls, open at +x; the door closes the box at rest and swings INTO it."""
    t = 0.04
    carcass = [((-0.5 + t / 2, 0, 0.5), (t, 1.0, 1.0)),          # back
               ((0, 0.5 - t / 2, 0.5), (1.0, t, 1.0)),           # sides
               ((0, -0.5 + t / 2, 0.5), (1.0, t, 1.0)),
               ((0, 0, 1.0 - t / 2), (1.0, 1.0, t)),             # top, bottom
               ((0, 0, t / 2), (1.0, 1.0, t))]
    leaf = [((0.5 + t / 2, 0.0, 0.5), (t, 0.9, 0.9))]
    a = _asset(tmp_path, "box", carcass, leaf, (0.5 + t / 2, 0.45, 0.5), (0, 0, -1), 0.6)
    f = static_contact.check_s1_inward(a)
    assert f.passed is False, f.detail
    # it fails on the CAVITY, not on a collision (that would fail without the new rule)
    assert f.detail["pen_max_mm"] - f.detail["pen_rest_mm"] < 15, f.detail
    assert f.detail["rest_cavity"]["cavity_vox"] >= 64, f.detail
