"""Emitting every movable group, instead of one joint plus a welded block."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from simsure.refine.convert.build import Converter
from simsure.refine.convert.urdf import Joint, parse_urdf_text
from simsure.core.arms import Repairs


def _dresser(n_drawers: int = 3) -> str:
    """A carcass plus n prismatic drawers, the shape the weld collapses."""
    links = "<link name='l_world'/><link name='l_0'><visual><geometry>" \
            "<mesh filename='partobj/0/0.obj'/></geometry></visual></link>"
    joints = ("<joint name='w' type='fixed'><parent link='l_world'/>"
              "<child link='l_0'/><origin xyz='0 0 0'/></joint>")
    for i in range(1, n_drawers + 1):
        links += (f"<link name='abs_{i}'/><link name='l_{i}'><visual><geometry>"
                  f"<mesh filename='partobj/{i}/{i}.obj'/></geometry></visual></link>")
        joints += (
            f"<joint name='d{i}' type='prismatic'><parent link='l_0'/>"
            f"<child link='abs_{i}'/><origin xyz='0 0 {0.1 * i}'/>"
            f"<axis xyz='1 0 0'/><limit lower='0' upper='0.4'/></joint>"
            f"<joint name='f{i}' type='fixed'><parent link='abs_{i}'/>"
            f"<child link='l_{i}'/><origin xyz='0 0 0'/></joint>")
    return f"<robot name='d'>{links}{joints}</robot>"


class _Stub:
    """joint_spec needs no meshes, so the range/rebaseline logic tests standalone."""
    joint_spec = Converter.joint_spec
    articulations = Converter.articulations
    _fixed_child = Converter._fixed_child
    _joint_role = Converter._joint_role
    _joint_parts = Converter._joint_parts
    # `joint_spec` consults the VLM travel prior before its heuristics. These tests
    # have no asset dir, which is the no-prior path and exactly what they want to
    # measure — the geometric behaviour.
    travel_prior_for = Converter.travel_prior_for
    _object_extent_m = Converter._object_extent_m
    _leaf_extent_along_m = Converter._leaf_extent_along_m   # no mesh cache: 0.0

    def __init__(self, urdf: str, repairs=None):
        self.links, self.joints = parse_urdf_text(urdf)
        self.notes: list[str] = []
        # joint_spec consults `repairs` for the two range repairs; default is the
        # as-shipped baseline, so these tests keep measuring vanilla behaviour.
        self.repairs = repairs or Repairs()
        self.part_meta = {}

    def group_range(self, j):
        return None

    def _subtree_parts(self, link):
        return [self.links[link].mesh_part] if link in self.links else []


def _cont(stub, child="abs_9"):
    return Joint("c", "continuous", "l_0", child, np.zeros(3),
                 np.array([0.0, 0, 1]), None, None)


def test_every_movable_group_is_emitted_and_shares_one_joint_spec(tmp_path: Path):
    """A 4-drawer dresser becomes 4 articulations, not one drawer plus a welded block."""
    import json

    assert len(_Stub(_dresser(4)).articulations()) == 4

    s = _Stub(_dresser(2))
    specs = [s.joint_spec(a.terminal, np.eye(3), 1.0, label=f"j{i}")
             for i, a in enumerate(s.articulations())]
    assert all(sp["type"] == "slide" for sp in specs)
    assert all(sp["lo"] == 0.0 and sp["hi"] > 0 for sp in specs)
    assert all(sp["usable"] for sp in specs)

    oid = "deadbeef"
    d = tmp_path / oid
    d.mkdir(parents=True)
    (d / f"{oid}.json").write_text(json.dumps(
        {"object_name": "t", "category": "c", "dimension": "10*10*10", "parts": []}))
    (d / f"{oid}.urdf").write_text(_dresser(2))
    c = Converter(oid, tmp_path / "out", src_root=tmp_path, repairs=Repairs())
    assert c.multi_joint is False
    assert c.extra_joints == []


def test_a_malformed_range_never_reaches_the_open_fraction_as_zero_or_a_hundred():
    s = _Stub(_dresser(1))

    neg = Joint("n", "revolute", "l_0", "abs_9", np.zeros(3),
                np.array([0.0, 0, 1]), -1.5708, 0.0)
    sp = s.joint_spec(neg, np.eye(3), 1.0)
    assert sp["lo"] == 0.0 and sp["hi"] > 1.5
    assert sp["axis_sign"] == -1.0, "axis flipped so +q opens"
    assert any("rebaselined" in n for n in sp["notes"])

    sp = s.joint_spec(_cont(s), np.eye(3), 1.0)
    assert sp["hi"] > 0.0, "range=[0,0] makes the open fraction divide by zero"
    assert sp["source"] == "group_info(continuous)"
    assert sp["range_role"] is None, "vanilla must not repair their defect"
    assert sp["range_implausible"] is True

    dead = Joint("z", "revolute", "l_0", "abs_9", np.zeros(3),
                 np.array([0.0, 0, 1]), 0.0, 0.0)
    assert s.joint_spec(dead, np.eye(3), 1.0)["usable"] is False


def test_the_range_repairs_fire_only_where_they_are_meant_to():
    door = _Stub(_dresser(1), repairs=Repairs(joint_range=True))
    door.part_meta = {0: {"name": "Front Door"}}
    door.links["abs_9"] = door.links["l_0"]
    sp = door.joint_spec(_cont(door, "abs_9"), np.eye(3), 1.0)
    assert sp["range_role"] == "closure_90deg"
    assert abs(sp["hi"] - np.pi / 2) < 1e-9
    assert sp["range_implausible"] is False

    wheel = _Stub(_dresser(1), repairs=Repairs(joint_range=True))
    wheel.part_meta = {0: {"name": "Rear Wheel"}}
    wheel.links["abs_9"] = wheel.links["l_0"]
    sp = wheel.joint_spec(_cont(wheel, "abs_9"), np.eye(3), 1.0)
    assert sp["range_role"] == "spinner_unbounded"

    tiny = Joint("t", "revolute", "l_0", "abs_9", np.zeros(3),
                 np.array([0.0, 0, 1]), 0.0, 0.05)          # 2.9 deg
    plain = _Stub(_dresser(1)).joint_spec(tiny, np.eye(3), 1.0)
    assert plain["hi"] == 0.05 and plain["range_widened"] is None
    sp = _Stub(_dresser(1), repairs=Repairs(joint_range=True)).joint_spec(
        tiny, np.eye(3), 1.0)
    assert sp["hi"] == pytest.approx(np.deg2rad(3.0) * 1.01)
    assert sp["range_widened"] is False and sp["range_floored"]
    assert any("OUR repair" in n for n in sp["notes"])

    ok = Joint("o", "revolute", "l_0", "abs_9", np.zeros(3),
               np.array([0.0, 0, 1]), 0.0, 1.4)
    sp = _Stub(_dresser(1), repairs=Repairs(joint_range=True)).joint_spec(
        ok, np.eye(3), 1.0)
    assert sp["hi"] == 1.4 and sp["range_widened"] is False


def test_the_degenerate_range_repair_floors_a_slide_in_METRES():
    """S9's slide half, at a scale that is not 1."""
    s = 0.004                                   # 250 mesh units per metre
    tiny = Joint("t", "prismatic", "l_0", "abs_9", np.zeros(3),
                 np.array([1.0, 0, 0]), 0.0, 0.25)     # 0.25 units = 1 mm, degenerate

    plain = _Stub(_dresser(1)).joint_spec(tiny, np.eye(3), s)
    assert plain["range_widened"] is None
    assert plain["hi"] == pytest.approx(0.25 * s)      # 1 mm, still degenerate

    fixed = _Stub(_dresser(1), repairs=Repairs(joint_range=True))
    sp = fixed.joint_spec(tiny, np.eye(3), s)
    assert sp["hi"] == pytest.approx(0.002 * 1.01), (
        f"floored slide is {sp['hi']} m, not 2.02 mm — the mesh->metre conversion is "
        "wrong")
    assert sp["range_widened"] is False and "cm" in sp["range_floored"]

    small = Joint("m", "prismatic", "l_0", "abs_9", np.zeros(3),
                  np.array([1.0, 0, 0]), 0.0, 2.0)     # 8 mm: clears the 2 mm floor
    sp = fixed.joint_spec(small, np.eye(3), s)
    assert sp["range_floored"] is None and sp["hi"] == pytest.approx(0.008)

    ok = Joint("o", "prismatic", "l_0", "abs_9", np.zeros(3),
               np.array([1.0, 0, 0]), 0.0, 50.0)       # 50 units = 0.2 m
    sp = _Stub(_dresser(1), repairs=Repairs(joint_range=True)).joint_spec(
        ok, np.eye(3), s)
    assert sp["range_widened"] is False
    assert sp["hi"] == pytest.approx(0.2)
