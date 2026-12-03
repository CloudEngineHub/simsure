"""`Converter.articulations`: PhysXVerse writes a compound joint as a chain, which collapses
to one articulation per mechanism; a declared joint the converter cannot reach fails the
build, never makes a rigid prop."""
from __future__ import annotations

import numpy as np
import pytest

from simsure.refine.convert.build import Converter
from simsure.refine.convert.urdf import (Articulation, DroppedArticulation, Joint, Link,
                                         parse_urdf_text)


def _urdf(joints: str, links: str = "") -> str:
    return f"<robot name='t'>{links}{joints}</robot>"


def _link(name: str, part: int | None = None) -> str:
    mesh = (f"<visual><geometry><mesh filename='partobj/{part}/{part}.obj'/>"
            f"</geometry></visual>") if part is not None else ""
    return f"<link name='{name}'>{mesh}</link>"


def _joint(name, jtype, parent, child, xyz="0 0 0", axis="0 0 1", lo=None, hi=None):
    a = f"<axis xyz='{axis}'/>" if jtype != "fixed" else ""
    lim = (f"<limit lower='{lo}' upper='{hi}'/>"
           if lo is not None and hi is not None else "")
    return (f"<joint name='{name}' type='{jtype}'><parent link='{parent}'/>"
            f"<child link='{child}'/><origin xyz='{xyz}'/>{a}{lim}</joint>")


#: the real shape, taken from Moonlight Bottle `0259e688`: a 3-DOF stopper whose head
#: offset is cancelled by the terminal fixed joint, and a screw cap written as a
#: prismatic + an unlimited continuous about the same axis.
BOTTLE = _urdf(
    _joint("w", "fixed", "l_world", "l_2")
    + _joint("rz", "revolute", "l_2", "abstract_z_2_1", "0 -0.5653 -0.2187",
             "0 0 1", -3.14159, 3.14159)
    + _joint("rx", "revolute", "abstract_z_2_1", "abstract_x_2_1", "0 0 0",
             "1 0 0", -3.14159, 3.14159)
    + _joint("ry", "revolute", "abstract_x_2_1", "abstract_2_1", "0 0 0",
             "0 1 0", -3.14159, 3.14159)
    + _joint("f1", "fixed", "abstract_2_1", "l_1", "0 0.5653 0.2187")
    + _joint("slide", "prismatic", "l_2", "abstract_x_2_0", "0.0024 0.9964 0.2016",
             "0 0.424 0.105", 0.0, 0.12)
    + _joint("twist", "continuous", "abstract_x_2_0", "abstract_2_0", "0 0 0",
             "0 0.424 0.105")
    + _joint("f0", "fixed", "abstract_2_0", "l_0", "-0.0024 -0.9964 -0.2016"),
    _link("l_world") + _link("l_2", 2) + _link("abstract_z_2_1")
    + _link("abstract_x_2_1") + _link("abstract_2_1") + _link("l_1", 1)
    + _link("abstract_x_2_0") + _link("abstract_2_0") + _link("l_0", 0))


class _Stub:
    """Just enough Converter for the chain logic, which needs no meshes."""

    def __init__(self, urdf: str):
        self.links, self.joints = parse_urdf_text(urdf)
        self.notes: list[str] = []
        self.target_dof_index = None          # None = let pick_dof rank the chain
        self.part_meta = {}                   # no priority_rank in these fixtures

    _C = Converter
    _fixed_child = _C._fixed_child
    articulations = _C.articulations
    dof_trials = _C.dof_trials
    part_rank = _C.part_rank
    group_rank = _C.group_rank
    pick_dof = _C.pick_dof

    def _subtree_parts(self, link):
        return [self.links[link].mesh_part] if link in self.links else []


def test_a_compound_joint_collapses_to_one_articulation_per_mechanism():
    """The collapse itself, and the three invariants it has to hold."""
    s = _Stub(BOTTLE)
    arts = s.articulations()
    assert len(arts) == 2, "a stopper and a cap, not five joints"
    assert sorted(a.n_dof for a in arts) == [2, 3]

    stopper = next(a for a in arts if a.n_dof == 3)
    assert isinstance(stopper, Articulation)
    assert stopper.head.name == "rz" and stopper.terminal.name == "ry"

    for a in arts:
        fk = s._fixed_child(a.terminal.child)
        assert fk is not None, f"{a.terminal.name} has no mesh child"
        assert s.links[fk.child].mesh_part is not None
    terminals = {a.terminal.child for a in arts}
    assert terminals == {"abstract_2_1", "abstract_2_0"}

    trials = s.dof_trials(arts)
    assert len(trials) == sum(a.n_dof for a in arts) == 5
    assert len({(ai, di) for ai, di, _ in trials}) == 5, "trials must be distinct"


def test_pick_dof_prefers_a_finite_axis_and_target_dof_index_overrides_it():
    s = _Stub(BOTTLE)
    cap = next(a for a in s.articulations() if a.n_dof == 2)
    assert s.pick_dof(cap).name == "slide"

    art = max(s.articulations(), key=lambda a: a.n_dof)
    for i in range(art.n_dof):
        s.target_dof_index = i
        assert s.pick_dof(art, driven=True) is art.chain[i]
    # ...and only the driven chain: an undriven one keeps its default DOF
    assert s.pick_dof(cap).name == "slide"


def test_the_chain_offsets_sum_to_where_the_urdf_puts_the_mesh():
    s = _Stub(BOTTLE)
    for a in s.articulations():
        fixed = s._fixed_child(a.terminal.child)
        dof = s.pick_dof(a)
        k = a.chain.index(dof)
        pivot = sum((j.origin for j in a.chain[:k + 1]), np.zeros(3))
        post = sum((j.origin for j in a.chain[k + 1:]), np.zeros(3))
        assert np.allclose(pivot + post + fixed.origin, 0.0, atol=1e-6), a.terminal.name
        # and the split is a split, not a duplication
        assert np.allclose(pivot + post,
                           sum((j.origin for j in a.chain), np.zeros(3)))


def test_the_collapse_only_collapses_a_chain():
    simple = _urdf(
        _joint("w", "fixed", "l_world", "l_0")
        + _joint("hinge", "revolute", "l_0", "abstract_1", "0.1 0 0", "0 0 1", 0, 1.5)
        + _joint("f", "fixed", "abstract_1", "l_1", "-0.1 0 0"),
        _link("l_world") + _link("l_0", 0) + _link("abstract_1") + _link("l_1", 1))
    s = _Stub(simple)
    arts = s.articulations()
    assert len(arts) == 1 and arts[0].n_dof == 1
    assert s.pick_dof(arts[0]).name == "hinge"
    assert arts[0].head is arts[0].terminal

    nested = _urdf(
        _joint("w", "fixed", "l_world", "l_0")
        + _joint("door", "revolute", "l_0", "abstract_1", "0 0 0", "0 0 1", 0, 1.5)
        + _joint("f1", "fixed", "abstract_1", "l_door", "0 0 0")
        + _joint("knob", "revolute", "l_door", "abstract_2", "0 0 0", "1 0 0", 0, 1.0)
        + _joint("f2", "fixed", "abstract_2", "l_knob", "0 0 0"),
        _link("l_world") + _link("l_0", 0) + _link("abstract_1") + _link("l_door", 1)
        + _link("abstract_2") + _link("l_knob", 2))
    arts = _Stub(nested).articulations()
    assert len(arts) == 2
    assert all(a.n_dof == 1 for a in arts)
    assert {a.head.name for a in arts} == {"door", "knob"}

    dangling = _urdf(
        _joint("w", "fixed", "l_world", "l_0")
        + _joint("good", "revolute", "l_0", "abstract_1", "0 0 0", "0 0 1", 0, 1.5)
        + _joint("f1", "fixed", "abstract_1", "l_1", "0 0 0")
        + _joint("nowhere", "revolute", "l_0", "abstract_9", "0 0 0", "0 0 1", 0, 1.0),
        _link("l_world") + _link("l_0", 0) + _link("abstract_1") + _link("l_1", 1)
        + _link("abstract_9"))
    s = _Stub(dangling)
    assert [a.head.name for a in s.articulations()] == ["good"]
    assert any("reaches no mesh-bearing link" in n for n in s.notes)


# --- a declared joint that drops ---------------------------------------------------
class _RunStub:
    articulations = Converter.articulations
    _fixed_child = Converter._fixed_child
    run = Converter.run
    _articulated = Converter._articulated

    def __init__(self, joints, links):
        self.notes: list[str] = []
        self.joints, self.links = joints, links

    def compute_frame(self):
        return np.eye(3), 1.0, 2

    def run_rigid(self):
        return {"rigid": True}


def _standard_layout():
    """The joint's child IS the mesh link: how every other exporter writes a URDF."""
    return _RunStub([Joint("door", "revolute", "l_0", "l_1", None, None, 0.0, 1.57)],
                 {"l_0": Link("l_0", 0), "l_1": Link("l_1", 1)})


def test_a_standard_layout_joint_is_recorded_as_dropped():
    s = _standard_layout()
    assert s.articulations() == []
    assert s.dropped_dofs == ["door"]


def test_a_source_whose_every_declared_joint_dropped_refuses_to_build():
    with pytest.raises(DroppedArticulation, match="door"):
        _standard_layout().run()


def test_a_source_that_declares_no_joint_is_still_a_rigid_prop():
    s = _RunStub([], {"l_0": Link("l_0", 0)})
    assert s.run() == {"rigid": True}
    assert s.dropped_dofs == []


def test_dropped_dofs_does_not_accumulate_across_calls():
    s = _standard_layout()
    s.articulations()
    s.articulations()
    assert s.dropped_dofs == ["door"]
