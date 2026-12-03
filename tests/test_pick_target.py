"""Target selection: `pick_target`'s handle preference and its size gate, and
`leaf_share` (does "articulates" mean a door opened, or a knob turned?)."""
from __future__ import annotations

import pytest

from simsure.refine.convert.roles import CLOSURE_RE, HANDLE_RE, HANDLE_SIZE_RATIO
from simsure.refine.convert.urdf import Articulation, Joint, Link
from simsure.refine.convert.build import Converter


class _Hull:
    def __init__(self, v):
        self.volume = v


class _Mesh:
    def __init__(self, v):
        self.convex_hull = _Hull(v)


class _Stub:
    """Enough Converter to score candidates: one articulation per named group."""

    pick_target = Converter.pick_target
    part_rank = Converter.part_rank
    group_rank = Converter.group_rank

    def __init__(self, groups: dict[str, tuple[str, float]],
                 ranks: dict[str, int] | None = None,
                 unbuildable: set[str] | None = None):
        # groups: terminal link name -> (part name, hull volume)
        # ranks:  terminal link name -> their priority_rank for that part
        # unbuildable: terminal link names whose leaf cannot carry mass (every part
        #   degenerate and `thicken` off). The real `_buildable_target` decides this
        #   from baked geometry, which these volume-only stubs cannot express. Here it
        #   is an input, so that what is tested is `pick_target` yielding to it.
        self.unbuildable = frozenset(unbuildable or ())
        self.part_meta, self._vol, self._parts = {}, {}, {}
        self.links, self.joints, self.notes = {}, [], []
        ranks = ranks or {}
        for i, (link, (name, vol)) in enumerate(groups.items()):
            self.part_meta[i] = {"name": name}
            if link in ranks:
                self.part_meta[i]["priority_rank"] = ranks[link]
            self._vol[i] = vol
            self._parts[link] = [i]
            self.links[link] = Link(name=link, mesh_part=i)
        self.arts = [
            Articulation([Joint(f"j_{link}", "revolute", "base", link,
                                None, None, 0.0, 1.0)])
            for link in groups]

    def mesh(self, p):
        return _Mesh(self._vol[p])

    def _subtree_parts(self, link):
        return self._parts[link]

    def _buildable_target(self, art) -> bool:
        return art.terminal.child not in self.unbuildable

    def choose(self) -> str:
        return self.pick_target(self.arts).terminal.child


def test_the_handle_size_gate_suppresses_an_oversized_mismatch():
    s = _Stub({"knob": ("Control Knob", 0.0002137),
               "door": ("Front Door", 0.03647)})
    assert s.choose() == "door"
    assert any("handle preference suppressed" in n for n in s.notes)

    chest = _Stub({"handle": ("Right Handle", 1.0), "lid": ("Chest Lid", 224.0)})
    assert chest.choose() == "lid"

    audit = _Stub({"knob": ("Control Knob", 1.0), "door": ("Front Door", 100.0)})
    audit.choose()
    assert "100x smaller" in next(n for n in audit.notes if "suppressed" in n)


def test_the_gate_is_exactly_the_documented_ratio():
    """Both sides of the boundary, plus the two fallbacks."""
    inside = _Stub({"h": ("Handle", 1.0), "big": ("Panel", HANDLE_SIZE_RATIO)})
    assert inside.choose() == "h"
    outside = _Stub({"h": ("Handle", 1.0),
                     "big": ("Panel", HANDLE_SIZE_RATIO + 0.01)})
    assert outside.choose() == "big"

    faucet = _Stub({"handle": ("Faucet Handle", 10.0), "spout": ("Spout", 17.0)})
    assert faucet.choose() == "handle", "1.7x is inside the comparability gate"

    none = _Stub({"a": ("Panel", 1.0), "b": ("Body Shell", 5.0)})
    assert none.choose() == "b"
    assert any("no handle part" in n for n in none.notes)

    both = _Stub({"small": ("Pull Handle", 1.0), "large": ("Grip Handle", 1.5)})
    assert both.choose() == "large"


def test_priority_rank_is_a_tiebreak_only_and_survives_bad_values():
    """Their affordance prior orders candidates it does not choose."""
    tie = _Stub({"left": ("Left Door", 2.0), "right": ("Right Door", 2.0)},
                ranks={"left": 7, "right": 1})
    assert tie.choose() == "right"

    size = _Stub({"knob": ("Small Panel", 0.001), "door": ("Front Door", 10.0)},
                 ranks={"knob": 1, "door": 10})
    assert size.choose() == "door"

    bad = _Stub({"a": ("Left Door", 2.0), "b": ("Right Door", 2.0)},
                ranks={"a": "not-a-rank", "b": 4})
    assert bad.choose() == "b"


def test_the_handle_vocabulary_covers_pull_points_and_excludes_pulleys():
    for name in ("Safety Lever", "Locking Latch", "Crank Arm", "Top Hook", "Handgrip"):
        s = _Stub({"h": (name, 1.0), "body": ("Body Shell", 1.4)})
        assert s.choose() == "h", f"{name!r} not read as a handle"

    pulley = _Stub({"pulley": ("Pulley Wheel", 1.0), "lid": ("Lid", 1.2)})
    assert pulley.choose() == "lid"
    assert any("no handle part" in n for n in pulley.notes)


# --- the free-spinner demotion, and the build it must never cost -------------------
def test_the_free_spinner_demotion_and_the_three_limits_on_it():
    """An asset gets ONE tested joint."""
    s = _Stub({"wheel": ("Rear Right Wheel", 10.0), "window": ("Side Window", 1.0)})
    assert s.choose() == "window"
    assert any("free-spinning groups excluded" in n for n in s.notes)

    allspin = _Stub({"a": ("Front Wheel", 2.0), "b": ("Rear Wheel", 1.0)})
    assert allspin.choose() == "a"
    assert not any("free-spinning" in n for n in allspin.notes)

    unbuildable = _Stub(
        {"wheel": ("Front Right Wheel", 10.0), "window": ("Left Side Window", 1.0)},
        unbuildable={"window"})
    assert unbuildable.choose() == "wheel"
    assert any("KEPT as target candidates" in n for n in unbuildable.notes)

    knob = _Stub({"knob": ("Control Knob", 5.0), "spout": ("Spout", 4.0)})
    knob.choose()
    assert not any("free-spinning" in n for n in knob.notes)


# --- leaf_share: the moving part's role, not its size --------------------------------
class _ShareStub:
    """Enough Converter to exercise leaf_share: part names and hull volumes."""

    leaf_share = Converter.leaf_share

    def __init__(self, leaf_parts, names, vols):
        self.part_meta = {p: {"name": n} for p, n in names.items()}
        self._vols, self._leaf = vols, leaf_parts
        self.links = {f"l{p}": Link(name=f"l{p}", mesh_part=p) for p in names}
        self.joints: list[Joint] = []
        self.notes: list[str] = []

    def mesh(self, p):
        return _Mesh(self._vols[p]) if p in self._vols else None

    def _subtree_parts(self, link):
        return list(self._leaf)

    def share(self):
        return self.leaf_share(Articulation([Joint("j", "revolute", "a", "b",
                                                   None, None, 0.0, 1.0)]))


# The Microwave's `Door Handle` (5.10 %, no door part) and the Washing Machine's thin
# `Front Door` (0.79 %) are the pair that rules out any size-only threshold.
@pytest.mark.parametrize("leaf,names,vols,role,frac_lt", [
    ([3, 0], {1: "Chest Body", 3: "Swivel Pull Ring", 0: "Pull Ring Ornament"},
     {1: 119506.0, 3: 184.8, 0: 27.6}, "fitting", 0.01),
    ([2], {1: "Microwave Body", 2: "Door Handle"}, {1: 94.6, 2: 5.1}, "fitting", None),
    ([2], {1: "Washer Body", 2: "Front Door"}, {1: 99.21, 2: 0.79}, "closure", 0.01),
    ([2], {1: "Body", 2: "part_2"}, {1: 90.0, 2: 10.0}, "unknown", None),
], ids=["pull_ring", "door_handle", "front_door", "unnamed"])
def test_leaf_role_is_read_from_the_part_names_not_its_size(leaf, names, vols, role,
                                                            frac_lt):
    got = _ShareStub(leaf, names, vols).share()
    assert got["leaf_role"] == role
    if frac_lt is not None:
        assert got["leaf_volume_frac"] < frac_lt
    if names.get(2) == "Door Handle":
        assert got["leaf_volume_frac"] > 0.05, "it does clear a 5 % size cutoff"


def test_the_evidence_is_recorded_so_a_verdict_can_be_audited():
    got = _ShareStub([2, 3], {1: "Body", 2: "Cabinet Door", 3: "Door Handle"},
                     {1: 90.0, 2: 9.0, 3: 1.0}).share()
    assert got["leaf_role"] == "closure"
    assert got["leaf_role_evidence"]["closure"] == ["Cabinet Door"]
    assert got["leaf_role_evidence"]["handle"] == ["Door Handle"]


def test_the_vocabularies_overlap_on_door_handle_and_the_handle_reading_wins():
    assert CLOSURE_RE.search("Door Handle") and HANDLE_RE.search("Door Handle")
    for good in ("Front Door", "Chest Lid", "Top Drawer", "Access Hatch",
                 "Rear Tailgate", "Side Window"):
        assert CLOSURE_RE.search(good), good
    for bad in ("Swivel Pull Ring", "Control Knob", "Grip Pad", "Body", "Leg"):
        assert not CLOSURE_RE.search(bad), bad
