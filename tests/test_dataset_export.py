"""Dataset export (`simsure.dataset`): the v1 writer and its check, the corpus exporter, the
partgraph/URDF round trip, materials, neardup."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from simsure.core import criteria
from simsure.dataset import urdf
from tests.urdf_reader import parse_back, roots, world_frames



# --- the criteria ---------------------------------------------------------------------

#: every static gating check of the articulated profiles, passing
STATIC_OK = {c: "pass" for c in ("G2", "G3", "G4", "G7", "M1", "M2", "M5", "A1", "A7", "S1")}


def _static(loads=True, g3="pass", g7="pass"):
    return {"outcome": "loaded" if loads else "failed",
            "gates": {**STATIC_OK, "G3": g3, "G7": g7}}


def _dyn(rests=True, stable=True, opens=True, self_opens=False):
    return {"G1_floor_settle": {"rests": rests},
            "G6_stability": {"passed": stable},
            "I2_slip": {"passed": True},
            "A3_auto_actuation": {"auto_opens": self_opens, "stratum": None,
                                  "domain": None},
            "A6b_joint_dof": {"not_run": "A8b opened it"},
            "A8b_free_dof": {"articulates_free_dof": opens},
            "A5_isolation": {"passed": True}}


def test_a_clean_object_is_verified():
    v = criteria.judge(_static(), _dyn(), articulated=True)
    assert v.accepted and v.tier == "verified" and v.failure is None


def test_a_rigid_prop_is_not_asked_to_open():
    """Rigid props can never articulate; requiring it would fail all 5,254 of them."""
    v = criteria.judge(_static(), _dyn(opens=False), articulated=False)
    assert v.accepted, v.failed_all
    assert not criteria.judge(_static(), _dyn(opens=False), articulated=True).accepted


def test_headline_reason_is_the_most_upstream_one():
    """Headlines must be exclusive and summable, so the order is fixed, not incidental."""
    v = criteria.judge(_static(g3="fail"),
                       _dyn(rests=False, stable=False, opens=False), articulated=True)
    assert v.failure == "no_colliders"
    assert set(v.failed_all) == {"no_colliders", "does_not_settle", "unstable",
                                 "will_not_open"}
    # and the headline follows REASONS order, not dict order: with colliders present the
    # next-most-upstream reason takes over.
    assert criteria.judge(_static(), _dyn(rests=False, stable=False, opens=False),
                          articulated=True).failure == "does_not_settle"


def test_a_leaf_that_opens_by_itself_is_not_accepted():
    """A3 decides: a leaf that swings open under gravity alone is not accepted."""
    v = criteria.judge(_static(), _dyn(self_opens=True), articulated=True)
    assert not v.accepted and v.failure == "opens_by_itself" and v.tier == "partial"
    # a rigid object has no leaf to open: A3 is not asked
    assert criteria.judge(_static(), _dyn(self_opens=True), articulated=False).accepted


def test_a3_missing_is_not_measured_and_na_is_excused():
    d = _dyn()
    del d["A3_auto_actuation"]
    assert criteria.judge(_static(), d, articulated=True).failure == "not_measured"
    d["A3_auto_actuation"] = {"error": "RuntimeError: boom"}
    assert criteria.judge(_static(), d, articulated=True).failure == "not_measured"
    d["A3_auto_actuation"] = {"n/a": "A3 is not gated for profile X"}
    v = criteria.judge(_static(), d, articulated=True)
    assert v.accepted and "A3" in v.excused


def test_the_dof_union_reads_a6b_and_a8b():
    assert criteria.dof_union(_dyn()) is True
    assert criteria.dof_union(_dyn(opens=False)) is False
    assert criteria.dof_union({}) is None


def test_no_colliders_is_failed_but_wont_open_is_only_partial():
    assert criteria.judge(_static(g3="fail"), _dyn(), articulated=True).tier == "failed"
    assert criteria.judge(_static(), _dyn(opens=False),
                          articulated=True).tier == "partial"


def test_a_missing_record_is_no_record_not_a_failure():
    """An object missing from every arm's records is unmeasured, not bad."""
    v = criteria.judge(None, None, articulated=False)
    assert v.tier == "no_record" and v.failure == "no_record"


def test_a_gate_the_profile_excuses_is_not_a_failure():
    """G1/G6 that carry `n/a` (profile-excused) were never run and do not fail the
    object. Excused = not required, and the record says which criteria were excused."""
    na = {"profile": "Rigid-Mounted", "N5_contact": {"passed": True},
          "G1_floor_settle": {"n/a": "G1 is not gated for profile Rigid-Mounted"},
          "G6_stability": {"n/a": "G6 is not gated for profile Rigid-Mounted"}}
    v = criteria.judge(_static(), na, articulated=False)
    assert v.accepted and v.tier == "verified" and v.profile == "Rigid-Mounted"


def test_acceptance_is_every_gating_check_of_the_profile():
    """Release = profile gates. A diagnostic never rejects; any gating check
    can; a gating check with no answer is not_measured; NO_DECIDER is recorded."""
    v = criteria.judge(_static(), _dyn(), articulated=True)
    assert v.accepted and v.profile == "Articulated-Standing"
    assert set(v.undecided) == set(criteria.NO_DECIDER)
    s = _static()
    s["gates"]["M1"] = "fail"
    v = criteria.judge(s, _dyn(), articulated=True)
    assert not v.accepted and v.failed_gates == ["M1"] and v.failure == "bad_scale"
    s = _static()
    s["gates"]["G5"] = "fail"                                  # diagnostic
    assert criteria.judge(s, _dyn(), articulated=True).accepted
    d = _dyn(opens=False)
    d["A6b_joint_dof"] = {"verdict": "needs_more_than_k_max"}  # neither drive opens
    v = criteria.judge(_static(), d, articulated=True)
    assert not v.accepted and v.failed_gates == [criteria.OPENS_ID]
    assert v.failure == "will_not_open"
    d = _dyn()
    d["G6_stability"]["fatal"] = {"code": "nonfinite"}         # N1 reads the monitor
    v = criteria.judge(_static(), d, articulated=True)
    assert not v.accepted and "N1" in v.failed_gates
    d = _dyn()
    del d["I2_slip"]
    v = criteria.judge(_static(), d, articulated=True)
    assert v.failure == "not_measured" and v.unmeasured == ["I2"]


def test_opens_is_one_gate_the_union_of_a6b_and_a8b():
    """A6b and A8b are one 'opens' gate where a profile gates both (gated separately they
    reject objects that open only welded). Mounted gates A6b alone; the A6/A8 handle
    pulls never count."""
    welded_only = _dyn(opens=False)
    welded_only["A6b_joint_dof"] = {"verdict": "opens"}
    welded_only["A8_free_base"] = {"opened": False}            # diagnostic pull
    for prof in ("Articulated-Standing", "Articulated-Unposed"):
        d = {**welded_only, "profile": prof}
        v = criteria.judge(_static(), d, articulated=True)
        assert v.profile == prof and v.accepted, (prof, v.failed_gates)
    free_only = _dyn()
    free_only["A6b_joint_dof"] = {"verdict": "needs_more_than_k_max"}
    assert criteria.judge(_static(), free_only, articulated=True).accepted
    # no answer from either: not_measured under the joined ID
    d = _dyn()
    del d["A8b_free_dof"], d["A6b_joint_dof"]
    v = criteria.judge(_static(), d, articulated=True)
    assert v.unmeasured == [criteria.OPENS_ID] and v.failure == "not_measured"
    # Mounted: A6b alone, under its own ID; A8b is not asked
    d = {**_dyn(opens=False), "profile": "Articulated-Mounted",
         "A6b_joint_dof": {"verdict": "diverged"}}
    v = criteria.judge(_static(), d, articulated=True)
    assert not v.accepted and "A6b" in v.failed_gates
    assert criteria.OPENS_ID not in v.failed_gates
    d["A6b_joint_dof"] = {"verdict": "opens"}
    assert "A6b" not in criteria.judge(_static(), d, articulated=True).failed_gates
    assert [criteria.union_status(x) for x in
            (("fail", "pass"), ("fail", "unmeasured"), ("excused", "unmeasured"),
             ("excused", "excused"))] == ["pass", "fail", "unmeasured", "excused"]


def test_an_unanswered_gate_is_not_measured_not_does_not_settle():
    v = criteria.judge(_static(), {"G6_stability": {"passed": True}}, articulated=False)
    assert not v.accepted and v.tier == "partial"
    assert v.failure == "not_measured" and "does_not_settle" not in v.failed_all


def test_g7_alone_marks_the_object_as_noisily_decided():
    """0.9% of objects flip G7 across rungs that cannot touch a mesh. When G7 is the
    ONLY thing excluding an object, a re-export could legitimately move it."""
    v = criteria.judge(_static(g7="fail"), _dyn(), articulated=True)
    assert not v.accepted and v.failure == "mesh_hygiene"
    assert v.noisy_decided and v.noisy_gates == ["G7"]
    # and an object failing for a stable reason too is NOT noisily decided
    v2 = criteria.judge(_static(g7="fail"), _dyn(stable=False), articulated=True)
    assert not v2.noisy_decided


def test_dropping_the_noisy_gate_yields_a_reproducible_subset():
    v = criteria.judge(_static(g7="fail"), _dyn(), articulated=True,
                       gate_on_noisy=False)
    assert v.accepted and v.noisy_gates == ["G7"], "G7 still RECORDED, just not gating"


def test_articulation_never_reads_the_a6b_boolean_that_does_not_exist():
    """A6b carries a verdict string, not an `opens` boolean."""
    rec = {"A6b_joint_dof": {"verdict": "opens"}}
    assert criteria.dynamic_flags({**_dyn(opens=False), **rec})[2] is True


_GRAPH = {
    "parts": [{"index": 0, "body": "base", "link": "base",
               "visual": {"name": "p0_vis", "mesh": "meshes/p0_vis.obj",
                          "pos": [0, 0, 0], "quat": [1, 0, 0, 0]},
               "colliders": [{"name": "p0_c0", "mesh": "meshes/p0_c0.obj", "n_tris": 12,
                              "pos": [0, 0, 0], "quat": [1, 0, 0, 0]}],
               "mass_kg": 2.0},
              {"index": 1, "body": "leaf", "link": "leaf",
               "visual": {"name": "p1_vis", "mesh": "meshes/p1_vis.obj",
                          "pos": [0, 0, 0], "quat": [1, 0, 0, 0]},
               "colliders": [{"name": "p1_c0", "mesh": "meshes/p1_c0.obj", "n_tris": 8,
                              "pos": [0, 0, 0], "quat": [1, 0, 0, 0]},
                             {"name": "p1_c1", "mesh": "meshes/p1_c1.obj", "n_tris": 8,
                              "pos": [0, 0, 0], "quat": [1, 0, 0, 0]}],
               "mass_kg": 0.5}],
    "bodies": [{"name": "base", "parent": None, "link": "base",
                "pos": [0, 0, 0], "quat": [1, 0, 0, 0],
                "mass_kg": 2.0, "ipos": [0, 0, 0.1],
                "iquat": [1, 0, 0, 0], "inertia": [0.1, 0.2, 0.3]},
               {"name": "leaf", "parent": "base", "link": "leaf",
                "pos": [0.2, 0, 0.5], "quat": [1, 0, 0, 0],
                "mass_kg": 0.5, "ipos": [0.1, 0, 0],
                "iquat": [1, 0, 0, 0], "inertia": [0.01, 0.02, 0.03]}],
    "joints": [{"name": "hinge", "type": "revolute", "parent": "base", "child": "leaf",
                "parent_link": "base", "child_link": "leaf",
                "axis": [0, 0, 1], "pos_in_child": [0, 0, 0], "range": [0.0, 1.57],
                "rest_value": 0.0, "damping": 0.5, "frictionloss": 0.1}],
    "fixed_edges": [], "grounding": {"type": "free", "joint": "root"},
    "links": ["base", "leaf"],
    "n_parts": 2, "n_joints": 1, "n_colliders": 3, "n_links": 2, "total_mass_kg": 2.5,
}


_TET = ("v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\n"
        "f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n")


_QY45 = "0.923879533 0 0.382683432 0"


_QZ90 = "0.707106781 0 0 0.707106781"


_QX30 = "0.965925826 0.258819045 0 0"


def test_urdf_round_trips_the_tree_and_the_masses(tmp_path):
    urdf.emit(_GRAPH, tmp_path / "model.urdf", name="thing")
    back = parse_back(tmp_path / "model.urdf")
    assert back["name"] == "thing"
    assert set(back["links"]) == {"base", "leaf"}
    assert back["links"]["base"]["mass_kg"] == pytest.approx(2.0, abs=1e-9)
    assert back["links"]["leaf"]["mass_kg"] == pytest.approx(0.5, abs=1e-9)
    assert back["links"]["leaf"]["n_collision"] == 2
    j = back["joints"]["hinge"]
    assert (j["type"], j["parent"], j["child"]) == ("revolute", "base", "leaf")


def test_urdf_lists_what_it_cannot_express_instead_of_dropping_it(tmp_path):
    """A URDF that looks equivalent to the MJCF the gates ran against is a lie."""
    gaps = urdf.emit(_GRAPH, tmp_path / "model.urdf", name="thing")
    assert gaps["floating_base"] is True
    kinds = {g["what"] for g in gaps["dropped"]}
    assert "<contact><exclude> pairs" in kinds
    assert any("free joint" in k for k in kinds)
    assert any("effort" in k for k in kinds), "placeholder limits must be declared"
    assert (tmp_path / "urdf_gaps.json").exists()


def test_an_unlimited_hinge_becomes_continuous_not_a_broken_limit(tmp_path):
    g = json.loads(json.dumps(_GRAPH))
    g["joints"][0]["range"] = [None, None]
    urdf.emit(g, tmp_path / "model.urdf", name="thing")
    assert parse_back(tmp_path / "model.urdf")["joints"]["hinge"]["type"] \
        == "continuous"


def _write_converter_shaped_asset(d: Path, *, jnt_pos: str = "0 0 0") -> Path:
    """A 3-body MJCF in the converter's own shape, compiled by MuJoCo."""
    (d / "meshes").mkdir(parents=True, exist_ok=True)
    for n in ("p0_vis", "p0_c0", "p1_vis", "p1_c0"):
        (d / "meshes" / f"{n}.obj").write_text(_TET)
    (d / "model.xml").write_text(f"""<mujoco model="fixture">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <asset>
    <mesh name="p0_vis" file="p0_vis.obj"/><mesh name="p0_c0" file="p0_c0.obj"/>
    <mesh name="p1_vis" file="p1_vis.obj"/><mesh name="p1_c0" file="p1_c0.obj"/>
  </asset>
  <worldbody>
    <body name="base" pos="0 0 0.37">
      <geom name="p0_vis" type="mesh" mesh="p0_vis" contype="0" conaffinity="0"
            group="2" density="0" pos="0.01 0.02 0" quat="{_QY45}"/>
      <geom name="p0_c0" type="mesh" mesh="p0_c0" group="3" mass="2.0"
            pos="0.01 0.02 0" quat="{_QY45}"/>
      <body name="leaf" pos="0.21 0.05 0.53" quat="{_QZ90}">
        <joint name="j_target" type="hinge" pos="{jnt_pos}" axis="0 0 1"
               range="0 1.57" limited="true"/>
        <body name="leaf_m" pos="0.11 -0.02 0.03">
          <geom name="p1_vis" type="mesh" mesh="p1_vis" contype="0" conaffinity="0"
                group="2" density="0" pos="0 0.02 0" quat="{_QX30}"/>
          <geom name="p1_c0" type="mesh" mesh="p1_c0" group="3" mass="0.5"
                pos="0 0.02 0" quat="{_QX30}"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
    return d


@pytest.fixture
def compiled(tmp_path):
    from simsure.dataset.partgraph import extract
    d = _write_converter_shaped_asset(tmp_path / "asset")
    return d, extract(d)



def test_partgraph_keeps_every_frame_and_folds_the_jointless_body(compiled):
    d, g = compiled
    assert g["n_parts"] == 2 and g["n_joints"] == 1
    assert len(g["bodies"]) == 3 and g["n_links"] == 2
    by = {b["name"]: b for b in g["bodies"]}
    assert by["base"]["parent"] is None, "the world is not a body of this asset"
    # the jointless body folds into the link whose joint it hangs from
    assert by["leaf_m"]["link"] == "leaf" and by["leaf"]["link"] == "leaf"
    assert by["base"]["link"] == "base"
    # the body frames are exported
    assert by["leaf"]["pos"] == pytest.approx([0.21, 0.05, 0.53])
    assert by["leaf"]["quat"][0] == pytest.approx(0.707106781, abs=1e-6)
    j = g["joints"][0]
    assert j["pos_in_child"] == [0.0, 0.0, 0.0], "MuJoCo's jnt_pos, child-body frame"
    assert "origin" not in j, "that name meant a URDF <origin> and was written as one"
    p1 = next(p for p in g["parts"] if p["index"] == 1)
    # MuJoCo re-centres a mesh asset on its own centre of mass and compensates in
    # `geom_pos`, so this is NOT the authored `0 0 0.02` -- and the COMPILED value is the
    # one that has to be exported. What matters is that it is neither zero nor dropped.
    assert p1["visual"]["pos"] != [0.0, 0.0, 0.0]
    assert p1["visual"]["quat"] != [1.0, 0.0, 0.0, 0.0], "geom_quat is not dropped"
    assert p1["visual"]["name"] == "p1_vis"
    assert p1["link"] == "leaf"


def test_the_urdf_is_a_single_tree_with_every_link_reachable(compiled):
    """One root: a second root would hold every visual, every collider and the leaf's
    whole mass."""
    d, g = compiled
    urdf.emit(g, d / "model.urdf", name="fixture")
    back = parse_back(d / "model.urdf")
    assert roots(back) == ["base"], list(back["links"])
    assert set(world_frames(back)) == set(back["links"])
    assert set(back["links"]) == {"base", "leaf"}, "leaf_m is welded, not a link"


def test_the_folded_body_brings_its_mass_and_its_geometry_with_it(compiled):
    d, g = compiled
    gaps = urdf.emit(g, d / "model.urdf", name="fixture")
    back = parse_back(d / "model.urdf")
    assert back["links"]["leaf"]["mass_kg"] == pytest.approx(0.5, abs=1e-6)
    assert back["links"]["leaf"]["n_visual"] == 1
    assert back["links"]["leaf"]["n_collision"] == 1
    total = sum(l["mass_kg"] for l in back["links"].values())
    assert total == pytest.approx(g["total_mass_kg"], rel=1e-6)
    folded = [x for x in gaps["dropped"] if "welded" in x["what"]]
    assert folded and folded[0]["bodies"] == ["leaf_m"], "a folded body is declared"


def test_the_emitted_urdf_compiles_in_mujoco(compiled):
    """Emitting `leaf_m` behind a `fixed` joint instead of folding it would leave `leaf`
    -- a REVOLUTE link -- massless, and MuJoCo refuses that outright."""
    import mujoco
    d, g = compiled
    urdf.emit(g, d / "model.urdf", name="fixture")
    assets = {f.name: f.read_bytes() for f in (d / "meshes").glob("*")}
    m = mujoco.MjModel.from_xml_string((d / "model.urdf").read_text(), assets)
    assert m.njnt == 1


def test_rpy_survives_a_rotation_near_gimbal_lock():
    """Roll must not collapse into yaw near gimbal lock: a `|sin(pitch)| > 1 - 1e-9` cutoff
    is `cos(pitch) ~ 4.5e-5`, four orders of magnitude above the tolerance, and real
    exported geoms reach it."""
    import numpy as np
    for eps in (1e-3, 1e-5, 1e-7, 1e-10, 0.0):
        pitch = np.pi / 2 - eps
        R = (urdf.rpy_to_mat([0.0, 0.0, 0.3]) @ urdf.rpy_to_mat([0.0, pitch, 0.0])
             @ urdf.rpy_to_mat([0.4, 0.0, 0.0]))
        back = urdf.rpy_to_mat(urdf._mat_to_rpy(R))
        assert np.max(np.abs(back - R)) < 1e-9, (eps, np.max(np.abs(back - R)))


def test_rpy_survives_float_noise_at_gimbal_lock():
    """`cos(pitch) = 3e-12` with ~1e-15 noise from composing quats: reading roll off
    entries that small gives 2.3e-4 rad."""
    import numpy as np
    rng = np.random.default_rng(0)
    for cp in (3e-12, 1e-10, 1e-8, 1e-6):
        for _ in range(50):
            r, y = rng.uniform(-np.pi, np.pi, 2)
            R = urdf.rpy_to_mat([r, -np.pi / 2 + cp, y])
            R = R + rng.normal(0, 1e-15, (3, 3))
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt                                    # re-orthonormalised, still noisy
            back = urdf.rpy_to_mat(urdf._mat_to_rpy(R))
            assert np.max(np.abs(back - R)) < 1e-12, (cp, np.max(np.abs(back - R)))


def test_a_body_with_two_joints_is_refused_not_flattened():
    import copy
    g = copy.deepcopy(_GRAPH)
    g["joints"].append({**g["joints"][0], "name": "hinge2", "axis": [1, 0, 0]})
    with pytest.raises(ValueError, match="more than one joint"):
        urdf.link_frames(g)


def _write_named_object(obj: Path) -> Path:
    fm, cv = obj / "fixed" / "main", obj / "converted"
    shapes = {"p0": _TET, "p1": _TET.replace("v 0.1 0 0", "v 0.2 0 0")}
    fm_meshes = {"p0_vis": shapes["p0"], "p0_c0": _TET, "p1_vis": shapes["p1"],
                 "handle_col_1_0": _TET, "handle_bar": _TET, "handle_col_1_2": _TET}
    cv_meshes = {"p0": shapes["p0"], "p0_hull": _TET,
                 "handle_bar": shapes["p1"], "handle_bar_hull": _TET}
    for d, meshes in ((fm, fm_meshes), (cv, cv_meshes)):
        (d / "meshes").mkdir(parents=True, exist_ok=True)
        for n, s in meshes.items():
            (d / "meshes" / f"{n}.obj").write_text(s)

    def asset(ms):
        return "".join(f'<mesh name="{n}" file="{n}.obj"/>' for n in ms)

    vis = 'contype="0" conaffinity="0" group="2" density="0"'
    fm.joinpath("model.xml").write_text(f"""<mujoco model="f">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <asset>{asset(fm_meshes)}</asset>
  <worldbody><body name="base">
    <geom name="p0_vis" type="mesh" mesh="p0_vis" {vis}/>
    <geom name="p0_c0" type="mesh" mesh="p0_c0" group="3" mass="2.0"/>
    <body name="leaf" pos="0.3 0 0"><joint name="j" type="hinge" axis="0 0 1" range="0 1"/>
      <body name="leaf_m">
        <geom name="p1_vis" type="mesh" mesh="p1_vis" {vis}/>
        <geom name="handle_col_1_0" type="mesh" mesh="handle_col_1_0" group="3" mass="0.1"/>
        <geom name="handle_bar" type="mesh" mesh="handle_bar" group="3" mass="0.2"/>
        <geom name="handle_col_1_2" type="mesh" mesh="handle_col_1_2" group="3" mass="0.3"/>
      </body></body></body></worldbody></mujoco>""")
    hull = 'group="3" contype="0" conaffinity="0" density="0"'
    cv.joinpath("model.xml").write_text(f"""<mujoco model="f">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <asset>{asset(cv_meshes)}</asset>
  <worldbody><body name="base">
    <geom name="p0" type="mesh" mesh="p0" group="2" mass="2.0"/>
    <geom name="p0_hull" type="mesh" mesh="p0_hull" {hull}/>
    <body name="leaf" pos="0.3 0 0"><joint name="j" type="hinge" axis="0 0 1" range="0 1"/>
      <body name="leaf_m">
        <geom name="handle_bar" type="mesh" mesh="handle_bar" group="2" mass="0.6"/>
        <geom name="handle_bar_hull" type="mesh" mesh="handle_bar_hull" {hull}/>
      </body></body></body></worldbody></mujoco>""")
    return obj


def test_handle_hulls_belong_to_their_part_and_carry_its_mass(tmp_path):
    """Part 1's hulls are named `handle_col_1_*`/`handle_bar`; a pattern that reads only
    `p<N>_c<K>` would export part 1 with `colliders: []`, `mass_kg: 0` while its body
    weighs 0.6 kg."""
    from simsure.dataset.partgraph import extract_state
    g = extract_state(_write_named_object(tmp_path / "o"), "fixed/main")
    p1 = next(p for p in g["parts"] if p["index"] == 1)
    assert sorted(c["name"] for c in p1["colliders"]) == \
        ["handle_bar", "handle_col_1_0", "handle_col_1_2"]
    assert abs(p1["mass_kg"] - 0.6) < 1e-9
    assert g["unassigned_geoms"] == []


def test_the_visual_as_collider_state_has_parts_and_geometry(tmp_path):
    """`converted/` geoms are named `p<N>` / `p<N>_hull`; both must match, or the
    `converted/model.urdf` has no visual and no collision."""
    from simsure.dataset.partgraph import extract_state
    obj = _write_named_object(tmp_path / "o")
    g = extract_state(obj, "converted")
    assert g["unassigned_geoms"] == []
    assert {p["index"] for p in g["parts"]} == {0, 1}          # handle_bar -> part 1
    for p in g["parts"]:
        assert p["visual"] and len(p["colliders"]) == 1       # one geom, both roles
    assert abs(sum(p["mass_kg"] for p in g["parts"]) - 2.6) < 1e-9
    assert sorted(g["display_only_geoms"]) == ["handle_bar_hull", "p0_hull"]
    urdf.emit(g, obj / "converted" / "model.urdf", name="o")
    txt = (obj / "converted" / "model.urdf").read_text()
    assert txt.count("<collision") == 2 and txt.count("<visual") == 2


def test_v1_writes_meshes_urdf_and_joints_in_one_object_frame(tmp_path):
    """Built from the compiled MJCF only: parts/ equal the compiled visual geoms, the
    standard URDF places every mesh exactly and reproduces the joint, and the record's
    pivot is the MJCF anchor in the object frame."""
    import mujoco
    import numpy as np
    from simsure.dataset import corpus, v1
    d = _write_converter_shaped_asset(tmp_path / "asset")
    a = v1.write(d, tmp_path / "out" / "o", {"id": "t", "sim": {"fixed_main": d}})
    assert corpus.check(tmp_path / "out" / "o") == []
    assert [l["name"] for l in a["links"]] == ["base", "leaf"]           # leaf_m folded
    assert len(a["parts"]) == 2 and a["split"] == "articulated"
    m = mujoco.MjModel.from_xml_path(str(d / "model.xml"))
    dd = mujoco.MjData(m)
    mujoco.mj_forward(m, dd)
    c = np.asarray(a["frame"]["mjcf_world_aabb_centre"])
    j = next(j for j in a["joints"] if j["name"] == "j_target")
    assert np.allclose(j["pivot_obj"], dd.xanchor[0] - c, atol=1e-6)
    assert j["range_canonical"] == [0.0, 1.57] and j["built"] is True
    assert j["opening_sign_from"] == "farther_limit_from_rest"
    # the gate opened it the OTHER way (asset authored mid-range): + follows the gate
    b = v1.write(d, tmp_path / "out" / "r", {"id": "t", "sim": {"fixed_main": d},
                                             "joint_meta": {"j_target": {"gates": {
                                                 "open_drive": {"gate": "A6b",
                                                                "direction": "reversed",
                                                                "q_rest": 0.0}}}}})
    jr = next(j for j in b["joints"] if j["name"] == "j_target")
    assert jr["opening_sign_from"] == "probe:A6b:reversed"
    assert jr["to_source"]["sign"] == -1.0 and jr["range_canonical"] == [-1.57, 0.0]
    side = json.loads((tmp_path / "out" / "o" / "gate_input.json").read_text())
    assert set(side["visuals"]) == {"p0", "p1"}


def test_canonical_depth_x_yaws_every_output_and_records_it(tmp_path, monkeypatch):
    import mujoco
    import numpy as np
    from simsure.dataset import corpus, v1
    monkeypatch.setattr(v1, "_front_from_motion", lambda M, visuals: None)
    d = _write_converter_shaped_asset(tmp_path / "asset")
    plain = v1.write(d, tmp_path / "out" / "a", {"id": "t", "sim": {"fixed_main": d}})
    e = plain["frame"]["extent_m"]
    assert plain["frame"]["convention"] == "mjcf_world"
    a = v1.write(d, tmp_path / "out" / "b", {"id": "t", "sim": {"fixed_main": d},
                                             "canonical_depth_x": True})
    f = a["frame"]
    assert f["convention"] == "z_up_depth_x" and f["extent_m"][0] <= f["extent_m"][1]
    yawed = e[0] > e[1]
    assert f["yaw_applied_deg"] == (90.0 if yawed else 0.0)
    assert sorted(f["extent_m"][:2]) == sorted(e[:2])
    assert corpus.check(tmp_path / "out" / "b") == []
    # the joint pivot is the MJCF anchor through the recorded transform
    T = np.asarray(f["T_object_from_mjcf"])
    m = mujoco.MjModel.from_xml_path(str(d / "model.xml"))
    dd = mujoco.MjData(m)
    mujoco.mj_forward(m, dd)
    j = next(j for j in a["joints"] if j["name"] == "j_target")
    assert np.allclose(j["pivot_obj"], T[:3, :3] @ dd.xanchor[0] + T[:3, 3], atol=1e-6)
    assert np.allclose(j["axis_obj"], T[:3, :3] @ dd.xaxis[0], atol=1e-6)
    assert f["front_sign"] is None and f["front_sign_source"] == "none"   # no handle given
    assert f["depth_from"] == "shallower"

    # depth read off a drawer slide is the converter's X and is kept, even where the
    # shallower rule would turn it (near-square washers, fridges)
    info = d / "convert_info.json"
    old = json.loads(info.read_text()) if info.exists() else {}
    info.write_text(json.dumps({**old, "axes": {"depth_from": "slide"}}))
    s = v1.write(d, tmp_path / "out" / "c", {"id": "t", "sim": {"fixed_main": d},
                                             "canonical_depth_x": True})["frame"]
    assert s["depth_from"] == "slide" and s["yaw_applied_deg"] == 0.0
    assert s["extent_m"] == e
    assert corpus.check(tmp_path / "out" / "c") == []
    # the Artiverse ladder's part-role "convention" is not trusted (its yaw can leave
    # drawers on Y): the shallower rule decides
    info.write_text(json.dumps({**old, "axes": {"depth_from": "convention"}}))
    cv = v1.write(d, tmp_path / "out" / "d", {"id": "t", "sim": {"fixed_main": d},
                                              "canonical_depth_x": True})["frame"]
    assert cv["depth_from"] == "shallower" and cv["yaw_applied_deg"] == f["yaw_applied_deg"]
    assert cv["frame_version"] == v1.FRAME_VERSION


def test_tiny_moving_part_keeps_its_inertia_and_check_flags_a_zero_one(tmp_path):
    """Inertia is written with significant digits: a 36 mg UniPhys key (~2.6e-10 kg m^2)
    once rounded to 0 at 9 decimals and its URDF did not load. The release check flags a
    moving link whose inertia is zero."""
    import numpy as np
    from simsure.dataset import corpus, v1
    d = _square_cabinet(tmp_path / "asset", drawer_axis="0 1 0")
    xml = (d / "model.xml").read_text()
    (d / "model.xml").write_text(xml.replace('mesh="drawer" group="2" contype="0" conaffinity="0" mass="1"',
                                             'mesh="drawer" group="2" contype="0" conaffinity="0" mass="3.6e-9"'))
    o = tmp_path / "out" / "o"
    a = v1.write(d, o, {"id": "t", "sim": {"fixed_main": d}, "canonical_depth_x": True})
    link = next(l for l in a["links"] if l["name"] == "drawer")
    ev = np.linalg.eigvalsh(np.asarray(link["inertia_obj"]))
    assert 0 < ev.min() < 1e-9                      # would be 0 at 9 decimals
    assert corpus.check(o) == []
    link["inertia_obj"] = [[0.0] * 3 for _ in range(3)]
    (o / "asset.json").write_text(json.dumps(a))
    assert any("without mass/inertia" in p for p in corpus.check(o))


def test_urdf_gaps_list_what_the_mjcf_uses(tmp_path):
    """urdf_gaps.json names the MJCF features a URDF load runs without (it once shipped
    only a note): noslip and parent<->child contacts here, effort placeholders always."""
    from simsure.dataset import v1
    d = _square_cabinet(tmp_path / "asset", drawer_axis="0 1 0")
    xml = (d / "model.xml").read_text()
    (d / "model.xml").write_text(xml.replace(
        "<worldbody>", '<option noslip_iterations="10"><flag filterparent="disable"/></option>\n  <worldbody>', 1))
    o = tmp_path / "out" / "o"
    v1.write(d, o, {"id": "t", "sim": {"fixed_main": d}, "canonical_depth_x": True})
    what = " | ".join(g["what"] for g in json.loads((o / "urdf_gaps.json").read_text())["dropped"])
    assert "noslip_iterations=10" in what and "filterparent" in what and "effort" in what
    assert "exclude" not in what


def _square_cabinet(d: Path, *, drawer_axis: str, door: bool = False) -> Path:
    """A square-footprint cabinet (0.6 x 0.6 x 0.8 box) whose front faces +Y (MJCF): a
    drawer sliding out along `drawer_axis`, and optionally a vertical-hinge door on the
    same front. Square, so the shallower rule cannot tell depth (`depth_tie`)."""
    (d / "meshes").mkdir(parents=True, exist_ok=True)
    import trimesh
    for n, ext in (("body", (0.6, 0.6, 0.8)), ("drawer", (0.5, 0.04, 0.15)), ("door", (0.28, 0.02, 0.4))):
        trimesh.creation.box(ext).export(d / "meshes" / f"{n}.obj")
    door_xml = """
      <body name="door" pos="-0.28 0.31 0.15">
        <joint name="j_door" type="hinge" axis="0 0 1" range="0 1.57"/>
        <geom name="door_vis" type="mesh" mesh="door" group="2" contype="0" conaffinity="0" pos="0.14 0 0" mass="0.5"/>
      </body>""" if door else ""
    (d / "model.xml").write_text(f"""<mujoco model="cab">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <asset><mesh name="body" file="body.obj"/><mesh name="drawer" file="drawer.obj"/><mesh name="door" file="door.obj"/></asset>
  <worldbody>
    <body name="base" pos="0 0 0.4">
      <geom name="body_vis" type="mesh" mesh="body" group="2" contype="0" conaffinity="0" mass="5"/>
      <body name="drawer" pos="0 0.28 -0.2">
        <joint name="j_drawer" type="slide" axis="{drawer_axis}" range="0 0.3"/>
        <geom name="drawer_vis" type="mesh" mesh="drawer" group="2" contype="0" conaffinity="0" mass="1"/>
      </body>{door_xml}
    </body>
  </worldbody>
</mujoco>
""")
    return d


@pytest.mark.parametrize("door", [False, True])
def test_depth_and_front_come_from_the_moving_parts(tmp_path, door):
    """Square cabinet, drawer (and door) opening toward +Y in the MJCF: depth ends on X
    with the front at -X (frame_version 2), the drawer's axis_obj is -X, and the release
    check still passes. The shallower rule could only flip a coin here."""
    import numpy as np
    from simsure.dataset import corpus, v1
    d = _square_cabinet(tmp_path / "asset", drawer_axis="0 1 0", door=door)
    o = tmp_path / "out" / "o"
    a = v1.write(d, o, {"id": "t", "sim": {"fixed_main": d}, "canonical_depth_x": True})
    f = a["frame"]
    assert f["depth_from"] == "motion" and f["front_sign"] == -1 and f["yaw_applied_deg"] == 90.0
    assert f["front_sign_source"] == f"motion:{2 if door else 1} joints"
    assert f["depth_tie"] is True and f["frame_version"] == 2
    j = next(j for j in a["joints"] if j["name"] == "j_drawer")
    assert np.allclose(j["axis_obj"], [-1, 0, 0], atol=1e-6)
    assert corpus.check(o) == []
    # the same cabinet facing -X needs no turn; facing +X turns 180
    for ax, yaw in (("-1 0 0", 0.0), ("1 0 0", 180.0)):
        d2 = _square_cabinet(tmp_path / f"a{yaw}", drawer_axis=ax)
        b = v1.write(d2, tmp_path / "out" / f"o{yaw}", {"id": "t", "sim": {"fixed_main": d2}, "canonical_depth_x": True})
        assert b["frame"]["yaw_applied_deg"] == yaw
        jb = next(j for j in b["joints"] if j["name"] == "j_drawer")
        assert np.allclose(jb["axis_obj"], [-1, 0, 0], atol=1e-6)
        assert corpus.check(tmp_path / "out" / f"o{yaw}") == []


@pytest.mark.parametrize("depth_x", [False, True])
def test_v1_a_slide_pivot_is_its_moving_parts_centre_not_the_source_anchor(tmp_path, depth_x):
    """A slide's anchor moves nothing, so sources leave it anywhere (clean_v1: 24 of 34
    off the part). The record puts it at the moving link's visual AABB centre, through the
    same depth-X yaw as the mesh, and the URDF still lands every mesh and reproduces that
    pivot (release check)."""
    import numpy as np
    import trimesh
    from simsure.dataset import corpus, v1
    d = _write_converter_shaped_asset(tmp_path / "asset", jnt_pos="0.4 -0.3 0.2")
    xml = (d / "model.xml").read_text()
    (d / "model.xml").write_text(xml.replace('type="hinge"', 'type="slide"').replace(
        'range="0 1.57"', 'range="0 0.2"'))
    o = tmp_path / "out" / "o"
    a = v1.write(d, o, {"id": "t", "sim": {"fixed_main": d}, "canonical_depth_x": depth_x})
    assert corpus.check(o) == []
    j = next(j for j in a["joints"] if j["name"] == "j_target")
    leaf = next(l for l in a["links"] if l["name"] == j["child_link"])
    want = trimesh.load(o / leaf["mesh"], force="mesh").bounds.mean(0)
    assert j["type"] == "prismatic" and np.allclose(j["pivot_obj"], want, atol=1e-6)
    assert np.allclose(leaf["frame_origin_obj"], want, atol=1e-6)


def test_v1_uvs_are_the_source_files_not_mujocos_flipped_ones(tmp_path):
    """MuJoCo flips v on OBJ load; writing the compiled texcoords back would mirror every
    textured object."""
    import numpy as np
    from PIL import Image
    from simsure.dataset import corpus, v1
    d = tmp_path / "a"
    (d / "meshes").mkdir(parents=True)
    Image.new("RGB", (4, 4), (200, 30, 30)).save(d / "meshes" / "tex.png")
    (d / "meshes" / "p0_vis.obj").write_text(
        "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\n"
        "vt 0.1 0.2\nvt 0.9 0.3\nvt 0.2 0.7\nvt 0.6 0.05\n"
        "f 1/1 2/2 3/3\nf 1/1 2/2 4/4\nf 1/1 3/3 4/4\nf 2/2 3/3 4/4\n")
    (d / "model.xml").write_text(
        '<mujoco><compiler meshdir="meshes" texturedir="meshes"/><asset>'
        '<texture name="t" type="2d" file="tex.png"/><material name="m" texture="t"/>'
        '<mesh name="p0_vis" file="p0_vis.obj"/></asset><worldbody><body name="base">'
        '<freejoint/><geom name="p0_vis" type="mesh" mesh="p0_vis" group="2" material="m"/>'
        '</body></worldbody></mujoco>')
    v1.write(d, tmp_path / "out" / "o", {"id": "t", "sim": {"fixed_main": d}})
    out = tmp_path / "out" / "o"
    got = np.sort(corpus._obj_vt(out / "parts" / "p0.obj")[:, 1])
    assert np.allclose(got, sorted([0.2, 0.3, 0.7, 0.05]), atol=1e-6), got
    assert corpus.check(out) == []


def test_corpus_v6_ships_the_multi_joint_ship_model_with_per_joint_verdicts(tmp_path):
    """A corpus object whose dyn record kept a ship model ships THAT model (every
    joint movable), each joint carrying its own perjoint verdict; without one it ships
    the static tier's kept model; with neither it is an index row only."""
    import shutil
    from simsure.dataset import corpus, v1
    from simsure.core.arms import RELEASE_ARM
    d = _write_converter_shaped_asset(tmp_path / "asset")
    ship = tmp_path / "_ships" / "o1"
    shutil.copytree(d, ship / "ship")
    arm = RELEASE_ARM
    st = {"arms": {arm: {"outcome": "loaded", "gates": {"G3": "pass", "G7": "pass"},
                         "kept_model": str(d), "profile": "Articulated-Free"}}}
    dy = {"arms": {arm: {"articulated": True, "perjoint": {
        "n_joints": 2, "kept_ship": str(ship),
        "joints": [{"joint": "j_target", "articulates": True, "source_name": "door",
                    "outcome": "opened"}]}}}}
    oid, sd, meta = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert sd == ship / "ship"
    assert meta["verdict_extra"]["model"].startswith("every joint movable")
    assert meta["joint_meta"]["j_target"]["verified"] is True
    a = v1.write(sd, tmp_path / "out" / "o1", meta)
    assert corpus.check(tmp_path / "out" / "o1") == []
    j = next(x for x in a["joints"] if x["name"] == "j_target")
    assert j["verified"] is True

    # the variant's collider signature always differs: info, verdict kept;
    # a broken target mapping voids it
    row = dy["arms"][arm]["perjoint"]["joints"][0]
    row["problems"] = ["geoms differ (2 vs 3)", "group masses differ"]
    _, sd1, meta1 = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert meta1["joint_meta"]["j_target"]["verified"] is True
    assert meta1["joint_meta"]["j_target"]["gates"]["variant_consistency_legacy"]
    row["problems"].append("variant target joint not found in the shipped model")
    _, sd1, meta1 = corpus.make("o1", "physxverse", st, dy, nested=False)
    a1 = v1.write(sd1, tmp_path / "out" / "o1b", meta1)
    j = next(x for x in a1["joints"] if x["name"] == "j_target")
    assert j["verified"] is None
    assert j["verified_reason"] == "target joint mapping to the shipped model is broken"
    assert j["gates"]["articulates_on_gated_model"] is True
    dy["arms"][arm]["perjoint"]["joints"][0].pop("problems")

    dy["arms"][arm]["perjoint"].pop("kept_ship")         # no ship: the static keep
    _, sd2, meta2 = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert sd2 == d and "welded" in meta2["verdict_extra"]["model"]
    st["arms"][arm]["kept_model"] = str(tmp_path / "gone")
    with pytest.raises(corpus.NotBuilt):
        corpus.make("o1", "physxverse", st, dy, nested=False)


def test_corpus_v6_ships_the_release_model_and_lists_welded_joints(tmp_path):
    import os
    import shutil
    from simsure.dataset import corpus, v1
    from simsure.core.arms import RELEASE_ARM
    d = _write_converter_shaped_asset(tmp_path / "asset")
    ship = tmp_path / "_ships" / "o1"
    shutil.copytree(d, ship / "ship")
    (ship / "release").mkdir()
    shutil.copy(d / "model.xml", ship / "release" / "model.xml")
    for f in ("convert_info.json", "record.json"):
        if (d / f).exists():
            shutil.copy(d / f, ship / "release" / f)
    os.symlink("../ship/meshes", ship / "release" / "meshes")
    arm = RELEASE_ARM
    sa = {"outcome": "loaded", "gates": {"G3": "pass", "G7": "pass"},
          "kept_model": str(d), "profile": "Articulated-Free"}
    rows = [{"joint": "j_target", "articulates": True, "source_name": "door",
             "outcome": "opened"},
            {"joint": "j_1", "articulates": False, "source_name": "lid",
             "outcome": "stuck"}]
    rel = {"model_dir": str(ship / "release"), "movable": ["j_target"],
           "welded": {"j_1": "did not open on its view (outcome=stuck)"},
           "rigid": False, "target": "j_target", "tags": [], "n_joints": 2,
           "static": sa, "dynamic": {"articulated": True}}
    st = {"arms": {arm: sa}}
    dy = {"arms": {arm: {"articulated": True, "perjoint": {
        "n_joints": 2, "kept_ship": str(ship), "joints": rows, "release": rel}}}}
    _, sd, meta = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert sd == ship / "release" and meta["verdict"]["model"] == "release"
    assert meta["verdict_extra"]["release"]["welded"] == rel["welded"]
    a = v1.write(sd, tmp_path / "out" / "o1", meta)
    assert corpus.check(tmp_path / "out" / "o1") == []
    assert any((tmp_path / "out" / "o1" / "sim" / "fixed_main" / "meshes").iterdir())
    j = {x["name"]: x for x in a["joints"]}
    assert j["j_target"]["built"] and j["j_target"]["verified"] is True
    assert j["j_1"]["welded"] and not j["j_1"]["built"]
    assert j["j_1"]["verified"] is False
    assert j["j_1"]["verified_reason"].startswith("welded at rest: did not open")

    rel.update(movable=[], rigid=True, tags=["joints_failed"],
               welded={"j_target": "x", "j_1": "y"})
    _, _, meta = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert meta["verdict"]["tags"] == ["joints_failed"]
    assert meta["verdict_extra"]["model"].startswith("rigid") and not meta["joint_meta"]
    assert len(meta["welded_joints"]) == 2


def _export_args(out, *extra):
    """`simsure export` arguments (the run is replaced by a patched `corpus.items`)."""
    from simsure import cli
    return cli.build_parser().parse_args(["export", "run", "--source", "uniphys",
                                          "--out", str(out), *extra])


def test_no_release_arm_record_is_tier_no_record_as_the_summary_counts_it(tmp_path,
                                                                         monkeypatch):
    from simsure.dataset import corpus
    with pytest.raises(corpus.NoRecord):
        corpus.make("o1", "physxverse", {"arms": {}}, {}, nested=False)
    from simsure.core.arms import RELEASE_ARM
    with pytest.raises(corpus.NoRecord):     # errored before any result
        corpus.make("o1", "physxverse", {"arms": {RELEASE_ARM: {"outcome": "error",
                                                                  "err": "x"}}},
                       {}, nested=False)

    def make(it):
        raise corpus.NoRecord(it, "no S11 static record")
    monkeypatch.setattr(corpus, "items", lambda a: (["a"], make))
    assert corpus.export(_export_args(tmp_path)) == 0
    row = json.loads((tmp_path / "shards" / "shard_0000.jsonl").read_text())
    assert row["tier"] == "no_record" and row["failure"] == "no_record"
    # a resume does not write the no-build row again
    assert corpus.export(_export_args(tmp_path)) == 0
    assert len((tmp_path / "shards" / "shard_0000.jsonl").read_text().splitlines()) == 1


def test_an_unposed_object_carries_the_grounding_caveat(tmp_path, monkeypatch):
    """S11 `grounding_class == "unposed"` rows say they may be a tabletop object tested
    lying down; the known tabletop->loose ids (`GROUNDING_STRONG_IDS`) say it strongly."""
    from simsure.dataset import corpus
    from simsure.core.arms import RELEASE_ARM
    d = _write_converter_shaped_asset(tmp_path / "asset")
    ids = tmp_path / "strong.txt"
    ids.write_text("o1\n")
    monkeypatch.setitem(corpus.GROUNDING_STRONG_IDS, "physxverse", ids)
    monkeypatch.setattr(corpus, "_STRONG", {})
    arm = RELEASE_ARM
    st = {"arms": {arm: {"outcome": "loaded", "gates": {"G3": "pass"},
                         "kept_model": str(d), "profile": "Rigid-Free"}}}
    dy = {"arms": {arm: {"articulated": False, "grounding_class": "unposed"}}}
    _, _, meta = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert meta["verdict_extra"]["grounding_caveat"] == corpus.GROUNDING_CAVEAT
    assert meta["verdict_extra"]["grounding_caveat_strong"] is True
    _, _, meta = corpus.make("o2", "physxverse", st, dy, nested=False)
    assert "grounding_caveat_strong" not in meta["verdict_extra"]
    dy["arms"][arm]["grounding_class"] = "floor"
    _, _, meta = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert "grounding_caveat" not in meta["verdict_extra"]


def test_corpus_v6_model_root_reads_the_same_model_under_another_root(tmp_path, monkeypatch):
    """`--model-root FROM=TO` (e.g. a textured rebuild) reads every kept model
    under TO; a model missing there is NotBuilt, never a fallback to another model."""
    import shutil
    from simsure.dataset import corpus
    from simsure.core.arms import RELEASE_ARM
    d = _write_converter_shaped_asset(tmp_path / "a" / "static" / "o1")
    arm = RELEASE_ARM
    st = {"arms": {arm: {"outcome": "loaded", "gates": {"G3": "pass"},
                         "kept_model": str(d), "profile": "Rigid-Free"}}}
    dy = {"arms": {arm: {"articulated": False}}}
    monkeypatch.setattr(corpus, "MODEL_ROOTS", [(str(tmp_path / "a"), str(tmp_path / "b"))])
    with pytest.raises(corpus.NotBuilt, match="--model-root"):
        corpus.make("o1", "physxverse", st, dy, nested=False)
    shutil.copytree(d, tmp_path / "b" / "static" / "o1")
    _, sd, meta = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert sd == tmp_path / "b" / "static" / "o1"
    assert meta["provenance"]["model_roots"] == [[str(tmp_path / "a"), str(tmp_path / "b")]]
    # a non-shipped tier (judged no_record, model kept) keeps its ladder model
    rec = type("V", (), {"as_record": lambda self: {"tier": "no_record"}})()
    monkeypatch.setattr(corpus.criteria, "judge_object", lambda *a, **k: rec)
    _, sd, meta = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert sd == d and "model_roots" not in meta["provenance"]
    # judged no_record with nothing kept (run time budget): no_record, not failed
    st["arms"][arm]["kept_model"] = None
    with pytest.raises(corpus.NoRecord):
        corpus.make("o1", "physxverse", st, dy, nested=False)


def test_part_colour_table_changes_only_the_listed_untextured_geoms(tmp_path, monkeypatch):
    """A part with no atlas whose source colour was dropped ships the
    table's colour. The kept model is untouched; the shipped model.xml differs from it only
    on the listed geom tags; parts/ carry the colour; provenance names the kept model."""
    import difflib
    from simsure.dataset import corpus, v1
    from simsure.core.arms import RELEASE_ARM
    d = _write_converter_shaped_asset(tmp_path / "asset")
    orig = (d / "model.xml").read_text()
    arm = RELEASE_ARM
    st = {"arms": {arm: {"outcome": "loaded", "gates": {"G3": "pass"},
                         "kept_model": str(d), "profile": "Rigid-Free"}}}
    dy = {"arms": {arm: {"articulated": False}}}
    monkeypatch.setattr(corpus, "PART_COLOURS", {"o1": {"1": [0.1, 0.2, 0.3], "9": [1, 1, 1]}})
    monkeypatch.setattr(corpus, "PART_COLOURS_FILE", ["t.json"])
    _, sd, meta = corpus.make("o1", "physxverse", st, dy, nested=False)
    assert sd != d and (d / "model.xml").read_text() == orig
    assert meta["verdict_extra"]["part_colours"] == {"table": "t.json", "applied": 1,
                                                     "atlas": 0, "missing": 1}
    assert meta["provenance"]["model_dir"] == str(d)
    out = tmp_path / "out" / "o1"
    v1.write(sd, out, meta)
    meta.pop("_after_write")()
    assert not sd.exists()
    new = (out / "sim" / "fixed_main" / "model.xml").read_text()
    changed = [l for l in difflib.unified_diff(orig.splitlines(), new.splitlines(), n=0)
               if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    assert changed and all("<geom" in l and 'name="p1_vis"' in l for l in changed)
    assert 'rgba="0.1 0.2 0.3' in changed[-1]
    kd = [l for m in (out / "parts").glob("*.mtl") for l in m.read_text().splitlines()
          if l.startswith("Kd 0.1 0.2 0.3")]
    assert kd


def test_an_index_row_keys_the_whole_object_id(tmp_path):
    """Artiverse ids are `<cat>/<src>/<id>`; prune and resume key on the whole id (the
    dir name alone, `<id>`, matched nothing)."""
    from simsure.dataset import corpus
    obj = tmp_path / "objects" / "artiverse" / "armoire" / "3dw" / "abc"
    a = {"split": "rigid", "parts": [], "links": [], "joints": [], "verdict": {},
         "total_mass_kg": 1.0}
    assert corpus._row(obj, a, tmp_path, "sha")["object_id"] == "armoire/3dw/abc"


def test_source_joints_read_the_sources_own_release_whatever_the_config_says(monkeypatch):
    """`[run] source` = physxverse; the PhysX-Mobility export must still stage from
    PhysX-Mobility (a default left all 1,879 objects 'not staged')."""
    from simsure import config
    from simsure.dataset import corpus
    from simsure.sources.physxmobility import fetch as pmf
    monkeypatch.setitem(config._overrides, "run.source", "physxverse")
    seen = []

    def is_staged(oid):
        seen.append(config.load().run.source)
        return False
    monkeypatch.setattr(pmf, "is_staged", is_staged)
    _, _, why = corpus._source_declared("physxmobility", "103996", "S11")
    assert seen == ["physxmobility"] and why == "source not staged locally"


def test_a_release_shard_stops_at_the_disk_floor_and_a_rerun_resumes(tmp_path, monkeypatch):
    """A shared disk keeps a free-space floor: under --min-free-gb a shard stops before the next
    object; a re-run with room writes only what is left."""
    import collections
    from simsure.dataset import corpus as R

    class NotBuilt(Exception):
        pass

    def make(it):
        raise NotBuilt(it, "test row")
    monkeypatch.setattr(R, "items", lambda a: (["a", "b", "c"], make))
    free = {"gb": 120.0}
    monkeypatch.setattr(R.shutil, "disk_usage", lambda p: collections.namedtuple(
        "U", "total used free")(0, 0, free["gb"] * 1e9))
    shard = tmp_path / "shards" / "shard_0000.jsonl"
    with pytest.raises(SystemExit) as e:          # exits: no index merge of a partial export
        R.export(_export_args(tmp_path, "--min-free-gb", "150"))
    assert e.value.code == 3
    assert shard.read_text() == ""
    free["gb"] = 1000.0
    assert R.export(_export_args(tmp_path, "--min-free-gb", "150")) == 0
    assert [json.loads(l)["object_id"] for l in shard.read_text().splitlines()] == \
        ["a", "b", "c"]


def test_rigid_fallback_ships_but_does_not_count_as_verified():
    """`verified_rigid_fallback` (every joint welded, tag `joints_failed`) ships
    with tier `verified` but no count calls it verified. Rows without `ship_tier` read tags."""
    from simsure.core import criteria as C
    old = {"tier": "verified", "split": "rigid",
           "verdict_extra": {"release": {"tags": ["joints_failed"]}}}
    assert C.row_ship_tier(old) == "verified_rigid_fallback"
    assert not C.counts_as_verified(old)
    assert not C.counts_as_verified({"tier": "verified", "ship_tier": "verified_rigid_fallback"})
    assert C.counts_as_verified({"tier": "verified", "split": "rigid"})
    assert C.row_ship_tier({"tier": "verified", "split": "articulated"}) == "verified_articulated"
    assert not C.counts_as_verified({"tier": "partial", "split": "rigid"})


def test_neardup_scores_a_copy_high_and_a_different_shape_low(tmp_path):
    """neardup: a re-sampled copy, its X mirror and a 90-degree yaw turn score near 1; a different
    shape scores low."""
    import numpy as np
    import trimesh
    from simsure.dataset import neardup as N

    def obj(name, mesh):
        d = tmp_path / name
        (d / "parts").mkdir(parents=True)
        mesh.export(d / "parts" / "p0.obj")
        (d / "asset.json").write_text(json.dumps({"parts": [{"mesh": "parts/p0.obj"}]}))
        return d

    box = trimesh.creation.box((0.4, 1.0, 0.8))
    box.apply_translation((0.3, 0, 0))
    a = obj("a", box)
    b = obj("b", box.copy().apply_transform(np.diag([-1, 1, 1, 1])))      # X mirror
    c = obj("c", trimesh.creation.icosphere(subdivisions=3, radius=0.5))
    # the same box turned 90 deg about Z (a GRScenes-style reused asset)
    d = obj("d", box.copy().apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 0, 1))))
    for k in "abcd":
        (tmp_path / f"{k}.txt").write_text(str(tmp_path / k) + "\n")
        N.main(["describe", "--dirs", str(tmp_path / f"{k}.txt"), "--out", str(tmp_path / f"{k}.npz")])
    N.main(["compare", "--test", str(tmp_path / "a.npz"),
            "--train", f"{tmp_path / 'b.npz'},{tmp_path / 'c.npz'},{tmp_path / 'd.npz'}",
            "--out", str(tmp_path / "p.jsonl")])
    r = json.loads((tmp_path / "p.jsonl").read_text().splitlines()[0])
    iou = dict(r["neighbours"])
    assert iou[str(tmp_path / "b")] > 0.9 and r["flag"]
    assert iou[str(tmp_path / "d")] > 0.9
    N.main(["refine", "--pairs", str(tmp_path / "p.jsonl"), "--out", str(tmp_path / "r.jsonl")])
    rr = json.loads((tmp_path / "r.jsonl").read_text().splitlines()[0])
    ch = {n: c for n, _, c in rr["neighbours"]}
    assert rr["verdict"] == "copy"
    assert ch[str(tmp_path / "d")] <= N.DUP_CHAMFER and ch[str(tmp_path / "c")] > N.HAND_CHAMFER
    assert iou[str(tmp_path / "c")] < 0.5

    # corpus dedup: box + mirror + turn = one mesh (exact copies), sphere another; the box
    # rescaled is a similar shape but not the same mesh; two different thin sticks (plain vs
    # a knob at one end) stay distinct under the stick rule (IoU < STRICT_IOU)
    obj("e", trimesh.creation.box((0.05, 0.05, 1.0)))
    knob = trimesh.creation.box((0.12, 0.12, 0.12))
    knob.apply_translation((0, 0, 0.44))
    obj("f", trimesh.util.concatenate([trimesh.creation.box((0.05, 0.05, 1.0)), knob]))
    obj("g", box.copy().apply_scale(1.3))
    (tmp_path / "all.txt").write_text("".join(f"{tmp_path / k}\n" for k in "abcdefg"))
    (tmp_path / "objects.tsv").write_text("".join(f"{tmp_path / k}\t{'x' if k < 'c' else 'y'}\t1\n" for k in "abcdefg"))
    cl = tmp_path / "cl"
    for s in (0, 1):
        N.main(["cloud", "--dirs", str(tmp_path / "all.txt"), "--out", str(cl / f"cloud_{s:03d}"), "--shard", str(s), "--of", "2"])
    for s in (0, 1):
        N.main(["corpus-pairs", "--clouds", str(cl), "--out", str(cl / f"pairs_{s:03d}.npz"), "--shard", str(s), "--of", "2"])
    # incremental: the same pairs from a first pass over a+c+e+b (shard 0 + first of shard 1)
    # plus a --new-from pass for the rest
    full = np.load(cl / "pairs_000.npz")
    one = tmp_path / "inc"
    one.mkdir()
    for f in cl.glob("cloud_*"):
        (one / f.name).symlink_to(f)
    N.main(["corpus-pairs", "--clouds", str(one), "--out", str(one / "pairs_000.npz"), "--new-from", "3"])
    inc = np.load(one / "pairs_000.npz")
    assert {(i, j) for i, j in zip(inc["i"], inc["j"])} == {(i, j) for i, j in zip(full["i"], full["j"]) if j >= 3}
    N.main(["corpus-refine", "--clouds", str(cl), "--out", str(cl / "chamfer_000.npz")])
    N.main(["corpus-count", "--clouds", str(cl), "--objects", str(tmp_path / "objects.tsv"), "--out", str(cl / "count")])
    t = json.loads((cl / "count.json").read_text())
    assert t["thin_sticks"] == 2
    assert t["exact"]["distinct_total"] == 5 and t["similar"]["distinct_total"] == 4
    assert t["exact"]["per_source"] == {"x": {"objects": 2, "distinct": 1}, "y": {"objects": 5, "distinct": 4}}


def test_friction_fields_follow_the_hull_order_and_the_part_names(tmp_path):
    """asset 2.2: links[].hull_friction is parallel to hulls/<link>_<k>.obj (the writer's
    order); a part's mu comes from its own colliders, its handle's only when it has no other."""
    from simsure.dataset import v1
    (tmp_path / "model.xml").write_text(_FRIC_XML)
    M = v1._Model(tmp_path)
    vis, hulls = v1.geom_roles(M.m)
    assert len(vis) == 2 and len(hulls) == 5
    per_link, part = v1.friction_fields(M, hulls)
    assert per_link == {"base": [0.7, 0.7], "door": [0.5, 1.2, 0.9]}
    assert part == {0: 0.7, 1: 0.5, 2: 0.9}
    assert v1.part_index("p1_vis") == 1 and v1.part_index("handle_bar") is None


_FRIC_XML = """<mujoco><asset><mesh name="t" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset>
<worldbody><body name="base">
  <geom name="p0_vis" type="mesh" mesh="t" group="2" contype="0" conaffinity="0"/>
  <geom name="p0_gsd0" type="mesh" mesh="t" friction="0.7 0.02 0.001"/>
  <geom name="p0_gsd1" type="mesh" mesh="t" friction="0.7 0.02 0.001"/>
  <body name="door" pos="1 0 0"><joint name="j" type="hinge" axis="0 0 1"/>
    <geom name="p1_vis" type="mesh" mesh="t" group="2" contype="0" conaffinity="0"/>
    <geom name="p1_gsd0" type="mesh" mesh="t" friction="0.5 0.02 0.001"/>
    <geom name="handle_col_1_0" type="mesh" mesh="t" friction="1.2 0.02 0.001"/>
    <geom name="handle_col_2_0" type="mesh" mesh="t" friction="0.9 0.02 0.001"/>
  </body></body></worldbody></mujoco>"""


def _release_out(tmp_path, *, v8: bool):
    """A `simsure refine --arm release` out dir as `refine.release.run` writes it: the
    picked arm's records + kept model (friction 1.0, 3 hulls), `model/` (stamped: friction
    0.6) and, with ``v8``, the v8 model (2 hulls: merged) + its v8 record."""
    import re
    import shutil
    out = tmp_path / "rel"
    kept = _write_converter_shaped_asset(out / "release_v6" / "kept" / "o1")
    shutil.copy(kept / "meshes" / "p0_c0.obj", kept / "meshes" / "p0_c1.obj")
    x = (kept / "model.xml").read_text()
    x = x.replace('<mesh name="p0_c0" file="p0_c0.obj"/>',
                  '<mesh name="p0_c0" file="p0_c0.obj"/><mesh name="p0_c1" file="p0_c1.obj"/>')
    x = x.replace('<geom name="p0_c0" type="mesh" mesh="p0_c0" group="3" mass="2.0"',
                  '<geom name="p0_c1" type="mesh" mesh="p0_c1" group="3" mass="0.1"/>\n'
                  '      <geom name="p0_c0" type="mesh" mesh="p0_c0" group="3" mass="2.0"')
    (kept / "model.xml").write_text(x)
    sa = {"outcome": "loaded", "gates": {"G3": "pass", "G7": "pass"},
          "kept_model": str(kept), "profile": "Articulated-Free"}
    (out / "release_v6" / "static.json").write_text(json.dumps(
        {"object_id": "o1", "arms": {"release_v6": sa}}))
    (out / "release_v6" / "dyn.json").write_text(json.dumps(
        {"object_id": "o1", "arms": {"release_v6": {"articulated": True}}}))
    model = out / "model"
    shutil.copytree(kept, model)
    stamped = re.sub(r'(<geom name="p\d_c\d"[^>]*?)( mass)', r'\1 friction="0.6 0.02 0.001"\2',
                     (model / "model.xml").read_text())
    (model / "model.xml").write_text(stamped)
    (model / "convert_info.json").write_text(json.dumps(
        {"friction_stamp": {"changed": 3, "rung": "release_v7 friction"}}))
    rec = {"source": "physxverse", "id": "o1", "arm": "release_v6", "outcome": "done",
           "steps": ["release_v6", "friction_stamp"], "model_dir": str(model),
           "v8": {"skipped": "not accepted"}}
    if v8:
        fm = out / "v8" / "models" / "physxverse__o1" / "sim" / "fixed_main"
        shutil.copytree(model, fm)
        x = re.sub(r'\s*<geom name="p0_c1"[^>]*/>', "", (fm / "model.xml").read_text())
        (fm / "model.xml").write_text(x.replace('<mesh name="p0_c1" file="p0_c1.obj"/>', ""))
        (fm / "meshes" / "p0_c1.obj").unlink()
        row = {"key": "physxverse__o1", "model_dir": str(fm), "steps": ["hull_merge"],
               "new_verdict": {"ship_tier": "verified_articulated", "accepted": True},
               "joints": [{"name": "j_target", "status": "movable", "verified": True}],
               "vlm_flag": {"j_target": {"reasons": ["low_confidence"]}},
               "lids": [], "lid_modes": ["joint"],
               "hull_merge": {"hulls_before": 3, "hulls_after": 2}}
        (out / "v8_record.json").write_text(json.dumps(row))
        rec.update(model_dir=str(fm), v8={"outcome": "done", "steps": ["hull_merge"],
                                          "keep_released": None})
    (out / "release.json").write_text(json.dumps(rec))
    return out, Path(rec["model_dir"])


@pytest.mark.parametrize("v8,batch", [(False, False), (True, False), (True, True)])
def test_export_of_a_release_out_dir_ships_the_pipelines_final_model(tmp_path, monkeypatch,
                                                                    v8, batch):
    import mujoco
    from simsure import cli
    from simsure.dataset import corpus, v1
    monkeypatch.setattr(corpus, "_source_declared", lambda *a: ([], {}, "not staged"))
    out, md = _release_out(tmp_path / "runs", v8=v8)
    exp = tmp_path / "exp"
    args = cli.build_parser().parse_args(["export", str(out.parent if batch else out),
                                          "--source", "physxverse",
                                          "--out", str(exp)])
    assert corpus.export(args) == 0
    obj = exp / "objects" / "physxverse" / "o1"
    a = json.loads((obj / "asset.json").read_text())
    _, hulls = v1.geom_roles(mujoco.MjModel.from_xml_path(str(md / "model.xml")))
    assert sum(len(L["hulls"]) for L in a["links"]) == len(hulls) == (2 if v8 else 3)
    assert {mu for L in a["links"] for mu in L["hull_friction"]} == {0.6}
    shipped = mujoco.MjModel.from_xml_path(str(obj / "sim" / "fixed_main" / "model.xml"))
    assert {round(float(shipped.geom_friction[g][0]), 3)
            for g in v1.geom_roles(shipped)[1]} == {0.6}
    # relative to the asset dir: an export never carries the exporter's absolute layout
    assert (obj / a["provenance"]["model_dir"]).resolve() == md.resolve()
    assert not Path(a["provenance"]["model_dir"]).is_absolute()
    assert a["provenance"]["friction_stamp"]["changed"] == 3
    j = next(x for x in a["joints"] if x["name"] == "j_target")
    if v8:
        assert a["provenance"]["v8"]["steps"] == ["hull_merge"]
        assert j["vlm_flag"] == {"reasons": ["low_confidence"]}
    else:
        assert "v8" not in a["provenance"] and "vlm_flag" not in j
