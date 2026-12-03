"""Final steps (`refine.finalize`) rules: the hull-merge fallback (merged ships unless it fails a gate the
unmerged passes), the re-segment rule (only where the drawer box is its own
static part), and the apply driver's plan/overlay helpers."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from simsure import config
from simsure.refine import finalize as A
from simsure.refine.hull_merge import fallback_pick
from simsure.refine.interior_repair import box_modelled, reseg_candidates
from simsure.refine.convert.build import BuildLog

OK = {"accepted": True, "ship_tier": "verified_articulated", "failed_all": [],
      "failed_gates": [], "static_failed": [], "movable": ["j_target", "j_1"]}


def test_merge_ships_when_no_new_failure():
    assert fallback_pick(OK, dict(OK))[0] == "merged"
    # both fail the same gate: merged still ships (no gate fails merged only)
    bad = {**OK, "accepted": False, "failed_gates": ["G7"], "failed_all": ["mesh_hygiene"]}
    assert fallback_pick(bad, dict(bad))[0] == "merged"
    # merged fixes a gate: merged ships
    assert fallback_pick(bad, OK)[0] == "merged"


def test_merge_falls_back():
    m = {**OK, "accepted": False, "failure": "will_not_open", "failed_gates": ["A8b"]}
    assert fallback_pick(OK, m) == ("unmerged", "merged not accepted (will_not_open)")
    bad_u = {**OK, "accepted": False, "failed_gates": ["G7"]}
    bad_m = {**OK, "accepted": False, "failed_gates": ["G7", "G2"]}
    p, why = fallback_pick(bad_u, bad_m)
    assert p == "unmerged" and "G2" in why
    # merged release had to weld a joint the unmerged keeps
    p, why = fallback_pick(OK, {**OK, "movable": ["j_target"]})
    assert p == "unmerged" and "j_1" in why
    assert fallback_pick(OK, {"error": "boom", "accepted": None})[0] == "unmerged"


def test_box_rule():
    box = {"class": "handle_only", "slot_parts": {"7": {}, "9": {}}, "slot_depth": 0.6,
           "slot_cover": 0.8, "sheet_parts": {"3": {"cov": 0.9, "area_frac": 0.2, "depth": 0.05}}}
    assert box_modelled(box)
    assert set(reseg_candidates(box)) == {"3", "7", "9"}      # front + box move together
    assert not box_modelled({**box, "slot_parts": {}})         # nothing modelled behind
    assert not box_modelled({**box, "slot_depth": 0.1})        # a rail, not a box
    assert not box_modelled({**box, "slot_parts": {"g12": {}}})  # unnamed: cannot move it
    # front_only re-segments the slot box too when one is there
    assert reseg_candidates({**box, "class": "front_only"}) == ["7", "9"]


def test_v8_record_fields():
    r = {"key": "uniphys__UP_1", "id": "uniphys/UP_1", "source": "uniphys",
         "released_dir": "/x/objects/uniphys/UP_1", "steps": ["interior", "hull_merge"],
         "joints": [], "welded": [{"joint": "j_target", "reason": "front_only", "step": "interior"}],
         "lids": [{"joint": "j_1", "lid_modes": ["joint"], "why": "detached test failed"}],
         "hull_merge": {"pick": "merged", "why": "ok", "unmerged": {}, "merged": {}},
         "old_verdict": {"ship_tier": "verified_articulated"},
         "new_verdict": {"ship_tier": "verified_rigid", "d2": "x"},
         "verdict_change": "verified_articulated->verified_rigid"}
    o = A.v8_record(r)
    assert set(A.OVERLAY_KEYS) <= set(o)
    assert o["lid_modes"] == ["joint"] and o["lids"] == [] and len(o["lids_not_detached"]) == 1
    assert "unmerged" not in o["hull_merge"]
    assert o["frame_recompute"] is False
    assert any("front_only" in x for x in o["flip_reasons"])


def test_s9_floor_on_built_model(tmp_path):
    """A slide under the probe's floor ON THE BUILT MODEL (5 % of the leaf's geom-AABB
    extent along the axis) is raised to it; one above is left as declared."""
    mujoco = pytest.importorskip("mujoco")
    from simsure.refine.convert import build
    from simsure.sim import probe_scenes as PS
    xml = """<mujoco><worldbody><body name="base"><geom type="box" size="0.2 0.2 0.2"/>
<body name="lid" pos="0 0 0.25"><joint name="j_target" type="slide" axis="0 0 1" range="0 0.004"/>
<geom type="box" size="0.1 0.1 0.05"/></body>
<body name="tray" pos="0.3 0 0"><joint name="j_1" type="slide" axis="1 0 0" range="0 0.05"/>
<geom type="box" size="0.05 0.1 0.01"/></body></body></worldbody></mujoco>"""
    (tmp_path / "model.xml").write_text(xml)
    c = object.__new__(build.Converter)
    c.log = BuildLog()
    c.out, c.notes, c.range_floored_probe = tmp_path, [], None
    c.extra_joints = [{"joint": "j_1", "range": [0.0, 0.05]}]
    model, hi = c._raise_to_probe_floor(xml, "slide", 0.0, 0.004)
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "model.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    floor = PS.degenerate_floor(m, d, {"jtype": "slide", "jid": 0})
    assert abs(floor - 0.005) < 1e-9                       # 5 % of the 10 cm lid
    assert m.jnt_range[0][1] >= floor and abs(hi - m.jnt_range[0][1]) < 1e-6
    assert m.jnt_range[1][1] == pytest.approx(0.05)         # above its floor: kept
    assert set(c.range_floored_probe) == {"j_target"}


def test_d5_pick_lid_exempt():
    assert config.load().v8.d5_lid_exempt is False          # default off
    flagged = {j: {"joint": j, "reasons": ["wrong_motion"]}
               for j in ("j_target", "j_1", "j_2", "j_3", "j_gone")}
    with config.overrides({"v8.d5_lid_exempt": True}):
        d5, reask, exempt, vflag = A.d5_pick(flagged, welded={"j_3"},
                                             present={"j_target", "j_1", "j_2", "j_3"},
                                             range_changed={"j_1"}, rebuilt_leaf=set(),
                                             lid_joints={"j_target", "j_1"}, source="uniphys")
    assert set(d5) == {"j_2"} and vflag == {}
    assert [r["joint"] for r in reask] == ["j_1"]           # re-ask wins over the exemption
    assert exempt == [{"joint": "j_target", "why": "lid_detached_pass",
                       "vlm_reasons": ["wrong_motion"]}]
    assert "d5_exempt" in A.OVERLAY_KEYS and "vlm_flag" in A.OVERLAY_KEYS


def test_d5_reask_second_pass():
    """A range-changed flagged joint follows its re-ask: still flagged -> weld (UniPhys) or
    `vlm_flag` (PM/PXV); cleared -> kept unflagged; range differs from the judged model or
    not judged -> `vlm_reask`."""
    flagged = {j: {"reasons": ["wrong_motion"]} for j in ("j_1", "j_2", "j_3", "j_4")}
    reask = {"j_1": {"still_flagged": True, "reasons": ["into_body"], "confidence": 5,
                     "range_new": [0.0, 0.01]},
             "j_2": {"still_flagged": False, "range_new": [0.0, 0.02]},
             "j_3": {"still_flagged": True, "range_new": [0.0, 0.5]}}
    ranges = {"j_1": [0.0, 0.01], "j_2": [0.0, 0.02], "j_3": [0.0, 0.03], "j_4": [0, 1]}
    kw = dict(welded=set(), present=set(ranges), range_changed={"j_1", "j_2", "j_3", "j_4"},
              rebuilt_leaf=set(), lid_joints=set(), reask=reask, ranges=ranges)
    d5, ra, _, vflag = A.d5_pick(flagged, source="uniphys", **kw)
    assert d5 == {"j_1": {"reasons": ["into_body"], "confidence": 5, "reask": "still_flagged"}}
    assert {r["joint"]: bool(r.get("stale")) for r in ra} == {"j_3": True, "j_4": False}
    d5, ra, _, vflag = A.d5_pick(flagged, source="physxverse", **kw)
    assert d5 == {} and vflag["j_1"]["reask"] == "still_flagged" and "j_2" not in vflag
    assert vflag["j_4"]["reask"] == "pending"


def test_s9_floor_on_finished_dir(tmp_path):
    """The final S9 pass raises an under-floor slide in every model*.xml, skips a
    spinner, records it in convert_info, and is idempotent."""
    mujoco = pytest.importorskip("mujoco")
    from simsure.refine.convert import mjcf_edit
    xml = """<mujoco><worldbody><body name="base"><geom type="box" size="0.2 0.2 0.2"/>
<body name="lid" pos="0 0 0.25"><joint name="j_target" type="slide" axis="0 0 1" range="0 0.004"/>
<geom type="box" size="0.1 0.1 0.05"/></body>
<body name="knob" pos="0.3 0 0"><joint name="j_1" type="slide" axis="1 0 0" range="0 0.001"/>
<geom type="box" size="0.05 0.1 0.01"/></body></body></worldbody></mujoco>"""
    for f in ("model.xml", "model_noexclude.xml"):
        (tmp_path / f).write_text(xml)
    (tmp_path / "convert_info.json").write_text(json.dumps(
        {"multi_joint_build": {"joints": [{"joint": "j_1", "leaf_spinner": True}]}}))
    ch = mjcf_edit.raise_slides_to_probe_floor(tmp_path, stage="t")
    assert set(ch) == {"j_target"} and ch["j_target"]["to"][1] > 0.005
    for f in ("model.xml", "model_noexclude.xml"):
        m = mujoco.MjModel.from_xml_path(str(tmp_path / f))
        assert m.jnt_range[0][1] == pytest.approx(ch["j_target"]["to"][1], rel=1e-5)
        assert m.jnt_range[1][1] == pytest.approx(0.001)          # spinner: kept
    assert "range_floored_probe_t" in json.loads((tmp_path / "convert_info.json").read_text())
    assert mjcf_edit.raise_slides_to_probe_floor(tmp_path, stage="t") == {}


def _kept_model(d):
    """A tiny kept release model: an up-slide lid (j_target), a hinge (j_1, range widened
    by the converter), a welded j_2; convert_info as the converter writes it."""
    d.mkdir(parents=True)
    (d / "model.xml").write_text("""<mujoco><worldbody><body name="base">
<geom name="p0_vis" type="box" size="0.2 0.2 0.2"/>
<body name="lid" pos="0 0 0.25"><joint name="j_target" type="slide" axis="0 0 1" range="0 0.05"/>
<geom name="p1_c0" type="box" size="0.1 0.1 0.05"/></body>
<body name="door" pos="0.3 0 0"><joint name="j_1" type="hinge" axis="0 0 1" range="0 1.57"/>
<geom name="p2_c0" type="box" size="0.05 0.1 0.01"/></body></body></worldbody></mujoco>""")
    (d / "convert_info.json").write_text(json.dumps({
        "object_id": "abc", "object_name": "Lidded jar", "category": "jar",
        "target_joint": "j_target", "target_joint_type": "slide",
        "target_joint_range": [0, 0.05], "target_joint_declared_lower": 0.0,
        "target_joint_declared_upper": 0.05,
        "extra_joints": [{"joint": "j_1", "type": "hinge", "range": [0, 1.57]},
                         {"joint": "j_2", "type": "slide", "range": [0, 0.02]}],
        "notes": ["joint 1 declared range too small to open; widened (prior)"],
        "release": {"movable": ["j_target", "j_1"], "welded": {"j_2": "stuck"}},
        "part_geoms": {"base": ["p0_vis"], "lid": ["p1_c0"], "leaf": ["p2_c0"]}}))
    return d


def test_pseudo_asset_and_range_rule(tmp_path):
    """A kept model with no export dir: the pseudo asset.json carries the movable joints
    (world axis), the release's welded joints and the part names; the range audit reads
    the converter's widen note -> range rebuild, like a released asset."""
    pytest.importorskip("mujoco")
    md = _kept_model(tmp_path / "kept")
    a = A.pseudo_asset(md, "objaverse_art/abc", "objaverse_art", "articulated")
    js = {j["name"]: j for j in a["joints"]}
    assert js["j_target"]["type"] == "prismatic" and js["j_target"]["axis_obj"] == [0, 0, 1]
    assert js["j_target"]["verified"] and js["j_1"]["type"] == "revolute"
    assert js["j_2"]["verified"] is False and js["j_2"]["range"] == [0, 0.02]
    assert js["j_2"]["verified_reason"] == "welded at rest: stuck"
    assert {"name": "lid", "link": "lid"} in a["parts"]
    rk = A.range_kinds_of(a, md)
    assert "widened" in rk["j_1"]["kinds"] and rk["j_target"]["kinds"] == ["unchanged"]
    from simsure.refine.lids import detect as LDT
    sc = LDT.scan_asset(a, md / "model.xml", md)
    assert sc["n_up_prismatic"] == 1 and sc["joints"][0]["lid_part_names"] == ["lid"]


def test_d5_sources_switch():
    """D5 welds UniPhys flags only; a PM/PXV flag keeps its joint and is
    recorded as `vlm_flag`; the switch is `[v8] d5_sources` (`SIMSURE_V8_D5_SOURCES`)."""
    assert config.load().v8.d5_sources == ("uniphys",)
    flagged = {"j_1": {"reasons": ["wrong_motion"], "confidence": 4},
               "j_2": {"reasons": ["into_body"], "confidence": 5}}
    kw = dict(welded=set(), present={"j_1", "j_2"}, range_changed=set(), rebuilt_leaf=set(),
              lid_joints={"j_2"})
    d5, _, exempt, vflag = A.d5_pick(flagged, source="physxmobility", **kw)
    assert d5 == {} and exempt == []
    assert vflag == {"j_1": {"reasons": ["wrong_motion"], "confidence": 4},
                     "j_2": {"reasons": ["into_body"], "confidence": 5}}
    with config.overrides({"v8.d5_sources": ["uniphys", "physxmobility"],
                           "v8.d5_lid_exempt": True}):
        d5, _, exempt, vflag = A.d5_pick(flagged, source="physxmobility", **kw)
    assert set(d5) == {"j_1"} and [x["joint"] for x in exempt] == ["j_2"] and vflag == {}
    with config.overrides({"v8.d5_sources": ["uniphys", "physxmobility"]}):
        d5, _, exempt, _ = A.d5_pick(flagged, source="physxmobility", **kw)
    assert set(d5) == {"j_1", "j_2"} and exempt == []
    cfg = config.load(env={"SIMSURE_V8_D5_SOURCES": "uniphys,physxverse"})
    assert set(cfg.v8.d5_sources) == {"uniphys", "physxverse"}


def test_regress_cause_and_keep_released():
    """`keep_released` marks a regression by our steps, not code drift: the record then
    carries the input model, verdict and joints; the v8 candidate is kept aside."""
    assert config.load().v8.repairs == ()
    assert A.repair_kind("split+carve") == "split" and A.repair_kind("reseg+carve") == "reseg"
    reg = {"old_verdict": {"ship_tier": "verified_articulated"},
           "new_verdict": {"ship_tier": "unverified"}, "baseline": {"ship_tier": "unverified"}}
    assert A.regress_cause(reg) == "drift"
    reg["baseline"] = {"ship_tier": "verified_articulated"}
    assert A.regress_cause(reg) == "ours"
    e = {"joints_released": {"j_1": {"verified": True, "range": [0, 1], "frictionloss": 0.1}}}
    o = A.v8_record({**reg, "key": "k", "verdict_change": "x->y", "released_dir": "/rel/x",
                     "welded": [{"joint": "j_1", "reason": "front_only"}]}, e, "/out")
    assert o["keep_released"] == "regressed"
    assert o["model_dir"] == "/rel/x/sim/fixed_main" and o["welded"] == []
    assert o["new_verdict"] == reg["old_verdict"] and o["verdict_change"] == "same"
    assert o["joints"] == [{"name": "j_1", "status": "released", "verified": True,
                            "verified_reason": None, "released_verified": True,
                            "range": [0, 1], "frictionloss": 0.1}]
    assert o["v8_candidate"]["welded"][0]["reason"] == "front_only"
    assert o["v8_candidate"]["model_dir"] == "/out/models/k/sim/fixed_main"


def test_model_refs_missing(tmp_path):
    m = tmp_path / "fixed_main"
    (m / "meshes").mkdir(parents=True)
    (m / "meshes" / "a.obj").write_text("")
    (m / "model.xml").write_text('<mujoco><compiler meshdir="meshes" texturedir="meshes"/>'
                                 '<asset><mesh file="a.obj"/><texture file="t.png"/></asset></mujoco>')
    assert A.model_refs_missing(m) == ["model.xml:t.png"]
    (m / "meshes" / "t.png").write_text("")
    assert A.model_refs_missing(m) == []


def test_recovered_regress_keep():
    """A recovered asset is judged against its re-judge verdict: a regression by our steps
    keeps the input model with the recovered verdict; a failing recovered fallback counts
    as regressed."""
    rv = {"ship_tier": "verified_articulated", "accepted": True}
    r = {"key": "objaverse_art__abc", "id": "objaverse_art/abc", "source": "objaverse_art",
         "released_dir": "/kept/abc", "released_model": "/kept/abc",
         "old_verdict": {"ship_tier": "partial"}, "recovered_verdict": rv,
         "new_verdict": {"ship_tier": "partial", "accepted": False},
         "baseline": {"ship_tier": "verified_articulated"}, "verdict_change": "x",
         "welded": [{"joint": "j_1", "reason": "front_only"}]}
    assert A.change_kind(r) == "regressed" and A.regress_cause(r) == "ours"
    e = {"joints_released": {"j_1": {"verified": True, "range": [0, 1], "frictionloss": 0.1}}}
    o = A.v8_record(r, e)
    assert o["keep_released"] == "regressed" and o["model_dir"] == "/kept/abc"
    assert o["new_verdict"] == rv and o["recovered_verdict"] == rv
    fb = {**r, "recovered_verdict": {"ship_tier": "verified_rigid_fallback"}}
    assert A.change_kind(fb) == "regressed"
    assert A.change_kind({**fb, "new_verdict": {"ship_tier": "verified_rigid", "d2": "x"}}) \
        == "d2_rigid"
    ok = {**r, "new_verdict": {"ship_tier": "verified_articulated"}}
    assert A.change_kind(ok) == "same"


def test_load_joint_flags_both_shapes(tmp_path):
    """The release's per-asset `joint_flags.json` (every judged joint + re-ask) and the
    flag-row list read into the plan's `vlm` + `reask`."""
    assert A.load_joint_flags(None) == ([], {})
    rel = {"j_target": {"type": "revolute", "accept": True, "reasons": [], "confidence": 5,
                        "released": "movable"},
           "j_2": {"accept": False, "reasons": ["into_body"], "confidence": 4,
                   "reask": {"judged": False, "why": "joint missing"}},
           "j_1": {"accept": False, "reasons": ["wrong_motion"], "confidence": 3,
                   "reask": {"accept": False, "reasons": ["into_body"], "confidence": 5,
                             "range_old": [0, 1], "range_new": [0, 0.5], "why": "range"}},
           "j_3": {"accept": False, "reasons": ["low_confidence"], "confidence": 2,
                   "reask": {"accept": True, "reasons": [], "confidence": 4,
                             "range_new": [0, 2]}}}
    p = tmp_path / "joint_flags.json"
    p.write_text(json.dumps(rel))
    vlm, reask = A.load_joint_flags(p)
    assert [v["joint"] for v in vlm] == ["j_1", "j_2", "j_3"]
    assert vlm[0] == {"joint": "j_1", "reasons": ["wrong_motion"], "confidence": 3}
    assert reask == {"j_1": {"still_flagged": True, "reasons": ["into_body"], "confidence": 5,
                             "range_new": [0, 0.5]},
                     "j_3": {"still_flagged": False, "reasons": [], "confidence": 4,
                             "range_new": [0, 2]}}
    p.write_text(json.dumps([{"key": "x", "joint": "j_target", "reasons": ["low_confidence"],
                              "confidence": 3, "asset_dir": "/x"}]))
    assert A.load_joint_flags(p) == (
        [{"joint": "j_target", "reasons": ["low_confidence"], "confidence": 3}], {})


def test_entry_for_bare_model_dir(tmp_path):
    """A bare model dir: base = the model, joints from it,
    the range rule from its own convert_info; steps 2, 3, 7 planned at apply time."""
    pytest.importorskip("mujoco")
    md = _kept_model(tmp_path / "kept" / "abc")
    fl = tmp_path / "jf.json"
    fl.write_text(json.dumps({"j_1": {"accept": False, "reasons": ["wrong_motion"],
                                      "confidence": 4}}))
    e = A.entry_for(md, "uniphys", "abc", joint_flags=fl, arm="release_v6",
                    old={"ship_tier": "verified_articulated"})
    assert e["key"] == "uniphys__abc" and e["model_dir"] == e["dir"] == str(md)
    assert e["plan_at_apply"] and e["range"] is True and e["split"] == "articulated"
    assert e["joints_released"]["j_2"]["verified"] is False
    assert e["vlm"] == [{"joint": "j_1", "reasons": ["wrong_motion"], "confidence": 4}]
    assert "reask" not in e and e["old"]["ship_tier"] == "verified_articulated"
    assert A.released_model(e) == md
    assert A.released_model({"dir": "/r/x"}) == Path("/r/x/sim/fixed_main")
    assert A.entry_for(md, "uniphys", "abc", fresh=True)["range"] is False
    ci = json.loads((md / "convert_info.json").read_text())
    (md / "convert_info.json").write_text(json.dumps({**ci, "v8_apply": {"steps": []}}))
    with pytest.raises(ValueError, match="already applied"):
        A.entry_for(md, "uniphys", "abc")


def test_entry_for_export_dir(tmp_path):
    """An export dir: base = `sim/fixed_main`, the
    reference verdict and joints from `asset.json`."""
    pytest.importorskip("mujoco")
    d = tmp_path / "exp" / "v5" / "objects" / "uniphys" / "UP_1"
    _kept_model(d / "sim" / "fixed_main")
    a = A.pseudo_asset(d / "sim" / "fixed_main", "uniphys/UP_1", "uniphys", "articulated")
    a["source"]["object_id"] = "UP_1"
    good = {"ship_tier": "verified_articulated", "accepted": True, "failure": None}
    a.update(verdict=good, provenance={"release_arm": "release_v6"})
    (d / "asset.json").write_text(json.dumps(a))
    e = A.entry_for(d, "uniphys", "UP_1")
    assert e["dir"] == str(d) and "model_dir" not in e and e["plan_at_apply"]
    assert A.released_model(e) == d / "sim" / "fixed_main"
    assert e["old"]["ship_tier"] == "verified_articulated" and e["range"] is True
    assert e["joints_released"]["j_2"]["verified"] is False
    with pytest.raises(ValueError, match="not uniphys/UP_9"):
        A.entry_for(d, "uniphys", "UP_9")


def test_apply_one_writes_under_out_after_an_interior_step(tmp_path, monkeypatch):
    """`apply_one` writes its result under ``out`` even after step 3 (a local named `out`
    there once shadowed the output dir: UP_00009492 crashed in the equivalence run)."""
    pytest.importorskip("mujoco")
    from simsure.refine import hull_merge as HM
    from simsure.refine.convert import mjcf_edit
    from simsure.refine import interior_repair as IR
    md = _kept_model(tmp_path / "kept" / "abc")
    monkeypatch.setattr(IR, "repair_and_retest", lambda *a, **k: {
        "outcome": "welded", "attempts": [], "model_dir": str(md)})
    monkeypatch.setattr(mjcf_edit, "raise_slides_to_probe_floor", lambda *a, **k: {})
    monkeypatch.setattr(HM, "merge_hulls", lambda d: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(A, "_safe_retest", lambda *a, **k: {"error": "boom", "accepted": None})
    e = {"key": "uniphys__abc", "id": "uniphys/abc", "source": "uniphys", "arm": "release_v6",
         "dir": str(md), "model_dir": str(md), "old": {}, "range": False,
         "friction_joints": [], "interior": [{"joint": "j_1", "class": "front_only"}],
         "vlm": [], "lid": None}
    r = A.apply_one(e, tmp_path / "out", run="t")
    assert r["outcome"] == "retest_error" and r["steps"][0] == "interior"
    assert r["interior"][0]["outcome"] == "welded" and r["run"] == "t"
    got = json.loads((tmp_path / "out" / "results" / "uniphys__abc.json").read_text())
    assert got["outcome"] == "retest_error"
    assert not (tmp_path / "out" / "work" / "uniphys__abc").exists()


def test_rebuild_records_the_objaverse_prior_as_the_research_did(tmp_path, monkeypatch):
    """`rebuild` keeps the `_ova_prior` record field: `already` when the prior
    answers sit beside the stage, `missing` when not (never re-asked), None elsewhere."""
    from simsure.refine import finalize as V, friction as FS, multijoint as RMJ

    def fake_build(oid, arm, root, out, **kw):
        ship = Path(out) / "ship"
        ship.mkdir(parents=True)
        (ship / "model.xml").write_text("<mujoco/>")
        (ship / "convert_info.json").write_text("{}")
        return {"ship_dir": str(ship), "joints": []}
    monkeypatch.setattr(RMJ, "build", fake_build)
    monkeypatch.setattr(FS, "stamp_xml", lambda xml, conv, info: (xml, {"n": 0}))

    def run(source, with_prior, name):
        root = tmp_path / name / "src"
        (root / "o").mkdir(parents=True)
        if with_prior:
            (root / "o" / "object_prior.json").write_text(json.dumps({}))
        stage = lambda s, o, scratch: (root, "o", lambda *a: None)  # noqa: E731
        e = {"source": source, "object_id": "o", "arm": "release_v6"}
        return V.rebuild(e, tmp_path / name / "work", stage)["ova_prior"]

    assert run("objaverse_art", True, "a") == {"already": True}
    assert run("objaverse_art", False, "b") == {"missing": True}
    assert run("uniphys", True, "c") is None


def test_fresh_build_hull_merges_with_no_other_step(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from simsure.refine import hull_merge as HM
    from simsure.refine.convert import mjcf_edit
    md = _kept_model(tmp_path / "kept" / "abc")
    merged = []
    monkeypatch.setattr(A, "plan_at_apply", lambda e, src, work: {"touched": False})
    monkeypatch.setattr(mjcf_edit, "raise_slides_to_probe_floor", lambda *a, **k: {})
    monkeypatch.setattr(HM, "merge_hulls", lambda d: merged.append(d) or {"hulls_before": 3,
                                                                        "hulls_after": 2})
    monkeypatch.setattr(A, "_safe_retest", lambda *a, **k: {"error": "stop", "accepted": None})
    for fresh, split, outcome in ((False, None, "untouched"), (True, "rigid", "untouched"),
                                  (True, None, "retest_error")):
        e = A.entry_for(md, "uniphys", "abc", arm="release_v6", fresh=fresh, split=split)
        r = A.apply_one(e, tmp_path / f"out_{fresh}_{split}", run="t")
        assert r["outcome"] == outcome
    assert len(merged) == 1 and r["hull_merge"]["hulls_after"] == 2
