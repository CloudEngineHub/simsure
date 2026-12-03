"""Dynamic-tier wiring: A3 drift and creep defects, rescoring stored records, the probe
kwargs each repair turns on, the noslip flag, A6/A8 record compaction, profile `n/a`
gates and the per-joint sweep."""
from __future__ import annotations

import mujoco
import numpy as np

from simsure.verify.mujoco import freebase_probe
from simsure.sim import a3_settle
from simsure.core import readings
from simsure.verify.mujoco import dynamic
from simsure.core import arms, mjcf_text, readings as RD, thresholds as T
from simsure.core.arms import Repairs
from simsure.refine.convert import mjcf_edit


# --- A3: the drift is measured on everything and is a defect on every class ----

def _leaf_on_a_joint(joint: str, axis: str, damping: float = 0.0,
                     frictionloss: float = 0.0) -> mujoco.MjModel:
    """A carcass welded to the world with one unheld leaf. Nothing touches it, so any
    motion is gravity alone — the exact scene A3 scores."""
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="0.002"/>
      <worldbody>
        <body name="base" pos="0 0 1">
          <geom name="carcass" type="box" size="0.3 0.2 0.3" mass="20"/>
          <body name="leaf" pos="0.3 0 0">
            <joint name="j" type="{joint}" axis="{axis}" range="-1 1"
                   damping="{damping}" frictionloss="{frictionloss}"/>
            <geom name="front" type="box" size="0.01 0.2 0.3" pos="0.3 0 0" mass="2"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")


def _settle(model, **kw):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    return a3_settle._settle(model, d, **kw)


# --- A3 creep: the drift rate extrapolated past the settle window -----------------

def test_slow_drift_under_the_bar_is_caught_as_creep():
    # vertical slide, terminal speed m g / c = 19.6 / 1e5 ~ 0.2 mm/s:
    # ~2 mm at 10 s (under the 5 mm bar), ~12 mm by the 60 s horizon
    s = _settle(_leaf_on_a_joint("slide", "0 0 1", damping=1e5))
    assert not s["auto_opens"]
    assert s["max_joint_drift"] < T.AUTO_OPEN_SLIDE_M
    assert s["auto_opens_creep"] and s["creep_ratio"] > 1.0
    assert s["auto_opens_is_defect"]
    assert RD.a3_verdict(s)["defect"] is True


def test_held_joint_passes():
    # gravity does not load a vertical hinge; a slide held by static friction
    for m in (_leaf_on_a_joint("hinge", "0 0 1"),
              _leaf_on_a_joint("slide", "0 0 1", frictionloss=100.0)):
        m.opt.noslip_iterations = T.JOINT_NOSLIP_ITERATIONS
        s = _settle(m)
        assert not s["auto_opens"] and not s["auto_opens_creep"]
        assert s["creep_ratio"] < 0.1
        assert RD.a3_verdict(s)["defect"] is False


def test_creep_projection_is_clipped_to_the_joint_range():
    t = np.linspace(8, 10, 50)
    q = (0.01 * t)[:, None]                      # 0.01 rad/s, would reach 0.6 rad at 60 s
    r = readings.creep_reading(t, q, [0.0], [[-0.05, 0.05]], [0.087], [False], 10.0)
    assert r["creep_ratio"] == round(0.05 / 0.087, 3)   # stops at the limit: under the bar
    r = readings.creep_reading(t, q, [0.0], [[np.nan, np.nan]], [0.087], [False], 10.0)
    assert r["creep_ratio"] > 1.0
    r = readings.creep_reading(t, q, [0.0], [[np.nan, np.nan]], [0.087], [True], 10.0)
    assert r["creep_ratio"] == 0.0                   # exempt joints never count


def test_noslip_written_only_on_frictionloss_arms_with_the_flag(monkeypatch):
    xml = '<mujoco model="a">\n  <option><flag filterparent="disable"/></option>\n</mujoco>'
    on = arms.Repairs(frictionloss=True)
    off = arms.Repairs(frictionloss=False)
    monkeypatch.setenv("SIMSURE_REFINE_JOINT_NOSLIP", "0")
    assert mjcf_edit.noslip_option(xml, on) == xml                       # switched off
    monkeypatch.delenv("SIMSURE_REFINE_JOINT_NOSLIP", raising=False)     # default ON
    assert mjcf_edit.noslip_option(xml, off) == xml                      # no frictionloss rung
    out = mjcf_edit.noslip_option(xml, on)
    assert f'noslip_iterations="{T.JOINT_NOSLIP_ITERATIONS}"' in out
    m = mujoco.MjModel.from_xml_string(out)
    assert m.opt.noslip_iterations == T.JOINT_NOSLIP_ITERATIONS
    assert mjcf_text.with_noslip(out).count("noslip_iterations") == 1   # idempotent


def test_a_leaf_that_drifts_under_gravity_is_an_a3_defect_whatever_its_class():
    """The settle itself is covered in test_auto_open_gate; here the category reaches
    a class, and every class scores a drift as a defect."""
    for category, want in (("Cupboard", ("furniture-like", "furniture")),
                           ("Container", ("mechanism", "containers")),
                           ("Car", ("mechanism", "vehicles")),        # a wheel too
                           ("Door", ("mechanism", "architectural"))):
        assert RD.a3_class(category) == want, category
        assert readings.auto_open_is_defect(*want[:1], True, want[1]) is True
    s = _settle(_leaf_on_a_joint("slide", "0 0 1"), stratum="mechanism",
                domain="architectural")
    assert s["auto_opens"] and s["auto_opens_is_defect"]


# --- classifying: the two vocabularies are not the same strings ------------------

def test_every_sample_bucket_maps_into_the_taxonomy_and_an_unknown_one_scores_strictly():
    """`sample.py` names the bucket `furniture_like`; `readings.AUTO_OPEN_STRATA` holds
    `furniture-like`."""
    assert "furniture_like" not in readings.AUTO_OPEN_STRATA
    assert RD.BUCKET_STRATUM and RD.MECHANISM_BUCKETS, "nothing to translate"

    for bucket, stratum in RD.BUCKET_STRATUM.items():
        assert RD.a3_class(stratum=bucket) == (stratum, None)
    for bucket in RD.MECHANISM_BUCKETS:
        assert RD.a3_class(stratum=bucket) == ("mechanism", None)
    assert RD.a3_class(stratum="furniture_like")[0] in readings.AUTO_OPEN_STRATA

    # a bucket named by neither map is not evidence of a free pass; `None` is the strict
    # verdict — any drift is a defect
    assert RD.a3_class(stratum="a_bucket_that_does_not_exist") == (None, None)
    assert readings.auto_open_is_defect(None, True) is True

    # the category wins over the bucket, because only it has a domain
    assert RD.a3_class("Door", "mechanism_other") == ("mechanism", "architectural")

    # 29 % of the corpus reaches no WordNet anchor and gets a stratum with an EMPTY
    # domain from the keyword fallback. Nothing may depend on having one.
    st, dom = RD.a3_class("Architectural Structure")
    assert st is not None and dom is None
    assert readings.auto_open_is_defect(st, True, dom) is True


# --- rescoring a stored A3 record ------------------------------------------------

def test_a_stored_a3_record_is_rescored_by_the_live_policy_never_by_its_baked_flag():
    """`auto_opens` is a measurement; `auto_opens_is_defect` is a POLICY output."""
    # a record that classified itself: rescored False, and the baked flag is overturned
    for domain in ("vehicles", "containers"):
        a3 = {"auto_opens": True, "auto_opens_is_defect": False,
              "stratum": "mechanism", "domain": domain}
        assert RD.auto_open_defect(a3) is True, "the live policy, not the baked flag"
        v = RD.a3_verdict(a3)
        assert v["defect"] is True
        assert v["a3_rescored"] is False, "the record classified itself; nothing was guessed"
        assert v["baked"] is False and v["baked_disagrees"] is True

    # no class of its own: reconstructed from the sample bucket, which cannot supply a
    # `domain` at all, and the reconstruction is FLAGGED. It is how a future leaf-ROLE
    # gate gets its inputs; it just cannot change the verdict any more.
    assert RD.a3_verdict({"auto_opens": True}, "vehicle") == {
        "defect": True, "a3_rescored": True, "stratum": "mechanism",
        "domain": None, "baked": None, "baked_disagrees": False}
    for bucket in ("furniture_like", "vehicle"):
        assert RD.auto_open_defect({"auto_opens": True}, bucket) is True, (
            "since the exemption was retired the bucket cannot lower a verdict; it is "
            "still reconstructed and reported, because that is what makes the rescore "
            "auditable")

    # `_settle` writes `stratum: None` for an object it could not classify, and that None
    # is a DECISION. Falling through to the bucket there would hand a strict record a
    # lenient reclassification it never earned.
    v = RD.a3_verdict({"auto_opens": True, "stratum": None, "domain": None},
                           "vehicle")
    assert v["defect"] is True and v["a3_rescored"] is False

    # no drift is never a defect, and a missing or failed measurement is not a verdict
    assert RD.auto_open_defect({"auto_opens": False}, "furniture_like") is False
    assert RD.auto_open_defect(None, "furniture_like") is None
    assert RD.auto_open_defect({"error": "boom"}, "furniture_like") is None


# --- the repairs actually change what the probes do ----------------------------

def test_probe_kwargs_is_driven_by_the_repair_and_only_by_the_repair():
    # a new `Repairs` field with a probe-side meaning must not be silently ignored
    assert "joint_direction" in Repairs().__dict__
    top = arms.RELEASE_ARM
    assert arms.probe_kwargs(top) == {"try_both_directions": True}
    assert arms.probe_kwargs(f"{top}-joint_direction") == {"try_both_directions": False}
    assert arms.probe_kwargs("S0") == {"try_both_directions": False}

    # `light_leaf_scaling` and `low_pull` change the force and the pull point every
    # already-scored batch was measured at; no arm switches them on.
    for arm in (*arms.NAMED_ARMS, "prim_release"):
        kw = arms.probe_kwargs(arm)
        assert "light_leaf_scaling" not in kw and "low_pull" not in kw


def test_each_gate_receives_the_direction_flag(monkeypatch, tmp_path):
    from simsure.verify.mujoco import force_probe

    kw = arms.probe_kwargs(arms.RELEASE_ARM)

    seen = {}
    monkeypatch.setattr(force_probe, "probe", lambda asset_dir, **k: seen.update(k) or {})
    dynamic._compact_probe(tmp_path, kw)
    assert seen == {"try_both_directions": True}

    seen = {}
    monkeypatch.setattr(freebase_probe, "probe_freebase",
                        lambda asset_dir, **k: seen.update(k) or {})
    dynamic._compact_freebase(tmp_path, kw)
    assert seen == {"try_both_directions": True}

    # A6b gets the same direction flag as A6
    seen = {}
    monkeypatch.setattr(dynamic, "a6b_needed", lambda rec: True)
    monkeypatch.setattr(force_probe, "probe_dof", lambda asset_dir, **k: seen.update(k) or {})
    dynamic.run_drives(tmp_path, {}, lambda name, fn: name == "A6b_joint_dof" and fn(),
                       kw, handle=False)
    assert seen == {"try_both_directions": True}


# --- the compacted A8 record keeps what the retries produce ----------------------

def _full_a8() -> dict:
    """A record carrying every key `_compact_freebase` is expected to pass through,
    plus the ones it is expected to drop."""
    v = {k: f"<{k}>" for k in dynamic.A8_EXPECTED}
    v.update({f"primary_{k}": f"<primary_{k}>"
              for k in freebase_probe.PRIMARY_MIRROR})
    v.update({k: f"<{k}>" for k in dynamic.A8_DROP})
    return v


def test_compaction_keeps_every_expected_a8_field_and_mirrors_the_thrown_pull(
        monkeypatch, tmp_path):
    monkeypatch.setattr(freebase_probe, "probe_freebase", lambda *a, **k: _full_a8())
    out = dynamic._compact_freebase(tmp_path)

    for key in dynamic.A8_EXPECTED:
        assert out[key] == f"<{key}>", f"{key} was dropped by compaction"
    for key in dynamic.A8_DROP:
        assert key not in out, f"{key} is on the drop list and survived"
    for key in dynamic.A8_KEEP_PRIMARY:
        assert out[f"primary_{key}"] == f"<primary_{key}>"

    # the mirror is a whitelist: only A8_KEEP_PRIMARY, never the whole second copy
    mirrored = {k[len("primary_"):] for k in out if k.startswith("primary_")}
    assert mirrored == set(dynamic.A8_KEEP_PRIMARY)
    # a typo in the mirror list is invisible: the key would just read `None` on every
    # record
    assert set(dynamic.A8_KEEP_PRIMARY) < set(freebase_probe.PRIMARY_MIRROR)
    assert RD.DECIDING_AT_TOP_LEVEL == f"primary_{dynamic.A8_KEEP_PRIMARY[0]}"

    # the top level is a drop-list: a field the probe learns to emit reaches the record
    monkeypatch.setattr(freebase_probe, "probe_freebase",
                        lambda *a, **k: {**_full_a8(), "tau_ref": 1.53})
    assert dynamic._compact_freebase(tmp_path)["tau_ref"] == 1.53


def test_the_a6_record_drops_only_the_bulky_summary(monkeypatch, tmp_path):
    """A whitelist silently loses whatever the probe learns to measure next -- that is
    how `rim_arm_m` (the pull's moment arm) was lost for two corpus runs."""
    from simsure.verify.mujoco import force_probe
    monkeypatch.setattr(force_probe, "probe", lambda *a, **k: {
        "rim_arm_m": 0.004, "pull_point": "free_edge", "opened": False,
        "flip_recovered": True, "open_fraction_flipped": 0.98,
        "a_field_from_the_future": "<v>", "verifier": {"big": "x" * 1000}})
    out = dynamic._compact_probe(tmp_path)
    assert out["rim_arm_m"] == 0.004 and out["pull_point"] == "free_edge"
    assert out["flip_recovered"] is True and out["open_fraction_flipped"] == 0.98
    assert out["a_field_from_the_future"] == "<v>"
    assert "verifier" not in out


# --- floor_blocked, read off the deciding rollout at the top level ---------------

def _new(**kw) -> dict:
    """A record in the current layout: the deciding rollout at top level, the primary
    mirrored under `primary_*`."""
    base = {"opened": False, "leaf_on_floor_frac": 0.9, "floor_blocked": True,
            "range_too_small": False, "verdict_from": "probe_force",
            "primary_open_fraction": 0.0}
    base.update(kw)
    return base


def test_floor_blocked_is_read_off_the_deciding_rollout_and_refused_on_a_legacy_record():
    for src in ("probe_force", "retest", "alt_rest_pose"):
        assert RD.floor_blocked_verdict(_new(verdict_from=src)) is True
        assert RD.floor_blocked_verdict(
            _new(verdict_from=src, floor_blocked=False)) is False

    assert RD.floor_blocked_verdict(_new(
        verdict_from="retest",
        tip_retest={"opened": False, "leaf_on_floor_frac": 0.9,
                    "floor_blocked": True, "range_too_small": False})) is True

    # the degenerate-range false positive stays dropped
    assert RD.floor_blocked_verdict(_new(range_too_small=True)) is False

    legacy = _new(verdict_from="retest")
    legacy.pop("primary_open_fraction")
    assert RD.floor_blocked_verdict(legacy) is None


# --- a gate the PROFILE excludes is n/a: never a pass, never a fail --------------
#
# A wrong `n/a` converts a real toppling defect into a non-result, invisible in every
# downstream rate, so the profile must name the gate it excludes.

def test_run_asset_runs_the_profiles_gates_and_marks_the_rest_na_with_a_reason(
        monkeypatch, tmp_path):
    monkeypatch.setattr(dynamic, "profile_record", lambda *a, **k: {
        "profile": "Articulated-Fixed", "grounding_class": "mounted",
        "grounding_source": "vlm",
        "profile_gates": ["A3", "A4", "A6", "G2"]})           # no G1, G6, A8
    ran = []
    seen = {}
    from simsure.sim import floor_scene
    monkeypatch.setattr(floor_scene, "settle_on_floor",
                        lambda *a, **k: ran.append("G1") or {"rests": True})
    monkeypatch.setattr(freebase_probe, "stability_report",
                        lambda *a, **k: ran.append("G6") or {})
    monkeypatch.setattr(dynamic, "_compact_probe",
                        lambda *a, **k: ran.append("A6") or {})
    monkeypatch.setattr(dynamic, "_compact_freebase",
                        lambda *a, **k: ran.append("A8") or {})
    monkeypatch.setattr(a3_settle, "_settle",
                        lambda m, d, stratum=None, domain=None, **kw: seen.update(
                            stratum=stratum, domain=domain) or {"auto_opens": False})
    monkeypatch.setattr(a3_settle, "_sweep", lambda m, d: {})
    monkeypatch.setattr(mujoco.MjModel, "from_xml_path",
                        staticmethod(lambda p: _leaf_on_a_joint("hinge", "0 0 1")))

    rec = dynamic.run_asset(tmp_path, True, stratum="mechanism", domain="vehicles")
    assert ran == ["A6"], f"a gate outside the profile still ran: {ran}"
    for gate in ("G1_floor_settle", "G6_stability", "A8_free_base"):
        assert RD.gate_na(rec, gate), f"{gate} should be n/a"
        assert "Articulated-Fixed" in rec[gate]["n/a"]
    assert rec["profile"] == "Articulated-Fixed"
    assert rec["grounding_class"] == "mounted", "the pose axis is on every record"
    assert seen == {"stratum": "mechanism", "domain": "vehicles"}, \
        "the A3 class never reached _settle; the gate is not wired"


def test_todays_profiles_mark_nothing_na_so_no_published_number_moves(tmp_path):
    """The strict direction: a profile we cannot read is not a licence to mark gates `n/a`,
    which would turn an unreadable asset into a clean sheet."""
    from simsure.core import profiles
    rigid_only = ("G1_floor_settle", "G6_stability", "G2_A4_sweep")
    # The DEFAULT profiles, i.e. what every object gets while no VLM prior supplies a
    # grounding. Named via LEGACY_PROFILES rather than spelled, so the 2x3 restructure
    # cannot silently retarget this test at a profile nobody is actually scored under.
    for prof in (profiles.LEGACY_PROFILES["Rigid-Prop"],
                 profiles.LEGACY_PROFILES["Articulated-Free"]):
        gated = set(profiles.MEASURED[prof])
        for gate, attrs in RD.GATE_ATTRS.items():
            if prof.startswith("Rigid-") and gate not in rigid_only:
                continue        # a rigid prop never reaches the articulation gates
            assert set(attrs) & gated, f"{prof} would mark {gate} n/a"

    p = dynamic.profile_record(tmp_path / "nothing_here")
    assert p["profile"] is None and "profile_error" in p
    assert not p["profile_gates"], "an unreadable profile must gate nothing out"


# --- per JOINT: a different denominator, never the same table --------------------

def test_run_one_sweeps_multi_joint_objects_once_per_arm_with_no_cap(
        monkeypatch, tmp_path):
    from simsure.refine.convert import build
    from simsure.runner import dynamic_run
    from simsure.sources.physxverse import fetch
    from simsure.refine import multijoint

    seen: list = []

    def fake_perjoint(oid, arm, work, src_root, dataset=None, keep_as=None, **k):
        seen.append(arm)
        return {"n_joints": 3, "n_articulating": 1, "joints": []}

    class _Conv:
        info = {"name": "obj", "target_joint": "j", "category": "Cupboard",
                "n_articulations": 3}

        def run(self):
            return dict(self.info)

    monkeypatch.setattr(multijoint, "run_perjoint", fake_perjoint)
    monkeypatch.setattr(dynamic_run, "run_asset", lambda *a, **k: {})
    monkeypatch.setattr(dynamic_run, "profile_record", lambda *a, **k: {})
    monkeypatch.setattr(fetch, "fetch_object", lambda *a, **k: None)
    monkeypatch.setattr(build, "converter_for", lambda *a, **k: _Conv())

    r = dynamic_run.run_one("oid1", "furniture_like", tmp_path / "s1", ("X", "Y"))
    assert seen == ["X", "Y"] and r["arms"]["X"]["perjoint"]["n_joints"] == 3

    seen.clear()
    r = dynamic_run.run_one("oid1", "furniture_like", tmp_path / "s2", ("X",),
                            perjoint=False)
    assert not seen and "perjoint" not in r["arms"]["X"]

    for info in ({"name": "obj", "category": "Vase"},
                 {"name": "obj", "target_joint": "j", "n_articulations": 1}):
        monkeypatch.setattr(build, "converter_for",
                            lambda *a, i=info, **k: type("_C", (), {"run": lambda self: dict(i)})())
        seen.clear()
        dynamic_run.run_one("oid1", "rigid", tmp_path / "s3", ("X",))
        assert not seen, info


# --- the profile axis may not overrule the caller ---------------------------------

def test_a_profile_that_contradicts_the_caller_does_not_win(monkeypatch, tmp_path):
    from simsure.sim import floor_scene

    p = dynamic.profile_record(tmp_path, {"grounding": "freejoint"})
    assert p["grounding_class"] is None, "the pose axis read the converter's field"
    p = dynamic.profile_record(tmp_path, {"grounding_class": "mounted",
                                          "grounding_source": "vlm:claude"})
    assert p["grounding_class"] == "mounted"
    assert p["grounding_source"] == "vlm:claude"

    monkeypatch.setattr(dynamic, "profile_record", lambda *a, **k: {
        "profile": "Rigid-Prop", "profile_gates": ["G1", "G2", "G6", "M1"]})
    ran = []
    monkeypatch.setattr(floor_scene, "settle_on_floor", lambda *a, **k: {})
    monkeypatch.setattr(freebase_probe, "stability_report", lambda *a, **k: {})
    monkeypatch.setattr(dynamic, "_compact_probe",
                        lambda *a, **k: ran.append("A6") or {})
    monkeypatch.setattr(dynamic, "_compact_freebase",
                        lambda *a, **k: ran.append("A8") or {})
    monkeypatch.setattr(a3_settle, "_settle", lambda *a, **k: {"auto_opens": False})
    monkeypatch.setattr(a3_settle, "_sweep", lambda m, d: {})
    monkeypatch.setattr(mujoco.MjModel, "from_xml_path", staticmethod(
        lambda p: mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><body name='b'><geom size='.1'/></body>"
            "</worldbody></mujoco>")))

    rec = dynamic.run_asset(tmp_path, True)
    # A8 runs first and A6 only where it fails (`_compact_freebase` is stubbed to `{}`,
    # so it does): a profile contradicting the caller must not suppress the
    # articulation gates altogether.
    assert ran == ["A8", "A6"], "the articulation gates were skipped"
    assert rec["profile_disagrees_articulated"] == "Rigid-Prop"
