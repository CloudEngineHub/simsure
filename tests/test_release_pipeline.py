"""The composite release pipeline (`refine.release`): which arms run, which model ships,
the friction stamp, and when the v8 steps run. A fake backend stands in for the source
registry; the v8 steps are stubbed (they have their own tests and the equivalence run)."""
from __future__ import annotations

import json
from pathlib import Path

from simsure.refine import release as R

XML = """<mujoco><worldbody><body name="base">
<geom name="p0_c0" type="box" size="0.2 0.2 0.2" friction="1.0 0.02 0.001"/>
</body></worldbody></mujoco>"""


def _model(d: Path) -> Path:
    d.mkdir(parents=True)
    (d / "model.xml").write_text(XML)
    (d / "convert_info.json").write_text(json.dumps({"object_id": "x"}))
    return d


class Conv:
    part_meta = {"0": {"name": "Frame"}}

    def _friction_attr(self, p, static, is_handle):
        return ' friction="0.5 0.02 0.001" priority="1"'


class Backend:
    source, oid, stamped, stage_dir = "physxverse", "x", True, None

    def __init__(self, root: Path, accepted: dict):
        self.root, self.accepted, self.arms = root, accepted, []

    def refine_arm(self, arm, out, *, static_only=False):
        self.arms.append(arm)
        km = _model(self.root / "kept" / arm)
        ok = self.accepted[arm]
        v = {"tier": "verified" if ok else "failed", "accepted": ok,
             "failure": None if ok else "will_not_open",
             "ship_tier": "verified_rigid" if ok else "failed"}
        return ({"kept_model": str(km), "profile": "Rigid-Standing"}, {},
                {"arms": {arm: {"verdict": v}}})

    def converter(self, arm, work):
        assert arm == "release_v7"
        return Conv()

    def rebuild_stage(self, source, object_id, scratch):
        raise AssertionError("no rebuild in the composite")


def test_shipped_model_rule(tmp_path):
    rel = _model(tmp_path / "ships" / "release")
    ship = _model(tmp_path / "ships2" / "ship").parent
    kept = _model(tmp_path / "kept")
    da = {"perjoint": {"release": {"model_dir": str(rel), "rigid": False}, "kept_ship": str(ship)}}
    assert R.shipped_model({"kept_model": str(kept)}, da) == (rel, "release model")
    assert R.shipped_model({"kept_model": str(kept)}, {"perjoint": {"kept_ship": str(ship)}})[0] \
        == ship / "ship"
    assert R.shipped_model({"kept_model": str(kept)}, {}) == (kept, "kept model")
    md, why = R.shipped_model({}, {"perjoint": {"release": {"error": "boom"}}})
    assert md is None and "boom" in why


def test_fallback_only_when_main_fails_then_stamp(tmp_path, monkeypatch):
    from simsure.refine import finalize
    monkeypatch.setattr(finalize, "entry_for", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("v8 must not run on a static-only run")))
    be = Backend(tmp_path, {"release_v6": True, "prim_release": True})
    rec = R.run(be, tmp_path / "out", static_only=True)
    assert be.arms == ["release_v6"] and rec["arm"] == "release_v6"
    be = Backend(tmp_path / "b", {"release_v6": False, "prim_release": True})
    rec = R.run(be, tmp_path / "out2", static_only=True)
    assert be.arms == ["release_v6", "prim_release"]
    assert rec["arm"] == "prim_release" and rec["verdict"]["fallback_from"] == "release_v6"
    assert rec["steps"] == ["release_v6", "prim_release", "friction_stamp"]
    m = Path(rec["model_dir"])
    assert m == tmp_path / "out2" / "model"
    assert 'friction="0.5 0.02 0.001" priority="1"' in (m / "model.xml").read_text()
    ci = json.loads((m / "convert_info.json").read_text())
    assert ci["friction_stamp"]["changed"] == 1 and ci["friction_stamp"]["rung"] == R.STAMP_RUNG
    # the input kept model is never written
    assert 'friction="1.0' in (tmp_path / "b" / "kept" / "prim_release" / "model.xml").read_text()
    assert json.loads((tmp_path / "out2" / "release.json").read_text())["arm"] == "prim_release"


def test_v8_runs_on_accepted_and_keeps_stamped_model_on_regression(tmp_path, monkeypatch):
    from simsure.refine import finalize
    seen = {}

    def entry_for(model, src, oid, **kw):
        seen["entry"] = (model, src, oid, kw)
        return {"key": "physxverse__x"}

    def apply_one(e, out, *, stage=None, **kw):
        seen["stage"] = stage
        return {"key": "physxverse__x", "outcome": "done", "steps": ["hull_merge"]}

    monkeypatch.setattr(finalize, "entry_for", entry_for)
    monkeypatch.setattr(finalize, "apply_one", apply_one)
    monkeypatch.setattr(finalize, "v8_record", lambda r, e, out: {
        "model_dir": str(Path(out) / "models" / "physxverse__x" / "sim" / "fixed_main"),
        "new_verdict": {"ship_tier": "verified_rigid", "accepted": True}})
    be = Backend(tmp_path, {"release_v6": True, "prim_release": True})
    rec = R.run(be, tmp_path / "out", joint_flags=Path("jf.json"))
    model, src, oid, kw = seen["entry"]
    assert model == tmp_path / "out" / "model" and kw["fresh"] is True
    assert kw["arm"] == "release_v6" and kw["joint_flags"] == Path("jf.json")
    assert kw["old"]["ship_tier"] == "verified_rigid" and seen["stage"] == be.rebuild_stage
    assert rec["model_dir"].endswith("models/physxverse__x/sim/fixed_main")
    monkeypatch.setattr(finalize, "v8_record", lambda r, e, out: {
        "model_dir": "/released", "keep_released": "regressed"})
    rec = R.run(Backend(tmp_path / "c", {"release_v6": True, "prim_release": True}),
                tmp_path / "out3")
    assert rec["model_dir"] == str(tmp_path / "out3" / "model")
    assert rec["v8"]["keep_released"] == "regressed"


def test_not_accepted_skips_v8(tmp_path):
    rec = R.run(Backend(tmp_path, {"release_v6": False, "prim_release": False}),
                tmp_path / "out")
    assert rec["arm"] == "release_v6" and rec["v8"] == {"skipped": "not accepted"}


def test_progress_lines_go_to_stderr_only_when_enabled(tmp_path, capsys, monkeypatch):
    from simsure.core import progress, verdict
    from simsure.runner import refine_one, dynamic_run, static_run
    monkeypatch.setattr(static_run, "_worker", lambda a: {"arms": {}})
    monkeypatch.setattr(dynamic_run, "_worker", lambda a: {"arms": {}})
    monkeypatch.setattr(verdict, "summarize", lambda *a, **k: [{}])
    R.run(Backend(tmp_path, {"release_v6": False, "prim_release": False}), tmp_path / "q")
    refine_one.refine("uniphys", "UP_1", "release_v6", tmp_path / "q_arm")
    assert capsys.readouterr().err == ""
    progress.enable("UP_1")
    try:
        R.run(Backend(tmp_path / "b", {"release_v6": False, "prim_release": False}),
              tmp_path / "loud")
        refine_one.refine("uniphys", "UP_1", "release_v6", tmp_path / "arm")
    finally:
        progress.enable(None)
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert out == "" and len(lines) == 3, err
    assert lines[0].startswith("[UP_1 0:00] friction stamp")
    assert lines[1].startswith("[UP_1 ") and "release_v6: build the model" in lines[1]
    assert "release_v6: dynamic checks" in lines[2]


def _g4(tiers: dict):
    """A fake `refine_objaverse_rigid`: the g4 record at each arm, model under `out`."""
    calls = []

    def build(arm, out):
        calls.append(arm)
        d = _model(Path(out) / "converted" / arm / "u1")
        return {"uid": "u1", "rigid": True, "arm": arm, "ok": True,
                "result": {"ok": True, "dir": str(d)},
                "release": {"tier": tiers[arm], "accepted": tiers[arm] == "verified"}}
    return build, calls


def test_rigid_ships_v7_where_it_verifies(tmp_path):
    build, calls = _g4({"release_v7": "verified", "release_v6": "verified"})
    rec = R.run_rigid(build, "u1", tmp_path / "o")
    assert calls == ["release_v7"] and rec["arm"] == "release_v7"
    assert rec["steps"] == ["release_v7"] and "skipped" in rec["v8"]
    assert Path(rec["model_dir"]) == tmp_path / "o" / "model"
    assert (tmp_path / "o" / "model" / "model.xml").read_text() == XML   # not stamped
    assert json.loads((tmp_path / "o" / "release.json").read_text())["outcome"] == "done"


def test_rigid_falls_back_to_v6_when_v7_does_not_verify(tmp_path):
    build, calls = _g4({"release_v7": "partial", "release_v6": "partial"})
    rec = R.run_rigid(build, "u1", tmp_path / "o")
    assert calls == ["release_v7", "release_v6"] and rec["arm"] == "release_v6"
    assert rec["verdict"]["tier"] == "partial"


def test_rigid_without_a_model(tmp_path):
    rec = R.run_rigid(lambda arm, out: {"ok": False, "why": "no package at pkg_rigid"},
                      "u1", tmp_path / "o")
    assert rec["outcome"] == "no_model" and rec["model_dir"] is None
    assert "no package" in rec["model_from"]["what"]


def _priors(d: Path) -> Path:
    d.mkdir(parents=True)
    (d / "object_prior.json").write_text('{"mass": 1}')
    return d


def test_prior_dir_reaches_artiverse(tmp_path, monkeypatch):
    """`--prior-dir` reaches Artiverse, which reads its priors from
    `[sources.artiverse] prior_root/<oid>/`: a rebuild without them builds another mass."""
    import types

    from simsure import config
    from simsure.core import verdict as V
    from simsure.runner import refine_one, static_run
    seen = {}

    def run_one(oid, scratch, arms, *a, **kw):
        root = Path(config.load().sources.artiverse.prior_root)
        seen["prior"] = (root / oid / "object_prior.json").read_text()
        return {"object_id": oid, "arms": {}}
    monkeypatch.setattr(refine_one, "_dataset", lambda s, d: types.SimpleNamespace(name=s))
    monkeypatch.setattr(static_run, "run_one", run_one)
    monkeypatch.setattr(V, "summarize", lambda *a, **k: [{}])
    refine_one.refine("artiverse", "cab/src/x1", "release_v6", tmp_path / "o",
                      static_only=True, stage_dir=tmp_path / "stage",
                      prior_dir=_priors(tmp_path / "p"))
    assert seen["prior"] == '{"mass": 1}'

