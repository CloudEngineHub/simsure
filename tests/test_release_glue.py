"""The glue around the release pipeline: `refine` / `run` budgets and per-asset isolation,
`finalize`'s baseline and Artiverse priors, the GRUtopia stage cache, the extras check,
`verify --prior-dir`, and what `export` writes and exits with."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
import types
import typing
from pathlib import Path

import pytest

from simsure import cli, config
from simsure.runner import release_run, refine_one
from tests.test_release_pipeline import Backend, _priors


def _slow(*a, **k):
    time.sleep(3)
    return {"object_id": "x", "arms": {}}


# ----------------------------------------------------------------- 1. budgets, isolation
def test_refine_runs_each_tier_under_its_budget(tmp_path, monkeypatch):
    """`refine` (and so `run --tier release`) gets the tier runners' wall-clock budgets: a
    slow tier is a `timeout:` record, as `simsure run --tier static/dynamic` writes."""
    from simsure.core import verdict as V
    from simsure.runner import dynamic_run, static_run
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_CONVERT_S", "1")
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_OBJECT_S", "1")
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_DYN_S", "1")
    monkeypatch.setattr(refine_one, "_dataset", lambda s, d: types.SimpleNamespace(name=s))
    monkeypatch.setattr(static_run, "run_one", _slow)
    monkeypatch.setattr(dynamic_run, "run_one", _slow)
    monkeypatch.setattr(V, "summarize", lambda *a, **k: [{}])
    t0 = time.time()
    refine_one.refine("physxverse", "x", "release_v6", tmp_path / "o")
    assert time.time() - t0 < 5.5
    st = json.loads((tmp_path / "o" / "static.json").read_text())
    dy = json.loads((tmp_path / "o" / "dyn.json").read_text())
    assert st["error"].startswith("timeout:") and dy["error"].startswith("timeout:")
    assert "TimeoutError" in st["arms"]["release_v6"]["error"]


def test_refine_grutopia_runs_under_its_runner_budget(tmp_path, monkeypatch):
    from simsure.core import verdict as V
    from simsure.runner import grutopia_run as GC
    o = types.SimpleNamespace(key="c_1", oid="1", category="clock", archive="commercial",
                              kind="object", artic="others", usd_bytes=1)
    monkeypatch.setattr(refine_one, "grutopia_object", lambda key, stage_dir: o)
    monkeypatch.setattr(GC, "object_budget_s", lambda arms: 1)
    monkeypatch.setattr(GC, "run_one", _slow)
    monkeypatch.setattr(V, "summarize", lambda *a, **k: [{}])
    refine_one.refine_grutopia("c_1", "release_v6", tmp_path / "o", stage_dir=tmp_path)
    rec = json.loads((tmp_path / "o" / "record.json").read_text())
    assert rec["error"].startswith("timeout:") and rec["worker_died"] is True
    assert "budget" in rec["arms"]["release_v6"]["err"]


#: loaded by every child of the batch test: a fake pipeline per asset id
_FAKE = '''
import os
if os.environ.get("SIMSURE_TEST_FAKE_RELEASE"):
    import ctypes, json, time
    from pathlib import Path
    from simsure import cli
    from simsure.refine import release as R
    from simsure.runner import release_run as RR

    def run(be, out, **kw):
        if be.oid == "segv":
            ctypes.string_at(0)
        if be.oid == "hang":
            time.sleep(600)
        if be.oid == "raise":
            raise RuntimeError("boom")
        Path(out).mkdir(parents=True, exist_ok=True)
        rec = {"source": be.source, "id": be.oid, "outcome": "done",
               "verdict": {"ship_tier": "verified_rigid"}, "prior": str(be.prior_dir)}
        (Path(out) / "release.json").write_text(json.dumps(rec))
        return rec
    R.run = run
    RR.asset_budget_s = lambda source: 20
    cli.missing_extras = lambda extras: []
'''


def test_run_isolates_each_asset_in_its_own_process(tmp_path):
    """A crash, a hang or an exception costs that asset, never the shard: the others are
    released, each failure gets `<key>/error.json` (a kill = `timeout:`), and a re-run
    retries only those."""
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "sitecustomize.py").write_text(textwrap.dedent(_FAKE))
    ids = tmp_path / "ids.txt"
    ids.write_text("a/b\nsegv\nhang\nraise\nc\n")
    _priors(tmp_path / "pr" / "a/b")
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "SIMSURE_TEST_FAKE_RELEASE": "1",
           "PYTHONPATH": os.pathsep.join([str(tmp_path / "site"), str(root),
                                          os.environ.get("PYTHONPATH", "")])}
    argv = [sys.executable, "-W", "ignore", "-m", "simsure", "run", "uniphys", "--ids", str(ids),
            "--out", str(tmp_path / "o"), "--prior-root", str(tmp_path / "pr"),
            "--workers", "2"]
    t0 = time.time()
    r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 1, r.stdout + r.stderr
    assert time.time() - t0 < 120
    o = tmp_path / "o"
    for k in ("a__b", "c"):
        assert json.loads((o / k / "release.json").read_text())["outcome"] == "done"
    assert json.loads((o / "a__b" / "release.json").read_text())["prior"] == \
        str(tmp_path / "pr" / "a/b")
    errs = {k: json.loads((o / k / "error.json").read_text())["error"]
            for k in ("segv", "hang", "raise")}
    assert "SIGSEGV" in errs["segv"]
    assert errs["hang"].startswith("timeout:")
    assert "boom" in errs["raise"]
    assert not any((o / k / "release.json").exists() for k in errs)
    r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=300)
    assert '"done_before": 2' in r.stdout and '"error": 3' in r.stdout, r.stdout


def test_run_release_honours_workers(tmp_path, monkeypatch):
    from simsure.runner import parallel
    seen = {}

    def run_objects(oids, **kw):
        seen.update(oids=list(oids), **kw)
        return iter(())
    monkeypatch.setattr(parallel, "run_objects", run_objects)
    monkeypatch.setattr(cli, "missing_extras", lambda extras: [])
    ids = tmp_path / "ids.txt"
    ids.write_text("a\nb\n")
    assert cli.main(["run", "uniphys", "--ids", str(ids), "--out", str(tmp_path / "o"),
                     "--workers", "3"]) == 0
    assert seen["workers"] == 3 and seen["oids"] == ["a", "b"]
    assert seen["module"] == "simsure.runner.release_run"


def test_static_budget_is_paced_by_the_slowest_arm_and_can_be_raised(monkeypatch):
    from simsure.verify.mujoco.static_tier import CONVERT_BUDGET_S, OBJECT_BUDGET_S, object_budget_s
    assert object_budget_s(("S0",)) == OBJECT_BUDGET_S
    assert object_budget_s(("release_v6",)) == CONVERT_BUDGET_S
    assert object_budget_s(("prim_release",)) == CONVERT_BUDGET_S
    assert object_budget_s(("S0", "release_v6")) == CONVERT_BUDGET_S
    assert CONVERT_BUDGET_S > 10 * 341              # clears the measured median
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_CONVERT_S", "36000")
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_OBJECT_S", "42")
    assert object_budget_s(("release_v6",)) == 36000
    assert object_budget_s(("S0",)) == 42


def test_asset_budget_covers_every_step(monkeypatch):
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_DYN_S", "100")
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_CONVERT_S", "10")
    monkeypatch.setenv("SIMSURE_V8_ONE_TIMEOUT_S", "1000")
    assert release_run.asset_budget_s("physxverse") == 2 * (10 + 100) + 1000 + 900


# ---------------------------------------------------------- 2. finalize: Artiverse priors
def test_finalize_artiverse_reads_the_prior_dir(tmp_path, monkeypatch):
    """Artiverse reads priors from `prior_root/<oid>/`, never beside its stage
    (`<root>/data/<oid>`): `finalize --prior-dir` sets that root, and the range rebuild
    stages without copying."""
    oid = "clock/fp/abc"
    stage = tmp_path / "stage"
    (stage / "data" / oid).mkdir(parents=True)
    root, got, _ = release_run.rebuild_stage("artiverse", oid, tmp_path / "s",
                                             prior_dir=_priors(tmp_path / "p"),
                                             stage_dir=stage)
    assert (root, got) == (stage, oid)
    seen = {}

    def _v8(*a, **k):
        r = Path(config.load().sources.artiverse.prior_root)
        seen["prior"] = (r / oid / "object_prior.json").read_text()
        return {}, None
    monkeypatch.setattr(release_run, "_v8", _v8)
    release_run.v8(tmp_path / "m", "artiverse", oid, tmp_path / "o",
                   prior_dir=tmp_path / "p")
    assert seen["prior"] == '{"mass": 1}'


# ----------------------------------------------------------- 3. finalize: the baseline
@pytest.fixture
def entry(monkeypatch):
    """`finalize.entry_for` replaced by a probe of the arm and old verdict it gets."""
    from simsure.refine import finalize as V
    seen = {}

    class Stop(Exception):
        pass

    def entry_for(model_dir, source, oid, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(V, "entry_for", entry_for)
    seen["Stop"] = Stop
    return seen


def _model(d: Path) -> Path:
    d.mkdir(parents=True)
    (d / "model.xml").write_text("<mujoco/>")
    (d / "convert_info.json").write_text("{}")
    return d


def test_finalize_model_dir_reads_its_release_verdict(tmp_path, entry):
    out = tmp_path / "rel"
    m = _model(out / "model")
    (out / "release.json").write_text(json.dumps({"arm": "prim_release", "verdict": {
        "ship_tier": "verified_articulated", "accepted": True, "failure": None}}))
    with pytest.raises(entry["Stop"]):
        release_run.v8(m, "physxverse", "x", tmp_path / "o")
    assert entry["arm"] == "prim_release"
    assert entry["old"]["ship_tier"] == "verified_articulated"


def test_finalize_model_dir_reads_its_refine_summary(tmp_path, entry):
    out = tmp_path / "ref"
    m = _model(out / "kept" / "x")
    (out / "summary.json").write_text(json.dumps({"arms": {"release_v6": {"verdict": {
        "ship_tier": "verified_rigid", "accepted": True, "failure": None}}}}))
    (out / "static.json").write_text(json.dumps({"arms": {"release_v6": {
        "kept_model": str(m), "profile": "Rigid-Standing"}}}))
    with pytest.raises(entry["Stop"]):
        release_run.v8(m, "physxverse", "x", tmp_path / "o")
    assert entry["arm"] == "release_v6"
    assert entry["old"]["ship_tier"] == "verified_rigid"
    assert entry["old"]["profile"] == "Rigid-Standing"


def test_finalize_bare_model_dir_retests_it_as_the_baseline(tmp_path, entry, monkeypatch):
    """No record beside it: the input model is re-tested (never a None verdict, which
    makes every result read "recovered" and the regression guard never fire)."""
    from simsure.refine import finalize as V
    m = _model(tmp_path / "bare")
    monkeypatch.setattr(V, "_safe_retest", lambda *a, **k: {
        "ship_tier": "verified_articulated", "accepted": True, "failure": None,
        "profile": "Articulated-Standing"})
    with pytest.raises(entry["Stop"]):
        release_run.v8(m, "physxverse", "x", tmp_path / "o")
    assert entry["old"]["ship_tier"] == "verified_articulated"
    monkeypatch.setattr(V, "_safe_retest", lambda *a, **k: {"error": "x", "accepted": None})
    with pytest.raises(RuntimeError, match="no verdict"):
        release_run.v8(m, "physxverse", "x", tmp_path / "o")


# ------------------------------------------------- 4. run grutopia --prior-root, no stage
@pytest.mark.parametrize("with_stage", [True, False])
def test_grutopia_priors_go_beside_a_scratch_copy(tmp_path, monkeypatch, with_stage):
    """GRUtopia gets the prior files beside a scratch copy of its staged object (no
    `--stage-dir`: of the stage cache), as the PhysX family; the stage is never written."""
    from simsure.sources.grutopia import fetch
    stage = tmp_path / "stage"
    (stage / "abc").mkdir(parents=True)
    (stage / "abc" / "abc.json").write_text("{}")
    monkeypatch.setattr(fetch, "stage_object", lambda o, fallback, src=None: stage)
    o = types.SimpleNamespace(oid="abc")
    if with_stage:
        assert refine_one.grutopia_stage(o, stage, None, tmp_path) == stage
    s = refine_one.grutopia_stage(o, stage if with_stage else None,
                                  _priors(tmp_path / "p"), tmp_path / "t")
    assert (s / "abc" / "object_prior.json").read_text() == '{"mass": 1}'
    assert (s / "abc" / "abc.json").is_file()
    assert not (stage / "abc" / "object_prior.json").exists()


def test_grutopia_read_only_stage_cache_hit_is_served(tmp_path, monkeypatch):
    """A shared read-only stage cache that holds the object is read, not re-staged from
    the archive (which needs the network)."""
    from simsure.sources.grutopia import fetch
    cache = tmp_path / "cache"
    (cache / "abc").mkdir(parents=True)
    os.chmod(cache, 0o555)
    monkeypatch.setattr(fetch, "stage_cache_dir", lambda: cache)
    monkeypatch.setattr(fetch, "_marker_ok", lambda d, oid: d == cache / oid)

    def stage_one(*a, **k):
        raise AssertionError("staged from the archive")
    monkeypatch.setattr(fetch, "stage_one", stage_one)
    try:
        assert fetch.stage_object(types.SimpleNamespace(oid="abc"), tmp_path / "fb") == cache
    finally:
        os.chmod(cache, 0o755)



def test_grutopia_stale_stage_is_evicted(tmp_path, monkeypatch):
    """An unmarked stage left in the cache (a killed stage, an older format) is replaced,
    not tolerated: the shared protocol (`staging.stage_cached`) evicts it."""
    from simsure.sources.grutopia import fetch
    cache = tmp_path / "cache"
    (cache / "abc").mkdir(parents=True)
    (cache / "abc" / "stale.txt").write_text("old")
    monkeypatch.setattr(fetch, "stage_cache_dir", lambda: cache)

    def stage_one(o, root, src=None):
        (Path(root) / o.oid).mkdir(parents=True)
        for f in ("abc.json", "abc.urdf"):
            (Path(root) / o.oid / f).write_text("{}")
        return Path(root) / o.oid
    monkeypatch.setattr(fetch, "stage_one", stage_one)
    o = types.SimpleNamespace(oid="abc", category="cabinet", archive="a")
    assert fetch.stage_object(o, tmp_path / "fb") == cache
    assert not (cache / "abc" / "stale.txt").exists()
    assert fetch._marker_ok(cache / "abc", "abc")
    assert sorted(p.name for p in cache.iterdir()) == ["abc"]

# ------------------------------------------------- 5. export reads the run's stage dir
def test_release_json_records_the_stage_dir(tmp_path):
    from simsure.refine import release as R
    be = Backend(tmp_path, {"release_v6": False, "prim_release": False})
    be.stage_dir = tmp_path / "stage"
    rec = R.run(be, tmp_path / "out")
    assert rec["stage_dir"] == str((tmp_path / "stage").resolve())


def test_export_reads_source_joints_from_the_stage_dir(tmp_path, monkeypatch):
    from simsure.dataset import corpus
    from simsure.sources import base
    conv = types.SimpleNamespace(articulations=lambda: [], links={})
    ds = base.Dataset(name="physxverse", converter_for=lambda *a: conv,
                      stage=lambda oid, dst: None, is_staged=lambda oid: False,
                      ids=lambda limit=None: [])
    monkeypatch.setattr(base, "get", lambda name=None: ds)
    assert corpus._source_declared("physxverse", "x", "release_v6")[2] == \
        "source not staged locally"
    (tmp_path / "stage" / "x").mkdir(parents=True)
    assert corpus._source_declared("physxverse", "x", "release_v6",
                                   tmp_path / "stage") == ([], {}, None)


# --------------------------------------------------------------------- 6. the extras
def test_fetch_extra_only_when_staging_downloads(monkeypatch):
    from simsure.sources import base
    staged = {"a"}
    ds = types.SimpleNamespace(is_staged=lambda oid: oid in staged)
    monkeypatch.setattr(base, "get", lambda name=None: ds)
    assert "fetch" not in cli._source_extras("physxverse", ["a"])
    assert "fetch" in cli._source_extras("physxverse", ["a", "b"])
    assert "fetch" in cli._source_extras("physxverse", None)       # ids not known
    assert "fetch" not in cli._source_extras("physxverse", [])      # --stage-dir


# ---------------------------------------------------------------- 7. verify --prior-dir
def test_verify_prior_dir_must_exist_and_keeps_convert_info(tmp_path, monkeypatch):
    from simsure.verify.mujoco import gate_mjcf as G
    m = tmp_path / "m" / "model.xml"
    m.parent.mkdir()
    m.write_text("<mujoco/>")
    (m.parent / "convert_info.json").write_text("{}")
    seen = {}

    def gate(model, oid, out, **kw):
        seen.update(kw)
        return {"verdict": {"tier": "verified", "failure": None, "accepted": True},
                "seconds": 0}
    monkeypatch.setattr(G, "gate_mjcf", gate)
    assert cli.main(["verify", str(m), "--prior-dir", str(tmp_path / "nope")]) == 1
    assert not seen
    (tmp_path / "pr").mkdir()
    assert cli.main(["verify", str(m), "--prior-dir", str(tmp_path / "pr")]) == 0
    assert seen["info_from"] == m.parent / "convert_info.json"
    assert seen["prior_dir"] == tmp_path / "pr"


def test_canon_prior_files_win_over_convert_info(tmp_path, monkeypatch):
    from simsure.core.profiles import GROUNDING_KEY
    from simsure.priors import reader
    from simsure.verify.mujoco import canon
    from tests.test_generic_mjcf import CABINET
    p = tmp_path / "a" / "model.xml"
    p.parent.mkdir()
    p.write_text(CABINET)
    ci = tmp_path / "ci.json"
    ci.write_text(json.dumps({GROUNDING_KEY: "mounted"}))
    (tmp_path / "pr").mkdir()
    info = lambda out: json.loads((out / "convert_info.json").read_text())  # noqa: E731
    canon.canonicalise(p, tmp_path / "o1", "x", prior_dir=tmp_path / "pr", info_from=ci)
    assert info(tmp_path / "o1")[GROUNDING_KEY] == "mounted"     # no prior: kept
    monkeypatch.setattr(reader, "load", lambda d: {"any": 1})
    monkeypatch.setattr(reader, "info_fields_for", lambda d: {GROUNDING_KEY: "loose"})
    canon.canonicalise(p, tmp_path / "o2", "x", prior_dir=tmp_path / "pr", info_from=ci)
    assert info(tmp_path / "o2")[GROUNDING_KEY] == "loose"       # the prior wins


# ------------------------------------------------------------- 8. export's exit code
def test_export_exits_3_when_an_object_errors(tmp_path, monkeypatch):
    from simsure.dataset import corpus

    def make(oid):
        raise RuntimeError("model gone")
    monkeypatch.setattr(corpus, "items", lambda a: (["x"], make))
    rc = cli.main(["export", str(tmp_path), "--source", "physxverse",
                   "--out", str(tmp_path / "e")])
    assert rc == 3
    assert cli.main(["index", str(tmp_path / "e")]) == 3            # the same answer


def test_export_rejects_what_it_cannot_read(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["export", str(tmp_path), "--source", "generic_urdf",
                  "--out", str(tmp_path / "e")])
    with pytest.raises(SystemExit, match="not exportable"):
        cli.main(["export", str(tmp_path), "--source", "physxverse",
                  "--out", str(tmp_path / "e")])
    assert not (tmp_path / "e").exists()


# -------------------------------------------------------- 9. grutopia prim_release arm
def test_grutopia_accepts_the_prim_arm():
    from simsure.runner import grutopia_run
    assert grutopia_run.resolve_arms(["release_v6", "prim_release"]) == \
        ["release_v6", "prim_release"]


# ------------------------------------------------- 11. the v8 model's description
def test_v8_meta_describes_the_welded_model(tmp_path):
    from simsure.dataset import corpus
    meta = {"verdict": {"tier": "verified"}, "verdict_extra": {"model": "every joint movable"},
            "joint_meta": {"j0": {}}, "welded_joints": []}
    r = {"new_verdict": {"ship_tier": "verified_rigid"},
         "joints": [{"name": "j0", "status": "welded", "verified_reason": "welded: d5"}]}
    corpus._v8_meta(meta, r, tmp_path / "rec.json")
    assert meta["verdict_extra"]["model"] == "rigid: every joint welded (v8 steps)"
    r["joints"].append({"name": "j1", "status": "movable", "verified": True})
    corpus._v8_meta(meta, r, tmp_path / "rec.json")
    assert meta["verdict_extra"]["model"] == "v8 model: 1 joint(s) movable, 1 welded"


# --------------------------------------------------------- caveats, relative paths
def test_caveats_count_welded_joints_not_the_word():
    from simsure.dataset import corpus
    row = {"split": "articulated", "accepted": True, "n_joints_welded": 0,
           "verdict_extra": {"model": "release model: 4 joint(s) movable, 0 welded"}}
    cav = corpus.caveats([row])
    assert len(cav) == 1 and "rebuilt" not in cav[0]["text"]
    cav = corpus.caveats([row, {**row, "n_joints_welded": 2}])
    assert cav[1]["title"].startswith("1 verified articulated objects")


def test_provenance_paths_are_relative_and_resolve_back(tmp_path):
    from simsure.dataset import corpus
    from simsure.refine import finalize
    objd = tmp_path / "exp" / "objects" / "physxverse" / "x"
    model = tmp_path / "run" / "x" / "model"
    prov = {"model_dir": str(model), "v8": {"record": str(tmp_path / "run" / "r.json"),
                                             "model_dir": None}}
    corpus._relative_paths(prov, objd)
    assert not os.path.isabs(prov["model_dir"]) and not os.path.isabs(prov["v8"]["record"])
    objd.mkdir(parents=True)
    (objd / "asset.json").write_text(json.dumps({"id": "physxverse/x", "provenance": prov}))
    assert finalize.asset_meta(str(objd))["prov_model_dir"] == str(model.resolve())


# ------------------------------------------------------------------- 12. leftovers
def test_profiles_annotations_resolve():
    from simsure.core import profiles
    typing.get_type_hints(profiles.status_for)
    typing.get_type_hints(profiles.select_profile)
