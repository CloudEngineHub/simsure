"""How run-time choices reach the code: CLI/runner overrides beat the user's TOML, a
read-only `--stage-dir` works with `--prior-dir`, and a staged GRUtopia object refines
without the full catalog."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from simsure import config
from simsure.runner import refine_one
from simsure.sources import base

TOML = '''[run]
source = "physxverse"
keep_models = "/toml/keep"
[sources.artiverse]
root = "/toml/artiverse"
'''


@pytest.fixture
def toml(tmp_path, monkeypatch):
    p = tmp_path / "simsure.toml"
    p.write_text(TOML)
    monkeypatch.setenv(config.CONFIG_ENV, str(p))
    return p


@pytest.fixture
def runners(monkeypatch):
    """`refine`'s tiers replaced by a probe of what they would read."""
    from simsure.core import verdict
    from simsure.runner import dynamic_run, static_run
    seen = {}

    def static(oid, scratch, arms, dataset=None, keep=None):
        cfg = config.load()
        root = Path(base.get(dataset).stage(oid, scratch / "src"))
        seen.update(source=cfg.run.source, keep_models=cfg.run.keep_models, root=root,
                    files=sorted(p.name for p in (root / oid).iterdir())
                    if (root / oid).is_dir() else None)
        return {"object_id": oid, "arms": {}}

    monkeypatch.setattr(static_run, "run_one", static)
    monkeypatch.setattr(dynamic_run, "run_one",
                        lambda *a, **kw: seen.update(keep_root=kw.get("keep_root"))
                        or {"arms": {}})
    monkeypatch.setattr(verdict, "summarize", lambda *a, **kw: [{}])
    return seen


def _read_only(d: Path) -> None:
    for p, dirs, files in os.walk(d, topdown=False):
        for f in files:
            os.chmod(Path(p) / f, 0o444)
        os.chmod(p, 0o555)


def _writable(d: Path) -> None:
    for p, dirs, files in os.walk(d):
        os.chmod(p, 0o755)
        for f in files:
            os.chmod(Path(p) / f, 0o644)


def test_refine_overrides_beat_a_conflicting_toml(toml, runners, tmp_path):
    stage = tmp_path / "stage"
    (stage / "77").mkdir(parents=True)
    refine_one.refine("physxmobility", "77", "release_v6", tmp_path / "out", stage_dir=stage)
    assert runners["source"] == "physxmobility"
    assert runners["keep_root"] == tmp_path / "out" / "kept_ships"
    assert runners["keep_models"] == Path("/toml/keep")      # passed, never via config
    assert runners["root"] == stage
    # and nothing leaks past the call
    assert base.active() == "physxverse"
    assert config.load().run.keep_models == Path("/toml/keep")


def test_artiverse_stage_dir_beats_the_toml_root(toml, runners, tmp_path):
    stage = tmp_path / "av"
    (stage / "data" / "cat" / "src" / "id").mkdir(parents=True)
    refine_one.refine("artiverse", "cat/src/id", "release_v6", tmp_path / "out",
                      stage_dir=stage)
    assert runners["root"] == stage and runners["source"] == "physxverse"


def test_read_only_stage_with_priors(runners, tmp_path, monkeypatch):
    stage, priors, tmpdir = tmp_path / "stage", tmp_path / "priors", tmp_path / "tmp"
    (stage / "77" / "objs").mkdir(parents=True)
    (stage / "77" / "77.json").write_text("{}")
    (stage / "77" / "object_prior.json").write_text('{"old": 1}')
    priors.mkdir()
    (priors / "object_prior.json").write_text('{"new": 1}')
    (priors / "object_travel.json").write_text("{}")
    tmpdir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    _read_only(stage)
    try:
        refine_one.refine("physxverse", "77", "release_v6", tmp_path / "out",
                          stage_dir=stage, prior_dir=priors)
    finally:
        _writable(stage)
    assert runners["files"] == ["77.json", "object_prior.json", "object_travel.json", "objs"]
    assert list(tmpdir.iterdir()) == []                     # the scratch copy is gone


def test_copy_with_priors_is_writable_and_deletable(tmp_path):
    src = tmp_path / "src"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "m.obj").write_text("v")
    (src / "object_prior.json").write_text("old")
    pri = tmp_path / "pri"
    pri.mkdir()
    (pri / "object_prior.json").write_text("new")
    _read_only(src)
    try:
        dst = refine_one.copy_with_priors(src, tmp_path / "dst", pri)
    finally:
        _writable(src)
    assert (dst / "object_prior.json").read_text() == "new"
    import shutil
    shutil.rmtree(dst)                                       # no ignore_errors needed
    assert not dst.exists()


def test_grutopia_refines_from_its_staged_catalog_row(tmp_path, monkeypatch):
    from simsure.sources.grutopia import catalog as cat
    o = cat.Obj(archive="commercial", kind="object", artic="articulated", category="desk",
                oid="abc", usd_bytes=7, entries={})
    monkeypatch.setenv("SIMSURE_SOURCES_GRUTOPIA_CATALOG", str(tmp_path / "none.json"))
    cat.add_rows(tmp_path / "stage" / cat.STAGED_CATALOG, [o])
    assert refine_one.grutopia_object("c_abc", tmp_path / "stage") == o
    assert refine_one.grutopia_object("abc", tmp_path / "stage") == o
    with pytest.raises(FileNotFoundError, match="simsure fetch grutopia"):
        refine_one.grutopia_object("c_abc", None)            # no full catalog either
    with pytest.raises(KeyError, match="not in the catalog"):
        refine_one.grutopia_object("c_zzz", tmp_path / "stage")


def test_simsure_run_grutopia_out_beats_the_toml(tmp_path, monkeypatch):
    from simsure.runner import grutopia_run
    p = tmp_path / "simsure.toml"
    p.write_text('[sources.grutopia]\nresults = "/toml/gru"\n')
    monkeypatch.setenv(config.CONFIG_ENV, str(p))
    monkeypatch.setattr(grutopia_run, "summarise", lambda rows, arms: {"n": len(rows)})
    out = tmp_path / "out"
    (out / "corpus_v2").mkdir(parents=True)
    (out / "corpus_v2" / "shard_000.json").write_text(
        '[{"key": "c_a", "kind": "object", "artic": "articulated", "category": "desk", '
        '"arms": {}}]')
    assert grutopia_run.main(["--merge", "--results", str(out), "--arms", "S0"]) == 0
    assert (out / "corpus_v2" / "summary.json").is_file()
    assert not (Path(grutopia_run.__file__).parents[2] / "results").exists()


def test_multijoint_build_leaves_the_environment_alone(tmp_path):
    from simsure.refine import multijoint
    before = dict(os.environ)

    def cfor(*a):
        raise RuntimeError("stop")
    with pytest.raises(RuntimeError, match="stop"):
        multijoint.build("o", "release_v6", tmp_path / "src", tmp_path / "mj",
                         cfor=cfor)
    assert dict(os.environ) == before

