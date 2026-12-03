"""simsure.config: defaults, TOML > SIMSURE_*, parsing, the example file."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from simsure import config as C

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "configs" / "simsure.example.toml"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """No user config file, no stray cache env."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv(C.CONFIG_ENV, raising=False)


def _toml(tmp_path, text: str) -> Path:
    p = tmp_path / "simsure.toml"
    p.write_text(text)
    return p


# ---------------------------------------------------------------- defaults


def test_defaults_are_release_values():
    cfg = C.load(env={})
    v8 = cfg.v8
    assert v8.d5_sources == ("uniphys",)
    assert v8.interior_classes == ("fused", "handle_only", "panel_no_box", "front_only", "no_interior")
    assert v8.d5_lid_exempt is False
    assert v8.repairs == ()
    assert v8.lids_unflagged_only is True
    assert v8.one_timeout_s == 10800
    assert v8.keep_released_regressed is True
    assert cfg.refine == C.RefineConfig(friction_scale=1.0, joint_noslip=True, rest_clear=True,
                                        lid_mode="joint", coacd_budget_s=60.0)
    b = cfg.run.budgets
    assert (b.convert_s, b.object_s, b.dyn_s, b.perjoint_s) == (3600, 300, None, 600.0)
    assert cfg.cache.coacd_memo == 256 and cfg.cache.readonly is False


def test_v8_record_matches_research_config_dict():
    assert C.load(env={}).v8.record() == {
        "d5_sources": ["uniphys"],
        "interior_classes": sorted(C.INTERIOR_CLASSES),
        "d5_lid_exempt": False, "keep_released_regressed": True,
        "repairs": [], "lids_unflagged_only": True}


def test_no_cluster_paths_in_defaults(monkeypatch, tmp_path):
    # the dev's real home may be on /rhome, and pytest's tmp dir may sit on /cluster
    monkeypatch.setenv("HOME", "/home/simsure-test")
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    flat = repr(C.load(env={}).as_dict())
    assert "/cluster" not in flat and "/rhome" not in flat
    cfg = C.load(env={})
    assert cfg.paths.results is None and cfg.paths.export is None
    assert cfg.sources.grutopia.catalog is None
    assert cfg.cache.root == Path.home() / ".cache" / "simsure"
    assert cfg.cache.hull_dir() == Path.home() / ".cache" / "simsure" / "hulls"


def test_cache_root_follows_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "c"))
    assert C.load(env={}).cache.root == tmp_path / "c" / "simsure"


def test_dyn_budget_formula():
    b = C.Budgets()
    assert b.dyn_budget_s(1) == 900 and b.dyn_budget_s(16) == 3600
    assert C.Budgets(dyn_s=7).dyn_budget_s(16) == 7


# ---------------------------------------------------------------- precedence


def test_toml_beats_simsure_env(tmp_path):
    p = _toml(tmp_path, '[paths]\nresults = "/from/toml"\n[v8]\nd5_sources = ["artiverse"]\n')
    env = {"SIMSURE_PATHS_RESULTS": "/from/simsure", "SIMSURE_V8_D5_SOURCES": "grutopia"}
    cfg = C.load(p, env=env)
    assert cfg.paths.results == Path("/from/toml")
    assert cfg.v8.d5_sources == ("artiverse",)
    # without the file, SIMSURE_* applies
    cfg = C.load(env=env)
    assert cfg.paths.results == Path("/from/simsure")
    assert cfg.v8.d5_sources == ("grutopia",)


def test_simsure_env_for_nested_keys():
    env = {"SIMSURE_RUN_BUDGETS_DYN_S": "1234", "SIMSURE_SOURCES_GRUTOPIA_CATALOG": "/g/cat.json",
           "SIMSURE_V8_KEEP_RELEASED_REGRESSED": "false"}
    cfg = C.load(env=env)
    assert cfg.run.budgets.dyn_s == 1234
    assert cfg.sources.grutopia.catalog == Path("/g/cat.json")
    assert cfg.v8.keep_released_regressed is False
    assert C.env_name("sources.grutopia.stage_cache") == "SIMSURE_SOURCES_GRUTOPIA_STAGE_CACHE"


def test_config_file_from_env_and_xdg(tmp_path, monkeypatch):
    p = _toml(tmp_path, '[refine]\nlid_mode = "detached"\n')
    assert C.load(env={C.CONFIG_ENV: str(p)}).refine.lid_mode == "detached"
    xdg = tmp_path / "xdg_config" / "simsure"
    xdg.mkdir(parents=True)
    (xdg / "simsure.toml").write_text('[refine]\nfriction_scale = 2.5\n')
    assert C.load().refine.friction_scale == 2.5


# ---------------------------------------------------------------- env semantics


def test_env_semantics():
    # string sets: "" = empty
    assert C.load(env={"SIMSURE_V8_D5_SOURCES": ""}).v8.d5_sources == ()
    assert C.load(env={"SIMSURE_V8_REPAIRS": "split,reseg"}).v8.repairs == ("split", "reseg")
    assert C.load(env={"SIMSURE_V8_LIDS_UNFLAGGED_ONLY": "0"}).v8.lids_unflagged_only is False
    # hull cache: off-words disable it, a path replaces it
    for off in ("off", "0", "none", "false", ""):
        assert C.load(env={"SIMSURE_CACHE_HULLS": off}).cache.hull_dir() is None
    assert C.load(env={"SIMSURE_CACHE_HULLS": "/h"}).cache.hull_dir() == Path("/h")
    assert C.load(env={"SIMSURE_CACHE_READONLY": "1"}).cache.readonly is True
    # an empty path/number means "unset"
    assert C.load(env={"SIMSURE_PATHS_RESULTS": ""}).paths.results is None
    assert C.load(env={"SIMSURE_REFINE_FRICTION_SCALE": ""}).refine.friction_scale == 1.0
    # sources
    cfg = C.load(env={"SIMSURE_SOURCES_GRUTOPIA_STAGE_CACHE": "off",
                      "SIMSURE_SOURCES_ARTIVERSE_ROOT": "/av",
                      "SIMSURE_SOURCES_UNIPHYS_KEEP_ZIPS": "1"})
    assert cfg.sources.grutopia.stage_cache is C.OFF
    assert C.resolve_dir(cfg.sources.grutopia.stage_cache, Path("/d")) is None
    assert C.resolve_dir(cfg.sources.physxverse.cache, Path("/d")) == Path("/d")
    assert cfg.sources.artiverse.root == Path("/av")
    assert cfg.sources.uniphys.keep_zips is True


# ---------------------------------------------------------------- errors


@pytest.mark.parametrize("text, msg", [
    ("[paths]\nresult = '/x'\n", "unknown key"),
    ("[nope]\nx = 1\n", "unknown key"),
    ("[refine]\nlid_mode = 'hinge'\n", "expected one of"),
    ("[v8]\ninterior_classes = ['fused', 'bogus']\n", "unknown ['bogus']"),
    ("[v8]\nrepairs = ['glue']\n", "unknown ['glue']"),
    ("[v8]\nd5_lid_exempt = 'maybe'\n", "expected one of"),
    ("[run.budgets]\nconvert_s = 'soon'\n", "run.budgets.convert_s"),
    ("[paths]\nresults = 3\n", "expected a path"),
    ("[sources.bogus]\nroot = '/x'\n", "unknown key"),
    ("paths = 3\n", "must be a table"),
    ("[paths\n", "simsure.toml"),
])
def test_bad_toml_raises(tmp_path, text, msg):
    with pytest.raises(C.ConfigError, match=re.escape(msg)):
        C.load(_toml(tmp_path, text), env={})


def test_bad_env_raises_with_env_name():
    with pytest.raises(C.ConfigError, match="SIMSURE_V8_D5_LID_EXEMPT"):
        C.load(env={"SIMSURE_V8_D5_LID_EXEMPT": "perhaps"})


def test_missing_file_raises(tmp_path):
    with pytest.raises(C.ConfigError, match="not found"):
        C.load(tmp_path / "missing.toml", env={})


def test_toml_values_parse(tmp_path):
    p = _toml(tmp_path, """
[paths]
results = "~/simsure/results"
[cache]
hulls = "off"
[sources.objaverse]
root = "/data/ova"
cache = false
[v8]
repairs = "split, reseg"
""")
    cfg = C.load(p, env={})
    assert cfg.paths.results == Path.home() / "simsure" / "results"
    assert cfg.cache.hull_dir() is None
    assert cfg.sources.objaverse.root == Path("/data/ova")
    assert cfg.sources.objaverse.cache is C.OFF
    assert cfg.v8.repairs == ("split", "reseg")
    assert cfg.as_dict()["cache"]["hulls"] == "off"


# ---------------------------------------------------------------- example file


def test_example_loads_to_defaults():
    assert C.load(EXAMPLE, env={}) == C.load(env={})


def _documented(text: str) -> dict[str, set[str]]:
    """{section: keys written as `key =` (commented or not)} of a TOML file."""
    out: dict[str, set[str]] = {}
    sec = ""
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"^#?\s*\[([\w.<>]+)\]", s)
        if m:
            sec = m.group(1)
            continue
        m = re.match(r"^#?\s*(\w+)\s*=", s)
        if m:
            out.setdefault(sec, set()).add(m.group(1))
    return out


def test_example_documents_every_key():
    text = EXAMPLE.read_text()
    doc = _documented(text)
    root_fields = [f.name for f in dataclasses.fields(C.SourceRoot)]
    missing = []
    for key in C.keys(internal=False):
        sec, name = key.rsplit(".", 1)
        if sec.startswith("sources."):
            # [sources.<name>] keys are documented once in the shared comment block
            if not re.search(rf"^#\s+{name}\s", text, re.M):
                missing.append(key)
            continue
        if name not in doc.get(sec, set()):
            missing.append(key)
    assert missing == []
    for src in C.SOURCES:
        assert f"[sources.{src}]" in text
    assert set(root_fields) == {k.rsplit(".", 1)[1] for k in C.keys() if k.startswith("sources.")}
