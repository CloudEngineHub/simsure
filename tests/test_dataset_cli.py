"""The source registry (`sources.base.SPECS`) and the active release."""
from pathlib import Path

import pytest

from simsure import config
from simsure.sources import base


def _toml(tmp_path, monkeypatch, text):
    p = tmp_path / "simsure.toml"
    p.write_text(text)
    monkeypatch.setenv(config.CONFIG_ENV, str(p))


def _active() -> str | None:
    """The release `base.activated` set for this process (None outside a block)."""
    return config.load().run.source


def test_activated_beats_a_conflicting_toml(tmp_path, monkeypatch):
    _toml(tmp_path, monkeypatch, '[run]\nkeep_models = "/toml/keep"\n'
                                 '[sources.artiverse]\nroot = "/toml/av"\n')
    assert _active() is None
    with base.activated("physxmobility"):
        assert _active() == "physxmobility"
        with config.overrides({"run.keep_models": tmp_path / "keep",
                               "sources.artiverse.root": tmp_path / "av"}):
            cfg = config.load()
            assert cfg.run.keep_models == tmp_path / "keep"
            assert cfg.sources.artiverse.root == tmp_path / "av"
    assert _active() is None                                  # restored after the block
    assert config.load().run.keep_models == Path("/toml/keep")


def test_the_active_release_is_not_a_user_key(tmp_path, monkeypatch):
    """Each command sets it from its <source>: a TOML file that sets it is refused, and
    its environment variable is not read."""
    monkeypatch.setenv("SIMSURE_RUN_SOURCE", "physxmobility")
    assert _active() is None
    assert "run.source" in config.keys() and "run.source" not in config.keys(internal=False)
    _toml(tmp_path, monkeypatch, '[run]\nsource = "physxverse"\n')
    with pytest.raises(config.ConfigError, match="not a config key"):
        config.load()
    with pytest.raises(config.ConfigError, match="not a config key"):
        with base.activated("physxmobility"):
            config.load()


def test_unknown_override_key_is_refused():
    with pytest.raises(config.ConfigError, match="unknown config key"):
        with config.overrides({"run.nope": 1}):
            pass


def test_non_release_sources_run_as_physxverse():
    for s in ("artiverse", "grutopia", "objaverse_rigid", "generic_urdf"):
        with base.activated(s):
            assert _active() == "physxverse"


def test_registry_tables():
    """The per-source facts the runners, refine and export read from one registry."""
    S = base.SPECS
    assert {n for n, s in S.items() if s.family} == {
        "physxverse", "physxmobility", "uniphys", "simready", "palatial", "objaverse_art"}
    assert {n for n, s in S.items() if s.stamped} == {
        "physxverse", "physxmobility", "artiverse", "uniphys", "grutopia", "objaverse_art",
        "simready", "palatial", "generic_urdf"}
    assert {n for n, s in S.items() if s.jointed} == {
        "physxverse", "physxmobility", "uniphys", "artiverse", "simready", "objaverse_art",
        "palatial"}
    assert {n: s.release for n, s in S.items() if s.release != n} == {
        "artiverse": "physxverse", "grutopia": "physxverse",
        "objaverse_rigid": "physxverse", "generic_urdf": "physxverse",
        "generic_mjcf": "physxverse"}
    assert {n: S[n].prefix for n in base.RELEASES} == {
        "physxverse": "px", "physxmobility": "pxm", "uniphys": "up", "simready": "sr",
        "palatial": "pal", "objaverse_art": "ova"}


def test_physxmobility_has_a_runner():
    assert "physxmobility" in base.NAMES
    ds = base.get("physxmobility")
    assert ds.name == "physxverse"            # records keep the shared runner's name
    assert base.get(ds) is ds                 # a Dataset passes through


def test_staged_at_does_not_touch_the_registry(tmp_path):
    """A `--stage-dir` Dataset is handed to the runners, never written back (a cache write
    would land PhysX-Mobility's override on the `physxverse` key)."""
    before = base.get("physxverse")
    pm = base.staged_at(base.get("physxmobility"), tmp_path)
    assert pm.stage("x", None) == tmp_path and pm.is_staged("x")
    assert base.get("physxverse") is before


def test_objaverse_art_rebuilds_as_physxverse(monkeypatch):
    """The released range rebuilds of the Objaverse art wave are `px_` / `physxverse`;
    its regular builds are `ova_` / `objaverse_art`."""
    from simsure.refine.convert import build
    seen = []
    monkeypatch.setattr(build, "converter_for",
                        lambda *a, **kw: seen.append((kw["release"], kw["prefix"])))
    s = base.spec("objaverse_art")
    s.converter_for("u", "release_v7", Path("o"), Path("s"))
    s.rebuild_converter_for("u", "release_v7", Path("o"), Path("s"))
    base.spec("physxmobility").rebuild_converter_for("u", "release_v7", Path("o"), Path("s"))
    assert seen == [("objaverse_art", "ova"), ("physxverse", "px"), ("physxmobility", "pxm")]
