"""`sources.base.stage` round-trip per source on the test fixtures (`SIMSURE_TEST_FIXTURES`)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from simsure.sources import base

FIX = os.environ.get("SIMSURE_TEST_FIXTURES")
pytestmark = pytest.mark.skipif(not FIX, reason="SIMSURE_TEST_FIXTURES unset")

#: (source, fixture key, oid) for the sources staged into `<cache>/<oid>/`
FAMILY = [
    ("physxverse", "physxverse__0136bc280f0d4977b528af83bd3b9642",
     "0136bc280f0d4977b528af83bd3b9642"),
    ("physxmobility", "physxmobility__100058", "100058"),
    ("uniphys", "uniphys__UP_00009492", "UP_00009492"),
    ("simready", "simready__airSystem_air_filter_a01", "airSystem_air_filter_a01"),
    ("palatial", "palatial__D00003", "D00003"),
    ("objaverse_art", "objaverse_art__02147e20a553457ea37f18fdc1c2cf6e",
     "02147e20a553457ea37f18fdc1c2cf6e"),
]
#: the `[sources.<name>]` table a source reads its cache from, where it differs
CONFIG_NAME = {"objaverse_art": "objaverse"}


def _tree(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(Path(d).rglob("*"))
            if p.is_file()}


def _writable_copy(src: Path, dst: Path) -> Path:
    """The fixtures are read-only; a cache root must be writable to be used at all."""
    shutil.copytree(src, dst)
    for p in [dst, *dst.rglob("*")]:
        p.chmod(p.stat().st_mode | 0o200)
    return dst


def _env(monkeypatch, source: str, key: str, value: Path):
    monkeypatch.setenv(f"SIMSURE_SOURCES_{source.upper()}_{key.upper()}", str(value))


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith("SIMSURE_SOURCES_") or k == "SIMSURE_RUN_SOURCE":
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SIMSURE_CACHE_ROOT", str(tmp_path / "cache"))
    yield


@pytest.mark.parametrize("source,key,oid", FAMILY, ids=[f[0] for f in FAMILY])
def test_family_stage_round_trip(source, key, oid, tmp_path, monkeypatch):
    cache = tmp_path / "raw"
    _writable_copy(Path(FIX) / key / "stage", cache)
    _env(monkeypatch, CONFIG_NAME.get(source, source), "cache", cache)
    got = base.stage(source, oid, tmp_path / "out")
    assert got == tmp_path / "out" / oid
    assert _tree(got) == _tree(cache / oid)
    assert (got / f"{oid}.urdf").is_file() and (got / f"{oid}.json").is_file()


def test_artiverse_reads_its_root(tmp_path, monkeypatch):
    key = "artiverse__locker__fpModel__341094b867eb9d6b86f227a6cc65022a840099e5"
    oid = "locker/fpModel/341094b867eb9d6b86f227a6cc65022a840099e5"
    _env(monkeypatch, "artiverse", "root", Path(FIX) / key / "stage")
    got = base.stage("artiverse", oid, tmp_path / "out")
    assert got == tmp_path / "out" / "data" / oid
    assert _tree(got) == _tree(Path(FIX) / key / "stage" / "data" / oid)
    assert base.stage("artiverse", oid, None) == Path(FIX) / key / "stage" / "data" / oid


def test_grutopia_stages_through_the_catalog(tmp_path, monkeypatch):
    key, oid = "grutopia__c_00202a30c65d15ed7ba3f8286de5f686", "00202a30c65d15ed7ba3f8286de5f686"
    cache = tmp_path / "stage"
    _writable_copy(Path(FIX) / key / "stage", cache)
    _env(monkeypatch, "grutopia", "stage_cache", cache)
    _env(monkeypatch, "grutopia", "catalog", Path(FIX) / key / "catalog.json")
    got = base.stage("grutopia", oid, tmp_path / "out")
    assert got == tmp_path / "out" / oid
    assert _tree(got) == _tree(cache / oid)
    with pytest.raises(KeyError, match="not in the catalog"):
        base.stage("grutopia", "c_nope", tmp_path / "out")


def test_objaverse_rigid_stages_the_run_root_layout(tmp_path, monkeypatch):
    import json
    key, uid = "objaverse_rigid__0001857bb75b4357a26e364905cf80d6", "0001857bb75b4357a26e364905cf80d6"
    root = Path(FIX) / key / "art_v2"
    _env(monkeypatch, "objaverse", "work", root)
    got = base.stage("objaverse_rigid", uid, tmp_path / "out")
    assert got == tmp_path / "out" / "work" / uid
    src = root / "work" / uid
    assert _tree(got / "pkg_rigid") == _tree(src / "pkg_rigid")
    for f in ("route.json", "parts.json", "object_prior.json", "emit_rigid.json"):
        assert (got / f).read_bytes() == (src / f).read_bytes()
    assert not (got / "g4.json").exists()                  # a result, not an input
    routed = json.loads((tmp_path / "out" / "intake" / "routes.json").read_text())["routed"]
    full = json.loads((root / "intake" / "routes.json").read_text()).get("routed", {})
    assert routed == {uid: full.get(uid, {})}
    assert base.stage("objaverse_rigid", uid, None) == src  # staged in place: no copy


def test_generic_urdf_converts_to_the_staged_layout(tmp_path):
    urdf_dir = tmp_path / "in"
    shutil.copytree(Path(FIX) / "generic_urdf__0044d40f1bf8459783d93d1bd7c9b54e" / "urdf",
                    urdf_dir)
    got = base.stage("generic_urdf", str(urdf_dir / "model.urdf"), tmp_path / "out")
    assert got == tmp_path / "out" / "model"
    assert (got / "model.urdf").is_file() and (got / "model.json").is_file()


def test_generic_mjcf_and_unknown_sources_refuse(tmp_path):
    with pytest.raises(ValueError, match="nothing to stage"):
        base.stage("generic_mjcf", "x", tmp_path)
    with pytest.raises(ValueError, match="unknown source"):
        base.stage("nope", "x", tmp_path)
