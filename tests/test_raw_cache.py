"""The shared raw-object cache: a hit must be free, and a partial stage must not count."""
import json

import pytest

from simsure.sources import staging as stage_protocol
from simsure.sources.physxverse import fetch


def _fake_extract(oid, out_dir):
    """Stand-in for `fetch_object`: writes the two files `_marker_ok` insists on."""
    d = out_dir / oid
    (d / "partobj" / "0").mkdir(parents=True, exist_ok=True)
    (d / f"{oid}.json").write_text('{"label": "cupboard"}')
    (d / f"{oid}.urdf").write_text("<robot/>")
    (d / "partobj" / "0" / "0.obj").write_text("v 0 0 0\n")
    return d


@pytest.fixture
def staging(monkeypatch, tmp_path):
    """Cache pointed at tmp_path, extraction stubbed and counted."""
    calls = []
    monkeypatch.setenv("SIMSURE_SOURCES_PHYSXVERSE_CACHE", str(tmp_path / "cache"))

    def counted(oid, out_dir):
        calls.append(oid)
        return _fake_extract(oid, out_dir)

    monkeypatch.setattr(fetch, "fetch_object", counted)
    return calls


def test_only_a_complete_current_stage_is_a_hit_and_a_hit_is_free(staging, tmp_path):
    assert fetch.is_staged("obj1") is False

    root_a = fetch.stage_object("obj1", tmp_path / "run_a")
    root_b = fetch.stage_object("obj1", tmp_path / "run_b")
    assert len(staging) == 1, "a cache hit must not re-extract"
    assert root_a == root_b
    assert fetch.is_staged("obj1") is True
    # Converters do `Path(src_root) / oid` — the contract that makes the cache a
    # drop-in for a per-run staging directory.
    assert (root_b / "obj1" / "obj1.urdf").exists()
    assert (root_b / "obj1" / "obj1.json").exists()
    assert [p.name for p in (tmp_path / "cache").iterdir()
            if p.name.startswith(".staging-")] == []

    marker = tmp_path / "cache" / "obj1" / stage_protocol.STAGE_MARKER

    # an unmarked directory is a partial stage, not a hit
    marker.unlink()
    fetch.stage_object("obj1", tmp_path / "run")
    assert len(staging) == 2

    # a marker from an older format is not a hit
    marker.write_text(json.dumps({"oid": "obj1", "version": fetch.STAGE_VERSION - 1}))
    fetch.stage_object("obj1", tmp_path / "run")
    assert len(staging) == 3

    # a truncated marker is not a hit
    marker.write_text("")
    fetch.stage_object("obj1", tmp_path / "run")
    assert len(staging) == 4

    # a stage missing files is not a hit
    (tmp_path / "cache" / "obj1" / "partobj" / "0" / "0.obj").unlink()
    fetch.stage_object("obj1", tmp_path / "run")
    assert len(staging) == 5, "a short stage must re-extract, not count as a hit"

    # ... but files ADDED beside the object are not missing files
    root = fetch.stage_object("obj1", tmp_path / "run")
    (root / "obj1" / "views.png").write_bytes(b"png")
    (root / "obj1" / "object_prior.json").write_text("{}")
    fetch.stage_object("obj1", tmp_path / "run")
    assert len(staging) == 5


def test_the_cache_degrades_where_it_may_and_raises_where_it_must(monkeypatch,
                                                                  tmp_path):
    """The pair in the middle is the point."""
    # -- cache off: every run stages for itself
    calls = []
    monkeypatch.setenv("SIMSURE_SOURCES_PHYSXVERSE_CACHE", "off")
    monkeypatch.setattr(fetch, "fetch_object",
                        lambda oid, d: (calls.append(oid), _fake_extract(oid, d))[1])
    a = fetch.stage_object("obj1", tmp_path / "run_a")
    b = fetch.stage_object("obj1", tmp_path / "run_b")
    assert a == tmp_path / "run_a" and b == tmp_path / "run_b"
    assert len(calls) == 2
    assert fetch.raw_cache_dir() is None

    # -- an unwritable cache root falls back to the run directory
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    blocked.chmod(0o500)                      # readable, not writable
    monkeypatch.setattr(stage_protocol, "_cache_warned", False)
    monkeypatch.setenv("SIMSURE_SOURCES_PHYSXVERSE_CACHE", str(blocked / "cache"))
    monkeypatch.setattr(fetch, "fetch_object", _fake_extract)
    try:
        root = fetch.stage_object("obj1", tmp_path / "run_c")
        assert root == tmp_path / "run_c", "an unwritable cache must fall back, not raise"
        assert (root / "obj1" / "obj1.urdf").exists()
    finally:
        blocked.chmod(0o700)

    # -- a failed extraction propagates and leaves no hit behind
    monkeypatch.setenv("SIMSURE_SOURCES_PHYSXVERSE_CACHE", str(tmp_path / "cache"))

    def broken(oid, out_dir):
        (out_dir / oid).mkdir(parents=True, exist_ok=True)
        raise FileNotFoundError(f"{oid}: staged 0 archive entries but no {oid}.json")

    monkeypatch.setattr(fetch, "fetch_object", broken)
    with pytest.raises(FileNotFoundError):
        fetch.stage_object("obj2", tmp_path / "run_d")
    assert not (tmp_path / "cache" / "obj2").exists(), "a failure must leave no hit behind"

    # -- two workers stage the same object: no lock, and neither ends up with nothing
    monkeypatch.setattr(fetch, "fetch_object", _fake_extract)
    fetch.stage_object("obj3", tmp_path / "run_e")
    assert (tmp_path / "cache" / "obj3").exists()
    # the second stager cannot see the hit (marker hidden), so it extracts and then
    # loses the rename; it must still return a usable root rather than raising
    real_marker_ok = stage_protocol.marker_ok
    seen = {"n": 0}

    def blind_once(d, oid, version):
        # `version` is passed by `stage_into`, which is release-agnostic: each release
        # carries its own STAGE_VERSION.
        seen["n"] += 1
        return False if seen["n"] == 1 else real_marker_ok(d, oid, version)

    monkeypatch.setattr(stage_protocol, "marker_ok", blind_once)
    loser = fetch.stage_object("obj3", tmp_path / "run_f")
    assert (loser / "obj3" / "obj3.urdf").exists()


def test_eviction_carries_the_vlm_answers_across(staging, tmp_path, monkeypatch):
    """A STAGE_VERSION bump is documented as routine — it must not bill the corpus again."""
    root = fetch.stage_object("obj1", tmp_path / "run")
    (root / "obj1" / "views.png").write_bytes(b"png")
    (root / "obj1" / "object_prior.json").write_text('{"class": {"value": "furniture"}}')
    (root / "obj1" / "object_grounding.json").write_text('{"grounding": {"value": "standing"}}')

    # the documented invalidation: every object becomes unmarked and re-stages
    monkeypatch.setattr(fetch, "STAGE_VERSION", fetch.STAGE_VERSION + 1)
    root = fetch.stage_object("obj1", tmp_path / "run")

    assert len(staging) == 2, "the bump must re-stage"
    kept = sorted(f.name for f in (root / "obj1").iterdir() if f.name.startswith("object_")
                  or f.name == "views.png")
    assert kept == ["object_grounding.json", "object_prior.json", "views.png"], kept
    assert (root / "obj1" / "object_prior.json").read_text() != ""
