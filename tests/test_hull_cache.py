"""The CoACD disk cache and the per-part budget."""
import numpy as np
import pytest
import trimesh

pytest.importorskip("coacd")             # the [refine] extra

from simsure.refine import meshprep  # noqa: E402


KW = dict(threshold=0.1, max_hulls=4, preprocess_mode="auto", merge=True, seed=0)


def _decompose_in_worker(cache_dir):
    """Runs INSIDE a daemonic pool worker — must be importable, so top level."""
    import os
    os.environ["SIMSURE_CACHE_HULLS"] = cache_dir
    meshprep.clear_cache()
    return len(meshprep.coacd_parts(_box(), budget_s=60, **KW))


def _box(sx=0.4, sy=0.3, sz=0.2, at=(0.0, 0.0, 0.0)):
    m = trimesh.creation.box(extents=(sx, sy, sz))
    return trimesh.Trimesh(vertices=np.asarray(m.vertices, float) + np.asarray(at, float),
                           faces=np.asarray(m.faces), process=False)


@pytest.fixture
def disk(monkeypatch, tmp_path):
    """Disk cache in tmp_path, real CoACD replaced by a counted stub."""
    monkeypatch.setenv("SIMSURE_CACHE_HULLS", str(tmp_path / "hulls"))
    meshprep.clear_cache()
    calls = []

    def stub(verts, faces, kw, budget_s):
        calls.append({"verts": len(verts), "budget_s": budget_s})
        v = np.asarray(verts, float)
        # one "hull" that is a shrunk copy — enough to be recognisably derived
        return [(v * 0.9, np.asarray(faces))]

    monkeypatch.setattr(meshprep, "_run_coacd", stub)
    return calls


def test_a_disk_hit_is_the_same_shape_at_the_same_size_and_nothing_else(disk, tmp_path,
                                                                       monkeypatch):
    """What may and may not be served from disk."""
    a = meshprep.coacd_parts(_box(), **KW)
    meshprep.clear_cache()                      # kill the in-process memo
    b = meshprep.coacd_parts(_box(), **KW)
    assert len(disk) == 1, "the second call must be served from disk"
    assert np.allclose(a[0].vertices, b[0].vertices, atol=1e-12)
    assert disk[0]["budget_s"] is None, "no budget asked for -> run in process"

    # a translated copy hits, and lands where it should
    meshprep.clear_cache()
    off = np.array([3.0, -1.0, 7.5])
    c = meshprep.coacd_parts(_box(at=off), **KW)
    assert len(disk) == 1, "translation is the one symmetry the key exploits"
    assert np.abs((c[0].vertices - a[0].vertices) - off).max() < 1e-9

    # twice the size is different geometry
    meshprep.clear_cache()
    meshprep.coacd_parts(_box(0.8, 0.6, 0.4), **KW)
    assert len(disk) == 2

    # so are different parameters
    meshprep.clear_cache()
    meshprep.coacd_parts(_box(), **{**KW, "threshold": 0.02})
    assert len(disk) == 3

    # a corrupt entry is a miss, not a crash
    for f in (tmp_path / "hulls").rglob("*.npz"):
        f.write_bytes(b"not an npz")
    meshprep.clear_cache()
    assert meshprep.coacd_parts(_box(), **KW)
    assert len(disk) == 4

    # and with the cache off, nothing is written at all
    monkeypatch.setenv("SIMSURE_CACHE_HULLS", "off")
    meshprep.clear_cache()
    assert meshprep.hull_cache_dir() is None
    for f in (tmp_path / "hulls").rglob("*.npz"):
        f.unlink()
    meshprep.coacd_parts(_box(), **KW)
    assert list(tmp_path.rglob("*.npz")) == []


# --- the budget -------------------------------------------------------------
# These run the real subprocess. Monkeypatching the child would prove nothing: the
# child must start from a daemonic pool worker, which no in-process stub can reproduce.

def test_a_recorded_timeout_binds_only_callers_who_would_not_have_waited_longer(
        monkeypatch, tmp_path):
    """The budget, end to end against the real subprocess."""
    def fresh(name):
        monkeypatch.setenv("SIMSURE_CACHE_HULLS", str(tmp_path / name))
        meshprep.clear_cache()

    # over budget raises rather than hanging, and reports the budget it was given
    fresh("a")
    with pytest.raises(meshprep.CoacdTimeout) as e:
        meshprep.coacd_parts(_box(), budget_s=0.001, **KW)
    assert e.value.budget_s == 0.001

    # the record is not re-paid, and it reports the RECORDED budget
    meshprep.clear_cache()
    ran = []
    with monkeypatch.context() as mp:
        mp.setattr(meshprep, "_run_coacd", lambda *a, **k: ran.append(1) or [])
        with pytest.raises(meshprep.CoacdTimeout) as e2:
            meshprep.coacd_parts(_box(), budget_s=0.001, **KW)
        assert e2.value.budget_s == 0.001
        assert ran == [], "the second run must not spend the budget again"

    # a caller willing to wait longer re-runs and gets hulls; so does one with no
    # budget at all
    meshprep.clear_cache()
    hulls = meshprep.coacd_parts(_box(), budget_s=120, **KW)
    assert hulls and all(len(h.vertices) for h in hulls)

    # the other half: the record has to be worth something, or it is not a cache.
    # Recorded at a budget nothing can meet. (A 5 s budget would not do: this box
    # decomposes in ~0.13 s, so there would be no timeout to record.)
    fresh("b")
    with pytest.raises(meshprep.CoacdTimeout):
        meshprep.coacd_parts(_box(), budget_s=0.002, **KW)
    ran = []
    with monkeypatch.context() as mp:
        mp.setattr(meshprep, "_run_coacd", lambda *a, **k: ran.append(1) or [])
        for budget in (0.002, 0.001):                 # equal, then smaller
            meshprep.clear_cache()
            with pytest.raises(meshprep.CoacdTimeout) as e3:
                meshprep.coacd_parts(_box(), budget_s=budget, **KW)
            # reports the budget the timeout was MEASURED at, not the caller's
            assert e3.value.budget_s == 0.002
        assert ran == [], "neither may re-spend the budget"
    meshprep.clear_cache()
    assert meshprep.coacd_parts(_box(), budget_s=None, **KW), "no budget likewise"

    # a timeout entry is verified against the stored shape like any other hit
    fresh("c")
    with pytest.raises(meshprep.CoacdTimeout):
        meshprep.coacd_parts(_box(0.4, 0.3, 0.2), budget_s=0.001, **KW)
    key = meshprep._disk_key(_box(0.4, 0.3, 0.2), dict(
        threshold=KW["threshold"], max_hulls=KW["max_hulls"],
        preprocess_mode=KW["preprocess_mode"], preprocess_resolution=None,
        resolution=None, mcts_max_depth=None, merge=KW["merge"], seed=KW["seed"],
        decimate_faces=None))
    other = trimesh.creation.icosphere(subdivisions=1, radius=0.2)
    other = trimesh.Trimesh(vertices=np.asarray(other.vertices),
                            faces=np.asarray(other.faces), process=False)
    assert meshprep._disk_load(key, other, np.zeros(3)) is None, (
        "a different shape on that key must be a miss, not a timeout")


def test_the_budget_works_from_a_daemonic_worker(tmp_path):
    """`run_one` lives in a `multiprocessing.Pool` worker, which is daemonic."""
    import multiprocessing as mp
    with mp.Pool(1) as pool:
        n = pool.apply(_decompose_in_worker, (str(tmp_path / "hulls"),))
    assert n >= 1, "a pool worker must be able to decompose at all"


def test_a_fresh_timeout_warns_on_stderr_and_a_replayed_one_does_not(
        disk, monkeypatch, capsys):
    """A timeout makes the build depend on the machine's load: one warning line on
    stderr naming the budget setting. A timeout the cache replays is reproducible: no
    warning."""
    def slow(verts, faces, kw, budget_s):
        raise meshprep.CoacdTimeout(budget_s, len(verts), len(faces))
    monkeypatch.setattr(meshprep, "_run_coacd", slow)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    with pytest.raises(meshprep.CoacdTimeout):
        meshprep.coacd_parts(_box(), budget_s=60, **KW)
    got = capsys.readouterr()
    assert got.out == "" and got.err.count("\n") == 1
    assert "60 s budget on a 8v/12f part" in got.err and "OMP_NUM_THREADS=1" in got.err
    assert "SIMSURE_REFINE_COACD_BUDGET_S" in got.err
    meshprep.clear_cache()
    with pytest.raises(meshprep.CoacdTimeout):
        meshprep.coacd_parts(_box(), budget_s=60, **KW)        # replayed from the cache
    assert capsys.readouterr().err == ""


# --- the knobs and the in-process memo ---------------------------------------

def test_the_memo_degrades_instead_of_wiping_or_crashing(monkeypatch):
    v = meshprep._coacd_version()
    assert v not in ("unknown", "unimportable"), v

    monkeypatch.setenv("SIMSURE_CACHE_HULLS", "off")
    monkeypatch.setenv("SIMSURE_CACHE_COACD_MEMO", "3")     # read per store, not at import
    monkeypatch.setattr(meshprep, "_run_coacd",
                        lambda v, f, kw, b: [(np.asarray(v, float), np.asarray(f))])
    meshprep.clear_cache()
    for i in range(5):
        meshprep.coacd_parts(_box(0.4 + i * 0.1, 0.3, 0.2), **KW)
    assert meshprep.cache_stats()["entries"] == 3, "cap holds, and it is not a wipe"


def test_readonly_reads_hits_and_stores_nothing(disk, tmp_path, monkeypatch):
    """SIMSURE_CACHE_READONLY: a stored entry is still served; a miss is
    computed but not written (runs while the cache's disk is under its floor)."""
    meshprep.coacd_parts(_box(), **KW)                      # stores one entry
    n_files = len(list((tmp_path / "hulls").rglob("*.npz")))
    monkeypatch.setenv("SIMSURE_CACHE_READONLY", "1")
    meshprep.clear_cache()
    calls = len(disk)
    meshprep.coacd_parts(_box(), **KW)                      # disk hit: no CoACD call
    assert len(disk) == calls
    meshprep.clear_cache()
    meshprep.coacd_parts(_box(0.7, 0.5, 0.3), **KW)          # miss: computed, not stored
    assert len(disk) == calls + 1
    assert len(list((tmp_path / "hulls").rglob("*.npz"))) == n_files


def test_write_tier_reads_main_and_writes_only_to_the_tier(disk, tmp_path, monkeypatch):
    """SIMSURE_CACHE_WRITE: main-cache entries still hit; misses land in the
    write tier only (main cache's disk full, runs on another disk)."""
    meshprep.coacd_parts(_box(), **KW)                      # entry in the main cache
    main_n = len(list((tmp_path / "hulls").rglob("*.npz")))
    monkeypatch.setenv("SIMSURE_CACHE_WRITE", str(tmp_path / "tier"))
    meshprep.clear_cache()
    calls = len(disk)
    meshprep.coacd_parts(_box(), **KW)                      # hit from the main cache
    assert len(disk) == calls
    meshprep.clear_cache()
    meshprep.coacd_parts(_box(0.7, 0.5, 0.3), **KW)          # miss -> write tier
    assert len(list((tmp_path / "hulls").rglob("*.npz"))) == main_n
    assert len(list((tmp_path / "tier").rglob("*.npz"))) == 1
    meshprep.clear_cache()
    meshprep.coacd_parts(_box(0.7, 0.5, 0.3), **KW)          # now a hit from the tier
    assert len(disk) == calls + 1


def test_a_timeout_warns_once_per_part(monkeypatch, capsys):
    """The repair steps decompose one part several times: one warning per part per run."""
    monkeypatch.setattr(meshprep, "_WARNED", set())
    for _ in range(4):
        meshprep.warn_timeout(meshprep.CoacdTimeout(60, 40, 60))
    meshprep.warn_timeout(meshprep.CoacdTimeout(60, 41, 62))
    assert capsys.readouterr().err.count("CoACD ran out") == 2
