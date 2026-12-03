"""The adaptive re-decomposition: when it fires, when it must not, and what it keeps."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from simsure.refine import meshprep
from simsure.refine.convert import build as CB, hulls as H, roles, hulls as CH
from simsure.refine.convert.build import BuildLog


def _box(sx=1.0, sy=1.0, sz=1.0):
    return trimesh.creation.box(extents=(sx, sy, sz))


def _hollow_box(outer=2.0, wall=0.15):
    """A carcass: outer shell plus an inner shell, i.e. a box with a cavity."""
    o = trimesh.creation.box(extents=(outer, outer, outer))
    i = trimesh.creation.box(extents=(outer - 2 * wall,) * 3)
    return trimesh.util.concatenate([o, i])


class _Stub:
    """Enough Converter for `_refine_hulls`, which needs no meshes of its own."""
    _refine_hulls = CB.Converter._refine_hulls

    def __init__(self, **kw):
        self.log = BuildLog()
        self.notes = []
        self.coacd_threshold = roles.COACD_THRESHOLD
        self.coacd_max_hulls = roles.COACD_MAX_HULLS
        self.uses_coacd_colliders = kw.get("coacd_colliders", True)
        self.handle_geom_name = None
        self._out_sign = 1.0


class _NoRepairs(_Stub):
    """Collider quality is held constant down the ladder: the retry reads no Repairs field."""

    @property
    def repairs(self):
        raise AssertionError("_refine_hulls read a Repairs field")


def test_the_retry_fires_only_for_a_swallowed_handle_and_only_if_it_finds_one(
        monkeypatch):
    m = _box(2, 2, 2)

    # -- a healthy decomposition is left alone
    called = []
    with monkeypatch.context() as mp:
        mp.setattr(meshprep, "coacd_parts", lambda *a, **k: called.append(k) or [])
        healthy = [_box(0.2, 0.2, 0.2) for _ in range(26)]   # tiny hulls, low fill
        s = _NoRepairs()
        assert s._refine_hulls(healthy, m, part=1, static=True) is healthy
        assert not called, "re-decomposed a decomposition that was fine"
        assert not s.log.adaptive_refined

    # -- a swallowed handle: retry unmerged, and keep it when something protrudes
    swallowed = [_box(1.4, 1.4, 1.4), _box(1.3, 1.3, 1.3)]   # 2 hulls, 62 %, no cavity
    better = [_box(0.3, 1.9, 1.9) for _ in range(5)]
    seen = {}

    def fake(mesh, **kw):
        seen.update(kw)
        return better

    with monkeypatch.context() as mp:
        # nothing protrudes in the original; the retry finds one. That difference is
        # the whole point of the retry, so it is what the accept test keys on.
        mp.setattr(meshprep, "coacd_parts", fake)
        mp.setattr(CH, "_handle_hulls_from", lambda hs, sign: [0] if hs is better else [])
        s = _NoRepairs(coacd_colliders=True)
        assert s._refine_hulls(swallowed, m, part=7, static=False) is better
        assert seen["merge"] is False, "the retry must unmerge, or it repeats the failure"
        assert seen["threshold"] < roles.COACD_THRESHOLD
        assert s.log.adaptive_refined and s.log.adaptive_refined[0]["protruding"] == 1

    # -- a retry that still finds no handle is DISCARDED, however many hulls it made
    more = [_box(0.3, 1.9, 1.9) for _ in range(9)]       # MORE hulls, but still no grab
    with monkeypatch.context() as mp:
        mp.setattr(meshprep, "coacd_parts", lambda mesh, **k: more)
        mp.setattr(CH, "_handle_hulls_from", lambda hs, sign: [])
        s = _NoRepairs(coacd_colliders=True)
        assert s._refine_hulls(swallowed, m, part=8, static=False) is swallowed
        assert not s.log.adaptive_refined, "a retry that found nothing was recorded as a repair"
        assert any("still nothing protrudes" in n for n in s.notes)

        # -- and a STATIC part never takes the branch at all
        ran = []
        mp.setattr(meshprep, "coacd_parts", lambda *a, **k: ran.append(1) or [])
        s2 = _NoRepairs(coacd_colliders=True)
        assert s2._refine_hulls(swallowed, m, part=8, static=True) is swallowed
        assert not ran


def test_a_filled_cavity_is_counted_only_where_there_was_a_cavity(monkeypatch):
    monkeypatch.setattr(meshprep, "coacd_parts", lambda *a, **k: [])

    # the discriminator itself, and its answer on a zero-area part (their meshes
    # include those; it must answer, not raise)
    assert not H._is_hollow(_box(2, 2, 2)), "a solid box read as hollow"
    assert H._is_hollow(_hollow_box()), "a box with a cavity read as solid"
    empty = trimesh.Trimesh(vertices=np.zeros((3, 3)), faces=np.array([[0, 1, 2]]),
                            process=False)
    assert H._is_hollow(empty) is False

    # a solid part at 100 % fill is not a lost cavity
    s = _Stub()
    s._refine_hulls([_box(2, 2, 2)], _box(2, 2, 2), part=10, static=True)
    assert not s.log.cavity_filled, "a solid part was recorded as a lost cavity"

    # a HOLLOW part filled to one hull is recorded — and not re-decomposed
    s = _Stub()
    hulls = [_box(2, 2, 2)]
    out = s._refine_hulls(hulls, _hollow_box(), part=11, static=True)
    assert out is hulls, "the cavity branch must not re-decompose; it cannot fix this"
    assert s.log.cavity_filled == [{"part": 11, "fill": 1.0, "hulls": 1}]
    assert not s.log.adaptive_refined, "recorded as a repair; it is a defect count"

    # a hollow part that KEPT its cavity is not recorded
    s = _Stub()
    s._refine_hulls([_box(0.2, 2, 2), _box(0.2, 2, 2)],   # walls only, low fill
                    _hollow_box(), part=12, static=True)
    assert not s.log.cavity_filled


def test_a_degenerate_piece_does_not_crash_the_refine(monkeypatch):
    """CoACD can return a 3-vertex piece, on which the fill sum raises QhullError
    QH6214 and the per-joint sweep and A5 go unmeasured. The piece counts 0 volume here;
    `_survivors` drops it like a sliver."""
    tri = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]],
                          process=False)
    flat = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
                           faces=[[0, 1, 2], [1, 3, 2]], process=False)
    assert H._hull_vol(tri) == 0.0 and H._hull_vol(flat) == 0.0
    assert H._hull_vol(_box(1, 2, 3)) == pytest.approx(6.0)
    better = [_box(0.3, 1.9, 1.9), tri]
    monkeypatch.setattr(meshprep, "coacd_parts", lambda mesh, **k: better)
    monkeypatch.setattr(CH, "_handle_hulls_from", lambda hs, sign: [0] if hs is better else [])
    s = _Stub(coacd_colliders=True)
    assert s._refine_hulls([_box(1.4, 1.4, 1.4), tri], _box(2, 2, 2), part=3,
                           static=False) is better
    kept, slivers = CH.survivors(better, thicken=False)
    assert len(kept) == 1 and slivers == 1
