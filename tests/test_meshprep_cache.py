"""meshprep shape memo: repeated parts must hit the cache, distinct parts must not."""
from __future__ import annotations

import sys

import numpy as np
import pytest
import trimesh

from simsure.refine import meshprep


class FakeCoacd:
    """Stand-in for the ``coacd`` module; splits any mesh into 2 half-hulls."""

    def __init__(self):
        self.calls = 0

    # module surface used by meshprep
    def set_log_level(self, lvl):
        pass

    def Mesh(self, v, f):
        return (np.asarray(v), np.asarray(f))

    def run_coacd(self, cm, **kw):
        self.calls += 1
        v, _f = cm
        ctr = v.mean(0)
        out = []
        for sign in (+1, -1):
            box = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
            box.apply_translation(ctr + sign * np.array([0.25, 0.0, 0.0]))
            out.append((np.asarray(box.vertices), np.asarray(box.faces)))
        return out


@pytest.fixture
def fake(monkeypatch):
    meshprep.clear_cache()
    fc = FakeCoacd()
    monkeypatch.setitem(sys.modules, "coacd", fc)
    yield fc
    meshprep.clear_cache()


def _box(extents=(1.0, 2.0, 3.0), at=(0, 0, 0)):
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(np.asarray(at, float))
    return trimesh.Trimesh(vertices=m.vertices, faces=m.faces, process=False)


PARAMS = dict(threshold=0.05, max_hulls=24)


def test_the_memo_hits_on_translation_alone_and_hands_back_a_private_copy(fake):
    """Every hit/miss decision the memo makes, in one place."""
    # a translated copy hits, and comes back translated by the centroid delta
    ha = meshprep.coacd_parts(_box(at=(0, 0, 0)), **PARAMS)
    hb = meshprep.coacd_parts(_box(at=(0, 5.0, 0)), **PARAMS)
    assert fake.calls == 1, "translated duplicate should not re-run CoACD"
    assert len(ha) == len(hb) == 2
    da = np.vstack([h.vertices for h in ha]).mean(0)
    db = np.vstack([h.vertices for h in hb]).mean(0)
    assert np.allclose(db - da, [0, 5.0, 0], atol=1e-9)

    # the returned hulls are the caller's: mutating them does not poison the memo
    for h in ha:
        h.apply_translation([100.0, 0, 0])
    again = meshprep.coacd_parts(_box(at=(0, 0, 0)), **PARAMS)
    assert fake.calls == 1
    assert np.vstack([h.vertices for h in again]).mean(0)[0] == pytest.approx(0.0,
                                                                             abs=1e-9)

    # float32 round-trip noise still hits
    meshprep.clear_cache()
    fake.calls = 0
    a = _box(extents=(23.7, 7.9, 15.2))
    b = trimesh.Trimesh(vertices=np.asarray(a.vertices) + 40.0, faces=a.faces,
                        process=False)
    b.vertices = b.vertices.astype(np.float32).astype(np.float64)
    meshprep.coacd_parts(a, **PARAMS)
    meshprep.coacd_parts(b, **PARAMS)
    assert fake.calls == 1

    # a different shape, a ROTATED copy, and different parameters all miss
    meshprep.clear_cache()
    fake.calls = 0
    base = _box(extents=(1, 2, 3))
    meshprep.coacd_parts(base, **PARAMS)
    meshprep.coacd_parts(_box(extents=(1, 2, 9)), **PARAMS)
    rot = base.copy()
    rot.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
    meshprep.coacd_parts(trimesh.Trimesh(vertices=rot.vertices, faces=rot.faces,
                                         process=False), **PARAMS)
    assert fake.calls == 3
    meshprep.coacd_parts(base, threshold=0.08, max_hulls=24)
    meshprep.coacd_parts(base, threshold=0.05, max_hulls=8)
    assert fake.calls == 5

    # cache=False bypasses it entirely
    meshprep.coacd_parts(base, cache=False, **PARAMS)
    meshprep.coacd_parts(base, cache=False, **PARAMS)
    assert fake.calls == 7

    # the tolerance the hit/miss decision rests on, at both sides of the band
    big = _box(extents=(10, 10, 10))
    scale = float(np.abs(np.asarray(big.vertices)
                         - np.asarray(big.vertices).mean(0)).max())
    near, far = big.copy(), big.copy()
    near.vertices = np.asarray(near.vertices) + 0.0
    near.vertices[0] += 0.1 * meshprep.SHAPE_TOL * scale
    far.vertices = np.asarray(far.vertices) + 0.0
    far.vertices[0] += 10.0 * meshprep.SHAPE_TOL * scale
    assert meshprep._same_shape(big, near)
    assert not meshprep._same_shape(big, far)


def test_converters_pass_the_depth_cap(monkeypatch):
    """The rigid converter requests the capped MCTS depth."""
    from simsure.refine.rigid_package import ladder

    seen = {}
    monkeypatch.setattr(meshprep, "coacd_parts", lambda m, **k: seen.update(k) or [])
    ladder._coacd(_box(extents=(1, 1, 1)), max_hulls=4)
    assert seen["mcts_max_depth"] == meshprep.MCTS_MAX_DEPTH


def test_coacd_hulls_come_back_in_one_order_whatever_order_coacd_used(fake, monkeypatch):
    """CoACD's hull order follows its thread scheduling; the geom order it becomes sets
    MuJoCo's contact order, so a marginal leaf opened on one build and stuck on the
    next. The same hulls in any order must give the same list."""
    fwd = fake.run_coacd
    monkeypatch.setattr(fake, "run_coacd", lambda cm, **kw: fwd(cm, **kw)[::-1])
    a = meshprep.coacd_parts(_box(), cache=False, **PARAMS)
    monkeypatch.setattr(fake, "run_coacd", fwd)
    b = meshprep.coacd_parts(_box(), cache=False, **PARAMS)
    assert [h.vertices.mean(0).tolist() for h in a] == [h.vertices.mean(0).tolist() for h in b]
    assert [h.vertices.mean(0)[0] for h in a] == sorted(h.vertices.mean(0)[0] for h in a)
