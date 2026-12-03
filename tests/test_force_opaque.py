"""`prior_views.force_opaque` — why a real door rendered as a blank sheet."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from simsure.priors.author.views import force_opaque


class _Mat:
    def __init__(self, bcf, mode=None):
        self.baseColorFactor = bcf
        self.alphaMode = mode


def _scene(mat):
    m = trimesh.creation.box(extents=(1, 1, 1))
    m.visual = trimesh.visual.TextureVisuals(material=mat)
    return trimesh.Scene({"g": m})


def test_alpha_is_forced_in_both_encodings_and_nowhere_else():
    """Every case of the fix, and its count."""
    u8 = _Mat(np.array([200, 180, 160, 0], dtype=np.uint8), "MASK")
    assert force_opaque(_scene(u8)) > 0
    assert u8.baseColorFactor[-1] == 255
    assert u8.alphaMode == "OPAQUE"

    f = _Mat(np.array([0.8, 0.7, 0.6, 0.0], dtype=np.float64), "BLEND")
    force_opaque(_scene(f))
    assert f.baseColorFactor[-1] == pytest.approx(1.0)
    assert f.alphaMode == "OPAQUE"

    fine = _Mat(np.array([200, 180, 160, 255], dtype=np.uint8), None)
    assert force_opaque(_scene(fine)) == 0
    assert fine.baseColorFactor[-1] == 255
    assert fine.alphaMode is None

    nobcf = _Mat(None, "MASK")
    force_opaque(_scene(nobcf))
    assert nobcf.alphaMode == "OPAQUE"

    bare = trimesh.Scene({"g": trimesh.creation.box(extents=(1, 1, 1))})
    assert force_opaque(bare) == 0
