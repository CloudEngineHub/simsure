"""A visual mesh needs AREA, not thickness -- and the collider test is the wrong one."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from simsure.refine.meshprep import MIN_SURFACE_AREA, degenerate, degenerate_visual


def _quad(w=1.0, h=1.0) -> trimesh.Trimesh:
    """A flat panel: real area, ZERO thickness. Loadable as a visual geom."""
    v = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], float)
    return trimesh.Trimesh(vertices=v, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                           process=False)


def _collapsed() -> trimesh.Trimesh:
    """Vertices and faces, but every face degenerate: EXACTLY zero area."""
    v = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)
    return trimesh.Trimesh(vertices=v, faces=np.array([[0, 1, 2], [1, 2, 3]]),
                           process=False)


class _NanArea:
    vertices = np.zeros((4, 3))
    area = float("nan")


class _TwoVerts:
    vertices = np.zeros((2, 3))


@pytest.mark.parametrize("mesh,ok", [
    (_quad, True),                              # the 19 false positives: no thickness, loads
    (lambda: _quad(w=1e-6, h=1e-6), True),      # 1e-12 m^2: the floor is exactly zero
    (_collapsed, False),                        # zero area
    (_NanArea, False),                          # `not (a > floor)`: NaN falls on reject
    (_TwoVerts, False),                         # too few vertices for any face
])
def test_a_visual_mesh_is_judged_by_its_area(mesh, ok):
    """Not 1e-9: a corpus asset sits at 4.585e-11 and loads."""
    assert MIN_SURFACE_AREA == 0.0
    why = degenerate_visual(mesh())
    assert (why is None) is ok
    if mesh is _collapsed:
        assert "surface area" in why


def test_the_collider_test_still_rejects_a_flat_panel_and_zero_area():
    """`degenerate` is not weakened: a zero-thickness hull is genuinely unbuildable."""
    why = degenerate(_quad())
    assert why is not None and "planar" in why
    assert degenerate(_collapsed()) is not None
