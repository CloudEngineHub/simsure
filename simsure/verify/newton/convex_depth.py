"""Exact penetration depth of two convex shapes, numpy only (replaces `mj_geomDistance`
for G2 / S1 / A4).

Newton's convex narrow phase (MPR) measures depth along the centre-to-centre portal ray,
which over-reads on elongated hulls (a thin clock hand: 24.7 mm vs 2.78 mm exact). The
gates ask for the minimum translation distance, so they re-measure each touching pair.

Depth = the distance from the origin to the boundary of the configuration-space obstacle
``A - B`` when the origin is inside it, else 0. Algorithm: an expanding polytope (EPA)
whose hull is rebuilt by qhull each round instead of patched by hand. Start from the
support points of ``A - B`` along 26 directions; each round take the hull face with the
largest plane offset ``c`` (``n.x + c <= 0`` inside):

* origin outside or on that face (``c >= 0``): if ``A - B`` has no point past the face
  (``n.S(n) <= 0``) the shapes are separated or touching -> 0; else add ``S(n)``;
* origin inside every face: the face is the nearest one (distance ``-c``); if the
  support along it is no farther (``n.S(n) + c <= tol``) the depth is ``-c``, else add it.

Every polytope is inside ``A - B``, so its nearest-face distance is a lower bound and the
support along that face an upper bound; they meet on a polytope pair (MuJoCo convex-
hulls every mesh geom, as here) and within ``tol`` on a curved primitive.
"""
from __future__ import annotations

import numpy as np

from simsure.core import mjproto as MP

_DIRS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                  if (x, y, z) != (0, 0, 0)], float)
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]
MAX_ITER = 300


class Convex:
    """A convex shape in world coordinates with a support function: ``points`` (a hull's
    vertices), or a primitive (MuJoCo geom type and size, world position and rotation)."""

    def __init__(self, points=None, *, gtype: int | None = None, size=None, pos=None,
                 rot=None):
        self.points = None if points is None else np.asarray(points, float)
        self.gtype, self.size = gtype, None if size is None else np.asarray(size, float)
        self.pos = np.zeros(3) if pos is None else np.asarray(pos, float)
        self.rot = np.eye(3) if rot is None else np.asarray(rot, float).reshape(3, 3)

    def support(self, n: np.ndarray) -> np.ndarray:
        if self.points is not None:
            return self.points[int(np.argmax(self.points @ n))]
        m = self.rot.T @ n                                      # local direction
        s, t = self.size, self.gtype
        if t == MP.GEOM_SPHERE:
            loc = s[0] * m / (np.linalg.norm(m) or 1.0)
        elif t == MP.GEOM_BOX:
            loc = np.where(m >= 0.0, 1.0, -1.0) * s[:3]
        elif t == MP.GEOM_CAPSULE:
            loc = np.array([0.0, 0.0, s[1] if m[2] >= 0 else -s[1]]) \
                + s[0] * m / (np.linalg.norm(m) or 1.0)
        elif t == MP.GEOM_CYLINDER:
            r = np.array([m[0], m[1], 0.0])
            nr = float(np.linalg.norm(r))
            loc = (s[0] * r / nr if nr > 1e-12 else np.zeros(3)) \
                + np.array([0.0, 0.0, s[1] if m[2] >= 0 else -s[1]])
        elif t == MP.GEOM_ELLIPSOID:
            dm = s[:3] * m
            loc = s[:3] * dm / (np.linalg.norm(dm) or 1.0)
        else:
            raise ValueError(f"no support function for geom type {t}")
        return self.pos + self.rot @ loc

    def extent(self) -> float:
        if self.points is not None:
            return float(np.linalg.norm(np.ptp(self.points, axis=0)))
        return 2.0 * float(np.linalg.norm(self.size[:3]))


def penetration_depth(a: Convex, b: Convex, *, rtol: float = 1e-9) -> float:
    """Minimum translation that separates ``a`` and ``b`` (m); 0 when they are apart or
    only touch."""
    from scipy.spatial import ConvexHull, QhullError

    def S(n):
        return a.support(n) - b.support(-n)

    scale = a.extent() + b.extent()
    tol = 1e-12 + rtol * scale
    pts = [S(d) for d in _DIRS]
    keys = {tuple(np.round(p, 12)) for p in pts}
    for _ in range(MAX_ITER):
        try:
            hull = ConvexHull(np.asarray(pts))
        except QhullError:
            return 0.0                       # A - B has no volume: nothing to penetrate
        eq = hull.equations
        k = int(np.argmax(eq[:, 3]))
        n, c = eq[k, :3], float(eq[k, 3])
        w = S(n)
        reach = float(n @ w)
        if c >= -tol:                        # origin outside or on this face
            if reach <= tol:
                return 0.0
        elif reach + c <= tol:               # nearest face, nothing beyond it
            return -c
        key = tuple(np.round(w, 12))
        if key in keys:                      # no new support: converged
            return max(-c, 0.0)
        keys.add(key)
        pts.append(w)
    return max(-c, 0.0)
