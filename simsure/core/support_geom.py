"""Floor support geometry (G6, A8, restpose): 2-D convex hull, signed margin, area.

Pure numpy, no MuJoCo, so the MuJoCo-free Newton verifier and `simsure.sim.restpose`
share these with `simsure.sim.probe_scenes` (which re-exports them under its own
names).
"""
from __future__ import annotations

import numpy as np


def _cross2(a, b) -> float:
    """2-D cross product (``np.cross`` on 2-vectors is deprecated in NumPy 2)."""
    return float(a[0] * b[1] - a[1] * b[0])


def hull_2d(pts) -> np.ndarray:
    """Convex hull of (n, 2) points, counter-clockwise (Andrew's monotone chain).

    Fewer than three unique points come back as-is (a point or knife edge); the caller
    treats that as unstable.
    """
    p = np.unique(np.round(np.asarray(pts, dtype=float), 6), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(ordered):
        out: list[np.ndarray] = []
        for q in ordered:
            while len(out) >= 2 and _cross2(out[-1] - out[-2], q - out[-2]) <= 0:
                out.pop()
            out.append(q)
        return out

    lower, upper = half(p), half(p[::-1])
    hull = np.array(lower[:-1] + upper[:-1])
    return hull if len(hull) >= 3 else p


def polygon_margin(poly: np.ndarray, point) -> float:
    """Signed distance from ``point`` to a CCW convex polygon (+ inside). A point or
    line support is never inside: negative distance to it."""
    q = np.asarray(point, dtype=float)
    if len(poly) == 0:
        return float("-inf")
    if len(poly) == 1:
        return -float(np.linalg.norm(q - poly[0]))
    if len(poly) == 2:
        a, b = poly
        ab = b - a
        t = float(np.clip(np.dot(q - a, ab) / (np.dot(ab, ab) or 1.0), 0.0, 1.0))
        return -float(np.linalg.norm(q - (a + t * ab)))
    best = np.inf
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n = float(np.linalg.norm(e))
        if n < 1e-12:
            continue
        best = min(best, _cross2(e, q - a) / n)
    return float(best)


def weakest_direction(poly: np.ndarray, point) -> np.ndarray:
    """Unit xy direction toward the nearest support edge (easiest tipping direction)."""
    q = np.asarray(point, dtype=float)
    if len(poly) < 2:
        return np.array([1.0, 0.0])
    if len(poly) == 2:
        e = poly[1] - poly[0]
        n = np.array([-e[1], e[0]])
        nn = float(np.linalg.norm(n))
        return n / nn if nn > 1e-12 else np.array([1.0, 0.0])
    best_d, best_dir = np.inf, np.array([1.0, 0.0])
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n = float(np.linalg.norm(e))
        if n < 1e-12:
            continue
        d = _cross2(e, q - a) / n              # signed distance, + inside
        if d < best_d:
            best_d = d
            outward = np.array([e[1], -e[0]]) / n     # right of a->b == outside (CCW)
            best_dir = outward
    return best_dir


def _poly_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def analytic_tip_deg(margin_m, com_height_m):
    """Quasi-static tip angle ``atan(margin / com_height)`` in degrees; ``None`` when an
    input is missing or the margin is negative."""
    if margin_m is None or com_height_m is None:
        return None
    if not np.isfinite(margin_m) or margin_m < 0:
        return None
    if com_height_m <= 1e-6:
        return 90.0                 # CoM in the footprint plane: nothing to tip over
    return round(float(np.degrees(np.arctan(float(margin_m) / float(com_height_m)))), 2)
