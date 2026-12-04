"""The one home for the CoACD invocation, the degenerate-mesh filter and the hull caches.

``coacd_parts`` is the entry point converters use; the ``coacd.run_coacd`` call lives in
``_run_coacd`` (in-process) and ``_coacd_child`` (the budgeted subprocess). Each caller
passes its own parameter profile (tuned per use). `degenerate`, `thicken`, `fmt`,
`MIN_THICKNESS` and `MIN_HULL_VOL` are shared by every converter.

Note: ``preprocess_resolution`` (manifold voxelization) and ``resolution`` (sampling) are
different CoACD knobs; do not merge them.

Cost model (one 4-part asset): runtime tracks CoACD's MCTS search, not mesh size. A
352-vertex drawer front can cost 48 s while a 744-vertex one costs 1.6 s. Knobs, vs the
uncapped baseline (157 s), with hull-volume/convex-hull-volume as the fidelity check
(higher = fatter colliders, which is what jams drawers):

    resolution=500            151 s (1.04x)  no effect
    max_hulls=8               166 s (0.9x)   slower and fatter; it is a post-merge
                                             cap, not a search limiter
    preprocess_resolution=30   95 s (1.66x)  fatter hulls
    mcts_max_depth=2           90 s (1.75x)  fidelity unchanged

Hence ``MCTS_MAX_DEPTH`` below.

Mass/material policy lives in ``materials.py`` (what a part is made of) and
``properties.py`` (the bake: LEAF_MASS_KG, STATIC_MASS_KG, HANDLE_MASS_KG,
MassPolicy). Converters must use those, not re-declare a density.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import trimesh

from simsure import config as _config

# Depth cap for CoACD's MCTS split search. 1.75x faster at unchanged hull
# fidelity (see the cost model above); callers pass it explicitly rather than
# defaulting it here, so each profile stays readable at its call site.
MCTS_MAX_DEPTH = 2

# --- the degenerate filter ---------------------------------------------------
# One copy for every converter; only the CoACD profile is per caller.

#: m; thinner than this in any axis and it is a plane, not a solid
MIN_THICKNESS = 1e-3
#: m^3; below this MuJoCo rejects the mesh outright
MIN_HULL_VOL = 1e-9
#: m^2; MuJoCo refuses a mesh with "mesh surface area is too small", and it does so for
#: a visual geom too -- which no gate compiles on its own.
#:
#: Strictly zero, and that bound is measured: the meshes MuJoCo rejects have an area of
#: exactly 0.0 m^2, while some accepted meshes sit near 1e-11 m^2 and load, so any
#: positive floor rejects good assets. Vertex count does not separate these either: a
#: mesh can carry 55k vertices with every face degenerate.
MIN_SURFACE_AREA = 0.0


def degenerate_visual(m: trimesh.Trimesh) -> str | None:
    """Why MuJoCo will refuse this mesh as a VISUAL geom, or None if it will not.

    A far weaker test than :func:`degenerate`, deliberately. That one asks "can this be
    a convex collider", and a visual mesh never needs a hull -- so its planar and
    hull-volume clauses do not apply (on converted carcasses, `degenerate` flags many
    meshes that load fine as visuals, by `planar: thinnest axis` alone). A
    zero-thickness visual panel is fine; a zero-area one is not, and MuJoCo says exactly that ("mesh surface area is too
    small") for a `density=0` non-colliding geom.

    So the whole test is: does it have any area at all?
    """
    if len(m.vertices) < 3:
        return f"only {len(m.vertices)} vertices"
    try:
        a = float(m.area)
    except Exception as e:                                            # noqa: BLE001
        return f"area unmeasurable: {type(e).__name__}"
    if not (a > MIN_SURFACE_AREA):        # also catches NaN
        return f"surface area {a:.3e} m^2 below MuJoCo's floor"
    return None


def degenerate(m: trimesh.Trimesh) -> str | None:
    """Why this mesh cannot be a convex collider, or None if it can.

    Some source parts are perfectly flat (qhull: "all points have the same x
    coordinate"), i.e. zero-thickness panels. A plane has no volume, so qhull cannot
    build a hull and MuJoCo refuses the model. Catch it here rather than let the compile
    blow up on an asset we already claimed converted.

    Measures `trimesh.extents`, the axis-aligned box, not the smallest principal
    extent. A thin slab lying at an angle has a large axis-aligned box and a tiny
    principal thickness, so it is invisible here and a wafer to G7. That gap is what
    `refine.convert.hulls._wafer_hulls` and the `coacd_retry` step exist for. Do not
    "fix" it here without reading those.
    """
    if len(m.vertices) < 4:
        return f"only {len(m.vertices)} vertices"
    # Zero area, not zero thickness. A mesh can carry 55k vertices and a full extents
    # box while every face is degenerate, so neither the vertex count nor the thickness
    # test below sees it -- and MuJoCo refuses it with "mesh surface area is too small"
    # even as a non-colliding visual geom, which no gate compiles on its own.
    try:
        a = float(m.area)
    except Exception as e:                                            # noqa: BLE001
        return f"area unmeasurable: {type(e).__name__}"
    if not (a > MIN_SURFACE_AREA):        # also catches NaN
        return f"surface area {a:.3e} m^2 below MuJoCo's floor"
    ext = np.asarray(m.extents, float)
    if float(ext.min()) < MIN_THICKNESS:
        return f"planar: thinnest axis {ext.min() * 1e3:.3f} mm"
    try:
        if float(abs(m.convex_hull.volume)) < MIN_HULL_VOL:
            return f"hull volume {abs(m.convex_hull.volume):.2e} m^3 below MuJoCo's floor"
    except Exception as e:                                            # noqa: BLE001
        return f"qhull failed: {type(e).__name__}"
    return None


def thicken(m: trimesh.Trimesh, t: float = 6e-3) -> trimesh.Trimesh | None:
    """Extrude a planar part into a slab ``t`` thick so it becomes loadable.

    MuJoCo cannot compile a zero-thickness mesh at all -- qhull fails on the flat point
    set even for a non-colliding visual geom -- so a shelf given as a single quad makes
    the whole model unloadable. Offsetting the vertices either side of the thin axis and
    taking the hull turns it into the slab it was always meant to be.

    The axis-aligned thin axis is the right direction even for a rotated slab. Offsetting
    by t/2 along
    axis `a` separates the faces by t*|n.a| along the normal `n`, so a misaligned axis
    thickens less efficiently but still thickens. Over 200 random orientations of a
    0.05 mm slab it cleared G7's wafer test 200 times out of 200, using a median 15 %
    less volume than extruding along the true normal, and |n.a| never fell below 0.44.

    Every other axis under MIN_THICKNESS is opened to 2 x MIN_THICKNESS too (the hull of
    the Minkowski sum with a box). A needle or a speck is sub-mm in two or three axes, so
    extruding only the thinnest would leave a slab still `planar` to `degenerate`, and
    the part would be lost. A part thin in one axis only gets the plain slab.
    Mass does not move with this: the material rule reads the raw part, not its hull.
    """
    try:
        ext = np.asarray(m.extents, float)
        ax = int(np.argmin(ext))
        offs = []
        for a in range(3):
            if a == ax or ext[a] < MIN_THICKNESS:
                o = np.zeros(3)
                o[a] = t / 2.0 if a == ax else MIN_THICKNESS
                offs.append(o)
        v = np.asarray(m.vertices, float)
        pts = [v]
        for o in offs:
            pts = [p + s * o for p in pts for s in (1.0, -1.0)]
        slab = trimesh.Trimesh(vertices=np.vstack(pts), process=False).convex_hull
        return slab if degenerate(slab) is None else None
    except Exception:                                                 # noqa: BLE001
        return None


def fmt(v) -> str:
    """A vector as an MJCF attribute string."""
    return " ".join(f"{float(x):.6g}" for x in v)


# --- shape memo -------------------------------------------------------------
# Authoring tools emit repeated parts as separate meshes (four drawer fronts
# that are one shape translated in Y), so CoACD decomposes the same geometry several times per asset. Cache by
# (n_vertices, n_faces, params), exact integers, so no rounding-boundary
# straddle. Then confirm with a tolerant centroid-relative compare. Hits are
# returned translated to the query's centroid, which is exact: CoACD's voxel
# grid is fit to the mesh bounds, so its output is translation-equivariant.
#
# On a six-arm ladder of one asset, ~3/4 of the CoACD calls repeat the same
# (mesh, params) work; the memo cuts the sweep from 445 s to 157 s. A fresh process
# starts cold again, which is why the disk cache below exists.
_CACHE: "OrderedDict[tuple, list[tuple]]" = OrderedDict()
SHAPE_TOL = 1e-3          # fraction of the part's own radius


def _bucket_key(mesh: trimesh.Trimesh, kw: dict) -> tuple:
    """Coarse bucket for the memo -- not an identity: every hit is confirmed by
    `_same_shape`. Deliberately not the disk key either.

    A content hash can only be exact, while this bucket plus `_same_shape` tolerates
    1e-3 of the part's own radius. That is what makes a mesh that has been
    round-tripped through float32 hit its float64 original. Authoring tools emit
    exactly that (`test_float32_roundtrip_noise_still_hits`).

    The disk store cannot have this tolerance (a hash has no tolerance), so it
    simply misses on such a pair and pays CoACD again. A miss is only slow; a
    wrong hull would not be.
    """
    return (len(mesh.vertices), len(mesh.faces), repr(sorted(kw.items())))


def _same_shape(a: trimesh.Trimesh, b: trimesh.Trimesh, tol: float = SHAPE_TOL) -> bool:
    """True when `a` and `b` are the same geometry up to pure translation."""
    va = np.asarray(a.vertices, float)
    vb = np.asarray(b.vertices, float)
    if va.shape != vb.shape or not np.array_equal(a.faces, b.faces):
        return False
    ca, cb = va - va.mean(0), vb - vb.mean(0)
    scale = float(np.abs(ca).max())
    if scale < 1e-12:
        return True
    return float(np.abs(ca - cb).max()) / scale < tol


def clear_cache() -> None:
    """Drop the shape memo (tests, or a long-lived batch process)."""
    _CACHE.clear()


def cache_stats() -> dict:
    return {"entries": sum(len(v) for v in _CACHE.values()), "buckets": len(_CACHE)}


def _memo_store(ckey, ref, hulls, ctr) -> None:
    """Insert, evicting the least recently used bucket when full.

    Clearing the whole memo on overflow would make an asset with more distinct
    decompositions than the cap decompose everything once per arm, and the biggest
    objects are the ones that can least afford it.
    """
    cap = int(_config.load().cache.coacd_memo) or 256
    while sum(len(v) for v in _CACHE.values()) >= cap and _CACHE:
        oldest = next(iter(_CACHE))
        _CACHE[oldest].pop(0)
        if not _CACHE[oldest]:
            del _CACHE[oldest]
    _CACHE.setdefault(ckey, []).append((ref, hulls, ctr))
    _CACHE.move_to_end(ckey)


def _memo_get(ckey, mesh):
    """The memoised hulls for `mesh`, translated onto it, or None."""
    for ref, hulls, ref_ctr in _CACHE.get(ckey, ()):
        if _same_shape(mesh, ref):
            _CACHE.move_to_end(ckey)
            off = np.asarray(mesh.vertices, float).mean(0) - ref_ctr
            return [trimesh.Trimesh(vertices=np.asarray(h.vertices) + off,
                                    faces=h.faces, process=False) for h in hulls]
    return None


def cached(mesh: trimesh.Trimesh, params: dict, compute) -> list[trimesh.Trimesh]:
    """`compute(mesh)` behind the same memo + disk store CoACD uses, for any hull
    producer that is a pure function of (mesh, params) -- GSD (`colliders.gsd_hulls`),
    which a timed-out part would otherwise recompute on every arm and DOF trial."""
    ckey, ctr = _bucket_key(mesh, params), np.asarray(mesh.vertices, float).mean(0)
    if (got := _memo_get(ckey, mesh)) is not None:
        return got
    dkey = _disk_key(mesh, params) if hull_cache_dir() else None
    got = _disk_load(dkey, mesh, ctr) if dkey else None
    if not isinstance(got, list):
        got = compute(mesh)
        if dkey:
            _disk_store(dkey, mesh, got, ctr)
    _memo_store(ckey, mesh, [h.copy() for h in got], ctr)
    return got


# --- disk cache -------------------------------------------------------------
# The memo dies with the process. A corpus run has one per worker and starts
# them cold every run, so the same hull is recomputed across workers, across
# arms that a single worker never sees together, and across every re-run of the
# same sample. Hulls are a pure function of (geometry, params, CoACD build), so
# they belong in a content-addressed store.
#
# Where: `[cache] hulls` in simsure.toml (default `<cache root>/hulls`; "off" disables;
# env SIMSURE_CACHE_HULLS).

#: Bump to invalidate every stored hull: post-processing changes, not just CoACD's.
#: 2: the key includes the part's scale (see `_disk_key`).
HULL_CACHE_VERSION = 2

#: Key quantisation, as a fraction of the part's own radius. The key is coarse on
#: purpose and never trusted on its own: every hit is verified against the stored
#: source geometry with `_same_shape`, exactly as the in-process memo does. That is
#: what makes a loose key safe: a false positive costs a miss, never a wrong hull.
KEY_QUANT = 1e-6

_disk_warned = False


def hull_cache_dir() -> Path | None:
    """Where decomposed hulls are stored, or None when the disk cache is off."""
    return _config.load().cache.hull_dir()


def hull_cache_readonly() -> bool:
    """`[cache] readonly` (env `SIMSURE_CACHE_READONLY=1`): hits are still
    read, misses are not stored. For runs while the cache's disk is under its free-space
    floor: the stored hulls keep saving CoACD time and nothing new is written there."""
    return _config.load().cache.readonly


_coacd_version_cached: str | None = None


def _coacd_version() -> str:
    """Part of the key: a different CoACD build is a different function.

    Memoised: the key is computed on every call.
    """
    global _coacd_version_cached
    if _coacd_version_cached is None:
        try:
            import coacd                                          # noqa: F401
            # The package exposes no `__version__`; distribution metadata is where the
            # version lives.
            try:
                from importlib.metadata import version as _v
                _coacd_version_cached = _v("coacd")
            except Exception:                                     # noqa: BLE001
                _coacd_version_cached = str(getattr(coacd, "__version__", "unknown"))
        except Exception:                                         # noqa: BLE001
            _coacd_version_cached = "unimportable"
    return _coacd_version_cached


def _rel(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, float]:
    """(centroid, centroid-relative vertices, radius): the translation-free view."""
    v = np.asarray(mesh.vertices, np.float64)
    ctr = v.mean(0)
    rel = v - ctr
    return ctr, rel, float(np.abs(rel).max())


def _disk_key(mesh: trimesh.Trimesh, params: dict) -> str:
    """Content hash of (shape, size, params, CoACD build, cache version).

    The size goes in explicitly. Quantising `rel / scale` alone is *scale
    invariant*, so a 10 cm panel and a 20 cm copy of it hash the same. The
    hulls are stored in absolute units, so serving one for the other would be a
    silently wrong collider. `frexp` splits the radius into mantissa and
    exponent so the quantisation stays relative rather than unit-dependent.
    """
    _ctr, rel, scale = _rel(mesh)
    quant = (np.round(rel / (scale * KEY_QUANT)).astype(np.int64)
             if scale > 1e-12 else np.zeros_like(rel, dtype=np.int64))
    mant, exp = math.frexp(scale) if scale > 0 else (0.0, 0)
    h = hashlib.blake2b(digest_size=16)
    h.update(quant.tobytes())
    h.update(struct.pack("<qi", round(mant * 1e12), exp))
    h.update(np.asarray(mesh.faces, np.int32).tobytes())
    h.update(repr(sorted(params.items())).encode())
    h.update(f"|{_coacd_version()}|{HULL_CACHE_VERSION}".encode())
    return h.hexdigest()


def hull_cache_write_dir() -> Path | None:
    """`[cache] write` (env `SIMSURE_CACHE_WRITE=<dir>`): new entries go there
    and are read from there first; the main cache is still read but never written. A
    two-tier cache for when the main cache's disk is full and runs live on another disk."""
    w = _config.load().cache.write
    return Path(w) if w and hull_cache_dir() is not None else None


def _disk_path(key: str) -> Path | None:
    """Where a new entry is written."""
    root = hull_cache_write_dir() or hull_cache_dir()
    return None if root is None else root / key[:2] / f"{key}.npz"


def _disk_read_paths(key: str) -> list[Path]:
    """Where an entry is looked for, in order: the write tier, then the main cache."""
    roots = [r for r in (hull_cache_write_dir(), hull_cache_dir()) if r is not None]
    return [r / key[:2] / f"{key}.npz" for r in roots]


def _disk_load(key: str, mesh: trimesh.Trimesh, ctr: np.ndarray):
    """Hulls translated to `ctr`, `("timeout", budget)`, or None on a miss.

    A hit is verified: the entry carries the geometry it was computed from, and a
    query that is not the same shape (up to translation) is treated as a miss.
    Without that, the key alone would be the whole guarantee, and CoACD is not
    even deterministic run to run, so a wrong hull would be invisible.
    """
    f = next((p for p in _disk_read_paths(key) if p.exists()), None)
    if f is None:
        return None
    try:
        with np.load(f) as d:
            # Verified first, for timeout entries as well as hull entries: a spurious
            # CoacdTimeout would replace the part's CoACD hulls with the caller's fallback.
            ref = trimesh.Trimesh(vertices=d["ref_v"], faces=d["ref_f"], process=False)
            _c, rel, _s = _rel(mesh)
            if not _same_shape(trimesh.Trimesh(vertices=rel, faces=mesh.faces,
                                               process=False), ref):
                return None
            if str(d["kind"]) == "timeout":
                return ("timeout", float(d["budget_s"]) if "budget_s" in d else 0.0)
            n = int(d["n"])
            return [trimesh.Trimesh(vertices=d[f"v{i}"] + ctr, faces=d[f"f{i}"],
                                    process=False) for i in range(n)]
    except Exception:                                             # noqa: BLE001
        return None            # a truncated or half-written entry is simply a miss


def _disk_store(key: str, mesh: trimesh.Trimesh, hulls, ctr: np.ndarray, *,
                timeout: bool = False, budget_s: float | None = None) -> None:
    """Write one entry via a temp file + replace, so a reader never sees a partial."""
    global _disk_warned
    f = _disk_path(key)
    if f is None or hull_cache_readonly():
        return
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        _c, rel, _s = _rel(mesh)
        arrays: dict = {"kind": np.array("timeout" if timeout else "hulls"),
                        "n": np.array(0 if timeout else len(hulls)),
                        # The budget the timeout was measured at. Without it a
                        # recorded timeout binds every later caller regardless of how
                        # long they were willing to wait, so one run with a small
                        # budget permanently defeats every generous run after it --
                        # on a store shared across the whole corpus.
                        "budget_s": np.array(float(budget_s or 0.0)),
                        "ref_v": rel,
                        "ref_f": np.asarray(mesh.faces, np.int32)}
        if not timeout:
            for i, h in enumerate(hulls):
                arrays[f"v{i}"] = np.asarray(h.vertices, np.float64) - ctr
                arrays[f"f{i}"] = np.asarray(h.faces, np.int32)
        # The suffix must already be .npz: savez appends one otherwise, and we
        # would then replace a file that was never written.
        fd, tmp = tempfile.mkstemp(dir=str(f.parent), suffix=".npz")
        os.close(fd)
        np.savez(tmp, **arrays)
        os.replace(tmp, f)
    except Exception as e:                                        # noqa: BLE001
        if not _disk_warned:
            _disk_warned = True
            print(f"hull cache unwritable ({f.parent}): {type(e).__name__}: {e}",
                  flush=True)


# --- per-part time budget ---------------------------------------------------
class CoacdTimeout(RuntimeError):
    """CoACD exceeded its wall-clock budget on one part.

    Raised, not swallowed: `coacd_parts` has always left the fallback to the
    caller (GSD hulls, thicken, skip), and a timeout is a fallback decision
    like any other. The caller must also record it, or the asset is silently released
    with a different collider than the arm it claims to be.
    """

    def __init__(self, budget_s: float, verts: int, faces: int):
        super().__init__(f"CoACD exceeded {budget_s:g}s on a {verts}v/{faces}f part")
        self.verts, self.faces = verts, faces
        self.budget_s = budget_s


class CoacdCrash(RuntimeError):
    """The budgeted CoACD subprocess died on a signal (segfault, abort) on one part.

    Same contract as :class:`CoacdTimeout`: CoACD gave no hulls, the caller owns the
    fallback and must record it. Some parts crash CoACD (exit -11) deterministically,
    so without a fallback the whole object is lost. Only a signal is a crash; a non-zero exit code is a Python error in
    the child (a broken env, say) and still raises a plain RuntimeError, loudly.
    """

    def __init__(self, returncode: int, verts: int, faces: int):
        super().__init__(f"CoACD subprocess died (exit {returncode}) on a "
                         f"{verts}v/{faces}f part")
        self.returncode = returncode


def coacd_budget_s() -> float | None:
    """Default wall-clock budget per part, in seconds (`[refine] coacd_budget_s`); None
    means no limit. A few slow parts dominate the CoACD time of a sweep, so a per-part
    cap pays."""
    return _config.load().refine.coacd_budget_s


#: parts already warned about in this process: (verts, faces, budget)
_WARNED: set[tuple] = set()


def warn_timeout(e: CoacdTimeout) -> None:
    """One stderr line when CoACD runs out of its budget (not when the hull cache replays
    a recorded timeout): the caller's fallback hulls make this build differ from one where
    CoACD finished, and whether it finishes depends on the machine's load. Once per part
    per run: the repair steps decompose the same part several times."""
    key = (e.verts, e.faces, e.budget_s)
    if key in _WARNED:
        return
    _WARNED.add(key)
    slow = " (OMP_NUM_THREADS=1 makes CoACD about 1.5-2x slower)" \
        if os.environ.get("OMP_NUM_THREADS") == "1" else ""
    print(f"simsure: warning: CoACD ran out of its {e.budget_s:g} s budget on a "
          f"{e.verts}v/{e.faces}f part{slow}; fallback hulls are used, so this build can "
          f"differ from a run where CoACD finishes. Raise [refine] coacd_budget_s "
          f"(SIMSURE_REFINE_COACD_BUDGET_S); see docs/CONFIG.md#reproducibility",
          file=sys.stderr, flush=True)


def _coacd_child(in_path: str, out_path: str) -> None:
    """The budgeted decomposition, as its own process. See :func:`_run_coacd`."""
    import coacd
    with np.load(in_path, allow_pickle=False) as d:
        verts, faces, kw = d["v"], d["f"], json.loads(str(d["kw"]))
    try:
        coacd.set_log_level("error")
    except Exception:                                             # noqa: BLE001
        pass
    parts = coacd.run_coacd(coacd.Mesh(verts, faces), **kw)
    np.savez(out_path,
             n=np.array(len(parts)),
             **{f"v{i}": np.asarray(v) for i, (v, _f) in enumerate(parts)},
             **{f"f{i}": np.asarray(_f) for i, (_v, _f) in enumerate(parts)})


def _run_coacd(verts, faces, kw, budget_s: float | None):
    """`[(vertices, faces), ...]`, in-process when unbudgeted, subprocess when not.

    A budget needs a process we can kill: CoACD is a C++ call that holds the GIL
    and ignores signals, so nothing inside this interpreter can stop it once it
    starts.

    It is a `subprocess`, not a `multiprocessing` fork, so it also works when the caller
    is a daemonic pool worker, which may not have children. A fresh
    interpreter with numpy and coacd costs 0.17 s, under 3 % of a typical part,
    and only ever on a cache miss.
    """
    if not budget_s:
        import coacd
        return coacd.run_coacd(coacd.Mesh(verts, faces), **kw)

    td = tempfile.mkdtemp(prefix="coacd-")
    try:
        src, dst = os.path.join(td, "in.npz"), os.path.join(td, "out.npz")
        np.savez(src, v=np.asarray(verts, np.float64),
                 f=np.asarray(faces, np.int32), kw=np.array(json.dumps(kw)))
        try:
            r = subprocess.run(
                [sys.executable, "-m", "simsure.refine.meshprep",
                 "--coacd-child", src, dst],
                timeout=budget_s, capture_output=True)
        except subprocess.TimeoutExpired:
            raise CoacdTimeout(budget_s, len(verts), len(faces)) from None
        if r.returncode < 0:
            raise CoacdCrash(r.returncode, len(verts), len(faces))
        if r.returncode != 0:
            raise RuntimeError(
                f"CoACD subprocess failed (exit {r.returncode}): "
                f"{r.stderr.decode(errors='replace')[-400:]}")
        if not os.path.exists(dst):
            raise RuntimeError("CoACD subprocess wrote no result")
        with np.load(dst) as d:
            return [(d[f"v{i}"], d[f"f{i}"]) for i in range(int(d["n"]))]
    finally:
        shutil.rmtree(td, ignore_errors=True)


def canonical_order(parts: list) -> list:
    """CoACD's ``(vertices, faces)`` hulls in a fixed order: by centroid, then vertex
    count.

    With the same ``seed`` CoACD returns the same hulls, but in an order that follows
    its thread scheduling. The order becomes the geom order in ``model.xml``, which
    sets MuJoCo's contact order, so a leaf that only just clears the carcass opened on
    one build and stuck on the next."""
    def key(p):
        v = np.asarray(p[0], float)
        c = v.mean(0) if len(v) else np.zeros(3)
        return (*np.round(c, 9).tolist(), len(v), *np.round(v.min(0) if len(v)
                                                             else np.zeros(3), 9).tolist())
    return sorted(parts, key=key)


def coacd_parts(mesh: trimesh.Trimesh, *, threshold: float,
                max_hulls: int | None = None,
                preprocess_mode: str = "auto",
                preprocess_resolution: int | None = None,
                resolution: int | None = None,
                mcts_max_depth: int | None = None,
                merge: bool = True, seed: int = 0,
                decimate_faces: int | None = None,
                quiet: bool = True,
                cache: bool = True,
                disk_cache: bool = True,
                budget_s: float | None = None) -> list[trimesh.Trimesh]:
    """Run CoACD; return raw hull meshes (``process=False``). Raises on CoACD
    failure. The caller owns its fallback (GSD hulls, thicken, skip).

    Three layers sit in front of the decomposition, cheapest first: the
    in-process shape memo (``cache``), the content-addressed disk store
    (``disk_cache``), then CoACD itself.

    ``budget_s`` caps one part's wall clock; exceeding it raises
    :class:`CoacdTimeout`, and the timeout is remembered on disk so the next run
    does not spend the budget rediscovering it. A later call with a larger
    ``budget_s`` (or none) ignores that record and decomposes for real. That
    is how a part skipped during a sweep gets re-hulled on demand, e.g. when a
    handle has to be found on it.
    """
    params = dict(threshold=threshold, max_hulls=max_hulls,
                  preprocess_mode=preprocess_mode,
                  preprocess_resolution=preprocess_resolution,
                  resolution=resolution, mcts_max_depth=mcts_max_depth,
                  merge=merge, seed=seed, decimate_faces=decimate_faces)
    ckey = _bucket_key(mesh, params) if cache else None
    if ckey is not None and (got := _memo_get(ckey, mesh)) is not None:
        return got

    query_ctr = np.asarray(mesh.vertices, float).mean(0)
    query_ref = mesh

    dkey = _disk_key(mesh, params) if (disk_cache and hull_cache_dir()) else None
    if dkey is not None:
        got = _disk_load(dkey, mesh, query_ctr)
        if isinstance(got, tuple) and got and got[0] == "timeout":
            # A recorded timeout binds only callers who would not have waited longer
            # than the run that recorded it, so a larger budget re-hulls on demand.
            recorded = got[1]
            if budget_s and recorded and budget_s <= recorded:
                raise CoacdTimeout(recorded, len(mesh.vertices), len(mesh.faces))
            if budget_s and not recorded:
                # written before the budget was recorded: cannot compare, so re-run
                pass
        elif got is not None:
            if ckey is not None:
                _memo_store(ckey, query_ref, [h.copy() for h in got], query_ctr)
            return got

    import coacd
    if quiet:
        try:
            coacd.set_log_level("error")
        except Exception:
            pass
    if decimate_faces and len(mesh.faces) > decimate_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=decimate_faces)
        except TypeError:  # older trimesh: positional arg
            mesh = mesh.simplify_quadric_decimation(decimate_faces)
    kw = dict(threshold=threshold, preprocess_mode=preprocess_mode,
              merge=merge, seed=seed)
    if max_hulls is not None:
        kw["max_convex_hull"] = max_hulls
    if preprocess_resolution is not None:
        kw["preprocess_resolution"] = preprocess_resolution
    if resolution is not None:
        kw["resolution"] = resolution
    if mcts_max_depth is not None:
        kw["mcts_max_depth"] = mcts_max_depth

    try:
        parts = canonical_order(_run_coacd(np.asarray(mesh.vertices, np.float64),
                                           np.asarray(mesh.faces, np.int32), kw, budget_s))
    except CoacdTimeout as e:
        if dkey is not None:
            _disk_store(dkey, query_ref, None, query_ctr, timeout=True,
                        budget_s=budget_s)
        warn_timeout(e)
        raise

    hulls = [trimesh.Trimesh(vertices=np.asarray(v), faces=np.asarray(f), process=False)
             for v, f in parts]
    if dkey is not None:
        _disk_store(dkey, query_ref, hulls, query_ctr)
    if ckey is not None:
        # keyed on the pre-decimation mesh, so a hit skips decimation too.
        # Store copies: callers own the returned hulls and may mutate them.
        _memo_store(ckey, query_ref, [h.copy() for h in hulls], query_ctr)
    return hulls


def main() -> None:
    """The budgeted CoACD child process (see :func:`_run_coacd`)."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coacd-child", nargs=2, metavar=("IN", "OUT"), required=True)
    a = ap.parse_args()
    _coacd_child(*a.coacd_child)


if __name__ == "__main__":
    main()
