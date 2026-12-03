"""MJCF text edits the verifier needs too: the arena size (`<size memory>`) and the
no-slip option. Kept here so the dynamic tier (`raise_memory`, `run_asset`) does not
import the converter; `refine.convert.mjcf_edit` imports them from here.
"""
from __future__ import annotations

import re


_MEMORY_RE = re.compile(r'<size\b[^>]*\bmemory="(\d+)([KMG]?)"')


def model_memory_mb(model: str) -> float | None:
    """The arena an MJCF asks for (`<size memory=...>`), MB; None = MuJoCo's default."""
    m = _MEMORY_RE.search(model)
    if not m:
        return None
    return float(m.group(1)) * {"": 2.0 ** -20, "K": 2.0 ** -10, "M": 1.0,
                                "G": 1024.0}[m.group(2)]


def arena_mb(n_collision: int) -> int:
    """The arena for a model with ``n_collision`` collision geoms, MB (N1).

    MuJoCo's default arena overflows on many-hull models when the no-slip pass builds
    its dense ``nefc x nefc`` matrix (about 11 constraint rows per hull); MuJoCo then
    raises CNSTRFULL and the dropped constraints read as `diverges`. Sized at
    `thresholds.ARENA_ROWS_PER_HULL` rows per hull, x1.25, clamped to [ARENA_MIN_MB,
    ARENA_MAX_MB]. Untouched arena pages are never committed, so the headroom costs
    no RAM."""
    from simsure.core import thresholds as T
    rows = T.ARENA_ROWS_PER_HULL * max(int(n_collision), 1)
    mb = 1.25 * 8.0 * rows * rows / 2.0 ** 20
    return int(min(max(mb, T.ARENA_MIN_MB), T.ARENA_MAX_MB))


def with_memory(model: str, mb: int | None = None) -> str:
    """Write `<size memory="<mb>M"/>` on the MJCF (replacing any memory there).
    ``mb`` None = :func:`arena_mb` of its collision geoms (``group="3"``)."""
    if mb is None:
        mb = arena_mb(len(re.findall(r'<geom\b[^>]*\bgroup="3"', model)))
    model = re.sub(r'(<size\b[^>]*?)\s+memory="[^"]*"', r"\1", model, count=1)
    if re.search(r"<size\b", model):
        return re.sub(r"<size\b", f'<size memory="{int(mb)}M"', model, count=1)
    return re.sub(r"(<mujoco\b[^>]*>)", rf'\1\n  <size memory="{int(mb)}M"/>',
                  model, count=1)


def with_noslip(model: str, iters: int | None = None) -> str:
    """Write `noslip_iterations` on the MJCF's `<option>` (added if absent): the soft
    `frictionloss` constraint creeps; the no-slip pass holds it statically."""
    from simsure.core import thresholds as T
    n = int(T.JOINT_NOSLIP_ITERATIONS if iters is None else iters)
    model = re.sub(r'(<option\b[^>]*?)\s+noslip_iterations="[^"]*"', r"\1", model, count=1)
    if re.search(r"<option\b", model):
        return re.sub(r"<option\b", f'<option noslip_iterations="{n}"', model, count=1)
    return re.sub(r"(<mujoco\b[^>]*>)", rf'\1\n  <option noslip_iterations="{n}"/>',
                  model, count=1)
