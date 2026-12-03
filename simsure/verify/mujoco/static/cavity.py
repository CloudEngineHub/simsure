"""G4 and S1 cavity checks on an MJCF asset (:func:`check_g4_cavity`, and
:func:`_rest_cavity` for S1). The voxel reader they call (`cavity`, `_cavity`, `Joint`)
is `simsure.sim.cavity`, shared with the Newton verifier.
"""
from __future__ import annotations

from pathlib import Path

import mujoco

from simsure.core.findings import Finding
from simsure.core.static_pure import _na
from simsure.verify.mujoco.static.asset import Asset


def _s1_min_cavity_vox() -> int:
    from simsure.core import thresholds as T
    return int(T.G4_MIN_CAVITY_VOX)


def _rest_cavity(asset_dir, joint: str, q_end: float) -> dict:
    """The cavity the leaf encloses at REST (q = 0) and exposes at ``q_end``
    (`simsure.sim.cavity._cavity` with the closed pose set to rest), or ``{"error": ...}``."""
    from simsure.sim import cavity
    try:
        J = cavity.Joint(Path(asset_dir), joint)
        J.lo, J.hi = 0.0, float(q_end)
        out = cavity._cavity(J)[0]
        return {k: out[k] for k in ("cavity_vox", "cavity_L", "pitch_mm") if k in out}
    except Exception as e:                                          # noqa: BLE001
        # Unmeasurable cavity keeps the inward reading (fail): never relax on an error.
        return {"error": repr(e)[:200], "cavity_vox": 1 << 30}


def check_g4_cavity(a: Asset) -> Finding:
    """G4's cavity reading: does a collider fill the cavity the target joint exposes?

    `simsure.sim.cavity.cavity` voxelises the visuals closed and open; the cavity is
    what opening exposes. Fails when more than half of it is inside a collider at the
    closed pose: a solid block that holds the leaf shut."""
    if a.dir is None or mujoco.mj_name2id(a.model, mujoco.mjtObj.mjOBJ_JOINT, "j_target") < 0:
        return _na("G4_cavity", "no target joint, so no cavity to expose")
    # Many source assets carry no collider at all: there is nothing to fill a cavity,
    # and G3 already fails the missing colliders. `cavity` would crash on the empty
    # point set.
    if not any(int(a.model.geom_contype[g]) or int(a.model.geom_conaffinity[g])
               for g in range(a.model.ngeom)):
        return _na("G4_cavity", "no collision geometry, so nothing can fill a cavity (G3 fails it)")
    from simsure.sim import cavity
    J = cavity.Joint(a.dir)
    if not J.vis:
        return _na("G4_cavity", "no mesh geometry to voxelise (primitive-only model)")
    r = cavity._cavity(J)[0]
    return Finding("G4_cavity", not r["lost"], float(r["fill"] or 0.0), None, None, detail=r)
