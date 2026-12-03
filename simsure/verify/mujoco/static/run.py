"""Static gates: the attributes decidable from the COMPILED MODEL alone.

The rest of the battery rolls physics (settle, sweep, force probe). These checks
need no physics rollout: they read the compiled ``MjModel``, the authored ``model.xml``,
and the asset's ``part_materials.json``. G2 and S1 run collision detection on fixed
poses but do not step the simulation.

  * **A1**  tree / single root / URDF-able joint types
  * **A1b** correct hierarchy: the carcass is the root, the leaf is its child
  * **A7**  orphan geometry, uncontactable mass, detached links, per WELD COMPOSITE
  * **G2**  no interpenetration at rest
  * **G3**  colliders exist and are separate from the visual meshes
  * **G4**  no collider fills the cavity the target joint exposes
  * **G5**  collider budget: hulls per body, <=255 triangles per hull
  * **G7**  mesh hygiene: degenerate faces, duplicate shells, wafer-thin hulls
  * **M1**  metric scale
  * **M2**  plausible mass, and that VISUAL geometry contributes none
  * **M3**  valid inertia: positive-definite, triangle inequality, CoM inside body
  * **M4**  material assignment is complete, known, and matches the model
  * **M5**  a size and mass a real object could have
  * **S1**  the target leaf opens away from the carcass, not into it

Each returns a :class:`~simsure.core.findings.Finding`, so the consumer contract
is: a finding is a real failure iff ``passed is False`` and ``detail`` has no
``"n/a"`` key.

M2/M4 import the material table (``simsure.core.materials``) lazily and degrade to
n/a when it is absent, so the checks stay usable on any MJCF.

One module per group under ``verify/mujoco/static/``; this one runs them. The verdict
over them is `profile_run.run_profile`, which knows which checks gate for the asset.
"""
from __future__ import annotations

from pathlib import Path

from simsure.core.criteria import qualname
from simsure.core.findings import Finding
from simsure.verify.mujoco.static.asset import Asset
from simsure.verify.mujoco.static.tree import (
    check_a1_tree,
    check_a1b_hierarchy,
    check_a7_attachment,
)
from simsure.verify.mujoco.static.mesh import (
    check_g3_collision_split,
    check_g5_budget,
    check_g7_hygiene,
    check_m1_scale,
)
from simsure.verify.mujoco.static.mass import (
    check_m2_mass,
    check_m3_inertia,
    check_m4_materials,
    check_m5_plausible,
)
from simsure.verify.mujoco.static.contact import check_g2_rest_overlap, check_s1_inward
from simsure.verify.mujoco.static.cavity import check_g4_cavity


# --- roll-up ---------------------------------------------------------------------
#: attribute code -> the check that decides it
CHECKS = {
    "A1": check_a1_tree,
    "A1b": check_a1b_hierarchy,
    "A7": check_a7_attachment,
    "G2": check_g2_rest_overlap,
    "G3": check_g3_collision_split,
    "G4": check_g4_cavity,
    "G5": check_g5_budget,
    "G7": check_g7_hygiene,
    "M1": check_m1_scale,
    "M2": check_m2_mass,
    "M3": check_m3_inertia,
    "M4": check_m4_materials,
    "M5": check_m5_plausible,
    "S1": check_s1_inward,
}
#: attribute code -> the check's import path, the `by` of a decided gate
#: (`profiles.status_for`)
CHECK_NAMES = {k: qualname(fn) for k, fn in CHECKS.items()}


def run(asset: Asset | str | Path, attrs: list[str] | None = None) -> dict[str, Finding]:
    """Every static check (or the named subset) -> {attribute code: Finding}."""
    a = asset if isinstance(asset, Asset) else Asset.load(asset)
    out: dict[str, Finding] = {}
    for k, fn in CHECKS.items():
        if attrs is not None and k not in attrs:
            continue
        # One crashing check costs that check, not the asset: a G4 crash on a
        # collider-less model must not lose every other static verdict with it.
        # An error is never a pass -- see `profiles.status_for`.
        try:
            out[k] = fn(a)
        except Exception as e:                                  # noqa: BLE001
            out[k] = Finding(k, False, 0.0, None, None,
                             detail={"error": f"{type(e).__name__}: {e}"})
    return out
