"""The Newton `ModelBuilder` every Newton import in this package uses, its hull cap, its
`finalize`, and the output settings of the Newton commands (:func:`quiet`)."""
from __future__ import annotations

import os
import re
import sys
import tempfile
import warnings

#: `add_usd(mesh_maxhullvert=...)` for every Newton import. Newton's default caps a mesh
#: collider's convex hull at `Mesh.MAX_HULL_VERTICES` = 64; MuJoCo hulls the whole mesh
#: (no maxhullvert in our MJCF). -1 = no cap in both engines: Newton's remesh skips any
#: value <= 0, and Newton forwards the same value to MuJoCo's `spec.add_mesh(maxhullvert=)`,
#: which takes -1 or > 3 (0 there is a qhull error at SolverMuJoCo compile).
#: Capping a 1,058-vertex hull at 64 changes how far an object tips under G6.
MESH_MAXHULLVERT = -1

#: the mass the USD writer gives a body of zero mass (`simsure.dataset.usd.MASSLESS_KG`;
#: a test keeps the two equal), with inertia 1e-12 kg m^2: a joint body whose geoms sit in
#: a child body (`leaf_abstract_1` above `leaf_abstract_1_m`)
STANDIN_KG = 1e-6
#: Newton's smallest principal moment for a light body (`validate_and_correct_inertia`:
#: max(1e-6 * I3, 1e-10)); a stand-in sits below it and is raised to about 1e-6
_NEWTON_MIN_INERTIA = 1e-10
_CORRECTED = re.compile(r"Inertia validation corrected (\d+) bodies")


def builder():
    """A ModelBuilder that parses the MuJoCo USD schema (`mjc:*`): without
    `SolverMuJoCo.register_custom_attributes` Newton ignores every `mjc:` attribute
    (limits, integrator, contact parameters) and silently uses its own defaults."""
    import newton
    b = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    return b


def standin_bodies(b) -> int:
    """Bodies of builder ``b`` that are the USD writer's massless stand-ins."""
    import numpy as np
    n = 0
    for m, inertia in zip(b.body_mass, b.body_inertia):
        if 0 < float(m) <= STANDIN_KG * (1 + 1e-3) \
                and float(np.abs(np.asarray(inertia, float)).max()) <= _NEWTON_MIN_INERTIA:
            n += 1
    return n


def finalize(b, device):
    """``b.finalize(device=device)``. Newton raises a stand-in body's inertia (see
    :data:`STANDIN_KG`) to its floor and warns "Inertia validation corrected N bodies";
    a 1 mg body with 1e-6 kg m^2 changes no test, so that warning is dropped when the
    stand-ins are all it corrected. Any other correction still warns."""
    n = standin_bodies(b)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        m = b.finalize(device=device)
    for w in got:
        hit = _CORRECTED.search(str(w.message))
        if hit and n and int(hit.group(1)) == n:
            continue
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return m


_QUIET = False
#: what Warp's native library prints on stderr when it looks for a GPU and finds none
_NO_CUDA = "no CUDA-capable device is detected"


def quiet(device: str = "cpu") -> None:
    """Keep stdout for the command's result line (`simsure verify --engine newton`,
    `simsure usd`). Call before anything opens a USD stage:

    * registers Newton's USD schemas first: pxr's schema registry is fixed when first
      used, and a stage opened before Newton is imported leaves Newton printing "Custom
      attribute 'newton:...' is missing required customData" on every import of the
      model (Newton reads the same values either way);
    * Warp logs warnings only: no start-up banner, no "Module ... load" line per kernel;
    * on a CPU device, Warp's "no CUDA-capable device" line on stderr is dropped (any
      other start-up output is kept)."""
    global _QUIET
    if _QUIET:
        return
    _QUIET = True
    try:
        import newton_usd_schemas  # noqa: F401  (registers the schemas on import)
    except ImportError:
        pass
    try:
        import warp as wp
    except ImportError:                         # `--static-only` needs pxr only
        return
    wp.config.log_level = wp.LOG_WARNING
    if str(device).startswith("cuda"):
        return
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            wp.init()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        text = tmp.read().decode(errors="replace")
    keep = [ln for ln in text.splitlines() if _NO_CUDA not in ln]
    if keep:
        print("\n".join(keep), file=sys.stderr, flush=True)
