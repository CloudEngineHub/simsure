"""The Newton `ModelBuilder` every Newton import in this package uses, and its hull cap."""
from __future__ import annotations


#: `add_usd(mesh_maxhullvert=...)` for every Newton import. Newton's default caps a mesh
#: collider's convex hull at `Mesh.MAX_HULL_VERTICES` = 64; MuJoCo hulls the whole mesh
#: (no maxhullvert in our MJCF). -1 = no cap in both engines: Newton's remesh skips any
#: value <= 0, and Newton forwards the same value to MuJoCo's `spec.add_mesh(maxhullvert=)`,
#: which takes -1 or > 3 (0 there is a qhull error at SolverMuJoCo compile).
#: Capping a 1,058-vertex hull at 64 changes how far an object tips under G6.
MESH_MAXHULLVERT = -1


def builder():
    """A ModelBuilder that parses the MuJoCo USD schema (`mjc:*`): without
    `SolverMuJoCo.register_custom_attributes` Newton ignores every `mjc:` attribute
    (limits, integrator, contact parameters) and silently uses its own defaults."""
    import newton
    b = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    return b
