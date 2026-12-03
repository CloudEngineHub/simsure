"""Mass for PhysX assets, from the density they *do* ship.

Every PhysX release writes ``mass=1.0`` into its URDFs, but every part in every
``finaljson`` carries a real per-part ``density`` (plus Young's modulus and Poisson's
ratio). So mass is recoverable: ``m = rho * V``. They give rho; we must supply V, and
that choice is the entire error budget.

Measured against real-world reference masses on 227 PhysX-Mobility objects, median
fold-error:

===========================  =============  ===============
volume model                 median error   within 2x
===========================  =============  ===============
mesh volume                  --             parts are open shells, V ~ 0
convex hull (solid)          11.3x          29 / 227
shell (area x thickness)      2.4x          84 / 227
**min(shell, hull)**          **2.3x**      **95 / 227**
===========================  =============  ===============

Why the hull fails in *both* directions, which is why no single clamp repairs it:

* a closed part (safe body, toilet) hulls to a **solid block** -- up to 194x too heavy;
* a flat panel (cabinet side) is a zero-thickness surface, so its hull is ~empty --
  cabinets come out at 0.3x, too *light*.

The shell model is what the object is actually made of: sheet metal, MDF, or moulded
plastic of a plausible gauge. The hull then caps it, since nothing can outweigh solid.

**Except for parts that are solid**: a cast lamp base, a counterweight, a solid wood
leg. Shell-priced, they weigh almost nothing, the shade dominates and the object tips
(G1). The profiler VLM says
per part whether it is ``solid`` or ``shell`` (`object_prior.build_of`); a solid part
takes the volume term (decomposed where the caller has it, else hull). A part with no
answer keeps the shell model. No name or material word decides it.
"""

from __future__ import annotations

import re

# panel gauge by material family, metres -- what real appliances and casework use
_THICKNESS_M: tuple[tuple[tuple[str, ...], float], ...] = (
    (("steel", "iron", "aluminum", "aluminium", "metal", "alloy", "chrome"), 0.0012),
    (("glass",), 0.004),
    (("wood", "mdf", "particle", "plywood", "oak", "pine", "birch"), 0.016),
    (("plastic", "abs", "polypropylene", "polyethylene", "pvc", "acrylic",
      "polycarbonate", "resin", "nylon"), 0.003),
    (("rubber", "silicone", "foam", "fabric", "leather", "textile"), 0.004),
    (("ceramic", "porcelain", "stone", "marble", "granite", "concrete"), 0.008),
)
DEFAULT_THICKNESS_M = 0.005

#: Smallest mass any geom may carry, in kg. MuJoCo's own floor is ``mjMINVAL`` (1e-15):
#: it refuses to compile a moving body whose mass or diagonal inertia falls below it.
#: 1e-15 kg is not a usable floor here, because inertia goes as ``m*r^2`` — a 1e-15 kg
#: geom on a 1 cm part gives 1e-19 kg*m^2 and fails the same check one step later. So
#: the floor is mjMINVAL with the lever squared out of it, rounded to a round number:
#: 1e-6 kg still compiles at r = 1 mm (1e-12 > mjMINVAL) and is far below any real
#: part, so it can only ever bind on a part whose derived mass was zero.
#:
#: It binds on three paths: the visual-as-collider geom, each CoACD hull's share, and
#: the body floor below. A part whose shell volume rounds to zero, or a prior that says
#: 0, lands here instead of emitting `mass="0"` and taking the whole model down with it.
MIN_MASS_KG = 1e-6

#: Diagonal inertia of the body floor, kg*m^2: MIN_MASS_KG at a 1 mm radius of gyration
#: (meshprep.MIN_THICKNESS), so 1e-12, three orders above mjMINVAL. Written as an
#: explicit `<inertial>` only on a moving body that ends up with no mass-bearing geom
#: (every collider hull of its group dropped; the visual is density 0). MuJoCo would
#: refuse the whole model ("mass and inertia of moving bodies must be larger than
#: mjMINVAL"). A geom-carrying body never gets it.
MIN_INERTIA_KGM2 = MIN_MASS_KG * 1e-3 ** 2

# A real float, not `[\d.]+`. The loose class matches "0.0.27", which float() rejects —
# so one malformed annotation would raise out of a helper documented to return None, and
# take the whole object down on every derived-mass arm.
#
# The alternation's second branch matters: `\d+\.?\d*` alone cannot match a leading-dot
# decimal, so ".5 g/cm^3" would match the bare "5" and read 5000 instead of 500 — a 10x
# error, and worse than a crash.
_DENSITY = re.compile(r"(\d+\.?\d*|\.\d+)\s*g/cm\^3")


def panel_thickness(material: str) -> float:
    """Plausible manufactured gauge for a material name, in metres.

    A material string is often a composite -- 13 % of PhysXVerse's parts name two
    families at once, `"rubber (tire) + steel (rim)"` being the most common. Taking the
    first family in table order would give every one of those a 1.2 mm sheet-metal
    gauge (a tyre modelled as folded steel), and the answer would depend on the order
    of the rows below rather than on the string.

    Two rules, both aligned with how `parse_density` reads the same string:

    * the family named earliest in the string wins, because these strings lead with
      the dominant material (`"rubber (tire) + steel (rim)"` is mostly rubber), and
      `parse_density` takes the first density it finds -- so thickness and density
      refer to the same constituent;
    * ties inside one family fall to the thickest gauge, which is the conservative
      reading for a part we cannot resolve further.
    """
    m = (material or "").lower()
    best_pos, best_t = len(m) + 1, None
    for keys, t in _THICKNESS_M:
        for k in keys:
            i = m.find(k)
            if i >= 0 and (i < best_pos or (i == best_pos and t > (best_t or 0.0))):
                best_pos, best_t = i, t
    return best_t if best_t is not None else DEFAULT_THICKNESS_M


def parse_density(text: str) -> float | None:
    """Their free-text ``"7.8 g/cm^3"`` -> kg/m^3, or None when nothing parses.

    Never raises. A malformed annotation must cost the part its density, not the object
    its conversion — see the `_DENSITY` note above.

    **Multi-valued strings take the first**, which is 9 % of PhysXVerse parts —
    ``"7.8 g/cm^3 steel + 1.1 g/cm^3 rubber"``. First-in-string-order is deliberate: it
    agrees with :func:`panel_thickness`, which resolves the earliest-named material family,
    so thickness and density describe the same constituent rather than two different ones.

    One format defeats that agreement, and it is rare enough to record rather than fix:
    a list of materials with a single trailing unit —
    ``"Steel: 7.8, Aluminum: 2.7, Plastic: 1.2 g/cm^3"`` — attaches the unit to the last
    value, so thickness picks steel's 1.2 mm gauge while density picks plastic's
    1200 kg/m^3. About 0.1 % of parts use that shape. Fixing it needs name-to-value
    pairing; not worth the machinery at that prevalence.
    """
    for m in _DENSITY.finditer(str(text or "")):
        try:
            return float(m.group(1)) * 1000.0
        except ValueError:                                   # unreachable via the regex
            continue                                         # but cheap, and this is a
    return None                                              # helper the converter trusts


def _hull_volume(mesh) -> float:
    try:
        return abs(float(mesh.convex_hull.volume)) if len(mesh.vertices) >= 4 else 0.0
    except Exception:  # degenerate part -- qhull needs 4 non-coplanar points
        return 0.0


#: The per-part `build` answers the mass model reads (`object_prior.BUILDS`).
SOLID, SHELL = "solid", "shell"


def volume_branch(model: str | None, build: str | None) -> str:
    """Which volume term prices a part: ``hull`` (whole volume) or ``shell``.

    ``hull`` for the hull model, or for a part the VLM called solid; ``shell``
    (area x gauge, capped by volume) otherwise, including no answer.
    """
    return "hull" if model == "hull" or build == SOLID else "shell"


def part_volume(mesh, material: str, scale: float, model: str = "shell",
                build: str | None = None) -> float:
    """The ``V`` in ``m = rho*V``, under one of the two readings available.

    Their meshes are 100% non-watertight (measured: 335/335 parts), so mesh volume is
    ~0 and V is genuinely not determined by the geometry. Two readings exist and they
    disagree by an order of magnitude, which is why the experiment makes the choice an
    explicit arm rather than a hidden default:

    ``hull``   solid convex hull. Assumption-free -- it imports nothing of ours -- and
               11.3x off in the measured evaluation, in both directions.
    ``shell``  panel area x a manufactured gauge, capped by the hull. 2.3x off, but the
               thickness table is ours, not theirs.

    ``build="solid"`` (the VLM's per-part answer) takes the hull under the shell model.
    """
    hull_v = _hull_volume(mesh) * scale**3
    if volume_branch(model, build) == "hull":
        return hull_v
    shell_v = float(mesh.area) * scale**2 * panel_thickness(material)
    # the shell is the physical estimate; solid is a hard ceiling it cannot exceed
    return min(shell_v, hull_v) if hull_v > 0 else shell_v


def part_mass(mesh, material: str, density_text: str, scale: float,
              fallback_density: float = 600.0, model: str = "shell",
              build: str | None = None) -> float:
    """Mass in kg of one part mesh, at ``scale`` (mesh units -> metres).

    ``mesh`` is used unscaled: area goes as scale^2, hull volume as scale^3.
    """
    rho = parse_density(density_text)
    if rho is None:
        rho = fallback_density
    return rho * part_volume(mesh, material, scale, model, build)


