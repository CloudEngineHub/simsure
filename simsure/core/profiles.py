"""Profiles: which gates apply to what, and what our coverage of them is.

The gating set is not one list: it depends on whether the asset articulates and how it
is grounded. This module makes that table executable and makes the gaps visible: every
attribute in a profile reports one of

    pass | fail | n/a | needs-rollout | partial | unimplemented

so an asset is never credited for a gate we never ran. ``needs-rollout`` means the
gate exists but is a dynamic one (settle / sweep / force probe), not a static check;
``unimplemented`` means there is no test yet.

The table is a 2 x 3 product, ``{rigid, articulated} x {standing, unposed, mounted}``,
because the two axes are independent. Mounted objects (wall clocks, ceiling lamps) are
not scored on settling and toppling, and objects with no canonical upright (a
figurine, a tool) are not failed for falling over.

A gate a profile excludes is `n/a`, never a pass, and never merely absent. It is
reported in ``not_applicable`` with the reason it was excused, it is excluded from
every denominator here, so a consumer cannot read the absence as a pass.

``grounding`` here means only the asset-level axis (standing / unposed / mounted). How
the harness pinned the base (free / welded) is ``base_attachment``. ``convert_info.json``
also carries an unrelated ``grounding: "freejoint"`` from the PhysXVerse converter, so
the axis is read from ``grounding_class``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from simsure.core import gate_docs
from simsure.core.findings import Finding

# --- the two axes ----------------------------------------------------------------------
#: measured from the asset itself: a target joint exists or it does not. Never guessed.
ARTICULATIONS = ("rigid", "articulated")

#: VLM-supplied, never derived from the taxonomy: the taxonomy has no pose or mounting
#: field, and its domains do not encode the question (a `lighting` domain spans table,
#: floor, pendant and wall lamps: all three values).
#:
#:   standing: has a canonical upright and is expected to hold it (wardrobe, fridge).
#:   unposed:  no canonical upright. It may lie any way it lands (figurine, firearm).
#:   mounted:  wall / ceiling / built-in. Not on the floor at all, so gravity settling
#:             is meaningless for it.
GROUNDINGS = ("standing", "unposed", "mounted")

#: `unknown` is a first-class answer (an abstention), not a fourth grounding.
GROUNDING_ANSWERS = GROUNDINGS + ("unknown",)

#: `unknown` scores as `standing`, and is tagged. The two failure directions are not
#: symmetric:
#:
#:   * a wrong `unposed` marks floor gates `n/a` and hides a real toppling defect as a
#:     non-result, invisible in every downstream rate;
#:   * a wrong `standing` produces a visible failure a reviewer can overturn.
#:
#: So abstention runs the gates. The tag keeps the rate recomputable once the grounding
#: is known: the record carries `grounding_declared` (what was said) beside `grounding`
#: (what was scored) and `grounding_assumed=True`.
DEFAULT_GROUNDING = "standing"

#: `convert_info.json` keys the axis is read from. Not `grounding`: the PhysXVerse
#: converter already writes `"grounding": "freejoint"` there, with another meaning.
GROUNDING_KEY = "grounding_class"
GROUNDING_SOURCE_KEY = "grounding_source"

# --- the profiler fields under the axis -------------------------------------------------
#: What the VLM is asked. The grounding axis is read off it, never asked twice:
#: floor/tabletop -> Standing, wall/ceiling/builtin -> Mounted, loose -> Unposed.
SUPPORTS = ("floor", "tabletop", "wall", "ceiling", "builtin", "loose")
SUPPORT_ANSWERS = SUPPORTS + ("unknown",)
SUPPORT_TO_GROUNDING = {
    "floor": "standing", "tabletop": "standing",
    "wall": "mounted", "ceiling": "mounted", "builtin": "mounted",
    "loose": "unposed", "unknown": "unknown",
}
#: overlay for the wheel tests; not a profile axis
MOBILITIES = ("none", "wheels")
#: which grasp / drive tests run. `none` = listed, but nothing to test.
INTERACTION_ACTIONS = ("pick_up", "pull_open_by_handle", "push_open", "turn", "none")
#: actions whose part must fit the gripper jaw; the others need only a collider
GRASP_ACTIONS = ("pick_up", "pull_open_by_handle", "turn")
#: interaction entries the pipeline writes, never asked of the VLM (not in its schema):
#: `lift_off` = a lift-off lid, with its `lid_mode` (`LID_MODES`: on its joint in
#: model.xml, or also free in model_detached.xml)
MEASURED_INTERACTION_ACTIONS = ("lift_off",)
LID_MODES = ("joint", "detached")
LID_MODE_KEY = "lid_mode"
#: measured, never asked: from `target_joint` and the converter's joint role
ARTICULATION_KINDS = ("rigid", "closure", "spinner", "micro", "pivot_tool", "unknown")
SUPPORT_KEY = "support"
MOBILITY_KEY = "mobility"
INTERACTIONS_KEY = "interactions"


def grounding_for_support(support: str | None) -> str:
    """The grounding axis for one `support` answer; anything else is `unknown`."""
    return SUPPORT_TO_GROUNDING.get(str(support or "unknown"), "unknown")


#: support assumed from the grounding axis when the prior has no `support` answer
GROUNDING_TO_SUPPORT = {"standing": "floor", "unposed": "loose", "mounted": "wall"}
MOUNTED_SUPPORTS = ("wall", "ceiling", "builtin")


def test_support(info: dict | None) -> str:
    """The support class the scene is built for: the prior's `support` when it
    answered, else the grounding (standing -> floor, unposed -> loose, mounted ->
    wall), else floor. Decides the test pose (`loose` -> its most stable resting
    face) and the mount scene (wall / ceiling / builtin)."""
    info = info or {}
    s = info.get(SUPPORT_KEY)
    if s in SUPPORTS:
        return str(s)
    return GROUNDING_TO_SUPPORT.get(info.get(GROUNDING_KEY), "floor")


def articulation_kind(info: dict) -> str:
    """`rigid` / `closure` / `spinner` / `micro` / `pivot_tool` / `unknown`, measured.

    Read from what the converter already decided (`convert._joint_role` /
    `role_from_names`, overridden by the travel prior): `leaf_spinner`,
    `micro_actuator`, `leaf_role` / `range_role`. `pivot_tool` = an articulated `loose`
    object whose joint is none of the other three (pliers, scissors).
    """
    if not info.get("target_joint"):
        return "rigid"
    if info.get("leaf_spinner"):
        return "spinner"
    if info.get("micro_actuator") or info.get("range_role") == "micro":
        return "micro"
    if "closure" in (info.get("leaf_role"), info.get("range_role")):
        return "closure"
    if info.get(SUPPORT_KEY) == "loose":
        return "pivot_tool"
    return "unknown"

# --- the gate blocks the six profiles are built from ----------------------------------

#: true of any converted asset, however it is grounded or posed.
#: M5: implausible size/mass fails the release, every profile.
_CORE = ("G2", "G3", "G4", "G7", "M1", "M2", "M5", "N1")

#: Empty on purpose. A gate here would need a canonical upright: one that compares
#: against world vertical rather than the settled pose. G1 and G6 do not: G1's
#: `tilt_deg` is rotation away from the authored pose, and G6 is the critical tilt of
#: the settled pose toward its own weakest support edge. So for a figurine on its side
#: they ask "does it stay where you put it", a fair question, and they answer it.
#: Excusing them for `unposed` objects also hid real failures. Kept so `_gating_set`
#: shows where such a gate would go.
_UPRIGHT: tuple[str, ...] = ()

#: needs floor contact, but not a canonical upright. `standing` + `unposed`.
#: I2 goes with it: a loose object still rests on a surface and can slip, which a
#: bolted one cannot. G1 needs a floor to settle onto, not an upright. `mounted` objects
#: (a urinal, a ceiling lamp) have no floor contact in their intended use, so a floor
#: scene is the wrong scene for them.
_ON_FLOOR = ("I2", "G1")

#: Tipping is judged only where there is an upright. An `unposed` object rests in its
#: most stable pose and has no designed upright to keep, so G6 gates `standing` only
#: (it still runs on `unposed` and is recorded, see `_measured_set`).
_STANDING_ONLY = ("G6",)

#: An `unposed` object has no fixed up or "into the body" side, so "opens by itself
#: under gravity" (A3) and "opens inward" (S1) do not gate it. G6 joins them (above).
#: All three are still measured and recorded for `unposed`.
_UNPOSED_NOT_GATING = ("A3", "S1", "G6")

#: `unposed`: G1 runs in the test pose and records the other stable poses as
#: `G1.rest_set`. A8b runs in the stable test pose: a pivot tool's joint is driven at
#: the DOF with the body lying free on the floor. A8 (a handle pull) stays n/a: there is
#: no canonical base for a pull to brace against.
_ARTIC_UNPOSED = ("A8b",)

#: Empty on purpose. The collider budget (G5) is a fact about the mesh, not about how
#: the object is grounded, so grounding cannot decide whether it gates; it is a
#: diagnostic everywhere. No non-gating code (`gate_docs.Gate.gating` False) belongs in any
#: profile's gating set. Kept so `_gating_set` shows where a grounding-specific
#: addition would go.
_MOUNTED_EXTRA: tuple[str, ...] = ()

#: everything that presupposes a joint.
#: A1b is not here: its premise (a moving part bigger than its carcass means an
#: inverted hierarchy) fails legitimate leaves such as monitors on stands, laptops and
#: faucets. It is a diagnostic below: recorded, never gating.
_ARTIC = ("A1", "A2", "A3", "A4", "A5", "A6b", "A7", "S1")

#: articulation gates that additionally need a free-standing base on a floor.
#: The free-base pair runs first and A6/A6b are the fallback. Where a profile lists both
#: A6b and A8b, acceptance reads them as one gate, their union `A6b|A8b`
#: (`criteria.OPENS_ID`).
_ARTIC_FREE_BASE = ("A8b",)

#: The handle pulls (A6 welded, A8 free base) are diagnostic: one reference force is a
#: coin flip near the threshold; the swept DOF drives A6b/A8b gate. They still run where
#: the profile would have run them (A6 on any articulated object, A8 where there is a
#: free base), so `MEASURED` (below) is what the dynamic tier runs.
_ARTIC_DIAG = ("A6",)
_ARTIC_FREE_BASE_DIAG = ("A8",)

#: recorded but never gating, in every profile.
#: N5 is in no profile on purpose. Contact sanity (`tunnelled`, floor sink, a fatal)
#: carries no floor-standing premise, so it is measured for `mounted` too, where I2
#: itself is `n/a`. Read off the floor battery's settle and ramp.
#: N6: the mount weld's peak load over the A3 settle, mounted only.
#: I4 (profile-driven grasp): not an acceptance gate, and not run in this release.
DIAGNOSTIC = ("A1b", "A6", "A8", "G5", "I4", "M3", "M4", "N2", "N5", "N6")

#: Part classes whose motion a gate records but does not count against the object.
#: A3: a `rotating_part` (continuous or spinner joint, a detected wheel or caster
#: swivel) has no closed state to leave, so turning under gravity is not "opens by
#: itself". A5: a wheel spun by a driven neighbour is not a coupling defect.
GATE_EXEMPT_PART_CLASSES = {"A3": ("rotating_part",), "A5": ("rotating_part",)}

_ORDER = {code: i for i, code in enumerate(gate_docs.GATES)}


def profile_name(articulation: str, grounding: str) -> str:
    """The one place a profile name is minted. `Rigid-Standing`, `Articulated-Mounted`."""
    if articulation not in ARTICULATIONS:
        raise KeyError(f"unknown articulation {articulation!r}")
    if grounding not in GROUNDINGS:
        raise KeyError(f"unknown grounding {grounding!r}")
    return f"{articulation.capitalize()}-{grounding.capitalize()}"


def _gating_set(articulation: str, grounding: str) -> tuple[str, ...]:
    attrs = set(_CORE)
    if grounding in ("standing", "unposed"):
        attrs |= set(_ON_FLOOR)
    if grounding == "standing":
        attrs |= set(_UPRIGHT) | set(_STANDING_ONLY)
    if grounding == "mounted":
        attrs |= set(_MOUNTED_EXTRA)
    if articulation == "articulated":
        attrs |= set(_ARTIC)
        if grounding == "standing":
            attrs |= set(_ARTIC_FREE_BASE)
        if grounding == "unposed":
            attrs |= set(_ARTIC_UNPOSED)
    if grounding == "unposed":
        attrs -= set(_UNPOSED_NOT_GATING)
    return tuple(sorted(attrs, key=lambda c: _ORDER.get(c, 999)))


#: profile name -> gating set. Six, from the 2 x 3 product.
PROFILES: dict[str, tuple[str, ...]] = {
    profile_name(a, g): _gating_set(a, g) for a in ARTICULATIONS for g in GROUNDINGS
}

def _measured_set(articulation: str, grounding: str) -> tuple[str, ...]:
    attrs = set(_gating_set(articulation, grounding))
    if articulation == "articulated":
        attrs |= set(_ARTIC_DIAG)
        if grounding == "standing":
            attrs |= set(_ARTIC_FREE_BASE_DIAG)
    if grounding == "unposed":   # still run and recorded, never gating
        attrs |= {"G6"} | ({"A3", "S1"} if articulation == "articulated" else set())
    return tuple(sorted(attrs, key=lambda c: _ORDER.get(c, 999)))


#: profile name -> what the dynamic tier RUNS: the gating set plus the profile-scoped
#: diagnostics (A6, A8). Only `PROFILES` decides acceptance.
MEASURED: dict[str, tuple[str, ...]] = {
    profile_name(a, g): _measured_set(a, g) for a in ARTICULATIONS for g in GROUNDINGS
}

#: profile name -> (articulation, grounding), so a consumer never parses the name.
AXES: dict[str, tuple[str, str]] = {
    profile_name(a, g): (a, g) for a in ARTICULATIONS for g in GROUNDINGS
}

#: legacy profile names, accepted on the CLI and in `run_profile(profile=...)`.
#: `Rigid-Prop` and `Articulated-Free` map to standing; `Articulated-Fixed` to mounted.
LEGACY_PROFILES = {
    "Rigid-Prop": "Rigid-Standing",
    "Articulated-Free": "Articulated-Standing",
    "Articulated-Fixed": "Articulated-Mounted",
}

#: convenience sets for testing a profile's articulation axis.
ARTICULATED_PROFILES = frozenset(
    n for n, (a, _) in AXES.items() if a == "articulated")
RIGID_PROFILES = frozenset(n for n, (a, _) in AXES.items() if a == "rigid")


def resolve_profile(name: str) -> str:
    """A profile name, accepting the legacy names. Raises on anything else."""
    n = LEGACY_PROFILES.get(name, name)
    if n not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; known: {sorted(PROFILES)}")
    return n


# --- why a gate is n/a ----------------------------------------------------------------
_WHY_RIGID = ("rigid: the asset declares no target joint, so there is no articulation "
              "to test")
#: The `"upright"` entries are reached by G6 (`_STANDING_ONLY`) and by any future
#: `_UPRIGHT` gate: one measured against world vertical.
_WHY = {
    "unposed": {
        "upright": "unposed: no canonical upright, so a verdict measured against world "
                   "vertical has no reference to measure from",
        "free_base": "unposed: A8 needs the asset standing on its base; there is no "
                     "canonical base to stand on (A8b runs, in the stable test pose)",
        # reachable only if an `_ON_FLOOR` gate is ever excused for `unposed`, which
        # `_gating_set` does not do; present so such a change shows up in the record
        # rather than as a KeyError in a corpus run.
        "on_floor": "unposed: gated on this profile; if you are reading this, "
                    "`_gating_set` changed and this reason needs writing",
    },
    "mounted": {
        "upright": "mounted: wall / ceiling / built-in, so there is no world-vertical "
                   "reference and no floor to take it from",
        "on_floor": "mounted: no floor contact and no support polygon",
        "free_base": "mounted: the base is welded at its mount face (mount.py)",
    },
}


def _why_excluded(code: str, articulation: str, grounding: str) -> str:
    if code in _ARTIC or code in _ARTIC_DIAG:
        return _WHY_RIGID
    if code in _ARTIC_FREE_BASE or code in _ARTIC_FREE_BASE_DIAG:
        return _WHY_RIGID if articulation == "rigid" else _WHY[grounding]["free_base"]
    if code in _UPRIGHT:
        return _WHY[grounding]["upright"]
    if code in _ON_FLOOR:
        return _WHY[grounding]["on_floor"]
    if code in _STANDING_ONLY:   # G6: needs a floor and a designed upright
        return _WHY[grounding]["on_floor" if grounding == "mounted" else "upright"]
    return f"not in profile {profile_name(articulation, grounding)}"


#: diagnostics a profile can excuse (they presuppose a joint or a free base)
_SCOPED_DIAG = _ARTIC_DIAG + _ARTIC_FREE_BASE_DIAG

#: every gate any profile gates: the universe an exclusion is measured against.
ALL_GATED = tuple(sorted(
    {c for members in PROFILES.values() for c in members},
    key=lambda c: _ORDER.get(c, 999)))


def not_applicable(profile: str) -> dict[str, dict[str, Any]]:
    """The gates this profile EXCUSES, each with the reason and the axis that did it.

    Not the same as "every code this profile does not list": a diagnostic (G5, M3, ...)
    is measured and reported in `diagnostics`, so excusing it here would double-count.
    """
    prof = resolve_profile(profile)
    articulation, grounding = AXES[prof]
    out = {}
    for code in ALL_GATED + _SCOPED_DIAG:
        if code in MEASURED[prof] or (code in DIAGNOSTIC and code not in _SCOPED_DIAG):
            continue
        axis = "articulation" if code in _ARTIC + _ARTIC_DIAG or (
            code in _ARTIC_FREE_BASE + _ARTIC_FREE_BASE_DIAG
            and articulation == "rigid") else "grounding"
        out[code] = {
            "status": "n/a",
            "why": _why_excluded(code, articulation, grounding),
            "excluded_by": f"{axis}={articulation if axis == 'articulation' else grounding}",
        }
    return out


# --- where each attribute is decided today ---------------------------------------
#: attribute -> the dynamic gate that decides it (implemented, but needs a rollout)
DYNAMIC = {
    # slip onset on the G6 tilt ramp vs the contact's own friction angle (the
    # friction-table question is M4).
    "I2": "simsure.sim.rollouts.battery.floor_battery: slip-onset angle within the "
          "friction-angle band",
    "G1": "simsure.sim.rollouts.battery.floor_battery settle (sim.rollouts.primitives."
          "settle + sim.rollouts.protocol.g1_reading), every hinge/slide pinned at its "
          "authored value (leaf drift is A3), in the test pose (`loose`: the most stable "
          "resting face, sim.restpose.test_pose; the other stable poses are recorded as "
          "G1.rest_set)",
    "G2": "simsure.verify.newton.gates.g2_rest on Newton; MuJoCo decides it without a "
          "rollout (verify.mujoco.static.contact.check_g2_rest_overlap)",
    "A3": "simsure.sim.a3_settle._settle (10 s, joints free) auto_opens; rotating_part "
          "exempt; mounted: in the mount scene (sim.mount.welded_scene)",
    "A4": "simsure.sim.a3_settle._sweep: every joint swept over its range (record "
          "G2_A4_sweep)",
    "A5": "simsure.verify.mujoco.perjoint.isolation: each joint that opens, driven again "
          "with the carcass welded and the others FREE; every other hinge/slide stays "
          "within thresholds.a5_tol (rotating_part exempt); n/a with one joint",
    "A6": "simsure.verify.mujoco.force_probe.probe: pull at the handle, carcass welded",
    # captions for the swept probes, so no report can print a code nothing defines.
    "A6b": "simsure.verify.mujoco.force_probe.probe_dof: qfrc_applied at the target DOF, "
           "swept in units of the leaf's own gravitational holding torque",
    "A8": "simsure.verify.mujoco.freebase_probe.probe_freebase: pull at the handle, free "
          "base on a floor",
    "A8b": "simsure.verify.mujoco.freebase_probe.probe_freebase_dof: qfrc_applied at the "
           "target DOF with the carcass free, swept over the same k ladder as A6b",
    "G6": "simsure.sim.rollouts.battery.floor_battery: critical tilt angle (support "
          "polygon + scale-correct ramp, joints pinned) vs the support-class threshold",
    "I4": "not in this release (the grasp probe is not released)",
    "N1": "simsure.core.readings.n1_reading: no fatal from the rollout monitor in any of "
          "the object's rollouts",
    "N2": "simsure.sim.records.MetricRecorder energy_growth_frac (non-gating)",
    "N6": "simsure.sim.mount.WeldLoad: peak weld force over the mounted A3 settle <= "
          "WELD_LOAD_K * m * g",
    "N5": "simsure.verify.mujoco.freebase_probe.slope_drop_report: `tunnelled` and "
          "`floor_pen_mm` only, the two fields with no floor-standing premise",
    "S1": "simsure.verify.newton.gates.s1_inward on Newton; MuJoCo decides it without a "
          "rollout (verify.mujoco.static.contact.check_s1_inward)",
}

#: attribute -> what exists, when it is less than the attribute asks for
PARTIAL = {
    "G4": "cavity: simsure.verify.mujoco.static.cavity.check_g4_cavity; handle-in-"
          "collision filter at build; clearance is refined (refine.colliders.carve), "
          "not tested",
    "A2": "rest-pose audit + the joint sweep's degenerate-range verdict + agreement with "
          "the source's own joint where one exists; no verdict reads these yet, so not "
          "decided here",
    "A7": "static attachment + orphan geometry here; simsure.refine.rigid_package."
          "articulation_check checks the exact leaf<->carcass gap (authored packages, "
          "target joint only)",
}


def status_for(attr: str, findings: dict[str, Finding],
               checks: dict[str, str] | None = None) -> dict[str, Any]:
    """One attribute's status for this asset. ``checks`` maps an attribute code to the
    import path of the check that made its finding, written as `by`; each engine passes
    its own table (`verify.mujoco.static.run.CHECK_NAMES`,
    `verify.newton.static_usd.CHECK_NAMES`)."""
    f = findings.get(attr)
    if f is not None:
        if f.detail and "n/a" in f.detail:
            return {"status": "n/a", "why": f.detail["n/a"]}
        if f.detail and "error" in f.detail:
            return {"status": "error", "why": f.detail["error"]}
        return {"status": "pass" if f.passed else "fail",
                "by": (checks or {}).get(attr, f.name), "value": f.value}
    if attr in PARTIAL:
        return {"status": "partial", "why": PARTIAL[attr]}
    if attr in DYNAMIC:
        return {"status": "needs-rollout", "by": DYNAMIC[attr]}
    return {"status": "unimplemented", "why": "no test"}


# --- axis selection -------------------------------------------------------------------
@dataclass(frozen=True)
class Axes:
    """The two facts that pick a profile, plus the honesty tag on the second one."""

    articulation: str
    #: what was scored. Never "unknown" (see DEFAULT_GROUNDING).
    grounding: str
    #: exactly what the record said, including "unknown" and including nothing at all.
    declared: str | None
    #: True when `grounding` was defaulted rather than answered.
    assumed: bool
    #: who answered: "vlm", "manual", ... or "absent"/"invalid" when nobody did.
    source: str
    #: the profiler fields underneath the axis; None when the record has none
    support: str | None = None
    mobility: str | None = None
    articulation_kind: str = "unknown"

    @property
    def profile(self) -> str:
        return profile_name(self.articulation, self.grounding)

    def as_record(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "articulation": self.articulation,
            "grounding": self.grounding,
            "grounding_declared": self.declared,
            "grounding_assumed": self.assumed,
            "grounding_source": self.source,
            "support": self.support,
            "mobility": self.mobility,
            "articulation_kind": self.articulation_kind,
        }


def read_axes(info: dict, articulated: bool | None = None,
              grounding: str | None = None) -> Axes:
    """The one place an asset record is turned into a profile.

    `info` is `convert_info.json` (or a release record with the same keys).
    `articulated` overrides the `target_joint` reading for call sites that know it
    from their own data; `grounding` overrides the record, for the CLI.
    """
    art = ("articulated"
           if (bool(info.get("target_joint")) if articulated is None else articulated)
           else "rigid")
    declared = grounding if grounding is not None else info.get(GROUNDING_KEY)
    source = str(info.get(GROUNDING_SOURCE_KEY) or "absent")
    if grounding is not None:
        source = "override"
    extra = {"support": info.get(SUPPORT_KEY), "mobility": info.get(MOBILITY_KEY),
             "articulation_kind": (articulation_kind(info) if articulated is None
                                   else "rigid" if art == "rigid"
                                   else articulation_kind({**info, "target_joint": 1}))}
    if declared in GROUNDINGS:
        return Axes(art, str(declared), str(declared), False, source, **extra)
    # abstained, absent, or garbage -> score as standing, and tag it.
    if declared is not None and declared not in GROUNDING_ANSWERS:
        source = "invalid"
    return Axes(art, DEFAULT_GROUNDING, declared, True, source, **extra)


def select_profile(asset: Any, grounding: str | None = None) -> str:
    """Pick a profile from the asset itself (a `verify.mujoco.static.asset.Asset`; core
    never imports the verifier, not even for typing). See :func:`read_axes` for the two
    axes."""
    return read_axes(asset.info, grounding=grounding).profile


#: the G7 detail fields a static record keeps (`g7_reading`)
G7_KEEP = ("n_wafer_hulls", "n_duplicate_shells", "n_orphaned_meshes", "thinnest_hull_mm",
           "wafer_floor_mm", "wafer_min_mm", "wafer_joints", "wafer_on_carcass",
           "wafer_bodies")


def error_text(gates: dict) -> dict[str, str]:
    """{gate: why} for every gate that errored, from :func:`status_for` results. Records
    keep it so an errored gate says why; empty when nothing errored."""
    return {k: v.get("why") for k, v in gates.items() if v.get("status") == "error"}


def g7_reading(profile: dict) -> dict | None:
    """G7's detail from a :func:`run_profile` result, compact enough for every static
    record (`criteria` re-judges G7 from it). None without a G7 finding."""
    f = ((profile or {}).get("findings") or {}).get("G7")
    det = (f or {}).get("detail") if isinstance(f, dict) else None
    if not isinstance(det, dict):
        return None
    out = {k: det[k] for k in G7_KEEP if k in det}
    wb = out.get("wafer_bodies")
    if isinstance(wb, dict) and len(wb) > 20:
        out["wafer_bodies"] = dict(sorted(wb.items(), key=lambda kv: -kv[1]["n"])[:20])
    return out
