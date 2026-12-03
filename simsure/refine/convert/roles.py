"""Part-role words and regexes, sizing and frame constants, collider and hollow-leaf
constants.
"""
from __future__ import annotations

import re

import numpy as np

from simsure.refine import mass_model, meshprep
from simsure.sim import probe_scenes as PS


#: Parts whose name says they are the thing a hand takes hold of. Part names are free
#: text, so the list is broad: a missed word leaves a real pull point read as an
#: anonymous panel, and the probe pulls on a flat face instead.
#:
#: Matching is substring on purpose: `handlebar`, `Doorhandle` and `knobs` are all
#: handles, and a word-boundary form rejects each of them. `\b` is doubly wrong here
#: because it counts `_` as a word character, so it would reject `handle_1`, the most
#: common naming. The cost of substring matching is false friends (`pulley` is not a
#: pull), excluded by `_HANDLE_FALSE_FRIENDS`.
_HANDLE_WORDS = (
    "handle", "handgrip", "grip", "knob", "pull", "lever", "latch", "crank", "hook",
)


#: Words that contain a handle word but are not handles. Checked before the match.
_HANDLE_FALSE_FRIENDS = re.compile(r"pulley|pullout\s*shelf", re.I)


_HANDLE_CORE = re.compile("|".join(_HANDLE_WORDS), re.I)


class _HandlePattern:
    """`HANDLE_RE`-shaped, so every existing `HANDLE_RE.search(name)` call site is
    unchanged, but able to veto a false friend before answering."""

    def search(self, s):
        s = s or ""
        if _HANDLE_FALSE_FRIENDS.search(s):
            return None
        return _HANDLE_CORE.search(s)


HANDLE_RE = _HandlePattern()


#: Parts whose name says they are the thing that closes an opening. Separate from
#: `HANDLE_RE`: an asset can have a door joint and a handle joint, and "articulates"
#: means very different things depending on which one moved (a chest whose only joints
#: are swivel pull rings passes A8 with no lid hinge at all).
CLOSURE_RE = re.compile(
    r"door|lid|drawer|hatch|flap|cover|shutter|window|gate|tailgate|trunk|bonnet|hood",
    re.I)


#: Parts whose small travel is the mechanism. A trigger moves a few millimetres, a
#: rocker switch a few degrees, and both are correctly annotated when they do. Without
#: this, the `degenerate_range` rung would treat any range below `PS.DEGENERATE_*` as an
#: annotation defect and widen it to a flat 90 deg / 10 cm (a 5 mm pistol trigger
#: widened to 40 % of the gun's length).
#:
#: `bolt` and `knob` are absent on purpose: `SPINNER_RE` already claims them, and a
#: rifle bolt or a control knob is a spinner question (no open state) rather than a
#: small-travel one. Two lists claiming one part would make the role depend on which
#: test ran first.
MICRO_TRAVEL_RE = re.compile(
    r"trigger|button|switch|latch|catch|safety|clasp|clip|toggle|"
    r"pedal|key(?:pad|board)?\b|magazine\s*release|slide\s*stop|thumb\s*rest",
    re.I)


#: The same objects the probe scores with, not copies of their values, so the widener
#: and the scorer cannot disagree about what "too small" means. A declared slide travel
#: at least `PLAUSIBLE_SLIDE_FRACTION` of the object's longest side is plausible for its
#: size and is not widened, whatever the absolute number (a 5.2 mm trigger on a 25 cm
#: pistol is 2.1 %); a hinge is judged in degrees, which are already scale-free, so
#: `PLAUSIBLE_MICRO_HINGE_RAD` is about the part: 8 deg passes a trigger, a rocker
#: switch and a latch, and a cupboard door declaring 3 deg still fails it.
#: `sim.probe_scenes` owns them because this package imports that module, not the
#: other way round.
PLAUSIBLE_SLIDE_FRACTION = PS.PLAUSIBLE_SLIDE_FRACTION


PLAUSIBLE_MICRO_HINGE_RAD = PS.PLAUSIBLE_MICRO_HINGE_RAD


#: A range set exactly at the probe's degeneracy floor can still read as below it:
#: `model.xml` prints the limit to 6 significant digits and `_degenerate` tests
#: `avail < threshold` strictly, so a repair that aims at the floor must clear it by a
#: margin wider than that round trip. 1 % is far above the 1e-6 relative error of the
#: print and far below anything that changes what the range means.
DEGENERATE_FLOOR_MARGIN = 1.01


#: How far a declared range may fall short of what the VLM travel prior expects and
#: still count as agreeing with it. 3x because the prior is an estimate from a picture:
#: a model that says "about 90 degrees" for a door that declares 70 is right, and a
#: tolerance tight enough to call that a defect would make the prior worse than the
#: flat constant it replaces. One-sided on purpose: a declared range larger than the
#: prior expects is never a degeneracy question at all.
PRIOR_TRAVEL_TOLERANCE = 3.0


#: Parts whose name says they turn without ever being "open". A `continuous` joint on
#: one of these is correct annotation, not a defect: a caster, a fan, a tuning knob and
#: a rifle bolt have no end stop. The pipeline scores articulation as "did it reach
#: 66.7 % of its range", which is meaningless without a range, so these are exempted
#: rather than given an invented limit.
#:
#: Bounded on both sides, unlike `HANDLE_RE`. A handle word inside a longer word is
#: still a handle (`Doorhandle`), but a spinner word inside a longer word usually is
#: not: `dial` matches "Radial" and "Sundial", `cog` matches "cognac", `fan` matches
#: "infant". A false spinner is worse than a miss here, because it exempts the joint
#: from the open test entirely.
#:
#: Free-spinning: it turns because something else drives it, and nobody reaches for
#: it. A wheel, a caster, a propeller.
_FREE_SPIN_WORDS = (
    "wheel", "wheels", "caster", "castor", "roller", "pulley", "fan", "blade",
    "propeller", "rotor", "turntable", "gear", "cog", "axle", "spindle", "flywheel",
)


#: Controls: they also have no open state, but a hand turns them on purpose. Same
#: exemption from the open-fraction test, opposite treatment in `pick_target`: a
#: faucet knob, a crank and a TV volume dial are often the right DOF to test.
_CONTROL_SPIN_WORDS = (
    "dial", "spinner", "screw", "bolt", "valve", "knob", "crank", "handwheel",
)


_SPINNER_WORDS = _FREE_SPIN_WORDS + _CONTROL_SPIN_WORDS


def _spin_re(words, extra: str = "") -> re.Pattern:
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(words) + r")(?![A-Za-z])" + extra,
                      re.I)


#: Everything with no open state. Drives the spinner exemption, `leaf_spinner` and the
#: A6/A8 `n/a`.
SPINNER_RE = _spin_re(_SPINNER_WORDS, r"|hinge\s*pin|\btap\b")


#: Only the free-spinning half. Drives the `pick_target` demotion and nothing else:
#: demoting controls there costs real subjects (`Control Knob` and `Crank Arm` are both
#: the graspable DOF of their object).
FREE_SPIN_RE = _spin_re(_FREE_SPIN_WORDS)


def extent_m_from_meta(meta: dict | None) -> float | None:
    """The object's longest side in metres, from the declared `dimension`.

    Transposition-proof: `dimension` is often written in the wrong axis order, but the
    maximum of the three is the same whichever order they are in. Shared by every
    caller so the prompt and the converter read the same extent (non-finite values
    are dropped).
    """
    raw = str((meta or {}).get("dimension") or "")
    try:
        vals = [float(v) for v in raw.replace("x", "*").split("*")]
    except (TypeError, ValueError):
        return None
    vals = [v for v in vals if np.isfinite(v) and v > 0]
    return max(vals) / 100.0 if vals else None


def _positive_number(v) -> float | None:
    """`v` as a usable positive magnitude, or None. Anything else (a string, None,
    a NaN, a negative) is an abstention, never an exception."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) and f > 0 else None


#: The role vocabulary, in one place. `priors.reader.TRAVEL_ROLES` is the model-facing
#: copy of it (the priors package does not import the converter), and a test asserts
#: the two are equal: a role added here without a matching answer set would be a role
#: the prior can never say and the converter can still return.
JOINT_ROLES = ("closure", "spinner", "micro", "unknown")


def role_from_names(names: str) -> str:
    """``spinner`` | ``closure`` | ``micro`` | ``unknown`` from moving-part names.

    One implementation of the taxonomy, used by everything that claims to use it
    (`Converter._joint_role` calls it after the VLM prior, which overrides it).

    Precedence is `spinner` -> `closure` -> `micro`, and `micro` comes after `closure`
    on purpose: a part named both ways ("Door Latch") hangs on a door, and the door is
    what the open test is about.
    """
    names = names or ""
    if SPINNER_RE.search(names):
        return "spinner"
    if CLOSURE_RE.search(names):
        return "closure"
    if MICRO_TRAVEL_RE.search(names):
        return "micro"
    return "unknown"


#: How much smaller than the largest moving group a handle-named group may be and
#: still win `pick_target`'s handle preference. 2x is a size comparability test, not
#: a threshold on importance: within it the handle plausibly is the mechanism (a faucet
#: handle, a bike brake lever), beyond it the handle is a fitting on something bigger
#: (a control knob against a washing-machine door, 171x). See `pick_target`.
HANDLE_SIZE_RATIO = 2.0


#: There is no up-axis guess: the up axis is the glTF convention, +Y, unconditionally,
#: and the declared `dimension` sets the scale and nothing else. Inferring up from the
#: joint annotation would be the same class of mistake as inferring it from the
#: declared dimension.
#:
#: Metres per mesh unit when the declared `dimension` is missing or unparseable: the
#: raw mesh extent read as metres. PhysXVerse meshes are normalised to a 2.0 max extent,
#: so this puts the asset at ~2 m across: inside M1's `SCALE_BAND_M` (0.02, 6.0) and
#: therefore judged rather than skipped. It is not metric and says so in the record
#: (`axes.scale_source == "raw_extent"`); a build that is honestly non-metric is worth
#: more than a missing one.
FALLBACK_SCALE_M_PER_UNIT = 1.0


#: The scale rule. Default: declared H / mesh +Y extent. When
#: that reading disagrees badly with the declared W and D (`aspect_err` above
#: SCALE_ASPECT_ERR) AND matching the longest declared side to the longest mesh extent
#: fits the sorted triple better by more than SCALE_LONGEST_MARGIN, the longest rule
#: wins. Example: a closed laptop declared 35*24*2 whose mesh is posed open: H = 2 cm
#: is the thickness, and the height rule would build it ~10x small.
#:
#: The fit is the mean |log(s*ext / declared)| over the sorted pairs (`_log_fit`), not
#: a relative error: a relative error divides by the 2 cm side and makes the 10x-small
#: build look like the better fit. The 0.4 margin sits in the valley of the fit-gain
#: histogram (PhysXVerse + PhysX-Mobility, aspect_err > 0.25): below it the switches are
#: mostly < 2x scale changes (noise in either reading); above it nearly all of the
#: "height scale < 1/3 of longest" class switches.
SCALE_ASPECT_ERR = 0.25


SCALE_LONGEST_MARGIN = 0.4


#: `compute_frame`'s drawer test (depth = the slide axis of a drawer). A slide votes only
#: if it is axis-aligned and horizontal (|component| >= DEPTH_SLIDE_ALIGN), its object is
#: not a door or window, and its leaf is not a sliding panel. A panel is thin across its
#: slide (<= DEPTH_PANEL_THIN of the object's extent there); a drawer is not. A "spans
#: the full width across the slide" test would be wrong: a real drawer spans ~90 % of
#: its carcass's width, and a half-width wardrobe panel passes it anyway.
DEPTH_SLIDE_ALIGN = 0.9


DEPTH_PANEL_THIN = 0.15


#: Words whose slides move sideways by design. Substring match on the lower-cased
#: category and object name: PhysX-Mobility files sliding windows under
#: "BuildingComponent" / "Architectural Component", which only the name gives away.
SIDEWAYS_SLIDE_CATEGORIES = ("door", "window")


#: Below this longest side (metres) an object has no front to find: a USB cap, a knife
#: blade or a phone slider slides off the end, and its slide must not set the yaw.
DEPTH_MIN_OBJECT_M = 0.3


#: A slide along an axis this many times the object's other horizontal extent runs to
#: the end of a long object (gun bolt, barbell plate, picture-frame insert), not out of
#: its front. The rule is for near-square objects (aspect ~1.4); above 2 the slides
#: seen were all end-slides.
DEPTH_MAX_ASPECT = 2.0


# No mass clamp: a clamp would report our bound rather than the source's density.
# The shell volume model (mass_model.part_volume) gives rho*V, and M2's plausibility
# band judges it.
DEFAULT_DENSITY = 600.0  # kg/m^3 when their free-text density is unparseable


MIN_THICKNESS = meshprep.MIN_THICKNESS   # re-exported; defined in meshprep


MIN_HULL_VOL = meshprep.MIN_HULL_VOL     # re-exported; defined in meshprep


MIN_MASS_KG = mass_model.MIN_MASS_KG   # re-exported; defined in mass_model


#: The mass model: rho x shell volume (`mass_model.part_volume`), the source's density
#: plus a manufacturing prior (our thickness table).
MASS_MODEL = "shell"


class LeafGeometryDropped(RuntimeError):
    """The moving leaf ended up with no geometry, so the asset cannot be simulated.

    A named exception because the corpus buckets failures by exception class
    (`str(error).split(":")[0]`), so a plain `RuntimeError` here would pool with every
    other build failure and a `ValueError` with every MuJoCo compile error. This defect
    is a property of the source asset, not of our build, and gets its own bucket.

    How it happens: a part thin enough to fail `_degenerate` is dropped on any arm
    without the `thicken` repair (MuJoCo cannot compile it as shipped), and on a
    button-like leaf that part was the leaf's only geometry. The body is then emitted
    empty, and MuJoCo refuses a moving body with no mass, taking the whole model with it.

    Raised here rather than left to the compiler so the record names the defect and the
    parts it lost, instead of `ValueError: mass and inertia of moving bodies must be
    larger than mjMINVAL` attributed to nothing in particular.
    """


MIN_PROTRUDE = 0.018  # m proud of the leaf face to read as a handle


MAX_HANDLE_FRAC = 0.35  # a handle spans less than this fraction of the leaf's largest dim


#: "not looked up yet", distinct from a looked-up `None`.
_UNSET = object()


#: The reference decomposition profile.
COACD_THRESHOLD = 0.05


COACD_MAX_HULLS = 24


#: `coacd_retry`: the coarse profile. Applied to one part at a time, and only where
#: the default profile actually left a wafer behind.
#:
#: Never applied blind: this profile on every part makes leaf-into-carcass penetration
#: worse on most objects. Fat colliders jam.
#:
#: The targeting works because the two populations are disjoint: sub-millimetre hulls
#: sit on small parts (under 10 cm), and large parts produce none. The parts that need
#: coarsening are not the parts that jam when coarsened. The trigger is the wafer itself
#: rather than a size cut, which gives the same separation without a size threshold.
COACD_THRESHOLD_COARSE = 0.10


COACD_MAX_HULLS_COARSE = 12


COACD_PREPROC_RES_COARSE = 30


#: `coacd_retry` sizes the wafer floor from `object_diag_m`, which approximates G7's own
#: `object_diagonal_m` (parts vs compiled collision geoms; they diverge by up to ~11.5 %).
#: When ours lands low, our floor is lower than the gate's and a hull the gate will fail
#: slips under the trigger.
#:
#: So the trigger is eager: 1.15 covers the worst-case divergence. Firing too often
#: costs one CoACD run on one part, and the acceptance test still has to be satisfied;
#: firing too rarely leaves a G7 failure in the output.
TRIGGER_DIAG_MARGIN = 1.15


#: No fill-rise guard on the coarse retry. The volume a retry adds bridges the part's
#: concavities, which could close a clearance something moves through; but nearly every
#: accepted retry fattens its part well past the coarse profile's average, and sweep
#: penetration shows no dose-response to the rise. A guard would reject the whole rung
#: and its G7 recoveries.

#: Swept leaf-into-carcass penetration (`_sweep_penetration`, the deepest overlap over
#: the target joint's whole travel) below which the cavity counts as genuinely open, so
#: leaf<->carcass contact can be left live instead of excluded (the `hollow` repair).
#: A sub-millimetre residual overlap is already enough to stop A6's sub-weight pull.
#:
#: The threshold and the pull are one decision: a cavity is "open enough" only relative
#: to the force that has to move through it. So it is derived
#: rather than picked. `PS.K_TORQUE_DEFAULT` is the fraction of the leaf's own
#: gravitational holding torque the probe delivers (~0.68 < 1, a sub-weight pull by
#: design), and the tolerance scales with it: the harder we are willing to push, the
#: more residual overlap a cavity may keep and still count as open.
#:
#: `HOLLOW_PEN_FULL_MM` is the tolerance at k = 1, a pull matching the leaf's weight.
#: At the default k that is ~0.68 mm.
#:
#: The objects that pass and fail A6 after the repair do not cleanly separate on swept
#: penetration: no single threshold divides them, so closed-pose overlap alone does not
#: predict whether a leaf can travel. This value trades the two errors.
HOLLOW_PEN_FULL_MM = 1.0


def hollow_pen_mm(force_k: float | None = None) -> float:
    """Swept leaf<->carcass overlap a cavity may keep and still count as open, in mm.

    Scaled by the probe's own `k`, because the two numbers answer the same question.
    Passing `k` explicitly is what lets a force sweep move both together instead of
    testing a harder pull against a tolerance chosen for a gentler one.
    """
    k = PS.K_TORQUE_DEFAULT if force_k is None else float(force_k)
    return HOLLOW_PEN_FULL_MM * max(k, 0.0)


#: The default value, for callers that just want the number (~0.68 mm).
HOLLOW_PEN_MM = hollow_pen_mm()


#: Adaptive re-decomposition triggers (see `Converter._refine_hulls`).
#: A decomposition that came back as this few hulls, filling this much of the part's own
#: convex hull, did not decompose anything: it returned the envelope. On a hollow part
#: that is the filled-cavity failure: the interior is solid and nothing fits inside it.
CAVITY_FILL_FRAC = 0.85


#: No CoACD setting recovers a filled cavity: merge on/off, a finer profile and
#: preprocess on/off all leave a cup 85-88 % filled, and a higher preprocess resolution
#: costs ~12x the time for a few points. So it is recorded here and repaired outside
#: CoACD: GSD on a timeout, the leaf carve on `hollow` (`colliders.py`), and G4's cavity
#: check reads the result.
CAVITY_UNRECOVERABLE = True


#: Mesh area over convex-hull area above which a part is read as enclosing a cavity.
#: A solid convex lump sits near 1.0; interior walls the hull cannot see push it up,
#: and a single open panel falls below 1.0 (its hull closes a face it does not have).
#:
#: Required alongside the fill test, not instead of it: "one hull at 100 % fill" is
#: also what a correctly-decomposed solid slab looks like, and the fill test alone would
#: re-decompose solid geometry at the fine carcass budget for nothing.
#:
#: Parts at or above 1.4 are the right ones by name (cabinet and oven bodies ~3.0, cups
#: ~2.3, drawers ~2.0), while the low end is divider panels and door frames (~0.1).
HOLLOW_AREA_RATIO = 1.4


#: How a declared joint range names, or fails to name, a direction of opening. Read
#: from the raw URDF limits, never from the range the converter ends up emitting: a
#: `continuous` joint we bounded at +/-180 would otherwise classify as `symmetric` and
#: credit the dataset with a symmetry we invented.
#:
#: The distinction is the whole content of "is this repair ours or theirs":
#:   * `one_sided`   the annotation names a direction. Driving the leaf the other way
#:                   contradicts it, and a leaf that will not open the declared way is
#:                   a source defect, reported as a failure rather than flipped away.
#:   * `symmetric`   comparable travel both ways: which way opens is genuinely
#:                   undetermined, and our keep-the-larger rule is breaking a tie.
#:   * `lopsided`    both declared, one much smaller. The small side is still a limit.
#:   * `absent`      no limit shipped. We supply the range; every verdict downstream is
#:                   scored against an annotation of ours.
#:   * `zero`        declared, and declares no travel at all.
DECLARED_DIRECTIONS = ("one_sided", "symmetric", "lopsided", "absent", "zero")


#: Below this the smaller declared side counts as comparable to the larger and the
#: annotation is read as not naming a direction. Generous on purpose: at 0.5 a 2:1
#: range still reads as ambiguous, so a finding that survives it is not an artefact of
#: a tight threshold.
SYMMETRIC_RATIO = 0.5


def _declared_direction(lower, upper) -> str:
    """Which of :data:`DECLARED_DIRECTIONS` the shipped limits amount to."""
    if lower is None or upper is None:
        return "absent"
    tp, tn = max(float(upper), 0.0), max(-float(lower), 0.0)
    if max(tp, tn) <= 1e-9:
        return "zero"
    if min(tp, tn) <= 1e-9:
        return "one_sided"
    return "symmetric" if min(tp, tn) / max(tp, tn) > SYMMETRIC_RATIO else "lopsided"
