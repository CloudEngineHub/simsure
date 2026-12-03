"""Every verdict threshold, in one module.

Each constant carries its unit and its scale rule: ``abs`` = an absolute number that
does not scale with the object, ``rel`` = relative to a size or a weight, ``angle`` =
dimensionless. Module-level aliases (``floor_scene.TILT_FAIL_DEG``,
``force_probe.OPEN_FRAC`` ...) point here.

Changing a value is a re-score of the stored metrics, not a re-sim, wherever the
verdict reads ``records`` metrics.

The helpers at the bottom (:func:`size_L`, :func:`time_scale`, :func:`solref_tc`, the
ramp schedule and the support class) are the scale-free rules.
"""
from __future__ import annotations

import math

import numpy as np

GRAVITY = 9.81  # m/s^2

# --- divergence / fatal monitor -------------------------------------------------
#: |qacc|_max above this aborts a rollout as exploded (floor_scene, screen, ramps). abs.
QACC_EXPLODE = 1.0e8
#: ||qacc|| above this = "diverging" on a robot trace. Robot path only: the corpus probes
#: use the sustained test below, because this absolute bar fails many light objects. abs.
QACC_BLOWUP = 1.0e4
#: drive "diverged": point-equivalent |qacc| (rotational DOFs x L) above
#: QACC_SUSTAINED_G * g for more than QACC_SUSTAINED_S of the drive. rel (g) + s.
QACC_SUSTAINED_G = 1000.0   # 100 g flags plain contact chatter on a light leaf
QACC_SUSTAINED_S = 0.1
#: first-sample ballistic jump: fail if displacement > JUMP_FACTOR * ballistic + JUMP_EXTRA_M
#: (usd-content-agents' rule). rel (ballistic) + abs floor.
JUMP_FACTOR = 3.0
JUMP_EXTRA_M = 0.002
#: a dropped free body must have moved this fraction of its ballistic fall by sample 4.
GRAVITY_RESPONSE_SAMPLES = 4
GRAVITY_RESPONSE_FRAC = 0.1
#: compact-trace / monitor sample rate. Hz.
SAMPLE_HZ = 50.0
#: window over which rest is read (RMS speed and displacement). s.
TAIL_S = 0.5

# --- robot-trace checks --------------------------------------------------------
PENETRATION_M = -0.015          # m, contact.dist below this is a penetration. abs.
SETTLE_VEL = 0.05               # rad|m /s, final |qvel| (mixed units; robot path only). abs.
DRIFT = 0.05                    # m|rad, net non-task joint move. abs.
JITTER = 0.10                   # m|rad, path length, reported only. abs.
ENERGY_GROWTH_FRAC = 0.25       # fraction of the motion's energy scale. rel.
COLLATERAL_HINGE = 0.12         # rad, sibling hinge excursion = coupled. angle.
COLLATERAL_SLIDE = 0.02         # m, sibling slide excursion = coupled. abs.
AUTO_ACTUATION_HINGE = 0.15     # rad, target moved before the pull (robot only). angle.
AUTO_ACTUATION_SLIDE = 0.03     # m, same for a slide. abs.
ROBOT_CONTACT = -0.05           # m, robot-asset penetration (robot only). abs.

# --- A3 welded settle ---------------------------------------------------------------
SCREEN_SETTLE_VEL = 0.05        # rad|m /s, movable DOFs at rest. abs.
AUTO_OPEN_HINGE_RAD = 0.087     # rad (~5 deg), A3 drift that counts as opening. angle.
AUTO_OPEN_SLIDE_M = 0.005       # m, same for a drawer. abs.
#: A3 creep: `frictionloss` is a soft constraint, so a held leaf can creep and cross the
#: drift bar only after the settle window. The settle fits the slope of q over its last
#: A3_CREEP_FIT_S and extrapolates it to A3_CREEP_HORIZON_S (clipped to the joint
#: range); a projected drift over the bar is `auto_opens_creep`, an A3 defect. s, abs.
A3_CREEP_FIT_S = 2.0
A3_CREEP_HORIZON_S = 60.0
#: MuJoCo `opt.noslip_iterations` written on `frictionloss` arms when
#: SIMSURE_REFINE_JOINT_NOSLIP is on (default; =0 turns it off): turns the soft frictionloss
#: hold into a hard static one. Iterations, not a threshold.
JOINT_NOSLIP_ITERATIONS = 10
#: A model with no-slip may not have a leaf-carcass collider pair overlapping deeper
#: than this at rest (qpos 0): no-slip makes that contact's friction hard and the leaf
#: cannot move (`colliders.clear_rest_overlap`). Set just above MuJoCo's own resting
#: penetration (<= 0.07 mm on clear rests). m, abs.
REST_OVERLAP_TOL_M = 1e-4
SWEEP_PENETRATION_MM = 10.0     # mm, G2 sweep self-collision flag. abs.
#: G2 at rest: deepest overlap between two weld groups at q = rest, contact excludes
#: stripped, fails above max(G2_REST_MIN_MM, G2_REST_FRAC * L), L = bbox diagonal
#: (usd-content-agents' 5 mm / 2.5 % rule). A drive reads penetration growth over its
#: first frame, so static overlap is this check's job alone. rel + abs floor.
G2_REST_MIN_MM = 5.0
G2_REST_FRAC = 0.025

# --- G4 cavity (sim.cavity._cavity) -------------------------------------------------
#: G4 needs a cavity of at least this many voxels (pitch = object diagonal / 128, so
#: scale-free) before a filled one can fail it: 4^3, one cube 4 voxels wide. The cavity
#: already loses a 2-voxel skin, so what is left below this is a sliver. Real cavities
#: on panel objects measure 15,000-139,000 voxels, far above it. count.
G4_MIN_CAVITY_VOX = 64

# --- S1 inward (static kinematic sweep) -------------------------------------------
#: A leaf opens into its carcass when, swept over its declared travel on the
#: no-exclude model, the share of its collider vertices inside the carcass convex hull
#: grows by more than S1_HULL_FRAC and it goes in deep: carcass contact penetration
#: grows by S1_PEN_GROWTH_MM, or the p95 depth of its vertices inside that hull grows
#: by S1_DEPTH_FRAC of the carcass bbox diagonal (a hollow cavity has no contact to
#: deepen). The hull test alone fails good small switches and lamps; the depth test
#: removes those false fails. rel + abs.
S1_HULL_FRAC = 0.25
S1_PEN_GROWTH_MM = 15.0
S1_DEPTH_FRAC = 0.02
S1_SAMPLES = 25
S1_MAX_VERTS = 4000

# --- floor settle G1, shared "rests" ----------------------------------------------
REST_SPEED = 0.02               # rad|m /s, "still moving" for t_rest only. abs.
TILT_FAIL_DEG = 10.0            # deg, settled lean = tipped (G1/A8). angle.
SLIDE_FAIL_M = 0.10             # m, settled slide = skated (G1). abs.
SINK_FAIL_MM = 30.0             # mm, floor penetration = sank (G1, N5). abs.
#: The rest-pose step (`restpose.find_rest_pose`) only straightens a standing asset: a
#: support face that turns the authored up axis more than this is never tried, so the
#: step cannot lay an object down or flip it. angle.
REST_POSE_MAX_TURN_DEG = 15.0
#: ...and it settles at most this many of the remaining faces, largest first. count.
REST_POSE_MAX_TRIES = 6
#: a collider point within SUPPORT_TOL_FRAC * size_L of the floor carries load (G6
#: support polygon). Relative, because an absolute 5 mm is 17 % of a 3 cm object and
#: 0.3 % of a wardrobe.
SUPPORT_TOL_FRAC = 0.005        # of size_L. rel.
#: A8 skate: carcass slide under the pull, as a fraction of size_L. Call site:
#: `a8_skate_m`.
A8_SKATE_FRAC = 0.05            # of size_L. rel.
#: A8 tip/skate retest pull, as a fraction of the asset's weight. Only for a pull that
#: is not carcass-capped (explicit force, legacy laws): the torque law's pull already is
#: (PULL_CARCASS_FRAC). rel.
TIP_RETEST_FRAC = 0.10

# --- A6/A8 handle pull sizing --------------------------------------------------------
#: The handle pull's torque = HOLD + MOVE (`probe_scenes.torque_force`):
#:   HOLD = the joint's frictionloss + |gravity torque| at the start pose;
#:   MOVE = max(K_TORQUE_DEFAULT * tau_ref,  PULL_MOVE_MARGIN * need),
#:   need = 2 I theta / t^2   (theta = DRIVE_HOLD_FRAC of the travel, t = DRIVE_OPEN_S,
#:          I = the DOF's inertia; a sufficient bound for a constant torque against
#:          inertia). No damping term: damping is not on the ladder.
#: Without HOLD, a pull of K_TORQUE_DEFAULT * tau_ref alone can sit below frictionloss +
#: gravity, and A8 cannot lift a gravity-loaded lid at all. MOVE keeps that pull as its
#: floor: it stands in for the contact losses the model does not name. rel.
PULL_MOVE_MARGIN = 2.0
#: Free base (A8): the handle force is capped at this fraction of the smaller of the
#: forces that would tip (W * support margin / pull height) or slide (mu * W) the rigid
#: carcass quasi-statically, weakest direction. The pull stays gentle: it cannot yank
#: a stable carcass over by itself; a carcass that still moves did so through the leaf.
#: rel.
PULL_CARCASS_FRAC = 0.5

# --- tilt ramp: G6 critical tilt angle, I2 slip onset, wheel roll ----
#: G6 pass = critical tilt angle >= this, by support class. The mounted
#: classes have no tip question: n/a. angle.
TIP_MIN_DEG = {"floor": 10.0, "tabletop": 5.0, "loose": 5.0}
MOUNTED_SUPPORT = frozenset({"mounted", "wall", "ceiling", "builtin"})
#: quasi-static dwell per angle = max(RAMP_DWELL_MIN_S, RAMP_DWELL_TS*sqrt(h/g)),
#: h = CoM height over the support. s.
RAMP_DWELL_TS = 3.0
RAMP_DWELL_MIN_S = 0.2
RAMP_STEP_DEG = 1.0             # deg per step up to RAMP_FINE_DEG ...
RAMP_FINE_DEG = 30.0
RAMP_COARSE_DEG = 2.0           # ... then this. deg.
RAMP_MAX_DEG = 60.0
#: the ramp stops this far past max(analytic tip, friction angle). deg.
RAMP_PAST_DEG = 10.0
#: re-settle after the contact model is made scale-correct, before any tilt. s.
RAMP_REST_S = 0.5
#: dt = dt0 * size_L / SMALL_L_M below SMALL_L_M, floored at RAMP_DT_MIN. m, s.
SMALL_L_M = 0.10
RAMP_DT_MIN = 2.0e-4
#: base speed along the floor at a dwell end, over sqrt(g*size_L), that counts as
#: slipping. Soft-contact creep below the friction angle measures <= 0.006 at every
#: size from 1 cm to 1 m; a slip 1 deg past onset >= 0.02. rel.
RAMP_SLIP_SPEED_NORM = 0.015
#: lean that is a fall even between dwell-end checks (the verdict is CoM-over-edge).
RAMP_FALL_DEG = 30.0
#: I2: slip onset must sit in the engine's friction-angle band [atan(mu/sqrt 2)
#: (pyramidal cone, diagonal), atan(mu)], widened by this; the onset is the ramp
#: bracket (held, slip] (`core.readings.i2_verdict`). 5 deg = two coarse ramp steps, so a
#: single 2 deg step cannot flip the verdict. deg.
I2_SLIP_TOL_DEG = 5.0
TUNNEL_M = 0.02                 # m, lowest collider below the floor by this = tunnelled. abs.
#: N5 is size-relative with the absolute values as floors: sink > max(SINK_FAIL_MM,
#: N5_SINK_FRAC * L), tunnel > max(TUNNEL_M, N5_TUNNEL_FRAC * L). rel + abs floor.
N5_SINK_FRAC = 0.015
N5_TUNNEL_FRAC = 0.01
#: wheel roll test (a reading of the ramp): wheels free, ROLL_DEG slope for
#: ROLL_SECONDS, must travel ROLL_MIN_FRAC * size_L. deg, s, rel.
ROLL_DEG = 5.0
ROLL_SECONDS = 2.0
ROLL_MIN_FRAC = 0.10

#: M4 static-friction plausibility per material class, (lo, hi) of mu. Engineering
#: tables: wood-wood 0.25-0.5, wood-concrete 0.62, steel-steel 0.74-0.8, aluminium-
#: steel 0.61, glass-glass 0.9-1.0, rubber-concrete 0.6-1.0+.
MU_PLAUSIBLE = {
    "wood_panel": (0.2, 0.7), "solid_wood": (0.2, 0.7), "softwood": (0.2, 0.7),
    "mdf": (0.2, 0.7), "plywood": (0.2, 0.7), "cardboard": (0.3, 0.8),
    "steel": (0.15, 0.8), "stainless_steel": (0.15, 0.8), "aluminium": (0.15, 0.8),
    "metal_hardware": (0.15, 0.8), "glass": (0.2, 1.0), "acrylic": (0.3, 0.8),
    "ceramic": (0.3, 0.8), "stone": (0.4, 0.9), "plastic": (0.2, 0.8),
    "pvc": (0.2, 0.8), "rubber": (0.6, 1.6), "fabric": (0.3, 1.0), "foam": (0.5, 1.4),
}

# --- A6/A6b/A8/A8b open verdict --------------------------------------------------
OPEN_FRAC = 0.667               # fraction of the travel available that way = opened. rel.
RETURN_TOL = 0.20               # within this fraction of range of rest = returned. rel.
#: the converter's "small range" line (joint selection, the `joint_range` widening
#: repair). The probe does not fail below it: a joint between the floors below and
#: these that travels its range articulates with `small_travel` set.
DEGENERATE_HINGE_RAD = 0.26     # rad (15 deg). angle.
DEGENERATE_SLIDE_M = 0.05       # m. abs.
#: degeneracy floor, on the declared span, computed once: a hinge under 3 deg, a
#: slide under max(2 mm, 5 % of the leaf's extent along its axis) is `degenerate`.
DEGEN_HINGE_RAD = math.radians(3.0)   # angle.
DEGEN_SLIDE_M = 0.002                 # m. abs floor.
DEGEN_SLIDE_LEAF_FRAC = 0.05          # of the leaf's extent along the slide axis. rel.
#: the in-range reverse direction is tried only when at least this fraction of the
#: declared span lies that way (else it is the rest pose's own slack, not an opening).
REVERSE_MIN_SPAN_FRAC = 0.25    # rel.
PLAUSIBLE_SLIDE_FRACTION = 0.02  # of the object's longest side. rel.
PLAUSIBLE_MICRO_HINGE_RAD = 0.14  # rad (8 deg), named micro-actuator. angle.


# --- the per-joint sweep budget (refine.multijoint.sweep_object) ---------------------------
#: s of wall clock for one per-joint sweep (variant builds + drives + sequential
#: retests + release A5), per arm. Joints not reached are welded in the release model,
#: reason "not measured (budget)". Sized so 3 corpus arms x (sweep + per-asset gates)
#: + the release gate fit the 3,600 s per-object budget (`dynamic.object_budget_s`);
#: without a cap, objects with many joints run out of that budget and are lost.
#: Override: `SIMSURE_RUN_BUDGETS_PERJOINT_S` (`perjoint.sweep_budget_s`).
PERJOINT_SWEEP_BUDGET_S = 600
#: the share of it variant builds may use before drives start, so a 70-key keyboard
#: whose builds alone fill the budget still drives `j_target` and some keys. rel.
PERJOINT_BUILD_FRAC = 0.5


# --- the drive primitive (rollouts.primitives.drive) ------------------------------
#: velocity limit = travel available / DRIVE_OPEN_TIME_S: a 90 deg door opens in ~1 s,
#: the speed a person uses, and the return lands at ~0 speed (no slam). rel.
DRIVE_OPEN_TIME_S = 1.0
DRIVE_HOLD_FRAC = 0.95          # hold the leaf here (of the travel available). rel.
DRIVE_TAU_S = 0.10              # s, position error -> velocity reference time constant.
DRIVE_TAU_V_S = 0.05            # s, velocity-loop time constant (gain = M_jj / this).
DRIVE_RAMP_S = 0.25             # s, a stalled servo's integral reaches the limit in ~this.
DRIVE_REACH_FRAC = 0.02         # within this fraction of the travel = at the goal. rel.
DRIVE_OPEN_S = 2.5              # s, max open phase.
DRIVE_HOLD_S = 0.5              # s.
DRIVE_RETURN_S = 2.5            # s, max return phase.
DRIVE_SETTLE_S = 1.0            # s, drive off, then the rest test.
#: rest test, shared rule: over the last TAIL_S the base moved less than
#: REST_DISP_NORM * L and the RMS point-equivalent speed of the non-driven DOFs is
#: below REST_SPEED_NORM * sqrt(gL). The speed bar is loose on purpose: a carcass on a
#: floor chatters at ~0.02-0.05 sqrt(gL) with sub-mm amplitude, which is rest;
#: displacement is what catches drift and rocking. rel.
REST_SPEED_NORM = 0.10
REST_DISP_NORM = 0.01
#: penetration growth over the drive's first frame, any asset pair. abs (molmospaces
#: house QA, convex hulls over-approximate).
PEN_GROWTH_MM = -PENETRATION_M * 1000.0
#: A4 re-zero: after the return and the settle, every pair class back within this of its
#: first-frame depth. abs.
REZERO_MM = 2.0
#: N1: the asset's bbox diagonal may not grow past this multiple during the drive. rel.
N1_BBOX_RATIO = 10.0
#: N1: fatal codes that are not divergence: MuJoCo ran out of arena and dropped
#: constraints. The model's memory is raised instead (`convert.arena_mb`,
#: `dynamic.run_asset` retries), and a run still full at ARENA_MAX_MB is unmeasured.
MEMORY_FULL_CODES = ("physics.warning.cnstrfull", "physics.warning.contactfull")
#: arena sizing: constraint rows per collision hull (~11 measured, rounded up), the
#: floor and cap in MB, and the factor a retry multiplies by.
ARENA_ROWS_PER_HULL = 16
ARENA_MIN_MB = 64
ARENA_MAX_MB = 8192
ARENA_RETRY_FACTOR = 4
#: G7: wafers on a leaf whose opening passes are excused down to this thickness
#: (`criteria.g7_leaf_wafers_excused`): G7's own hard floor, well below real leaf
#: wafers (thinnest seen 0.24 mm). mm.
G7_LEAF_WAFER_FLOOR_MM = 0.1


# --- A5 joint isolation (perjoint.isolation) ---------------------------------------
#: While one joint is driven (welded carcass, the others free), every other hinge/slide
#: must move less than this, net of its own drift: the A3 self-open bar, so "a neighbour
#: opened" means the same thing with and without a driver. On a multi-joint panel, net
#: coupled excursions from contact jostle stayed <= 2.2 mm on slides and <= 2 deg on
#: hinges, so the bar sits >= 2x above that ceiling. angle | abs.
A5_HINGE_RAD = AUTO_OPEN_HINGE_RAD
A5_SLIDE_M = AUTO_OPEN_SLIDE_M


#: A5 passes while every counted bystander's net excursion is at most this many times
#: its tolerance. Sibling contact drags measure 1.6-2.6x; real drags of whole drawers
#: start near 4.8x (median 50x). 3 sits in that gap: 15 deg / 15 mm. ratio.
A5_RATIO_MAX = 3.0


def a5_tol(jtype: str) -> float:
    """A5 tolerance for one non-driven joint."""
    return A5_HINGE_RAD if jtype == "hinge" else A5_SLIDE_M


# --- scale-free helpers -----------------------------------------------------------
def size_L(bbox_min, bbox_max) -> float:
    """Object size L = the bounding-box diagonal, m."""
    return float(np.linalg.norm(np.asarray(bbox_max, float) - np.asarray(bbox_min, float)))


def time_scale(L: float, g: float = GRAVITY) -> float:
    """The object's own time scale sqrt(L/g), s."""
    return math.sqrt(max(float(L), 0.0) / g)


def solref_tc(L: float, dt: float, g: float = GRAVITY) -> float:
    """Contact solref time constant that resolves both the step and the object:
    max(2·dt, 0.1·sqrt(L/g)), s."""
    return max(2.0 * float(dt), 0.1 * time_scale(L, g))


def ballistic_m(t: float, v0: float = 0.0, g: float = GRAVITY) -> float:
    """Distance a body starting at speed ``v0`` covers in ``t`` s under gravity alone."""
    return abs(float(v0)) * t + 0.5 * g * t * t


def a8_skate_m(L: float) -> float:
    """A8 skate threshold for an object of size ``L``, m."""
    return A8_SKATE_FRAC * max(float(L), 0.0)


def ramp_dt(L: float, dt0: float) -> float:
    """Ramp timestep: the model's own from SMALL_L_M up, scaled with size below it."""
    if L <= 0 or L >= SMALL_L_M:
        return float(dt0)
    return max(RAMP_DT_MIN, float(dt0) * float(L) / SMALL_L_M)


def ramp_dwell_s(h: float, g: float = GRAVITY) -> float:
    """Quasi-static dwell per ramp angle for CoM height ``h``: >= 3·sqrt(h/g), s."""
    return max(RAMP_DWELL_MIN_S, RAMP_DWELL_TS * math.sqrt(max(float(h), 0.0) / g))


def ramp_angles(max_deg: float) -> list[float]:
    """RAMP_STEP_DEG steps to RAMP_FINE_DEG, then RAMP_COARSE_DEG, up to ``max_deg``."""
    out, a = [], 0.0
    while a < max_deg - 1e-9:
        a = min(a + (RAMP_STEP_DEG if a < RAMP_FINE_DEG - 1e-9 else RAMP_COARSE_DEG),
                max_deg)
        out.append(round(a, 6))
    return out


def support_class(info: dict | None) -> str:
    """G6 support class = the scene's support class, :func:`simsure.core.profiles.test_support`
    (one rule: ``support`` when answered, else from grounding, else floor)."""
    from simsure.core import profiles
    return profiles.test_support(info)


def n5_sink_mm(L: float) -> float:
    """N5 sink threshold for an object of size ``L``, mm."""
    return max(SINK_FAIL_MM, N5_SINK_FRAC * max(float(L), 0.0) * 1000.0)


def n5_tunnel_m(L: float) -> float:
    """N5 tunnel threshold for an object of size ``L``, m."""
    return max(TUNNEL_M, N5_TUNNEL_FRAC * max(float(L), 0.0))


# --- M5_plausible: size and mass a real object could have (every profile) ---
# Bounds chosen on the exported corpus (all tiers).
#: Every box side is floored at this share of the box's longest side before a volume is
#: taken, so a sheet or a flat panel does not read as near-infinite density. rel.
M3P_EXTENT_FLOOR_FRAC = 0.01
#: Bulk density = total mass / VISUAL box volume, kg/m^3 (scale-free for a unit error
#: that keeps density). Floor: below air, where objects are mostly wrong (a 1.4 m
#: plant at 0.05 kg). Real 1-2.5 kg/m^3 objects exist (curtains, clothes, pendant
#: lamps), so not higher. abs.
M3P_BULK_RHO_MIN_KG_M3 = 1.0
#: Ceiling, by the box's equivalent cube side (volume^(1/3), sides floored as above):
#: small objects reach steel/brass bulk (padlocks, hex dumbbells: 4,000-9,000) but not
#: above it except gold; a chunky object a metre across is never water-dense in its
#: box (objects over it are wrong: 2.5 t doors, a 1.1 t bar stool). Log-log
#: interpolated between the two sizes. The cube side, not the longest side, so a thin
#: dense panel (5 mm steel plate, glass window) keeps the small-object ceiling. abs.
M3P_RHO_MAX_SMALL_KG_M3 = 10000.0
M3P_RHO_MAX_LARGE_KG_M3 = 1000.0
M3P_RHO_SMALL_L_M = 0.2
M3P_RHO_LARGE_L_M = 1.0
#: One body's mass / its own box may reach this multiple of `m3p_rho_max` at that box's
#: cube side: 20,000 kg/m^3 for small parts (= M2's solid-densest-material ceiling, so
#: nothing new there) down to 2,000 from a 1 m cube. At 1x the curve, plausible small
#: dense parts fail (brass faucet handles, hinges); at 2x, what fails is mostly
#: multi-tonne car doors and tank parts. rel.
M3P_BODY_CEILING_FACTOR = 2.0
#: Built size vs the VLM prior, one-sided: fail when the built (visual) height and
#: longest side are both more than this factor larger than the prior's. Built-larger
#: cases are wrong builds (a 2 m toothbrush, a 4 m knife); built-smaller cases are mostly
#: scale models and figurines the prior priced as the real thing (a 30 cm figurine vs a
#: 1.8 m person), so that side is off (inf). dimensionless.
M3P_SIZE_FOLD_BIG = 4.0
M3P_SIZE_FOLD_SMALL = float("inf")
#: Collider box longest side / visual box longest side. The thicken repair inflates
#: degenerate hulls; a mm object can end with cm colliders and pass M1 on them. Released
#: models sit at 1.00-1.05 (p99.9 1.10). rel.
M3P_COLLIDER_OVER_VISUAL = 1.5


def m3p_rho_max(cube_side_m: float) -> float:
    """M5_plausible's bulk-density ceiling, kg/m^3, for a box of this equivalent cube
    side (volume^(1/3))."""
    lo, hi = M3P_RHO_SMALL_L_M, M3P_RHO_LARGE_L_M
    if cube_side_m <= lo:
        return M3P_RHO_MAX_SMALL_KG_M3
    if cube_side_m >= hi:
        return M3P_RHO_MAX_LARGE_KG_M3
    t = math.log(cube_side_m / lo) / math.log(hi / lo)
    return math.exp(math.log(M3P_RHO_MAX_SMALL_KG_M3) * (1 - t)
                    + math.log(M3P_RHO_MAX_LARGE_KG_M3) * t)


#: Swept-drive verdict strings (A6b; A8b adds ``carcass_moved``), in precedence order.
#: Owned by `rollouts` (re-exported there); here so mujoco-free readers share them.
A6B_OPENS = "opens"
A6B_OPENED_UNCLEAN = "opened_unclean"
A6B_NEEDS_MORE_THAN_K_MAX = "needs_more_than_k_max"
A6B_DIVERGED = "diverged"
A6B_DEGENERATE = "degenerate"
A6B_NA = "n/a"


#: declared-vs-mesh aspect disagreement above which the load is caveated, i.e. above
#: which the shape we simulate is materially a choice of ours rather than the source's.
#:
#: The threshold is a reporting convention, not a finding, and the caveated fraction is
#: a smooth function of it. So `summarise` emits the whole curve (`caveat_sensitivity`)
#: alongside it.
CAVEAT_ASPECT_ERR = 0.10
