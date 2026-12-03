"""One line per gate code, in code (:func:`describe`). There is one copy; every gated code
in the profile table needs an entry here.

``docs/TESTS.md`` has the full definitions; this is the caption.
"""
from __future__ import annotations

from dataclasses import dataclass

#: Where a gate is decided.
#:
#: ``static``  — read off the compiled model, no rollout
#:               (`simsure.verify.mujoco.static`).
#: ``dynamic`` — needs physics stepped forward (the probes, settle).
#: Checks with no test are not listed.
TIERS = ("static", "dynamic")


@dataclass(frozen=True)
class Gate:
    code: str
    title: str
    #: what has to be true for a pass, in one sentence, in the reader's terms
    passes_when: str
    tier: str
    #: False = measured and recorded, never counted toward a verdict
    gating: bool = True
    #: the threshold or convention a reader needs to reproduce the number
    note: str = ""


def _g(*a, **k) -> Gate:
    return Gate(*a, **k)


#: code -> one-line definition. Ordered G, M, A, I, N, S, P within each family.
GATES: dict[str, Gate] = {g.code: g for g in (
    # --- G: geometry & contact -----------------------------------------------------
    _g("G1", "floor settle",
       "the asset comes to rest on a floor instead of toppling, sliding or sinking",
       "dynamic",
       note="settled with every hinge/slide pinned at its authored value: the body's "
            "rest, not its leaves; joint drift under gravity is A3 (joints free). A "
            "loose (unposed) object is settled in its test pose: its most stable "
            "resting face, whatever the authored pose (D25, user 10-16) "
            "(`floor_scene.scene_rotation`). Its other stable poses (trimesh, p >= 5 %, "
            "top 4) are settled and recorded as `G1.rest_set`, a diagnostic. This "
            "absorbed G8 (v6 D13), whose verdict was the same settle"),
    _g("G2", "no interpenetration",
       "nothing starts overlapping the floor or another part beyond tolerance",
       "dynamic", note="−0.015 m asset-only in our verifier"),
    _g("G3", "collider split",
       "collision geometry exists and is separate from the visual meshes",
       "static",
       note="PhysXVerse ships no `<collision>` element at all, so this fails on "
            "every object in the corpus and is the whole static story"),
    _g("G4", "collider fidelity",
       "the decomposition keeps function-critical shape — cavities open, handles not "
       "swallowed, drawers clearing their opening",
       "static", note="partial: cavity check (fails when > 50 % of the joint-exposed "
                      "cavity is inside a collider) + handle filter; no clearance test. "
                      "v6 D20: the leaf's own hollow (enclosed free space that moves "
                      "with the leaf, still enclosed at the open pose: a lid shell, a "
                      "screen housing) is not a cavity (`leaf_own_L`); a cavity under "
                      "`thresholds.G4_MIN_CAVITY_VOX` voxels cannot fail; an S0 build "
                      "with no `_vis` geoms reads its collider meshes as the visuals "
                      "(G4 errored on every S0 record before)"),
    _g("G5", "collider budget",
       "each hull is within the engine's ≤255-triangle cook limit",
       "static", gating=False),
    _g("G6", "critical tilt angle",
       "the object can be tilted at least its support class's angle (floor 10 deg, "
       "tabletop and loose 5 deg; mounted n/a) before its CoM crosses the support "
       "edge, joints pinned",
       "dynamic",
       note="v6: the support-polygon angle (size-relative footprint), confirmed by a "
            "scale-correct gravity ramp (`ramp_agrees`), measured with every joint "
            "pinned. A wheeled object is held to the floor class with its wheels "
            "locked (parked). A loose object is read in its most stable pose (D25). "
            "The 0.2 g shove it replaced was scale-biased and is "
            "retired. G6b (the pinned-joint tip ramp, an alias of this reading since "
            "v6 C5) was dropped in v6 D13; old records carrying it still load"),
    _g("G7", "mesh hygiene",
       "the COLLISION meshes carry no orphaned vertices, wafer-thin hulls or "
       "duplicated shells",
       "static",
       note="a hull is a wafer below 0.1 mm at any scale, or below min(0.5 mm (v8; was 1 mm), 0.2 % of "
            "the object's diagonal) — the thinnest hull CoACD emits is ~constant in "
            "absolute terms across every object size, so a bare 1 mm floor measured "
            "'small object' rather than 'sliver'. Degenerate faces (< 1e-12 m²) are "
            "RECORDED, not gated: MuJoCo resolves a mesh geom through its hull's "
            "support function over the vertex cloud, so a zero-area triangle cannot "
            "change a contact; only a vertex reachable *solely* through one is lost "
            "geometry, and that gates"),
    # --- M: scale, mass, inertia ---------------------------------------------------
    _g("M1", "metric scale",
       "the object is of manipulable size in real units",
       "static",
       note="largest collision-AABB dimension inside [0.02, 6] m, or 0.005-100 m (v8) when the size "
            "prior's height agrees within 2x. It checks UNITS, "
            "not whether this particular object should be 2 m rather than 0.2 m"),
    _g("M2", "possible mass",
       "every body's mass is physically possible for a body its size, and visual-only "
       "geometry weighs nothing",
       "static",
       note="ONE-SIDED: a body cannot outweigh a solid block of the densest material "
            "filling its OWN box — the body frame's, not the world's, so the answer "
            "does not depend on how the body happens to be posed (pose alone can "
            "raise a real body's ceiling a median 5.9x, worst 53x). No lower bound — "
            "a minimum-wall-shell floor was tried and fired on 0 of 682 real bodies "
            "(median headroom 243x), and because a shell floor grows as L² against a "
            "solid ceiling's L³ it made the window's width grow linearly with object "
            "size. RARE: 14 of 8,650 objects on the S0 arm and 8 of 8,691 on S14, and "
            "20 of those 22 were the gate's own rounding (see "
            "`results/physxverse/m2_box_v4/REPORT.md`) — one asset survives"),
    _g("M5", "plausible size and mass",
       "the object's size and mass are ones a real object of its kind could have",
       "static",
       note="bulk density (mass / VISUAL box) inside a band whose ceiling falls with "
            "size (10 t/m3 to a 0.2 m cube, 1 t/m3 from 1 m); no body denser than 2x "
            "that ceiling in its own box; collider box <= 1.5x the visual's; built "
            "height AND longest side not both > 4x the VLM prior (built-larger only: "
            "figurines priced as the real thing pass). Bars from all 94,377 v6 "
            "exports: v6_audit/plausibility/REPORT.md"),
    _g("M3", "valid inertia",
       "the inertia tensor is positive-definite and satisfies the triangle inequality",
       "static", gating=False),
    _g("M4", "material consistency",
       "every part's material is known, its friction matches the class it claims, and "
       "that friction is plausible for the material (thresholds.MU_PLAUSIBLE)",
       "static", gating=False),
    # --- A: articulation -----------------------------------------------------------
    _g("A1", "URDF-able tree",
       "one root, joint types a URDF can express, loop closures declared",
       "static"),
    _g("A1b", "correct hierarchy",
       "the carcass is the root and the parent/child tree agrees with `convert_info`",
       "static", gating=False,
       note="diagnostic in every profile (v6 F8): a moving part bigger than its "
            "carcass is legitimate on stands, laptops and faucets"),
    _g("A2", "joint axis and range",
       "the declared axis, sign and limits match the geometry they move",
       "static", note="partial: rest-pose audit and a degenerate-range verdict, plus "
                      "v6 agreement with a GT joint where one exists "
                      "(`verifier.joint_correctness`: type, signed axis < 15 deg, pivot "
                      "at the part < 10 % diag, range +-20 deg); GT = the source's "
                      "declared joint, so it measures build fidelity, not whether the "
                      "declaration is right"),
    _g("A3", "no auto-actuation",
       "joints do NOT drift open under gravity alone",
       "dynamic",
       note="a defect on EVERY object since 2026-08-31, a turning wheel included. The "
            "class exemption (furniture-like plus architectural) was retired because it "
            "was wrong in both directions — wheelchairs scored defects for their wheels, "
            "a building whose domain resolved to None — and because the distinction it "
            "reached for, WHICH joint moved, is not recoverable from these records: "
            "worst_drift_joint is the generic j_target on every asset. auto_opens is "
            "unchanged, so stored records rescore with no re-run. Since D18 (2026-10-15) "
            "A3 also fails on CREEP: the slope of q over the settle's last "
            "A3_CREEP_FIT_S, extrapolated to A3_CREEP_HORIZON_S and clipped to the "
            "range, over the drift bar = auto_opens_creep (soft frictionloss creeps "
            "past the 10 s window). Records without the key score as before"),
    _g("A4", "reachable range",
       "the joint sweeps its declared range without jamming into its own carcass",
       "dynamic"),
    _g("A5", "joint isolation",
       "driving one joint does not move the others",
       "dynamic",
       note="read on the per-joint sweep (v6 D14): each joint that opens alone is "
            "driven once more on the shipped multi-joint model, carcass welded, every "
            "other hinge/slide FREE; each other joint's peak excursion, minus its own "
            "drift in one undriven settle of the same length, must stay under "
            "thresholds.a5_tol. Spinners/wheels are recorded, not counted. Joints NESTED "
            "under the driven one (`rollouts.chain_children`: they ride on it, e.g. a "
            "lamp boom's second link) are recorded as `chain_children`, not counted "
            "(v6 D20, user): A5 asks about collision coupling between separate parts. "
            "Both runs start from the pinned settle (D17). A joint "
            "that drifts by itself (A3's question) counts on its net excursion. n/a "
            "with fewer than two non-spinner joints"),
    _g("A6", "actuation, base welded",
       "a force at the handle opens the joint with the carcass bolted to the world, "
       "under a gentle pull: what holds the leaf plus a sub-weight margin to move it",
       "dynamic", gating=False,
       note="Diagnostic since v6 D13 (A6b gates). PULL SIZED ON THE LEFTOVER TORQUE "
            "(D17, user 10-15): torque = the joint's frictionloss + |gravity torque| at "
            "the start pose + max(0.68 tau_ref, 2x the inertia need to cross 95 % of "
            "the travel in 2.5 s). Before, the whole pull was 0.68 tau_ref, below "
            "frictionloss + gravity on 29/55 D15 objects, so a gravity-loaded lid could "
            "never lift. The drive starts at the authored q: joints pinned through the "
            "settle, then released. A6b's k-sweep is read beside it. "
            "**An A6/A8 gap is still not a clean measurement, but not "
            "for the reason this note used to give.** The pre-v4 claim -- 'NOT "
            "force-matched to A8: a median 40 N against A8's 20 N' -- does not "
            "reproduce on any v4 run: on `e3_v4` and on every `s_dyn_v4` arm the two "
            "pulls agree within 2 % on 96.3-96.7 % of objects, including 93-97 % of "
            "the ones whose VERDICTS disagree (median 1.0 N against 0.9 N). What "
            "actually separates them is the collision model: the free-base scene had "
            "no carcass<->leaf contact at all. **THE NUMBERS THAT USED TO FOLLOW HERE "
            "WERE MEASURED WITH THAT BLIND SPOT AND ARE WITHDRAWN** -- '605 objects "
            "fail A6 and PASS A8 against 75, reversing to 770 / 214' predates "
            "`filterparent=\"disable\"` (2026-09-01), the fix A8's and A8b's own notes "
            "already carry a caveat for and this one did not. The direction of the gap "
            "is not established under the fixed collision model; re-measure it on a v5 "
            "run before quoting one. See A8"),
    _g("A6b", "actuation at the joint DOF",
       "a torque applied directly at the joint's DOF opens it, with the carcass "
       "welded and the handle out of the load path",
       "dynamic",
       note="ONE 'opens' gate with A8b (v6 D20, user): where a profile gates both, "
            "acceptance reads their UNION, recorded as `A6b|A8b` in failed_gates, so a "
            "leaf that opens only with the body welded passes; Mounted gates A6b alone. "
            "Starts at the authored q (joints pinned through the settle, D17), so tau_ref's "
            "gravity term is read there. "
            "The UPPER BOUND on A6, not a replacement: it cannot see a swallowed "
            "handle, a handle with no lever, or a knob too small for a finger. "
            "Swept in units of the leaf's own gravitational holding torque "
            "tau_ref = max(|qfrc_bias|, m_leaf*g*r_cg), so the reading is a scale-free "
            "margin; \"needs more than k_max\" is a verdict distinct from \"diverged\""),
    _g("A7", "no orphan mass or geometry",
       "no jointed part floats away from its parent, and no rigid composite carries "
       "mass that no contact can reach",
       "static",
       note="the unit is the WELD COMPOSITE, not the body: bodies joined by no joint "
            "are one rigid part with one inertia and one contact set, so mass welded "
            "to a collidered sibling is reachable and is recorded without gating. Per "
            "body this fired on 100 % of articulated objects under `direct` (our "
            "pivot/`_m` split, not their data) and the detachment half could never "
            "fire at all. The gap is >max(0.05 m, 5 % of the composite diagonal); "
            "disconnected geometry inside one composite is recorded but does not gate"),
    _g("A8", "actuation, base free",
       "the same pull opens the joint with the carcass merely standing on the floor",
       "dynamic", gating=False,
       note="Diagnostic since v6 D13: one reference force is a coin flip near the "
            "threshold; A8b (swept DOF drive) gates. Denominator is the ARTICULATED "
            "objects. The pull is A6's (sized on the leftover torque, D17), capped at "
            "half the force that would tip or slide the rigid carcass (`carcass_cap_N`, "
            "`pull_capped`); the old fair-force retest runs only for an uncapped pull "
            "(explicit or legacy force). The carcass lands with every joint pinned at "
            "its authored q, then the joints are released and pulled: every arm starts "
            "from one pose (D17; before, an undamped lid fell open during the free "
            "settle on 7/55 D15 objects). Runs FIRST: A6/A6b are now the "
            "fallback asked only when the free-base pair fails. **WAS BLIND TO "
            "LEAF/CARCASS JAMMING; FIXED 2026-09-01.** The carcass's freejoint made "
            "MuJoCo filter out every carcass<->leaf contact (parent-child filter, "
            "skipped only when a weld is the world), so A8 -- and G1/G6/G6b/I2/A8b with "
            "it -- scored a leaf jammed in a filled cavity as free. "
            "`physxverse.convert` now emits `<option><flag filterparent=\"disable\"/>`; "
            "assets from any other converter still have the blind spot. Measured cost "
            "of the old behaviour on 390 objects: as-shipped A8 27.2 % with the filter "
            "against 4.4 % without. **Every stored run up to and including `s_dyn_v4` "
            "was measured WITH it.** See `floor_scene.build_floor_scene` and "
            "`results/physxverse/s_dyn_v4/INVESTIGATION.md` §1"),
    _g("A8b", "actuation at the joint DOF, base free",
       "a torque at the joint's own DOF opens it with the carcass merely standing on "
       "the floor",
       "dynamic",
       note="Gated as the union `A6b|A8b` (v6 D20; see A6b). "
            "Starts from A8's pinned landing at the authored q (D17), so a leaf that "
            "would fall under gravity is driven from where it was authored, on every arm. "
            "For a loose (unposed) object, tested lying in its stable pose, a carcass "
            "tip is recorded (`tip_excused`) and does not fail; a skate still does "
            "(v6 C12). "
            "A6b is to A6 what this is to A8, and it is the cell that avoids BOTH "
            "known harness artifacts: the welded probes fail on PENETRATION (A6 51.1 %, "
            "A6b 56.9 %) because the leaf is driven into a body that cannot move, and "
            "A8's handle pull shoves the carcass (87 % of its failures are `settle`). "
            "Free base plus a DOF drive is 1.6 % penetration and no pull to shove with. "
            "`carcass_moved` is its own verdict and means nothing about the mechanism "
            "on an asset that fails G1. **Those four percentages predate the "
            "`filterparent` fix** (see A8): the free-base side of each was measured with "
            "carcass<->leaf contact deleted, which is exactly what a penetration rate "
            "is about, so the 1.6 % in particular needs re-measuring before it is "
            "quoted against the welded 51.1 %"),
    # --- I: interaction ------------------------------------------------------------
    _g("I2", "friction realism",
       "on the G6 ramp the asset starts to slip inside its contact's friction-angle "
       "band (atan(mu/sqrt2)..atan(mu) +-3 deg for a pyramidal cone): it neither "
       "skates early nor sticks past it",
       "dynamic", note="v6: replaces SimReady's 'must slide at 45 deg' (only mu >= 1 "
                       "stuck, so it tested the friction table, now M4's mu "
                       "plausibility) and drops 'exploded on the slope' (N5 carries "
                       "fatals). Slip = sliding speed at a dwell end, so contact creep "
                       "is not read as a slip. n/a when the ramp never starts "
                       "(CoM outside its support or no polygon: G6 fails it; D25)"),
    _g("I4", "graspable as intended",
       "for every interaction intent the profiler names, a floating 2F-85 (gravity on) "
       "picks the part up and holds it through a shake, or pulls the handle's joint "
       "open >= 50 %",
       "dynamic", gating=False,
       note="diagnostic; not in this release (no code here runs it). n/a (never fail) with no intents, out of envelope "
            "(part > 80 mm across, m g / 2 mu > 44 N), no collision-free grasp, or a "
            "failed positive control (one hull, class-median mass, mu 0.8). Collision-free "
            "= outside the gripper's real colliders swept over approach + closing; a part "
            "lying flat gets a fingertip pinch (pad tips to 1 mm above the floor, D16), so "
            "it is pass or fail, not n/a. Pass on any "
            "of up to 8 antipodal grasps; a fail names collider / mass / friction by "
            "swapping one back at a time"),
    # --- N: numerical health -------------------------------------------------------
    _g("N1", "no divergence",
       "no rollout of the object hits a fatal: non-finite state, a physics warning, "
       "|qacc| past the explode limit, or a dropped body thrown on the first step",
       "dynamic",
       note="v6 D13: a reading of the online fatal monitor (`rollouts.Monitor`) "
            "across every rollout the object ran (settle, ramp, A3, drives, sweeps), "
            "`dynamic.n1_reading`. It also covers what I3 asked (solver stable under "
            "robot contact): I3 was removed as a separate gate, since I4's grasp "
            "rollouts carry the same monitor"),
    _g("N2", "energy sanity",
       "the rollout does not gain energy from nothing",
       "dynamic", gating=False),
    _g("N5", "contact sanity",
       "the collision mesh does not tunnel through a surface it is pressed against, "
       "or sink into one",
       "dynamic", gating=False,
       note="asked of every profile including `mounted`: floor sink after the "
            "settle, deepest floor penetration and lowest collider over the G6 tilt "
            "ramp (scale-correct dt and solref), and any fatal in either (v6; before, "
            "I2's 45 deg slope at the asset's own contact parameters). Diagnostic, "
            "never gating. See results/physxverse/na_audit_v5/REPORT.md"),
    _g("N6", "mount weld load",
       "the weld holding a mounted object carries at most 4 m·g over its A3 settle",
       "dynamic", gating=False,
       note="v6 C4, mounted only: peak |force| of the base-to-world weld (a force "
            "sensor in the mount scene) / (m·g). Static load reads 1.0; a leaf "
            "swinging free can add at most ~3 m_leaf·g (rigid pendulum), so more than "
            "4 needs an impulsive contact"),
    # --- S / P ---------------------------------------------------------------------
    _g("S1", "opens outward",
       "the leaf opens away from the carcass, not into it",
       "static", note="kinematic inward sweep on the no-exclude model (v6 C7), no "
                      "rollout"),
)}


def describe(code: str) -> Gate | None:
    """One gate, or None for a code with no entry (never raise inside a report)."""
    return GATES.get(code)
