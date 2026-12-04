# Tests

Every behavior test the SimSure Verifier runs. Each test has a code (`G1`, `A6b`, ...).
The paper numbers the tests differently (C1-C7, M1-M2, J1-J9, N1, D1-D7), and
[Paper test IDs](#paper-test-ids) maps them. Each asset's **profile** decides which tests
count toward its verdict ([PROFILES](PROFILES.md)). Most thresholds live in
`simsure/core/thresholds.py`. The others: mesh, scale and attachment limits (G7, M1, M2's
`VISUAL_LEAK_FRAC`, M3, A7) in `simsure/core/static_pure.py`, A7's detach tolerance
(`max(DETACH_TOL_M, 0.05 * diag)`) in `simsure/verify/mujoco/static/tree.py` and
`simsure/verify/newton/static_usd.py`, N6's `WELD_LOAD_K` in `simsure/sim/mount.py`, the
A6b/A8b torque levels `K_SWEEP` in `simsure/sim/rollouts/protocol.py`, `NOISY_GATES` in
`simsure/core/criteria.py`, and the interior classes' `TH` in
`simsure/verify/mujoco/interior.py`. The one-line descriptions
are in `simsure/core/gate_docs.py`.
In the code and the records, tests are called gates (for example `gate_statuses`).

- [How a verdict is made](#how-a-verdict-is-made)
- [Which tests count, per profile](#which-tests-count-per-profile)
- [Contact and rest: G1-G7, I2](#contact-and-rest)
- [Scale and mass: M1-M5](#scale-and-mass)
- [Articulation: A1-A8b, S1](#articulation)
- [Numerical health: N1-N6](#numerical-health)
- [Interaction: I4 (not in this code yet)](#interaction)
- [Paper test IDs](#paper-test-ids)

## How a verdict is made

The **carcass** is an asset's fixed body (a cabinet's frame); a **leaf** is a part that
moves on a joint (a door, a drawer, a lid).

- **Static** tests read the compiled model. No physics is stepped.
- **Dynamic** tests step physics in the scene the profile implies: on a floor, lying in
  its most stable pose, or welded at its mount. MuJoCo runs at its default 2 ms
  timestep, with no per-asset solver tuning.
- Each test ends in one status: `pass`, `fail`, `excused` (`n/a`: the profile or the
  asset excuses it) or `unmeasured` (no answer: missing, errored, or still
  `needs-rollout`).
- An asset is **verified** when every required test of its profile passes. `n/a` is never
  a pass and never a failure. `unmeasured` fails, with reason `not_measured`.
- **Diagnostic** tests are measured and recorded, never counted.
- A multi-joint asset is judged on its **release model**: joints that fail are welded at
  rest and the tests run again on that model ([REFINEMENTS](REFINEMENTS.md#release-model)).
- Each failing test maps to a reason. The first reason in this order is the headline
  `failure`: `no_record`, `does_not_load`, `no_colliders`, `mesh_hygiene`, `bad_scale`,
  `impossible_mass`, `implausible_size_mass`, `bad_tree`, `interpenetrates`,
  `collider_fidelity`, `orphan_part`, `diverges`, `does_not_settle`, `unstable`,
  `friction`, `opens_by_itself`, `opens_inward`, `will_not_open`, `not_measured`.
- Tiers: no reason = `verified`; `does_not_load` or `no_colliders` = `failed`; anything
  else = `partial`. A verified asset is released as `verified_articulated`,
  `verified_rigid`, or `verified_rigid_fallback` (every joint failed and was welded).
  **A rigid fallback is not counted as verified.** An asset whose last joint the final steps
  welded (interior test or VLM flag) counts as `verified_rigid` (final step 6,
  [REFINEMENTS](REFINEMENTS.md#6-welded-to-rigid-d2)).

Code: `simsure.core.criteria` (`judge_object`, `judge`, `gate_statuses`, `ship_tier_of`).
CLI: `simsure judge <record.json | refine out dir>`.

## Which tests count, per profile

● required · ◐ required, but no decider yet (`undecided`, never fails) · ○ measured and
recorded, not required · – not run (`n/a`)

| Test | Rigid-Standing | Rigid-Unposed | Rigid-Mounted | Art.-Standing | Art.-Unposed | Art.-Mounted |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| G2, G3, G4, G7, M1, M2, M5, N1 | ● | ● | ● | ● | ● | ● |
| G1, I2 | ● | ● | – | ● | ● | – |
| G6 | ● | ○ | – | ● | ○ | – |
| A1, A5, A7 | – | – | – | ● | ● | ● |
| A2, A4 | – | – | – | ◐ | ◐ | ◐ |
| A3, S1 | – | – | – | ● | ○ | ● |
| A6b \| A8b (one test) | – | – | – | ● (union) | ● (union) | ● (A6b only) |
| A6 (diagnostic) | – | – | – | ○ | ○ | ○ |
| A8 (diagnostic) | – | – | – | ○ | – | – |
| A1b (diagnostic) | – | – | – | ○ | ○ | ○ |
| G5, I4, M3, M4, N2, N5 (diagnostic) | ○ | ○ | ○ | ○ | ○ | ○ |
| N6 (diagnostic) | – | – | ○ | – | – | ○ |

Notes:
- On **unposed** assets G6, A3 and S1 are measured but do not count toward the verdict.
  A loose object has no designed upright and no fixed "into the body" side.
- **A2 and A4 have no decider yet.** The profiles list them for articulated assets, but
  no record carries a verdict for them yet. They are recorded as `undecided` and never
  fail an asset. A4's sweep penetration is recorded (`G2_A4_sweep`) but not read.
- G4 needs a cavity that a joint exposes. On an asset without one it is `n/a`.

## Contact and rest

### G1: floor settle
- **Checks:** the asset comes to rest on the floor: it does not topple, slide, sink or
  explode. Every hinge and slide is pinned at its authored value; joint drift is A3's job.
- **Profiles:** standing and unposed (required). Mounted: `n/a`.
- **Scene:** standing assets as authored; unposed assets in their most stable resting
  face. The other
  stable poses are recorded as `G1.rest_set` (diagnostic).
- **Pass:** no fatal, end lean < `TILT_FAIL_DEG` (10°), end slide < `SLIDE_FAIL_M`
  (0.10 m), floor penetration < `SINK_FAIL_MM` (30 mm). Rocking in place is recorded
  (`settle_converged`), not counted.
- **Reading:** record `G1_floor_settle.rests`, from `g1_reading` on the floor battery's
  settle segment.

### G2: no interpenetration at rest (static)
- **Checks:** no two rigid groups overlap at rest. Contact excludes are stripped, and only
  pairs with live contact bits count.
- **Profiles:** all.
- **Pass:** deepest overlap between two weld groups at q = rest ≤ max(`G2_REST_MIN_MM`
  = 5 mm, `G2_REST_FRAC` = 2.5 % × L), L = bounding-box diagonal.
- **Reading:** static finding `G2_rest_overlap` (`live_contacts`, `rest_overlap`).
- Penetration *growth* during a drive is read by the opening tests, not here.

### G3: collider split
- **Checks:** collision geometry exists and is separate from the visual meshes. A
  group-2 visual *mesh* that collides is the defect; a group-2 primitive (a synthesized
  handle bar) is allowed.
- **Profiles:** all.
- **Pass:** at least one collision geom, and no colliding visual mesh.
- **Reading:** static finding `G3_collider_split`. Reason on fail: `no_colliders`
  (tier `failed`).
- **On `simsure verify` of an MJCF**, the model is first put in the verifier's layout
  (`verify/mujoco/canon.py`): a geom with contact bits becomes a collider (group 3), any
  other a visual (group 2). A visual mesh that collides therefore counts as a collider,
  and G3 fails only when no geom collides. The visual-mesh check applies to models the
  refiner builds, and to an MJCF that sets a non-default `inertiagrouprange` (its groups
  are kept as written). Example: `examples/bedside_cabinet_raw` collides with its visual
  meshes and passes G3.

### G4: collider fidelity
- **Checks:** the colliders keep function-critical shape: a cavity that a joint exposes
  is not filled, and handles are not swallowed by the body's hull.
- **Profiles:** all (`n/a` with no joint-exposed cavity).
- **Pass:** at most 50 % of the joint-exposed cavity lies inside a collider. Voxel pitch
  = object diagonal / 128. A cavity under `G4_MIN_CAVITY_VOX` (64 voxels) cannot fail.
  The leaf's own hollow (space that moves with the leaf, such as a lid shell) is not a
  cavity. A collider counts as the convex hull of its mesh vertices; a primitive
  collider (box, sphere, capsule, cylinder, ellipsoid) as that of its surface points.
- **Reading:** static finding `G4_cavity`. There is no clearance test; clearance is
  repaired by the carve (S3), not tested.

### G5: collider budget (diagnostic)
- **Checks:** each hull has at most 255 triangles (the PhysX cooking limit).
- **Reading:** static finding `G5_collider_budget`.

### G6: critical tilt angle
- **Checks:** the asset can be tilted far enough before its centre of mass crosses the
  support edge, with every joint pinned.
- **Profiles:** standing (required); unposed (measured, not required); mounted `n/a`.
- **Pass:** critical tilt ≥ `TIP_MIN_DEG`: 10° for `floor`, 5° for `tabletop` and
  `loose`. The angle comes from the support polygon (contact points within
  `SUPPORT_TOL_FRAC` = 0.5 % × L of the floor) and is confirmed on a scale-correct
  gravity ramp (`ramp_agrees`). Wheeled assets are tested with wheels locked.
- **Reading:** record `G6_stability.passed`, from the floor battery's tilt ramp.

### G7: mesh hygiene
- **Checks:** the collision meshes have no wafer-thin hulls, no duplicate shells and no
  orphaned vertices.
- **Profiles:** all.
- **Pass:**
  - no hull thinner than `WAFER_HARD_FLOOR_M` (0.1 mm), and no hull thinner than both
    `G7_WAFER_CEIL_M` (0.5 mm) and `WAFER_REL_FRAC` (0.2 %) × the object diagonal;
  - no duplicate shells; no vertex reachable only through a degenerate face
    (< 1e-12 m²). Degenerate faces alone are recorded, not counted.
- **Excuse:** a G7 fail made only of wafers on a leaf whose opening passes, none thinner
  than `G7_LEAF_WAFER_FLOOR_MM` (0.1 mm), counts as a pass.
- **Reading:** static finding `G7_hygiene` and record `g7` (`n_wafer_hulls`,
  `thinnest_hull_mm`, `wafer_joints`, ...). G7 is flagged `NOISY_GATES`: re-built hulls
  can move it.
- The thicken refinement still targets 1 mm (`MIN_HULL_THICKNESS_M`), so refined
  colliders do not get thinner.

### I2: friction realism
- **Checks:** on the G6 ramp, the asset starts to slip inside its contact's
  friction-angle band. It neither skates early nor sticks past it.
- **Profiles:** standing and unposed (required). Mounted: `n/a`.
- **Pass:** slip onset (the ramp bracket "held, slipped") lies in
  [atan(μ_min/√2), atan(μ_max)] ± `I2_SLIP_TOL_DEG` (5°), for MuJoCo's pyramidal cone.
  μ_min and μ_max are the lowest and highest friction at the floor contacts (equal for one
  material; recorded as `mu_min` and `mu_effective`). Slip =
  base speed at a dwell end > `RAMP_SLIP_SPEED_NORM` (0.015) × √(gL). `n/a` when the
  ramp never starts (G6 fails it).
- **Reading:** record `I2_slip`, judged by `i2_verdict` (`core/readings`).

## Scale and mass

### M1: metric scale
- **Checks:** units. A cm or mm export of a 1 m object reads 100-1000 m.
- **Profiles:** all.
- **Pass:** the longest side of the world collision box is in `SCALE_BAND_M`
  [0.02, 6] m. The band widens to [0.005, 100] m (`SCALE_BOTTOM_WITH_PRIOR_M`,
  `SCALE_TOP_WITH_PRIOR_M`) when a size prior confirms it: built longest side within
  `SCALE_PRIOR_H_FOLD` (2×) of the prior's longest side, or built height within 2× of a
  height-only prior. A declared box never confirms its own build.
- **Reading:** static finding `M1_scale` (`m1_finding`). It checks units, not whether
  this object should be 2 m rather than 0.2 m.

### M2: possible mass
- **Checks:** every body's mass is physically possible for its size, and visual-only
  geometry weighs nothing.
- **Profiles:** all.
- **Pass:** no body heavier than a solid block of the densest material in the table
  filling the body's own box (body frame, so pose does not matter); visual mass at most
  `VISUAL_LEAK_FRAC` (1 %). There is no lower bound.
- **Reading:** static finding `M2_mass` (`mass_bracket` in `core/materials`).

### M3: valid inertia (diagnostic)
- **Checks:** inertia is positive-definite, meets the triangle inequality, and the
  centre of mass lies within its collider box (+`COM_PAD_FRAC` 10 %).
- **Reading:** static finding `M3_inertia`.

### M4: material consistency (diagnostic)
- **Checks:** every part has a known material, and its friction is plausible for it
  (`MU_PLAUSIBLE`).
- **Reading:** static finding `M4_materials`. On USD (Newton) M4 is always `n/a`.

### M5: plausible size and mass
- **Checks:** size and mass are ones a real object of its kind could have.
- **Profiles:** all.
- **Pass:** all of:
  - bulk density (total mass / visual box volume) ≥ `M3P_BULK_RHO_MIN_KG_M3` (1 kg/m³)
    and ≤ `m3p_rho_max(cube side)`: 10,000 kg/m³ up to a 0.2 m cube, falling log-linearly
    to 1,000 kg/m³ at 1 m;
  - no body denser than `M3P_BODY_CEILING_FACTOR` (2×) that ceiling in its own box;
  - collider box longest side ≤ `M3P_COLLIDER_OVER_VISUAL` (1.5×) the visual's;
  - not both built height and longest side > `M3P_SIZE_FOLD_BIG` (4×) the VLM prior's
    (built-larger only; figurines priced as the real thing pass).
- **Reading:** static finding `M5_plausible`.

## Articulation

All articulation tests are `n/a` on rigid assets. Spinners and wheels (`rotating_part`)
are exempt from A3 and A5.

### A1: URDF-able tree
- **Checks:** one root, joint types a URDF can express, loop closures declared.
- **Pass:** all three hold. **Reading:** static finding `A1_tree`.

### A1b: correct hierarchy (diagnostic)
- **Checks:** the carcass is the root and the tree agrees with `convert_info`. A moving
  part bigger than its carcass is legal (stands, laptops, faucets).
- **Reading:** static finding `A1b_hierarchy`.

### A2: joint axis and range (no decider)
- **Checks:** the declared axis, sign and limits match the geometry they move.
- **Status:** recorded as `undecided`, never fails. Partial readings exist (rest-pose
  audit, degenerate range, agreement with a source joint: same type, signed axis < 15°,
  pivot < 10 % of the diagonal, range ± 20°), but no test verdict reads them yet.

### A3: no auto-actuation
- **Checks:** joints do not drift open under gravity alone.
- **Profiles:** articulated standing and mounted (required); unposed (measured, not
  required).
- **Scene:** a 10 s hands-off settle with the base welded (mounted: in its mount scene).
- **Pass:** drift < `AUTO_OPEN_HINGE_RAD` (0.087 rad, about 5°) for a hinge,
  < `AUTO_OPEN_SLIDE_M` (5 mm) for a slide. Also fails on creep: the slope of q over the
  last `A3_CREEP_FIT_S` (2 s), extrapolated to `A3_CREEP_HORIZON_S` (60 s) and clipped
  to the range, must stay under the same bar.
- **Reading:** record `A3_auto_actuation`, judged by `auto_open_defect`
  (`core/readings`).
- The A3 record also carries `stratum`/`domain` labels from the object taxonomy (WordNet,
  else a keyword list). They are labels only: no verdict reads them.

### A4: reachable range (no decider)
- **Checks:** the joint sweeps its range without jamming into its own carcass.
- **Status:** the sweep (`G2_A4_sweep`) is recorded; no test verdict reads it yet, so it
  is `undecided` and never fails.

### A5: joint isolation
- **Checks:** driving one joint does not move the others.
- **Profiles:** articulated (required). `n/a` with fewer than two non-spinner joints.
- **Scene:** each joint that opens alone is driven again on the multi-joint model, base
  welded, every other hinge and slide free. Both runs start from the pinned settle.
- **Pass:** each other joint's peak excursion, minus its own drift in an undriven settle,
  is ≤ `A5_RATIO_MAX` (3) × `a5_tol` (hinge 0.087 rad, slide 5 mm): about 15° / 15 mm.
  Joints nested under the driven one (`chain_children`) ride on it and are not counted.
- **Reading:** record `A5_isolation`. Failure reason: `gate_A5` (not in the reason list
  above; it sorts after `not_measured`).

### A6b | A8b: opens under a bounded effort (one test)
- **Checks:** a torque at the joint's own DOF opens it.
  - **A6b:** base welded.
  - **A8b:** base free, standing on the floor (unposed: lying in its stable pose).
- **Profiles:** articulated. Standing and unposed require the **union** (`A6b|A8b`: either
  one opening passes). Mounted requires A6b alone.
- **Drive:** the torque climbs `K_SWEEP` = 0.34, 0.68, 1, 1.5, 2, 3, 5, 8, 12, 16 ×
  τ_ref, with τ_ref = max(|gravity torque at the start pose|, m_leaf · g · r_cg). Each
  level is a velocity-limited servo: open (2.5 s) → hold at 95 % → return → settle. The
  drive starts at the authored q after a pinned settle. If the far direction does not
  open, the reverse direction is tried when ≥ 25 % of the span lies that way.
- **Pass (`opens`):** at some level, open fraction (signed peak travel / travel available)
  ≥ `OPEN_FRAC` (0.667), cleanly: no divergence, penetration growth ≤ `PEN_GROWTH_MM`
  (15 mm), the other DOFs settle (RMS speed ≤ 0.1 √(gL), drift ≤ 1 % L), and the bbox
  grows ≤ 10×. A8b also fails when the carcass moves: slide > `A8_SKATE_FRAC` (5 %) × L,
  or tips (`carcass_moved`; a tip is excused on unposed assets).
- **Other verdicts:** `opened_unclean`, `needs_more_than_k_max`, `diverged`,
  `degenerate` (declared span < 3°, or a slide < max(2 mm, 5 % of the leaf)).
- **Reading:** records `A6b_joint_dof` and `A8b_free_dof.articulates_free_dof`; on a
  release model, the per-joint rows (`opens_perjoint`) decide it. Use `a6b_opens`;
  never read a boolean `opens` field.

### A6 / A8: handle pull (diagnostic)
- **Checks:** a force at the handle opens the joint (A6: base welded; A8: base free).
- **Pull:** torque = frictionloss + |gravity torque| + max(0.68 τ_ref, 2 × the inertia
  need to cross 95 % of the travel in 2.5 s), divided by the pull arm. A8 is capped at
  half the force that would tip or slide the carcass (`PULL_CARCASS_FRAC`).
- **Why diagnostic:** one reference force is a coin flip near the threshold; the swept
  A6b/A8b count instead. A8 runs on standing articulated assets only.

### A7: no orphan mass or geometry
- **Checks:** no jointed part floats away from its parent, and no rigid composite
  carries mass that no contact can reach. The unit is the weld composite, not the body.
- **Pass:** gap ≤ max(0.05 m, 5 % of the composite diagonal). Disconnected geometry
  inside one composite is recorded, not counted.
- **Reading:** static finding `A7_attachment`.

### S1: opens outward (static)
- **Checks:** the leaf opens away from the carcass, not into it. A kinematic sweep over
  the declared travel on the no-exclude model; no rollout.
- **Profiles:** articulated standing and mounted (required); unposed (measured, not
  required).
- **Fail when** the share of leaf collider vertices inside the carcass convex hull grows
  by > `S1_HULL_FRAC` (0.25) **and** it goes deep: contact penetration grows
  ≥ `S1_PEN_GROWTH_MM` (15 mm), or the p95 depth inside the hull grows ≥ `S1_DEPTH_FRAC`
  (2 %) of the carcass diagonal. `S1_SAMPLES` = 25 poses.
- **Relaxed:** an inward leaf with no penetration growth passes when it closes no
  cavity at rest (fewer than 64 voxels): a fold-in part, or a leaf that rests open.
- **Reading:** static finding `S1_inward`. The refiner's joint-direction step picks the
  direction with the same reading; the test never flips a joint.

## Numerical health

### N1: no divergence
- **Checks:** no rollout of the asset hits a fatal: non-finite state, a physics warning,
  |qacc| > `QACC_EXPLODE` (1e8), a dropped body thrown on the first step (more than 3×
  its ballistic fall + 2 mm), or no gravity response.
- **Profiles:** all.
- **Pass:** no fatal in any rollout (settle, ramp, A3, drives, sweeps).
- **Memory:** `CNSTRFULL` / `CONTACTFULL` are not divergence. The run retries with a
  4× bigger arena, up to `ARENA_MAX_MB` (8192 MB); still full = `unmeasured`.
- **Reading:** `n1_reading` (`core/readings`) over every rollout's fatal monitor.

### N2: energy sanity (diagnostic)
- Total energy does not grow by more than `ENERGY_GROWTH_FRAC` (25 %) of the motion's
  energy scale.

### N5: contact sanity (diagnostic)
- No sinking or tunnelling over the settle and the tilt ramp: sink ≤ max(30 mm, 1.5 %
  L), lowest collider ≤ max(2 cm, 1 % L) below the floor. Runs on every profile.

### N6: mount weld load (diagnostic, mounted only)
- Peak force on the base-to-world weld over the A3 settle ≤ 4 m·g.

## Interaction

### I4: graspable as intended (diagnostic, not in this code yet)
- **Not in this code yet:** no code here runs I4, so its status reads `needs-rollout`.
  The released `grasps.json` files come from this test. The definition below is the
  paper's.
- For each interaction intent in the asset's profile, a floating Robotiq 2F-85 (gravity
  on) picks the part up and holds it through a shake, or pulls the handle's joint open
  ≥ 50 %. Up to 8 antipodal grasps. `n/a` with no intents, outside the gripper
  envelope (part > 80 mm, or m·g / 2μ > 44 N), or no collision-free grasp.
- Only grasps that pass this test are released, in `grasps.json` ([DATASET](DATASET.md)).

## Paper test IDs

The paper's supplementary Table "All behavior tests" uses its own IDs. Mapping (the
paper's D2 and D5 are diagnostic tests, not the final steps the code calls D2 and D5):

| Paper | Code | Paper | Code |
|---|---|---|---|
| C1 | G3 | J3 | VLM joint review: `joint_flags.json`, applied by the D5 final step |
| C2 | G4 | J4 | S1 |
| C3 | G7 | J5 | A7 |
| C4 | G2 | J6 | A3 |
| C5 | G1 | J7 | A4 |
| C6 | G6 | J8 | A5 |
| C7 | I2 | J9 | A6b \| A8b |
| M1 | M1 | N1 | N1 |
| M2 | M2 + M5 | D1 | A1b |
| J1 | A1 | D2 | A6 / A8 |
| J2 | A2 | D3 | G5 |
| D4 | I4 | D5 | M3 + M4 |
| D6 | N2 + N5 | D7 | N6 |
