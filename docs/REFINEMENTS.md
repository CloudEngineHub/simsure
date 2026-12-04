# Refinements

The SimSure Refiner turns a source asset into a simulation model and refines it where
the tests find a problem. A **refinement** targets one cause of failure. Every refinement
keeps its parameters within physical bounds that scale with the asset (for example with the mass
of a moving part). After each one, the asset is tested again with the same tests
([TESTS](TESTS.md)). A refinement never changes a test or a threshold.

`simsure refine <source> <id> --arm release` runs the whole release pipeline:

```
build (S0) → S1 CoACD → S2 thicken → S3 carve → rest pose → joint range + direction
  → joint friction (+ noslip, rest clear) = release_v6 → release model (per-joint welds)
  → prim_release fallback (only if release_v6 fails) → friction stamp → final steps
```

Code: `simsure.refine`. `release.py` runs the whole pipeline, `convert/` builds the model,
and `finalize.py` runs the final steps.

### Arms

An **arm** is one set of refinements, switched on together for a build. The refinement
switches (`Repairs` in `core/arms.py`) are `coacd`, `thicken`, `hollow`, `rest_pose`,
`joint_range`, `joint_direction`, `friction` and `frictionloss`. The arms:

- `release_v6`: the release arm (`RELEASE_ARM`), with every switch on except `friction`.
- `prim_release`: the release arm with box colliders ([below](#box-collider-fallback-prim_release)).
- `release_v7`: `release_v6` plus `friction`. Only the Objaverse rigid pipeline uses it.
- `S0`: no switch on. The asset is as its source provides it.
- A **custom arm**, `release_v6-<switch>[+<switch>...]`, is the release arm with those
  switches off, for example `release_v6-frictionloss`. A switch that is unknown, or off
  in `release_v6`, is refused.

`refine --arm` and `refine-urdf --arm` take `release` (the whole pipeline, the default),
`release_v6`, `prim_release` or a custom arm. To build `S0`, switch everything off with
`release_v6-coacd+thicken+hollow+rest_pose+joint_range+joint_direction+frictionloss`.

The **final steps** are the last stage of the release pipeline. The code and the config
call them `v8` (`finalize.py`, the `[v8]` section, `provenance.v8`).

## The build (every arm)

What every arm does before any refinement:

- **Scale.** From the source's declared dimension, else the VLM prior's size, else the
  raw extent.
- **Frame.** +Z up, metres. A depth axis is chosen from a drawer's slide, else the
  shallower horizontal side.
- **Joints.** From the source (URDF, MJCF, USD or the adapter's staged contract). A
  target joint is picked; the rest are built too.
- **Mass.** Each part gets a material class (19 classes: plywood, steel, glass, plastic,
  ...), from the source where it declares one, else from the VLM prior, else from a
  name or role guess. Mass = density × volume. The volume is the surface area × the
  material's wall thickness for a shell, or the hull volume for a solid part. A "solid"
  piece over 10 L of a dense material that the table builds hollow is built as a shell.
  A source's declared total mass is imposed where it has one.
- **Priors.** The refiner reads the asset's VLM prior files (`priors/`). Without them it
  still runs: scale from the declared size or extent, rest type `unknown` (scored as
  standing), material from the source or a name guess, joint travel from name rules, and
  no VLM weld (final step 4). Verdicts can then differ from the release
  (`prior_source: none`).
- **Writing priors for a new asset.** Render four views of its GLB, then ask a VLM:

  ```bash
  python -m simsure.priors.author.views <asset>.glb --out <asset_dir>/views.png
  simsure prior author <asset_dir> --views <asset_dir> --backend agent
  ```

  `views` needs the `views` extra and a GPU (pyrender renders with EGL). `--backend agent`
  (the default) writes a prompt file beside `views.png` and reads the answer file an
  agent writes there; re-run once the answer is in place. `--backend anthropic` (`vlm`
  extra, API key) and `--backend local` (`vlm-local` extra, CUDA) ask a model directly.
  The prior files are written into `<asset_dir>`. The VLM joint review that writes
  `joint_flags.json` is not in this code.

## Release steps

Each step adds one refinement on top of the one before, so a change in pass rate can be
traced to that step. `S1`–`S3` label steps, not arms, and are unrelated to the
test S1 (opens outward). To build up to one step, use the release arm minus the later
refinements. For example, up to S2 (thicken) is
`release_v6-hollow+rest_pose+joint_range+joint_direction+frictionloss`, and up to S1 is
`release_v6-thicken+hollow+rest_pose+joint_range+joint_direction+frictionloss`.

| Step | Adds | Why | Judged by |
|---|---|---|---|
| `S0` | nothing: the visual mesh is the collider (MuJoCo hull per part), the source's joints | baseline, the source as built | all tests |
| `S1` | **CoACD** colliders per part (seed 0, budgeted; GSD hulls on timeout) | most sources have no colliders (G3); one hull per part fills cavities and jams leaves | G3, G4, A6b\|A8b |
| `S2` | **thicken** thin parts into slabs (1 mm target); coarser CoACD retry for rotated wafers | wafer hulls tunnel and chatter | G7, N1, N5 |
| `S3` | **carve** (hollow): re-hull with GSD the carcass parts a leaf runs into, then cut the leaf colliders clear of the carcass over the leaf's travel, checked by a sweep (`hollow_verified`) | a leaf blocked by the body cannot open | A6b\|A8b, G2, G4 |
| `release_v6-joint_range+joint_direction+frictionloss` | **rest pose**: a standing asset that does not settle as authored is turned onto a nearby support face that rests ([below](#rest-pose)) | a standing asset authored slightly off its base falls over | G1, G6 |
| `release_v6-frictionloss` | **joint range + direction** | a range that cannot open, or a part that opens into the body | S1, A6b\|A8b |
| `release_v6` | **joint friction**, noslip, rest clear | lids and doors that fall open under gravity | A3 |

### S1: CoACD colliders
- Each part is decomposed into convex hulls with CoACD in a child process with a time
  budget. On timeout (or a CoACD crash) the part falls back to GSD hulls. Hulls are
  cached on disk by mesh and parameters (`cache.hulls`), so a re-run gives the same hulls.
- **GSD** (greedy split decomposition, `colliders.gsd_hulls`): split the worst piece by
  the axis plane that minimises the halves' summed hull volume, until no hull holds empty
  space deeper than ~1.5 mm. Deterministic, no time budget. Unlike one convex hull per
  part, it does not fill a cavity. GSD is also used in S3 below.
- In the refiner's build, `S0` → `S1` is the step that makes G3 passable at all: at `S0`
  the colliders are the visual meshes (group 2). `simsure verify` on an S0 model saved
  as MJCF does not see this: it sorts geoms by their contact bits, so a colliding visual
  mesh counts as a collider ([TESTS](TESTS.md#g3-collider-split)).

### S2: thicken
- Two triggers: an axis-aligned degenerate part, and a hull CoACD left thinner than
  1 mm after a coarse retry (`_extrude_residual_wafers`).
- The G7 test ceiling is 0.5 mm, but thicken keeps its 1 mm target, so refined
  colliders do not get thinner.

### S3: carve
- **Carcass re-hull first** (`colliders.gsd_carcass`). Before any cut, each carcass part
  whose CoACD hulls a leaf runs into over its travel, or that fill the cavity its joint
  exposes (G4), is re-hulled with GSD. Why: CoACD hulls bridge the gap a drawer or door
  moves through; GSD hulls stay on the surface, so the carve has less to cut. This runs
  on every asset with the carve on, whether or not CoACD timed out. A part keeps its CoACD
  hulls when it is under 5 cm (bbox diagonal; GSD cannot resolve it) or when the GSD hulls
  hold more than 2 % more volume. One re-hull covers all leaves of a multi-joint asset.
  `prim_release` keeps its boxes (no re-hull). Record: `convert_info.leaf_carve.carcass_gsd`.
- `colliders.carve_leaves` then clips each leaf's colliders clear of the carcass over the
  leaf's range. If that would uncover more than 15 % of the leaf's visual surface, the
  carcass gives way instead (when the leaf does not pierce a carcass wall).
  `_sweep_penetration` then sweeps the leaf and records `hollow_verified`.

### Joint range and direction
- **Range.** A joint with no limit gets an inferred range (from the VLM travel prior, else
  name rules). A spinner the source leaves unlimited gets [0, π].
  **Range rule.** A declared range that clears the degenerate floor (3° for a hinge,
  max(2 mm, 5 % of the leaf) for a slide) is kept. A smaller one is raised only to that
  floor. An earlier rule widened ranges to the prior or to 90° / 10 cm. An audit found
  most of those widened ranges were wrong, so the affected assets were rebuilt with
  this rule (final step 1). A raised range is recorded in `range_floored` (old → new).
  `range_widened` stays `false`, since this rule never widens.
- **Authored packages use a different rule.** The same `joint_range` switch on the
  authored-URDF route (`refine.rigid_package`, `ladder.widen_range`) widens small
  ranges. A hinge whose span is under 25° gets 80°. A slide under 5 cm gets 0.6 × the
  leaf's largest extent, when that is longer. `range_widened` is `true` there, with a
  note. It fires only on articulated packages. Objaverse rigid objects have no joint,
  and the released Objaverse art went through the PhysXVerse converter (the floor rule
  above).
- After the build, slides are checked once more against the probe's floor on the
  finished model (`raise_slides_to_probe_floor`), since carving, welds and merging move
  the leaf.
- **Direction.** Both signs of the axis are probed. A joint whose part moves into the
  body (the S1 reading) is reversed when the other direction is clear: axis negated,
  range set to the travel that way.

### Joint friction, noslip, rest clear
- **Frictionloss** per joint = max(1.2 × |gravity torque at rest|, 0.34 × m_leaf · g ·
  r_cg). The first term holds a gravity-loaded leaf shut; the second is a small floor
  for leaves gravity does not load (vertical doors, drawers).
- **Noslip** (`noslip_iterations` = 10) turns the soft frictionloss hold into a hard one,
  so held leaves do not creep (A3 creep).
- **Rest clear.** With noslip on, a leaf-carcass collider pair that overlaps at rest
  would lock the leaf. Pairs overlapping deeper than 0.1 mm (`REST_OVERLAP_TOL_M`) are
  carved apart (`clear_rest_overlap`).
- Damping stays 0 (it slowed drift but cost openings). No actuators are added.

## Release model

For a multi-joint asset, every joint is driven on its own (per-joint sweep, 600 s
budget), and A5 isolation is measured.
- Joints that open cleanly stay movable. Joints that fail, or were not reached within the
  budget, are **welded at rest**, with the reason recorded.
- The static and dynamic tests, per-joint opening and A5 run again on this release model.
  This is the model that is judged and released (`release/`; `ship/` holds the
  all-joints model, every joint movable).
- If every joint is welded, the asset is released rigid as `verified_rigid_fallback`.
  This is **not** counted as verified.

## Box-collider fallback (`prim_release`)

- The release pipeline with one box per connected component of each part instead of CoACD
  hulls. A part with too many components keeps CoACD.
- Why: CoACD hulls fit with zero clearance, and some leaves jam on them. Coarse boxes
  leave room.
- Tried **only when `release_v6` fails**. `verdict.release_of` picks the release arm:
  `release_v6` if it passes, else `prim_release` if that passes.
- Mass uses the same rule (visual mesh, spread over the colliders by volume).
- Two things differ from `release_v6`: the collider source, and the drive direction.
  `prim_release` has `joint_direction` on, but its opening probes drive each joint one
  way only (`+q`): `core.arms.probe_kwargs` reads the named arms, and `prim_release` is
  not one, so it gets the plain probes. `release_v6` tries both signs. Kept as released,
  so records match. Compare fallback rates with that in mind.

## Friction stamp

- Each collider gets the sliding friction of its part's material class, plus a geom
  priority so the part's own μ wins at a contact (`refine.friction.stamp_xml`).
- Applied after verification. On a 200-asset panel it flipped no verdict. The final steps
  that follow re-test the model when they change it.

## Final steps

The last stage of the release pipeline, also available on its own as `simsure finalize`.
The records and the config call these steps `v8` (`provenance.v8`, the `[v8]` section),
and the module is `refine/finalize.py`. `apply_one` runs these on the release model, in this order, then
re-verifies once. Rule switches are `[v8]` config keys ([CONFIG](CONFIG.md#v8)).

The code names steps 4 and 6 D5 and D2 (`d5_sources`, `"step": "D5"` in records). These
are not the paper's diagnostic tests D2 and D5 ([TESTS](TESTS.md#paper-test-ids)).

| # | Step | What it does | Default |
|---|---|---|---|
| 1 | range rebuild | rebuild at the release arm when the model has a widened or floored joint (new range rule above) | on |
| 2 | friction cap | cap the frictionloss *floor term* at **20 N at the far rim** (slides: 20 N); the gravity hold is not capped | on |
| 3 | interior test + welds | weld drawers and doors with no real interior | on |
| 4 | VLM weld (D5) | weld joints the VLM joint review flags, **UniPhys only** | `d5_sources = ["uniphys"]` |
| 5 | hull merge | fewer, larger hulls, with a fallback to the unmerged model | on |
| 6 | welded to rigid (D2) | an asset whose last movable joint steps 3-4 welded is verified rigid | on |
| 7 | lids | release lift-off lids also as a separate free body | unflagged lids only |

An asset that regresses because of these steps keeps its model from before them
(`keep_released_regressed`).

### 1. Range rebuild
- See [joint range](#joint-range-and-direction). Only assets with a joint the old rule
  widened or floored are rebuilt.

### 2. Friction cap
- The floor term 0.34 × m_leaf · g · r_cg is linear in leaf mass with no ceiling, so a
  20 kg drawer needed far more force than a real one. It is capped at 20 N at the far
  rim (`FRICTIONLOSS_FLOOR_MAX_N`). Only the capped joints are rewritten.
- The 1.2 × gravity term is not capped: a leaf gravity pulls open must still hold.

### 3. Interior test and welds
`verify/mujoco/interior.py` classifies each closure joint, with no VLM, reusing G4's
voxel cavity code:

| Class | Meaning | Action (defaults) |
|---|---|---|
| `front_only` | a drawer that is only a front panel (depth ≤ 15 % of the body), nothing behind it | weld |
| `handle_only` | the handle moves, the drawer front stays | weld, unless the drawer box is modelled as its own part (then see repairs) |
| `panel_no_box` | the front moves, the drawer box stays inside the body | as `handle_only` |
| `no_interior` | a door or drawer with no cavity behind it | weld only where the VLM joint review also flags it |
| `fused` | two leaves side by side on one hinge | see repairs |

- Thresholds are `interior.TH`, set by hand on rendered examples.
- Weld reason = the class (`joints[].verified_reason: "welded: front_only"`).
- **Repairs.** A fused leaf can be split in two; a drawer whose box is its own part can
  be re-segmented so front, handle and box move together. The repair is tried and
  re-tested. If it fails, the joint is welded. If it passes, it is released only when its kind
  is in `repairs`. The default is `repairs = []`: in a manual audit the repairs were
  often wrong, so a passing repair is dropped and the joint stays as it was.
- Classes can be switched off with `interior_classes`.

### 4. VLM weld (D5)
- Input: `joint_flags.json` (from the asset's `priors/`), the result of a VLM review of
  each joint swept over its range.
- Flagged joints are welded with reason `vlm_implausible` **only for sources in
  `d5_sources` (default: UniPhys)**. On other sources a flagged joint keeps moving and
  the record gets `vlm_flag`. The rule follows a manual audit: the flags were right on
  most UniPhys joints and on few PhysX-Mobility and PhysXVerse joints.
- Skipped when no flags are given.

### 5. Hull merge
- Per body and part, merge neighbouring hulls while the merged hull adds < 5 % volume;
  drop hulls under 0.1 % of the part volume that sit inside another. Caps: 32 hulls per
  part, 256 per asset (a second phase allows up to 25 % added volume to reach the caps).
- A merge is refused if the new hull reaches another body's hull deeper than its
  sources did at any pose of any joint, or takes in a G4 cavity voxel. The written model
  is checked pose by pose; contact growth > 0.1 mm reverts the merge. Each touched body
  keeps its pre-merge inertia.
- **Fallback:** the merged and the unmerged model are both re-tested. The merged one
  is released unless it fails a test the unmerged one passes, accepts less, or welds a joint.
- Why: fewer hulls step faster (median about −9 %, −18 % at ≥ 300 hulls) and some G7
  wafers merge into thicker hulls.

### 6. Welded to rigid (D2)
- If steps 3-4 welded an asset's last movable joint, the asset counts as
  `verified_rigid`, not as a rigid fallback.

### 7. Lids: joint or detached
- **Detection:** a verified prismatic joint within 18° of up, whose moving part caps a
  cavity in the base (ray grid over its footprint), sits in the top 40 % of the base,
  plus a name or class hint (lid, cap, stopper, container).
- **Writer:** `model_detached.xml` = the same model with the lid as its own free body
  (`freejoint lid_free`), resting on its seat, lid-base contacts live.
- **Tests:** the base alone passes its own profile; the lid alone passes Rigid-Unposed
  static + G1; the pair settles with the lid on the base (no slide, no fall-in, no tilt,
  G2 at start and at rest).
- A passing lid gets `lid_modes: ["joint", "detached"]` and a `lids[]` entry; a failing
  one stays `["joint"]`. With `lids_unflagged_only` (default), lids the VLM review
  flagged are never detached.
- `refine.lid_mode = "joint" | "detached"` picks which form the converter treats as the
  main model.

## The release pipeline (`--arm release`)

`refine/release.py` runs these per asset, in this order. The release was built by running
each as a separate pass over the corpus, in the same order and with the same arguments.

1. **release_v6**: build, static tier, dynamic tier with the per-joint sweep and the
   multi-joint release model.
2. **prim_release**: built only when release_v6 is not accepted. The verdict is
   `verdict.release_of(cells, "release_v6", fallback="prim_release")`.
3. **Released model** of the picked arm: the release model, else the kept all-joints
   model, else the static tier's kept model (the rule the release export used).
4. **Friction stamp** on a copy of that model (`friction.stamp_dir`), no re-verify.
5. **Final steps** on the stamped model (`finalize.apply_one`, `entry_for(fresh=True)`), accepted
   assets with a movable joint only. Today's converter already runs the range rule and
   the 20 N friction cap, so the range rebuild is skipped and the friction cap finds
   nothing. Interior and lids are planned on the model (`plan_at_apply`), and D5 reads
   `--joint-flags`. The hull merge always runs (the release merged only assets another
   step touched). A rigid model gets no final step. If they regress the asset, the
   stamped model is released.

Output: `<out>/{release_v6,prim_release}/` (arm runs), `model/` (stamped), `v8/`,
`v8_record.json`, `release.json` (`arm`, `verdict`, `verdict_v8`, `model_dir` = the
final model). `simsure export <out>` exports `model_dir` with the final steps' record verdict (`v8_record.json`),
joints, `lids` and `vlm_flag`; `simsure judge <out>` prints the final verdict.
`simsure run <source> --ids f` runs this pipeline per id into `<run>/<id>/`, one process per
asset. `release.json` records the `--stage-dir` the pipeline read, so the export finds the
source joints there.

**Objaverse rigid** has its own pipeline (`release.run_rigid`): the rigid build
(`rigid_package.build.g4_rigid`; not test G4) at `release_v7` (release_v6 with the
friction step built in) is released if it verifies, else the rigid build at
`release_v6` (the release used the release_v7 build only where it verified). No fallback arm,
no stamp, no final steps. Output: `<out>/{release_v7,release_v6}/`, `model/`, `release.json`.
Objaverse art runs the main pipeline (it is read through the PhysXVerse converter).

`simsure finalize <asset_dir>` runs the final steps alone on an existing model, with the
range rebuild (it stages the source; `--prior-dir`, `--stage-dir`). Unlike step 5 of the
release pipeline (the final steps on a fresh build), its input is not a fresh build, so the hull merge runs only when another final step
changed the model. When no step applies, nothing is written and the record says
`untouched`. On a bare model dir the
verdict before the steps (what `keep_released` guards) is its `simsure refine` run's, else
a re-test of the model. The steps run once: a model that already carries
`convert_info.v8_apply` is refused (exit 1).

### Rebuilding a released asset

```bash
simsure stage physxverse <id> --out stage/
simsure refine physxverse <id> --arm release --stage-dir stage/ \
    --prior-dir <asset>/priors --joint-flags <asset>/priors/joint_flags.json --out runs/<id>
```

`--prior-dir` is required for an exact rebuild: without it the build reads no VLM prior
(other mass, materials, grounding). GRUtopia takes it only with `--stage-dir`.
`--stage-dir` is the `--out` of `simsure stage` (`stage/`, holding `<id>/<id>.json`), not
the asset dir inside it. A dir without the asset exits 1 before any work.

Checked on 43 released assets, about 5 per source (today's code, budgets lifted, hull
cache replayed).
The verdict and the joint ranges matched on all 43, mass and frictionloss on 42, and every
field (also collider count and friction) on 30. Each difference has one of these causes,
all in how the release was built, none in the pipeline:

| Cause | What differs | Here | In the release |
|---|---|---|---|
| SimReady / Palatial "as released": the release kept the source's own MJCF where it verified as is (`simsure verify` on it); the pipeline always builds ours | colliders, friction | 5 | 1,636 SimReady + 866 Palatial |
| Hull merge: the pipeline merges every articulated asset; the release merged only the ~10,100 a final step touched | released untouched assets have more colliders | 3 | articulated assets no final step touched |
| Released model never stamped: Objaverse art (except range rebuilds) and UniPhys re-judge recoveries keep friction 1.0 or the pre-stamp values; the pipeline stamps | geom friction | 2 | ~12,300 Objaverse art, 501 UniPhys |
| Solid-dense mass cap came after the build; today's converter builds an over-dense solid part as a shell | mass, and frictionloss (sized by leaf mass). physxverse 004d1e: released 396 kg / 12.65, rebuilt 48.2 kg / 4.40 | 1 | built before the cap: 60,537 of the 67,313 assets with a build SHA; only those with a capped part change |
| Build route: a CoACD call that timed out in the release build, or a release model rebuilt by `multijoint.build` (range rebuild) where ours is the single-joint kept model | a few hulls | 2 | rare |

The rest-pose step was added after this check. It changes only a standing asset that does
not settle as authored, and every released standing asset passed G1 as authored.

`prior_source` in `convert_info` may read `release` where the release says `overlay`
or `prior_root`: same files, another place.

## Rest pose

A release step (`rest_pose`, after the carve, before the joint friction). It runs on the
finished model of a **standing** asset (support `floor` or `tabletop`, or no prior):

1. Settle the model as authored (G1's settle, joints pinned). If it rests, nothing changes.
2. Take the faces of the collider hull whose support polygon contains the CoM.
3. Drop those that turn the authored up axis by more than 15°
   (`REST_POSE_MAX_TURN_DEG`). The step only straightens an asset; it never lays it
   down or flips it.
4. Settle up to six of the rest (`REST_POSE_MAX_TRIES`), largest face first, and keep
   the first that rests. Its rotation is written into the model (`model.xml` and
   `model_noexclude.xml`): a rigid rotation of everything on the base, re-levelled onto
   z = 0. Joints ride along in their bodies' frames.
5. If no face rests, the model stays as authored and fails G1.

The re-posed model is the one the static and dynamic tests then judge. The joint friction
is sized after the step, in the new pose. A multi-joint asset gets the step once, on the
finished all-joints model. Mounted assets keep their mount and unposed assets are tested
in their most stable pose ([PROFILES](PROFILES.md#test-pose)); neither is rotated in the
file.

Code: `sim/restpose.py` (`standing_rest_pose`, `find_rest_pose`, `rest_pose_faces`).
Record: `convert_info.rest_pose` (`applied`, `method` = `already_rests` | `hull` | `none`,
`quat`, `rotation_deg`, tilt before and after, the faces tried), and the `rest_*` fields
of the static and dynamic records.

The final steps (`finalize`) do not run it. Their input is a model the release pipeline
just built (the step already ran) or an accepted model, which passed G1 as authored, so
the step would find nothing to do. Re-posing a built model there would also leave its
joint friction sized for the old pose.

## How refinements are judged

- Every arm is built and tested in full; `--static-only` stops after the static tier.
- The release pipeline was chosen by measuring each step on panels, including how many
  passing assets it breaks. The paper's supplementary material gives the per-source
  effect of each step.
- The final steps re-test the final model and compare with the released verdict. Changes
  are recorded per asset (`provenance.v8`: steps, welds with reasons, hulls before and
  after, fallback pick, mass change).
