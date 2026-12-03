# Profiles

An asset's expected behavior depends on what it is. A mug on a table must settle and not
tip over. A wall cabinet cannot tip, but its doors must stay shut and open under a
reasonable force. So each asset gets a **profile**, and the profile picks which tests
count toward its verdict ([TESTS](TESTS.md#which-tests-count-per-profile)). The paper
calls a profile a *specification class*. It is not the same as the *interaction
profile* ([DATASET](DATASET.md)), which records how a robot can use the asset.

Code: `simsure.core.profiles` (`PROFILES`, `MEASURED`, `select_profile`, `profile_name`);
running a profile's tests: `simsure.verify.mujoco.profile_run.run_profile`.

## The 2 × 3 grid

A profile is one cell of two independent axes.

| | **Standing** | **Unposed** | **Mounted** |
|---|---|---|---|
| **Rigid** | Rigid-Standing (barrel, mug) | Rigid-Unposed (axe, figurine) | Rigid-Mounted (wall lantern) |
| **Articulated** | Articulated-Standing (kettle, cabinet) | Articulated-Unposed (scissors, pliers) | Articulated-Mounted (wall cabinet) |

- **Movement type** (`rigid` / `articulated`) is measured from the built model: an asset
  with a target joint (a hinge or slide we built) is articulated. It is never guessed.
- **Rest type** (`standing` / `unposed` / `mounted`) comes from the VLM prior:
  - `standing`: has a designed upright and should hold it (wardrobe, fridge, mug);
  - `unposed`: no designed upright; it rests however it lands (knife, figurine, tool);
  - `mounted`: on a wall, a ceiling or built in; not on the floor at all.

## How an asset is assigned

1. **Support class.** The VLM prior (`object_grounding.json` / `object_prior.json` in
   the asset's `priors/`) answers one `support` value. The rest type is read off it:

   | `support` | rest type | test scene |
   |---|---|---|
   | `floor` | standing | floor, upright test pose; G6 bar 10° |
   | `tabletop` | standing | floor, upright test pose; G6 bar 5° |
   | `loose` | unposed | floor, lying in its most stable pose; G6 bar 5° (recorded only) |
   | `wall`, `ceiling`, `builtin` | mounted | base welded at its mount face |
   | `unknown` | standing (assumed) | as `floor`, tagged `grounding_assumed` |

2. **Unknown scores as standing, and is tagged.** A wrong `unposed` would hide a real
   toppling defect as `n/a`. A wrong `standing` gives a visible failure a reviewer can
   overturn. The record keeps `grounding_declared` (what was said) beside `grounding`
   (what was scored) and sets `grounding_assumed`.
3. **Movement type** from the model: `target_joint` present = articulated.
4. **Multi-joint assets** are judged on the release model. If every joint fails and is
   welded, the asset is judged rigid and released as `verified_rigid_fallback`, which does
   not count as verified. If the final steps weld the last joint for a modelling defect
   (no interior, VLM flag), it counts as `verified_rigid`
   ([final step 6](REFINEMENTS.md#6-welded-to-rigid-d2)).
5. **No prior.** Without a VLM prior every asset is `unknown`, so standing. Verdicts can
   then differ from the release. The record says `prior_source: none`.

The profile name is minted in one place, `profile_name("articulated", "mounted")` →
`Articulated-Mounted`. The old names `Rigid-Prop`, `Articulated-Free` and
`Articulated-Fixed` are still accepted on input.

## What each axis changes

**Core (every profile):** G2, G3, G4, G7, M1, M2, M5, N1.

**Rest type:**
- **Standing** adds G1 (settle), I2 (friction) and G6 (tipping).
- **Unposed** adds G1 and I2, run in the most stable pose. G6 is measured but does not
  count toward the verdict.
- **Mounted** adds nothing floor-based. G1, G6 and I2 are `n/a`: no floor contact, no
  support polygon.

**Movement type (articulated):** adds A1, A2, A3, A4, A5, A7, S1 and the opening test.
- Standing: opening = `A6b|A8b` (base welded or free, either passes). A8 is run as a
  diagnostic.
- Unposed: opening = `A6b|A8b`, A8b run lying free in the stable pose. A3 and S1 are
  measured but do not count toward the verdict, since a loose object has no fixed "up"
  or "into the body".
  A8 is `n/a`: there is no base to brace a handle pull against.
- Mounted: opening = A6b only (the base is welded at the mount). A3 runs in the mount
  scene.
- A2 and A4 are recorded as `undecided` (no decider yet).

**Overlays (not profile axes):**
- `mobility: wheels`: G6 is read with wheels locked (parked), and a roll test is
  recorded. Wheels and casters are `rotating_part`s, exempt from A3 and A5.
- `interactions`: the intents (`pick_up`, `pull_open_by_handle`, `push_open`, `turn`)
  for the diagnostic grasp test I4 (not in this code yet). The pipeline adds `lift_off`
  for detached lids.

## Why `n/a` is not a pass

A test a profile excludes is reported as `n/a` with the reason (`not_applicable` in the
record), and it is left out of every rate's denominator. It is never shown as a pass and
never silently dropped. Diagnostic tests are reported under `diagnostics`.

## Test pose

The test pose by support class:
- **Standing:** the pose in the model file. On the release pipeline that is the rest
  pose. A standing asset that does not settle as authored is turned by at most 15° onto
  the first support face that rests, and the rotation is written into the model
  ([REFINEMENTS](REFINEMENTS.md#rest-pose)). Otherwise it is the authored pose.
- **Unposed:** the hull face with the highest chance of landing on it when dropped. The
  other stable poses (p ≥ 5 %, top 4) are settled and recorded as `G1.rest_set`. Only
  the test scene is rotated. The model file keeps its authored pose.
- **Mounted:** the authored pose, welded at the mount face.
