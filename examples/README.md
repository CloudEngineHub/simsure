# Examples

Ten small assets, one per folder:
- two hand-built ones (`cabinet_mjcf`, `drawer_urdf`);
- six models from [SimSure-100K](../docs/DATASET.md), one for each
  [profile](../docs/PROFILES.md);
- one bedside cabinet twice: its raw build, which fails, and its SimSure-100K model,
  which passes.

Run each command from the repo root. The exit code is 0 when the asset is verified and
3 when it is not. In the other eight folders, `model.xml` sits next to its
`convert_info.json`, which `simsure verify` reads for the profile (what the object is
and how it rests).

| Example | Profile | Command | Expected result |
|---|---|---|---|
| `cabinet_mjcf` | Articulated-Standing | `simsure verify examples/cabinet_mjcf/cabinet.xml --out out/cabinet` | `verified`: a hand-built one-door cabinet |
| `drawer_urdf` | Articulated-Standing | `simsure refine-urdf examples/drawer_urdf/drawer.urdf --out out/drawer` | `verified`: a hand-built URDF drawer, refined then tested |
| `park_bench_rigid_standing` | Rigid-Standing | `simsure verify examples/park_bench_rigid_standing/model.xml --out out/bench` | `verified`: stands on the floor and does not tip |
| `screwdriver_rigid_unposed` | Rigid-Unposed | `simsure verify examples/screwdriver_rigid_unposed/model.xml --out out/screwdriver` | `verified`: tested lying in its most stable pose |
| `wall_lamp_rigid_mounted` | Rigid-Mounted | `simsure verify examples/wall_lamp_rigid_mounted/model.xml --out out/lamp` | `verified`: fixed to the wall; floor tests are `n/a` |
| `fridge_articulated_standing` | Articulated-Standing | `simsure verify examples/fridge_articulated_standing/model.xml --out out/fridge` | `verified`: the door stays shut and opens under a pull |
| `sunglasses_articulated_unposed` | Articulated-Unposed | `simsure verify examples/sunglasses_articulated_unposed/model.xml --out out/sunglasses` | `verified`: the arms fold, tested lying free |
| `door_articulated_mounted` | Articulated-Mounted | `simsure verify examples/door_articulated_mounted/model.xml --out out/door` | `verified`: the frame is fixed and the door swings open |
| `bedside_cabinet_raw` | Articulated-Standing | `simsure verify examples/bedside_cabinet_raw/model.xml --out out/cabinet_raw` | `partial`, fails G2, A3, A6b\|A8b: see below |
| `bedside_cabinet_refined` | Articulated-Standing | `simsure verify examples/bedside_cabinet_refined/model.xml --out out/cabinet_refined` | `verified`: the same cabinet after the release refinements |

All ten take about 2.5 minutes in total, run one after another. The slow tests in
`tests/test_examples.py` run every row and check its result and profile.

## In Newton

The eight model folders also run in Newton, in its own env
([NEWTON](../docs/NEWTON.md#install-and-run)): write the USD model, then verify it.

| Example | Commands | Expected result |
|---|---|---|
| `fridge_articulated_standing` | `simsure usd examples/fridge_articulated_standing --out out/fridge_usd`<br>`simsure verify --engine newton --usd out/fridge_usd/model.usdc --export-dir examples/fridge_articulated_standing --out out/fridge_newton` | `verified`, about 8 minutes on a CPU |

## Before and after: the bedside cabinet

`bedside_cabinet_raw` is the source asset built as it comes, with no refinement (step S0
in [REFINEMENTS](../docs/REFINEMENTS.md#the-release-ladder)): each part's collider is
the convex hull of its visual mesh. It tests the top drawer; the other two are fixed.
The cabinet body's hull fills the drawer openings, so the drawer's collider starts
194 mm inside the body. The verifier reports:

```
bedside_cabinet_raw: partial failure=interpenetrates failed=['G2', 'A3', 'A6b|A8b'] profile=Articulated-Standing
```

- G2: the parts overlap at rest (`interpenetrates`).
- A3: the overlap pushes the drawer, so it moves on its own (`opens_by_itself`).
- A6b|A8b: even 16 times the reference pull does not open the drawer (`will_not_open`).

`bedside_cabinet_refined` is the released model of the same cabinet. Its colliders are
CoACD hulls with the body carved clear of each drawer's path, and its drawers have joint
friction. The top and middle drawers open; the VLM joint review welded the bottom one shut.
It passes every required test.

## Files

- `model.xml`: the MJCF model the verdict describes; `meshes/`: the collider and visual
  meshes it names, with their textures.
- `convert_info.json`: the build record (profile axes, parts, joints, mass).

The models from SimSure-100K are copies of the released `sim/fixed_main/` model, keeping
only the files `model.xml` names. One field differs: the three rigid models'
`convert_info.json` say `"source": "objaverse_rigid"` (the source name the commands
take), where the released files have the older `objaverse_author`. These eight assets keep their upstream licence
(CC BY 4.0), not the repo's MIT licence: credits in [NOTICE.md](NOTICE.md).
