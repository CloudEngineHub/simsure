# Changelog

## Unreleased

- **README counts**: SimSure-100K on Hugging Face now holds 106,191 assets (85,482 open,
  20,709 after accepting terms; 24,522 articulated). 496 released assets re-checked with
  0.1.7 (friction-stamped models, SimReady/Palatial as shipped) no longer verify and left
  the Hugging Face release.

## 0.1.8 (2026-12-05)

- **`verify` on a model whose canonical copy does not compile** writes a failed
  `does_not_load` record (exit 3) instead of a traceback. Example: a released UniPhys
  asset with a ~0 kg moving part loads as authored, but not after canonicalisation.

## 0.1.7 (2026-12-04)

- **I2 with mixed floor friction**: the slip band runs from the lowest floor-contact
  friction to the highest (`[atan(mu_min/sqrt2), atan(mu_max)]`). It used the highest
  only, so an asset with several materials on the floor (per-material friction: a frame
  at 0.4, legs at 0.9) failed I2 when it slipped at the lower material's angle. Records
  add `mu_min`. Same change in the Newton verifier. A single-material asset is judged as
  before.

## 0.1.6 (2026-12-04)

- **`simsure render`**: the open tiles show the moving parts' closed pose faintly behind
  them, so a swing reads in one tile (the mounted door was near edge-on open).
- **CoACD timeout warning** prints once per part per run (it repeated for each repair
  step that decomposes the same part).
- **`finalize` on an already finalized model** prints "nothing to do" and exits 0, as
  when no final step applies (was exit 1 on stderr).
- **Record text**: "the all-joints model" replaces "multi-joint ship model" in export and
  release records; `urdf_gaps.json` drops the word "rung".
- **Docs**: `ship/` vs `release/` model dirs (REFINEMENTS, CONFIG); "leaf" and "carcass"
  defined in TESTS; the thresholds outside `thresholds.py` listed in full; `joint_noslip`
  and `d5_sources` explained; README layout lists `render/` and `constraints/`;
  `[sources] results` is read by GRUtopia only.

## 0.1.5 (2026-12-04)

- **M1 size prior kept in `verify`**: the canonical copy `verify` judges dropped the size
  prior (`convert_info.vlm_size`, the declared box, `object_prior.json`), so M1 read
  `prior_from: none` and failed assets over 6 m that their prior confirms. In a sample of
  1,036 SimSure-100K assets, 16 re-verified `partial` this way; the released verdicts were judged with
  the prior and stand.

- **`render` and `verify` take a dir**: `<dir>/model.xml`, `<dir>/sim/fixed_main/model.xml`
  (a released asset) or `<dir>/model/model.xml` (a `refine` out dir). No model or a missing
  path gives one line on stderr (exit 1), not a traceback. `render` on a file MuJoCo cannot
  load is one line too; `verify` records it as `does_not_load` (exit 3).

- **Extras checked up front**: `export --render` needs `[render]`, `prior author --backend
  anthropic` needs `[vlm]`, `--backend local` needs `[vlm-local]`; each says so and exits 1
  before any work. New `[views]` extra (pyrender 0.1.45) for
  `python -m simsure.priors.author.views`, which says which extra is missing.

- **`refine-urdf --arm <one arm>`** prints one verdict line (`verified`/`failed`, tier,
  failure, failed checks) instead of the verdict as JSON.

- **GRUtopia `--stage-dir` fix**: since 0.1.2 `simsure refine grutopia <key> --stage-dir D`
  refused a stage cache (`D/<oid>/` dirs, catalog set in config) because it looked for
  `D/catalog.json`, and exited before any work. The check now reads the oid the way
  refine does (`D/catalog.json` when there is one, else the configured catalog) and
  requires `D/<oid>/<oid>.json`.

- **`simsure render`**: a rigid model gets one pose (visual and colliders side by side).
  A joint whose part would fold onto a part an earlier joint opened (the two arms of the
  sunglasses) opens half way, or stays closed. A part on a hinge is seen near face-on
  closed and turned open, from a little higher for a vertical hinge (the mounted door
  was edge-on when closed). Tiles have a thin edge and the object fills 76% of a tile
  (was 80%).

- **Quiet Newton output**: `verify --engine newton` and `simsure usd` print only their
  result line on stdout. Newton's USD schemas are registered before the first stage
  opens (this removes the "Custom attribute 'newton:...' is missing required customData"
  lines; the static record of the fridge example is unchanged), Warp logs warnings only,
  and the "no CUDA-capable device" line is dropped on the CPU. Newton's "Inertia
  validation corrected 1 bodies" warning came from the USD writer's 1e-6 kg stand-in
  joint body (the fridge's `leaf_abstract_0_9`), whose 1e-12 kg m^2 inertia is below
  Newton's floor; it is dropped when stand-ins are all Newton corrected.
  `mujoco-usd-converter` prints warnings only (no "Status:" lines).

- **Newton on the examples' layout**: `simsure usd <dir>` and `verify --engine newton
  --export-dir <dir>` read `model.xml` / `convert_info.json` from `<dir>/sim/fixed_main/`
  or, when that does not exist, from `<dir>` itself (`examples/<name>`). A missing
  `convert_info.json` or model is one line on stderr (exit 1), not a traceback.
  examples/README.md has a Newton row; NEWTON.md says which folders work.

- **CoACD timeout warning**: when CoACD runs out of its budget on a part, one line on
  stderr says the fallback hulls can make the build differ, and names
  `coacd_budget_s` (and the slowdown from `OMP_NUM_THREADS=1`). A timeout replayed from
  the hull cache stays silent. CONFIG.md "Reproducibility" says only a warm read-only
  hull cache guarantees identical builds. The budget default is unchanged.

- **Objaverse rigid `source`**: the authored-package route records `"source":
  "objaverse_rigid"` in `convert_info.json`, the name the commands take (before:
  `objaverse_author`). The three rigid examples carry the new value; SimSure-100K's
  released files keep the old one. No verdict reads the value.

- **`name_map.json`** (`refine-urdf`): a moving link lists the body that carries its
  joint as well as the body with its geoms; fixed URDF joints are listed (`null` in
  `joints`, and in the new `fixed_joints`); names are written as UTF-8, not `\u`
  escapes. The layout report has a `fixed_joints` list. Atomic text writes are UTF-8.

- **`finalize` with no step to apply** prints "nothing to do: no final step applies; the
  input model stands" (exit 0). Before, it printed `untouched steps=[] None
  keep_released=None`. README says when hull merge runs.

- **`verify` on a URDF** stops with one line pointing to `simsure refine-urdf` (exit 1).
  Before, it tried to load the URDF as MJCF and reported `does_not_load` (exit 3).

- **Record text**: the per-joint mapping problems and the matching weld reason name "the
  all-joints model" (before: "the shipped model", "the ship"). `perjoint.MAPPING_BROKEN`
  matches the new and the old wording, so older records judge the same. Unused imports
  removed from `verify.mujoco.static_tier`.

- **Docs from a new-user review**: DATASET.md matches the Hugging Face repos (sample tar,
  `index.parquet` columns, empty `offset`/`length`, per-tar `.jsonl`, `--out` on verify,
  "Using an asset" with the HF layout, re-test vs release verdict). README renders the
  final model, drops the redundant `--joint-flags flags.jsonl`, and has a "Running the tests" section. REFINEMENTS defines
  arms (and what `refine --arm` takes) and the `v8` name, names final steps 4 and 6 apart
  from the paper's D2/D5, documents `prior author`, and says what standalone `finalize`
  does. TESTS says where every threshold lives, how G3 works on MJCF input, and marks
  A2/A4 as undecided. CONFIG and the example config: which sources read `root` and
  `cache`, the `overlay_root` layout, comments matching `config.py`. NEWTON names the
  real test and explains the nine validation groups.
- **Record text**: a decided static gate's `by` is the import path of the check that
  decided it (`simsure.verify.mujoco.static.contact.check_g2_rest_overlap`), on MuJoCo
  and Newton. The `needs-rollout` and `partial` captions name functions in this package.
  Newton's `native` field names `simsure.verify.newton`. M2/M4 n/a reasons name
  `simsure.core.materials`. Gate G2 is listed as static in `gate_docs`. No verdict
  changes.
- **Plain text in records and generated files**: the export README, `views_meta.json`
  (`rendered_from` is now the true `sim/fixed_main`), the interaction profile notes, the
  grounding caveat, final-step reasons, converter notes, config help and one CLI help
  string no longer name internal plans, dates or removed modules. Keys and machine-read
  values are unchanged.
- **VLM model variables**: `SIMSURE_AGENT_MODEL`, `SIMSURE_VISION_MODEL` and
  `SIMSURE_LOCAL_VLM` choose the prior models (CONFIG.md, `[priors]`). The older names
  are still read when the new one is unset.
- **`range_widened`** in `convert_info.json` is `false` when the joint range refinement
  ran and widened nothing (before: always `null`); `null` still means it did not run.
  The PhysXVerse-family converter never widens (a too-small range is raised to the
  probe floor, `range_floored`). Same joints, same models, same verdicts.
- **Removed unused code**: `simsure.dataset.urdf` and the part-graph reader in
  `dataset.partgraph` (only tests used them; the export writes `model.urdf` itself, and
  `partgraph` keeps `link_map`), the `source_fit_mjcf` branch in `dataset.v1`, Artiverse
  `roots(subset=True)`, and an unused regex in the GRScenes reader.
- **REFINEMENTS.md** gives both joint-range rules (the floor rule, and the authored-package
  widening: hinge under 25° → 80°, slide under 5 cm → 0.6 × the leaf) and says plainly
  why `prim_release` probes drive one way. A test checks that PhysX-Mobility meshes
  resolve from the stage although the rewritten URDF path does not exist.
- **G4 reads primitive colliders correctly** (MuJoCo engine). `sim.cavity.Joint` read a
  box, sphere, capsule, cylinder or ellipsoid collider as the vertices of the model's last
  mesh, so G4 could pass a cavity a primitive collider fills. It now reads the
  primitive's own surface points, as the Newton engine does. The carve and the other
  repairs that use `Joint` read the same points, and a carved primitive is written as
  mesh colliders. No released asset has a primitive collider, so no released verdict
  changes.

## 0.1.4 (2026-12-03)

- **`simsure render`** fits the camera to the object: both poses together fill about 80%
  of each tile (before: about a third). The view direction is unchanged.
- **Repeatable CoACD**: CONFIG.md (Reproducibility) says why `OMP_NUM_THREADS=1` matters
  (multi-threaded CoACD 1.0.11 can merge hulls differently from run to run) and what it
  costs. The two-door carve test no longer falls back to GSD on slow nodes when it runs
  CoACD on one thread.

## 0.1.3 (2026-12-03)

- **Newton**: `verify --engine newton` prints one progress line per test group on stderr
  (`--quiet` turns it off). Its records name joints by their MJCF names (`j_1`), as
  MuJoCo records do, and list the USD prim paths in `native.joint_paths`. `simsure usd`
  no longer writes or logs a temporary MJCF during its load check. NEWTON.md gives
  runtimes and how to move Warp's kernel cache (`WARP_CACHE_PATH`).

## 0.1.2 (2026-12-03)

- **New-user fixes**: `simsure render` (one PNG: closed and open, visual and colliders);
  `verify` names a record after the model file (`model.xml`: after its asset dir) and
  refuses to overwrite another model's record; `refine-urdf` writes `name_map.json`
  (URDF link/joint → model name); `refine`, `refine-urdf` and `finalize` print one
  progress line per step on stderr (`--quiet`); a `--stage-dir` without the asset exits 1;
  the verify record's `criteria` names the real judge.
- **Examples**: eight more in `examples/`, ten in all. Six SimSure-100K models cover the
  six profiles, and a bedside cabinet comes as its raw build (fails: colliders overlap)
  and its released model (verified). CC BY 4.0 assets, credited in `examples/NOTICE.md`.
  See [examples/README.md](examples/README.md).

## 0.1.1 (2026-12-03)

- **CLI checks**: `--shard` must be below `--of`, and `--of` / `--workers` at least 1
  (usage error, exit 2). `verify --engine newton` without `pxr` / `newton` / `warp`,
  `finalize` on a model already finalized, and `run --tier static|dynamic --prior-root`
  now stop with a one-line message (exit 1).
- `export --prior-root` copies each asset's `<root>/<id>/joint_flags.json`, as
  `run --prior-root` reads it.
- `[run] source` is no longer a config key: each command sets it from its `<source>`.
- **Stage caches** share one implementation (`sources/staging.py`). GRUtopia now evicts
  a stale or half-written stage like the other sources, and every source reads a complete
  stage from a read-only shared cache instead of staging again.
- **Collider counts**: `collision_hulls` counts the colliders of the finished model, for
  rigid assets too (a later step can split hulls).
- **Steady builds**: CoACD hulls come back in a fixed order, so the same input gives the
  same `model.xml`. Before, multi-threaded CoACD could reorder them between runs.
- Per-source rules live in the source registry (`sources/base.py`); unused code removed.

## 0.1.0 (2026-12-03)

First public release, with the paper ([arXiv:2612.04156](https://arxiv.org/abs/2612.04156)).

- **SimSure Verifier** (MuJoCo): static and dynamic tests per asset profile, with a
  reason for every failure (`simsure verify`, `simsure judge`).
- **SimSure Refiner**: builds a simulation model from a source asset and applies the
  release refinements (`simsure refine`, `refine-urdf`, `finalize`).
- **Dataset tools**: source adapters, sharded batch runs and the export writer used for
  SimSure-100K (`simsure fetch`, `stage`, `run`, `export`, `index`).
- **Newton verifier**: the same tests on the USD model in Newton, and the USD writer
  that made SimSure-100K's USD models (`simsure usd`).
- **Rest pose** for standing assets is a release step (`rest_pose`, after the
  carve): a standing asset that does not settle as authored is turned by at most 15° onto
  the first of up to six support faces that rests. Records fill `convert_info.rest_pose`
  and the `rest_*` fields. See [REFINEMENTS](docs/REFINEMENTS.md#rest-pose).
- `examples/`: a tiny MJCF cabinet and a tiny URDF drawer for the quickstart.
