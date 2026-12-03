# SimSure-100K dataset format

SimSure-100K is the output of the SimSure Verifier + Refiner over eight public 3D
datasets: Objaverse, Artiverse, GRScenes (GRUtopia), PhysX-Mobility, PhysXVerse,
UniPhys-40K, SimReadyCentral and Palatial. Download from Hugging Face:
[3dailab/SimSure-100K](https://huggingface.co/datasets/3dailab/SimSure-100K) and
[3dailab/SimSure-100K-terms](https://huggingface.co/datasets/3dailab/SimSure-100K-terms)
(ShapeNet-family and 3D-FUTURE assets, after you accept their terms).

## What is on Hugging Face

The Hugging Face release does not re-host source files, so it holds a subset of the
layout below. Each asset has `sim/fixed_main/` (MJCF and collider meshes), `model.urdf`
with `hulls/`, `asset.json`, `priors/`, `interaction_profile.json`, `gate_input.json`,
`urdf_gaps.json`, and `grasps.json` where a grasp passed. The visual meshes and textures
(`parts/`, `links/`, `textures/`, `images/`) and the USD model are not included. A script
in the dataset repo downloads the visual meshes from each source and places them on the
assets (`sim/fixed_main/model_visual.xml`). `simsure usd` writes the USD model
([Using an asset](#using-an-asset)). The dataset card has the details.

Files in each repo:

| File | Content |
|---|---|
| `index.parquet` | one row per asset: `id` (`<source>/<source id>`), `source`, `license`, `commercial_ok`, `category`, `articulated`, `ship_tier`, `n_joints_verified`, `total_mass_kg`, `has_grasps`, `has_priors`, ..., and `shard`, the tar that holds it |
| `objects/<source>/<source>_<k>.tar` | 1,000 assets each, members `<id>/...` |
| `objects/<source>/<source>_<k>.jsonl` | the ids in that tar, with their file count and size |
| `sample/simsure_sample.tar` | 15 assets (20 MB), from every source in the repo and all six profiles; ids in `sample/ids.txt` (open repo only) |
| `visuals/<source>.jsonl.gz`, `scripts/simsure_visuals.py` | where each visual mesh comes from, and the script that places it |

`index.parquet` also has `offset` and `length` columns, meant for each asset's byte range
in its tar. They are empty for now, so one asset cannot be fetched alone yet: download its
tar, or stream the start of a tar ([below](#try-a-few-assets)).

`simsure export` writes this format from a run directory (`simsure.dataset`), see
[Writing an export](#writing-an-export). The release added a few files with later steps,
and the layout below marks them.

### Try a few assets

The quickest start is the sample tar (15 assets, 20 MB). Needs `huggingface_hub` (the
`fetch` extra) and Python 3.11.4+ (`filter=`):

```python
import tarfile
from huggingface_hub import hf_hub_download

tar = hf_hub_download("3dailab/SimSure-100K", "sample/simsure_sample.tar", repo_type="dataset")
tarfile.open(tar).extractall("sample", filter="data")      # sample/<id>/
```

To look at a few assets of one source, read the start of one tar as a stream and stop.
The rest is never downloaded (5 PhysXVerse assets: about 8 MB). Also needs `requests`.

```python
import tarfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_url

N = 5                                             # assets to keep
url = hf_hub_url("3dailab/SimSure-100K", "objects/physxverse/physxverse_0000.tar",
                 repo_type="dataset")
seen = []
with requests.get(url, stream=True, timeout=60) as r:
    r.raise_for_status()
    with tarfile.open(fileobj=r.raw, mode="r|") as tar:    # "r|": read in order, no seek
        for m in tar:
            asset = "/".join(m.name.split("/")[:2])        # <source>/<id>
            if asset not in seen:
                if len(seen) == N:
                    break
                seen.append(asset)
            tar.extract(m, "sample", filter="data")
print(seen)
```

(The `<source>/<id>` split above suits sources with flat ids; an Artiverse id has more
`/` parts.) Then, for example, `simsure verify sample/<id>/sim/fixed_main/model.xml
--prior-dir sample/<id>/priors --out out` or `simsure render` on the same file.
To pick assets first, read `index.parquet` ([Using an asset](#using-an-asset)).

## License

Each asset, with our annotations for it, keeps the **license and terms of its source
dataset**. We add no restrictions. The code's MIT license does not cover the data.
Check each asset's `source` block in `asset.json` before use.

## Release layout

```
<release>/
  index.jsonl          one row per asset: ids, tier, counts, check problems, path
  release.json         counts, tiers, failure headlines, check problems, code versions
  README.md            release notes, generated from release.json
  shards/              the export's write-ahead log (one JSON line per asset per shard)
  objects/<source>/<id>/
    asset.json                  the record (below)
    model.urdf                  standard URDF over links/ and hulls/
    urdf_gaps.json              what the MJCF has that URDF cannot say
    gate_input.json             sidecar to re-test from the URDF (`simsure refine-urdf`)
    parts/p<i>.obj + .mtl       one textured visual mesh per part (the material unit)
    links/<link>.obj + .mtl     the parts of one link in one mesh (the kinematic unit)
    hulls/<link>_<k>.obj        the collision hulls the tests ran with
    textures/                   images shared by parts/ and links/
    sim/fixed_main/             the kept model dir, verbatim (hardlinked):
      model.xml                 the MJCF the verdict describes
      model_detached.xml        only for assets with a detached lid
      convert_info.json         build record (profile axes, roles, joints, mass)
      record.json               the source's own metadata
      meshes/
    priors/                     VLM prior files and joint flags (below)
    images/                     with --render: renders of sim/fixed_main in its rest pose
    model.usdc + Textures/      [release only] the USD model for Newton
    interaction_profile.json    [release only] measured interaction profile (below)
    grasps.json                 [release only] only when a grasp passed the I4 test
```

`[release only]` files were added to SimSure-100K by steps outside `simsure export`. The
USD writer (`simsure usd`) writes the USD model, TaskGen's profiler writes the interaction
profile (`python -m simsure.dataset.interaction_profile`), and the I4 grasp test writes
`grasps.json` (the grasp test is not in this code yet).

## Object frame

Every mesh, pivot and axis in `asset.json` and in `parts/`, `links/`, `hulls/` is in one
frame: the rest pose, **+Z up**, metres, origin at the centre of the visual bounding box,
at the default joint values. Where the moving parts tell us, depth is X and the front
faces −X (`frame.convention: z_up_depth_x`). `frame.T_object_from_mjcf` maps
`sim/fixed_main` into this frame; `frame.source_fit` maps the source's own files into
it.

## `asset.json`

Schema 2.2. Declared and measured values are separate fields: the source's own claims
live under `source` / `object`, what we built or measured at the top level.

| Field | Content |
|---|---|
| `schema_version`, `id` | `"2.2"`, `<source>/<id>` |
| `object` | `name`, `category`, `source_id`, `text`, `declared_dimension` (the source's) |
| `source` | `dataset`, `object_id`, `origin` (where the source files came from) |
| `split` | `rigid` or `articulated` |
| `frame` | `up`, `units`, `origin`, `extent_m`, `T_object_from_mjcf`, `source_fit`, `convention`, `depth_from`, `front_sign`, ... |
| `appearance` | `textured`, `albedo_mean`, `dark_fraction` |
| `total_mass_kg` | total mass |
| `parts[]` | `index`, `geom`, `link`, `mesh`, `name`, `material`, `density_kg_m3`, `mass_kg`, `friction`, `texture`, `source` |
| `links[]` | `name`, `mesh`, `hulls`, `hull_friction`, `parts`, `mass_kg`, `com_obj`, `inertia_obj`, `frame_origin_obj` |
| `joints[]` | one row per joint the source declares and per joint we built (below) |
| `lids[]`, `lid_modes` | detached-lid entries; only on assets with a passing lift-off lid (from the final steps' record: a `--arm release` export) |
| `stable_pose` | the rest-pose rotation, when one was applied |
| `verdict` | `tier`, `ship_tier`, `profile`, `failure`, `failed_gates`, `excused`, `unmeasured`, `undecided`, `welded`, `tags`, `model` |
| `verdict_extra` | release arm (the set of refinements the model was built with, [REFINEMENTS](REFINEMENTS.md#arms)), model, release model (`movable`, `welded`), multi-joint and A5 records, grounding caveat |
| `ladder` | `null`. A per-step record (one entry per refinement step) is not written in a corpus export |
| `provenance` | `run`, `release_arm`, `model_dir` (relative to the asset dir, as are the `v8` paths), `code_sha` (the run's), `v1_code_sha` (the exporter's), `format`; `friction_stamp` when the model is stamped; `v8` (steps, welds, hull merge, mass change) and `verdict_before_v8` when the final steps changed the model |
| `files` | paths of the URDF, MJCF, parts, links, hulls, textures, images |
| `no_uv_parts`, `uv_convention` | parts without UVs; UV convention of the OBJ files |
| `images` | with `--render`: the views written (`views`, `files`) |

**`joints[]`**, per row:
- `name`, `type`, `built`, `parent_link`, `child_link`.
- Built rows: `axis_obj`, `pivot_obj`, `origin_in_parent` (URDF), MJCF range,
  `range_canonical` (rest = 0, + = opening) with `to_source` to map back.
- `verified`: `true` / `false` / `null` (not measured), with `verified_reason`
  (`"welded: front_only"`, `"welded: vlm_implausible"`, `"failed the gate"`,
  `"not built"`, ...), and `gates` (the opening and A5 readings behind it).
- `welded`: `true` when the release model welds the joint at rest.
- `vlm_flag`: present when the VLM joint review flagged a joint that was kept movable
  (sources outside `d5_sources`, from the final steps' record).
- `source`: the source's own joint (`name`, `type`, `axis_obj`, `pivot_obj`, `range`,
  `range_units`), in the same frame.
- Declared-but-not-built joints: `built: false`, `verified: null`, only `source`.

**`lids[]`**, per detached lid: `joint`, `lid_link`, `lid_modes: ["joint", "detached"]`,
`files` (`joint` → `sim/fixed_main/model.xml`, `detached` →
`sim/fixed_main/model_detached.xml`), `detached_free_joint` (`lid_free`), `lid_hulls`
(`as_joint` or `uncarved`).

**Tiers.** `verdict.tier` is `verified`, `partial` or `failed`. `verdict.ship_tier`
splits verified into `verified_articulated`, `verified_rigid` and
`verified_rigid_fallback` (every joint welded because they failed; **not counted as
verified**). See [TESTS](TESTS.md#how-a-verdict-is-made).

## `priors/`

The VLM prior files the refiner read when it built the asset, plus the per-joint VLM review (`joint_flags.json`).
With them, `simsure refine <source> <id> --prior-dir <asset>/priors --joint-flags
<asset>/priors/joint_flags.json` rebuilds the asset. `simsure export` copies them byte for
byte from the run's prior dir (`--prior-dir`, or `--prior-root <root>/<id>/`) and the
flags file (`--joint-flags`, else `<root>/<id>/joint_flags.json` with `--prior-root`); a
file the prior dir lacks is not written.

| File | Content | Read by |
|---|---|---|
| `object_prior.json` | per-part materials, solid/shell build, size (height, longest side), mass, handle, rest type | scale, mass, M1/M5 size checks, profile |
| `object_grounding.json` | the support / rest-type answer | profile ([PROFILES](PROFILES.md)) |
| `object_travel.json` | how far each moving part travels | joint range inference |
| `views.png` | the four views the VLM answered from | (the answers' views hash) |
| `joint_flags.json` | per-joint VLM review: `{joint: {type, accept, reasons, confidence, orange_part, grey_part, reasoning, judge, released}}`; absent when the asset was not reviewed | D5 final step weld / `vlm_flag` |

Without these files the refiner still runs, but verdicts can differ from the release
([REFINEMENTS](REFINEMENTS.md#the-build-every-arm)).

## `interaction_profile.json`

Written by TaskGen's profiler (TaskGen is coming soon); this repo only writes the file
into the release (`python -m simsure.dataset.interaction_profile --profiles <dir> --kept
<dirs.txt> --go`; it drops the profiler's grasp guesses). Schema `sftask AssetProfile` 1.7. All vectors (`*_obj`) are in the
object frame of this asset's `asset.json`; SI units; `null` = not measured, never zero.

- Body: `extent_m`, `total_mass_kg`, `com_height_m`, `support_margin_m`,
  `tip_angle_deg`, `min_dim_m`, `friction_mu_min/median/max`.
- Joint: `joint_name`, `joint_type`, `joint_verified`, `joint_range`, `q_rest`,
  `open_sign`, `joint_pivot_obj`, `open_travel`, `open_direction`, `leaf_mass_kg`.
- Effort: `effort_free`, `effort_welded` (from the A8b / A6b torque sweeps).
- Pull: `pull_free_*` / `pull_welded_*`, a force applied at `pull_point` in simulation,
  no gripper (joint free / welded); `tips_at_probe_force`, `skates_at_probe_force`.
- Handle: `handle_*`, handle geometry measured on the released model. Not a grasp.
- `notes` says the same. The file makes **no grasp claims**; tested grasps are only in
  `grasps.json`.

## `grasps.json`

Present only when a grasp passed the I4 pick-up test on this exact model (the model's
hash is checked). Assets without a passing grasp have no file. The file lists every grasp
that passed, out of 8 candidates tried. In the test, a floating Robotiq 2F-85 gripper
closes on the grasp with gravity on, lifts the asset 0.15 m, holds it and shakes it. A
grasp passes when the asset is lifted at least 10 cm, slips at most 1 cm or 10°, and keeps
at least 90 % contact.

## Writing an export

```bash
# one refined asset (`simsure refine ... --out runs/<id>`)
simsure export runs/<id> --source uniphys --out export/uniphys \
    --prior-dir <prior dir> --joint-flags <prior dir>/joint_flags.json
# a batch run (`simsure run`: <run>/<id>/ per asset; or --tier static/dynamic records)
simsure export runs/physxverse --source physxverse --out export/physxverse \
    --prior-root <root> --shard 0 --of 16    # one task per shard
simsure index export/physxverse --ids ids.txt      # merge: index.jsonl, release.json, README.md
simsure export --check --out export/physxverse     # re-check every written asset
```

- A `refine --arm release` out dir (`release.json`), or a `simsure run` dir of them:
  the pipeline's final model (`release.json` `model_dir`, stamped and through the final steps)
  with the records of the arm it picked. Where the final steps changed the model, their
  record sets the verdict, joints, `lids` and `vlm_flag`. Objaverse rigid is not exported here.
- Other runs, per asset at the release arm (`--arm`; `--fallback-arm prim_release` exports the
  fallback where the release arm fails and it passes): the verdict is
  `criteria.judge_object` on the run's records; the model is the release model (passing
  joints movable, failing ones welded), else the multi-joint model, else the static
  tier's kept model. Nothing is rebuilt or re-tested.
- Each written asset is re-read and compared with its MJCF (`check`: part meshes, UVs,
  URDF placement, joints, mass, textures); problems go to its index row and
  `release.json`. Assets with no kept model get an index row only (`no_record` or
  `failed`).
- Without `--shard`/`--of` the merge runs at the end. A re-run skips assets already
  written, so a killed shard resumes. `export` (like `index`) exits 3 when an object
  errored.
- `verify` and `refine-urdf` records are not exportable (`--source` has no generic
  choice): they hold one record, not a run.
- `--joint-flags`: one asset's `joint_flags.json` (copied as is), or a `.jsonl` index
  with rows `{id, joint_flags}` (`id` = `<source>/<id>`; `null` = no file). With
  `--prior-root` it is not needed: each `<root>/<id>/joint_flags.json` is read. Use the
  `.jsonl` only to override flags for some ids; you write it yourself (no command makes
  it).
- `--render` writes `images/` (`[render]` extra, EGL or OSMesa). Depth is turned onto X
  by default; `--mjcf-world-frame` keeps the MJCF axes.
- `simsure neardup <mode> ...` finds near-duplicate geometry across exports (`describe`,
  `compare`, `refine` for a test set vs a train list; `cloud`, `corpus-pairs`,
  `corpus-refine`, `corpus-count` for the distinct-geometry count).

## Source data (`simsure fetch`)

SimSure-100K does not re-host source files. `simsure fetch <source> [--ids f] [--out D]`
downloads them from each source's own host, then `simsure stage` (or `refine`) builds the
staged layout locally. Set `HF_TOKEN` for gated repos.

| Source | Downloaded from |
|---|---|
| `physxverse` | HF `PhysX-Omni/PhysXVerse` (split zip, ranged reads) |
| `physxmobility` | HF `Caoza/PhysX-Mobility` (`PhysX-Mobility.zip`) |
| `uniphys` | HF `breezexian/UniPhys-40K` |
| `artiverse` | HF `3dlg-hcvc/artiverse` (gated; only the chunks holding `--ids`) |
| `grutopia` | HF `InternRobotics/GRScenes` (ranged reads; no ids = build the catalog) |
| `simready` | HF `nvidia/simready-assets` |
| `palatial` | HF `PalatialSim/palatial-nv-asset-library` (pinned revision) |
| `objaverse_art`, `objaverse_rigid` | HF `allenai/objaverse` GLBs; joints and parts come from our `objaverse_joints` export (`[sources.objaverse] root`) |

The Objaverse joints and parts come from our `objaverse_joints` export, which is **not
public yet**. Without it, `stage` and `refine` cannot build `objaverse_art` or
`objaverse_rigid` assets (`fetch --ids` only downloads the GLBs). The released Objaverse
assets in SimSure-100K are complete as they are. Once the export is out, point
`[sources.objaverse] root` at it.

`generic_urdf` / `generic_mjcf` have nothing to fetch: bring your own files.

## Using an asset

Pick assets in `index.parquet`, download their tars and unpack them (needs `pandas` and
`pyarrow`):

```python
import tarfile
import pandas as pd
from huggingface_hub import hf_hub_download

repo = "3dailab/SimSure-100K"
idx = pd.read_parquet(hf_hub_download(repo, "index.parquet", repo_type="dataset"))
pick = idx[(idx.source == "uniphys") & idx.articulated]
for shard in pick.shard.unique()[:1]:                      # one tar: 0.5-6 GB
    tar = hf_hub_download(repo, shard, repo_type="dataset")
    tarfile.open(tar).extractall("simsure", filter="data")  # simsure/<id>/
```

Then, with `<id>` from the `id` column (for example `uniphys/UP_00016904`):

```bash
python -c "import mujoco; mujoco.MjModel.from_xml_path('simsure/<id>/sim/fixed_main/model.xml')"
simsure verify simsure/<id>/sim/fixed_main/model.xml --prior-dir simsure/<id>/priors --out out
```

`verify` writes `out/<last part of id>.json`. Without `--out` the record goes into the
asset dir (`sim/fixed_main/verify/`).

- `sim/fixed_main/model.xml` is the verified artifact. The URDF is a convenience: it
  cannot express noslip, parent-child contacts, excludes or solver settings
  (`urdf_gaps.json` lists what was dropped), and some assets that pass as MJCF fail when
  loaded from the URDF.
- `verify` tests the model again; `asset.json` `verdict` is the release verdict. Where
  `provenance.friction_stamp` is set, the geom friction was set after that verdict
  ([REFINEMENTS](REFINEMENTS.md#friction-stamp)), so a re-test can differ, most likely
  in I2.
- The USD model carries the same colliders, masses and joints. See [NEWTON](NEWTON.md)
  for how its verdicts compare.

To verify an asset from Hugging Face in Newton (env: [NEWTON](NEWTON.md#install-and-run)):

1. Download the asset's tar file and unpack it, as above; the asset is `simsure/<id>/`.
2. Optional: add the visual meshes with the dataset repo's `scripts/simsure_visuals.py`.
3. `simsure usd simsure/<id>` writes `model.usdc` (and `Textures/` when step 2 ran).
4. `simsure verify --engine newton --usd simsure/<id>/model.usdc --export-dir simsure/<id> --out out/`
