<div align="center">
<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo_dark.png">
  <img alt="SimSure" src="docs/images/logo_light.png" width="360"/>
</picture>
<br/>
<b>Towards Behavior Guarantees for Interactive 3D Assets</b>
<br/><br/>
<a href="https://arxiv.org/pdf/2612.04156"><img alt="Paper" src="docs/images/button_paper.svg"/></a>
<a href="https://arxiv.org/abs/2612.04156"><img alt="arXiv" src="docs/images/button_arxiv.svg"/></a>
<a href="https://sjauhri.github.io/simsure/"><img alt="Website" src="docs/images/button_website.svg"/></a>
<a href="https://huggingface.co/collections/3dailab/simsure"><img alt="Dataset" src="docs/images/button_data.svg"/></a>
<a href="https://youtu.be/LwmY36Y4wng"><img alt="Video" src="docs/images/button_video.svg"/></a>
</p>
</div>

<div align="center">
<img src="docs/images/teaser.jpg" width="1000"/>
</div>

SimSure tests whether a 3D asset behaves correctly in a physics simulator. For example, a
cabinet should stay upright when you pull its door, and a door should not swing open on its
own. Each asset is first assigned a profile (the paper's specification class), which is
rigid or articulated, and standing, unposed or mounted. The profile decides which tests the
asset must pass. When a test fails, SimSure refines the likely cause, such as the
colliders, the mass, the rest pose, or the joint range, direction or friction, and tests
the asset again. We ran SimSure over eight public 3D datasets to build SimSure-100K.

<div align="center">
<img src="docs/images/spec_refine.jpg" width="1000"/>
</div>

This repository has code for:

- **Verifier** (MuJoCo): runs the tests and reports why an asset failed.
  [TESTS](docs/TESTS.md), [PROFILES](docs/PROFILES.md)
- **Refiner**: builds a simulation model from a source asset and applies the refinements.
  [REFINEMENTS](docs/REFINEMENTS.md)
- **Dataset tools**: downloading source assets, batch runs, and the SimSure-100K export.
  [DATASET](docs/DATASET.md), [CONFIG](docs/CONFIG.md)
- **Newton verifier**: the same tests on the USD model in Newton.
  [NEWTON](docs/NEWTON.md)

## Install

Python 3.11+.

```bash
git clone https://github.com/sjauhri/simsure && cd simsure
pip install -e .                 # verifier
pip install -e ".[refine]"       # verifier + refiner
simsure doctor --fetch-wordnet   # check versions, download WordNet
```

To reproduce the released assets exactly, install the pinned versions:

```bash
pip install -e ".[refine,usd,fetch,render,dev]" -c constraints/equivalence.txt
```

Results depend on the MuJoCo version, so MuJoCo is pinned to 3.5.

Optional extras:

| Extra | For |
|---|---|
| `refine` | `refine`, `refine-urdf`, `run`, `finalize` |
| `usd` | the SimReady, Palatial and GRUtopia sources |
| `fetch` | `fetch`, and staging PhysXVerse or GRUtopia assets |
| `render` | images in exports |
| `views` | the four views `prior author` reads (needs a GPU for EGL) |
| `vlm`, `vlm-local` | `prior author` (Anthropic API or a local model) |
| `dev` | tests |

Commands check their extras before they start and name the one that is missing.
Data and cache paths go in a config file: copy `configs/simsure.example.toml`
([CONFIG](docs/CONFIG.md)).

## Quickstart

`examples/` has ten small assets. The two hand-built ones make a quick first test.

Verify an MJCF model:

```bash
simsure verify examples/cabinet_mjcf/cabinet.xml --out out/verify
```

Refine and verify a URDF (`verify` takes MJCF only and refuses a URDF):

```bash
simsure refine-urdf examples/drawer_urdf/drawer.urdf --out out/drawer
```

Both should come out `verified`. The exit code is 0 when the asset is verified and 3 when
it is not.

- `verify` writes its record to `out/verify/cabinet.json`, named after the file. A file
  named `model.xml` is named after its asset dir (`<id>/sim/fixed_main/model.xml` → `<id>`).
  `--oid` sets the name.
- `refine-urdf` runs the same refinement steps as the release and writes the verdict to
  `out/drawer/release.json`.
- The refined model renames links and joints (link `drawer` → bodies `leaf_abstract_1`,
  which holds the joint, and `leaf_abstract_1_m`, which holds the geoms; joint
  `drawer_slide` → `j_target`). `name_map.json` beside the model, and `name_map` in
  `release.json`, map each URDF link and joint to its model names (`null`: welded, or a
  fixed joint; `fixed_joints` lists the fixed ones, whose child link joins its parent's
  body).
- `refine`, `refine-urdf` and `finalize` take minutes per asset. They print one line per
  step on stderr as it starts (`--quiet` turns this off). Stdout keeps only the result.

Verify an asset downloaded from SimSure-100K (a tar unpacks to `<source>/<id>/`):

```bash
simsure verify physxverse/<id>/sim/fixed_main/model.xml --prior-dir physxverse/<id>/priors --out out
```

[examples/README.md](examples/README.md) lists all ten examples: one SimSure-100K model
per profile, and a cabinet before and after refinement.

Refine an asset from one of the source datasets:

```bash
simsure fetch physxverse --ids ids.txt
simsure refine physxverse <id> --out runs/physxverse/<id>
simsure judge runs/physxverse/<id>                                   # final verdict
simsure export runs/physxverse/<id> --source physxverse --out export # dataset format
```

To rebuild a SimSure-100K asset, also pass its priors:
`--prior-dir <asset>/priors --joint-flags <asset>/priors/joint_flags.json`.
Most rebuilds match the released asset. The exceptions are listed in
[REFINEMENTS](docs/REFINEMENTS.md#rebuilding-a-released-asset).

To run many assets, use `run`. It starts one process per asset. Running it again skips
finished ids and retries failed ones.

```bash
simsure run physxverse --ids ids.txt --out runs/physxverse --prior-root <priors> --shard 0 --of 8
simsure export runs/physxverse --source physxverse --out export/physxverse --prior-root <priors>
```

`<priors>/<id>/` holds each asset's prior files and its `joint_flags.json`; `run` and
`export` both read the flags from there.

Apply only the final steps (range rebuild, friction cap, welds, hull merge, lids) to a
model you already have. Hull merge runs only when another step changes the model (or on a
model `simsure refine` just built); when no step applies, `finalize` says "nothing to do"
and writes no model:

```bash
simsure finalize <asset_dir> --source physxverse --id <id> --out runs/final
```

Verify in Newton. `verify` takes an MJCF model (MuJoCo), while `verify --engine newton`
takes the asset's USD model, which `simsure usd` writes from the MJCF. Newton needs its own
environment ([NEWTON](docs/NEWTON.md#install-and-run)).

```bash
simsure usd <asset_dir>                     # <asset_dir>/model.usdc (+ Textures/)
simsure verify --engine newton --usd <asset_dir>/model.usdc --export-dir <asset_dir> --out out/
```

Render a model to one PNG: closed and open (each joint at the far end of its range, or
half way or closed where it would fold onto a part already opened), visual geoms and
colliders. The open tiles show the moving parts' closed place faintly behind them. A
rigid model gets one pose. The object fills about 75% of each tile, at one
scale in all tiles.
Without a display it needs EGL or OSMesa (`MUJOCO_GL=egl` or `osmesa`; it tries both).

```bash
simsure render out/drawer/v8/models/generic_urdf__drawer --out drawer.png
```

That is the final model of the drawer above (`refine-urdf` prints its
`.../sim/fixed_main` dir as `model:`; either path works).
`render` and `verify` take a `model.xml` or a dir holding one (an example, a released
asset, a `refine` out dir). (`out/drawer/model/` is the model from before the final steps.)

`simsure <command> --help` lists every option.

## Using SimSure with coding agents

The `simsure` command works well with coding agents. Every command has `--help`, the exit
code says whether an asset is verified (0) or not (3), and each failed test writes its
reason and readings to the record. To check or repair an asset, point your agent at this
README and [TESTS](docs/TESTS.md), and let it run `simsure verify` and `simsure refine`
until the asset passes.

## SimSure-100K

SimSure-100K holds the verified assets from eight public 3D datasets. The release on
Hugging Face has 106,687, of which 24,652 are articulated. Each asset comes with an MJCF
model for MuJoCo, a URDF, its test results and the priors the refiner used, so
`simsure refine` can rebuild it. The visual meshes stay
with the source datasets, and a script in the dataset repo downloads them and places them
on our assets. Each asset keeps the license of its source dataset.

The 106,687 assets are in two repos:

- [3dailab/SimSure-100K](https://huggingface.co/datasets/3dailab/SimSure-100K): 85,879
  assets, open to everyone.
- [3dailab/SimSure-100K-terms](https://huggingface.co/datasets/3dailab/SimSure-100K-terms):
  20,808 assets from ShapeNet-family datasets and 3D-FUTURE, available after you accept
  their terms.

The file format is described in [DATASET](docs/DATASET.md).

## Repository layout

```
configs/          example config with every key
constraints/      pinned versions (equivalence runs, Newton)
simsure/
  core/           thresholds, profiles, verdicts (no MuJoCo)
  priors/         VLM prior files
  sim/            rollouts and scenes
  verify/mujoco/  static and dynamic tests
  verify/newton/  the same tests in Newton
  refine/         model builder and refinements
  sources/        one adapter per source dataset, plus generic URDF and MJCF;
                  base.py is the registry of what differs per source
  runner/         batch runs
  dataset/        export, index and the USD writer
  render/         `simsure render` and the dataset views
  cli.py          the `simsure` command
docs/             detailed docs
examples/         example assets, one per profile (README.md, NOTICE.md)
tests/
tests/fixtures/   small CC0 / CC BY test objects
```

## Running the tests

```bash
pip install -e ".[refine,dev]"
pytest                    # fast tests; tests marked slow are skipped
pytest --run-slow         # also the slow ones (SIMSURE_RUN_SLOW=1 does the same)
```

The slow tests run full CoACD builds and every example command. Set `MUJOCO_GL=egl` or `osmesa` for the render
tests, or `MUJOCO_GL=disable` to skip them. The Newton tests run in the Newton
environment ([NEWTON](docs/NEWTON.md#tests)).

## Notes

- `verify` on MJCF always runs both the static and the dynamic tests. `--static-only`
  works with `--engine newton` only.
- The grasp test (I4) that produced the released `grasps.json` files is not included yet.
- Rebuilding a released asset does not always give the same model
  ([REFINEMENTS](docs/REFINEMENTS.md#rebuilding-a-released-asset)).
- `simsure fetch` has not been tested against every download host yet. Please open an
  issue if a download fails.
- `run grutopia --ids` only runs ids in the GRUtopia sample we used.
- Results can differ across MuJoCo versions and CPU types
  ([CONFIG](docs/CONFIG.md#reproducibility)).
- Release verdicts come from MuJoCo. Newton agrees on 91% of assets, and on 98% without
  the no-auto-opening test (A3). The remaining differences, and the workarounds we use
  in Newton, are described in [NEWTON](docs/NEWTON.md#notes).

## Coming soon

- TaskGen: robot task generation on SimSure assets.
- Image-to-3D: simulation-ready articulated assets from an image.

## Citation

```bibtex
@article{jauhri2026simsure,
  title         = {SimSure: Towards Behavior Guarantees for Interactive 3D Assets},
  author        = {Jauhri, Snehal and Schmid, Katharina and Nie{\ss}ner, Matthias and Dai, Angela},
  journal       = {arXiv preprint arXiv:2612.04156},
  eprint        = {2612.04156},
  archivePrefix = {arXiv},
  year          = {2026},
  url           = {https://arxiv.org/abs/2612.04156}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). The dataset is not covered by this license. Each asset
keeps the license of its source dataset. The test objects in `tests/fixtures/` keep their
own CC0 / CC BY licenses ([NOTICE](tests/fixtures/NOTICE.md)).
The eight example assets built from upstream models in `examples/` keep their CC BY 4.0
licenses ([NOTICE](examples/NOTICE.md)).
