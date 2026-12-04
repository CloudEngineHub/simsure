# Configuration

Data roots, caches, budgets and rule switches are set in a TOML file, never in code.
Start from `configs/simsure.example.toml`. Code: `simsure.config` (`Paths`, `RunConfig`,
`V8Config`).

## Where simsure looks

`--config FILE` (sets `$SIMSURE_CONFIG` for that command), else `$SIMSURE_CONFIG`, else
`$XDG_CONFIG_HOME/simsure/simsure.toml` (default `~/.config/simsure/simsure.toml`) when it
exists. With no file, the defaults below and `SIMSURE_*` env apply.

## Where values come from

Read in this order; the first source that sets a key wins:

1. run-time choices of the command being run: the `<source>` argument, `--stage-dir`,
   `--out` (the CLI sets them for that command only, so a key in your `simsure.toml`
   never overrides them)
2. `simsure.toml`
3. `SIMSURE_<SECTION>_<KEY>` environment variables (`SIMSURE_CACHE_HULLS`,
   `SIMSURE_RUN_BUDGETS_DYN_S`, `SIMSURE_SOURCES_GRUTOPIA_CATALOG`; lists comma-separated)

Large data (datasets, hull caches, run outputs) belongs on a large disk. Point the paths
below there.

## `[paths]`

| Key | Meaning |
|---|---|
| `results` | where runs write records and kept models |
| `export` | where `simsure export` writes releases |
| `scratch` | export scratch dir |

## `[cache]`

| Key | Meaning | Default |
|---|---|---|
| `root` | user cache root | `$XDG_CACHE_HOME/simsure`, else `~/.cache/simsure` |
| `hulls` | CoACD hull cache directory (content-addressed by mesh and parameters); `off` = no disk cache | `<root>/hulls` |
| `readonly` | read the cache but never write it (reproducible re-runs) | `false` |
| `write` | second-tier hull cache: new entries go here, and it is read first | none |
| `coacd_memo` | in-memory CoACD memo entries | `256` |

Newton's kernel cache is Warp's, not a simsure key: compiled kernels go to
`~/.cache/warp/<version>` (about 350 MB after a few assets). Set `WARP_CACHE_PATH` to
put it elsewhere ([NEWTON](NEWTON.md#install-and-run)).

## `[priors]`

| Key | Meaning | Default |
|---|---|---|
| `overlay_root` | a directory of prior files that overrides the staged ones per asset, laid out `<root>/<store>/<id>/` (`<store>`: any name, for example the source's; each dir holds `<id>.json`, a copy of the staged record, plus the prior files). Used only when that `<id>.json` matches the staged one; a mismatch is recorded | none |

The VLM backends that write priors (`simsure.priors.author.backends`, `[vlm]` extra) read
three environment variables, not config keys:

| Variable | Meaning | Default |
|---|---|---|
| `SIMSURE_AGENT_MODEL` | the model an agent answered with, recorded in each prior's provenance (`AgentBackend`) | `agent:undeclared` |
| `SIMSURE_VISION_MODEL` | the Anthropic API model (`AnthropicBackend`) | `claude-haiku-4-5-20251001` |
| `SIMSURE_LOCAL_VLM` | the Hugging Face checkpoint of the local VLM (`LocalVLMBackend`) | `Qwen/Qwen3-VL-8B-Instruct` |

The older names `GEOMVLM_AGENT_MODEL`, `PHYSICS_EXP_VISION_MODEL` and
`PHYSICS_EXP_LOCAL_VLM` are still read when the new one is unset.

## `[sources.<name>]`

One table per source: `physxverse`, `physxmobility`, `uniphys`, `artiverse`, `grutopia`,
`simready`, `palatial`, `objaverse`. The generic sources (`verify`, `refine-urdf`) take no table.

| Key | Sources | Meaning |
|---|---|---|
| `root` | artiverse, simready, palatial | where the source's files live (default `<cache root>/<source>`) |
| `parts` | physxverse, grutopia | staged per-part meshes |
| `cache` | physxverse, physxmobility, uniphys, simready, palatial, objaverse | staged-object cache (`off` = stage per run) |
| `keep_zips` | uniphys | keep downloaded archives |
| `archive` | physxmobility | the source archive (zip) |
| `prior_root` | artiverse | per-asset prior dir |
| `results` | grutopia | per-source results root |
| `catalog`, `stage_cache`, `work` | grutopia | catalog file, staging cache (`off` = none), work dir |
| `root` | objaverse | the unpacked joint export (`manifest.jsonl`, `objects/<uid>/`); no default |
| `work` | objaverse | rigid run root (`work/<uid>/pkg_rigid`, `intake/routes.json`); art emit scratch under `export_work/` |
| `glb_cache` | objaverse | source GLBs from `allenai/objaverse` (default `<cache root>/objaverse_glbs`) |

Hugging Face downloads read the standard `HF_TOKEN` (Artiverse is gated: accept its terms on
the Hub first). `simsure fetch` downloads from each source's own host; nothing is re-hosted.

## `[refine]`

Defaults are the release values. Change them only for experiments; a changed value
gives a model that differs from the release.

| Key | Meaning | Default |
|---|---|---|
| `friction_scale` | multiplier on both joint-friction terms | `1.0` |
| `joint_noslip` | write `noslip_iterations` = 10 when the joint-friction repair runs ([REFINEMENTS](REFINEMENTS.md#joint-friction-noslip-rest-clear)) | `true` |
| `rest_clear` | carve leaf-carcass hulls that overlap at rest | `true` |
| `lid_mode` | `joint` or `detached`: which lid form is the main model | `joint` |
| `coacd_budget_s` | CoACD subprocess timeout before the GSD fallback | `60` |

## `[run]`

| Key | Meaning | Default |
|---|---|---|
| `keep_models` | where to keep built models: `release/` (the release model) and `ship/` (the all-joints model) | unset: not kept |
| `code_sha` | code id written into records (tagged `-snapshot`); wins over the git HEAD | the checkout's HEAD, else `simsure-<version>` |
| `budgets.convert_s` | static tier, per asset, when an arm runs CoACD | `3600` |
| `budgets.object_s` | static tier, per asset, without CoACD | `300` |
| `budgets.dyn_s` | dynamic tier, per asset | `max(900, 225 × arms)` |
| `budgets.perjoint_s` | per-joint sweep, per arm; joints not reached are welded with reason "not measured (budget)" | `600` |

Budgets are wall clock, for `refine` and every `run` tier alike. A budget that runs out
writes a `timeout:` record, never silence. Joints welded for budget are visible in
`joints[].verified_reason`. `run --tier release` also kills an asset's process past the
sum of its arms' budgets, `[v8] one_timeout_s` and 900 s (`<run>/<id>/error.json`).

## `[v8]`

Rule switches for the final steps ([REFINEMENTS](REFINEMENTS.md#final-steps)). The defaults
reproduce the released dataset.

| Key | Meaning | Default |
|---|---|---|
| `d5_sources` | sources whose VLM-flagged joints are welded (`vlm_implausible`); elsewhere `vlm_flag` is recorded | `["uniphys"]` |
| `interior_classes` | interior classes routed to weld or repair | `["fused", "handle_only", "panel_no_box", "front_only", "no_interior"]` |
| `repairs` | interior repairs that may be released (`split`, `reseg`) | `[]` |
| `d5_lid_exempt` | a flagged lid that passes the detached test keeps its joint | `false` |
| `lids_unflagged_only` | detach only lids the VLM review did not flag | `true` |
| `keep_released_regressed` | if the final steps make an asset regress, keep the model before them | `true` |
| `one_timeout_s` | the final steps' share of one asset's `run --tier release` budget | `10800` |

Per-asset inputs are files on the command line, not config: `--prior-dir`,
`--joint-flags`.

## Reproducibility

For bit-identical results on one machine: `PYTHONHASHSEED=0`, `OMP_NUM_THREADS=1`, the
pinned versions in `constraints/`, and a warm hull cache with `cache.readonly = true`
(CoACD timeouts then replay from the cache). CoACD runs with `seed=0`; all rollouts are
single-threaded. Results can differ across CPU types.

Without a warm cache, `OMP_NUM_THREADS=1` matters: with several threads, CoACD 1.0.11
can return different hulls from run to run for a part whose hulls it has to merge (the
fridge example's body is one). One thread makes CoACD take about 1.5x as long (36 parts
from the examples and tests: 214 s → 316 s), and a big part about 2x, so raise
`coacd_budget_s` with it or more parts fall back to GSD. The release was built with
several threads.

A CoACD timeout changes the build: the part gets fallback hulls (GSD, or the hulls it
had before a retry), and whether CoACD finishes in time depends on the machine's load.
So two cold builds can differ even with all of the above. Each timeout prints a warning
on stderr and is recorded in `convert_info.json` (`coacd_timeouts` for a first pass,
`notes` for a retry). Only a warm hull cache
with `cache.readonly = true` guarantees identical builds; a larger `coacd_budget_s` makes
timeouts rarer but cannot rule them out.
