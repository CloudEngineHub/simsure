# Newton verifier

The release verdicts come from MuJoCo. The Newton verifier runs the same tests in Newton
and agrees with MuJoCo on most assets ([Validation](#validation), [Notes](#notes)).

The Newton verifier runs the same tests on an asset's **USD** model in
[Newton](https://github.com/newton-physics/newton), through Newton's own USD import and
collision pipeline. Our code never imports `mujoco`, although Newton's solver may run
MuJoCo-Warp inside. Thresholds, pass rules and the verdict are the shared pure functions
in `simsure.core` (`thresholds`, `criteria`), so the rules cannot drift between engines.

Code: `simsure.verify.newton` (`verify.py` entry point, `gates.py` dynamic battery,
`static_usd.py` static tests, `nview.py` MjData-shaped view of the Newton model,
`convex_depth.py` contact depth, `roundtrip.py` the `ModelBuilder` and hull cap). It
shares `simsure.core` and `simsure.sim` with the MuJoCo verifier and never imports
`simsure.verify.mujoco`.

## From Hugging Face to a Newton verdict

1. Download assets from Hugging Face and unpack their tar files ([DATASET](DATASET.md)).
2. Optional: add the visual meshes with the dataset repo's placement script
   (`scripts/simsure_visuals.py`). It writes `sim/fixed_main/model_visual.xml`, and the
   USD then carries the textured visual meshes too.
3. Write the USD model: `simsure usd <asset>` ([Writing the USD model](#writing-the-usd-model)).
4. Verify it: `simsure verify --engine newton --usd <asset>/model.usdc --export-dir <asset> --out out/`.

## Install and run

Newton needs its own env: `mujoco-warp` wants mujoco 3.15, while the MuJoCo release
verifier is pinned to 3.5 (`constraints/equivalence.txt`). Python 3.11 was validated.
`constraints/newton_usd.txt` is the same env plus the USD writer (`simsure usd`); use it
instead of `newton.txt` to do both in one env.

```bash
python -m venv .venv-newton && . .venv-newton/bin/activate
pip install -r constraints/newton.txt   # newton 1.7.0, warp-lang 1.18.0, mujoco(-warp) 3.15.0
pip install --no-deps -e .              # simsure; its mujoco<3.6 pin does not fit this env
simsure verify --engine newton --usd <asset>/model.usdc --export-dir <asset> --out out/
simsure verify --engine newton --usd <asset>/model.usdc --export-dir <asset> --out out/ --static-only
```

- `--usd`: the asset's USD model, with the release welds baked in (`simsure usd`).
- `--export-dir`: the asset's folder: an export with `sim/fixed_main/convert_info.json`,
  or a folder with `convert_info.json` next to `model.xml` (`examples/<name>`). The run
  refuses to judge without it (see Notes).
- `--out`: output dir. The record goes to `<out>/<oid>.json`, where `oid` is the
  export folder's name unless `--oid` is given.
- `--static-only`: only the USD static tests (`static_usd.static_record`), no simulation.
- `--device`: Warp device, default `cpu` (the only one validated).
- `--quiet`: no progress lines. Without it, one line per test group goes to stderr as it
  starts (`[<oid> 1:05] A3 settle`). Stdout keeps only the result line, with or without
  `--quiet`: Warp's banner and per-kernel load lines are off, and on the CPU Warp's "no
  CUDA-capable device" line is dropped. Newton's "Inertia validation corrected N bodies"
  warning is dropped when the only bodies it corrects are the USD writer's massless
  stand-ins (1e-6 kg joint bodies, raised to Newton's inertia floor); any other
  correction still warns.
- Output: one JSON record per asset with the static tests, the dynamic tests and the
  verdict from `criteria.judge` (`verdict.tier`, `verdict.accepted`). Exit code 0 when
  accepted, 3 when not.
- Joint names: the record names joints by their MJCF names (`j_target`, `j_1`), as the
  MuJoCo record does. `native.joint_paths` maps each name to its USD prim path.
- From Python: `simsure.verify.newton.verify.verify(usd, export_dir)` returns the record.
- Warp kernel cache: Warp compiles its kernels once and keeps them in
  `~/.cache/warp/<version>` (about 350 MB after a few assets). Set `WARP_CACHE_PATH`
  to keep them elsewhere.

Runtimes, one asset, Newton 1.7 (MuJoCo `verify` takes 1–30 s on the same assets):

| Asset | CPU (`--device cpu`) | RTX 3090 (`--device cuda:0`) |
|---|---|---|
| rigid | 30–45 s | 100 s (most of it compiling kernels, once) |
| articulated, 1–2 movable joints | 3.5–9 min | 3–4.5 min |
| articulated, 6 movable joints | 8–12 min | 7 min |

Measured on 6 assets (one rigid, five articulated), CPU runs on busy shared nodes. The GPU
gave the same verdicts on these 6 assets, but GPU runs are not validated
([Validation](#validation)). Pascal GPUs (GTX 1080) do not work (Notes).

## Writing the USD model

```bash
pip install -r constraints/newton_usd.txt && pip install --no-deps -e .
simsure usd <asset>                 # writes <asset>/model.usdc (+ <asset>/Textures/)
simsure usd <asset> --out usd/<id>  # somewhere else
```

`simsure usd` (`simsure.dataset.usd`) is the writer that made SimSure-100K's USD models.

- Input: `sim/fixed_main/model_visual.xml` if the placement script wrote it, else
  `sim/fixed_main/model.xml` (colliders only, no `Textures/`). A folder with no
  `sim/fixed_main/` (`examples/<name>`) gives its own `model.xml`. `--mjcf` picks another
  file.
  The release welds are in the MJCF, so the USD has the same joints.
- NVIDIA's [mujoco-usd-converter](https://github.com/newton-physics/mujoco-usd-converter)
  writes the USD. We then author what the MJCF means but the converter leaves out:
  parent-child contact (`physics:collisionEnabled` when the MJCF disables `filterparent`),
  MuJoCo's own joint-limit softness (`mjc:solreflimit`/`solimplimit`), the integrator,
  contype/conaffinity exclusions (`physics:filteredPairs`), and each body's mass,
  inertia, principal axes and CoM from the compiled MJCF.
- Load check: Newton imports the USD; its model must have the MJCF's movable joints,
  colliders and total mass (within 1 %). Exit code 0 when it passes, 3 when not.
  `--no-check` skips it. `--json` prints the record.
- Textures are copies the converter makes, so the output folder is self-contained.
- One difference from the USD models we wrote for the release (Nov 2026): those
  authored body mass properties only on bodies the converter left unmassed, or when the
  load check failed. `simsure usd` authors them on every body, because Newton's
  hull-derived inertia was more than 5 % off on 7 of 97 assets checked. Prims, joints,
  limits and colliders are the same.
- Run it in a fresh process: the converter registers its USD schemas on import, which
  fails once pxr has opened a stage in the same process.

## What runs

| Tests | How |
|---|---|
| A1, A1b, A2, A7, G3, G4, G7, M1, M2, M5 (static) | `static_usd`: pxr for bodies, joint tree, colliders and visuals; Newton's model for mass, CoM and inertia |
| G1, G6, I2, N5 | one floor scene, Newton contacts |
| A3 (+ N1) | welded settle; mount scene when mounted |
| A6b, A8b, per-joint opening | joint-DoF drive, the same torque law |
| A5 | welded; mount scene when mounted |
| G2, S1 | Newton contact pairs; depth from our own convex-convex solver (`convex_depth`) |
| A4 sweep, N6, A6, A8 | recorded (no decider / diagnostic), as on MuJoCo |
| M4 | always `n/a` (see Notes) |

Test pose, profile, target joint, roles and spinners come from the asset's
`convert_info.json` and the Newton model, not from a MuJoCo record.

## Validation

We compared verdicts on 540 assets, 60 from each of 9 groups: the eight datasets, with
Objaverse split into rigid assets and assets with joints we authored. The Newton verdict
equals MuJoCo's on **91.1 %** (492/540), and on **97.6 %** (527/540) without the A3 test.
Excluding A3, the remaining 13 disagreements are I2 friction (6, both directions),
A6b|A8b (5), and G6/G1/N1 (2). Static tests agree except G4 once (see Notes).

Validated on **CPU only**. GPU runs are not validated.

## Notes

All known differences from the MuJoCo verifier:

1. **A3: no noslip.** Newton / MuJoCo-Warp has no noslip solver, so joint friction stays
   soft and parts creep where MuJoCo holds them still. This is most of the remaining
   disagreement (A3 pass in MuJoCo → fail in Newton). Example: `physxverse/004d1e9e…`
   (a turret) is `verified` in MuJoCo. In Newton its joint `j_1` sags 0.149 rad in the
   10 s settle (the bar is 0.087 rad), although its joint friction (9.0 N·m) is larger
   than the gravity torque on it (7.5 N·m). A3 fails (`opens_by_itself`) and the asset is
   `partial`. The thresholds are the same in both engines.
2. **I2: friction model differences**, in both directions. Slip onset on the ramp can
   land on either side of the band where MuJoCo's lands inside.
3. **Newton 1.7 MPR seed bug.** For a thin, slanted convex hull, MPR seeds from the
   hull's local AABB centre, which can lie outside the hull. Two hulls 5 mm apart then
   read as a deep contact (one case: 166 mm). Worked around by re-framing those hulls on
   their principal axes before import (`gates.align_mesh_seeds`; world geometry is
   unchanged). Still present in Newton 1.8.0; reported upstream as
   [newton-physics/newton#5803](https://github.com/newton-physics/newton/issues/5803). Drop the
   workaround once it is fixed.
4. **MPR normal on face-on near-contacts.** When a door hull touches a base hull face-on
   at a µm gap, Newton's MPR can report a small depth along a normal about 67° off. That
   pushes the door back and can jam a hinge (A6b fails where MuJoCo opens it). **Not
   fixed**: a margin would change the geometry.
5. **convexHull CoM and inertia.** Newton computes a `convexHull` collider's unset
   centre of mass and inertia from the *source* mesh; USD and MuJoCo use the hull. We
   author the hull's values on the prim before import (`hull_mass_properties`).
6. **Speculative contacts** (distance > 0) are ignored by the floor readers.
7. **Mesh colliders far from their prim origin are recentred** before import.
8. **CNSTRFULL is estimated** from the contact count; Newton has no constraint-arena
   warning. N1's `unmeasured` case (memory full) is therefore an estimate.
9. **M4 is `n/a` on USD.** M4 is diagnostic, so no verdict changes.
10. **G4 differs on release models.** The MuJoCo reference looks the target joint up by
    the literal name `j_target`; the release model may have welded it, so MuJoCo reports
    `n/a` where `static_usd` runs G4 on the joint the release keeps.
11. **CPU only.** Validation ran on Warp's CPU device. Pascal GPUs (GTX 1080) cannot
    compile the contact conversion kernel. C MuJoCo (`use_mujoco_cpu=True`) is refused:
    it ignores Newton's contacts.
12. **Needs the export's `convert_info.json`.** `verify` raises if it is missing instead
    of judging under a default profile.

## Tests

```bash
python -m pytest tests/test_newton_*.py      # in the Newton env above
```

The acceptance tests run with `mujoco` blocked: any `import mujoco` or MuJoCo C call
from `simsure` fails them (`test_cli_verify_engine_newton_with_mujoco_blocked`,
`test_battery_reads_nothing_from_mujoco`). The `mujoco` package must still be
installed: MuJoCo-Warp, which Newton's solver runs, imports it. With `mujoco` blocked
for every module the solver cannot load, so `test_cli_verify_engine_newton_with_mujoco_blocked`
checks that the command runs and writes its records, not the simulation;
`test_verify_simulates_with_mujoco_refused_to_simsure` refuses
`import mujoco` from `simsure` modules alone and checks the slab is simulated. Some cases use MuJoCo itself as the
reference and skip without it. Without `newton` installed the Newton tests skip.
