# Changelog

## Unreleased

- **Rest pose** for standing assets is a release step again (`rest_pose`, after the
  carve): a standing asset that does not settle as authored is turned by at most 15° onto
  the first of up to six support faces that rests. Records fill `convert_info.rest_pose`
  and the `rest_*` fields. See [REFINEMENTS](docs/REFINEMENTS.md#rest-pose).
- **Examples**: eight more in `examples/`, ten in all. Six SimSure-100K models cover the
  six profiles, and a bedside cabinet comes as its raw build (fails: colliders overlap)
  and its released model (verified). CC BY 4.0 assets, credited in `examples/NOTICE.md`.
  See [examples/README.md](examples/README.md).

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
- `examples/`: a tiny MJCF cabinet and a tiny URDF drawer for the quickstart.
