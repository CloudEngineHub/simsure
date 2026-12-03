"""The composite release pipeline, one asset: `simsure refine <source> <id> --arm release`.

Steps, per asset:

1. **release_v6**: build, static tier, dynamic tier with the per-joint sweep and the
   multi-joint release model.
2. **prim_release** fallback: built only when release_v6 is not accepted. The release
   verdict is `verdict.release_of(cells, "release_v6", fallback="prim_release")`, so a
   fallback never replaces a pass.
3. **released model** of the picked arm: the multi-joint release model, else the kept
   model, else the static tier's kept model.
4. **friction stamp**: per-material geom friction (the `friction` repair of release_v7)
   stamped on that model, after verification (it flipped no verdict on 200 assets).
5. **final steps** (`refine.finalize.apply_one`, ``fresh``; records call them `v8`) on the
   stamped model, only for an accepted asset. The model was just built by the current
   converter, so the range rebuild is skipped and the friction cap finds nothing.
   Interior, D5 and lids are planned on the model. The hull merge always runs. An asset
   the final steps regress keeps the stamped model (`keep_released`).

Objaverse rigid has its own pipeline (:func:`run_rigid`): no fallback arm, no stamp, no
final steps.

Staging, building and verifying an arm need the source registry (a higher layer), so the
caller passes a :class:`Backend` (`runner.release_run.SourceBackend`).

Writes under ``out``: `release_v6/`, `prim_release/` (the arm runs), `model/` (the
stamped model), `v8/` (`apply_one`'s tree), `v8_record.json`, and `release.json` (the
summary, returned): `arm`, `verdict`, `model_dir` (the final model), `steps`, `stage_dir`.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Callable, Protocol

from simsure.core.arms import FALLBACK_ARMS, RELEASE_ARM
from simsure.core import progress
from simsure.core.fileio import atomic_json

FALLBACK_ARM, = FALLBACK_ARMS
#: the note `convert_info.friction_stamp.rung` carries
STAMP_RUNG = "release_v7 friction (stamped after verification)"


class Backend(Protocol):
    """What the pipeline needs from the source registry, for one asset."""

    source: str
    oid: str
    #: the source's release models carry the friction stamp (`sources.base.SourceSpec`)
    stamped: bool
    #: the stage root (`--stage-dir`, holds `<oid>/`) or None; `release.json` records it so
    #: the export reads the source joints from it
    stage_dir: Path | None

    def refine_arm(self, arm: str, out: Path, *, static_only: bool = False
                   ) -> tuple[dict | None, dict | None, dict]:
        """Build + verify one arm into ``out``: (static arm record, dynamic arm record,
        summary row of `verdict.summarize`)."""

    def converter(self, arm: str, work: Path) -> Any:
        """The asset's Converter at ``arm``, constructed only (the friction stamp)."""

    def rebuild_stage(self, source: str, object_id: str, scratch: Path) -> tuple:
        """(src_root, oid, converter_for) for the range rebuild of the final steps."""


def shipped_model(sa: dict | None, da: dict | None) -> tuple[Path | None, str]:
    """(model dir, what it is) an arm releases: a multi-joint asset's release model
    (`perjoint.release.model_dir`), else its kept all-joints `ship/` model, else the static
    tier's kept model."""
    from simsure.core import criteria
    rel = criteria.release_block(da)
    if rel is not None:
        md = rel.get("model_dir")
        if md and (Path(md) / "model.xml").is_file():
            return Path(md), ("rigid: every joint welded (joints_failed)" if rel.get("rigid")
                              else "release model")
        return None, f"release model missing ({rel.get('error') or md})"
    pj = da.get("perjoint") if isinstance(da, dict) else None
    ship = pj.get("kept_ship") if isinstance(pj, dict) else None
    if ship and (Path(ship) / "ship" / "model.xml").is_file():
        return Path(ship) / "ship", "every joint movable (multi-joint ship model)"
    km = (sa or {}).get("kept_model")
    if km and (Path(km) / "model.xml").is_file():
        return Path(km), "kept model"
    return None, f"no kept model ({(sa or {}).get('kept_model_error') or (sa or {}).get('error')})"


def _materialize(src: Path, dst: Path) -> Path:
    """A standalone copy (symlinked `meshes/` followed: a kept release model links its
    `ship/` model's meshes)."""
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, symlinks=False)
    return dst


def run(backend: Backend, out: Path, *, joint_flags: Path | None = None,
        static_only: bool = False, run_label: str | None = None) -> dict:
    """Steps 1-5 (module doc) for ``backend``'s asset. Returns the `release.json` row."""
    from simsure.core import verdict
    from simsure.refine import finalize, friction
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src, oid = backend.source, backend.oid
    rec: dict = {"source": src, "id": oid, "steps": [],
                 "stage_dir": str(Path(backend.stage_dir).resolve())
                 if backend.stage_dir else None}
    cells, recs = {}, {}
    for arm in (RELEASE_ARM, FALLBACK_ARM):
        if arm == FALLBACK_ARM and (cells[RELEASE_ARM].get("verdict") or {}).get("accepted"):
            break
        sa, da, row = backend.refine_arm(arm, out / arm, static_only=static_only)
        cells[arm] = (row.get("arms") or {}).get(arm) or {}
        recs[arm] = (sa, da)
        rec["steps"].append(arm)
    rel = verdict.release_of({a: c for a, c in cells.items() if c.get("verdict")},
                             RELEASE_ARM, FALLBACK_ARM)
    rec["arm"], rec["verdict"] = rel["arm"], rel
    sa, da = recs.get(rel["arm"], (None, None))
    md, what = shipped_model(sa, da)
    rec["model_from"] = {"dir": str(md) if md else None, "what": what}
    if md is None:
        rec.update(outcome="no_model", model_dir=None, seconds=round(time.time() - t0, 1))
        atomic_json(out / "release.json", rec)
        return rec
    model = _materialize(md, out / "model")
    final = model
    if backend.stamped:
        work = out / "work_stamp"
        progress.step("friction stamp")
        try:
            conv = backend.converter("release_v7", work)
            rec["friction_stamp"] = friction.stamp_dir(model, conv, STAMP_RUNG)
            rec["steps"].append("friction_stamp")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    if static_only or not rel.get("accepted"):
        rec["v8"] = {"skipped": "static tier only" if static_only else "not accepted"}
    else:
        progress.step("final steps: plan")
        e = finalize.entry_for(model, src, oid, joint_flags=joint_flags, arm=rel["arm"],
                         old={"ship_tier": rel.get("ship_tier"), "accepted": rel.get("accepted"),
                              "failure": rel.get("failure"),
                              "profile": (sa or {}).get("profile"), "failed_gates": None},
                         prov_model_dir=md, fresh=True)
        r = finalize.apply_one(e, out / "v8", stage=backend.rebuild_stage,
                         **({"run": run_label} if run_label else {}))
        rec["steps"].append("v8")
        rec["v8"] = {k: r.get(k) for k in ("outcome", "steps", "welded", "new_verdict",
                                           "verdict_change", "change_kind", "error")}
        if r.get("outcome") == "done":
            row = finalize.v8_record(r, e, out / "v8")
            atomic_json(out / "v8_record.json", row)
            rec["v8"]["keep_released"] = row.get("keep_released")
            if not row.get("keep_released"):
                final = Path(row["model_dir"])
                rec["verdict_v8"] = row.get("new_verdict")
    rec.update(outcome="done", model_dir=str(final), seconds=round(time.time() - t0, 1))
    atomic_json(out / "release.json", rec)
    return rec


#: Objaverse rigid (`refine.rigid_package.build.g4_rigid`): release_v7 = release_v6 with
#: the per-material friction repair built in. It is released where it verifies, else
#: release_v6. No stamp (release_v7 carries friction) and no final steps (they act on
#: joints).
RIGID_ARMS = ("release_v7", "release_v6")


def run_rigid(build: Callable[[str, Path], dict], oid: str, out: Path) -> dict:
    """One Objaverse rigid object through :data:`RIGID_ARMS`. ``build(arm, out)`` runs
    g4 at ``arm`` into ``out`` (`runner.refine_one.refine_objaverse_rigid`) and returns
    its record (`release` = the export verdict). Writes `<arm>/`, `model/` and
    `release.json` under ``out``, as :func:`run`."""
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"source": "objaverse_rigid", "id": oid, "steps": []}
    res = None
    for arm in RIGID_ARMS:
        res = build(arm, out / arm)
        rec["steps"].append(arm)
        if (res.get("release") or {}).get("tier") == "verified":
            break
    v = dict(res.get("release") or {})
    rec["arm"], rec["verdict"] = res.get("arm") or rec["steps"][-1], v
    md = res.get("ship_dir") or (res.get("result") or {}).get("dir")
    ok = bool(res.get("ok") and md and (Path(md) / "model.xml").is_file())
    rec["model_from"] = {"dir": md if ok else None,
                         "what": "g4 model" if ok else f"no model ({res.get('why') or (res.get('result') or {}).get('err')})"}
    rec["v8"] = {"skipped": "objaverse_rigid: no v8 step"}
    if not ok:
        rec.update(outcome="no_model", model_dir=None, seconds=round(time.time() - t0, 1))
    else:
        model = _materialize(Path(md), out / "model")
        rec.update(outcome="done", model_dir=str(model), seconds=round(time.time() - t0, 1))
    atomic_json(out / "release.json", rec)
    return rec
