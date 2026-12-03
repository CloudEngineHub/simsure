"""Gate one authored MJCF as authored: canon -> the static + dynamic battery -> the
object verdict (`criteria.judge_object`), with no refinement steps. `simsure verify` runs it.

Writes `<out>/<oid>.json` (static, dynamic, verdict, canon notes, name map, code_sha)
and keeps the canonical model (`ship/`) and any release model under `<out>/work/<oid>/`.

Routing matches the refine pipeline (`refine.multijoint.perjoint_and_a5`): no hinge/slide = rigid; one = the
per-asset battery with A5 `n/a`; two or more = every joint driven with the others locked
(`perjoint.sweep_built`, the refine pipeline's sweep minus its converter build), then the release
model (passing joints free, the rest welded, none = rigid `joints_failed`) gated by
`perjoint.release_gate`, which is what `judge_object` judges.

``arm`` only selects the probe behaviours (`dynamic.probe_kwargs`): `S0` = none, the
model exactly as authored. To re-check a released model, pass the release arm
(`release_v6`) so the drives try both directions, as they did when it was released.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from simsure.core.fileio import atomic_json


def _dynamic(ship: Path, n: int, arm: str, work: Path, oid: str) -> dict:
    from simsure.verify.mujoco import dynamic as dyn
    from simsure.core.readings import a3_class
    from simsure.core.arms import probe_kwargs
    from simsure.verify.mujoco import perjoint
    from simsure.verify.mujoco import release_model as RM
    info = json.loads((ship / "convert_info.json").read_text())
    art = n > 0
    stratum, domain = a3_class(info.get("category"), None, art,
                                   name=info.get("object_name"))
    if n < 2:
        d = dyn.run_asset(ship, art, stratum=stratum, domain=domain,
                          probe_kw=probe_kwargs(arm),
                          profile=dyn.profile_record(ship, info))
        d["articulated"], d["n_articulations"] = art, n
        d["tax_stratum"], d["domain"] = stratum, domain
        d["A5_isolation"] = RM.a5_for_model(ship, art)
        return d
    canon = json.loads((ship / "canon.json").read_text())
    b = {"ship_dir": str(ship.resolve()), "joints": canon["joints"],
         "n_articulations": n, "consistent": True, "selected": "j_target"}
    mj = work / "mj"
    mj.mkdir(parents=True, exist_ok=True)
    (mj / "build.json").write_text(json.dumps(b, indent=1, default=str))
    sweep = perjoint.sweep_built(oid, b, arm, work)
    pj = RM.compact_perjoint(sweep)
    try:
        pj["release"] = perjoint.release_gate(mj, sweep, arm)
    except Exception as e:                                            # noqa: BLE001
        pj["release"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    return {"articulated": True, "n_articulations": n, "perjoint": pj,
            "A5_isolation": sweep.get("A5"), "tax_stratum": stratum, "domain": domain}


def gate_mjcf(mjcf: str | Path, oid: str, out: str | Path, *, prior_dir=None,
              info_from=None, meta: dict | None = None, arm: str = "S0") -> dict:
    """One authored MJCF -> `<out>/<oid>.json`. Never raises for the asset's own faults:
    a model that will not canonicalise or compile is `does_not_load`."""
    from simsure.verify.mujoco import canon
    from simsure.verify.mujoco import multijoint as MJ
    from simsure.core import criteria
    from simsure.sim.records import git_commit
    out = Path(out)
    work = out / "work" / oid
    ship = work / "ship"
    t0 = time.time()
    # TODO(hack): `benchmark` is always False — released verify records carry the field —
    # drop it — once a record schema bump is allowed
    rec: dict = {"object_id": oid, "mjcf": str(mjcf), "arm": arm, "code_sha": git_commit(),
                 "criteria": criteria.qualname(criteria.judge_object), "benchmark": False}
    try:
        c = canon.canonicalise(mjcf, ship, oid, prior_dir=prior_dir, info_from=info_from,
                               meta=meta)
        rec.update(canon_notes=c["canon_notes"], name_map=c["name_map"],
                   n_articulations=c["n_articulations"])
    except canon.CanonError as e:
        rec["static"] = {"outcome": "failed", "error": str(e), "canon_failure": e.kind}
        rec["dynamic"] = None
        # the file never reached the checks: `judge` would read the missing dynamic
        # record as `no_record`, which is the export's "never gated", not this
        rec["verdict"] = criteria.Verdict(False, "failed", "does_not_load",
                                          ["does_not_load"]).as_record()
        rec["seconds"] = round(time.time() - t0, 1)
        atomic_json(out / f"{oid}.json", rec)
        return rec
    try:
        rec["static"] = MJ._static(ship)
    except Exception as e:                                            # noqa: BLE001
        rec["static"] = {"outcome": "failed", "error": f"{type(e).__name__}: {e}"}
    n = c["n_articulations"]
    try:
        rec["dynamic"] = _dynamic(ship, n, arm, work, oid)
    except Exception as e:                                            # noqa: BLE001
        rec["dynamic"] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "articulated": n > 0}
    rec["verdict"] = criteria.judge_object(rec["static"], rec["dynamic"],
                                           articulated=n > 0).as_record()
    rec["seconds"] = round(time.time() - t0, 1)
    atomic_json(out / f"{oid}.json", rec)
    return rec

