"""The object verdict and the per-object summary row.

`verdict` (`criteria.judge_object` on one arm's static + dynamic records),
`release_of` (release arm, else the accepted fallback arm) and `summarize` (one summary row
per object, the compacted records + verdicts).
"""
from __future__ import annotations

import math
import statistics

SCHEMA = "corpus_summary/1"


SERIES_MAX = 16


_NUM = (int, float)


def _sig(x: float, n: int = 4) -> float:
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, n - 1 - int(math.floor(math.log10(abs(x)))))


def compact(x):
    """Rounded floats; long numeric lists collapsed to their range. Structure is kept."""
    if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, float):
        return _sig(x)
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        if len(x) > SERIES_MAX and all(isinstance(v, _NUM) and not isinstance(v, bool)
                                       for v in x):
            return {"n": len(x), "min": _sig(float(min(x))), "max": _sig(float(max(x))),
                    "mean": _sig(float(statistics.fmean(x)))}
        return [compact(v) for v in x]
    return str(x)


def _articulated(*recs) -> bool:
    for r in recs:
        if isinstance(r, dict):
            if r.get("articulated") is not None:
                return bool(r["articulated"])
            if str(r.get("profile") or "").startswith("Articulated"):
                return True
    return False


def verdict(static: dict | None, dyn: dict | None) -> dict:
    """`criteria.judge_object`: a multi-joint object with a release block is judged on
    its release model (`model: release`; `articulated` False when it is released
    rigid, tag `joints_failed`)."""
    from simsure.core import criteria
    if static is None:
        # no static record = no built model to release: the export writes `no_record`
        # for it; judging on the dyn tier alone could wrongly count it verified
        return {"tier": "no_record", "accepted": False, "failure": "no_record",
                "reasons": ["no_static_record"], "excused": [],
                "articulated": _articulated(dyn, None), "model": None, "tags": [],
                "ship_tier": "no_record"}
    art = _articulated(dyn, static)
    v = criteria.judge_object(static, dyn, articulated=art)
    rel = criteria.release_block(dyn)
    if rel is not None and "rigid" in rel:
        art = not rel["rigid"]
    return {"tier": v.tier, "accepted": bool(v.accepted), "failure": v.failure,
            "reasons": list(v.failed_all), "excused": list(v.excused), "articulated": art,
            "model": v.model, "tags": list(v.tags), "ship_tier": v.ship_tier}


def strip_release(dyn):
    """The dyn record without its release block (`perjoint.release`)."""
    if not isinstance(dyn, dict) or not isinstance(dyn.get("perjoint"), dict):
        return dyn
    return {**dyn, "perjoint": {k: v for k, v in dyn["perjoint"].items()
                                if k != "release"}}


def per_asset(cell: dict) -> dict:
    """An arm cell's per-asset verdict: `verdict_per_asset` when the arm carries a
    release model, else `verdict` (already per asset)."""
    return cell.get("verdict_per_asset") or cell["verdict"]


_NONE = {"tier": "no_record", "accepted": False, "failure": "no_record",
         "articulated": False}


def release_of(cells: dict, main_arm: str, fallback: str | None = None) -> dict:
    """The object's release verdict: ``main_arm``'s; when that is not accepted and the
    ``fallback`` arm's is (prim_release: box colliders, built only where release_v6
    fails), the fallback's, marked ``fallback_from``. A fallback never replaces an
    accepted main verdict, so it cannot lose a pass."""
    rel = cells.get(main_arm)
    out = {"arm": main_arm, **(rel["verdict"] if rel else _NONE)}
    fb = cells.get(fallback) if fallback else None
    if fb and not out.get("accepted") and fb["verdict"].get("accepted"):
        out = {"arm": fallback, **fb["verdict"], "fallback_from": main_arm,
               "main_failure": out.get("failure")}
    return out


def _split(rec: dict, nested: bool) -> tuple[dict, dict | None]:
    """GRUtopia keeps both tiers in one arm record, rollouts under `dynamic`."""
    if not nested:
        return rec, None
    return {k: v for k, v in rec.items() if k != "dynamic"}, rec.get("dynamic")


def summarize(source: str, static: dict, dyn: dict, *, main_arm: str,
              nested: bool = False, fallback: str | None = None) -> list[dict]:
    """`{oid: record}` per tier (`paths.load_shards` shape) -> one summary row per object."""
    rows = []
    for oid in sorted(set(static) | set(dyn)):
        s, d = static.get(oid) or {}, dyn.get(oid) or {}
        arms_s, arms_d = s.get("arms") or {}, d.get("arms") or {}
        row = {"id": oid, "source": source,
               "static": compact({k: v for k, v in s.items() if k != "arms"}),
               "dyn": compact({k: v for k, v in d.items() if k != "arms"}), "arms": {}}
        shas = set()
        for arm in sorted(set(arms_s) | set(arms_d)):
            sa, da = arms_s.get(arm), arms_d.get(arm)
            if nested and isinstance(sa, dict):
                sa, da = _split(sa, True)
            sa_ = sa if isinstance(sa, dict) else None
            da_ = da if isinstance(da, dict) else None
            cell = {"static": compact(sa), "dyn": compact(da), "verdict": verdict(sa_, da_)}
            from simsure.core.criteria import release_block
            if release_block(da_) is not None:
                cell["verdict_per_asset"] = verdict(sa_, strip_release(da_))
            sha = ((da or {}).get("provenance") or {}).get("git_commit") \
                if isinstance(da, dict) else None
            shas.add(sha)
            row["arms"][arm] = cell
        shas |= {s.get("code_sha"), d.get("code_sha")}
        row["code_sha"] = sorted(x for x in shas if x)
        row["release"] = release_of(row["arms"], main_arm, fallback)
        rows.append(row)
    return rows

