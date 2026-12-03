"""Read run records: shards merged per object (`load_shards`), several runs of one tier
unioned (`load`), and the static and dynamic records of a run dir (`load_run`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


#: Top-level keys of a whole-record failure (worker died, budget, exception).
_RECORD_FAILURE_KEYS = ("error", "worker_died", "budget_exceeded", "traceback")


def merge_record(cur: dict, r: dict) -> dict:
    """`r` (later) over `cur`: top-level fields from `r`, `arms` unioned key by key.

    A clean later record clears the whole-record failure of an earlier one, so a crash
    that a top-up re-ran cleanly does not read as errored."""
    if "error" not in r:
        cur = {k: v for k, v in cur.items() if k not in _RECORD_FAILURE_KEYS}
    # provenance is the later record's: one with no `code_sha` must not inherit the
    # earlier run's
    cur = {k: v for k, v in cur.items() if k != "code_sha"}
    return {**cur, **r,
            "arms": {**(cur.get("arms") or {}), **(r.get("arms") or {})}}


def load_shards(run: Path, ids: set[str] | None = None, *,
                key=None) -> dict:
    """`{object_id: record}` from a run directory.

    * shard files are read in name order and the later shard wins on every top-level
      field; a later record with no `error` drops an earlier whole-record failure;
    * `arms` is merged key by key, so a top-up that re-ran one arm keeps the others;
    * a directory holding two different ladders, or two releases, is refused: an arm
      letter names a different repair under another ladder order.

    Falls back to `per_object.json` where a run has been merged and its shards cleared.
    `ids` drops other objects before merging. `key` maps a record to its identity
    (default `r["object_id"]`); GRScenes reuses one id across categories, so its runner
    keys on more fields. `ids` filters on whatever `key` returns.
    """
    ident = key or (lambda r: r.get("object_id"))
    d = Path(run)
    if not d.exists():
        raise FileNotFoundError(f"no run directory at {d}")
    shards = sorted(Path(d).glob("shard_*.json"))
    if shards:
        src = (r for f in shards for r in json.loads(f.read_text()))
    else:
        pj = Path(d) / "per_object.json"
        if not pj.exists():
            raise FileNotFoundError(
                f"{d} holds neither shard_*.json nor per_object.json")
        recs = json.loads(pj.read_text())
        src = iter(recs.get("objects") if isinstance(recs, dict) else recs)

    by: dict[str, dict] = {}
    seen_sig: dict[str, tuple] = {}
    conflicts: dict[str, set] = {}
    for r in src:
        oid = ident(r)
        if oid is None or (ids is not None and oid not in ids):
            continue
        for arm, rec in (r.get("arms") or {}).items():
            # isinstance, not `in`: a crashed arm carries the key with a None value.
            if not isinstance(rec, dict) \
                    or not isinstance(rec.get("repairs"), (list, tuple)):
                continue
            order = rec.get("ladder_order")
            # ...and the release: two releases' records of one arm carry the same
            # repairs and order. A record with no `source` is `physxverse`.
            src = rec.get("source") or "physxverse"
            sig = (tuple(rec["repairs"]) + ((f"@{order}",) if order else ())
                   + (f"#{src}",))
            prev = seen_sig.setdefault(arm, sig)
            if prev != sig:
                conflicts.setdefault(arm, {prev}).add(sig)
        cur = by.get(oid)
        if cur is None:
            by[oid] = dict(r)
        else:
            by[oid] = merge_record(cur, r)
    if conflicts:
        detail = "; ".join(
            f"{arm}: " + " vs ".join("+".join(s) or "none" for s in sorted(sigs))
            for arm, sigs in sorted(conflicts.items()))
        raise ValueError(
            f"{d} holds shards from two different ladders and cannot be merged: "
            f"{detail}. An arm letter names a different repair either side of a "
            f"re-lettering, so pooling them would put two experiments under one key.")
    return {k: by[k] for k in sorted(by)}


def load(dirs, key_field: str) -> dict:
    """Load and union several runs of one tier; later runs win per arm."""
    out: dict = {}
    for d in dirs:
        if not Path(d).exists():
            print(f"  missing {d}", file=sys.stderr)
            continue
        print(f"  reading {d}", flush=True)
        recs = load_shards(d, key=lambda r: r.get(key_field))
        for oid, r in recs.items():
            cur = out.get(oid)
            if cur is None:
                out[oid] = r
            else:
                out[oid] = merge_record(cur, r)
    return out


#: one-object record files `simsure refine` writes (GRUtopia: both tiers in `record.json`)
ONE_STATIC, ONE_DYN, ONE_NESTED = "static.json", "dyn.json", "record.json"
#: tier subdirs of a batch run (`simsure run --out <run>/<tier>`; `dyn` = older name)
STATIC_DIRS, DYN_DIRS = ("static",), ("dynamic", "dyn")


def _one(p: Path, key_field: str) -> dict:
    r = json.loads(p.read_text())
    return {r.get(key_field): r}


def load_run(run: Path, *, dyn: list[Path] | None = None,
             key_field: str = "object_id") -> tuple[dict, dict, bool]:
    """(static records, dynamic records, nested) of one run, each `{key: record}`.

    ``run`` is one of:
    - a `simsure refine` out dir: `static.json` (+ `dyn.json`), or GRUtopia's
      `record.json` (both tiers nested: `nested` is True);
    - a batch run: `static/` (+ `dynamic/`), each read by `load_shards` (shards or `per_object.json`);
    - a static run dir itself, with the dynamic run dirs in ``dyn``.
    ``dyn`` adds dynamic run dirs in every case.
    """
    run = Path(run)
    dyn = list(dyn or [])
    if (run / ONE_NESTED).is_file() and not (run / ONE_STATIC).is_file():
        return _one(run / ONE_NESTED, key_field), {}, True
    if (run / ONE_STATIC).is_file():
        st = _one(run / ONE_STATIC, key_field)
        dy = _one(run / ONE_DYN, key_field) if (run / ONE_DYN).is_file() else {}
        if dyn:
            dy = {**dy, **load(dyn, key_field)}
        return st, dy, False
    sdirs = [run / s for s in STATIC_DIRS if (run / s).is_dir()] or [run]
    ddirs = [run / s for s in DYN_DIRS if (run / s).is_dir()] + dyn
    return load(sdirs, key_field), load(ddirs, key_field) if ddirs else {}, False
