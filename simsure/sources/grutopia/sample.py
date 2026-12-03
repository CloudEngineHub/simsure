"""A balanced GRScenes sample: full category coverage, no category allowed to dominate.

Drawing the release as-is would measure its inventory rather than its physics:

* `layout/others` (~34K) is not assets: walls, ground, ceilings, columns, thresholds.
  The gate battery cannot meaningfully stand those on a floor or pull a handle on them.
  Excluded outright, not sampled.
* `book` alone is ~13K objects, more than a quarter of the rigid class; with `pen` and
  `bottle` the top three are 38 % of it. An uncapped rigid rate would be a book rate.
* `other` is the largest label in the release. It is not a category, it is the absence
  of one, so it is capped like everything else and its members' real class has to come
  from the VLM prior, not from the path.

So: cap per category, keep every category. `min(cap, available)` per (tier,
category) means no category is dropped — coverage is complete in the sense that every
label the release uses is represented — while none can dominate a rate.

Within a category the pick is stratified by mesh size, not the first N: `usd_bytes`
spans three orders of magnitude here, and the head of a hash-sorted list is an arbitrary
complexity slice. An even stride over the size-sorted list spans simple to complex, and
is deterministic, so a sample is reproducible without storing a seed.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from simsure.sources.grutopia import catalog as cat

#: Tiers we sample, and the default per-category cap for each. The caps differ because
#: the tiers answer different questions and are not pooled in any rate.
#:
#: 100 for the two object tiers: about 5.7K objects in all. Large articulated categories
#: (trashcan, faucet) sit near 6 % each instead of 26 % combined, and for `object/others`
#: the cap buys depth per prop kind without letting `book` dominate the rate.
#: * `object/articulated` — the articulation experiment.
#: * `object/others` — the rigid control, and a real negative class at this size.
#: * `layout/articulated` — mounted architecture. Kept because cabinets are real
#:   articulated furniture, but see `CATEGORY_CAPS` for windows.
TIER_CAPS: dict[tuple[str, str], int] = {
    ("object", "articulated"): 100,
    ("object", "others"): 100,
    ("layout", "articulated"): 100,
}

#: Per-category overrides, each with a reason. A cap without a reason is a magic number.
CATEGORY_CAPS: dict[str, int] = {
    # A window is a pane in a frame: one hinge, no handle worth pulling, and it is
    # mounted in a wall we do not ship. Hundreds of them would swamp the layout tier for
    # a mechanism we learn nothing new from after a few.
    "window": 25,
    # `other` is the absence of a label, not a category. Kept small until the VLM prior
    # says what its members are; the prior is what turns this into real categories.
    "other": 30,
}

#: Excluded outright, with the reason, rather than being silently absent.
EXCLUDED: dict[str, str] = {
    "layout/others": "building structure (wall/ground/ceiling/column/threshold) — not "
                     "an asset the battery can stand on a floor or actuate",
}


def _cap_for(kind: str, artic: str, category: str) -> int:
    if category in CATEGORY_CAPS:
        return CATEGORY_CAPS[category]
    return TIER_CAPS[(kind, artic)]


def _stratified(objs: list[cat.Obj], n: int) -> list[cat.Obj]:
    """`n` objects spanning the category's mesh-size range, deterministically."""
    if n >= len(objs):
        return sorted(objs, key=lambda o: o.key)
    ordered = sorted(objs, key=lambda o: (o.usd_bytes, o.key))
    step = len(ordered) / n
    picked = [ordered[min(int(i * step), len(ordered) - 1)] for i in range(n)]
    # a stride can repeat when a category is tiny; keep it a set, then top up in order
    out, seen = [], set()
    for o in picked:
        if o.key not in seen:
            seen.add(o.key)
            out.append(o)
    for o in ordered:
        if len(out) >= n:
            break
        if o.key not in seen:
            seen.add(o.key)
            out.append(o)
    return sorted(out, key=lambda o: o.key)


def build(rows: list[cat.Obj] | None = None) -> dict:
    rows = rows if rows is not None else cat.load()
    by: dict[tuple, list[cat.Obj]] = defaultdict(list)
    for o in rows:
        if o.is_empty:
            continue
        if f"{o.kind}/{o.artic}" in EXCLUDED:
            continue
        if (o.kind, o.artic) not in TIER_CAPS:
            continue
        by[(o.kind, o.artic, o.category)].append(o)

    picked: list[cat.Obj] = []
    detail = []
    for (kind, artic, c), objs in sorted(by.items()):
        cap = _cap_for(kind, artic, c)
        sel = _stratified(objs, cap)
        picked += sel
        detail.append({"tier": f"{kind}/{artic}", "category": c,
                       "available": len(objs), "cap": cap, "picked": len(sel),
                       "capped": len(sel) < len(objs)})

    # One row per oid, because the stage cache is keyed by oid.
    #
    # `oid` is not unique in this release: the catalog keys objects by (kind, artic,
    # category, oid) and a few oids appear under more than one of those, with different
    # geometry (the rows differ in size). `fetch.stage_object` caches under
    # `<cache>/<oid>`, so whichever row staged first would serve its geometry to the
    # other: one object measured as another, silently. Keeping the first row per oid
    # means at most one of each pair is measured. `dropped_duplicate_oid` counts them.
    seen: set[str] = set()
    unique, dropped = [], []
    for o in picked:
        if o.oid in seen:
            dropped.append({"oid": o.oid, "tier": f"{o.kind}/{o.artic}",
                            "category": o.category, "usd_bytes": o.usd_bytes})
            continue
        seen.add(o.oid)
        unique.append(o)
    picked = unique

    return {
        "n": len(picked),
        "keys": [o.key for o in picked],
        "dropped_duplicate_oid": dropped,
        "excluded_tiers": EXCLUDED,
        "tier_caps": {f"{k[0]}/{k[1]}": v for k, v in TIER_CAPS.items()},
        "category_caps": CATEGORY_CAPS,
        "per_category": detail,
        "note": "Rates are per TIER. The tiers answer different questions "
                "(articulation, rigid props, mounted architecture) and must never be "
                "pooled into one number. Every category is present at min(cap, "
                "available), so coverage is complete over labels, not over instances.",
    }


def population(sample: dict | None = None,
               rows: list[cat.Obj] | None = None) -> list[cat.Obj]:
    """The sampled objects, as catalog rows — exactly one per key.

    Filtering `rows` by a key set would return two rows for a colliding key, so a shard
    would run the same id twice. First row per key wins, matching `build`.
    """
    rows = rows if rows is not None else cat.load()
    keys = set((sample or build(rows))["keys"])
    out, seen = [], set()
    for o in rows:
        if o.key in keys and o.key not in seen:
            seen.add(o.key)
            out.append(o)
    return out


def report(s: dict) -> str:
    L = [f"balanced sample: {s['n']:,} objects", ""]
    for tier in sorted({d["tier"] for d in s["per_category"]}):
        ds = [d for d in s["per_category"] if d["tier"] == tier]
        tot = sum(d["picked"] for d in ds)
        avail = sum(d["available"] for d in ds)
        L.append(f"== {tier}: {tot:,} of {avail:,} available, "
                 f"{len(ds)} categories ({sum(1 for d in ds if d['capped'])} capped)")
        for d in sorted(ds, key=lambda d: -d["picked"]):
            mark = f"  (capped from {d['available']:,})" if d["capped"] else ""
            L.append(f"   {d['picked']:5,}  {d['category']}{mark}")
        L.append("")
    for k, why in s["excluded_tiers"].items():
        L.append(f"EXCLUDED {k}: {why}")
    return "\n".join(L)
