"""Merge an export's shards into `index.jsonl` + `release.json`, and write its README.

    simsure index <export> [<export> ...] [--ids ids.txt] [--out all.jsonl]

The README is generated from release.json, so its counts cannot drift from the data.

A missing shard is reported, not absorbed. A shard that dies before writing leaves no
file, and a merge of the survivors looks identical to a complete run of that size. Given
the id list the export ran on (``ids``), the merge names every id that produced no row.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from simsure.core import criteria
from simsure.core.fileio import atomic_write


def read_shards(rel: Path) -> tuple[dict, list]:
    """({object_id: row}, error rows) from `<rel>/shards/shard_*.jsonl`; a resumed shard's
    later row wins, and an error row for an object that has a row is dropped."""
    rows, errors = {}, []
    for f in sorted((Path(rel) / "shards").glob("shard_*.jsonl")):
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if "error" in r:
                errors.append(r)
            else:
                rows[r["object_id"]] = r          # a resumed shard's later row wins
    return rows, [e for e in errors if e["object_id"] not in rows]


def merge(rel: Path, source: str | None = None, *, ids: Path | None = None,
          release: str | None = None) -> dict:
    """Write `<rel>/index.jsonl`, `release.json` and `README.md`; returns the summary.
    ``source`` defaults to the rows' own `source`; ``release`` to the export dir's name."""
    from simsure.dataset import corpus, readme, v1
    rel = Path(rel)
    rows, errors = read_shards(rel)
    allrows = sorted(rows.values(), key=lambda r: r["object_id"])
    atomic_write(rel / "index.jsonl", "".join(json.dumps(r) + "\n" for r in allrows))
    if source is None:
        srcs = sorted({r.get("source") for r in allrows if r.get("source")})
        source = srcs[0] if len(srcs) == 1 else ",".join(srcs) or None
    release = release or rel.name

    tiers = collections.Counter(r.get("tier") for r in allrows)
    splits = collections.Counter(r.get("split") for r in allrows)
    acc = [r for r in allrows if r.get("accepted")]
    ship = collections.Counter(criteria.row_ship_tier(r) for r in allrows)
    missing = []
    if ids is not None:
        want = {x.strip() for x in Path(ids).read_text().split() if x.strip()}
        missing = sorted(want - {r.get("object_id") for r in allrows} -
                         {e.get("object_id") for e in errors})
    summary = {
        "source": source, "release": release, "format": f"v1 (asset.json schema {v1.SCHEMA_VERSION})", "schema": v1.SCHEMA_VERSION,
        "objects": len(allrows), "with_files": sum(1 for r in rows.values() if r.get("path")),
        "accepted": len(acc),
        "accepted_by_split": dict(collections.Counter(r.get("split") for r in acc)),
        "tiers": dict(tiers), "splits": dict(splits),
        # a rigid fallback is released but never counted as verified
        "ship_tiers": dict(ship),
        "verified_counted": sum(1 for r in allrows if criteria.counts_as_verified(r)),
        "failure_headlines": dict(collections.Counter(
            r.get("failure") for r in allrows if not r.get("accepted")).most_common()),
        "excused": sum(1 for r in allrows if r.get("excused")),
        "joints": {"built": sum(r.get("n_joints_built") or 0 for r in rows.values()),
                   "declared_by_source": sum(r.get("n_joints_declared") or 0 for r in rows.values()),
                   "verified": sum(r.get("n_joints_verified") or 0 for r in rows.values())},
        "textured_objects": sum(1 for r in rows.values() if r.get("textured")),
        "objects_with_check_problems": sum(1 for r in rows.values() if r.get("problems")),
        "check_problems_sample": [f"{r['object_id']}: {r['problems'][0]}"
                                  for r in rows.values() if r.get("problems")][:20],
        "errors": len(errors), "errors_sample": errors[:20],
        "code_shas": dict(collections.Counter(r.get("code_sha") for r in rows.values())),
        "missing_ids": missing, "missing_count": len(missing),
    }
    summary["caveats"] = corpus.caveats(list(rows.values()))
    atomic_write(rel / "release.json", json.dumps(summary, indent=1, default=str))
    atomic_write(rel / "README.md", readme.readme(summary))
    return summary


def combine(exports: list[Path], out: Path) -> int:
    """One JSONL over several merged exports: every `index.jsonl` row plus `export` (the
    export dir it came from; `path` stays relative to it). Returns the row count."""
    n, lines = 0, []
    for e in exports:
        for l in (Path(e) / "index.jsonl").read_text().splitlines():
            if l.strip():
                lines.append(json.dumps({**json.loads(l), "export": str(e)}) + "\n")
                n += 1
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, "".join(lines))
    return n
