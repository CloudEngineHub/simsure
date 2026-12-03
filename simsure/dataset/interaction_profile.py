"""Write each released asset's interaction profile into its release folder.

The profiles come from TaskGen's profiler (`sftask.profile`, schema 1.7; TaskGen is coming soon):
one JSON per asset in `<profiles>/<source>.jsonl` (first line a `_header`), key `id` =
`<source>/<object id>`, `path` = the object dir relative to the export it profiled.

    python -m simsure.dataset.interaction_profile --profiles <dir> --kept <kept list> [--go] [--limit N]

Per kept asset dir (one per line in `--kept`): the profile row whose export + `path` is that dir
goes to `<dir>/interaction_profile.json` (written to a temp file, then `os.replace`: a new file,
never through a hardlink). A row profiled on another copy of the asset (e.g. an export with
another frame version) is not used: `*_obj` vectors are in the profiled export's object frame.
Rows: `<profiles>/applied/<tag>.jsonl` (written | missing | other_copy | error).

The release claims only sim-tested grasps. The profiler's geometric guesses
(`DROPPED`) are never written. `NOTES` says what the kept pull / handle fields are. Tested
grasps are released in their own `grasps.json` (the I4 grasp test). `--strip` rewrites the
already-written files of `--kept` with the same rule (no profiles needed).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path
from simsure.core.fileio import atomic_write


#: profiler fields that read as grasp claims but are geometric guesses
DROPPED = ("graspable_width_m", "handle_graspable_default")
NOTES = {"pull": "pull_*: a force applied at pull_point in simulation (no gripper); "
                 "pull_free_* = joint free, pull_welded_* = joint welded",
         "handle": "handle_*: handle geometry measured on the released model, not a grasp",
         "grasps": "no grasp in this file; sim-tested grasps are in grasps.json, where "
                   "a grasp passed"}


def clean(doc: dict) -> dict:
    """`doc` without `DROPPED` profile fields and with `notes`."""
    doc = dict(doc)
    doc["profile"] = {k: v for k, v in (doc.get("profile") or {}).items() if k not in DROPPED}
    doc["notes"] = NOTES
    return doc


def strip(dirs: list[str], go: bool) -> collections.Counter:
    """Apply `clean` to every existing `<dir>/interaction_profile.json`."""
    n = collections.Counter()
    for d in dirs:
        f = Path(d) / "interaction_profile.json"
        try:
            doc = json.loads(f.read_text())
        except FileNotFoundError:
            n["missing"] += 1
            continue
        new = clean(doc)
        if new == doc:
            n["unchanged"] += 1
            continue
        if go:
            atomic_write(Path(d) / "interaction_profile.json", json.dumps(new, indent=1))
        n["stripped"] += 1
    return n


def load(profiles: Path) -> dict[str, dict]:
    """object dir -> profile row (+ the header it came with)."""
    out = {}
    for f in sorted(glob.glob(str(profiles / "*.jsonl"))):
        if Path(f).name.startswith("raw_"):
            continue                    # the as-released baseline models, not ours
        head = None
        for l in open(f):
            r = json.loads(l)
            if r.get("_header"):
                head = r
                continue
            exp = (head or {}).get("options", {}).get("export")
            if not exp or not r.get("path"):
                continue
            for e in ([exp] if isinstance(exp, str) else exp):
                d = str(Path(e) / r["path"])
                out[d] = {"row": r, "header": {k: head.get(k) for k in ("schema_version", "adapter", "source")},
                          "profiles_file": f}
    return out


def _untex(d: str) -> str:
    """`<release>/<object>` with a `_tex` release suffix dropped (grey <-> textured mirror;
    other release names stay their own releases)."""
    root, obj = d.split("/objects/", 1)
    rel = root.rsplit("/", 1)[1]
    return f"{rel[:-4] if rel.endswith('_tex') else rel}/{obj}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profiles")
    ap.add_argument("--strip", action="store_true", help="only clean the files already written")
    ap.add_argument("--kept", required=True, help="one released object dir per line")
    ap.add_argument("--tag", default="kept")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    if a.strip:
        dirs = [l.strip() for l in open(a.kept) if l.strip()][:a.limit]
        print(json.dumps(strip(dirs, a.go)))
        return 0
    if not a.profiles:
        ap.error("--profiles is required unless --strip")
    prof = load(Path(a.profiles))
    by_id = collections.defaultdict(list)
    for d, p in prof.items():
        by_id[p["row"]["id"]].append(d)
    dirs = [l.strip() for l in open(a.kept) if l.strip()][:a.limit]
    log = Path(a.profiles) / "applied" / f"{a.tag}{'' if a.go else '_dry'}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    n = collections.Counter()
    with open(log, "w") as fh:
        for d in dirs:
            rid = d.split("/objects/", 1)[1]
            p = prof.get(d)
            if p is None:
                # a textured copy of a release (`<rel>_tex`) has the same geometry, MJCF
                # and frame as the untextured one: one profile serves both
                p = next((prof[x] for x in by_id.get(rid, []) if _untex(x) == _untex(d)), None)
            rec = {"dir": d, "id": rid}
            if p is None:
                rec["status"] = "other_copy" if by_id.get(rid) else "missing"
                rec["profiled"] = by_id.get(rid)
            else:
                doc = clean({"schema": "sftask AssetProfile", **p["header"], "profiles_file": p["profiles_file"],
                             "frame": "object frame of this folder's asset.json (*_obj vectors); SI units; "
                                      "null = not measured",
                             "profile": p["row"]})
                try:
                    if a.go:
                        atomic_write(Path(d) / "interaction_profile.json", json.dumps(doc, indent=1))
                    rec["status"] = "written"
                except OSError as e:
                    rec["status"], rec["error"] = "error", f"{type(e).__name__}: {e}"
            n[rec["status"]] += 1
            fh.write(json.dumps(rec) + "\n")
    print(json.dumps(n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
