"""Shard driver for `simsure run`: one child process per object (`parallel.run_objects`),
records appended to `<out>/shard_<i>.json`, `--merge` = every shard into
`<out>/per_object.json` (later shard wins per object and arm, `static_run._merge_shards`).
The per-object calls are `static_run._worker` / `dynamic_run._worker`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Callable


def read_ids(path: Path) -> list[str]:
    return [s.strip() for s in Path(path).read_text().splitlines()
            if s.strip() and not s.startswith("#")]


def parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("source")
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--arms", nargs="+", default=["release_v6"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--no-perjoint", action="store_true")
    ap.add_argument("--keep-models", type=Path, default=None)
    # the child side: one object, one process, one JSON
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--result", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--scratch", default=None, help=argparse.SUPPRESS)
    return ap


def merge(out: Path) -> int:
    from simsure.runner.static_run import _merge_shards
    recs = _merge_shards(Path(out))
    tmp = Path(out) / "per_object.json.tmp"
    tmp.write_text(json.dumps(recs, default=float))
    tmp.replace(Path(out) / "per_object.json")
    print(f"{len(recs)} objects -> {Path(out) / 'per_object.json'}")
    return 0


def run(a, *, module: str, worker: Callable[[str, Path], dict], budget_s: float,
        died: Callable[[str, str], dict]) -> int:
    """Child mode (`--one`), merge mode, or the shard loop, over ``a.source``'s release
    (each child gets the source on its command line)."""
    from simsure.sources import base
    with base.activated(a.source):
        return _run(a, module=module, worker=worker, budget_s=budget_s, died=died)


def _run(a, *, module: str, worker: Callable[[str, Path], dict], budget_s: float,
         died: Callable[[str, str], dict]) -> int:
    if a.one:
        rec = worker(a.one, Path(a.scratch or "."))
        Path(a.result).write_text(json.dumps(rec, default=float))
        return 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge(out)
    if a.ids is None:
        raise SystemExit("--ids is required unless --merge")
    items = [o for i, o in enumerate(read_ids(a.ids)) if i % a.of == a.shard]
    scratch = out / "scratch" / f"s{a.shard}"
    scratch.mkdir(parents=True, exist_ok=True)
    dst = out / f"shard_{a.shard:04d}.json"
    print(f"shard {a.shard}/{a.of}: {len(items)} objects, arms={a.arms} -> {dst}", flush=True)
    from simsure.runner import parallel

    def _argv(oid: str, res: str) -> list[str]:
        argv = [a.source, "--one", oid, "--result", res, "--scratch", str(scratch),
                "--out", str(out)]
        if a.no_perjoint:
            argv.append("--no-perjoint")
        if a.keep_models is not None:
            argv += ["--keep-models", str(a.keep_models)]
        return argv + ["--arms", *a.arms]

    t0, recs = time.time(), []
    for i, r in enumerate(parallel.run_objects(items, module=module, argv_for=_argv,
                                               workers=a.workers, timeout_s=budget_s,
                                               fallback=died), 1):
        recs.append(r)
        if i % 3 == 0:
            dst.write_text(json.dumps(recs, default=float))
            print(f"  {i}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    dst.write_text(json.dumps(recs, default=float))
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"{len(recs)} objects in {time.time() - t0:.0f}s -> {dst}")
    return 0
