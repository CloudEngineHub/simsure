"""`simsure run objaverse_rigid`: the Objaverse-rigid build (`g4_rigid`) over an id list,
sharded. One child process per object (`shards.run`), so each object runs in its own
bounded process.

Per object the record is `g4.json` plus `object_id` (the merge key). Models go
to `<out>/converted/<arm>/<uid>/`; a verified/partial one is copied to
`<keep-models or out/kept>/<uid>/`. The run root is `[sources.objaverse] work`.
"""
from __future__ import annotations

from pathlib import Path

#: per-object wall clock: the build timeout (1,800 s) plus slack for the gates
OBJECT_BUDGET_S = 1800 + 300


def main(argv: list[str] | None = None) -> int:
    from simsure.runner import shards
    from simsure.sim.records import git_commit

    a = shards.parser(__doc__.splitlines()[0]).parse_args(argv)
    if len(a.arms) != 1:
        raise SystemExit("objaverse_rigid builds one arm per run (the product arm)")
    arm = a.arms[0]

    def worker(uid: str, scratch: Path) -> dict:
        from simsure.refine.rigid_package import build as B
        from simsure.sources.objaverse import rigid
        keep = (Path(a.keep_models) if a.keep_models else Path(a.out) / "kept") / uid
        res = B.g4_rigid(uid, rigid.run_root(), Path(a.out) / "converted", arm=arm,
                         keep_dir=keep)
        return {"object_id": uid, "code_sha": git_commit(), **res}

    def died(uid: str, why: str) -> dict:
        return {"object_id": uid, "code_sha": git_commit(), "ok": False, "error": why,
                "worker_died": True}

    return shards.run(a, module="simsure.runner.objaverse_rigid_run", worker=worker,
                      budget_s=OBJECT_BUDGET_S, died=died)


# The shard driver runs each object as `python -m <this module> --one ...`.
if __name__ == "__main__":
    raise SystemExit(main())
