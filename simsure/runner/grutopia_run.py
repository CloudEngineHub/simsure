"""The GRScenes corpus run: population x arms through the static and dynamic tiers.

`simsure run grutopia` calls `main`. Per object it stages the USD (`sources.grutopia`),
builds every arm, runs the static profile (`verify.mujoco.profile_run.run_profile`) and the
dynamic tier (`verify.mujoco.dynamic`) on the converted asset dir, and writes one record.
On top it adds sharding, resume, one killable subprocess per object, and the merge summary.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from collections import Counter
from pathlib import Path

from simsure.sources.grutopia import archive as ar
from simsure.sources.grutopia import catalog as cat
from simsure.sources.grutopia.fetch import stage_object

from simsure.sources import _roots  # noqa: E402


def results_root() -> Path:
    """Bulk output (shards, per-object records): `[sources.grutopia] results`, else
    `[paths] results`/grutopia. `simsure run grutopia --out` passes `--results`."""
    return Path(_roots.get("grutopia", "results",
                           (_roots.cfg().paths.results or Path.cwd() / "simsure_results")
                           / "grutopia"))


#: Bump with any change that makes an old shard incomparable: the frame, the mass
#: model, the staged geometry (`fetch.STAGE_VERSION`), or the arm set. 2: joints are
#: staged through body0's world transform (`fetch.STAGE_VERSION` 2).
RUN_VERSION = "v2"


def work_dir(results: Path) -> Path:
    """Scratch: `[sources.grutopia] work`, else `<results>/work/corpus`."""
    return Path(_roots.get("grutopia", "work", Path(results) / "work" / "corpus"))


def resolve_arms(names: list[str]) -> list[str]:
    """The arms as given; each must be a named, custom or prim arm (`core.arms`)."""
    from simsure.core import arms as AR
    for n in names:
        if AR.arm_repairs(n) is None and n not in AR.PRIM_ARMS:
            raise KeyError(f"unknown arm {n!r}; named: {list(AR.NAMED_ARMS)}")
    return list(names)


def run_one(o: cat.Obj, arms: list[str], src: ar._Source, *,
            dynamic_tier: bool, keep: bool, keep_models: Path | None = None,
            perjoint: bool = True, work: Path | None = None,
            keep_root: Path | None = None) -> dict:
    """Stage, build every arm, gate. With ``keep_models``, the release arm's model dir
    (`core.arms.RELEASE_ARM`) is copied to ``<keep_models>/<key>`` when it loaded with
    colliders, before scratch is deleted, so the dataset export reads it instead of
    re-converting. The rule and the copy are `verify.mujoco.static_tier`'s. ``keep_root``:
    where the release arm's `ship` and release models are kept (`release_model.keep_ship`)."""
    from simsure.core import taxonomy
    from simsure.refine.convert import build as CB
    from simsure.verify.mujoco.static_tier import keep_model, keeps_model
    work = Path(work) if work is not None else work_dir(results_root())
    keep_arms: tuple = ()
    if keep_models is not None:
        from simsure.core.arms import keep_subdir, release_arms
        keep_arms = release_arms()    # release + fallback, `_<arm>` dirs
    from simsure.core import profiles
    from simsure.core import profiles as _profiles
    from simsure.verify.mujoco.profile_run import run_profile

    from simsure.sim.records import git_commit
    t_obj = time.time()
    # `code_sha` / `seconds` at the top level, as the PhysX-family runner writes them:
    # the corpus summary reads both.
    rec: dict = {"key": o.key, "oid": o.oid, "category": o.category,
                 "archive": o.archive, "kind": o.kind, "artic": o.artic,
                 "usd_bytes": o.usd_bytes, "code_sha": git_commit(), "arms": {}}
    v = taxonomy.stratum_for(o.category, True)
    rec["stratum"], rec["domain"] = v.stratum, (v.domain or None)

    # A staging failure must not abort the run. An unstageable object (e.g. `no Group
    # Xform carries a mesh`) is a finding to count, not a crash: it is recorded with
    # `outcome: "stage_error"` for every arm and the run continues.
    try:
        root = stage_object(o, work / "stage", src=src)
    except Exception as e:                                           # noqa: BLE001
        rec["stage_error"] = f"{type(e).__name__}: {e}"
        for arm in arms:
            rec["arms"][arm] = {"outcome": "stage_error",
                                "err": rec["stage_error"], "seconds": 0.0}
        return rec

    for arm in arms:
        a: dict = {}
        t = time.time()
        try:
            cv = CB.converter_for(o.oid, arm, work / f"out_{arm}", src_root=root)
            a["n_articulations"] = len(cv.articulations())
            info = cv.run()
            a["outcome"] = "built"
            a.update({
                "name": info.get("name"),
                "scale_m_per_unit": info.get("scale_m_per_unit"),
                "target_joint_type": info.get("target_joint_type"),
                "leaf_volume_frac": info.get("leaf_volume_frac"),
                "leaf_role": info.get("leaf_role"),
                "n_joints_declared": info.get("n_joints_declared"),
                "masses_kg": {k: round(float(x), 4)
                              for k, x in (info.get("masses_kg") or {}).items()},
                "notes": info.get("notes"),
                "repairs": info.get("repairs"),
                "leaf_carve": info.get("leaf_carve"),
                # aspect_err is a TAUTOLOGY on this dataset (they declare a unit, not a
                # dimension). Carried so a reader can see it was 0 by construction, and
                # flagged so no summary quotes it as a scale-fit quality.
                "aspect_err": (info.get("axes") or {}).get("aspect_err"),
                "aspect_err_kind": "none_declared",
            })
            # A crashing static check costs the static verdict, not the arm: one check
            # raising (e.g. G4 with no colliders) must not throw away the build record
            # and the dynamic tier. Same rule as the PhysX-family tier (`gate_error`).
            try:
                prof = run_profile(cv.out)
            except Exception as e:                                   # noqa: BLE001
                prof = {}
                a["gate_error"] = f"{type(e).__name__}: {e}"
                a["gate_tb"] = traceback.format_exc()[-800:]
            gates = prof.get("gates") or {}
            a["profile"] = prof.get("profile")
            # Was this object scored with a real grounding? An absent prior scores as
            # `standing`, which asks a wall tap whether it rests on a floor. Recorded per
            # object so a partial prior run is visible in the records.
            a["grounding_class"] = info.get(_profiles.GROUNDING_KEY)
            a["grounding_source"] = info.get(_profiles.GROUNDING_SOURCE_KEY)
            a["had_prior"] = (root / o.oid / "object_prior.json").exists()
            a["failed_gates"] = sorted(k for k, g in gates.items()
                                       if g.get("status") == "fail")
            # None, not False, when the battery never answered: not scored != failed
            a["static_pass"] = None if "gate_error" in a else not a["failed_gates"]
            a["gates"] = {k: g.get("status") for k, g in gates.items()}
            a["g7"] = profiles.g7_reading(prof)   # G7 re-judges from it
            # where each part's density came from (source / material / prior)
            a["mass_source"] = dict(Counter(
                v.get("from") for v in (info.get("mass_source_parts") or {}).values()))

            # The same call as the PhysX-family tier, per arm, for rigid objects too: rigid
            # objects need G1/G6, and a repair step's A6/A8 options (`probe_kwargs`) must
            # reach the probe.
            if dynamic_tier:
                from simsure.verify.mujoco import dynamic
                from simsure.core.readings import a3_class
                from simsure.core.arms import probe_kwargs
                articulated = bool(info.get("target_joint"))
                tax, dom = a3_class(info.get("category") or o.category,
                                            rec["stratum"], articulated,
                                            name=info.get("object_name"))
                a["dynamic"] = dynamic.run_asset(
                    cv.out, articulated, stratum=tax, domain=dom,
                    probe_kw=probe_kwargs(arm),
                    profile=dynamic.profile_record(cv.out, info))
                a["dynamic"]["articulated"] = articulated
                a["dynamic"]["n_articulations"] = info.get("n_articulations")
                # per joint + A5, the PhysX-family call (`dynamic.run_one`); the staged
                # root reads through the default converter, as `cv` above does
                from simsure.refine import multijoint
                from simsure.sources import base as datasets
                multijoint.perjoint_and_a5(
                    a["dynamic"], o.oid, arm, work / f"perjoint_{arm}" / o.key, root,
                    perjoint=perjoint, keep_as=("grutopia", o.key), keep_root=keep_root,
                    cfor=datasets.spec("grutopia").converter_for)
        except Exception as e:                                       # noqa: BLE001
            a["outcome"] = "error"
            a["err"] = f"{type(e).__name__}: {e}"
            a["tb"] = traceback.format_exc()[-800:]
        a["seconds"] = round(time.time() - t, 1)
        rec["arms"][arm] = a
        # `keeps_model` reads `criteria.loaded(outcome)`, which counts anything but
        # "failed" as loaded -- and this runner says "error". Only a BUILT arm qualifies.
        if (arm in keep_arms and a.get("outcome") == "built" and a.get("name")
                and keeps_model(a)):
            try:
                a["kept_model"] = keep_model(work / f"out_{arm}" / a["name"],
                                             Path(keep_models) / keep_subdir(arm) / o.key)
            except OSError as e:
                a["kept_model_error"] = f"{type(e).__name__}: {e}"
        if not keep:
            # Delete this object's asset dir, never the whole `out_<arm>` tree: the tree
            # is shared, and parallel shards would delete each other's assets under a
            # running gate. Shards also get their own work dir (`[sources.grutopia] work`).
            import shutil
            name = a.get("name")
            if name:
                shutil.rmtree(work / f"out_{arm}" / name, ignore_errors=True)
            shutil.rmtree(work / f"perjoint_{arm}" / o.key, ignore_errors=True)
    rec["seconds"] = round(time.time() - t_obj, 1)
    return rec


def kept_models_dir_or_none(flag: str | None, d: Path) -> Path | None:
    from simsure.verify.mujoco.static_tier import kept_models_dir
    return kept_models_dir(flag, d)


def object_budget_s(arms: list[str]) -> float:
    """Wall-clock budget for one object over `arms`: the PhysX-family rule
    (per-object budget x 1.5 + 900 s for staging)."""
    from simsure.verify.mujoco.static_tier import object_budget_s as per_arm
    return per_arm(tuple(arms)) * 1.5 + 900


def _lost(o: cat.Obj, arms: list[str], why: str) -> dict:
    """The record of an object whose child was killed or died: DATA, not a gap, so
    the shard keeps going and the coverage check counts it as lost."""
    return {"key": o.key, "oid": o.oid, "category": o.category, "archive": o.archive,
            "kind": o.kind, "artic": o.artic, "usd_bytes": o.usd_bytes,
            "worker_died": True, "error": why,
            "arms": {arm: {"outcome": "error", "err": f"budget: {why}"} for arm in arms}}


def _run_isolated(pop: list, arms: list[str], a, keep_dir: Path | None, results: Path):
    """One subprocess per object, killed at `object_budget_s` (as `parallel.run_objects`
    does), so one hung build cannot hold a shard until the wall-time kill."""
    from simsure.runner import parallel
    by_key = {o.key: o for o in pop}
    flags = (["--no-dynamic"] if a.no_dynamic else []) \
        + (["--keep-assets"] if a.keep_assets else []) \
        + (["--no-perjoint"] if a.no_perjoint else [])

    def argv(key: str, dst: str) -> list[str]:
        # `--arms` last: it is nargs="+", so anything after it becomes an arm name
        return ["--one", key, "--result", dst, "--run", a.run, "--key", key,
                "--results", str(results),
                "--keep-models", str(keep_dir) if keep_dir else "none",
                *(["--all-articulated"] if a.all_articulated else []),
                *flags, "--arms", *arms]

    yield from parallel.run_objects(
        [o.key for o in pop], module="simsure.runner.grutopia_run",
        argv_for=argv, workers=1, timeout_s=object_budget_s(arms),
        fallback=lambda key, why: _lost(by_key[key], arms, why))


def summarise(recs: list[dict], arms: list[str]) -> dict:
    """Per arm, and always over a stated denominator."""
    out: dict = {"n_objects": len(recs), "arms": {}, "run_version": RUN_VERSION}
    for arm in arms:
        got = [r["arms"][arm] for r in recs if arm in r.get("arms", {})]
        built = [a for a in got if a.get("outcome") == "built"]
        artic = [a for a in built if a.get("n_articulations")]
        s: dict = {
            "evaluated": len(got),
            "built": len(built),
            "build_rate": round(len(built) / len(got), 4) if got else None,
            "error_kinds": dict(Counter(
                (a.get("err") or "").split(":")[0] for a in got
                if a.get("outcome") == "error")),
            # counted apart from build errors: an object that never staged was never
            # offered to the converter, so folding the two hides which half is at fault
            "stage_errors": sum(1 for a in got if a.get("outcome") == "stage_error"),
            "stage_error_kinds": dict(Counter(
                (a.get("err") or "").split(":")[0] for a in got
                if a.get("outcome") == "stage_error")),
            "articulated": len(artic),
            # a rate is always over what the gate actually evaluated: a built arm whose
            # battery crashed (`gate_error`) is counted apart, never as a fail
            "static_scored": len(scored := [a for a in built
                                            if a.get("static_pass") is not None]),
            "gate_errors": len(built) - len(scored),
            "gate_error_kinds": dict(Counter(
                (a.get("gate_error") or "").split(":")[0] for a in built
                if a.get("gate_error"))),
            "static_pass": sum(1 for a in scored if a["static_pass"]),
            "static_pass_rate": (round(sum(1 for a in scored if a["static_pass"])
                                       / len(scored), 4) if scored else None),
            "failing_gates": dict(Counter(
                g for a in built for g in (a.get("failed_gates") or [])).most_common()),
            "scale_not_metric": sum(
                1 for a in built
                if abs((a.get("scale_m_per_unit") or 0) - 0.01) > 1e-6),
            # A G1/G6 rate is only as good as this: objects with no prior were scored
            # as `standing` whatever they are.
            "with_prior": sum(1 for a in built if a.get("had_prior")),
            "grounding_classes": dict(Counter(
                a.get("grounding_class") for a in built).most_common()),
        }
        dyn = [a["dynamic"] for a in built if a.get("dynamic")]
        if dyn:
            def frac(pred, pool):
                p = [d for d in pool if pred(d) is not None]
                return (round(sum(1 for d in p if pred(d)) / len(p), 4), len(p)) \
                    if p else (None, 0)
            g1 = lambda d: (d.get("G1_floor_settle") or {}).get("rests")   # noqa: E731
            a8 = lambda d: (d.get("A8_free_base") or {}).get("articulates_free")  # noqa: E731
            a6 = lambda d: (d.get("A6_force_probe") or {}).get("articulates")  # noqa: E731
            s["dynamic"] = {"evaluated": len(dyn),
                            "rests": frac(g1, dyn),
                            "articulates_welded_A6": frac(a6, dyn),
                            "articulates_free_A8": frac(a8, dyn)}
        out["arms"][arm] = s
    out["by_category"] = {
        c: len([r for r in recs if r["category"] == c])
        for c in sorted({r["category"] for r in recs})}
    #: A pooled rate over a balanced sample is still not one number: the tiers answer
    #: different questions (articulation / rigid props / mounted architecture). Emitted
    #: per tier so a report cannot accidentally average them.
    out["by_tier"] = {}

    # `.get` rather than `[]`: summarise runs at the END of a long job, and a KeyError
    # there throws away the whole run's numbers over one missing label.
    def _tier(r):
        return f"{r.get('kind', '?')}/{r.get('artic', '?')}"

    for tier in sorted({_tier(r) for r in recs}):
        sel = [r for r in recs if _tier(r) == tier]
        per = {}
        for arm in arms:
            got = [r["arms"][arm] for r in sel if arm in r.get("arms", {})]
            built = [x for x in got if x.get("outcome") == "built"]
            scored = [x for x in built if x.get("static_pass") is not None]
            per[arm] = {
                "evaluated": len(got), "built": len(built),
                "static_scored": len(scored), "gate_errors": len(built) - len(scored),
                "static_pass": sum(1 for x in scored if x["static_pass"]),
                "static_pass_rate": (round(sum(1 for x in scored if x["static_pass"])
                                           / len(scored), 4) if scored else None),
                "articulated": sum(1 for x in built if x.get("n_articulations")),
            }
        out["by_tier"][tier] = {"n": len(sel), "arms": per}
    return out


def _run_dir(name: str, results: Path) -> Path:
    return Path(results) / f"{name}_{RUN_VERSION}"


def main(argv: list[str] | None = None) -> int:
    """The run, under GRUtopia's release (PhysXVerse) whatever `[run] source` says."""
    from simsure.sources import base
    with base.activated("grutopia"):
        return _main(argv)


def _main(argv: list[str] | None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", default=["S0"],
                    help="arm names (`core.arms.arm_repairs`)")
    ap.add_argument("--run", default="corpus")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--of", type=int, default=None)
    ap.add_argument("--no-dynamic", action="store_true")
    ap.add_argument("--keep-assets", action="store_true")
    ap.add_argument("--no-perjoint", action="store_true",
                    help="skip the per-joint sweep (A5 then reads `not_run`)")
    ap.add_argument("--keep-models", default=None,
                    help="keep the release arm's model dir per object here (default "
                         "$SIMSURE_RUN_KEEP_MODELS/<run dir name> when set; 'none' = off)")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--results", type=Path, default=None,
                    help="bulk output root (default `[sources.grutopia] results`)")
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)      # child mode
    ap.add_argument("--result", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="ignore the existing shard file and re-run every object; use "
                         "after a converter change, when a stale record is a different "
                         "measurement under the same object id")
    ap.set_defaults(resume=True)
    ap.add_argument("--category", action="append")
    ap.add_argument("--key", action="append",
                    help="restrict to these object keys; repeatable, or one "
                         "@file.txt holding one key per line. What the fix-"
                         "attribution ladder uses: running 16 arms over the whole "
                         "tier to explain 43 clips is 35x the work for the same "
                         "answer.")
    ap.add_argument("--tier", action="append",
                    help="restrict to a tier, e.g. object/articulated")
    ap.add_argument("--all-articulated", action="store_true",
                    help="every object/articulated uncapped (1,976) instead of the "
                         "balanced sample; per-category rates are then mandatory, "
                         "because trashcan+faucet are 26%% of that tier")
    a = ap.parse_args(argv)

    arms = resolve_arms(a.arms)
    results = a.results or results_root()
    work = work_dir(results)
    d = _run_dir(a.run, results)

    if a.merge:
        # keyed by (key, tier, category): `oid` is reused across categories
        from simsure.runner.records_io import load_shards
        recs = load_shards(
            d, key=lambda r: (r.get("key"), r.get("kind"), r.get("artic"),
                              r.get("category")))
        rows = sorted(recs.values(), key=lambda r: r["key"])
        (d / "per_object.json").write_text(json.dumps(rows, indent=1))
        present = sorted({k for r in rows for k in (r.get("arms") or {})})
        summ = summarise(rows, present)
        (d / "summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ, indent=1))
        print(f"\nmerged {len(rows)} objects from {len(list(d.glob('shard_*.json')))} "
              f"shards -> {d / 'per_object.json'}")
        return 0

    # The default population is the balanced sample, not the raw release: the release
    # is dominated by books and walls/floors, so an uncapped rate is a book-and-wall
    # rate. See `sample.py` for the caps and the reason attached to each.
    if a.all_articulated:
        pop = cat.population()          # every object/articulated, uncapped
    else:
        from simsure.sources.grutopia import sample as smp
        pop = smp.population()
    if a.category:
        pop = [o for o in pop if o.category in set(a.category)]
    if a.key:
        want_k: set[str] = set()
        for k in a.key:
            if k.startswith("@"):
                want_k.update(x.strip() for x in Path(k[1:]).read_text().split()
                              if x.strip())
            else:
                want_k.add(k)
        pop = [o for o in pop if o.key in want_k]
        # A key that matches nothing is a typo or a stale clip list, and silently
        # running a shorter population is how a rate ends up over the wrong one.
        missing = want_k - {o.key for o in pop}
        if missing:
            ap.error(f"{len(missing)} key(s) not in the population, e.g. "
                     f"{sorted(missing)[:3]}")
    if a.tier:
        want = set(a.tier)
        pop = [o for o in pop if f"{o.kind}/{o.artic}" in want]
    if a.limit:
        step = max(1, len(pop) // a.limit)
        pop = pop[::step][:a.limit]
    if a.shard is not None:
        if not a.of:
            ap.error("--shard needs --of")
        pop = [o for i, o in enumerate(pop) if i % a.of == a.shard]

    d.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    if a.one:
        # CHILD: one object, its record written to --result. The parent below runs
        # every object this way so a hung build can be killed (see `_run_isolated`).
        (o,) = [x for x in pop if x.key == a.one]
        r = run_one(o, arms, ar.open_source(o.archive), dynamic_tier=not a.no_dynamic,
                    keep=a.keep_assets,
                    keep_models=kept_models_dir_or_none(a.keep_models, d),
                    perjoint=not a.no_perjoint, work=work,
                    keep_root=_roots.cfg().run.keep_models)
        tmp = Path(a.result).with_suffix(".tmp")
        tmp.write_text(json.dumps(r))
        os.replace(tmp, a.result)
        return 0

    # Resume: the shard file is written after every object, so its records are work
    # already done. Objects whose record covers every requested arm are skipped. On by
    # default; use `--no-resume` after changing the converter, since a stale record is
    # then a different measurement under the same object id.
    tag = "all" if a.shard is None else f"{a.shard:03d}"
    shard_path = d / f"shard_{tag}.json"
    from simsure.verify.mujoco.static_tier import kept_models_dir
    keep_dir = kept_models_dir(a.keep_models, d)
    if keep_dir:
        print(f"keeping release-arm model dirs in {keep_dir}", flush=True)
    recs: list[dict] = []
    if a.resume and shard_path.exists():
        try:
            recs = json.loads(shard_path.read_text())
        except ValueError:
            print(f"{shard_path} is not readable JSON — starting clean", flush=True)
            recs = []
    recorded = {r["key"] for r in recs
                if all(arm in (r.get("arms") or {}) for arm in arms)}
    # Count only the overlap with this population: a run dir shared between two
    # populations holds records this run was never going to do.
    done = recorded & {o.key for o in pop}
    if recorded:
        print(f"resuming: {len(done)} of {len(pop)} in this population already "
              f"recorded ({len(recorded)} records in {shard_path} overall)", flush=True)
    pop = [o for o in pop if o.key not in done]

    print(f"{len(pop)} objects to do x {len(arms)} arms ({', '.join(arms)}), "
          f"dynamic={'off' if a.no_dynamic else 'on'} -> {d}", flush=True)

    t0 = time.time()
    for i, r in enumerate(_run_isolated(pop, arms, a, keep_dir, results), 1):
        recs.append(r)
        st = " ".join(
            f"{arm}:{'E' if v.get('outcome') == 'error' else 'G' if v.get('gate_error') else ('P' if v.get('static_pass') else 'f')}"
            for arm, v in r["arms"].items())
        print(f"[{i}/{len(pop)}] {str(r.get('category')):18} {st}", flush=True)
        # Every object, temp + replace: finished objects are not held in memory until a
        # kill, and a kill mid-write cannot leave a truncated file (`open(w)` empties first).
        tmp = shard_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(recs, indent=1))
        os.replace(tmp, shard_path)
    print(f"\n{len(recs)} objects in {time.time()-t0:.0f}s")
    print(json.dumps(summarise(recs, arms), indent=1))
    return 0


# The shard driver runs each object as `python -m <this module> --one ...`.
if __name__ == "__main__":
    raise SystemExit(main())
