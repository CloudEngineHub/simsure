"""The `simsure` command line.

Every subcommand is declared here with its full arguments. Implementations import
lazily inside their handler, so `simsure --help` and `simsure doctor` load no engine.
Public names map to the internal arm and step names here only; records keep the
internal names.
"""
from __future__ import annotations

import argparse
import ctypes.util
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import re
import sys
from pathlib import Path

from simsure._version import __version__
from simsure.sources import base as _sources

SOURCES = tuple(_sources.SPECS)
#: `export --source`: a generic asset has no run to export (`verify` / `refine-urdf`
#: write a single record)
EXPORT_SOURCES = tuple(s for s in SOURCES if not s.startswith("generic"))
#: `verify --probes` -> the arm whose probe behaviours the drives use
VERIFY_PROBES = {"authored": "S0", "release": "release_v6"}
NEARDUP_MODES = ("describe", "compare", "refine", "cloud", "corpus-pairs", "corpus-refine",
                 "corpus-count")

#: the env versions the equivalence reference outputs were made with (must match
#: constraints/equivalence.txt; tests check it)
EQUIVALENCE_PINS = {
    "numpy": "2.4.6", "scipy": "1.17.1", "trimesh": "4.12.2", "networkx": "3.6.1",
    "mujoco": "3.5.0", "fast-simplification": "0.1.13", "scikit-image": "0.26.0", "shapely": "2.1.2",
    "pillow": "11.3.0", "nltk": "3.9.4", "coacd": "1.0.11", "manifold3d": "3.5.4",
    "libigl": "2.6.3", "pygltflib": "1.16.5", "usd-core": "26.8", "huggingface_hub": "1.21.0",
    "requests": "2.34.2", "imageio": "2.37.3", "imageio-ffmpeg": "0.6.0", "anthropic": "1.0.0",
    "torch": "2.7.1", "transformers": "5.15.1", "pytest": "9.1.1",
}
#: optional modules doctor reports: (label, import name, extra)
OPTIONAL_MODULES = (
    ("coacd", "coacd", "refine"), ("manifold3d", "manifold3d", "refine"),
    ("libigl", "igl", "refine"), ("usd (pxr)", "pxr", "usd"), ("newton", "newton", "newton env"),
    ("mujoco-usd-converter", "mujoco_usd_converter", "newton env"),
    ("warp", "warp", "newton env"), ("huggingface_hub", "huggingface_hub", "fetch"),
    ("imageio", "imageio", "render"), ("anthropic", "anthropic", "vlm"),
)
#: import names behind each extra a command checks for before it touches an asset
EXTRA_MODULES = {"refine": ("coacd", "manifold3d", "igl"), "usd": ("pxr",),
                 "fetch": ("requests", "huggingface_hub"), "render": ("imageio",),
                 "vlm": ("anthropic",), "vlm-local": ("torch", "transformers")}
#: `prior author --backend` -> the extra it needs (`agent` needs none)
BACKEND_EXTRAS = {"anthropic": ("vlm",), "local": ("vlm-local",)}
#: sources read with pxr, and sources whose staging streams the archive from the Hub
USD_SOURCES = ("simready", "palatial", "grutopia")
STREAMED_SOURCES = ("physxverse", "grutopia")


def _single_arm(value: str) -> str:
    """One built arm: `release_v6`, `prim_release` or `release_v6-<repair>[+<repair>...]`
    (release_v6 with those repairs off). Checked here so a typo fails at the command line,
    not as a failed asset record."""
    from simsure.core import arms
    try:
        ok = value in arms.PRIM_ARMS or (value.partition(arms.ARM_MINUS)[0] == arms.RELEASE_ARM
                                         and arms.arm_repairs(value) is not None)
    except KeyError as e:
        raise argparse.ArgumentTypeError(str(e).strip('"')) from None
    if not ok:
        raise argparse.ArgumentTypeError(
            f"unknown arm {value!r}; expected release_v6, prim_release or "
            "release_v6-<repair>[+<repair>...] (release_v6 with those repairs off)")
    return value


def _count(least: int):
    """An argparse int type: an integer >= ``least`` (`--of`, `--workers`: 1; `--shard`: 0)."""
    def parse(value: str) -> int:
        try:
            n = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from None
        if n < least:
            raise argparse.ArgumentTypeError(f"must be {least} or more, got {n}")
        return n
    return parse


def arm_type(value: str) -> str:
    """`refine --arm`: `release` (the full pipeline) or one built arm (`_single_arm`)."""
    return value if value == "release" else _single_arm(value)


# ---------------------------------------------------------------------------- handlers


def missing_extras(extras) -> list[str]:
    """The extras among ``extras`` with a module that is not installed."""
    return [e for e in dict.fromkeys(extras)
            if any(importlib.util.find_spec(m) is None for m in EXTRA_MODULES[e])]


def _require(cmd: str, *extras: str) -> int:
    """1 with an install hint when an extra is missing, else 0. Checked before any asset
    runs: a missing module must never be recorded as an asset's verdict."""
    missing = missing_extras(extras)
    if missing:
        print(f"simsure {cmd}: needs {' '.join(f'[{e}]' for e in missing)}; install with "
              f"pip install -e \".[{','.join(missing)}]\"", file=sys.stderr)
        return 1
    return 0


def _source_extras(source: str, ids: list[str] | None = ()) -> tuple[str, ...]:
    """Extras ``source`` needs to be read, and to stage ``ids`` (None: not known up
    front). [fetch] only when staging will download: an id not in the local cache."""
    return (("usd",) if source in USD_SOURCES else ()) + \
        (("fetch",) if source in STREAMED_SOURCES and not _all_staged(source, ids) else ())


def _all_staged(source: str, ids: list[str] | None) -> bool:
    """Every id of ``ids`` is already in ``source``'s local stage cache."""
    if ids is None:
        return False
    from simsure.sources import base
    with base.activated(source):
        return all(base.is_staged(source, i) for i in ids)


def _run_ids(path: Path | None) -> list[str] | None:
    """`run --ids` for the extras check; None (not known) without a readable file: the
    runner reports a bad path itself (GRUtopia's `--key @file`)."""
    return _read_ids(path) if path is not None and Path(path).is_file() else None


def _read_ids(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    return [s.strip() for s in Path(path).read_text().splitlines()
            if s.strip() and not s.startswith("#")]


def cmd_fetch(args) -> int:
    from simsure.sources import base
    if args.source.startswith("generic"):
        print(f"simsure fetch: {args.source} has no source to download (bring your own files)",
              file=sys.stderr)
        return 1
    if _require("fetch", "fetch"):
        return 1
    rep = base.fetch(args.source, _read_ids(args.ids), args.out)
    print(json.dumps({k: v for k, v in rep.items() if k != "records"}, indent=1, default=str))
    bad = rep.get("failed") or {k: n for k, n in (rep.get("by_status") or {}).items()
                                if k not in ("fetched", "already_present")}
    return 3 if bad else 0


def cmd_stage(args) -> int:
    if _require("stage", *_source_extras(args.source, args.ids)):
        return 1
    from simsure.sources import base
    failed = 0
    for oid in args.ids:
        try:
            d = base.stage(args.source, oid, args.out)
            print(f"{oid}: {d}")
        except Exception as e:                                       # noqa: BLE001
            failed += 1
            print(f"{oid}: FAILED {type(e).__name__}: {e}", file=sys.stderr)
    return 3 if failed else 0


def _bad_stage_dir(cmd: str, source: str, stage_dir: Path | None, oid: str) -> bool:
    """A `--stage-dir` that does not hold ``oid`` is a usage error, said before any work."""
    if stage_dir is None:
        return False
    why = _sources.stage_dir_problem(source, stage_dir, oid)
    if why:
        print(f"simsure {cmd}: {why}", file=sys.stderr)
    return bool(why)


def cmd_refine(args) -> int:
    src = _sources.spec(args.source)
    if src.rigid and (args.static_only or args.joint_flags is not None):
        print(f"simsure refine {args.source}: builds both tiers; --static-only and "
              "--joint-flags do not apply", file=sys.stderr)
        return 1
    if args.source.startswith("generic"):
        print(f"simsure refine: {args.source} has no id registry; use `simsure refine-urdf` "
              "(URDF) or `simsure verify` (MJCF)", file=sys.stderr)
        return 1
    if _bad_stage_dir("refine", args.source, args.stage_dir, args.id):
        return 1
    if _require("refine", "refine", *_source_extras(
            args.source, [args.id] if args.stage_dir is None else [])):
        return 1
    if src.rigid and args.arm != "release":
        from simsure.runner import refine_one
        res = refine_one.refine_objaverse_rigid(args.id, args.arm, args.out,
                                                stage_dir=args.stage_dir,
                                                prior_dir=args.prior_dir)
        v = res.get("release") or {}
        print(f"{args.id} [{res.get('arm')}]: {v.get('tier')} failure={v.get('failure')} "
              f"-> {args.out}")
        return 0 if v.get("accepted") else 3
    if args.arm == "release":
        from simsure.runner import release_run
        try:
            rec = release_run.release(args.source, args.id, args.out,
                                      static_only=args.static_only, stage_dir=args.stage_dir,
                                      prior_dir=args.prior_dir, joint_flags=args.joint_flags)
        except release_run.NotStaged as e:
            print(f"simsure refine: not staged: {e}", file=sys.stderr)
            return 1
        v = rec.get("verdict_v8") or rec.get("verdict") or {}
        print(f"{args.id} [release: {' -> '.join(rec['steps'])}]: {v.get('ship_tier')} "
              f"failure={v.get('failure')} model={rec.get('model_dir')} -> {args.out}")
        return 0 if v.get("accepted") else 3
    if args.joint_flags is not None:
        print("simsure refine: --joint-flags applies to --arm release only", file=sys.stderr)
        return 1
    from simsure.runner import refine_one
    if src.catalog:
        row = refine_one.refine_grutopia(args.id, args.arm, args.out,
                                         static_only=args.static_only,
                                         stage_dir=args.stage_dir, prior_dir=args.prior_dir)
    else:
        row = refine_one.refine(args.source, args.id, args.arm, args.out,
                                static_only=args.static_only, stage_dir=args.stage_dir,
                                prior_dir=args.prior_dir)
    cell = (row.get("arms") or {}).get(args.arm) or {}
    v = cell.get("verdict") or {}
    print(f"{args.id} [{args.arm}]: {v.get('tier')} failure={v.get('failure')} "
          f"-> {args.out}")
    if not v.get("accepted"):
        _print_build_error(Path(args.out), args.arm)
    return 0 if v.get("accepted") else 3


def _print_reason(rec: dict) -> None:
    """A failed verify / refine-urdf record's load or build error, on stderr."""
    for tier in ("static", "dynamic"):
        why = (rec.get(tier) or {}).get("error")
        if why:
            print(f"  reason ({tier}): {str(why).strip().splitlines()[-1]}", file=sys.stderr)
            return


def _print_build_error(out: Path, arm: str) -> None:
    """The reason a build failed (staging or converter error), from the records under
    ``out``, on stderr: the verdict line alone says only `no_record` / `does_not_load`."""
    for f in (out / "static.json", out / "record.json"):
        if not f.is_file():
            continue
        r = json.loads(f.read_text())
        a = (r.get("arms") or {}).get(arm) or {}
        why = r.get("error") or r.get("stage_error") or a.get("error") or a.get("err")
        if why:
            print(f"  reason: {str(why).strip().splitlines()[-1]}", file=sys.stderr)
            return


def cmd_refine_urdf(args) -> int:
    if _require("refine-urdf", "refine"):
        return 1
    from simsure.sources.generic_urdf.gate import gate_urdf
    copy = None
    if args.prior_dir is not None:
        copy = [str(f) for f in sorted(Path(args.prior_dir).glob("object_*.json"))]
    oid = args.oid or args.urdf.stem
    if args.arm == "release":
        return _refine_urdf_release(args, oid, copy)
    rec = gate_urdf(args.urdf, oid, args.out, sidecar=args.sidecar, arm=args.arm,
                    dynamic_too=not args.static_only, copy_files=copy)
    v = rec["verdict"]
    c = v.get("criteria") or {}
    print(f"{oid} [{rec['arm']}]: {'verified' if v.get('verified') else 'failed'} "
          f"tier={c.get('ship_tier')} failure={c.get('failure')} failed={v.get('failed') or []}")
    out = Path(args.out)
    name = (rec.get("static") or {}).get("name")
    model = out / "work" / rec["arm"] / oid / name / "model.xml" if name else "(not built)"
    print(f"model: {model}\nrecord: {out / rec['arm'] / (oid + '.json')}")
    if rec.get("name_map"):
        print(f"names: {Path(model).parent / 'name_map.json'} (URDF link/joint -> model)")
    if not rec["verdict"].get("verified"):
        _print_reason(rec)
    return 0 if rec["verdict"].get("verified") else 3


def _refine_urdf_release(args, oid: str, copy: list[str] | None) -> int:
    """`refine-urdf --arm release`: stage the URDF (`generic_urdf.to_source`), then the
    release pipeline every dataset asset gets (`refine --arm release`)."""
    from simsure.runner import release_run
    from simsure.sources.generic_urdf.to_source import to_source
    from simsure.sources.generic_urdf.urdf_tree import UnsupportedURDF
    from simsure.core.fileio import atomic_json
    from simsure.sources.generic_urdf import names
    out = Path(args.out)
    try:
        layout = to_source(args.urdf, out / "src", oid, args.sidecar, copy)
    except UnsupportedURDF as e:
        print(f"simsure refine-urdf: unsupported URDF: {e}", file=sys.stderr)
        return 1
    rec = release_run.release("generic_urdf", oid, out, static_only=args.static_only,
                              stage_dir=out / "src")
    md = rec.get("model_dir")
    if md and (Path(md) / "model.xml").is_file():
        # the user's link and joint names -> the final model's (`<model_dir>/name_map.json`)
        rec["name_map"] = names.write(md, layout)
        atomic_json(out / "release.json", rec)
    v = rec.get("verdict_v8") or rec.get("verdict") or {}
    print(f"{oid} [release: {' -> '.join(rec['steps'])}]: {v.get('ship_tier')} "
          f"failure={v.get('failure')}\nmodel: {md}\n"
          f"record: {out / 'release.json'}")
    if rec.get("name_map"):
        print(f"names: {Path(md) / names.FILE} (URDF link/joint -> model)")
    if not v.get("accepted"):
        _print_build_error(out / rec.get("arm", "release_v6"), rec.get("arm", "release_v6"))
    return 0 if v.get("accepted") else 3


#: model file names that say nothing about the asset: `verify` names the record by the
#: dir instead (a released asset: `<id>/sim/fixed_main/model.xml`)
GENERIC_STEMS = ("model", "model_visual", "model_detached", "model_noexclude", "scene")
#: dirs of a model's layout that are not the asset's name: `sim/fixed_main/` of a released
#: asset, `model/` of a `simsure refine` out dir
LAYOUT_DIRS = ("fixed_main", "sim", "model")


#: where a dir keeps its model: an example or a `refine-urdf` model dir, a released asset,
#: a `simsure refine` out dir
MODEL_IN_DIR = ("model.xml", "sim/fixed_main/model.xml", "model/model.xml")


def model_file(cmd: str, path: Path) -> Path | None:
    """``path``, or the model.xml inside a dir (:data:`MODEL_IN_DIR`); None after a
    one-line error when there is none."""
    path = Path(path)
    if path.is_dir():
        hit = next((path / m for m in MODEL_IN_DIR if (path / m).is_file()), None)
        if hit is None:
            print(f"simsure {cmd}: no model in {path} (looked for "
                  f"{', '.join(MODEL_IN_DIR)})", file=sys.stderr)
        return hit
    if not path.is_file():
        print(f"simsure {cmd}: {path} does not exist", file=sys.stderr)
        return None
    return path


def verify_oid(model: Path) -> str:
    """`verify`'s default record id: the file stem (`cabinet.xml` -> `cabinet`), so two
    models in one dir get two records. A generic stem (:data:`GENERIC_STEMS`) is named by
    the first dir up that is not a layout dir: `<id>/sim/fixed_main/model.xml` -> `<id>`."""
    if model.stem not in GENERIC_STEMS:
        return model.stem
    for d in model.resolve().parents:
        if d.name and d.name not in LAYOUT_DIRS:
            return d.name
    return model.stem


def _other_model(rec: Path, model: Path) -> str | None:
    """The model ``rec`` (an existing verify record) was written for, when that is not
    ``model``: a second model with the same record id would overwrite it."""
    try:
        old = json.loads(rec.read_text()).get("mjcf")
    except (OSError, ValueError, AttributeError):
        return None
    if not old:
        return None
    o = Path(old)
    # a relative path was relative to the cwd of that run: same name, now missing = same
    if o.name != model.name or (o.exists() and o.resolve() != model.resolve()):
        return old
    return None


def _is_urdf(path: Path) -> bool:
    """A `.urdf` file, or an XML file whose root element is `<robot>`."""
    if path.suffix.lower() == ".urdf":
        return True
    try:
        import xml.etree.ElementTree as ET
        for _ev, el in ET.iterparse(str(path), events=("start",)):
            return el.tag == "robot"
    except (OSError, ET.ParseError):
        return False
    return False


def cmd_verify(args) -> int:
    if args.engine == "newton":
        if not (args.usd and args.export_dir and args.out):
            print("simsure verify --engine newton needs --usd, --export-dir and --out", file=sys.stderr)
            return 1
        return _verify_newton(args)
    if not args.model:
        print("simsure verify: give <model.xml> (or --engine newton --usd ...)", file=sys.stderr)
        return 1
    if args.static_only:
        print("simsure verify: --static-only is newton-only; the MuJoCo gate runs both tiers",
              file=sys.stderr)
        return 1
    model = model_file("verify", args.model)
    if model is None:
        return 1
    if _is_urdf(model):
        print(f"simsure verify: {model} is a URDF; verify takes an MJCF model. Use "
              f"`simsure refine-urdf {model} --out <dir>` (it builds the model, then verifies it)",
              file=sys.stderr)
        return 1
    from simsure.verify.mujoco.gate_mjcf import gate_mjcf
    oid = args.oid or verify_oid(model)
    out = args.out or model.parent / "verify"
    clash = _other_model(Path(out) / f"{oid}.json", model)
    if clash:
        print(f"simsure verify: {Path(out) / (oid + '.json')} already holds the record of "
              f"{clash}; pass --oid <name> or another --out", file=sys.stderr)
        return 1
    # the prior files, when --prior-dir holds any, win over these fields (`canon`)
    info_from = args.info_from
    if info_from is None and (model.parent / "convert_info.json").is_file():
        info_from = model.parent / "convert_info.json"
    r = gate_mjcf(model, oid, out, prior_dir=args.prior_dir, info_from=info_from,
                  meta={"object_name": args.object_name, "category": args.category},
                  arm=VERIFY_PROBES[args.probes])
    v = r["verdict"]
    print(f"{oid}: {v['tier']} failure={v['failure']} failed={v.get('failed_gates')} "
          f"profile={v.get('profile')} ({r['seconds']} s) -> {Path(out) / (oid + '.json')}")
    if not v.get("accepted"):
        _print_reason(r)
    return 0 if v.get("accepted") else 3


#: `verify --engine newton`: import name -> what to install. pxr = the [usd] extra; newton
#: and warp come from the Newton env (docs/NEWTON.md), not from an extra
NEWTON_MODULES = {"pxr": '[usd] (pip install -e ".[usd]")',
                  "newton": "the Newton env (docs/NEWTON.md#install-and-run)",
                  "warp": "the Newton env (docs/NEWTON.md#install-and-run)"}


def _verify_newton(args) -> int:
    """`verify.newton.verify.verify` (or, with --static-only, the USD static
    record) on one exported USD; writes `<out>/<oid>.json` (oid = the export dir's name)."""
    need = ("pxr",) if args.static_only else tuple(NEWTON_MODULES)
    miss = [m for m in need if importlib.util.find_spec(m) is None]
    if miss:
        how = "; ".join(dict.fromkeys(NEWTON_MODULES[m] for m in miss))
        print(f"simsure verify --engine newton: {', '.join(miss)} not installed; install {how}",
              file=sys.stderr)
        return 1
    from simsure.core import progress
    from simsure.verify.newton import verify as NV
    try:
        NV.export_inputs(args.export_dir)       # profile and support come from it
    except FileNotFoundError as e:
        print(f"simsure verify --engine newton: {e}; --export-dir takes the asset dir "
              f"(an export, or an examples/ dir)", file=sys.stderr)
        return 1
    from simsure.verify.newton import roundtrip
    roundtrip.quiet(args.device)                # stdout: the result line only
    oid = args.oid or Path(args.export_dir).name
    out = Path(args.out) / f"{oid}.json"
    # minutes on the CPU: one line per test group on stderr
    if not args.quiet:
        progress.enable(oid)
    if args.static_only:
        progress.step("static tests")
        from simsure.verify.newton import static_usd
        x = NV.export_inputs(args.export_dir)
        rec = static_usd.static_record(args.usd, x["convert_info"], x["interaction_profile"])
    else:
        rec = NV.verify(args.usd, args.export_dir, device=args.device)
    from simsure.core.fileio import atomic_json
    atomic_json(out, rec)
    if args.static_only:
        print(f"{oid}: static {rec['outcome']} profile={rec['profile']} "
              f"failed={rec['failed_gates']} -> {out}")
        return 0 if not rec["failed_gates"] else 3
    v = rec["verdict"]
    print(f"{oid}: {v['tier']} failure={v['failure']} failed={v.get('failed_gates')} "
          f"profile={v.get('profile')} (newton, {rec['native']['seconds']} s) -> {out}")
    return 0 if v.get("accepted") else 3


def cmd_usd(args) -> int:
    """`dataset.usd.convert`: MJCF -> `model.usdc` + `Textures/` for one asset."""
    need = ["pxr", "mujoco_usd_converter"] + ([] if args.no_check else ["newton", "warp"])
    miss = [m for m in need if importlib.util.find_spec(m) is None]
    if miss:
        print(f"simsure usd: {', '.join(miss)} not installed; run it in the Newton env with "
              f"mujoco-usd-converter (docs/NEWTON.md#writing-the-usd-model)", file=sys.stderr)
        return 1
    from simsure.dataset import usd
    mx = args.mjcf or usd.source_mjcf(args.asset_dir)
    if not Path(mx).is_file():
        d = Path(args.asset_dir)
        where = mx if args.mjcf else f"model.xml in {d} or {d / 'sim' / 'fixed_main'}"
        print(f"simsure usd: no {where}; pass --mjcf <model.xml>", file=sys.stderr)
        return 1
    if not args.no_check:
        from simsure.verify.newton import roundtrip
        roundtrip.quiet("cpu")                  # the load check runs Newton on the CPU
    rec = usd.convert(args.asset_dir, args.out, mjcf=mx, check=not args.no_check)
    if args.json:
        print(json.dumps(rec, indent=1))
    ok = rec.get("load_ok", True)
    print(f"{Path(args.asset_dir).name}: {rec['usd']} from {Path(mx).name} "
          f"({rec['seconds']} s); load check: "
          f"{'skipped' if args.no_check else ('ok' if ok else '; '.join(rec['load_problems']))}")
    return 0 if ok else 3


def cmd_render(args) -> int:
    """`render.snapshot.render`: one PNG, closed and open, visual and colliders."""
    model = model_file("render", args.model)
    if model is None:
        return 1
    from simsure.render import snapshot as S
    gl = S.pick_gl()
    if gl is None:
        print(f"simsure render: {S.no_gl_message()}", file=sys.stderr)
        return 1
    if gl:
        os.environ["MUJOCO_GL"] = gl              # read when mujoco is first imported
    if gl == "egl":
        # Mesa warns once per /dev/dri node it may not open, then renders anyway
        os.environ.setdefault("EGL_LOG_LEVEL", "fatal")
    out = args.out or Path(f"{verify_oid(model)}.png")
    try:
        S.render(model, out, tile=args.size)
    except S.NoGL as e:
        print(f"simsure render: {e}", file=sys.stderr)
        return 1
    except ValueError as e:                     # MuJoCo cannot load the file
        print(f"simsure render: {model} does not load: {str(e).strip()}", file=sys.stderr)
        return 1
    print(out)
    return 0


def cmd_judge(args) -> int:
    from simsure.core import verdict as V
    path, arm = Path(args.record), args.arm
    v = None
    if (path / "release.json").is_file():
        # a `refine --arm release` out dir: the final model's verdict. Where the `refine.finalize`
        # model is released, its re-test judged it; else the picked arm's records are judged here
        rel = json.loads((path / "release.json").read_text())
        arm_dir = path / rel["arm"]
        if rel.get("verdict_v8"):
            v = dict(rel["verdict_v8"])
            v["tier"] = "verified" if str(v.get("ship_tier")).startswith("verified") \
                else v.get("ship_tier")
            v["reasons"] = v.get("failed_all")
        elif not any((arm_dir / f).is_file() for f in ("static.json", "record.json")):
            v = rel["verdict"]                               # Objaverse rigid: g4's verdict
        else:
            path, arm = arm_dir, rel["arm"]
    if v is None:
        v = V.verdict(*_judge_inputs(path, arm))
    if args.json:
        print(json.dumps(v, indent=1, default=str))
    else:
        print(f"{v.get('tier')} accepted={v.get('accepted')} failure={v.get('failure')} "
              f"ship_tier={v.get('ship_tier')} reasons={v.get('reasons')}")
    return 0 if v.get("accepted") else 3


def _flat_record(d: Path) -> Path:
    """The one flat verify / refine-urdf record in ``d`` (`<oid>.json` or
    `<arm>/<oid>.json`)."""
    found = []
    for p in sorted(d.glob("*.json")) + sorted(d.glob("*/*.json")):
        try:
            r = json.loads(p.read_text())
        except ValueError:
            continue
        if isinstance(r, dict) and "static" in r and "arms" not in r:
            found.append(p)
    if len(found) != 1:
        raise SystemExit(f"simsure judge: {d} holds {len(found)} verify/refine-urdf records "
                         f"({', '.join(str(p) for p in found[:5])}); pass the record file")
    return found[0]


def _judge_inputs(path: Path, arm: str | None) -> tuple[dict | None, dict | None]:
    """(static, dynamic) of one arm from: a `simsure verify` / `refine-urdf` record (flat
    `static` + `dynamic`) or the out dir holding one, a `simsure refine` out dir
    (`static.json` + `dyn.json`), or one `static.json` (its `dyn.json` beside it, if any)."""
    if path.is_dir():
        st = path / "static.json"
        if st.is_file():
            path = st
        elif (path / "record.json").is_file():
            path = path / "record.json"                     # grutopia: nested record
        else:
            path = _flat_record(path)
    rec = json.loads(path.read_text())
    if "arms" not in rec:                                    # verify / refine-urdf record
        return rec.get("static"), rec.get("dynamic")
    if path.name == "static.json":
        dy_p = path.with_name("dyn.json")
        dy = json.loads(dy_p.read_text()) if dy_p.is_file() else {}
        arms = rec.get("arms") or {}
        a = arm or (next(iter(arms)) if len(arms) == 1 else None)
        if a is None:
            raise SystemExit(f"simsure judge: several arms {sorted(arms)}; pass --arm")
        return arms.get(a), (dy.get("arms") or {}).get(a)
    from simsure.core import verdict as V                   # nested (grutopia) record
    arms = rec.get("arms") or {}
    a = arm or (next(iter(arms)) if len(arms) == 1 else None)
    if a is None:
        raise SystemExit(f"simsure judge: several arms {sorted(arms)}; pass --arm")
    return V._split(arms.get(a), True)


def cmd_finalize(args) -> int:
    if _sources.spec(args.source).rigid:
        print(f"simsure finalize: {args.source} has no final steps; its release is `simsure "
              f"refine {args.source} <id> --arm release`", file=sys.stderr)
        return 1
    if _bad_stage_dir("finalize", args.source, args.stage_dir, args.id):
        return 1
    if _require("finalize", "refine"):
        return 1
    from simsure.refine.finalize import AlreadyFinalized
    from simsure.runner import release_run
    prior_dir = args.prior_dir
    if prior_dir is None and (Path(args.model_dir) / "priors").is_dir():
        prior_dir = Path(args.model_dir) / "priors"
    try:
        r, row = release_run.v8(args.model_dir, args.source, args.id, args.out,
                                joint_flags=args.joint_flags, prior_dir=prior_dir,
                                stage_dir=args.stage_dir, plan_row=args.plan_row,
                                keep_work=args.keep_work)
    except AlreadyFinalized as e:
        # the steps would stack on their own output; nothing is written
        print(f"simsure finalize: already finalized, nothing to do: {e}. The final steps run "
              "once, on the model `simsure refine` built.", file=sys.stderr)
        return 1
    if r.get("outcome") == "untouched":
        # no step applies; hull merge runs only with another step or on a fresh build
        print(f"{args.id}: nothing to do: no final step applies; the input model stands "
              f"(no model written) -> {Path(args.out) / 'records' / (r['key'] + '.json')}")
        return 0
    nv = (row or {}).get("new_verdict") or r.get("new_verdict") or {}
    print(f"{args.id}: {r.get('outcome')} steps={r.get('steps')} "
          f"{nv.get('ship_tier')} keep_released={(row or {}).get('keep_released')} "
          f"-> {Path(args.out) / 'records' / (r['key'] + '.json')}")
    if r.get("outcome") not in ("done", "untouched"):
        print(f"simsure finalize: {r.get('error')}", file=sys.stderr)
        return 1
    return 0


def cmd_run(args) -> int:
    if args.source.startswith("generic"):
        print(f"simsure run: {args.source} has no id registry; run one file at a time "
              "(`simsure refine-urdf` / `simsure verify`)", file=sys.stderr)
        return 1
    if not args.merge and _require("run", "refine",
                                     *_source_extras(args.source, _run_ids(args.ids))):
        return 1
    if args.tier == "release":
        return _run_release(args)
    if args.prior_root is not None:
        # the static / dynamic tiers stage each asset with its source's own prior files
        # (the source config); they take no per-asset prior dir
        print(f"simsure run --tier {args.tier}: --prior-root applies to --tier release only",
              file=sys.stderr)
        return 1
    args.arms = args.arms or ["release_v6"]
    src = _sources.spec(args.source)
    if src.catalog:
        return _run_grutopia(args)
    if args.out is None:
        from simsure import config
        root = config.load().paths.results
        if root is None:
            print("simsure run: give --out or set [paths] results", file=sys.stderr)
            return 1
        args.out = Path(root) / args.source / args.tier
    argv = [args.source, "--out", str(args.out), "--shard", str(args.shard),
            "--of", str(args.of), "--workers", str(args.workers), "--arms", *args.arms]
    if args.ids is not None:
        argv += ["--ids", str(args.ids)]
    if args.merge:
        argv.append("--merge")
    if args.keep_models is not None:
        argv += ["--keep-models", str(args.keep_models)]
    if src.rigid:
        # one build runs both tiers (`g4_rigid`); --tier does not split it
        from simsure.runner import objaverse_rigid_run
        return objaverse_rigid_run.main(argv)
    if args.tier == "dynamic":
        if args.no_perjoint:
            argv.append("--no-perjoint")
        from simsure.runner import dynamic_run
        return dynamic_run.main(argv)
    from simsure.runner import static_run
    return static_run.main(argv)


def _run_release(args) -> int:
    """`simsure run <source>` (default tier): the release pipeline per asset
    (`runner.release_run.batch`), one `simsure refine --arm release` out dir per id."""
    if args.merge:
        print("simsure run --tier release: nothing to merge; export the run dir",
              file=sys.stderr)
        return 0
    if args.ids is None:
        print("simsure run: give --ids", file=sys.stderr)
        return 1
    if args.arms is not None or args.no_perjoint or args.keep_models is not None:
        print("simsure run --tier release: --arms, --no-perjoint and --keep-models apply "
              "to --tier static/dynamic only", file=sys.stderr)
        return 1
    if args.out is None:
        from simsure import config
        root = config.load().paths.results
        if root is None:
            print("simsure run: give --out or set [paths] results", file=sys.stderr)
            return 1
        args.out = Path(root) / args.source / "release"
    from simsure.runner import release_run
    ids = _read_ids(args.ids)
    return release_run.batch(args.source, ids, args.out, shard=args.shard, of=args.of,
                             prior_root=args.prior_root, workers=args.workers)


def _run_grutopia(args) -> int:
    """`simsure run grutopia` = `runner.grutopia_run` (its own sharding, resume and merge):
    run dir `<--out>/corpus_v2` (default `[sources.grutopia] results`); `--ids` = catalog
    keys of the balanced sample (`--key @file`); `--tier static` = no dynamic tier."""
    if args.workers != 1:
        print("simsure run grutopia: runs one object at a time; --workers ignored",
              file=sys.stderr)
    argv = ["--shard", str(args.shard), "--of", str(args.of)]
    if args.merge:
        argv = ["--merge"]
    if args.out is not None:
        argv += ["--results", str(Path(args.out).resolve())]
    if args.ids is not None:
        argv += ["--key", f"@{args.ids}"]
    if args.tier == "static":
        argv.append("--no-dynamic")
    if args.no_perjoint:
        argv.append("--no-perjoint")
    if args.keep_models is not None:
        argv += ["--keep-models", str(args.keep_models)]
    from simsure.runner import grutopia_run
    return grutopia_run.main(argv + ["--arms", *args.arms])


def cmd_export(args) -> int:
    if getattr(args, "render", False) and _require("export --render", "render"):
        return 1
    from simsure.dataset import corpus, index
    if args.out is None:
        from simsure import config
        root = config.load().paths.export
        if root is None or args.source is None:
            print("simsure export: give --out, or --source with [paths] export set",
                  file=sys.stderr)
            return 1
        args.out = Path(root) / args.source
    if args.check:
        bad = {k: v for k, v in corpus.check_export(args.out).items() if v}
        for k, v in sorted(bad.items()):
            print(f"{k}: {'; '.join(v)}")
        print(f"checked {args.out}: {len(bad)} objects with problems")
        return 3 if bad else 0
    if args.run is None or args.source is None:
        print("simsure export: give <run> and --source (or --check)", file=sys.stderr)
        return 1
    if args.prior_dir is not None and args.prior_root is not None:
        print("simsure export: give --prior-dir (one asset) or --prior-root, not both",
              file=sys.stderr)
        return 1
    rc = corpus.export(args)          # 3: an object errored (a disk stop exits 3 itself)
    if args.of == 1:
        s = index.merge(args.out, args.source)
        print(f"{s['objects']} objects, {s['verified_counted']} verified, "
              f"{s['objects_with_check_problems']} with check problems, {s['errors']} errors "
              f"-> {Path(args.out) / 'index.jsonl'}")
        rc = 3 if s["errors"] else 0                       # as `simsure index`
    return rc


def cmd_index(args) -> int:
    from simsure.dataset import index
    rc = 0
    for e in args.exports:
        s = index.merge(e, ids=args.ids)
        print(f"{e}: {s['objects']} objects, {s['verified_counted']} verified, "
              f"{s['errors']} errors, {s['missing_count']} missing ids")
        if s["missing_count"] or s["errors"]:
            rc = 3
    if args.out is not None:
        print(f"{index.combine(args.exports, args.out)} rows -> {args.out}")
    return rc


def cmd_neardup(args) -> int:
    from simsure.dataset import neardup
    return int(neardup.main([args.mode, *args.args]) or 0)


def cmd_prior_author(args) -> int:
    if _require(f"prior author --backend {args.backend}",
                *BACKEND_EXTRAS.get(args.backend, ())):
        return 1
    from simsure.priors.author import object_prior as OP
    views = Path(args.views)
    if views.is_dir():
        views = views / "views.png"
    if not views.is_file():
        print(f"simsure prior author: no views render at {views} "
              "(python -m simsure.priors.author.views)", file=sys.stderr)
        return 1
    kw = {"oid": args.oid, "parts": args.parts, "backend": args.backend, "force": args.force}
    calls = {
        "prior": lambda: OP.ask(args.asset_dir, views, category=args.category,
                                object_name=args.object_name, **kw),
        "grounding": lambda: OP.ask_grounding(args.asset_dir, views, category=args.category,
                                              object_name=args.object_name, **kw),
        "travel": lambda: OP.ask_travel(args.asset_dir, views, extent_m=args.extent_m, **kw),
    }
    pending = []
    for what in (calls if args.what == "all" else (args.what,)):
        rec = calls[what]()
        print(f"{what}: {'answered' if rec is not None else 'no answer yet'}")
        if rec is None:
            pending.append(what)
    if pending:
        print(f"waiting on {pending}: write the *_answer.json beside the prompt in "
              f"{views.parent} and re-run", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------- doctor


def _dist_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _wordnet_status() -> tuple[bool, str]:
    if importlib.util.find_spec("nltk") is None:
        return False, "nltk not installed"
    import nltk
    for res in ("corpora/wordnet", "corpora/wordnet.zip"):
        try:
            return True, str(nltk.data.find(res))
        except LookupError:
            continue
    return False, "missing (run: simsure doctor --fetch-wordnet)"


def _gl_status() -> dict:
    return {"MUJOCO_GL": os.environ.get("MUJOCO_GL", "(unset)"),
            "EGL": ctypes.util.find_library("EGL") or "not found",
            "OSMesa": ctypes.util.find_library("OSMesa") or "not found"}


def cmd_doctor(args) -> int:
    from simsure import config as C

    if args.fetch_wordnet:
        if importlib.util.find_spec("nltk") is None:
            print("nltk is not installed", file=sys.stderr)
            return 1
        import nltk
        ok = nltk.download("wordnet", download_dir=args.nltk_dir, quiet=True)
        print(f"wordnet download: {'ok' if ok else 'FAILED'}")
        if not ok:
            return 1

    problems = []
    print(f"simsure {__version__}  python {platform.python_version()}  {platform.platform()}")

    print("\npackages (installed / equivalence pin):")
    for name, pin in EQUIVALENCE_PINS.items():
        have = _dist_version(name)
        mark = "ok" if have == pin else ("missing" if have is None else "differs")
        print(f"  {name:16s} {have or '-':12s} {pin:10s} {mark}")
    for base in ("numpy", "scipy", "trimesh", "mujoco", "pillow", "nltk"):
        if _dist_version(base) is None:
            problems.append(f"base dependency {base} missing")

    ok, where = _wordnet_status()
    print(f"\nwordnet: {'ok ' + where if ok else where}")
    if not ok:
        # a note, not a problem: WordNet fills the records' stratum/domain labels only
        print("  note: without it the records' stratum/domain labels come from a keyword "
              "list; no verdict changes")

    print("\noptional modules:")
    for label, mod, extra in OPTIONAL_MODULES:
        found = importlib.util.find_spec(mod) is not None
        print(f"  {label:16s} {'available' if found else 'not installed':14s} [{extra}]")

    print("\nrendering:")
    for k, v in _gl_status().items():
        print(f"  {k:10s} {v}")

    path = C.default_path() if args.config is None else Path(args.config)
    print(f"\nconfig file: {path or '(none: defaults + env)'}")
    try:
        cfg = C.load(args.config)
    except C.ConfigError as e:
        problems.append(f"config: {e}")
        cfg = None
    if cfg is not None and args.show_config:
        print(json.dumps(cfg.as_dict(), indent=2))

    if problems:
        print("\nproblems:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nall base checks passed")
    return 0


# ---------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="simsure",
        description="SimSure: verify and refine interactive 3D assets for simulation.")
    p.add_argument("--version", action="version", version=f"simsure {__version__}")
    p.add_argument("--config", type=Path, default=None,
                   help="simsure.toml to read (default: $SIMSURE_CONFIG, else "
                        "~/.config/simsure/simsure.toml)")
    sub = p.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    s = sub.add_parser("fetch", help="download a source's raw assets from where the source hosts them")
    s.add_argument("source", choices=SOURCES, help="source to fetch")
    s.add_argument("--ids", type=Path, help="file with one asset id per line (default: all)")
    s.add_argument("--out", type=Path, help="download dir (default: the source's configured root or cache, see CONFIG)")
    s.set_defaults(func=cmd_fetch)

    s = sub.add_parser("stage", help="stage assets of a source into a self-contained dir")
    s.add_argument("source", choices=SOURCES, help="source of the assets")
    s.add_argument("ids", nargs="+", metavar="id", help="asset ids to stage (generic_urdf: URDF paths)")
    s.add_argument("--out", type=Path, required=True, help="dir to stage into; pass it to `refine --stage-dir`")
    s.set_defaults(func=cmd_stage)

    s = sub.add_parser("refine", help="convert, refine and verify one asset of a source")
    s.add_argument("source", choices=SOURCES, help="source of the asset")
    s.add_argument("id", help="asset id")
    s.add_argument("--arm", type=arm_type, default="release",
                   help="refinement arm: release (release_v6 -> prim_release fallback -> "
                        "friction stamp -> final steps), release_v6, prim_release or "
                        "release_v6-<repair>[+<repair>...] = release_v6 with those repairs off "
                        "(default: release)")
    s.add_argument("--out", type=Path, required=True, help="output dir (model, records, verdict)")
    s.add_argument("--static-only", action="store_true", help="run the static tier only")
    s.add_argument("--prior-dir", type=Path,
                   help="the asset's prior files (object_prior.json, object_grounding.json, "
                        "object_travel.json; a released asset's priors/)")
    s.add_argument("--joint-flags", type=Path,
                   help="per-joint VLM review (joint_flags.json); the final steps weld the "
                        "joints it rejects (UniPhys)")
    s.add_argument("--stage-dir", type=Path,
                   help="stage root that `simsure stage --out` wrote (holds <id>/; default: "
                        "stage from the configured source root)")
    s.add_argument("--quiet", action="store_true",
                   help="no progress lines on stderr (one per step as it starts)")
    s.set_defaults(func=cmd_refine)

    s = sub.add_parser("refine-urdf", help="refine and verify any URDF (generic source)")
    s.add_argument("urdf", type=Path, help="URDF file")
    s.add_argument("--out", type=Path, required=True, help="output dir")
    s.add_argument("--prior-dir", type=Path, help="dir with prior files (optional)")
    s.add_argument("--static-only", action="store_true", help="run the static tier only")
    s.add_argument("--oid", help="asset id for the record (default: the URDF's stem)")
    s.add_argument("--arm", type=arm_type, default="release",
                   help="release (default): the full pipeline dataset assets get (release_v6 "
                        "-> prim_release fallback -> friction stamp -> final steps); or one "
                        "arm only: release_v6, prim_release or release_v6-<repair>[+...]")
    s.add_argument("--sidecar", type=Path, help="joint-limits sidecar JSON (optional)")
    s.add_argument("--quiet", action="store_true",
                   help="no progress lines on stderr (one per step as it starts)")
    s.set_defaults(func=cmd_refine_urdf)

    s = sub.add_parser("verify", help="verify an MJCF model (MuJoCo) or a USD model (Newton)")
    s.add_argument("model", nargs="?", type=Path,
                   help="model.xml, or a dir holding one (MuJoCo engine)")
    s.add_argument("--engine", choices=("mujoco", "newton"), default="mujoco",
                   help="mujoco (release verifier, default) or newton")
    s.add_argument("--prior-dir", type=Path, help="dir with prior files (optional)")
    s.add_argument("--probes", choices=tuple(VERIFY_PROBES), default="authored",
                   help="[mujoco] drive behaviours: authored (as the model declares, default) "
                        "or release (also the reverse direction and alternative rest poses)")
    s.add_argument("--static-only", action="store_true", help="[newton] run the static tier only")
    s.add_argument("--usd", type=Path, help="[newton] USD file to verify")
    s.add_argument("--export-dir", type=Path, help="[newton] the USD's asset dir: an export (sim/fixed_main/convert_info.json) "
                        "or a dir with convert_info.json (examples/<name>)")
    s.add_argument("--device", default="cpu",
                   help="[newton] warp device (default: cpu; only CPU is validated)")
    s.add_argument("--out", type=Path,
                   help="output dir for records (mujoco default: <model dir>/verify; required for newton)")
    s.add_argument("--oid", help="asset id for the record, <out>/<oid>.json (default: the "
                                 "file name, cabinet.xml -> cabinet; for model.xml the asset "
                                 "dir, <asset>/sim/fixed_main/model.xml -> <asset>; "
                                 "newton: the export dir's name)")
    s.add_argument("--info-from", type=Path,
                   help="[mujoco] take the prior fields from this convert_info.json "
                        "(default: the one beside the model, if any)")
    s.add_argument("--object-name", help="[mujoco] object name hint for the profile")
    s.add_argument("--category", help="[mujoco] category hint for the profile")
    s.add_argument("--quiet", action="store_true",
                   help="[newton] no progress lines on stderr (one per test group as it starts)")
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("usd", help="write an asset's USD model (model.usdc + Textures/) for Newton")
    s.add_argument("asset_dir", type=Path, help="asset dir: an export (sim/fixed_main/) or a dir with "
                                         "model.xml (examples/<name>)")
    s.add_argument("--out", type=Path, help="output dir (default: the asset dir)")
    s.add_argument("--mjcf", type=Path, help="MJCF to convert (default: model_visual.xml if "
                                             "present, else model.xml, in sim/fixed_main/ or "
                                             "the asset dir)")
    s.add_argument("--no-check", action="store_true",
                   help="skip the Newton load check (joints, colliders, mass)")
    s.add_argument("--json", action="store_true", help="print the conversion record as JSON")
    s.set_defaults(func=cmd_usd)

    s = sub.add_parser("render", help="one PNG of an MJCF model: closed and open, visual "
                                      "and colliders (needs EGL or OSMesa when headless)")
    s.add_argument("model", type=Path,
                   help="model.xml, or a dir holding one (an example, a released asset, "
                        "a refine out dir)")
    s.add_argument("--out", type=Path,
                   help="PNG to write (default: <name>.png in the current dir, named as "
                        "`verify` names records)")
    s.add_argument("--size", type=_count(64), default=480, help="tile size in px (default 480)")
    s.set_defaults(func=cmd_render)

    s = sub.add_parser("judge", help="judge a verifier record into a tier and verdict")
    s.add_argument("record", type=Path, help="record.json written by verify/refine")
    s.add_argument("--json", action="store_true", help="print the verdict as JSON")
    s.add_argument("--arm", help="arm to judge in a multi-arm record")
    s.set_defaults(func=cmd_judge)

    s = sub.add_parser("finalize", help="apply the final steps (range rebuild, friction cap, "
                                        "interior welds, hull merge, lids) to a built model")
    s.add_argument("model_dir", type=Path,
                   help="export dir (asset.json + sim/fixed_main/) or model dir "
                        "(model.xml + convert_info.json)")
    s.add_argument("--source", choices=SOURCES, required=True, help="source of the asset")
    s.add_argument("--id", required=True, help="asset id")
    s.add_argument("--joint-flags", type=Path,
                   help="per-joint VLM review (joint_flags.json); rejected joints are welded "
                        "(UniPhys)")
    s.add_argument("--out", type=Path, required=True,
                   help="output dir: models/<key>/sim/fixed_main, results/<key>.json, "
                        "records/<key>.json")
    s.add_argument("--prior-dir", type=Path,
                   help="prior files for a range rebuild (default: <model_dir>/priors, if any)")
    s.add_argument("--stage-dir", type=Path,
                   help="stage root that `simsure stage --out` wrote (holds <id>/), for a "
                        "range rebuild (default: stage from the configured source root)")
    s.add_argument("--plan-row", type=Path,
                   help="replay a batch plan row instead of planning here "
                        "(equivalence test)")
    s.add_argument("--keep-work", action="store_true", help="keep the scratch work dir")
    s.add_argument("--quiet", action="store_true",
                   help="no progress lines on stderr (one per step as it starts)")
    s.set_defaults(func=cmd_finalize)

    s = sub.add_parser("run", help="batch-run a source over an id list, sharded")
    s.add_argument("source", choices=SOURCES, help="source to run")
    s.add_argument("--ids", type=Path, help="file with one asset id per line (not needed with --merge)")
    s.add_argument("--tier", choices=("release", "static", "dynamic"), default="release",
                   help="release (default): the release pipeline per asset, as `refine --arm "
                        "release`, into <out>/<id>/; static / dynamic: one tier of --arms, "
                        "sharded records (batch layout)")
    s.add_argument("--arms", type=_single_arm, nargs="+", default=None,
                   help="[static/dynamic] arms to run (default: release_v6)")
    s.add_argument("--prior-root", type=Path,
                   help="[release] per-asset priors: <root>/<id>/ (prior files + joint_flags.json)")
    s.add_argument("--out", type=Path, help="run dir (default: [paths] results/<source>/<tier>)")
    s.add_argument("--shard", type=_count(0), default=0,
                   help="this shard's index (0-based, below --of)")
    s.add_argument("--of", type=_count(1), default=1, help="number of shards")
    s.add_argument("--workers", type=_count(1), default=1,
                   help="assets run at once, each in its own process")
    s.add_argument("--merge", action="store_true", help="merge finished shards instead of running")
    s.add_argument("--keep-models", type=Path, help="keep each built model under this dir")
    s.add_argument("--no-perjoint", action="store_true", help="[dynamic] skip the per-joint sweep")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("export", help="write a run into the dataset (v1) format")
    s.add_argument("run", type=Path, nargs="?",
                   help="a `simsure refine` out dir (static.json + dyn.json), or a batch run "
                        "(static/ + dynamic/, or a static run dir with --dyn)")
    s.add_argument("--source", choices=EXPORT_SOURCES, help="source of the run's assets")
    s.add_argument("--out", type=Path,
                   help="export dir: objects/<source>/<id>/, shards/, index.jsonl, release.json "
                        "(default: [paths] export/<source>)")
    s.add_argument("--dyn", type=Path, nargs="*", default=[], help="extra dynamic run dir(s)")
    s.add_argument("--render", action="store_true",
                   help="also render images/ ([render] extra, EGL or OSMesa)")
    s.add_argument("--check", action="store_true",
                   help="re-check every object already under --out instead of writing")
    s.add_argument("--prior-dir", type=Path,
                   help="the prior files of the ONE asset exported (as given to `simsure refine`)")
    s.add_argument("--prior-root", type=Path,
                   help="prior files per asset: <root>/<id>/ (prior files + joint_flags.json; "
                        "--joint-flags wins for an id it names)")
    s.add_argument("--joint-flags", type=Path,
                   help="per-joint VLM review: joint_flags.json of one asset, or a .jsonl index "
                        "with rows {id, joint_flags}")
    s.add_argument("--arm", default=None, help="arm to export (default: the release arm)")
    s.add_argument("--fallback-arm", default=None,
                   help="arm exported where the release arm fails and this one passes "
                        "(prim_release)")
    s.add_argument("--ids", type=Path, help="file with ids to export (default: every id in the run)")
    s.add_argument("--shard", type=_count(0), default=0,
                   help="this shard's index (0-based, below --of)")
    s.add_argument("--of", type=_count(1), default=1,
                   help="number of shards; with more than one, merge with `simsure index`")
    s.add_argument("--limit", type=_count(0), default=0,
                   help="export at most this many ids (0: all)")
    s.add_argument("--mjcf-world-frame", dest="canonical_depth_x", action="store_false",
                   help="keep the MJCF world's X/Y (default: depth along X, front at -X)")
    s.add_argument("--key-field", default=None,
                   help="record key (default: object_id; GRUtopia: key)")
    s.add_argument("--nested-dynamic", action="store_true",
                   help="rollouts nested under each arm's `dynamic` (GRUtopia batch runs)")
    s.add_argument("--model-root", action="append", default=[], metavar="FROM=TO",
                   help="read every kept model under TO instead of FROM (same layout)")
    s.add_argument("--part-colours", default=None, metavar="TABLE",
                   help="JSON(.gz) {id: {part_label: [r,g,b]}}: colour for untextured parts")
    s.add_argument("--grounding-strong-ids", type=Path, default=None,
                   help="file of ids known to be tabletop objects that the grounding prior "
                        "calls loose; the export flags them grounding_caveat_strong")
    s.add_argument("--min-free-gb", type=float, default=0.0,
                   help="stop the shard (exit 3) below this much free disk; a re-run resumes")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("index", help="merge an export's shards into index.jsonl + release.json")
    s.add_argument("exports", type=Path, nargs="+", help="export dirs to merge")
    s.add_argument("--ids", type=Path,
                   help="the id list the export ran on: names every id with no row")
    s.add_argument("--out", type=Path, default=None,
                   help="also write one JSONL over all the given exports")
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("neardup", help="near-duplicate search over exported assets",
                       description="`simsure neardup <mode> --help` lists the mode's options.")
    s.add_argument("mode", choices=NEARDUP_MODES, help="step to run")
    s.add_argument("args", nargs=argparse.REMAINDER, help="the mode's options")
    s.set_defaults(func=cmd_neardup)

    s = sub.add_parser("prior", help="VLM prior files ([vlm] extra)")
    psub = s.add_subparsers(dest="prior_command", metavar="<prior-command>")
    psub.required = True
    a = psub.add_parser("author", help="author object_prior / grounding / travel for one asset")
    a.add_argument("asset_dir", type=Path, help="staged asset dir; the prior files are written into it")
    a.add_argument("--views", type=Path, required=True,
                   help="views.png render of the asset, or the dir holding it")
    a.add_argument("--oid", default="", help="asset id (cache key)")
    a.add_argument("--category", help="dataset category hint")
    a.add_argument("--object-name", help="author's object name hint")
    a.add_argument("--parts", nargs="*", default=None, help="part names of the asset")
    a.add_argument("--extent-m", type=float, default=None, help="[travel] object size in m")
    a.add_argument("--force", action="store_true", help="re-ask even if cached")
    a.add_argument("--backend", choices=("agent", "anthropic", "local"), default="agent",
                   help="agent (default: writes the prompt, reads back an answer file; no API key), "
                        "anthropic, or local (torch + transformers)")
    a.add_argument("--what", choices=("prior", "grounding", "travel", "all"), default="all",
                   help="which prior file to author")
    a.set_defaults(func=cmd_prior_author)

    s = sub.add_parser("doctor", help="check the install: versions, wordnet, CoACD, USD, Newton, EGL")
    s.add_argument("--fetch-wordnet", action="store_true", help="download the nltk wordnet corpus first")
    s.add_argument("--nltk-dir", default=None, help="where --fetch-wordnet puts it (default: nltk's)")
    s.add_argument("--show-config", action="store_true", help="print the resolved config as JSON")
    s.set_defaults(func=cmd_doctor)
    return p


#: arguments that name an existing input: a typo there is a usage error (exit 1), never
#: a failed asset or a silently empty run
INPUT_PATHS = ("record", "model_dir", "urdf", "model", "prior_dir", "prior_root", "stage_dir",
               "sidecar", "joint_flags", "info_from", "usd", "ids", "run", "exports", "asset_dir",
               "mjcf")


def _missing_input(args) -> Path | None:
    """The first input path in ``args`` that does not exist (`export --check`: its --out)."""
    for name in INPUT_PATHS:
        vals = getattr(args, name, None)
        for v in vals if isinstance(vals, list) else [vals]:
            if isinstance(v, Path) and not v.exists():
                return v
    if getattr(args, "check", False) and getattr(args, "out", None) is not None \
            and not Path(args.out).is_dir():
        return Path(args.out)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "shard", 0) >= getattr(args, "of", 1):
        parser.error(f"--shard {args.shard} is out of range for --of {args.of} "
                     f"(0 to {args.of - 1})")
    if (miss := _missing_input(args)) is not None:
        print(f"simsure {args.command}: {miss} does not exist", file=sys.stderr)
        return 1
    if args.config is not None:
        # every lazy `config.load()` below reads $SIMSURE_CONFIG when given no path
        from simsure.config import CONFIG_ENV
        os.environ[CONFIG_ENV] = str(Path(args.config).expanduser())
    from simsure.core import progress
    # refine / refine-urdf / finalize run for minutes: say which step is running
    # (`verify --engine newton` turns it on itself, with the record's id)
    if getattr(args, "quiet", True) is False and args.func is not cmd_verify:
        progress.enable(getattr(args, "id", None) or getattr(args, "oid", None)
                        or Path(args.urdf).stem)
    try:
        return int(args.func(args) or 0)
    finally:
        progress.enable(None)


if __name__ == "__main__":
    sys.exit(main())
