"""The authored articulated Objaverse objects as a staged release, so the PhysX ladder
suite runs them unchanged (`[run] source = "objaverse_art"`).

Input is the joint export:
`objects/<uid>/{record.json, parts.json, part_faces.npz}` + `manifest.jsonl`, one row per
accepted object (`[sources.objaverse] root`). No meshes: the GLB comes from the original
dataset (`simsure fetch objaverse_art`, cached flat in `[sources.objaverse] glb_cache`;
size checked against `record.glb_bytes`). Staging one object:

1. `package.emit_package` from the record's kept joints (moving parts, joint in the GLB
   frame, scale to metres) over the export's part split. emit_package hangs every leaf
   off the base; `package.nest` then re-parents a joint whose anchor part is moved by
   another joint onto that joint's leaf (a hinge chain of screen panels), so the
   all-joints release model moves it with its parent.
2. `package.stage` writes the PhysXVerse layout (`<uid>.json`, `.urdf`, `partobj/`).
   Each joint carries its review in `authored.joints[].review` (J1): the authoring model,
   the final reviewer's verdict, confidence, problems and reasoning, any first review,
   and the static joint check.

No `up_raw` is exported (every record says `up: unclear`), so nothing is re-stood: glTF
+Y is up, the convention the rigid objects were checked on.

Roots (`simsure.config`):
* `[sources.objaverse] root`: the unpacked joint export.
* `[sources.objaverse] work`: run root; emit scratch is `<work>/export_work/work/<uid>/`,
  which links the part split. Default `<cache root>/objaverse`.
* `[sources.objaverse] cache`: the staged cache. Default
  `<cache root>/raw/objaverse_art`; "off" stages per run.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from simsure.sources import _roots
from simsure.sources.objaverse import package as P

STAGE_VERSION = 2          # 2: nested joints re-parented onto their anchor leaf
AUTHOR = P.AUTHOR


def _load(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def export_dir() -> Path:
    v = _roots.get("objaverse", "root")
    if v is None:
        raise FileNotFoundError(
            "objaverse_art: set [sources.objaverse] root to the unpacked joint export "
            "(SimSure-100K `objaverse_joints`, or SIMSURE_SOURCES_OBJAVERSE_ROOT)")
    return Path(v)


def run_root() -> Path:
    """`[sources.objaverse] work`, else `<cache root>/objaverse`."""
    return Path(_roots.get("objaverse", "work", _roots.cache_root() / "objaverse"))


def work_root() -> Path:
    """The emit scratch root (`<work>/export_work`)."""
    return run_root() / "export_work"


def glb(uid: str) -> Path:
    from simsure.sources.objaverse.glbs import glb_cache
    return glb_cache() / f"{uid}.glb"


@lru_cache(maxsize=1)
def index() -> dict[str, dict]:
    """{uid: manifest row} of every accepted object of the export."""
    out = {}
    with open(export_dir() / "manifest.jsonl") as f:
        for line in f:
            m = json.loads(line)
            out[m["uid"]] = m
    return out


def all_ids() -> list[str]:
    return sorted(index())


def record(uid: str) -> dict:
    r = _load(export_dir() / "objects" / uid / "record.json")
    if not r:
        raise FileNotFoundError(f"objaverse_art {uid}: no record in {export_dir()}")
    return r


def raw_cache_dir() -> Path | None:
    return _roots.raw_cache("objaverse", "objaverse_art")


def is_staged(oid: str, root: Path | None = None) -> bool:
    from simsure.sources.staging import marker_ok
    root = root if root is not None else raw_cache_dir()
    return root is not None and marker_ok(Path(root) / oid, oid, STAGE_VERSION)


joint_name = P.joint_name
joint_reviews = P.joint_reviews
leaf_name = P.leaf_name
nest = P.nest


def _link_work(uid: str) -> Path:
    """`<work root>/work/<uid>/` with the export's part split (what emit_package reads)."""
    wd = work_root() / "work" / uid
    wd.mkdir(parents=True, exist_ok=True)
    for f in ("parts.json", "part_faces.npz"):
        src, dst = export_dir() / "objects" / uid / f, wd / f
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src)
            except FileExistsError:
                pass
    return wd


def emit(uid: str, rec: dict, out: Path) -> Path:
    wd = _link_work(uid)
    js = rec.get("joints") or []
    if not js:
        raise ValueError(f"objaverse_art {uid}: no kept joint")
    g = glb(uid)
    if not g.exists() or (rec.get("glb_bytes") and g.stat().st_size != rec["glb_bytes"]):
        raise FileNotFoundError(f"objaverse_art {uid}: GLB missing or not the authored file")
    moved = {p for j in js for p in j["moving"]}
    ids = [p["id"] for p in (_load(wd / "parts.json") or {}).get("parts", [])]
    j0 = js[0]
    return P.emit_package(uid, out, moving=j0["moving"],
                          parent_parts=[i for i in ids if i not in moved], joint=j0["joint"],
                          scale=j0.get("scale"),
                          more=[(j["moving"], j["joint"]) for j in js[1:]] or None,
                          work_root=work_root(), glb_path=g)


def build_one(oid: str, out_dir: Path) -> Path:
    """Emit the package to a temp dir and stage it under `out_dir/oid`."""
    rec = record(oid)
    work_root().mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"ova_{oid[:8]}_", dir=str(work_root())))
    try:
        pkg = emit(oid, rec, tmp / "pkg")
        nested = nest(pkg, rec)
        rv = joint_reviews(rec)
        for n in nested:
            rv[n]["nested_on_anchor"] = True
        meta = {"object_name": rec.get("object") or oid, "category": rec.get("category"),
                "joint_reviews": rv}
        dst = P.stage(pkg, Path(out_dir), oid, up_raw=None, prior_dir=None, meta=meta)
        # the export's own prior (height, mass, grounding) beside the stage, for the
        # profiler pass; object_prior.json proper is written by `simsure prior author`
        (dst / "export_record.json").write_text(json.dumps(
            {k: rec.get(k) for k in ("uid", "chunk", "source", "author", "category",
                                     "object", "kind", "prior", "glb_bytes", "n_joints")}))
        return dst
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def stage_object(oid: str, fallback_root: Path) -> Path:
    from simsure.sources.staging import stage_into
    return stage_into(oid, fallback_root, cache_root=raw_cache_dir(), fetch_fn=build_one,
                      version=STAGE_VERSION)


def load_index() -> tuple[dict[str, dict], dict[str, str]]:
    """(finaljson, URDF text) of the objects STAGED so far. Runs pass an id list
    (`all_ids()`); staging all ~18K just to list them would emit every package."""
    root = raw_cache_dir()
    meta, urdf = {}, {}
    for oid in all_ids():
        if root is not None and is_staged(oid, root):
            meta[oid] = _load(root / oid / f"{oid}.json")
            urdf[oid] = (root / oid / f"{oid}.urdf").read_text()
    return meta, urdf


def fetch(ids: list[str] | None = None, workers: int = 8) -> dict:
    """Download the GLBs of ``ids`` (default: every accepted object of the export) from
    the original dataset (`glbs.fetch`). The joint export itself is SimSure data."""
    from simsure.sources.objaverse import glbs
    return glbs.fetch(list(ids) if ids is not None else all_ids(), workers=workers)
