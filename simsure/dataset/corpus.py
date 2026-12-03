"""One source's run -> the dataset (format v1), no rebuild and no re-gate (`simsure export`).

    simsure export <run> --source <src> --out <export>            # write + check, then merge
    simsure export <run> --source <src> --out <export> --shard 0 --of 48   # an array task
    simsure index <export>                                         # merge the shards
    simsure export <run> --source <src> --out <export> --check     # re-check what is written

Sources: physxverse, physxmobility, uniphys, artiverse, grutopia, simready, palatial,
objaverse_art.

Per object, at the release arm (`core.arms.RELEASE_ARM`):
- **verdict** = `criteria.judge` on the arm's static + dynamic records, with
  `articulated` read the way `core.verdict.verdict` reads it, so the release
  and the run summary agree;
- **model** = the multi-joint model kept by the dynamic tier (`perjoint.kept_ship`:
  `ship/` + `build.json`, every joint movable), else the static tier's kept model
  (`kept_model`: single-joint or rigid);
- **per-joint verdicts** = the dynamic record's `perjoint.joints[]` (each joint driven
  with the others locked on that model's geometry; `joint` names its joint);
- **part text/materials** = the kept dir's `record.json` (the source's own metadata);
- **priors/** = the prior files the converter read plus the VLM joint flags
  (`--prior-dir` / `--prior-root`, `--joint-flags`).
`object_id` = the run's key.

A `simsure refine --arm release` out dir (`release.json`), or a `simsure run --tier
release` dir of them (`<run>/<key>/release.json`), exports the pipeline's FINAL model
(`release.json` `model_dir`: the friction-stamped model, or the `refine.finalize` model) with
the records of the arm it picked. Where the `refine.finalize` model is released, its record
(`v8_record.json`, the final steps' record) sets the verdict, joints, `lids` and
`vlm_flag` (`_v8_meta` / `_patch_asset`).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

from simsure.core import criteria
from simsure.dataset import v1


class NotBuilt(Exception):
    """No kept model: an index row only."""


GROUNDING_CAVEAT = ("grounding 'loose' may be wrong for a tabletop object (spot check: "
                    "wrong on 19 of 30 objects an earlier prior called tabletop); tested "
                    "in its most stable pose")


#: Per source: a file of ids known to be tabletop objects that the grounding prior calls
#: loose; the export flags them `verdict_extra.grounding_caveat_strong`
#: (`--grounding-strong-ids`).
GROUNDING_STRONG_IDS: dict[str, Path] = {}


def _strong_grounding_ids(source: str) -> frozenset:
    """The ids known to be tabletop objects graded loose (`GROUNDING_STRONG_IDS`)."""
    if source not in _STRONG:
        p = GROUNDING_STRONG_IDS.get(source)
        try:
            _STRONG[source] = frozenset(p.read_text().split()) if p else frozenset()
        except OSError:
            _STRONG[source] = frozenset()
    return _STRONG[source]


_STRONG: dict[str, frozenset] = {}


#: static outcomes with no result at all (the worker errored before judging anything)
_ERRORED = ("error", "stage_error")


class NoRecord(NotBuilt):
    """No release-arm static record: tier `no_record`, as the run summary
    (`core.verdict.summarize`) counts it (the paper's counts read both)."""


def _load(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


#: (from, to) kept-model roots (`--model-root FROM=TO`): read every model under `to`, same
#: layout. A textured rebuild changes only visuals and materials.
MODEL_ROOTS: list[tuple[str, str]] = []


def _remap(p) -> Path:
    s = str(p)
    for a, b in MODEL_ROOTS:
        if s == a or s.startswith(a.rstrip("/") + "/"):
            return Path(b.rstrip("/") + s[len(a.rstrip("/")):])
    return Path(s)


#: `--part-colours TABLE`: {object_id: {part_label: [r, g, b]}} for parts with no texture
#: atlas whose flat source colour the converter dropped (PhysX-Mobility MTL Kd; UniPhys
#: MTL not copied). Applied to the released MJCF; see `_apply_part_colours`.
PART_COLOURS: dict = {}
PART_COLOURS_FILE: list[str] = []


def _load_part_colours(f: str) -> dict:
    import gzip
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh:
        return json.load(fh)


def _apply_part_colours(sd: Path, colours: dict) -> tuple[Path, dict]:
    """A staged copy of model dir `sd`: every entry symlinked except `model.xml`, where each
    listed part's visual geom `p<label>_vis` without a textured material gets `rgba` from
    the table (its untextured `material` attribute dropped; alpha kept). Only those geom
    tags change. The kept model is never edited; `v1.write` hardlinks through the links."""
    import re
    import tempfile
    xml = (sd / "model.xml").read_text()
    textured = {m.group(1) for m in re.finditer(
        r'<material\b[^>]*\bname="([^"]+)"[^>]*\btexture="[^"]+"', xml)}
    textured |= {m.group(1) for m in re.finditer(
        r'<material\b[^>]*\btexture="[^"]+"[^>]*\bname="([^"]+)"', xml)}
    done = {"applied": 0, "atlas": 0, "missing": 0}

    def edit(label, rgb):
        nonlocal xml
        pat = re.compile(r'<geom\b[^>]*\bname="p%s_vis"[^>]*/?>' % re.escape(str(label)))
        m = pat.search(xml)
        if m is None:
            done["missing"] += 1
            return
        tag = m.group(0)
        mat = re.search(r'\smaterial="([^"]+)"', tag)
        if mat and mat.group(1) in textured:
            done["atlas"] += 1
            return
        alpha = re.search(r'\srgba="[^"]*?\s([0-9.eE+-]+)"', tag)
        rgba = 'rgba="%s %s"' % (" ".join(f"{float(x):.4g}" for x in rgb[:3]),
                                 alpha.group(1) if alpha else "1")
        new = re.sub(r'\smaterial="[^"]+"', "", tag)
        new = (re.sub(r'rgba="[^"]*"', rgba, new) if "rgba=" in new
               else re.sub(r'(<geom\b)', r'\1 ' + rgba, new, count=1))
        xml = xml[:m.start()] + new + xml[m.end():]
        done["applied"] += 1

    for label, rgb in sorted(colours.items()):
        edit(label, rgb)
    if not done["applied"]:
        return sd, done
    stage = Path(tempfile.mkdtemp(prefix="dsx_colour_"))
    for e in sd.iterdir():
        if e.name != "model.xml":
            (stage / e.name).symlink_to(e.resolve() if e.is_symlink() else e)
    (stage / "model.xml").write_text(xml)
    return stage, done


def items(a) -> tuple[list, callable]:
    """(object keys, key -> (object id, model dir, meta)) of run ``a.run`` (`export` args)."""
    from simsure.runner.records_io import load_run
    MODEL_ROOTS[:] = [tuple(m.split("=", 1)) for m in getattr(a, "model_root", None) or []]
    FALLBACK_ARM[:] = [a.fallback_arm] if getattr(a, "fallback_arm", None) else []
    EXPORT_ARM[:] = [a.arm] if getattr(a, "arm", None) else []
    PART_COLOURS.clear()
    PART_COLOURS_FILE[:] = [a.part_colours] if getattr(a, "part_colours", None) else []
    if PART_COLOURS_FILE:
        PART_COLOURS.update(_load_part_colours(PART_COLOURS_FILE[0]))
    GROUNDING_STRONG_IDS.clear()
    _STRONG.clear()
    if getattr(a, "grounding_strong_ids", None):
        GROUNDING_STRONG_IDS[a.source] = Path(a.grounding_strong_ids)
    from simsure.sources import base as datasets
    s = datasets.SPECS.get(a.source)
    key = a.key_field or (s.key_field if s is not None else "object_id")
    run = Path(a.run)
    rels = _release_dirs(run)
    if rels:
        return _release_items(rels, a.source, key)
    try:
        st, dy, nested = load_run(run, dyn=getattr(a, "dyn", None), key_field=key)
    except FileNotFoundError as e:
        raise SystemExit(f"simsure export: {e} (export reads `simsure refine` and `simsure "
                         "run` out dirs; `verify` / `refine-urdf` records are not exportable)")
    nested = nested or bool(getattr(a, "nested_dynamic", False))
    if nested:
        dy = {}
    ids = sorted(st)
    return ids, lambda oid: make(oid, a.source, st.get(oid) or {}, dy.get(oid) or {},
                                 nested)


def _release_dirs(run: Path) -> list[Path]:
    """`simsure refine --arm release` out dirs: ``run`` itself, or the per-asset dirs of a
    `simsure run --tier release` run (`<run>/<key>/release.json`)."""
    if (run / "release.json").is_file():
        return [run]
    return sorted(d for d in run.iterdir() if (d / "release.json").is_file()) \
        if run.is_dir() else []


def _release_items(dirs: list[Path], source: str, key: str) -> tuple[list, callable]:
    """Each out dir's object with the records of the arm its pipeline picked (no other arm,
    no fallback: the pipeline already picked) and its `release.json`."""
    from simsure.runner.records_io import load_run
    from simsure.sources import base as datasets
    if source in datasets.SPECS and datasets.SPECS[source].rigid:
        raise SystemExit("simsure export: Objaverse rigid has no exporter here (research "
                         "`v4_objaverse` was not ported); its release model is "
                         "<out>/model/")
    recs = {}
    for d in dirs:
        rel = _load(d / "release.json")
        rel["run"] = str(d)
        st, dy, nested = load_run(d / rel["arm"], key_field=key)
        for oid, r in st.items():
            recs[oid] = (r, {} if nested else dy.get(oid) or {}, nested, rel)
    return sorted(recs), lambda oid: _release_make(oid, source, *recs[oid])


def _release_make(oid: str, source: str, st: dict, dy: dict, nested: bool, rel: dict):
    """`make` on the pipeline's final model; where the `refine.finalize` model is released,
    patched with its final-steps record (`v8_record.json`)."""
    EXPORT_ARM[:] = [rel["arm"]]
    FALLBACK_ARM[:] = []
    if not rel.get("model_dir"):
        raise NotBuilt(oid, "release pipeline built no model",
                       (rel.get("model_from") or {}).get("what"))
    oid, sd, meta = make(oid, source, st, dy, nested, model_dir=Path(rel["model_dir"]),
                         stage_dir=Path(rel["stage_dir"]) if rel.get("stage_dir") else None)
    v8 = rel.get("v8") or {}
    v8r = Path(rel["run"]) / "v8_record.json"
    if v8.get("outcome") == "done" and not v8.get("keep_released") and v8r.is_file():
        _v8_meta(meta, _load(v8r), v8r)
    return oid, sd, meta


def _v8_meta(meta: dict, r: dict, path: Path) -> None:
    """Patch writer ``meta`` with a final-steps record ``r`` (`v8_record.json`): the new
    verdict, joint verdicts and welds, `provenance.v8`. `lids` / `vlm_flag` go into
    `asset.json` after the write (`_patch_asset`)."""
    old_v = dict(meta["verdict"] or {})
    new = {k: x for k, x in (r.get("new_verdict") or {}).items() if k != "error"}
    v = {**old_v, **new}
    v["tier"] = "verified" if str(new.get("ship_tier")).startswith("verified") \
        else new.get("ship_tier")
    v["accepted"] = v["tier"] == "verified"
    meta["verdict"] = v
    old_jm = meta.get("joint_meta") or {}
    rows = r.get("joints") or []
    welded = [w for w in meta.get("welded_joints") or []
              if w["name"] not in {j["name"] for j in rows}]
    rebuilt = {j["name"] for j in rows if (j.get("range_edit") or {}).get("changed")}
    jm = {}
    for j in rows:
        o = old_jm.get(j["name"]) or {}
        gates = dict(o.get("gates") or {})
        if j["name"] in rebuilt:
            # the arm's probe record describes the old range: the writer takes the
            # opening sign from the new range itself
            gates.pop("open_drive", None)
        if j.get("status") == "welded":
            welded.append({"name": j["name"], "source_name": o.get("source_name"),
                           "verified": False, "gates": gates or None,
                           "verified_reason": j.get("verified_reason")})
        else:
            jm[j["name"]] = {"verified": j.get("verified"), "gates": gates or None,
                             "source_name": o.get("source_name"),
                             "verified_reason": j.get("verified_reason")}
    meta["joint_meta"], meta["welded_joints"] = jm, welded
    if rows:                              # the model the final steps released, as `make` words it
        meta["verdict_extra"]["model"] = (
            f"v8 model: {len(jm)} joint(s) movable, {len(welded)} welded" if jm
            else "rigid: every joint welded (v8 steps)")
    meta["provenance"] ={**(meta.get("provenance") or {}), "verdict_before_v8": old_v,
                          "v8": {"record": str(path), "key": r.get("key"),
                                 "steps": r.get("steps"),
                                 "verdict_change": r.get("verdict_change"),
                                 "welded": r.get("welded"), "hull_merge": r.get("hull_merge"),
                                 "mass": r.get("mass"), "model_dir": r.get("model_dir")}}
    meta["_patch_asset"] = lambda objd: _patch_asset(objd, r)


def _patch_asset(objd: Path, r: dict) -> dict:
    """`asset.json` gets the final-steps record's `vlm_flag` per joint and its `lids` /
    `lid_modes`."""
    a = json.loads((objd / "asset.json").read_text())
    flags = r.get("vlm_flag") or {}
    for j in a["joints"]:
        if j["name"] in flags:
            j["vlm_flag"] = flags[j["name"]]
    if r.get("lids"):
        a["lids"] = r["lids"]
        a["lid_modes"] = r.get("lid_modes") or ["joint"]
    t = objd / ".asset.json.v8tmp"
    t.write_text(json.dumps(a, indent=1))
    t.replace(objd / "asset.json")
    return a


def _source_declared(source: str, oid: str, arm: str,
                     stage_dir: Path | None = None) -> tuple[list, dict, str | None]:
    """(source joints, source meshes, why-not) from the source's OWN converter, which is
    what built the released model: its parsed articulations are the declared joints in the
    converter's source frame (pivot = the chain's composed origins, exactly as it places
    them), and `mesh(part)` the source vertices it bakes into `p<part>_vis`. `v1.write`
    fits source -> object frame on those meshes and maps the joints with it.
    ``stage_dir``: the run's pre-staged source (`refine --stage-dir`), read when it
    still exists, instead of the source's own cache."""
    import tempfile

    import numpy as np

    from simsure.sources import base as datasets
    if source not in datasets.SPECS or not datasets.SPECS[source].jointed:
        return [], {}, None
    # stages under the source's own release whatever `[run] source` says (the Dataset
    # activates it): PhysX-Mobility shares the PhysXVerse runner
    ds = datasets.get(source)
    if stage_dir is not None and stage_dir.is_dir():
        ds = datasets.staged_at(ds, stage_dir)
    try:
        if not ds.is_staged(oid):
            return [], {}, "source not staged locally"
        with tempfile.TemporaryDirectory() as tmp:
            src = ds.stage(oid, Path(tmp) / "src")
            conv = ds.converter_for(oid, arm, Path(tmp) / "out", src)
            arts = conv.articulations()
            joints = []
            for a in arts:
                for k, j in enumerate(a.chain):
                    piv = sum((jj.origin for jj in a.chain[:k + 1]), np.zeros(3))
                    joints.append({
                        "name": j.name, "type": j.type, "type_letter": None,
                        "pivot": np.asarray(piv, float).tolist(),
                        "axis": (np.asarray(j.axis, float).tolist()
                                 if j.axis is not None else None),
                        "range": [j.lower, j.upper],
                        "range_units": "rad" if j.type != "prismatic"
                        else "source length units",
                        "origin": "declared by the source (before any joint repair)"})
            meshes = {}
            for name, link in conv.links.items():
                p = link.mesh_part
                if p is None:
                    continue
                m = conv.mesh(p)
                if m is not None:
                    meshes[f"p{p}_vis"] = np.asarray(m.vertices, float)
            return joints, meshes, None
    except Exception as e:                                            # noqa: BLE001
        return [], {}, f"{type(e).__name__}: {str(e)[:160]}"


#: `--fallback-arm` (e.g. prim_release): exported only where the main arm's verdict is not
#: accepted and this arm's is, as `core.verdict.release_of` picks it.
FALLBACK_ARM: list[str] = []
#: `--arm`: export another arm than the release arm (e.g. S1). Needs that arm's kept
#: models, and a run keeps models only for `core.arms.release_arms()`. Not a release.
EXPORT_ARM: list[str] = []


def _one_arm(st: dict, dy: dict, nested: bool, arm: str):
    sa = (st.get("arms") or {}).get(arm)
    if nested and isinstance(sa, dict):
        return {k: v for k, v in sa.items() if k != "dynamic"}, sa.get("dynamic")
    return sa, (dy.get("arms") or {}).get(arm)


def _accepted(sa, da) -> bool:
    from simsure.core.verdict import verdict      # the summary's own pick (release_of)
    if not isinstance(sa, dict) or sa.get("outcome") in _ERRORED:
        return False
    return bool(verdict(sa, da).get("accepted"))


def _arm_records(st: dict, dy: dict, nested: bool) -> tuple[str, dict | None, dict | None]:
    """The release arm's records; the fallback arm's only when the main arm is not
    accepted and the fallback is (a fallback never replaces a pass)."""
    from simsure.core.arms import RELEASE_ARM
    arm = EXPORT_ARM[0] if EXPORT_ARM else RELEASE_ARM
    sa, da = _one_arm(st, dy, nested, arm)
    for fb in FALLBACK_ARM:
        if not _accepted(sa, da):
            fs, fd = _one_arm(st, dy, nested, fb)
            if _accepted(fs, fd):
                return fb, fs, fd
    return arm, sa, da


def _joint_row(j: dict) -> dict:
    """One `perjoint.joints[]` row -> joint_meta. The pass is `perjoint.joint_passes`, the
    same definition the release model is built from."""
    from simsure.verify.mujoco import perjoint
    from simsure.dataset.joints import joint_gates
    dyn = {"A6b_joint_dof": j.get("A6b"), "A8b_free_dof": j.get("A8b")}
    g = joint_gates(dyn) if any(isinstance(x, dict) for x in dyn.values()) else {}
    g = {**(g or {}), **{k: j.get(k) for k in ("outcome", "decided_by", "A5", "N1_ok",
                                               "spinner", "continuous", "locked",
                                               "needed_sequence", "matched_by", "error")
                         if k in j}}
    # The gate drives the multi-joint model itself (other joints locked). `problems`
    # compares that model with the per-target variant (target decisions only). Their
    # colliders always differ (the multi-joint model carves every leaf), so that is info.
    # Only a broken target mapping voids the gate.
    if j.get("problems"):
        g["variant_consistency_legacy"] = j["problems"]
    row = {"gates": g, "source_name": j.get("source_name")}
    if perjoint.joint_passes(j):
        return {**row, "verified": True}
    if perjoint.mapping_broken(j):
        return {**row, "verified": None,
                "gates": {**g, "articulates_on_gated_model": j.get("articulates")},
                "verified_reason": perjoint.weld_reason(j)}
    return {**row, "verified": False if j.get("articulates") is False else None}


def make(oid: str, source: str, st: dict, dy: dict, nested: bool,
         model_dir: Path | None = None, stage_dir: Path | None = None):
    """`model_dir`: export this model dir instead of the kept one (the release pipeline's
    final model: friction-stamped, final steps). Part colours are applied on top of it.
    `stage_dir`: the `--stage-dir` the run read the source from (source joints)."""
    from simsure.dataset.joints import joint_gates
    from simsure.core.verdict import _articulated
    arm, sa, da = _arm_records(st, dy, nested)
    if not isinstance(sa, dict):
        raise NoRecord(oid, f"no {arm} static record")
    if sa.get("outcome") in _ERRORED:
        # the static tier errored before any result: no record, as summarize counts it
        raise NoRecord(oid, f"{arm} static record errored ({sa['outcome']})",
                       str(sa.get("err") or sa.get("error") or "")[:200])
    art = _articulated(da, sa)
    # the object verdict on the model it releases: a multi-joint object's release model
    # (`perjoint.release`) when there is one, else the arm records
    v = criteria.judge_object(sa, da, articulated=art).as_record()
    pj = (da or {}).get("perjoint") if isinstance(da, dict) else None
    rel = criteria.release_block(da)
    # the remapped (textured) root holds only the released tiers (verified, partial);
    # anything else keeps the run's model (e.g. a judged no_record object that still has one)
    _model = _remap if v.get("tier") in ("verified", "partial") else Path
    ship = _model(pj["kept_ship"]) if isinstance(pj, dict) and pj.get("kept_ship") else None
    # a remapped root must hold the model the run kept: never fall back to another model
    orig = (None if rel is not None else
            pj["kept_ship"] if ship is not None and (Path(pj["kept_ship"]) / "ship").is_dir()
            else sa.get("kept_model"))
    if MODEL_ROOTS and orig and Path(orig).is_dir() and not _model(orig).is_dir():
        raise NotBuilt(oid, "kept model missing under --model-root", str(_model(orig)))
    if rel is not None:
        md = _model(rel["model_dir"]) if rel.get("model_dir") else None
        if md is None or not (md / "model.xml").is_file():
            raise NotBuilt(oid, "release model missing",
                           rel.get("model_dir") or rel.get("error"))
        sd, art = md, not rel.get("rigid")
        model = ("rigid: every joint welded (joints_failed)" if rel.get("rigid") else
                 f"release model: {len(rel.get('movable') or [])} joint(s) movable, "
                 f"{len(rel.get('welded') or {})} welded")
    elif ship is not None and (ship / "ship" / "model.xml").is_file():
        sd, model = ship / "ship", "every joint movable (multi-joint ship model)"
    elif sa.get("kept_model") and (_model(sa["kept_model"]) / "model.xml").is_file():
        sd = _model(sa["kept_model"])
        model = ("rigid" if not art else
                 "joint 0 movable; other joints welded" if isinstance(pj, dict)
                 and (pj.get("n_joints") or 0) > 1 else "every joint movable")
    else:
        # judged no_record (e.g. the run's time budget) and nothing kept: no_record, as
        # the summary counts it; otherwise a model that should exist is missing (failed)
        raise (NoRecord if v.get("tier") == "no_record" else NotBuilt)(
            oid, f"no kept {arm} model", sa.get("kept_model_error") or sa.get("error"))
    if model_dir is not None:
        sd = Path(model_dir)
    ci = _load(sd / "convert_info.json")
    rec = _load(sd / "record.json")
    colour, kept = None, sd
    if PART_COLOURS.get(oid):
        sd, colour = _apply_part_colours(sd, PART_COLOURS[oid])
        colour = {"table": PART_COLOURS_FILE[0], **colour}

    joint_meta, welded_joints = {}, []
    if rel is not None:
        from simsure.verify.mujoco import perjoint
        rows = {j["joint"]: j for j in pj.get("joints") or [] if j.get("joint")}
        for name in rel.get("movable") or []:
            joint_meta[name] = _joint_row(rows.get(name) or {})
        for name, why in sorted((rel.get("welded") or {}).items()):
            r = rows.get(name) or {}
            jm = _joint_row(r)
            # welded = not in the released MJCF; listed with its per-joint verdict + why
            welded_joints.append({"name": name, "source_name": jm.get("source_name"),
                                  "verified": jm.get("verified"), "gates": jm.get("gates"),
                                  "verified_reason": f"welded at rest: {why}",
                                  "passes": perjoint.joint_passes(r) if r else None})
    elif art:
        if isinstance(pj, dict) and pj.get("joints") and model.startswith("every joint"):
            for j in pj["joints"]:
                if j.get("joint"):
                    joint_meta[j["joint"]] = _joint_row(j)
        elif ci.get("target_joint"):
            st_ = (criteria.dynamic_status(da) or {}).get("articulates")
            driven = next((c.get("name") for c in ci.get("target_chain_links") or []
                           if c.get("driven")), None)
            joint_meta[ci["target_joint"]] = {
                "verified": {"pass": True, "fail": False}.get(st_),
                "gates": joint_gates(da), "source_name": driven}
    source_joints, source_meshes, sj_why = _source_declared(source, oid, arm, stage_dir)
    part_meta = {}
    for p in rec.get("parts") or []:
        if p.get("label") is None:
            continue
        part_meta[f"p{p['label']}_vis"] = {
            "name": p.get("name"), "material": p.get("material"),
            "density_kg_m3": None, "mass_kg": None,
            "source": {k: p.get(k) for k in ("label", "name", "material", "density")}}
    extra = {"release_arm": arm, "model": model,
             "record": "static + dynamic records at the release arm",
             **({"source_joints_missing": sj_why} if sj_why else {})}
    if rel is not None:
        extra["release"] = {k: rel.get(k) for k in (
            "movable", "welded", "rigid", "target", "tags", "n_joints", "n_driven",
            "n_skipped_budget")}
    if isinstance(pj, dict):
        extra["multi_joint"] = {k: pj.get(k) for k in (
            "n_joints", "n_articulating", "A5", "consistent", "any_joint_articulates",
            "selected_joint_articulates") if k in pj}
    # grounding: the prior can call a tabletop object "loose", which is then tested lying
    # in its most stable pose; the record carries this caveat
    if (da or {}).get("grounding_class") == "unposed":
        extra["grounding_caveat"] = GROUNDING_CAVEAT
        if oid in _strong_grounding_ids(source):
            extra["grounding_caveat_strong"] = True
    if colour is not None:
        extra["part_colours"] = colour
    if (da or {}).get("A5_isolation") is not None:
        extra["A5_isolation"] = da["A5_isolation"]
    meta = {
        "id": f"{source}/{oid}",
        "object": {"name": rec.get("object_name") or ci.get("object_name"),
                   "category": rec.get("category") or ci.get("category"),
                   "source_id": oid, "text": rec.get("object_name") or ci.get("object_name"),
                   "declared_dimension": rec.get("dimension")},
        "source": {"dataset": source, "object_id": oid,
                   "origin": ci.get("source_origin")},
        "part_meta": part_meta, "joint_meta": joint_meta, "welded_joints": welded_joints,
        "source_joints": source_joints, "source_meshes": source_meshes,
        "verdict": v, "verdict_extra": extra, "ladder": None,
        # the rest-pose rotation, only when the step turned the model
        "stable_pose": ({k: ci["rest_pose"].get(k) for k in (
            "applied", "quat", "rotation_deg", "up_turn_deg", "tilt_before_deg",
            "tilt_after_deg")} if (ci.get("rest_pose") or {}).get("applied") else None),
        "handle": {"geom": ci.get("handle_geom"), "source": ci.get("handle_source")},
        "provenance": {"run": "corpus_v6", "release_arm": arm, "model_dir": str(kept),
                       "code_sha": st.get("code_sha"),
                       **({"friction_stamp": ci["friction_stamp"]}
                          if ci.get("friction_stamp") else {}),
                       **({"model_roots": [list(m) for m in MODEL_ROOTS]}
                          if MODEL_ROOTS and _model is _remap else {})},
        "sim": {"fixed_main": sd},
        "links_to_copy": {},
    }
    if sd.name.startswith("dsx_colour_"):
        meta["_after_write"] = lambda: shutil.rmtree(sd, ignore_errors=True)
    return oid, sd, meta


def caveats(rows: list[dict]) -> list[dict]:
    art = [r for r in rows if r.get("split") == "articulated" and r.get("accepted")]
    welded = [r for r in art if r.get("n_joints_welded")]
    out = [{"title": "Release arm, contacts on.",
            "text": "Verdicts are `criteria.judge` on the release arm's records "
                    "(`verdict_extra.release_arm`), or the re-test after the final steps "
                    "where they ran (`provenance.v8`)."}]
    if welded:
        out.append({"title": f"{len(welded):,} verified articulated objects have some "
                             "joints welded.",
                    "text": "A welded joint failed its own test (or a final step welded it); "
                            "the others stay movable. Per-joint verdicts and the reason are "
                            "in `joints[]`."})
    return out


# --- the per-object check --------------------------------------------------------------
def _obj_v(p: Path) -> np.ndarray:
    return np.array([l.split()[1:4] for l in p.read_text().splitlines()
                     if l.startswith("v ")], float)


def _obj_vt(p: Path) -> np.ndarray:
    return np.array([l.split()[1:3] for l in p.read_text().splitlines()
                     if l.startswith("vt ")], float)


def _source_obj(M, geom_name: str) -> Path | None:
    """The .obj file the MJCF loads for this geom (the source of its UVs)."""
    m = M.m
    g = v1.mujoco.mj_name2id(m, v1.mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if g < 0 or m.geom_dataid[g] < 0:
        return None
    mesh = v1._name(m, v1.mujoco.mjtObj.mjOBJ_MESH, int(m.geom_dataid[g]))
    from xml.etree import ElementTree as ET
    root = ET.parse(M.dir / "model.xml").getroot()
    comp = root.find("compiler")
    meshdir = (comp.get("meshdir") if comp is not None else None) or ""
    for el in root.iter("mesh"):
        if el.get("name") == mesh and el.get("file", "").lower().endswith(".obj"):
            return M.dir / meshdir / el.get("file")
    return None


def check(obj: Path) -> list[str]:
    """Re-read a written v1 object against the MJCF it holds under sim/fixed_main.

    Geometry: every part's OBJ equals the compiled visual geom (MJCF world - centre).
    URDF: parses as a tree, and its composed visual/collision poses place parts/ and hulls/
    exactly where the MJCF has them; joint pivots and axes agree. Mass: links sum to the
    MJCF's bodies. Textures: every textured part's .mtl names an image that exists.
    """
    from simsure.sources.generic_urdf.urdf_tree import read
    bad = []
    a = json.loads((obj / "asset.json").read_text())
    M = v1._Model(obj / "sim" / "fixed_main")
    T = np.asarray(a["frame"]["T_object_from_mjcf"], float)    # may include a yaw
    geom = {v1._name(M.m, v1.mujoco.mjtObj.mjOBJ_GEOM, g): g for g in range(M.m.ngeom)}
    for p in a["parts"]:
        want = M.geom_world_mesh(geom[p["geom"]])[0] @ T[:3, :3].T + T[:3, 3]
        got = _obj_v(obj / p["mesh"])
        # v1 writes vertices with 7 significant digits, so the rounding is relative to
        # the size of the coordinates (3.6e-5 m on a 219 m-wide asset). The bound is
        # that precision, not a looser guess.
        tol = max(1e-6, 1e-6 * float(np.abs(want).max()) if len(want) else 0.0)
        if got.shape != want.shape or np.abs(got - want).max() > tol:
            bad.append(f"part {p['index']}: parts/ mesh differs from the MJCF geom")
        if p.get("texture"):
            # UVs against the source file, not the compiled model: MuJoCo flips v on
            # load, so checking against its own texcoords would miss mirrored textures.
            # Compared as distributions (MuJoCo may re-index vertices).
            src = _source_obj(M, p["geom"])
            if src is not None:
                uv_out, uv_src = _obj_vt(obj / p["mesh"]), _obj_vt(src)
                if len(uv_out) and len(uv_src):
                    q = [0.1, 0.5, 0.9]
                    qs = np.quantile(uv_src, q, axis=0)
                    # relative to the UV magnitude: 7 significant digits round a source
                    # coordinate of 18472.193 to 18472.19
                    uv_tol = max(1e-3, 1e-6 * float(np.abs(qs).max()))
                    if np.abs(np.quantile(uv_out, q, axis=0) - qs).max() > uv_tol:
                        bad.append(f"part {p['index']}: UVs differ from the source mesh "
                                   f"(mirrored?)")
            mtl = (obj / p["mesh"]).with_suffix(".mtl").read_text()
            k = re.search(r"^map_Kd (\S+)", mtl, re.M)
            if not k or not ((obj / p["mesh"]).parent / k.group(1)).exists():
                bad.append(f"part {p['index']}: texture not reachable from its .mtl")
    # a moving URDF link needs mass and a positive-definite inertia, or a URDF loader
    # refuses it (MuJoCo: "mass and inertia of moving bodies must be larger than
    # mjMINVAL"); tiny parts (e.g. 36 mg keys) can round their inertia to 0
    moving = {j["child_link"] for j in a["joints"] if j.get("built") and j.get("child_link")}
    for l in a["links"]:
        if l["name"] in moving:
            ev = np.linalg.eigvalsh(np.asarray(l["inertia_obj"], float)) if l.get("inertia_obj") else [0.0]
            if l["mass_kg"] <= 1e-15 or min(ev) <= 1e-15:
                bad.append(f"link {l['name']}: moving link without mass/inertia in the URDF "
                           f"(mass {l['mass_kg']}, inertia eigenvalues {list(np.round(ev, 18))})")
    mass = sum(float(M.m.body_mass[b]) for b in range(1, M.m.nbody))
    if abs(mass - a["total_mass_kg"]) > max(1e-5, 1e-6 * mass):
        bad.append(f"mass {a['total_mass_kg']} != MJCF {mass}")
    try:
        links, joints, _ = read(obj / "model.urdf")
    except Exception as e:                                          # noqa: BLE001
        return bad + [f"URDF does not read: {type(e).__name__}: {e}"]
    for ln in links.values():
        for vis in ln.visuals:
            T = ln.T_world @ vis.T_link
            if np.abs(T[:3, :3] - np.eye(3)).max() > 1e-9 or np.abs(T[:3, 3]).max() > 1e-6:
                bad.append(f"URDF places {vis.mesh.name} off the object frame")
    n_col = sum(ln.n_collisions for ln in links.values())
    n_hulls = sum(len(l["hulls"]) for l in a["links"])
    if n_col != n_hulls:
        bad.append(f"URDF has {n_col} collisions, the record {n_hulls} hulls")
    built = {j["name"]: j for j in a["joints"] if j.get("built") and j.get("parent_link")}
    for j in joints:
        if j.type == "fixed" or j.name not in built:
            continue
        want = built[j.name]
        if np.abs(j.pivot_world(links) - want["pivot_obj"]).max() > 1e-5 or \
                np.abs(j.axis_world(links) - want["axis_obj"]).max() > 1e-6:
            bad.append(f"joint {j.name}: URDF pivot/axis differ from the MJCF")
    return bad


def _row(obj: Path, a: dict, rel: Path, sha: str) -> dict:
    v = a.get("verdict") or {}
    # the id under objects/<source>/, whole: Artiverse ids are `<cat>/<src>/<id>` and
    # prune / resume key on it (the dir name alone dropped the category and source)
    oid = "/".join(obj.relative_to(rel / "objects").parts[1:])
    return {"object_id": oid, "id": a.get("id"), "source": (a.get("source") or {}).get("dataset"),
            "split": a["split"], "tier": v.get("tier"), "ship_tier": v.get("ship_tier"),
            "accepted": v.get("accepted"),
            "failure": v.get("failure"), "failed_all": v.get("failed_all"),
            "excused": v.get("excused"), "noisy_decided": v.get("noisy_decided"),
            "n_parts": len(a["parts"]), "n_links": len(a["links"]),
            "n_hulls": sum(len(l["hulls"]) for l in a["links"]),
            "n_joints_built": sum(1 for j in a["joints"] if j.get("built")),
            "n_joints_declared": sum(1 for j in a["joints"] if j.get("source")),
            # movable and verified: a welded joint's verdict describes no released joint
            "n_joints_verified": sum(1 for j in a["joints"]
                                     if j.get("built") and j.get("verified") is True),
            "n_joints_welded": sum(1 for j in a["joints"] if j.get("welded")),
            "total_mass_kg": a["total_mass_kg"],
            "textured": (a.get("appearance") or {}).get("textured"),
            "path": str(obj.relative_to(rel)), "code_sha": sha,
            **({"verdict_extra": a["verdict_extra"]} if a.get("verdict_extra") else {})}


# --- the export run ----------------------------------------------------------------------
def _relative_paths(prov: dict, objd: Path) -> None:
    """The run's paths in ``prov`` relative to the object dir ``objd``: an export never
    carries the exporter's absolute layout, and `refine.finalize.asset_meta` still resolves
    them from the asset."""
    def rel(p):
        return os.path.relpath(Path(p).absolute(), objd.absolute()) if p else p
    prov["model_dir"] = rel(prov.get("model_dir"))
    if isinstance(prov.get("v8"), dict):
        prov["v8"].update(record=rel(prov["v8"].get("record")),
                          model_dir=rel(prov["v8"].get("model_dir")))


def export(a) -> int:
    """Write every object of run ``a.run`` into ``a.out`` (one shard of it), checking each
    as it lands; rows go to `<out>/shards/shard_<k>.jsonl`, one JSON line per object,
    flushed, so a killed shard keeps its rows and a re-run resumes. ``a``: the
    `simsure export` arguments. Returns 3 when an object errored, else 0; below
    ``a.min_free_gb`` free it exits 3."""
    from simsure.dataset import priors as PR
    from simsure.sim.records import git_commit

    items_, make_ = items(a)
    rel = Path(a.out)
    rel.mkdir(parents=True, exist_ok=True)
    pri = PR.Priors(a.prior_dir, a.prior_root, a.joint_flags)
    if a.ids:
        want = {l.strip() for l in Path(a.ids).read_text().splitlines() if l.strip()}
        items_ = [it for it in items_ if str(it) in want]
    mine = items_[a.shard::a.of]
    if a.limit:
        mine = mine[:a.limit]
    if pri.one_asset and len(items_) > 1:
        raise SystemExit("--prior-dir / a .json --joint-flags name ONE asset's files; this run "
                         f"has {len(items_)} objects: use --prior-root and a .jsonl flags index")
    sha = git_commit() or "unknown"
    out = rel / "shards"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"shard_{a.shard:04d}.jsonl"
    # Done = written by ANY shard, not only this one: a killed array is finished by
    # re-splitting its remainder over a finer stride (shard k of 48 = shards k, k+48, ...
    # of 480), and those new shards must skip what the old ones already wrote.
    done = set()
    for f in out.glob("shard_*.jsonl"):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if "error" not in r:
                    done.add(r["object_id"])
    print(f"{a.source} shard {a.shard}/{a.of}: {len(mine)} items, {len(done)} done, "
          f"code {sha}", flush=True)
    errors = 0
    with dst.open("a") as fh:
        for i, it in enumerate(mine, 1):
            t = time.time()
            oid = None
            free_gb = shutil.disk_usage(rel).free / 1e9
            if free_gb < a.min_free_gb:
                print(f"STOP: {free_gb:.0f} GB free on {rel} < --min-free-gb "
                      f"{a.min_free_gb:.0f}; {i - 1}/{len(mine)} seen, re-run resumes",
                      flush=True)
                raise SystemExit(3)                     # no index merge of a partial export
            try:
                oid, sd, meta = make_(it)
                if oid in done:
                    continue
                objd = rel / "objects" / a.source / oid
                meta.setdefault("provenance", {})["v1_code_sha"] = sha
                _relative_paths(meta["provenance"], objd)
                meta["canonical_depth_x"] = a.canonical_depth_x
                if a.render:
                    meta["render"] = True
                after = meta.pop("_after_write", None)
                patch = meta.pop("_patch_asset", None)
                asset = v1.write(sd, objd, meta)
                if patch:
                    asset = patch(objd)
                if pri.any:
                    pri.write(objd, a.source, oid)
                row = _row(objd, asset, rel, sha)
                row["problems"] = check(objd)
                if after:
                    after()
            except Exception as e:                                  # noqa: BLE001
                if type(e).__name__ in ("NotBuilt", "NoRecord"):
                    # no build to export: an index row only, so the index still names
                    # every object that was evaluated. No release-arm record at all is
                    # `no_record`, as the run summary counts it.
                    uid = e.args[0] if e.args else str(it)
                    if uid in done:
                        # already written by an earlier run: a resume must not repeat the row
                        continue
                    fail = "no_record" if type(e).__name__ == "NoRecord" else "does_not_load"
                    row = {"object_id": uid, "id": f"{a.source}/{uid}", "source": a.source,
                           "tier": "no_record" if fail == "no_record" else "failed",
                           "accepted": False, "failure": fail, "failed_all": [fail],
                           "path": None, "why": " ".join(str(x) for x in e.args[1:] if x)}
                else:
                    row = {"object_id": oid or str(it),
                           "error": f"{type(e).__name__}: {str(e)[:300]}"}
                    errors += 1
            row["seconds"] = round(time.time() - t, 1)
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(mine)}", flush=True)
    return 3 if errors else 0


def check_export(rel: Path) -> dict[str, list[str]]:
    """`check` every written object under `<rel>/objects/`: {object dir: problems}."""
    out = {}
    for p in sorted(Path(rel, "objects").rglob("asset.json")):
        out[str(p.parent.relative_to(rel))] = check(p.parent)
    return out
