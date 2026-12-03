"""The final steps (`v8`) on one finished model: one corrected model + one v8 record per asset.

Per asset, in this order, on a copy of the input model (the input dir is never written):

1. **range**: an asset with a widened / floored joint is rebuilt from source at its
   release arm with the current converter (`refine.multijoint.build`), then its per-material
   friction is re-stamped (`refine.friction.stamp_xml`).
2. **friction**: the frictionloss of the joints the 20 N floor cap binds is re-sized
   (`refine.friction.resize`); a rebuilt model already has it (a check).
3. **interior**: per closure joint of an interior class, re-measured on the current
   model: fused -> split (else weld); handle_only / panel_no_box / front_only ->
   re-segment only where the drawer box is its own static part
   (`interior_repair.box_modelled`) else weld; no_interior -> weld only where the VLM
   joint review also flags the joint. Welds record ``welded: <class>``. A repaired leaf's
   frictionloss is re-sized (its mass changed).
4. **D5**: VLM joint-review flags still on a movable joint: weld + `vlm_implausible` in
   `[v8] d5_sources` only (default UniPhys); elsewhere the joint stays and the record keeps
   `vlm_flag`. A joint whose range changed in step 1 or whose leaf step 3 rebuilt follows
   its VLM re-ask (the `reask` block of `joint_flags.json`), else is listed for one
   (`vlm_reask`).
5. **hull merge** with fallback: both models re-verified; the merged one is released unless
   it fails a gate the unmerged one passes (`hull_merge.fallback_pick`). It runs on every
   asset another step touches, and on every fresh build with a movable joint
   (:func:`entry_for` ``fresh``).
6. **re-verify** = step 5's re-tests (`interior_repair.retest`: per-joint drives, then
   `perjoint.release_gate`, judged by `criteria.judge_object`); the released model is that
   release model (joints failing their drive welded). D2: an asset whose last movable joint
   these steps welded is verified rigid. A verdict that differs from the input's gets a
   baseline re-test of the input model, to tell code drift from our change.
7. **lids**: passing lid joints still movable get the detached form re-tested on the final
   model (`refine.lids.detached.test_one`); if it passes, `model_detached.xml` is written
   next to `model.xml` with a `lids[]` entry.

Inputs per asset (:func:`entry_for`): the model dir (an export dir with `asset.json` +
`sim/fixed_main/`, or a bare model dir with `model.xml` + `convert_info.json`) and the
asset's `priors/joint_flags.json`. Steps 2, 3 and 7 are planned on the model itself
(:func:`plan_at_apply`); the range rule (step 1) reads the model's own `convert_info`
(:func:`range_kinds_of`).

Entry points: :func:`entry_for` then :func:`apply_one` (writes under ``out``:
`models/<key>/sim/fixed_main/`, `results/<key>.json`, `work/` scratch) and
:func:`v8_record` (the per-asset v8 row the dataset carries).

Rule switches: `simsure.config.V8Config` (`[v8]` in simsure.toml), read per call and
recorded per result as `config`.
"""
from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path

from simsure import config as _config
from simsure.config import INTERIOR_CLASSES
from simsure.core import progress
from simsure.core.fileio import atomic_write

#: total-mass change that counts as a regression (relative)
MASS_TOL = 0.01
#: a VLM-flagged lid joint that passes the detached-lid test is exempt from the D5 weld
#: (when `[v8] d5_lid_exempt`); record `d5_exempt`
D5_EXEMPT_LID = "lid_detached_pass"
#: the `run` label recorded per result
RUN = "simsure"



#: range-audit kinds that send an asset to the step-1 rebuild
REBUILD_KINDS = frozenset({"widened", "floored"})


def _rules() -> "_config.V8Config":
    """The rule switches (`[v8]`), read per call so `config.overrides()` reaches them:
    ``d5_sources`` (sources whose VLM joint flags are D5-welded; elsewhere the record keeps
    `vlm_flag`), ``interior_classes`` (classes routed to repair/weld in step 3; one left
    out is `kept (class disabled)`), ``d5_lid_exempt`` (`d5_exempt` for flagged lids that
    pass the detached test), ``repairs`` (interior repair kinds that may be released; a
    successful repair of another kind is `repair_dropped`. Default none: a human audit
    found most splits and re-segments wrong. A failed repair still welds),
    ``lids_unflagged_only`` (detached lid mode only for lids the VLM did not flag) and
    ``keep_released_regressed`` (a regressed asset keeps its released model)."""
    return _config.load().v8



def repair_kind(outcome: str) -> str:
    """`split` / `reseg` for a repair outcome of `interior_repair.repair_and_retest`."""
    return "split" if str(outcome).startswith("split") else "reseg"


def key_of(oid: str) -> str:
    return oid.replace("/", "__")


def asset_meta(d: str) -> dict | None:
    """The plan fields read from one export dir's `asset.json` (None when unreadable)."""
    try:
        a = json.loads((Path(d) / "asset.json").read_text())
    except (OSError, ValueError):
        return None
    v = a.get("verdict") or {}
    pm = (a.get("provenance") or {}).get("model_dir")     # relative to the asset dir
    return {"id": a["id"], "source": (a.get("source") or {}).get("dataset"),
            "object_id": (a.get("source") or {}).get("object_id"),
            "split": a.get("split"), "dir": d,
            "arm": (a.get("provenance") or {}).get("release_arm") or "release_v6",
            "prov_model_dir": str((Path(d) / pm).resolve())
            if pm and not Path(pm).is_absolute() else pm,
            "old": {k: v.get(k) for k in ("ship_tier", "accepted", "failure",
                                          "profile", "failed_gates")},
            "joints": {j["name"]: {k: j.get(k) for k in (
                "type", "built", "range", "verified", "verified_reason",
                "frictionloss")} for j in a.get("joints") or []}}


def _box_row(r: dict) -> bool:
    from simsure.refine import interior_repair as IR
    return IR.box_modelled(r)


def released_model(e: dict) -> Path:
    """The model dir the steps start from: the export's `sim/fixed_main`, or a recovered
    asset's kept model (`model_dir`)."""
    return Path(e["model_dir"]) if e.get("model_dir") else Path(e["dir"]) / "sim" / "fixed_main"


def pseudo_asset(model_dir: Path, aid: str, source: str, split: str) -> dict:
    """An `asset.json`-shaped dict for a kept model with no export dir: the fields the
    range scan (`refine.range_audit.scan_asset`) and the lid detect
    (`refine.lids.detect.scan_asset`) read. Joints: every movable hinge/slide (verified = movable, as in a
    release model; `axis_obj` = its world axis at rest: the MJCF is z-up like the object
    frame) + the release's welded joints (type / range from `convert_info`). Parts:
    `convert_info.part_geoms` names, each on the body its geoms sit on."""
    import mujoco
    model_dir = Path(model_dir)
    ci = json.loads((model_dir / "convert_info.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(model_dir / "model.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    name = lambda t, i: mujoco.mj_id2name(m, t, i)                       # noqa: E731
    extras = {x.get("joint"): x for x in ci.get("extra_joints") or [] if isinstance(x, dict)}
    joints = []
    for j in range(m.njnt):
        t = int(m.jnt_type[j])
        if t not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        b = int(m.jnt_bodyid[j])
        ax = d.xmat[b].reshape(3, 3) @ m.jnt_axis[j]
        joints.append({"name": name(mujoco.mjtObj.mjOBJ_JOINT, j),
                       "type": "revolute" if t == int(mujoco.mjtJoint.mjJNT_HINGE) else "prismatic",
                       "built": True, "verified": True, "verified_reason": None,
                       "child_link": name(mujoco.mjtObj.mjOBJ_BODY, b),
                       "axis_obj": [round(float(x), 6) for x in ax],
                       "range": [round(float(x), 6) for x in m.jnt_range[j]],
                       "frictionloss": round(float(m.dof_frictionloss[m.jnt_dofadr[j]]), 6),
                       "source": None})
    movable = {j["name"] for j in joints}
    for jn, why in sorted(((ci.get("release") or {}).get("welded") or {}).items()):
        if jn in movable:
            continue
        x = extras.get(jn) or {}
        ty = ci.get("target_joint_type") if jn == ci.get("target_joint") else x.get("type")
        rg = ci.get("target_joint_range") if jn == ci.get("target_joint") else x.get("range")
        joints.append({"name": jn, "type": {"hinge": "revolute", "slide": "prismatic"}.get(ty, ty),
                       "built": True, "verified": False,
                       "verified_reason": f"welded at rest: {why}", "range": rg,
                       "source": None})
    body_of = {}
    for g in range(m.ngeom):
        gn = name(mujoco.mjtObj.mjOBJ_GEOM, g)
        if gn:
            body_of[gn] = name(mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))
    parts = []
    for pn, gs in (ci.get("part_geoms") or {}).items():
        for link in sorted({body_of[g] for g in gs if g in body_of}):
            parts.append({"name": pn, "link": link})
    oname = ci.get("object_name")
    return {"id": aid, "source": {"dataset": source, "object_id": ci.get("object_id")},
            "split": split, "object": {"name": oname, "category": ci.get("category"),
                                       "text": oname},
            "joints": joints, "parts": parts,
            "links": [{"name": name(mujoco.mjtObj.mjOBJ_BODY, b)} for b in range(1, m.nbody)],
            "verdict_extra": {"release": ci.get("release") or {}}}


def range_kinds_of(a: dict, model_dir: Path) -> dict:
    """{joint: {kinds, old, source_range, src_units}} of the range audit (`range_audit` scan +
    classify) on a pseudo asset; `plan`'s `range_kinds` shape."""
    from simsure.refine import range_audit as RC
    from simsure.refine import range_audit as RS
    out = {}
    for r in RS.scan_asset(a, str(model_dir), str(model_dir)):
        c = RC.classify(r)
        out[r["joint"]] = {"kinds": c["kinds"], "old": r.get("range") or r.get("built_range"),
                           "source_range": r.get("src_range"), "src_units": r.get("src_units")}
    return out


def plan_at_apply(e: dict, src: Path, work: Path) -> dict:
    """Steps 2, 3, 7 planned on the input model ``src``. Fills ``e`` in place:
    - friction: joints the 20 N floor cap binds (`force_report` `cap_binds`: capped AND
      the new frictionloss is lower);
    - interior: every movable joint measured (`verify.mujoco.interior.measure`), closures
      in `INTERIOR_CLASSES` routed; no_interior only with a VLM flag (none: kept, untouched);
    - lids: `refine.lids.detect` candidates whose detached test passes on ``src``.
    Returns the record (`touched` = any step has work)."""
    from simsure.refine import friction as force_panel
    from simsure.refine.lids import detached as LD
    from simsure.refine.lids import detect as LDT
    from simsure.verify.mujoco import interior as I
    t = time.time()
    rec: dict = {}
    chk = force_panel._copy(src, work / "plan_friction")
    fr = _resize(chk, check_only=True)
    e["friction_joints"] = sorted(j for j in fr["capped"] if j in fr["changed"]
                                  and fr["changed"][j][1] < fr["changed"][j][0] * 0.999)
    shutil.rmtree(chk, ignore_errors=True)
    rec["friction_joints"] = e["friction_joints"]
    flagged = {v["joint"] for v in e.get("vlm") or []}
    js = list(_model_joints(src)["joints"])
    rows = I.measure(src, js) if js else []
    rec["interior_measured"] = [{k: r.get(k) for k in ("joint", "kind", "class", "error")}
                                for r in rows]
    for r in rows:
        if "error" in r or not I.is_closure(r):
            continue
        c = I.classify(r)
        if c not in INTERIOR_CLASSES:
            continue
        if c == "no_interior" and r["joint"] not in flagged:
            e["no_interior_kept"].append(r["joint"])
            continue
        e["interior"].append({"joint": r["joint"], "class": c, "run": "at_apply",
                              "box": bool(_box_row(r))})
    rec["interior"] = e["interior"]
    rec["no_interior_kept"] = e["no_interior_kept"]
    # an exported recovery has its real asset.json; a kept model gets a pseudo one
    aj = Path(e["dir"]) / "asset.json"
    a = json.loads(aj.read_text()) if not e.get("model_dir") and aj.is_file() else \
        pseudo_asset(src, e["id"], e["source"], e.get("split") or "articulated")
    sc = LDT.scan_asset(a, src / "model.xml", src) or {}
    cands = [r["joint"] for r in sc.get("joints") or [] if r.get("candidate")]
    rec["lid_candidates"] = cands
    passing, tests = [], {}
    for j in cands:
        root = work / "plan_lid_root"
        (root / "sim").mkdir(parents=True, exist_ok=True)
        if not (root / "sim" / "fixed_main").exists():
            (root / "sim" / "fixed_main").symlink_to(src.resolve())
        try:
            tr = LD.test_one(root, j, work / f"plan_lid_{j}")
            tests[j] = {"all_ok": bool(tr.get("all_ok")), "pick": tr.get("pick")}
        except Exception as ex:                                        # noqa: BLE001
            tests[j] = {"all_ok": False, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
        if tests[j]["all_ok"]:
            passing.append({"joint": j, "pick": tests[j]["pick"]})
    rec["lid_tests"] = tests
    if passing:
        e["lid"] = passing[0]
        if passing[1:]:
            e["lids_extra"] = passing[1:]
    rec["touched"] = bool(e["range"] or e["friction_joints"] or e["interior"] or e["vlm"]
                          or e["lid"])
    rec["seconds"] = round(time.time() - t, 1)
    return rec


def untouched_row(r: dict, e: dict | None = None) -> dict:
    """A recovered asset no v8 step touches: it ships its kept model as the re-judge left
    it (like an untouched released asset)."""
    return {"id": r["id"], "source": r["source"], "key": r["key"],
            "model_dir": r.get("released_model"), "old_verdict": r.get("old_verdict"),
            "recovered_verdict": r.get("recovered_verdict"),
            "joints": released_joints(e or {}) if e else None,
            "plan_at_apply": {k: v for k, v in (r.get("plan_at_apply") or {}).items()
                              if k != "interior_measured"}}


# ============================================================================ inputs
def load_joint_flags(path: Path | None) -> tuple[list[dict], dict]:
    """(vlm, reask) of an asset's VLM joint-review flags, in the shape the steps read.

    ``path`` = the asset's `priors/joint_flags.json`, in either shape:
    - the release's: {joint: {type, accept, reasons ([] = accepted), confidence, ...,
      released, reask?}}; `reask` = {accept, reasons, confidence, range_old, range_new,
      why}, or {judged: false, why} for a joint the re-ask could not judge;
    - flag rows (a list of {joint, reasons, confidence, ...}: flagged joints only, no
      re-ask), as the equivalence fixtures carry them.

    vlm = the flagged joints, by name: [{joint, reasons, confidence}]; reask =
    {joint: {still_flagged, reasons, confidence, range_new}} of every judged re-ask.
    None -> ([], {}): no D5, no `vlm_flag`."""
    if path is None:
        return [], {}
    d = json.loads(Path(path).read_text())
    if isinstance(d, list):
        js = {r["joint"]: {"reasons": r.get("reasons"), "confidence": r.get("confidence")}
              for r in d}
        return [{"joint": j, **v} for j, v in sorted(js.items())], {}
    if not isinstance(d, dict):
        raise ValueError(f"{path}: expected a joint -> row object or a list of flag rows")
    vlm, reask = [], {}
    for j, v in sorted(d.items()):
        if v.get("reasons"):
            vlm.append({"joint": j, "reasons": v.get("reasons"),
                        "confidence": v.get("confidence")})
        ra = v.get("reask")
        if not isinstance(ra, dict) or ra.get("accept") is None:
            continue
        reask[j] = {"still_flagged": not ra["accept"], "reasons": ra.get("reasons"),
                    "confidence": ra.get("confidence"), "range_new": ra.get("range_new")}
    return vlm, reask


_NO_VERDICT = {"ship_tier": None, "accepted": None, "failure": None, "profile": None,
               "failed_gates": None}


class AlreadyFinalized(ValueError):
    """The model already carries `convert_info.v8_apply`: the steps run once."""


def refuse_finalized(model: Path) -> None:
    """Raise :class:`AlreadyFinalized` when the model dir ``model`` (`model.xml` +
    `convert_info.json`) already had the v8 steps applied."""
    ci = json.loads((Path(model) / "convert_info.json").read_text())
    if "v8_apply" in ci:
        raise AlreadyFinalized(f"{model}: the v8 steps were already applied "
                               f"(convert_info.v8_apply {ci['v8_apply'].get('steps')})")


def entry_for(model_dir: Path, source: str, oid: str, *, joint_flags: Path | None = None,
              arm: str | None = None, old: dict | None = None,
              prov_model_dir: Path | None = None, split: str | None = None,
              fresh: bool = False, allow_v8: bool = False) -> dict:
    """The per-asset entry :func:`apply_one` runs.

    ``model_dir``: an export dir (`asset.json` + `sim/fixed_main/`; its verdict, release
    arm and joints are the reference) or a bare model dir (`model.xml` +
    `convert_info.json`; ``arm``, ``old`` verdict and ``prov_model_dir`` come from the
    caller, the joints from the model: `pseudo_asset`).

    Step 1 is planned here: rebuild when the range audit of the model's own
    `convert_info` finds a `widened` / `floored` joint. Steps 2, 3, 7 are planned by
    :func:`plan_at_apply` at apply time; D5 reads ``joint_flags`` (:func:`load_joint_flags`).
    A model that already carries `convert_info.v8_apply` is refused unless ``allow_v8``.

    ``fresh``: a model today's converter just built (`simsure refine --arm release`). No
    range rebuild (the build already ran today's range and friction-cap rules, so steps 1
    and 2 find nothing), and a model with a movable joint is hull-merged even when no
    other step has work: merging only touched assets would tie the merge to triggers the
    build has already absorbed (a range or cap fix of an old model). A model with no
    movable joint gets no v8 step (the re-test is per joint: it would call a rigid asset a
    rigid fallback)."""
    model_dir = Path(model_dir)
    aid = f"{source}/{oid}"
    if (model_dir / "asset.json").is_file():
        m = asset_meta(str(model_dir))
        if m is None:
            raise ValueError(f"{model_dir}/asset.json: unreadable")
        if (m["source"], m["object_id"]) != (source, oid):
            raise ValueError(f"{model_dir}/asset.json is {m['source']}/{m['object_id']}, "
                             f"not {aid}")
        src = model_dir / "sim" / "fixed_main"
        a = json.loads((model_dir / "asset.json").read_text())
        e = {"key": key_of(m["id"]), **{k: m[k] for k in (
            "id", "source", "object_id", "split", "arm", "prov_model_dir", "old", "dir")},
             "joints_released": m["joints"]}
        if arm is not None:
            e["arm"] = arm
    else:
        src = model_dir
        split = split or ("articulated" if _model_joints(src)["joints"] else "rigid")
        a = pseudo_asset(src, aid, source, split)
        e = {"key": key_of(aid), "id": aid, "source": source, "object_id": oid,
             "split": split, "arm": arm or "release_v6",
             "prov_model_dir": str(prov_model_dir) if prov_model_dir else None,
             "model_dir": str(src), "dir": str(src), "old": dict(old or _NO_VERDICT),
             "joints_released": {j["name"]: {k: j.get(k) for k in (
                 "type", "built", "range", "verified", "verified_reason", "frictionloss")}
                 for j in a["joints"]}}
    if not allow_v8:
        refuse_finalized(src)
    rk = range_kinds_of(a, src)
    vlm, reask = load_joint_flags(joint_flags)
    e.update(range=not fresh and any(REBUILD_KINDS & set(v["kinds"]) for v in rk.values()),
             range_kinds=rk, friction_joints=[], interior=[], vlm=vlm, no_interior_kept=[],
             lid=None, plan_at_apply=True, fresh=fresh)
    if reask:
        e["reask"] = reask
    return e


# ====================================================================== per-asset helpers
def _same_range(a, b, tol: float = 1e-4) -> bool:
    return a is not None and b is not None and len(a) == len(b) and \
        max(abs(float(x) - float(y)) for x, y in zip(a, b)) <= tol


def d5_pick(flagged: dict, welded: set, present: set, range_changed, rebuilt_leaf,
            lid_joints, *, source: str, reask: dict | None = None,
            ranges: dict | None = None) -> tuple[dict, list, list, dict]:
    """Step 4 (D5) for VLM-``flagged`` joints still in the model: (welds {joint: flag},
    re-asks, exemptions, vlm_flag {joint: flag}).

    A joint whose range the rebuild changed or whose leaf was re-segmented / split is
    decided by its VLM re-ask (``reask`` = {joint: {still_flagged, reasons, confidence,
    range_new}}, judged on the released model): cleared -> kept, no flag; still flagged -> as
    a first flag. Not judged, or its range now differs from the judged model's -> `vlm_reask`.
    A flag in a source outside `[v8] d5_sources` never welds: `vlm_flag[joint]` = {reasons,
    confidence}. In a D5 source a lid joint that passes the detached test keeps its joint
    (`D5_EXEMPT_LID`, when `[v8] d5_lid_exempt`); the rest weld."""
    d5, reask_l, exempt, vflag = {}, [], [], {}
    rules = _rules()
    weld_src = source in rules.d5_sources
    for j, v in flagged.items():
        if j in welded or j not in present:
            continue
        flag = {"reasons": v.get("reasons"), "confidence": v.get("confidence")}
        if j in range_changed or j in rebuilt_leaf:
            ra = (reask or {}).get(j)
            stale = bool(ra) and j in range_changed and ranges is not None and \
                not _same_range(ranges.get(j), ra.get("range_new"))
            if not ra or stale:
                reask_l.append({"joint": j, "reasons": v.get("reasons"),
                                "why": "range changed in the rebuild" if j in range_changed
                                else "leaf re-segmented / split",
                                **({"stale": "range differs from the re-asked model"}
                                   if stale else {})})
                if not weld_src:
                    vflag[j] = {**flag, "reask": "pending"}
                continue
            if not ra.get("still_flagged"):
                continue
            flag = {"reasons": ra.get("reasons") or v.get("reasons"),
                    "confidence": ra.get("confidence"), "reask": "still_flagged"}
        if not weld_src:
            vflag[j] = flag
        elif j in lid_joints and rules.d5_lid_exempt:
            exempt.append({"joint": j, "why": D5_EXEMPT_LID, "vlm_reasons": flag["reasons"]})
        else:
            d5[j] = flag
    return d5, reask_l, exempt, vflag


def _mass_why(old: Path, new: Path) -> list[str]:
    """Why the mass moved: body masses that changed, then parts whose build branch changed
    (a rebuild with current code applies the solid-dense mass cap to assets released
    before it), from the two dirs' convert_info."""
    def ci(d):
        p = Path(d) / "convert_info.json"
        return json.loads(p.read_text()) if p.exists() else {}
    a, b = ci(old), ci(new)
    ma, mb = a.get("masses_kg") or {}, b.get("masses_kg") or {}
    pa, pb = a.get("mass_build_parts") or {}, b.get("mass_build_parts") or {}
    out = [f"{k} {ma[k]:.3g}->{mb[k]:.3g} kg" for k in sorted(set(ma) & set(mb))
           if abs(mb[k] - ma[k]) > MASS_TOL * max(abs(ma[k]), 1e-9)]
    for k in sorted(pb):
        o, v = pa.get(k) or {}, pb[k] or {}
        if o.get("build") != v.get("build"):
            out.append(f"part {k} ({v.get('name')}) build {o.get('build')}->{v.get('build')}"
                       + (" (solid-dense cap)" if v.get("solid_capped") else ""))
    return out or ["no per-part record explains it"]


def _model_joints(d: Path) -> dict:
    """{name: {type, range, frictionloss}} of the hinge/slide joints of ``d/model.xml``,
    plus the total and per-body mass."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(Path(d) / "model.xml"))
    out = {}
    for j in range(m.njnt):
        t = int(m.jnt_type[j])
        if t not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        out[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] = {
            "type": "hinge" if t == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide",
            "range": [round(float(x), 6) for x in m.jnt_range[j]],
            "frictionloss": round(float(m.dof_frictionloss[m.jnt_dofadr[j]]), 6)}
    return {"joints": out, "mass_kg": round(float(m.body_mass.sum()), 6),
            "n_colliders": int(sum(1 for g in range(m.ngeom)
                                   if m.geom_contype[g] or m.geom_conaffinity[g]))}


def _materialize(src: Path, dst: Path) -> Path:
    """A real copy of a model dir (symlinked `meshes/` followed): later steps write
    into it (the split, the merge) and the release must stand alone."""
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, symlinks=False)
    return dst


def _build_rows(e: dict) -> dict:
    """The kept ship's `build.json` rows by joint (multi-joint released models only)."""
    md = e.get("prov_model_dir")
    if not md or Path(md).name != "release":
        return {}
    b = Path(md).parent / "build.json"
    try:
        return {r["joint"]: r for r in json.loads(b.read_text()).get("joints") or []
                if r.get("joint")}
    except (OSError, ValueError):
        return {}


def rebuild(e: dict, work: Path, stage) -> dict:
    """Step 1: the asset rebuilt from source at its release arm with the current code
    (`refine.multijoint.build`, single joints included), then its per-material friction stamped
    (`friction.stamp_xml`, with the `release_v7` rung's converter, as released models carry).
    ``stage(source, object_id, scratch) -> (src_root, oid, converter_for)`` stages the
    source object (the caller's source registry: `runner.release_run.rebuild_stage`).
    Returns {ship_dir, build_rows, stamp}."""
    from simsure.refine import friction as FS
    from simsure.refine.multijoint import build as build_all_joints
    work = Path(work)
    if stage is None:
        raise RuntimeError("range rebuild needs a source stager (`stage=`); none given")
    root, oid, cfor = stage(e["source"], e["object_id"], work / "stage")
    t = time.time()
    # The Objaverse-art prior is an input file (`--prior-dir`), never re-asked. The record
    # field `ova_prior`: `already` when the prior answers sit beside the stage, else `missing`.
    prior = None
    if e["source"] == "objaverse_art":
        from simsure.priors.overlay import PRIOR_ANSWER_FILES
        prior = {"already": True} if any(
            (Path(root) / oid / f).is_file() for f in PRIOR_ANSWER_FILES) else {"missing": True}
    b = build_all_joints(oid, e["arm"], root, work / "mj", cfor=cfor, single_ok=True)
    ship = Path(b["ship_dir"])
    conv = cfor(oid, "release_v7", work / "v7", root)
    info = json.loads((ship / "convert_info.json").read_text())
    xml, st = FS.stamp_xml((ship / "model.xml").read_text(), conv, info)
    atomic_write(ship / "model.xml", xml)
    info["friction_stamp"] = {**st, "rung": "release_v7 friction (stamped after the v8 rebuild)"}
    atomic_write(ship / "convert_info.json", json.dumps(info, indent=1, default=str))
    return {"ship_dir": str(ship), "seconds": round(time.time() - t, 1),
            "build_rows": {r["joint"]: r for r in b["joints"] if r.get("joint")},
            "stamp": st, "consistent": b.get("consistent"),
            "unmatched": b.get("unmatched_shipped_joints"), "ova_prior": prior,
            "prior_source": info.get("prior_source")}


def _fl(d: Path) -> dict:
    return {j: v["frictionloss"] for j, v in _model_joints(d)["joints"].items()}


def _resize(d: Path, only=None, check_only: bool = False) -> dict:
    """Frictionloss re-sized with the 20 N floor cap (`force_panel.resize`, the
    converter's own `_joint_resistance`), written only for the joints in ``only`` (None =
    every joint); the other joints keep their released value (SimReady/Palatial joints
    with authored or zero friction are not re-sized as a side effect). ``check_only``:
    measure, write nothing. Returns {changed: {joint: [old, new]}, capped, written}."""
    import re

    from simsure.refine.convert import mjcf_edit
    from simsure.refine import friction as force_panel
    p = Path(d) / "model.xml"
    xml0 = p.read_text()
    fl0 = _fl(d)
    res = force_panel.resize(Path(d), cap=True)
    fl1 = _fl(d)
    changed = {j: [fl0[j], fl1[j]] for j in fl1
               if j in fl0 and abs(fl0[j] - fl1[j]) > 1e-6 * max(1.0, abs(fl0[j]))}
    write = set(changed) if only is None else set(changed) & set(only)
    if check_only or write != set(changed):
        txt = xml0
        if not check_only:
            for j in sorted(write):
                tag = re.search(r'<joint\b[^>]*\bname="' + re.escape(j) + r'"[^>]*/>', xml0)
                dm = re.search(r'\sdamping="([^"]*)"', tag.group(0)) if tag else None
                txt = mjcf_edit._set_joint_attrs(txt, j, fl1[j], float(dm.group(1)) if dm else 0.0)
        atomic_write(p, txt)
    return {"changed": {j: changed[j] for j in sorted(changed)},
            "written": sorted(write) if not check_only else [],
            "capped": sorted(r["joint"] for r in res if r.get("floor_capped"))}


def _weld(cur: Path, joints: dict, dst: Path) -> Path:
    """Weld ``joints`` ({name: why}) at rest; every other hinge/slide stays movable."""
    from simsure.verify.mujoco import multijoint as MJ
    js = _model_joints(cur)["joints"]
    work = dst.with_name(dst.name + "_rel")
    shutil.rmtree(work, ignore_errors=True)
    MJ.release_model(cur, [j for j in js if j not in joints], work, welded=joints)
    _materialize(work, dst)
    shutil.rmtree(work, ignore_errors=True)
    return dst


def _verdict(rt: dict) -> dict:
    return {k: rt.get(k) for k in ("ship_tier", "accepted", "failure", "failed_all",
                                   "failed_gates", "profile", "movable", "welded", "tags",
                                   "error")}


def _safe_retest(model: Path, work: Path, arm: str, oid: str, rows: dict) -> dict:
    from simsure.refine import interior_repair as IR
    t = time.time()
    try:
        r = IR.retest(model, work, arm, oid, rows)
    except Exception as ex:                                            # noqa: BLE001
        r = {"error": f"{type(ex).__name__}: {str(ex)[:300]}",
             "trace": traceback.format_exc()[-1500:], "accepted": None}
    r["seconds"] = round(time.time() - t, 1)
    return r


def apply_one(e: dict, out: Path, *, stage=None, run: str = RUN,
              keep_work: bool = False) -> dict:
    """Steps 1-7 (module doc) on one asset entry (:func:`entry_for`). Writes under ``out``:
    `models/<key>/sim/fixed_main/` (the corrected model), `results/<key>.json` (the
    result record, returned) and `work/<key>/` (scratch, removed unless ``keep_work``).
    ``stage``: the source stager step 1 needs (:func:`rebuild`); ``run``: the label the
    record and `convert_info.v8_apply` carry."""
    from simsure.refine import hull_merge as HM
    from simsure.refine import interior_repair as IR
    from simsure.verify.mujoco import interior as I
    t0 = time.time()
    key, oid, arm = e["key"], e["id"], e["arm"]
    out_dir = Path(out)   # `out` is reused below for an interior row
    work = out_dir / "work" / key
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    final_root = out_dir / "models" / key
    final = final_root / "sim" / "fixed_main"
    src = released_model(e)
    rec: dict = {"key": key, "id": oid, "source": e["source"], "released_dir": e["dir"],
                 "released_model": str(src),
                 "arm": arm, "old_verdict": e["old"], "steps": [], "welded": [],
                 "reseg": [], "splits": [], "vlm_reask": [], "d5_exempt": [], "vlm_flag": {},
                 "notes": [], "config": _rules().record(), "run": run}
    if e.get("plan_at_apply"):
        # steps 2, 3, 7 planned here on the input model; a recovered asset carries its
        # re-judge verdict (`recovered`)
        if "recovered" in e:
            rec["recovered_verdict"] = e["recovered"]
        rec["plan_at_apply"] = plan_at_apply(e, src, work)
        if not rec["plan_at_apply"]["touched"] and not (
                e.get("fresh") and e.get("split") == "articulated"):
            rec["outcome"] = "untouched"
            return _finish(rec, t0, work, out_dir, keep_work)
    lid_joints = {x["joint"] for x in [e.get("lid")] + (e.get("lids_extra") or []) if x}
    before = _model_joints(src)
    rec["before"] = before
    rows = _build_rows(e)
    cur = _materialize(src, work / "s0")
    range_changed: set[str] = set()
    # ---- 1. range rebuild
    if e["range"]:
        progress.step(oid, "final steps: range rebuild")
        b = rebuild(e, work / "build", stage)
        rows = b.pop("build_rows")
        cur = _materialize(Path(b.pop("ship_dir")), work / "s1")
        rec["rebuild"] = b
        rec["steps"].append("range_rebuild")
        old_ps = json.loads((src / "convert_info.json").read_text()).get("prior_source")
        if old_ps != b.get("prior_source"):
            # the build would differ in mass / grounding / size, not just the range
            raise RuntimeError(f"rebuild read prior {b.get('prior_source')!r}, the release "
                               f"read {old_ps!r}: not shipped")
        new = _model_joints(cur)["joints"]
        rec["range_edit"] = {}
        for j in sorted(set(new) | set(before["joints"]) | set(e.get("range_kinds") or {})):
            old_r = (before["joints"].get(j) or {}).get("range") or \
                ((e.get("range_kinds") or {}).get(j) or {}).get("old")
            new_r = (new.get(j) or {}).get("range")
            ch = (old_r is None) != (new_r is None) or (
                old_r is not None and max(abs(a - b) for a, b in zip(old_r, new_r)) > 1e-5)
            if ch:
                range_changed.add(j)
            rec["range_edit"][j] = {"old": old_r, "new": new_r, "changed": bool(ch),
                                    "edit_released": ((e.get("range_kinds") or {}).get(j) or {}).get("kinds")}
        lost = sorted(set(before["joints"]) - set(new))
        if lost:
            rec["notes"].append(f"rebuilt ship lacks released joints {lost}")
    # ---- 2. friction cap
    if e["range"]:
        # the rebuilt ship was sized by today's converter (cap on): a check, no write
        rec["friction"] = {"planned_joints": e["friction_joints"],
                           "rebuilt_check": _resize(cur, check_only=True)}
        if e["friction_joints"]:
            rec["steps"].append("friction_cap")
    elif e["friction_joints"]:
        rec["friction"] = {"planned_joints": e["friction_joints"],
                           **_resize(cur, only=e["friction_joints"])}
        rec["steps"].append("friction_cap")
    # ---- 3. interior
    flagged = {v["joint"]: v for v in e["vlm"]}
    welded: dict[str, dict] = {}
    rebuilt_leaf: set[str] = set()
    rules = _rules()
    for i, it in enumerate(e["interior"]):
        j, cls = it["joint"], it["class"]
        if cls not in rules.interior_classes:
            rec.setdefault("interior", []).append({**it, "outcome": "kept (class disabled)"})
            continue
        js = _model_joints(cur)["joints"]
        if j not in js:
            rec["notes"].append(f"interior {cls} {j}: joint not movable in the current model")
            continue
        if e["range"]:
            # re-measured on the rebuilt model: the class may have moved
            try:
                row = I.measure_joint(I.Model(cur), j)
                cls_now = I.classify(row)
            except Exception as ex:                                    # noqa: BLE001
                cls_now = f"error: {type(ex).__name__}"
            it = {**it, "class_rebuilt": cls_now}
            if cls_now not in INTERIOR_CLASSES:
                rec.setdefault("interior", []).append({**it, "outcome": "ok after rebuild"})
                continue
            if cls_now not in rules.interior_classes:
                rec.setdefault("interior", []).append({**it, "outcome": "kept (class disabled)"})
                continue
            cls = cls_now
        if cls == "no_interior" and j not in flagged:
            rec.setdefault("interior", []).append({**it, "outcome": "kept (no job A flag)"})
            continue
        progress.step(oid, f"final steps: interior repair or weld of {j} ({cls})")
        r = IR.repair_and_retest(None, j, cls, work / f"ir_{i}", arm, ship=cur, oid=oid,
                                 box_rule=True, weld_why=cls, retest_weld=False,
                                 build_rows=rows)
        out = {**it, "class_applied": cls, "outcome": r["outcome"],
               "attempts": [{k: a.get(k) for k in ("repair", "passed", "why", "moved_parts",
                                                    "final_class", "new_joint", "ship_tier",
                                                    "failure", "class_now")}
                            for a in r["attempts"]]}
        rec.setdefault("interior", []).append(out)
        if r["outcome"] != "welded" and repair_kind(r["outcome"]) not in rules.repairs:
            # the repair passed, but this kind does not ship: the released joint stands
            out["outcome_dropped"] = out.pop("outcome")
            out["outcome"] = "repair dropped (audit_D)"
            rec.setdefault("repair_dropped", []).append(
                {"joint": j, "class": cls, "repair": r["outcome"], "why": "audit_D",
                 **({"new_joint": r["new_joint"]} if r.get("new_joint") else {})})
            continue
        cur = _materialize(Path(r["model_dir"]), work / f"s3_{i}")
        if r["outcome"] == "welded":
            welded[j] = {"joint": j, "reason": cls, "step": "interior"}
        else:
            rebuilt_leaf.add(j)
            if r.get("new_joint"):
                rebuilt_leaf.add(r["new_joint"])
                rec["splits"].append({"joint": j, "new_joint": r["new_joint"]})
            else:
                rec["reseg"].append({"joint": j, "moved_parts": next(
                    (a.get("moved_parts") for a in r["attempts"] if a.get("moved_parts")), None)})
            # the leaf's mass changed: size its resistance as the converter would
            rec.setdefault("friction_after_repair", []).append(
                _resize(cur, only=[j] + ([r["new_joint"]] if r.get("new_joint") else [])))
    if e["interior"]:
        rec["steps"].append("interior")
    # ---- 4. D5
    now = _model_joints(cur)["joints"]
    d5, reask, exempt, vflag = d5_pick(
        flagged, set(welded), set(now), range_changed, rebuilt_leaf, lid_joints,
        source=e["source"], reask=e.get("reask"),
        ranges={j: v["range"] for j, v in now.items()})
    rec["vlm_reask"] += reask
    rec["d5_exempt"] += exempt
    rec["vlm_flag"] = vflag
    if d5:
        cur = _weld(cur, {j: "vlm_implausible" for j in d5}, work / "s4")
        for j, f in d5.items():
            welded[j] = {"joint": j, "reason": "vlm_implausible", "step": "D5",
                         "vlm_reasons": f.get("reasons"),
                         **({"reask": f["reask"]} if f.get("reask") else {})}
        rec["steps"].append("vlm_weld")
    rec["welded"] = sorted(welded.values(), key=lambda w: w["joint"])
    # ---- 5/6. hull merge + re-verify both
    # the slide range floor, re-applied on the geometry each candidate releases (welds,
    # carve and merge move the leaf AABBs the probe floor reads)
    from simsure.refine.convert import mjcf_edit
    floored = {"unmerged": mjcf_edit.raise_slides_to_probe_floor(cur, stage="v8_unmerged")}
    merged = _materialize(cur, work / "s5_merged")
    progress.step(oid, "final steps: hull merge")
    try:
        rec["hull_merge"] = {k: v for k, v in HM.merge_hulls(merged).items()
                             if k in ("hulls_before", "hulls_after", "merged", "dropped",
                                      "cap_met", "restored_input", "seconds")}
        floored["merged"] = mjcf_edit.raise_slides_to_probe_floor(merged, stage="v8_merged")
    except Exception as ex:                                            # noqa: BLE001
        rec["hull_merge"] = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
        merged = None
    rec["range_floored_probe"] = {k: v for k, v in floored.items() if v}
    progress.step(oid, "final steps: re-test the merged and the unmerged model")
    rt_u = _safe_retest(cur, work / "rt_unmerged", arm, oid, rows)
    rt_m = _safe_retest(merged, work / "rt_merged", arm, oid, rows) if merged else \
        {"error": "merge failed", "accepted": None}
    pick, why = HM.fallback_pick(rt_u, rt_m)
    rec["hull_merge"].update(pick=pick, why=why, unmerged=_verdict(rt_u), merged=_verdict(rt_m))
    rec["steps"].append("hull_merge" if pick == "merged" else "hull_merge_fallback")
    rt = rt_m if pick == "merged" else rt_u
    if rt.get("error"):
        rec.update(outcome="retest_error", error=rt["error"], trace=rt.get("trace"))
        return _finish(rec, t0, work, out_dir, keep_work)
    # D2: a deliberate weld of the last movable joint by these steps = verified rigid
    nv = _verdict(rt)
    ours = set(welded)
    if (nv["ship_tier"] == "verified_rigid_fallback" and rt.get("accepted")
            and not rt.get("joint_rows") and ours):
        nv["ship_tier_release"] = nv["ship_tier"]
        nv["ship_tier"] = "verified_rigid"
        nv["d2"] = "every movable joint welded by v8 (D2)"
    rec["new_verdict"] = nv
    _materialize(Path(rt["release_dir"]), final)
    info = json.loads((final / "convert_info.json").read_text())
    # the release model forgets earlier welds (`release_model` rewrites `release`): union
    rel = info.get("release") or {}
    rel_w = dict(rel.get("welded") or {})
    for w in welded.values():
        rel_w[w["joint"]] = f"welded: {w['reason']}"
    rel["welded"] = rel_w
    info["release"] = rel
    info["v8_apply"] = {"run": run, "steps": rec["steps"], "welded": rec["welded"],
                        "hull_merge": pick, "code_sha": _code_sha()}
    atomic_write(final / "convert_info.json", json.dumps(info, indent=1, default=str))
    for f in ("record.json",):
        if (src / f).exists() and not (final / f).exists():
            shutil.copy2(src / f, final / f)
    after = _model_joints(final)
    rec["after"] = after
    rec["mass"] = {"old_kg": before["mass_kg"], "new_kg": after["mass_kg"],
                   "rel": round(after["mass_kg"] / before["mass_kg"] - 1, 5)
                   if before["mass_kg"] else None}
    if rec["mass"]["rel"] is not None and abs(rec["mass"]["rel"]) > MASS_TOL:
        rec["notes"].append(f"mass changed {rec['mass']['rel']:+.1%}")
        rec["mass"]["why"] = _mass_why(src, final)
    # ---- joints table
    rec["joints"] = _joint_table(e, rec, after, rt, welded, range_changed)
    # ---- 7. lids
    rec["lids"] = []
    for lid in [x for x in [e.get("lid")] + (e.get("lids_extra") or []) if x]:
        if rules.lids_unflagged_only and lid["joint"] in flagged:
            rec["lids"].append({"joint": lid["joint"], "lid_modes": ["joint"],
                                "why": "job A flagged: joint mode only (audit C)"})
            continue
        progress.step(oid, f"final steps: lid test ({lid['joint']})")
        rec["lids"].append(_lid(final_root, lid, after, work))
    if any(x.get("lid_modes") == ["joint", "detached"] for x in rec["lids"]):
        rec["steps"].append("lids")
    # ---- verdict change + baseline when it moved
    old_t, new_t = (e.get("recovered") or e["old"] or {}).get("ship_tier"), nv["ship_tier"]
    rec["verdict_change"] = "same" if old_t == new_t else f"{old_t}->{new_t}"
    rec["change_kind"] = change_kind(rec)
    if rec["change_kind"] not in ("same", "d2_rigid"):
        progress.step(oid, "final steps: re-test the input model (verdict changed)")
        bl = _safe_retest(src, work / "rt_baseline", arm, oid, _build_rows(e))
        rec["baseline"] = _verdict(bl)
    rec["outcome"] = "done"
    return _finish(rec, t0, work, out_dir, keep_work)


def _joint_table(e, rec, after, rt, welded, range_changed) -> list[dict]:
    names = sorted(set(e["joints_released"]) | set(after["joints"]) | set(welded)
                   | set((rt.get("welded") or {})))
    out = []
    for j in names:
        rj = e["joints_released"].get(j) or {}
        row = {"name": j, "status": "movable" if j in after["joints"] else "welded",
               "verified": j in after["joints"], "verified_reason": None,
               "released_verified": rj.get("verified")}
        if j in welded:
            w = welded[j]
            row["welded_reason"] = w["reason"]
            row["verified_reason"] = ("vlm_implausible" if w["reason"] == "vlm_implausible"
                                      else f"welded: {w['reason']}")
        elif j not in after["joints"]:
            why = (rt.get("welded") or {}).get(j) or rj.get("verified_reason")
            row["welded_reason"] = why
            row["verified_reason"] = (why if not why or str(why).startswith("welded")
                                      else f"welded at rest: {why}")
        re_ = (rec.get("range_edit") or {}).get(j)
        rk = (e.get("range_kinds") or {}).get(j) or {}
        row["range_edit"] = {"released": rk.get("kinds"), "old": rk.get("old"),
                             "source": rk.get("source_range"), "src_units": rk.get("src_units"),
                             **({"rebuilt": re_["new"], "changed": re_["changed"]} if re_ else {})}
        if j in after["joints"]:
            row["range"] = after["joints"][j]["range"]
            row["frictionloss"] = after["joints"][j]["frictionloss"]
            if j in (rec.get("vlm_flag") or {}):
                row["vlm_flag"] = rec["vlm_flag"][j]
        out.append(row)
    return out


def _lid(final_root: Path, lid: dict, after: dict, work: Path) -> dict:
    from simsure.refine.lids import detached as LD
    j = lid["joint"]
    if j not in after["joints"]:
        return {"joint": j, "lid_modes": ["joint"], "why": "lid joint not movable in the final model"}
    try:
        t = LD.test_one(final_root, j, work / f"lid_{j}")
    except Exception as ex:                                            # noqa: BLE001
        return {"joint": j, "lid_modes": ["joint"], "why": f"test error {type(ex).__name__}: {str(ex)[:200]}"}
    if not t.get("all_ok"):
        why = [k for k in ("base_ok",) if not t.get(k)]
        a = (t.get("arms") or {}).get(t.get("pick")) or {}
        why += [k for k in ("lid_ok", "pair_ok") if not a.get(k)]
        return {"joint": j, "lid_modes": ["joint"], "why": "detached test failed: " + ",".join(why),
                "pick_released": lid.get("pick")}
    note = LD.write_detached(final_root, j, uncarve=t["pick"] == "uncarved")
    f = LD.export_field(note, t)
    f["pick_released"] = lid.get("pick")
    f["pick"] = t["pick"]
    return f


def _finish(rec: dict, t0: float, work: Path, out: Path, keep_work: bool = False) -> dict:
    rec["seconds"] = round(time.time() - t0, 1)
    atomic_write(Path(out) / "results" / f"{rec['key']}.json", json.dumps(rec, indent=1, default=str))
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return rec


def _code_sha() -> str:
    """The code identity recorded in `convert_info.v8_apply`: the short sha, or the whole `simsure-<version>` of an install with no sha."""
    from simsure.sim.records import git_commit
    sha = git_commit() or "unknown"
    return sha if sha.startswith("simsure-") else sha[:8]


# ============================================================================== merge
OVERLAY_KEYS = ("id", "source", "key", "released_dir", "model_dir", "model_files", "steps",
                "joints", "welded", "reseg", "splits", "vlm_reask", "lids", "lid_modes",
                "hull_merge", "old_verdict", "new_verdict", "verdict_change", "flip_reasons",
                "mass", "frame_recompute", "range_floored_probe", "d5_exempt", "vlm_flag",
                "keep_released", "repair_dropped", "config", "notes")


def model_refs_missing(model_dir: Path) -> list[str]:
    """Files every `model*.xml` in ``model_dir`` names (meshes, textures, via `meshdir` /
    `texturedir`) that are missing or resolve outside ``model_dir``: [] = self-contained."""
    import re
    model_dir = Path(model_dir)
    root = model_dir.resolve()
    bad = []
    for x in sorted(model_dir.glob("model*.xml")):
        t = x.read_text()
        cd = re.search(r'<compiler[^>]*>', t)
        cd = cd.group(0) if cd else ""
        dirs = {k: (re.search(k + r'="([^"]*)"', cd) or [None, ""])[1]
                for k in ("meshdir", "texturedir")}
        for tag, f in re.findall(r'<(mesh|texture|hfield|skin)\b[^>]*\bfile="([^"]+)"', t):
            base = dirs["texturedir"] if tag == "texture" else dirs["meshdir"]
            q = (model_dir / base / f)
            if not q.is_file() or not q.resolve().is_relative_to(root):
                bad.append(f"{x.name}:{f}")
    return bad


def released_joints(e: dict) -> list[dict]:
    """The released `asset.json` joints as overlay `joints[]` rows (keep_released rows)."""
    return [{"name": j, "status": "released", "verified": v.get("verified"),
             "verified_reason": v.get("verified_reason"), "released_verified": v.get("verified"),
             "range": v.get("range"), "frictionloss": v.get("frictionloss")}
            for j, v in sorted((e.get("joints_released") or {}).items())]


def v8_record(r: dict, e: dict | None = None, out: Path | None = None) -> dict:
    """The asset's v8 record from :func:`apply_one`'s result ``r`` (written under
    ``out``). A `keep_released` row releases the input model unchanged:
    its `model_dir`, verdict and joint fields are the input's (no v8 step applies); the
    v8 candidate it rejected is under `v8_candidate`."""
    final = Path(out or ".") / "models" / r["key"] / "sim" / "fixed_main"
    lids = [x for x in r.get("lids") or [] if x.get("lid_modes") == ["joint", "detached"]]
    o = {**r, "model_dir": str(final),
         "model_files": {"mjcf": "sim/fixed_main/model.xml",
                         **({"detached": "sim/fixed_main/model_detached.xml"} if lids else {})},
         "lid_modes": ["joint", "detached"] if lids else ["joint"],
         "lids": lids, "lids_not_detached": [x for x in r.get("lids") or [] if x not in lids],
         "frame_recompute": "range_rebuild" in (r.get("steps") or []),
         "hull_merge": {k: v for k, v in (r.get("hull_merge") or {}).items()
                        if k not in ("unmerged", "merged")}}
    o["flip_reasons"] = _flip_reasons(r) if r.get("verdict_change", "same") != "same" else []
    o["vlm_flag"] = r.get("vlm_flag") or {}
    if _rules().keep_released_regressed and regress_cause(r) == "ours":
        o["keep_released"] = "regressed"
        o["v8_candidate"] = {"model_dir": o["model_dir"], "steps": o.get("steps"),
                             "welded": o.get("welded"), "new_verdict": o.get("new_verdict"),
                             "flip_reasons": o["flip_reasons"]}
        rel = Path(r.get("released_model") or Path(r["released_dir"]) / "sim" / "fixed_main")
        o.update({"model_dir": str(rel), "model_files": {"mjcf": "sim/fixed_main/model.xml"},
                  "steps": [], "welded": [], "reseg": [], "splits": [], "vlm_reask": [],
                  "d5_exempt": [], "vlm_flag": {}, "repair_dropped": [], "lids": [],
                  "lid_modes": ["joint"], "lids_not_detached": [], "hull_merge": {},
                  "new_verdict": r.get("recovered_verdict") or r.get("old_verdict"),
                  "verdict_change": "same",
                  "flip_reasons": [], "mass": None, "frame_recompute": False,
                  "range_floored_probe": {},
                  "joints": released_joints(e or {}) if e else None})
    out = {k: o.get(k) for k in OVERLAY_KEYS}
    out["lids_not_detached"] = o["lids_not_detached"]
    if o.get("v8_candidate"):
        out["v8_candidate"] = o["v8_candidate"]
    if (e or {}).get("base_old"):
        out["base_old"] = e["base_old"]
    if r.get("recovered_verdict"):
        out["recovered_verdict"] = r["recovered_verdict"]
    return out


def _flip_reasons(r: dict) -> list[str]:
    nv, bl = r.get("new_verdict") or {}, r.get("baseline") or {}
    out = []
    if nv.get("failure"):
        out.append(f"new failure {nv['failure']} (gates {','.join(nv.get('failed_gates') or [])})")
    if bl:
        out.append("baseline re-test of the released model: "
                   + (f"{bl.get('ship_tier')} ({bl.get('failure')})" if not bl.get("error")
                      else f"error {bl['error'][:80]}")
                   + (" = same as new: code drift, not v8" if bl.get("ship_tier") == nv.get("ship_tier")
                      else " = as released: the v8 change moved it"
                      if bl.get("ship_tier") == (r.get("old_verdict") or {}).get("ship_tier") else ""))
    if r.get("welded"):
        out.append("v8 welds: " + ",".join(f"{w['joint']}={w['reason']}" for w in r["welded"]))
    lost = {j: w for j, w in (nv.get("welded") or {}).items() if j not in (bl.get("welded") or {})}
    if lost:
        out.append("re-test welded: " + "; ".join(f"{j} {w}" for j, w in sorted(lost.items())))
    hm = r.get("hull_merge") or {}
    if hm.get("pick"):
        out.append(f"hull merge {hm['pick']} ({hm.get('why')})")
    return out


def regress_cause(r: dict) -> str | None:
    """For a regressed asset: `drift` when the baseline re-test of the released model fails
    the same today (not v8), else `ours`. None when it did not regress."""
    if change_kind(r) != "regressed":
        return None
    bl = r.get("baseline") or {}
    return "drift" if bl.get("ship_tier") == (r.get("new_verdict") or {}).get("ship_tier") \
        else "ours"


def change_kind(r: dict) -> str:
    """same | d2_rigid (every movable joint welded by v8 on purpose: verified rigid by D2,
    the intended outcome) | regressed (was verified, is not now) | recovered (was not
    verified, is now) | other (still verified, another kind)."""
    old = str((r.get("recovered_verdict") or r.get("old_verdict") or {}).get("ship_tier"))
    nv = r.get("new_verdict") or {}
    new = str(nv.get("ship_tier"))
    if old == new:
        return "same"
    if nv.get("d2"):
        return "d2_rigid"
    ver = ("verified_articulated", "verified_rigid")
    if old in ver and new not in ver:
        return "regressed"
    if (r.get("recovered_verdict") and old == "verified_rigid_fallback" and new not in ver
            and not nv.get("accepted")):
        # a recovered rigid fallback (accepted, not verified) that v8 made fail
        return "regressed"
    if old not in ver and new in ver:
        return "recovered"
    return "other"
