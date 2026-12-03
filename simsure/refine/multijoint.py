"""Build an object once with every movable joint, then verify each joint on that model.

The verify side (`verify.mujoco.multijoint`, `verify.mujoco.perjoint`) checks a built
model; this module builds it with the source's converter and finishes it with the
refiner's edits, then hands it to verify:

* :func:`build`, in three steps:

  1. `ship/`: the multi-joint build, `pick_target`'s joint as `j_target`, the rest
     `j_<k>`.
  2. `v<i>/`: the same object built with articulation `i` as the target, ONLY to read
     what the converter decides per target (declared direction, hollow -> `exclude`,
     spinner, chain). The `ship/` build stands in for its own target's variant. The CoACD
     memo makes the geometry identical up to the hollow carve, which cuts every leaf in
     `ship/` but only its target in a variant. `signature` checks the rest (geoms,
     masses, joint frames, ranges), naming-independently, and matches a carved leaf by
     its visuals. The variant dirs are deleted after the build; their target fields are
     kept in `build.json`.
  3. The `ship/` `model.xml` gets each leaf's `exclude` pairs from its own variant, plus
     leaf<->leaf pairs that overlap at rest. Rest pose and joint resistance (damping,
     frictionloss) are decided once, on this finished model.
* :func:`sweep_object`: :func:`build`, then `perjoint.sweep_built` drives every joint.
* :func:`run_perjoint` / :func:`perjoint_and_a5`: the per-joint block of one arm record,
  the call every corpus runner makes per arm.
"""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
import time
from pathlib import Path

from simsure.core.arms import builds_release
from simsure.refine.convert import mjcf_edit
from simsure.verify.mujoco import multijoint as MJ
from simsure.verify.mujoco import perjoint as PJ
from simsure.verify.mujoco import release_model as RM
from simsure.verify.mujoco.dynamic import _gate
from simsure.core.fileio import atomic_write

_EXCLUDE = re.compile(r'<exclude body1="([^"]+)" body2="([^"]+)"/>')


class SingleJoint(RuntimeError):
    """Fewer than two emittable joints: nothing multi-joint to build."""


def build(oid: str, arm: str, src_root: Path, out: Path, *, cfor,
          single_ok: bool = False, keep_variants: bool = False,
          deadline: float | None = None) -> dict:
    """Write `out/ship` (+ `out/v<i>` while building) and return the build record (also
    `out/build.json`). ``cfor`` is the source's `converter_for`
    (`sources.base.get(name).converter_for`). ``deadline`` (`time.time()` value):
    variants not started by then are not built (`why` = `BUDGET_WHY`, `budget` True).

    Raises :class:`SingleJoint` when fewer than two joints are emittable, unless
    ``single_ok`` (the per-joint tier then still records why the others did not build).
    Every repair works here: rest pose and joint resistance are applied once to the
    finished `ship/` model, never per variant."""
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    full = {}

    def converter(sub: str):
        c = cfor(oid, arm, out / sub, src_root)
        c.multi_joint = True
        full.setdefault("repairs", c.repairs)
        # Rest pose and joint resistance are decided on the finished all-joints model (each
        # build excludes a different leaf, so each can settle differently).
        c.repairs = dataclasses.replace(c.repairs, rest_pose=False, frictionloss=False)
        return c

    ship = converter("ship")
    ship_info = ship.run()
    ship_dir = Path(ship.out)
    n_emitted = 1 + len(ship_info.get("extra_joints") or [])
    if n_emitted < 2 and not single_ok:
        raise SingleJoint(oid, n_emitted)
    sig = MJ.signature(ship_dir / "model.xml")
    arts = ship.articulations()

    joints, variants = [], []
    for i, art in enumerate(arts):
        rec = {"articulation": i, "source_name": art.terminal.name, "n_dof": art.n_dof}
        if i == getattr(ship, "picked_articulation", None):
            # `ship/` IS this articulation's variant (same target, same DOF): reading it
            # again would convert, and carve every leaf, a second time for nothing
            vi, vdir, vsig = ship_info, ship_dir, sig
        elif deadline is not None and time.time() > deadline:
            # the sweep budget ran out (`perjoint.sweep_budget_s`): not built, so not
            # driven; the release model welds it
            rec.update(built=False, why=MJ.BUDGET_WHY, budget=True)
            joints.append(rec)
            continue
        else:
            try:
                v = converter(f"v{i}")
                # its own leaf only: the variant is read for per-target decisions, and
                # carving every leaf in every variant costs N^2 carves (10x the time on
                # a 9-joint object). Its colliders then differ from `ship/`'s,
                # so its joint is matched by visuals (`signature`).
                v.carve_all_leaves = False
                v.target_index = i
                v.target_dof_index = art.chain.index(v.pick_dof(art))
                vi = v.run()
            except Exception as e:                                    # noqa: BLE001
                rec["built"] = False
                rec["why"] = f"{type(e).__name__}: {str(e)[:200]}"
                joints.append(rec)
                continue
            vdir = Path(v.out)
            vsig = MJ.signature(vdir / "model.xml")
            variants.append(vdir)
        driven = next((c.get("name") for c in vi.get("target_chain_links") or []
                       if c.get("driven")), art.terminal.name)
        # variant joint key -> `ship/` joint key: exact, else by the visuals (`signature`:
        # the hollow carve makes a leaf's colliders target-dependent)
        v2s = {vk: sig["jkey_of_vkey"][vv] for vv, vk in vsig["jkey_of_vkey"].items()
               if vv in sig["jkey_of_vkey"]}

        def to_ship(k):
            return k if k in sig["joints"] or k == "base" else v2s.get(k, k)
        vtk = vsig["jkey_of_body"].get(vi.get("target_body"))
        tk = to_ship(vtk)
        rec.update(built=True, source_name=driven,
                   joint=(sig["joints"].get(tk) or {}).get("name"),
                   matched_by="joint" if vtk in sig["joints"] else "visuals",
                   problems=MJ.differences(sig, vsig),
                   hollow_verified=vi.get("hollow_verified"),
                   handle_geom=vi.get("handle_geom"), handle_source=vi.get("handle_source"),
                   leaf_spinner=vi.get("leaf_spinner"), leaf_role=vi.get("leaf_role"),
                   range=vi.get("target_joint_range"),
                   continuous=vi.get("target_joint_source") == "group_info(continuous)",
                   target_info={k: v for k, v in vi.items()
                                if k in MJ.TARGET_KEYS or (k.startswith("target_joint_")
                                                        and k != "target_joint_range")},
                   joint_direction_pick=(vi.get("joint_direction_pick") or {}).get("j_target"))
        # which hollow repair this leaf got IN `ship/` (carve | yield | none | refused)
        rec["leaf_repair"] = (ship_info.get("leaf_carves") or {}).get(rec["joint"])
        if rec["joint"] is None:
            rec["problems"].append("variant target joint not found in the all-joints model")
        # the excludes this leaf gets as a target (vs the carcass and, nested, vs every
        # leaf it hangs off), re-addressed by moving group to the `ship/` bodies
        ex = _EXCLUDE.findall((vdir / "model.xml").read_text())
        rec["exclude"] = bool(ex)
        rec["_exclude_groups"] = [(to_ship(vsig["body_group"].get(b1)),
                                   to_ship(vsig["body_group"].get(b2))) for b1, b2 in ex]
        rec["_jkey"] = tk
        joints.append(rec)

    # The exclude set, by moving group: every leaf's own (vs the carcass and, nested, vs
    # the leaves above it), plus leaf<->leaf pairs whose colliders OVERLAP at rest where
    # either leaf takes the exclude. Without them a door can jam on a few mm of overlap
    # with its neighbour's hulls. Leaves that do not touch keep live contact.
    import mujoco
    gpairs: set = set()
    groups = set(sig["body_group"].values())
    for r in joints:
        for g1, g2 in r.pop("_exclude_groups", []):
            if g1 not in groups or g2 not in groups:
                r.setdefault("problems", []).append("exclude names a body the all-joints model lacks")
                continue
            gpairs.add((g1, g2))
    excl = {r["_jkey"] for r in joints if r.get("exclude") and r.get("_jkey") is not None}
    overlap = {p for p in _overlapping_leaves(ship_dir / "model.xml", sig)
               if p[0] in excl or p[1] in excl}
    gpairs |= overlap
    by: dict = {}
    for b, g in sig["body_group"].items():
        by.setdefault(g, []).append(b)
    pairs = sorted({(b1, b2) for g1, g2 in gpairs for b1 in by.get(g1, [])
                    for b2 in by.get(g2, []) if b1 != b2})
    for r in joints:
        r.pop("_jkey", None)
    atomic_write(ship_dir / "model.xml",
                 _with_excludes((ship_dir / "model.xml").read_text(), pairs))
    mujoco.MjModel.from_xml_path(str(ship_dir / "model.xml"))

    reps = full["repairs"]
    # rest pose before the joint resistance: the friction is sized from gravity in the
    # pose the all-joints model rests in
    rest = None
    if reps.rest_pose:
        from simsure.sim import restpose
        rest = restpose.standing_rest_pose(
            ship_dir, json.loads((ship_dir / "convert_info.json").read_text()),
            model_files=MJ.MODEL_FILES)
    resistance = None
    rest_clear = None
    if reps.frictionloss:
        # the no-slip pass the resistance writes makes a rest leaf-carcass overlap a
        # lock: cleared on the finished `ship/` model first (`convert.clear_rest_overlap`)
        rest_clear = mjcf_edit.clear_rest_overlap(ship_dir, reps)
        ship.repairs = reps
        ship.log.joint_resistance = []
        atomic_write(ship_dir / "model.xml",
                     ship._joint_resistance((ship_dir / "model.xml").read_text()))
        resistance = ship.log.joint_resistance
        if (ship_dir / "model_noexclude.xml").exists():
            t = (ship_dir / "model_noexclude.xml").read_text()
            for jr in resistance:
                if jr["frictionloss"] > 0:
                    t = mjcf_edit._set_joint_attrs(t, jr["joint"], jr["frictionloss"], 0.0)
            atomic_write(ship_dir / "model_noexclude.xml", t)
        mujoco.MjModel.from_xml_path(str(ship_dir / "model.xml"))

    shipped = sorted(r["joint"] for r in joints if r.get("joint"))
    names = [v["name"] for v in sig["joints"].values()]
    record = {"object_id": oid, "arm": arm, "ship_dir": str(ship_dir),
              "selected": ship_info.get("target_joint"), "n_articulations": len(arts),
              "n_joints_shipped": len(names), "joints": joints,
              "unmatched_shipped_joints": sorted(set(names) - set(shipped)),
              "exclude_pairs": pairs,
              "overlap_leaf_pairs": len(overlap),
              "duplicate_joint_keys": sig["n_joints"] - len(sig["joints"]),
              "consistent": all(not r.get("problems") for r in joints if r.get("built"))
              and sig["n_joints"] == len(sig["joints"])
              and not (set(names) - set(shipped))}
    info = json.loads((ship_dir / "convert_info.json").read_text())
    info["repairs"] = sorted(set(info.get("repairs") or [])
                             | {k for k in ("rest_pose", "frictionloss") if getattr(reps, k)})
    if rest is not None:
        info["rest_pose"] = rest
    if resistance is not None:
        info["joint_resistance"] = resistance
    if rest_clear is not None:
        info["rest_overlap_cleared"] = rest_clear
    info["multi_joint_build"] = {k: v for k, v in record.items() if k != "ship_dir"}
    atomic_write(ship_dir / "convert_info.json", json.dumps(info, indent=1, default=str))
    # the joint-range repair once more on the finished `ship/` model: rest pose / excludes move
    # the leaf AABBs
    if reps.joint_range:
        record["range_floored_probe"] = mjcf_edit.raise_slides_to_probe_floor(ship_dir, stage="ship")
    # `lid_mode` on the finished `ship/` model (the converter skips it when multi-joint)
    if getattr(ship, "lid_mode", "joint") != "joint" or getattr(ship, "lid_joints", None):
        ship.apply_lid_mode(ship_dir)
        record["lid_mode"] = ship.lid_rec
    atomic_write(out / "build.json", json.dumps(record, indent=1, default=str))
    if not keep_variants:
        for vdir in variants:
            shutil.rmtree(vdir.parent, ignore_errors=True)
    return record


def _with_excludes(text: str, pairs: list) -> str:
    """`text` with its `<contact>` block replaced by exactly `pairs`."""
    text = re.sub(r"  <contact>\n(    <exclude [^\n]*\n)*  </contact>\n", "", text)
    if not pairs:
        return text
    if text.count("  </worldbody>\n") != 1:
        raise RuntimeError("cannot place the contact excludes: no unique </worldbody>")
    return text.replace(
        "  </worldbody>\n",
        "  </worldbody>\n  <contact>\n" + "".join(
            f'    <exclude body1="{a}" body2="{b}"/>\n' for a, b in pairs)
        + "  </contact>\n")


def _overlapping_leaves(model_xml: Path, sig: dict) -> set:
    """(group, group) pairs of two different LEAVES whose colliders penetrate at qpos0."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(model_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    grp = sig["body_group"]
    out = set()
    for c in d.contact[:d.ncon]:
        if c.dist >= 0:
            continue
        g1 = grp.get(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]))
        g2 = grp.get(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]))
        if g1 is None or g2 is None or "base" in (g1, g2) or g1 == g2:
            continue
        out.add(tuple(sorted((g1, g2), key=str)))
    return out


def sweep_object(oid: str, arm: str, work: Path, src_root: Path | None = None,
                 *, cfor, sequential: bool = True,
                 budget_s: float | None = None) -> dict:
    """Build `oid` once with every joint (:func:`build`, ``cfor`` = the source's
    `converter_for`) and drive each (`perjoint.sweep_built`).

    BUDGET-AWARE (``budget_s``, default `perjoint.sweep_budget_s`): variant builds stop at
    `PERJOINT_BUILD_FRAC` of it, drives (in `perjoint._drive_order`, `j_target` always
    driven) and sequential retests and A5 at the full budget. A joint not reached is
    listed in `skipped_budget` (never in `joints`, the denominator) and the release
    model welds it as `multijoint.BUDGET_WHY`, so the object gets a verdict instead of
    being lost at the object budget."""
    from simsure.core import thresholds as T
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    t0 = time.time()
    budget = PJ.sweep_budget_s() if budget_s is None else float(budget_s)
    b = build(oid, arm, src_root, work / "mj", cfor=cfor,
              single_ok=True, deadline=t0 + T.PERJOINT_BUILD_FRAC * budget)
    return PJ.sweep_built(oid, b, arm, work, sequential=sequential, budget_s=budget, t0=t0)


def run_perjoint(oid: str, arm: str, work: Path, src_root: Path,
                 dataset: str | None = None, keep_as: tuple[str, str] | None = None,
                 release: bool | None = None, keep_root: Path | None = None,
                 keep_dst: Path | None = None, cfor=None) -> dict:
    """Build this object once with every joint and drive each with the others locked
    (`perjoint.sweep_object`): the per-asset battery (A8b, A6b fallback) per joint.
    ``cfor`` = the source's `converter_for` (the caller resolves ``dataset`` to it).

    At the release arm (``release`` None = :func:`builds_release`) it then builds and
    gates the release model (`perjoint.release_gate`) into ``perjoint.release``: the
    object verdict of a multi-joint object (`criteria.judge_object`). Only the release
    arm keeps models (`keep_ship`, under ``keep_root`` or at ``keep_dst``)."""
    sweep = sweep_object(oid, arm, Path(work), src_root=Path(src_root), cfor=cfor)
    out = RM.compact_perjoint(sweep)
    if release is None:
        release = builds_release(arm)
    if release:
        try:
            out["release"] = PJ.release_gate(Path(work) / "mj", sweep, arm)
        except Exception as e:                                        # noqa: BLE001
            out["release"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    src, name = keep_as or (dataset or "physxverse", oid)
    kept = RM.keep_ship(name, arm, Path(work) / "mj", src, root=keep_root, dst=keep_dst)
    if kept:
        out["kept_ship"] = kept
    if release and "error" not in out["release"]:
        rel_kept = Path(kept) / "release" if kept else None
        ok = rel_kept is not None and (rel_kept / "model.xml").is_file()
        # the scratch path dies with the scratch: only a kept model is a path to record
        out["release"]["model_dir"] = str(rel_kept) if ok else None
        out["release"]["kept"] = ok
    return out


def perjoint_and_a5(r: dict, oid: str, arm: str, work: Path, src_root: Path, *,
                    dataset: str | None = None, perjoint: bool = True,
                    keep_as: tuple[str, str] | None = None, keep_root: Path | None = None,
                    keep_dst: Path | None = None, cfor=None) -> None:
    """The per-joint block of one arm record, for every corpus runner (PhysX family and
    GRUtopia): `perjoint` on multi-joint objects, `A5_isolation` always (export gates on
    it; absent reads `not_measured`, which fails the object).

    The per-asset gates score the one joint `pick_target` chose with every other group
    welded; this probes each declared DOF the same way. Different denominators, so they
    never merge. One articulation: the per-asset build is that joint, so no rebuild. Needs ``articulated`` and ``n_articulations`` on ``r``. ``keep_as`` =
    (source, object key) names the kept `ship/` model when the dataset name or the oid
    is not unique (GRUtopia: default converter, oid reused across categories).
    ``keep_root``: keep the release arm's `ship/` and release models under it
    (`release_model.keep_ship`; None = keep none). ``keep_dst`` keeps them there instead
    (`sources.generic_urdf.gate`: a generated object belongs to no corpus).
    ``cfor`` = the converter the sweep builds with
    (`sources.base.get(dataset).converter_for`), handed down by the runner."""
    if perjoint and r.get("articulated") and int(r.get("n_articulations") or 0) > 1:
        _gate(r, "perjoint", lambda: run_perjoint(oid, arm, work, src_root,
                                                  dataset=dataset, keep_as=keep_as,
                                                  keep_root=keep_root, keep_dst=keep_dst,
                                                  cfor=cfor))
    r["A5_isolation"] = RM.a5_block(r, perjoint)
