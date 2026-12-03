"""Dynamic tier: the rollout gates on one built asset.

These gates need the simulator to run. No robot is involved, which keeps them cheap
and makes them a statement about the asset rather than about a grasp stack.

Per object, per arm:

============  ====================================================================
G1            settle on a floor as a FREE body — rests, or tips / slides / sinks?
G6            stability margin: centre of mass over the support polygon, then a shove
N1            divergence — NaN or a blown-up qacc anywhere in the rollout
A3            auto-actuation: does a leaf swing open under gravity alone, unheld?
G2 / A4       kinematic sweep of every joint: worst self-penetration, travel available
A6            force at the handle, carcass welded
A8            the same pull with the carcass free — does the asset stay put?
============  ====================================================================

The `direct` arm is not run here: with ``mass=1.0`` on every link and identity inertia,
settle, toppling and force-response verdicts are undefined, so an asset as shipped
cannot be evaluated dynamically without deriving mass first.

The gates above score the one joint `pick_target` chose, with every other movable
group welded. Every declared DOF is also swept the same way
(`refine.multijoint.run_perjoint`). The two are different denominators and are kept in
separate blocks.

This module runs the battery on one built asset (:func:`run_asset`). The pure record
readers are in `core.readings`, the per-joint block and release
model in `release_model`, and the per-object driver (stage, convert, budget) in
`runner.dynamic_run`.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from simsure.core import profiles as _profiles
from simsure.sim.rollouts.battery import floor_battery
# module level: the A6b gate's lambda closes over `force_probe`; imported inside a
# function it would raise NameError, which `_gate` would swallow into an `error` field.
from simsure.sim import floor_scene
from simsure.verify.mujoco import force_probe
from simsure.core.readings import (
    A6_RUNS_AS_FALLBACK,
    ARTICULATION_ATTRS,
    GATE_ATTRS,
    SPINNER_NA_GATES,
    SPINNER_NA_REASON,
    a6b_needed,
    gate_na,
    is_spinner,
    memory_full,
    n1_reading,
    welded_fallback_needed,
)


#: N5's sink threshold FLOOR (small objects); larger objects use `thresholds.n5_sink_mm`.
N5_SINK_MM = floor_scene.SINK_FAIL_MM


def _n5(rec: dict, floor) -> None:
    """Record N5 — contact sanity — for every profile, `mounted` included.

    Read off the floor battery (`rollouts.battery.floor_battery`): floor sink at rest,
    the deepest floor penetration and lowest collider over the tilt ramp (scale-correct
    dt and solref), and any fatal in either. ``floor(key)`` returns the battery's
    reading, running it once per object, so N5 adds no rollout of its own."""
    t = time.time()
    try:
        rec["N5_contact"] = floor("N5")
    except Exception as e:                                          # noqa: BLE001
        rec["N5_contact"] = {"error": f"{type(e).__name__}: {e}"}
    rec.setdefault("_seconds", {})["N5_contact"] = round(time.time() - t, 2)


def _gate(rec: dict, name: str, fn):
    """Run one gate, record it, and never let it take the whole object down."""
    t = time.time()
    try:
        rec[name] = fn()
    except Exception as e:                                          # noqa: BLE001
        rec[name] = {"error": f"{type(e).__name__}: {e}"}
    rec.setdefault("_seconds", {})[name] = round(time.time() - t, 2)


def profile_record(asset_dir: Path, info: dict | None = None) -> dict:
    """The profile this asset is scored under, and where its grounding came from.

    Stored on every dynamic record because the profile is the denominator of every
    rate: without it, a rate cannot be recomputed when the profile assignment changes,
    and `n/a` cannot be told from "we never asked".

    `grounding_class` is the VLM prior's pose answer (`standing`/`unposed`/`mounted`/
    `unknown`) from `convert_info.json`, or `None` when there is none; such an object
    scores as `standing` and is tagged, so an assumed pose stays distinguishable from a
    confident one.

    The pose has its own key because `grounding` already means other things: A1b's
    `free`/`welded` from `run_profile`, and the converter's `grounding: "freejoint"` on
    every rigid object. Reading `info["grounding"]` for the pose would return
    "freejoint" on every object.
    """
    # Load `convert_info.json` when the caller did not hand it over, so every call site
    # reads the same value. `None` and `"unknown"` are not interchangeable downstream:
    # `read_axes` treats `unknown` as a tagged assumption and `None` as an absent field.
    if info is None:
        try:
            info = json.loads((Path(asset_dir) / "convert_info.json").read_text())
        except (OSError, ValueError):
            info = {}
    out: dict = {"grounding_class": info.get(_profiles.GROUNDING_KEY),
                 "grounding_source": info.get(_profiles.GROUNDING_SOURCE_KEY),
                 # the profiler's support class; `thresholds.support_class` reads it
                 # off this record (without it the floor battery sees only grounding)
                 "support": info.get(_profiles.SUPPORT_KEY),
                 "prior_source": info.get("prior_source"),
                 # carried on the record for the same reason the profile is: it moves
                 # three gates into `n/a`, so a rate cannot be recomputed without it
                 "leaf_spinner": info.get("leaf_spinner"),
                 "range_role": info.get("range_role"),
                 "profile": None, "profile_gates": None}
    try:
        from simsure.core import profiles
        from simsure.verify.mujoco.static.asset import Asset
        prof = profiles.select_profile(Asset.load(asset_dir))
        out["profile"] = prof
        # what the dynamic tier RUNS: gating + the profile's diagnostics (A6, A8)
        out["profile_gates"] = sorted(profiles.MEASURED.get(prof, ()))
    except Exception as e:                                          # noqa: BLE001
        # A profile we cannot read is not a licence to skip gates: `_run_gate` falls
        # back to running everything, which is the strict direction.
        out["profile_error"] = f"{type(e).__name__}: {e}"
    return out


def _info_or_empty(asset_dir) -> dict:
    try:
        return json.loads((Path(asset_dir) / "convert_info.json").read_text())
    except (OSError, ValueError):
        return {}


def gate_runner(rec: dict, prof: dict, articulated: bool):
    """`gated(name, fn)`: run gate `name` into `rec`, or record it `n/a` when this asset's
    profile gates none of its attributes (or it is an open-fraction gate on a spinner).
    Shared by :func:`run_asset` and the per-joint tier (`perjoint.drive_joint`)."""
    gating = set(prof.get("profile_gates") or ())
    # The caller and the profile can disagree about whether this thing articulates:
    # a caller may pass `articulated=True` unconditionally, while `select_profile`
    # reads `target_joint` off the asset. When they disagree, the profile
    # would mark A3/A6/A8 `n/a` and hand the object a clean sheet on the only gates it
    # was run for. The caller wins, and the disagreement goes on the record.
    if articulated and gating and not (gating & ARTICULATION_ATTRS):
        rec["profile_disagrees_articulated"] = prof.get("profile")
        gating = set()

    spinner = is_spinner(prof)

    def gated(name: str, fn):
        """Run `name`, unless this asset's profile gates none of its attributes."""
        attrs = GATE_ATTRS[name]
        if gating and not (set(attrs) & gating):
            rec[name] = {"n/a": f"{'/'.join(attrs)} is not gated for profile "
                                f"{prof.get('profile')}",
                         "profile": prof.get("profile")}
            return
        if spinner and name in SPINNER_NA_GATES:
            rec[name] = {"n/a": SPINNER_NA_REASON, "leaf_spinner": True,
                         "profile": prof.get("profile")}
            return
        _gate(rec, name, fn)

    return gated


def run_drives(asset_dir: Path, rec: dict, gated, probe_kw: dict | None,
               handle: bool = True) -> dict:
    """The articulation battery: A8, A8b, then A6/A6b as the welded fallback. ``handle``
    False drops the two handle-force gates (A8, A6): the per-joint tier drives at the
    DOF only, where its acceptance (A6b ∪ A8b) is decided."""
    _gated = gated
    # --- Free base first, welded as the fallback -------------------------------
    #
    # A8 and A8b run first; A6/A6b run only when the free-base pair fails. Welded
    # probes largely measure the weld: with the carcass fixed to the world, the leaf
    # is driven into a body that cannot move and the contact resolves as
    # interpenetration past the 15 mm threshold, while a free asset recoils. (On
    # PhysXVerse, about half of welded drives failed on penetration against under 2 %
    # free.)
    #
    # So an asset that articulates free-standing needs no welded evidence: the harder
    # scene already passed. Welding helps only for assets the free scene rejects, where
    # it answers two questions: is anything recoverable with the carcass held still, and
    # was the floor what blocked it (A6 has no floor, so an asset that fails A8 and opens
    # welded shows the floor-blocked case directly).
    #
    # The skip is recorded as `not_run`, not `n/a`: `n/a` means the profile never asked,
    # and mixing the two would put them in one denominator. `gate_not_run` is the
    # predicate; `A6_RUNS_AS_FALLBACK` marks records written under this order.
    if handle:
        _gated("A8_free_base", lambda: _compact_freebase(asset_dir, probe_kw))
    # A8b: torque at the joint DOF with the base free -- the fourth cell of the
    # drive x base square, and the only one that avoids both artifacts above.
    _gated("A8b_free_dof", lambda: _compact_freebase_dof(asset_dir, probe_kw))
    rec[A6_RUNS_AS_FALLBACK] = True

    why = ("A8/A8b already opened it free-standing, which is the harder scene; "
           "welding can only add a weaker pass")
    if handle and welded_fallback_needed(rec):
        _gated("A6_force_probe", lambda: _compact_probe(asset_dir, probe_kw))
    elif handle and not gate_na(rec, "A6_force_probe"):
        rec["A6_force_probe"] = {"not_run": why, "fallback_for": "A8_free_base"}
    if not a6b_needed(rec):
        if not gate_na(rec, "A6b_joint_dof"):
            rec["A6b_joint_dof"] = {"not_run": why, "fallback_for": "A8_free_base"}
    else:
        # A6b takes the same `try_both_directions` as A6. The sign of "+q opens" is
        # inferred, and when it is wrong the probe drives the leaf into the carcass;
        # without the flag A6b would report `needs_more_than_k_max` on exactly the
        # wrong-sign assets the direction repair exists to recover.
        _gated("A6b_joint_dof",
               lambda: force_probe.probe_dof(
                   asset_dir,
                   try_both_directions=bool((probe_kw or {}).get("try_both_directions"))))
    return rec


def raise_memory(asset_dir: Path, factor: float) -> tuple[float | None, int]:
    """Multiply the arena of every model file in ``asset_dir`` by ``factor`` (capped at
    `thresholds.ARENA_MAX_MB`); returns (before MB, after MB) of `model.xml`."""
    from simsure.core import mjcf_text as C
    from simsure.core import thresholds as T
    before, after = None, None
    for name in ("model.xml", "model_noexclude.xml"):
        f = Path(asset_dir) / name
        if not f.exists():
            continue
        t = f.read_text()
        cur = C.model_memory_mb(t)
        new = int(min(max((cur or 13.0) * factor, T.ARENA_MIN_MB), T.ARENA_MAX_MB))
        tmp = f.with_suffix(".xml.tmp")
        tmp.write_text(C.with_memory(t, new))
        os.replace(tmp, f)
        if name == "model.xml":
            before, after = cur, new
    return before, after


def run_asset(asset_dir: Path, articulated: bool, **kw) -> dict:
    """:func:`run_asset_once`, re-run with a bigger arena while a rollout ran out of
    it (CNSTRFULL), up to `thresholds.ARENA_MAX_MB`. The record's
    ``memory`` says what was raised; a run still full at the cap leaves N1 unmeasured
    (`n1_reading`), never a pass."""
    from simsure.core import mjcf_text as C
    from simsure.core import thresholds as T
    xml = Path(asset_dir) / "model.xml"
    start = C.model_memory_mb(xml.read_text()) if xml.exists() else None
    rec = run_asset_once(asset_dir, articulated, **kw)
    steps = []
    while memory_full(rec):
        cur = C.model_memory_mb(xml.read_text()) if xml.exists() else None
        if cur is not None and cur >= T.ARENA_MAX_MB:
            break
        before, after = raise_memory(asset_dir, T.ARENA_RETRY_FACTOR)
        steps.append([before, after])
        rec = run_asset_once(asset_dir, articulated, **kw)
    rec["memory"] = {"arena_mb_start": start, "raised": steps,
                     "arena_mb": (C.model_memory_mb(xml.read_text())
                                  if xml.exists() else None),
                     "full": memory_full(rec)}
    return rec


def run_asset_once(asset_dir: Path, articulated: bool, *, stratum: str | None = None,
                   domain: str | None = None, probe_kw: dict | None = None,
                   profile: dict | None = None, drives: bool = True) -> dict:
    """The dynamic battery on one already-converted asset.

    ``drives`` False skips the opening drives (:data:`DRIVE_GATES`, recorded
    `not_run`): the multi-joint release model, whose joints were driven one by one on
    the ship (`perjoint.release_gate`).

    ``stratum``/``domain`` are the TAXONOMY pair (:func:`a3_class`), not the sample
    bucket, and gate A3's verdict only — the drift is measured either way. Leaving them
    `None` applies the strict rule.

    ``probe_kw`` are the opt-in A6/A8 behaviours this arm's repairs switch on
    (:func:`probe_kwargs`); `None` = the plain probes.

    ``profile`` is :func:`profile_record`'s dict; it decides which gates apply and which
    are `n/a`. `None` computes it from the asset.
    """
    import mujoco
    from simsure.sim import floor_scene, mount, restpose
    from simsure.sim import a3_settle as screen
    from simsure.core import thresholds as _thr

    probe_kw = dict(probe_kw or {})
    prof = profile if profile is not None else profile_record(asset_dir)
    rec: dict = {k: v for k, v in prof.items() if k != "profile_gates"}
    _gated = gate_runner(rec, prof, articulated)

    # G1, G6, I2 and N5 are readings of one floor scene: the settle
    # primitive then the tilt-ramp primitive (`rollouts.battery.floor_battery`).
    # Run lazily, once, by whichever of them the profile asks for first.
    battery: dict = {}

    def floor(key: str) -> dict:
        if not battery:
            try:
                battery.update(floor_battery(
                    asset_dir, support=_thr.support_class(prof)))
            except Exception as e:                                  # noqa: BLE001
                battery["_error"] = e
        if "_error" in battery:
            raise battery["_error"]
        return battery[key]

    _gated("G1_floor_settle", lambda: floor("G1"))
    _gated("G6_stability", lambda: floor("G6"))
    _gated("I2_slip", lambda: floor("I2"))
    if floor_scene.is_loose(asset_dir):
        # G1 settled a loose object in its test pose (floor_scene.scene_rotation). The
        # other probable poses are a G1 diagnostic.
        g1 = rec.get("G1_floor_settle")
        if isinstance(g1, dict) and "n/a" not in g1 and "error" not in g1:
            try:
                g1["rest_set"] = restpose.rest_set(asset_dir, top=floor("G1"))
            except Exception as e:                                  # noqa: BLE001
                g1["rest_set"] = {"error": f"{type(e).__name__}: {e}"}
        tp = restpose.test_pose(asset_dir)
        rec["test_pose"] = {k: tp.get(k) for k in (
            "test_pose_from", "quat",
            "rotation_deg", "prob", "tip_deg", "source", "rank", "n_poses")}
    # N5 is a diagnostic in no profile, recorded for every profile INCLUDING `mounted`
    # (a collider that tunnels or sinks is broken wherever the object belongs).
    _n5(rec, floor)

    if not articulated:
        rec["N1_divergence"] = n1_reading(rec)
        return rec

    mounted = mount.is_mounted(_info_or_empty(asset_dir))

    def welded_settle():
        # mounted: the mount scene (welded at the mount face + a plane there)
        m, d = mount.welded_scene(asset_dir)
        mujoco.mj_forward(m, d)
        watch = mount.WeldLoad(m) if mounted else None
        # the drift is measured on every joint; `rotating_part` joints (wheels,
        # spinners) are recorded but not counted (`profiles.GATE_EXEMPT_PART_CLASSES`).
        try:
            info = json.loads((asset_dir / "convert_info.json").read_text())
        except (OSError, ValueError):
            info = None
        out = screen._settle(m, d, stratum=stratum, domain=domain, info=info,
                             on_step=watch)
        if watch is not None:
            rec["N6_weld_load"] = watch.reading()
        return out

    def sweep():
        # The no-exclude model, when the converter wrote one. `model.xml` carries the
        # base<->leaf contact excludes, so sweeping it would always report 0 mm, and
        # leaf-into-carcass overlap is exactly what G2 exists to catch.
        xml = asset_dir / "model_noexclude.xml"
        if not xml.exists():
            xml = asset_dir / "model.xml"
        m, d = mount.welded_scene(asset_dir, xml.name)
        # pairs the noslip clear switched off by contact bits count here too
        from simsure.verify.mujoco.static.contact import live_contacts
        n_live = live_contacts(m)
        out = screen._sweep(m, d)
        if isinstance(out, dict):
            out["swept_model"] = xml.name
            out["contact_bits_reset"] = n_live
            if mounted:
                # A4: does the declared range drive a leaf into the mount plane?
                out["mount_plane"] = mount.plane_sweep(m, mujoco.MjData(m))
        return out

    if mounted:
        rec["mount"] = mount.describe(asset_dir)
    _gated("A3_auto_actuation", welded_settle)
    _gated("G2_A4_sweep", sweep)

    if drives:
        run_drives(asset_dir, rec, _gated, probe_kw)
    else:
        for g in DRIVE_GATES:
            rec[g] = {"not_run": DRIVES_PER_JOINT}
    rec["N1_divergence"] = n1_reading(rec)
    return rec


#: the opening drives `run_drives` writes; a release model (`perjoint.release_gate`)
#: skips them because each joint was already driven on its view of the ship
DRIVE_GATES = ("A8_free_base", "A8b_free_dof", "A6_force_probe", "A6b_joint_dof")


DRIVES_PER_JOINT = ("release model: opening is decided per joint on the ship "
                    "(`opens_perjoint`), not re-driven here")


#: What an A6 record drops. Everything else the probe returns is kept.
#:
#: A drop-list rather than a whitelist: a whitelist silently loses whatever the probe
#: learns to measure next (such as `rim_arm_m`, the lever arm, or `force_source`, the
#: force law). With a drop-list a new probe field reaches the record with no edit here.
A6_DROP = (
    # the full TraceVerifier summary: kilobytes per record, on every object and arm.
    # `gates` is its compaction and is kept.
    "verifier",
    # the asset DIRECTORY name, which is the object id the record is already keyed by
    "asset",
)


def _compact_probe(asset_dir: Path, probe_kw: dict | None = None) -> dict:
    """A6, trimmed for the corpus record — see :data:`A6_DROP`."""
    from simsure.verify.mujoco import force_probe
    v = force_probe.probe(asset_dir, **(probe_kw or {}))
    return {k: val for k, val in v.items() if k not in A6_DROP}


#: What an A8 record drops. Everything the free-base probe returns at top level (the
#: deciding rollout's motion, the carcass's motion, the verdicts, which rollout won and
#: the rest-pose search) is kept unless it is named here. A drop-list for the same
#: reason as :data:`A6_DROP`.
#:
#: `rim_arm_m` is not in this record because `probe_freebase` does not emit it.
A8_DROP = (
    "verifier",     # the full TraceVerifier summary; `gates` is its compaction
    "asset",        # the directory name = the object id the record is keyed by
    "base",         # the literal "free" on every record of this gate
)


#: The top-level fields a reader can rely on being there. Not the runtime filter (that
#: is :data:`A8_DROP`) but a tripwire: `tests/test_dynamic_wiring.py` asserts every one
#: of these survives compaction, so a rename upstream fails a test instead of quietly
#: reading `None`.
#:
#: Every one of these is the deciding rollout's: `probe_freebase` puts that run at top
#: level and mirrors the primary pull under `primary_*`, so fields from different
#: rollouts are never mixed in one row.
A8_EXPECTED = (
    # --- what the leaf did, on the run that decided ---
    "open_fraction", "opened", "returned", "simulatable", "degenerate_range",
    "range_too_small", "leaf_on_floor_frac", "floor_blocked", "force_N",
    # WHY `floor_blocked` can be False with `leaf_on_floor_frac` at 1.0: the target is a
    # spinner and a wheel on the ground is the mechanism working. Tri-state -- `None`
    # means the asset carried neither `leaf_spinner` nor `range_role`, i.e. nobody asked.
    # `floor_blocked_from_record` depends on it, so it belongs in the contract.
    "leaf_spinner",
    # --- what the carcass did, same run ---
    "max_lean_deg", "max_slide_m", "tipped", "skated", "force_per_asset_weight",
    # --- the verdicts ---
    # `articulates_free` fails on a lean; `articulates_free_soft` asks the ARTICULATION
    # question alone and leaves stability to G6, which measures it directly instead of
    # inferring it from what the carcass did during the pull.
    # `soft_only_pass` is the gap between them, so the two can be reconciled per asset.
    "articulates_free", "articulates_free_soft", "soft_only_pass",
    # --- which rollout decided, and what the others did ---
    # "probe_force" | "retest"
    "verdict_from", "force_sensitive", "tip_retest",
    "tipped_at_probe_force", "skated_at_probe_force",
    # always None (`freebase_probe.probe_freebase`)
    "alt_rest",
    # --- did the joint's sign have to be reversed to get this verdict ---
    "axis_flipped", "direction_retried", "flip_recovered",
    # the drive's one-label outcome, the flipped-axis diagnostic, a small span
    "outcome", "opens_flipped", "small_travel",
    # ...and whose annotation that direction came from, so a recovery can be split into
    # "our guess was wrong" and "the asset says it does not open that way"
    "declared_direction", "opposite_travel", "flip_refused",
    # --- the lever and the force law ---
    "force_source", "pull_point", "pull_height_m", "avail_range",
    # --- asset facts, identical across rollouts ---
    "total_mass_kg", "settle", "joint", "joint_type", "gates",
)


#: The primary pull's fields worth mirroring into the corpus record (the full
#: `freebase_probe.PRIMARY_MIRROR` is 27 keys): the discarded pull's motion, so "a
#: fair retest decided; the probe pull had thrown it" can be stated with numbers, and
#: its floor verdict, the flag that differs most between primary and deciding rollouts.
#:
#: `primary_tipped`/`primary_skated` are absent: they equal
#: `tipped_at_probe_force`/`skated_at_probe_force`, which are already kept. Two names
#: for one bit would drift apart.
A8_KEEP_PRIMARY = ("open_fraction", "opened", "floor_blocked", "leaf_on_floor_frac",
                   "range_too_small", "max_lean_deg", "max_slide_m",
                   "force_N", "force_per_asset_weight")


def _compact_freebase(asset_dir: Path, probe_kw: dict | None = None) -> dict:
    """A8, trimmed for the corpus record — see :data:`A8_DROP`.

    The `primary_*` mirror is a whitelist (:data:`A8_KEEP_PRIMARY`) where the top level
    is a drop-list: the mirror is a second copy of 27 fields the deciding rollout
    already carries, so keeping it whole would double the record for a discarded pull.
    """
    from simsure.verify.mujoco import freebase_probe
    v = freebase_probe.probe_freebase(asset_dir, **(probe_kw or {}))
    out = {k: val for k, val in v.items()
           if k not in A8_DROP and not k.startswith("primary_")}
    out.update({f"primary_{k}": v.get(f"primary_{k}") for k in A8_KEEP_PRIMARY})
    return out


def _compact_freebase_dof(asset_dir: Path, probe_kw: dict | None = None) -> dict:
    """A8b, trimmed for the corpus record.

    Same drop list as A6 (`verifier`, `asset`) plus the per-rung `trials`: A8b climbs up
    to ten rungs and each carries a dozen fields, most of which decided nothing. The
    rung that decided is at top level, and `k_open` / `k_diverged` /
    `k_carcass_moved` name which one it was.

    Only `try_both_directions` is forwarded.
    """
    from simsure.verify.mujoco import freebase_probe
    v = freebase_probe.probe_freebase_dof(
        asset_dir, write=False,
        try_both_directions=bool((probe_kw or {}).get("try_both_directions")))
    return {k: val for k, val in v.items() if k not in A6_DROP and k != "trials"}
