"""A8 / A8b free-base articulation, and the floor-battery entry points (G1, G6, I2, N5).

Every welded verdict (A6, A6b) props the carcass up. **A8** lands the asset on the floor
(:mod:`simsure.sim.floor_scene`), then runs the same drive as A6
(:func:`simsure.sim.rollouts.protocol.open_and_return`, same pull law and point) and asks whether the
leaf opens AND the carcass stays put (``tipped`` / ``skated``, measured from the landed
pose). A disproportionate pull that moves the carcass is retested at
``TIP_RETEST_FRAC`` of the asset's weight. **A8b** is the same rollout with a torque at
the joint DOF, swept over ``k`` like A6b.

G1/G6/I2/N5 are readings of one floor scene (settle, then tilt ramp),
:func:`simsure.sim.rollouts.battery.floor_battery`; this module keeps single-gate wrappers.
"""
from __future__ import annotations

import json
from pathlib import Path

from simsure.sim import probe_scenes as PS
from simsure.core import thresholds as T
from simsure.sim import floor_scene
from simsure.sim.probe_scenes import (
    FORCE_LAW_LEGACY_LIGHT,
    FORCE_LAW_TORQUE,
    GRAVITY,
    K_TORQUE_DEFAULT,
    _resolve,
    resolve_force_law,
)
from simsure.core.thresholds import (
    A6B_DIVERGED,
    A6B_NA,
    A6B_NEEDS_MORE_THAN_K_MAX,
    A6B_OPENED_UNCLEAN,
    A6B_OPENS,
)
from simsure.sim.rollouts.battery import floor_battery
from simsure.sim.rollouts.primitives import settle_pinned
from simsure.sim.rollouts.protocol import (
    K_SWEEP,
    drive_fields as _drive_fields,
    k_sweep,
    open_and_return,
    sweep_fields,
)
# the pure record readers live in `core.readings` so `criteria` and the Newton gates
# read them without MuJoCo
from simsure.core.readings import leaf_is_spinner


# Single-gate entry points: each runs the whole battery (one scene, one settle, one
# ramp) and returns its reading. `dynamic.run_asset` calls `floor_battery` once.
def stability_report(asset_dir, model_xml: str = "model.xml") -> dict:
    """**G6**: the critical tilt angle and its support-class verdict."""
    return floor_battery(asset_dir, model_xml)["G6"]


def slope_drop_report(asset_dir, model_xml: str = "model.xml") -> dict:
    """**I2**: the slip-onset angle against the contact's friction angle."""
    return floor_battery(asset_dir, model_xml)["I2"]


# --- A8 ------------------------------------------------------------------------
#: A tip/skate counts against the ASSET only if it survives a pull that is a modest
#: fraction of its own weight: a pull sized for a welded carcass can yank a free one over
#: (a small trash can topples at f/W 0.25, yet opens and stays put at half that).
TIP_RETEST_FRAC = T.TIP_RETEST_FRAC


def _freebase_rollout(asset_dir, info, force, model_xml: str, *,
                      try_both_directions: bool = False,
                      light_leaf_scaling: bool | None = None,
                      low_pull: bool = False, force_law: str | None = None,
                      force_k: float = K_TORQUE_DEFAULT,
                      drive_at_dof: bool = False) -> dict:
    """One free-base drive: land on the floor, drive the leaf, record what the leaf AND
    the carcass did. ``drive_at_dof`` = **A8b** (torque at the DOF; ``force`` is N·m on a
    hinge, N on a slide), else **A8** (force at the handle). One function for both, so
    they differ only in where the drive enters; pull law and point match the welded
    probe's (:func:`simsure.sim.probe_scenes.setup_pull`)."""
    law = resolve_force_law(force_law, light_leaf_scaling)
    model, data = floor_scene.build_floor_scene_reused(asset_dir, model_xml)
    qadr = floor_scene.free_joint_qadr(model)
    # 1) land, joints pinned at the authored q, then released: every arm starts
    #    the drive from the same pose. Not recorded (drop transients would dominate the
    #    drive's gates); a clean landing is G1's question, reported here as `settle`.
    settle_exploded = settle_pinned(model, data, seconds=floor_scene.SETTLE_SECONDS,
                                    dropped=False).fatal is not None
    settle = {
        "exploded": bool(settle_exploded),
        "tilt_deg": round(floor_scene.tilt_deg(data.qpos[qadr + 3:qadr + 7]), 1),
        "floor_pen_mm": round(floor_scene.floor_penetration_mm(model, data), 1),
        "n_floor_contacts": int(len(floor_scene.floor_contacts(model, data))),
    }
    from simsure.sim.records import model_size_L
    skate_m = T.a8_skate_m(model_size_L(model, data))

    # 2) the joint, the pull and its effort limit, on the landed pose
    R = _resolve(model, info)
    arm = PS.setup_pull(model, data, R, at_dof=drive_at_dof, low_pull=low_pull)
    pf = PS.pull_force(model, data, R, force=force, law=law, force_k=force_k,
                       at_dof=drive_at_dof)
    drive = "dof" if drive_at_dof else "handle"
    total_mass = float(model.body_subtreemass[0])
    base = {"settle": settle, "settle_exploded": bool(settle_exploded),
            **{k: v for k, v in PS.pull_fields(info, R).items()
               if k not in ("handle_geom", "handle_source", "pull_height_m")}}
    if pf["na_reason"] is not None:
        return {**base, "force_law": FORCE_LAW_TORQUE if drive_at_dof else law,
                "force_law_status": "n/a", "na_reason": pf["na_reason"], "drive": drive,
                "force_N": None, "leaf_mass_kg": round(float(pf["m_leaf"]), 6),
                "pull_arm_m": None if drive_at_dof else round(float(arm), 4),
                "total_mass_kg": round(total_mass, 3),
                "open_fraction": None, "opened": None, "simulatable": None,
                "tipped": None, "skated": None, "gates": {}}
    force = pf["force"]
    # the torque law's handle pull never exceeds what the rigid carcass can take
    cap = None
    if not drive_at_dof and pf["source"] == "torque_law":
        cap = PS.carcass_pull_cap(model, data, R)
        if cap["cap_N"] is not None and force > cap["cap_N"]:
            force = cap["cap_N"]
            pf["torque"] = {**pf["torque"], "torque_Nm": force * float(arm)}

    # 3) the drive, base free; lean/slide measured from the landed pose throughout
    floor = {"steps": 0, "on": 0}

    def on_step(_i, d):
        floor["steps"] += 1
        floor["on"] += PS.body_on_floor(model, d, R["hbody"])

    res = open_and_return(model, data, R, force, float(data.qpos[R["qadr"]]),
                          on_step=on_step, on_rewind=lambda: floor.update(steps=0, on=0),
                          try_both_directions=try_both_directions)
    tipped = bool(res["max_lean_deg"] > floor_scene.TILT_FAIL_DEG)
    skated = bool(res["max_slide_m"] > skate_m)        # size-relative
    leaf_floor_frac = floor["on"] / max(floor["steps"], 1)
    # leaf on the ground, friction fights the swing. Never on a degenerate span or a
    # spinner (a wheel on the ground is the mechanism working).
    range_too_small = bool(res["degenerate_range"])
    spinner = leaf_is_spinner(info)
    floor_blocked = bool(leaf_floor_frac > 0.5 and not res["opened"]
                         and not range_too_small and not bool(spinner))
    return {
        **base, "handle_geom": info.get("handle_geom"),
        "handle_source": info.get("handle_source"),
        "pull_height_m": PS.pull_fields(info, R)["pull_height_m"],
        # N for a handle pull, N·m (hinge) or N (slide) at the DOF: `drive` says which
        "drive": drive, "force_N": round(float(force), 2),
        # the carcass ceiling (None = not capped: DOF drive, explicit/legacy force,
        # or no positive support margin) and whether it bound the pull
        "carcass_cap_N": (None if cap is None or cap["cap_N"] is None
                          else round(float(cap["cap_N"]), 2)),
        "pull_capped": bool(cap is not None and cap["cap_N"] is not None
                            and pf["force"] > cap["cap_N"]),
        "force_law": FORCE_LAW_TORQUE if drive_at_dof else law,
        "force_law_status": "ok",
        "force_k": (round(float(force_k), 4)
                    if (drive_at_dof or law == FORCE_LAW_TORQUE) else None),
        **PS.torque_fields(pf["torque"]),
        "leaf_mass_kg": round(float(pf["m_leaf"]), 6),
        "total_mass_kg": round(total_mass, 3),
        # tipping is resisted by the whole asset's weight; None for a DOF drive (N·m/N
        # is a length, not a ratio)
        "force_per_asset_weight": (
            None if drive_at_dof
            else round(float(force / max(total_mass * GRAVITY, 1e-9)), 3)),
        **_drive_fields(res),
        # what the CARCASS did: the point of the gate
        "max_lean_deg": round(res["max_lean_deg"], 1),
        "end_lean_deg": round(res["end_lean_deg"], 1),
        "max_slide_m": round(res["max_slide_m"], 3),
        "end_slide_m": round(res["end_slide_m"], 3),
        "tipped": tipped, "skated": skated, "skate_m": round(skate_m, 4),
        "leaf_on_floor_frac": round(leaf_floor_frac, 3), "floor_blocked": floor_blocked,
        "range_too_small": range_too_small,
        "leaf_spinner": spinner,
    }


#: Rollout fields that describe what HAPPENED (not what the asset is). The deciding run's
#: sit at top level; the primary pull's are mirrored as `primary_<name>`.
PRIMARY_MIRROR = (
    "force_N", "force_per_asset_weight", "leaf_mass_kg",
    "q_rest", "peak_open", "avail_range", "direction", "degenerate_range",
    "axis_flipped", "direction_retried", "flip_recovered",
    "open_fraction", "opened", "q_end", "returned",
    "max_lean_deg", "end_lean_deg", "max_slide_m", "end_slide_m",
    "tipped", "skated", "leaf_on_floor_frac", "floor_blocked", "range_too_small",
    "simulatable", "settle_exploded", "pull_point", "pull_height_m",
)


def probe_freebase(asset_dir, force=None, model_xml: str = "model.xml", *,
                   try_both_directions: bool = False,
                   light_leaf_scaling: bool | None = None,
                   low_pull: bool = False,
                   force_law: str | None = None,
                   force_k: float = K_TORQUE_DEFAULT) -> dict:
    """**A8**: does the leaf still open when the carcass is NOT bolted to the world?

    Same force limit as the welded probe, so the welded/free A/B has one variable. If
    the carcass tips or skates under a limit worth more than ``TIP_RETEST_FRAC`` of its
    weight, the run is repeated at that limit and the RETEST decides.

    **Record layout.** Up to two rollouts, one decides: every top-level motion field
    is the deciding rollout's, the primary's are mirrored as ``primary_<name>``
    (:data:`PRIMARY_MIRROR`), ``verdict_from`` names the winner (``probe_force`` |
    ``retest``), with ``tip_retest`` beside it.

    Keywords: ``try_both_directions`` runs the ``opens_flipped`` diagnostic on a stuck
    leaf (never the verdict); ``force_law`` / ``force_k`` the pull law
    (:func:`simsure.sim.probe_scenes.torque_force`; ``light_leaf_scaling=True`` =
    ``legacy_light``);
    ``low_pull`` pulls at the bottom of the equal-arm band (same question, less tipping
    moment).

    ``articulates_free`` fails on tipping or skating; ``articulates_free_soft`` asks the
    articulation question alone and leaves stability to G6.
    """
    asset_dir = Path(asset_dir)
    info = json.loads((asset_dir / "convert_info.json").read_text())
    kw = dict(try_both_directions=try_both_directions,
              light_leaf_scaling=light_leaf_scaling, low_pull=low_pull,
              force_law=force_law, force_k=force_k)
    law = resolve_force_law(force_law, light_leaf_scaling)

    run = _freebase_rollout(asset_dir, info, force, model_xml, **kw)
    if run.get("force_law_status") == "n/a":
        # no measurable reference torque: unmeasurable, not a failure to articulate
        verdict = {"asset": asset_dir.name, "base": "free",
                   "force_source": "n/a_unmeasurable", **run,
                   "articulates_free": None, "articulates_free_soft": None,
                   "soft_only_pass": None, "force_sensitive": None,
                   # TODO(hack): `alt_rest` is always None (A8 never retries from an
                   # alternate rest pose; the rest-pose refinement runs at build time,
                   # `sim.restpose.standing_rest_pose`) — kept so records stay
                   # byte-identical with the equivalence reference outputs — drop the
                   # key — at the next record-schema bump.
                   "verdict_from": "probe_force", "tip_retest": None, "alt_rest": None}
        PS.write_json(asset_dir, "freebase_probe.json", verdict)
        return verdict
    # the run the VERDICT is read from: the primary, unless a disproportionate pull moved
    # the carcass; then the fair-pull retest decides (a yanked asset fails settle and
    # divergence because of the yank).
    deciding, retest, verdict_from = run, None, "probe_force"
    # a carcass-capped pull (torque law) is already fair: no retest
    if ((run["tipped"] or run["skated"]) and run.get("carcass_cap_N") is None
            and run["force_per_asset_weight"] > TIP_RETEST_FRAC):
        fair = TIP_RETEST_FRAC * run["total_mass_kg"] * GRAVITY
        deciding = _freebase_rollout(asset_dir, info, fair, model_xml, **kw)
        verdict_from = "retest"
        # the floor fields let a stored record be rescored without a re-run
        retest = {k: deciding[k] for k in
                  ("force_N", "force_per_asset_weight", "open_fraction", "opened",
                   "max_lean_deg", "max_slide_m", "tipped", "skated", "simulatable",
                   "leaf_on_floor_frac", "floor_blocked", "range_too_small")}

    tipped, skated = deciding["tipped"], deciding["skated"]
    opens_cleanly = bool(deciding["opened"] and deciding["simulatable"]
                         and not deciding["settle_exploded"])
    scaled = ("torque_law" if law == FORCE_LAW_TORQUE else
              "scaled_to_leaf_mass_light" if law == FORCE_LAW_LEGACY_LIGHT
              else "scaled_to_leaf_mass")
    verdict = {"asset": asset_dir.name, "base": "free",
               # the welded probe's vocabulary, so the A/B filters on one field
               "force_source": "explicit" if force is not None else scaled,
               # every top-level field is the deciding run's, so no row mixes fields
               # from a discarded pull with the verdict's
               **deciding,
               # the primary pull, prefixed, on every record so the keys always exist
               **{f"primary_{k}": run[k] for k in PRIMARY_MIRROR},
               "tipped_at_probe_force": bool(run["tipped"]),
               "skated_at_probe_force": bool(run["skated"]),
               "tip_retest": retest, "verdict_from": verdict_from,
               "alt_rest": None,              # TODO(hack): as above
               "force_sensitive": bool(retest is not None
                                       and (run["tipped"] or run["skated"])
                                       and not (tipped or skated)),
               "articulates_free": bool(opens_cleanly and not tipped and not skated),
               # articulation alone, carcass motion recorded not counted: whether the
               # object stands up is G6's question; failing on a lean double-counts it
               "articulates_free_soft": opens_cleanly,
               "soft_only_pass": bool(opens_cleanly and (tipped or skated))}
    PS.write_json(asset_dir, "freebase_probe.json", verdict)
    return verdict


# --- A8b: joint-DOF torque, base FREE -------------------------------------------
#: A8b's verdicts are A6b's, plus one of its own: the mechanism opened but the carcass
#: did not stay put.
A8B_OPENS = A6B_OPENS
A8B_OPENED_UNCLEAN = A6B_OPENED_UNCLEAN
A8B_NEEDS_MORE_THAN_K_MAX = A6B_NEEDS_MORE_THAN_K_MAX
A8B_DIVERGED = A6B_DIVERGED
A8B_NA = A6B_NA
A8B_CARCASS_MOVED = "carcass_moved"


class _Unmeasurable(Exception):
    def __init__(self, run):
        self.run = run


def probe_freebase_dof(asset_dir, model_xml: str = "model.xml", *, ks=K_SWEEP,
                       info: dict | None = None, write: bool = True,
                       try_both_directions: bool = False) -> dict:
    """**A8b**: drive the joint DOF with the carcass standing free on a floor; the
    smallest ``k`` that opens cleanly AND leaves the carcass put.

    A DOF torque is internal, so a carcass that moves did so through the leaf's CoM shift
    or because it was never stable: read ``carcass_moved`` against G1.

    Verdicts are A6b's (:func:`simsure.sim.rollouts.protocol.k_sweep`) plus ``carcass_moved`` (opened
    cleanly but tipped past ``TILT_FAIL_DEG`` or slid past ``a8_skate_m(L)``; for
    ``support == loose`` a tip is recorded, not failed). ``opened`` is the SWEEP's
    verdict, so ``carcass_moved`` reads ``opened: False`` beside a high ``open_fraction``.
    Each rung is a fresh floor scene; the sweep stops at the first clean open."""
    asset_dir = Path(asset_dir)
    if info is None:
        info = json.loads((asset_dir / "convert_info.json").read_text())
    # a `loose` object has no use pose: a tip is recorded, not failed. Every class
    # fails on a skate.
    support = T.support_class(info)
    tip_excused = support == "loose"
    verdict: dict = {"asset": asset_dir.name, "gate": "A8b",
                     "k_max": float(max(ks)), "k_sweep": [float(x) for x in ks],
                     "support": support, "tip_excused": tip_excused}
    runs: dict = {}

    def trial(k, last):
        run = _freebase_rollout(asset_dir, info, None, model_xml, force_k=k,
                                drive_at_dof=True,
                                try_both_directions=try_both_directions and last)
        if run.get("force_law_status") == "n/a":
            raise _Unmeasurable(run)
        runs[k] = run
        return {"k": k, "torque_Nm": run.get("torque_applied_Nm"), **run}

    try:
        sw = k_sweep(trial, ks, still=lambda t: not (
            (t["tipped"] and not tip_excused) or t["skated"]))
    except _Unmeasurable as e:
        # the `n/a` KEY: `dynamic.gate_na` looks for it to drop a massless leaf from the
        # denominator
        verdict.update(e.run, verdict=A8B_NA, k_open=None, k_diverged=None,
                       k_carcass_moved=None, margin_k=None, opened=None,
                       articulates_free_dof=None, trials=[],
                       **{"n/a": e.run.get("na_reason") or "no reference torque"})
    else:
        win = runs.get((sw["win"] or {}).get("k"), {})
        k_moved = sw["k"]["moved"]
        verdict.update({k: v for k, v in win.items() if k != "metrics"}, **sweep_fields(sw),
                       k_carcass_moved=None if k_moved is None else round(k_moved, 4),
                       articulates_free_dof=sw["verdict"] == A8B_OPENS)
    if write:
        PS.write_json(asset_dir, "a8b_freebase_dof.json", verdict)
    return verdict
