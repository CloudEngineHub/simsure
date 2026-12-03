"""Readings and protocols on the primitives: the A6/A6b/A8/A8b articulation
protocol (:func:`open_and_return`, :func:`k_sweep`), A5 isolation, and the G1 and
drive readings. Checks are *readings* of the metrics, never new rollouts."""
from __future__ import annotations

import numpy as np

from simsure.sim import probe_scenes as PS
from simsure.core import thresholds as T
#: Swept-drive verdicts (A6b; A8b adds ``carcass_moved``), in precedence order:
#: ``opens`` (clean at ``k_open``), ``opened_unclean`` (opened, never cleanly),
#: ``diverged`` (sweep stops), ``degenerate`` (no sweep), ``needs_more_than_k_max``
#: (stuck both ways at every k), ``n/a`` (no reference torque).
#: Defined in `thresholds` (mujoco-free, read by `criteria` via `core.readings`).
from simsure.core.thresholds import (
    A6B_DEGENERATE,
    A6B_DIVERGED,
    A6B_NEEDS_MORE_THAN_K_MAX,
    A6B_OPENED_UNCLEAN,
    A6B_OPENS,
)
from simsure.sim.rollouts.monitor import Rollout
from simsure.sim.rollouts.primitives import JointWatch, _restore, _state, drive


# --- readings ---------------------------------------------------------------------------
def floor_pen_end_mm(m: dict) -> float:
    """Deepest floor penetration (mm) at the last frame."""
    return max([v.get("end") or 0.0 for k, v in (m.get("pen_mm") or {}).items()
                if "floor" in k.split("-") and k != "floor-floor"], default=0.0)


def floor_pen_max_mm(m: dict) -> float:
    """Deepest floor penetration (mm) at any frame (N5)."""
    return max([v.get("max") or 0.0 for k, v in (m.get("pen_mm") or {}).items()
                if "floor" in k.split("-") and k != "floor-floor"], default=0.0)


def g1_reading(m: dict) -> dict:
    """G1 "rests" from a settle segment: no fatal, end lean < TILT_FAIL_DEG, end slide
    < SLIDE_FAIL_M, end floor penetration < SINK_FAIL_MM. ``settle_converged``
    (:func:`rest_reading`) and ``t_rest_s`` are recorded, not gated: G1 does not fail
    an object rocking in place."""
    fatal = m.get("fatal")
    tilt, slide = m.get("lean_end_deg") or 0.0, m.get("slide_end_m") or 0.0
    pen = floor_pen_end_mm(m)
    still = rest_reading(m)
    rests = (fatal is None and tilt < T.TILT_FAIL_DEG and slide < T.SLIDE_FAIL_M
             and pen < T.SINK_FAIL_MM)
    out = {"ok": True, "rests": bool(rests), "exploded": fatal is not None,
           "fatal": fatal, "tilt_deg": round(tilt, 1), "base_slide_m": round(slide, 3),
           "leaf_drift": round(m.get("joint_drift_end") or 0.0, 3),
           "floor_pen_mm": round(pen, 1), "settle_converged": still}
    if m.get("steps"):
        out["t_rest_s"] = round(m.get("t_last_moving_s") or 0.0, 3)
    return out


def rest_reading(m: dict | None) -> bool | None:
    """Windowed, size-normalised rest test: over the last TAIL_S, RMS speed <=
    REST_SPEED_NORM * sqrt(gL) and base motion <= REST_DISP_NORM * L. None without a
    segment."""
    if not m or not m.get("steps"):
        return None
    sp, dp = m.get("tail_rms_speed_norm"), m.get("tail_disp_norm")
    if sp is None or dp is None:
        return None
    return bool(m.get("fatal") is None and sp <= T.REST_SPEED_NORM
                and dp <= T.REST_DISP_NORM)


_DRIVE_PHASES = ("open", "hold", "return", "settle")


def _asset_pair(cls: str) -> bool:
    return "robot" not in cls.split("-") and cls != "floor-floor"


def drive_reading(ro: Rollout) -> dict:
    """Every articulation reading of one :func:`drive` rollout.

    * ``open_fraction`` = signed peak travel / travel available (wrong way scores 0,
      see ``travel_back``); ``opened`` = ≥ OPEN_FRAC.
    * ``diverged`` = fatal monitor fired, or point-equivalent |qacc| >
      QACC_SUSTAINED_G·g for more than QACC_SUSTAINED_S.
    * ``pen_growth_mm`` = deepest asset-pair growth over its first-frame depth
      (held ≥ 2 steps); static overlap is not charged to the drive.
    * ``settled`` = :func:`rest_reading` of ``settle`` (None if it did not run).
    * ``clean`` = not diverged, growth ≤ PEN_GROWTH_MM, settled not False, N1 ok.
    * ``a4`` = base/leaf growth over open-hold-return + re-zero after settle;
      ``n1`` = bbox diagonal end/start ≤ N1_BBOX_RATIO.
    """
    x, segs = ro.extra, [m for m in ro.metrics if m.get("phase") in _DRIVE_PHASES]
    avail = x["avail"]
    of = x["travel_peak"] / avail if avail > 0 else 0.0
    sustained = sum(m.get("qacc_steps_above") or 0 for m in segs) * x["dt"]
    diverged = ro.fatal is not None or sustained > T.QACC_SUSTAINED_S
    start = {c: (v.get("start") or 0.0)
             for c, v in ((segs[0].get("pen_mm") or {}) if segs else {}).items()}
    growth, worst, a4 = 0.0, None, 0.0
    for m in segs:
        for c, v in (m.get("pen_mm") or {}).items():
            if not _asset_pair(c):
                continue
            g = (v.get("held", v.get("max")) or 0.0) - start.get(c, 0.0)
            if g > growth:
                growth, worst = g, c
            if c in ("base-leaf", "leaf-leaf") and m["phase"] != "settle":
                a4 = max(a4, g)
    settle = next((m for m in segs if m["phase"] == "settle"), None)
    rezero_mm = None
    if settle is not None:
        rezero_mm = max([(v.get("end") or 0.0) - start.get(c, 0.0)
                         for c, v in (settle.get("pen_mm") or {}).items()
                         if _asset_pair(c)] or [0.0])
    settled = rest_reading(settle)
    ratio = x["size_L_end"] / x["size_L0"] if x["size_L0"] else None
    n1_ok = ratio is None or ratio <= T.N1_BBOX_RATIO
    pen_ok = growth <= T.PEN_GROWTH_MM
    warn = bool(ro.fatal and str(ro.fatal.get("code", "")).startswith("physics.warning"))
    out = {
        "sign": x["sign"], "q_rest": x["q_rest"], "avail": avail,
        "peak": x["q_rest"] + x["sign"] * x["travel_peak"],
        "travel_peak": round(x["travel_peak"], 5), "travel_back": round(x["travel_back"], 5),
        "open_fraction": float(of), "opened": bool(of >= T.OPEN_FRAC),
        "q_end": x["q_end"],
        "returned": bool(abs(x["q_end"] - x["q_rest"]) <= T.RETURN_TOL * avail),
        "fatal": ro.fatal, "qacc_sustained_s": round(sustained, 4), "diverged": bool(diverged),
        "pen_growth_mm": round(growth, 2), "pen_growth_pair": worst,
        "settled": settled,
        "clean": bool(not diverged and pen_ok and settled is not False and n1_ok),
        "a4": {"pen_growth_mm": round(a4, 2),
               "rezero_mm": None if rezero_mm is None else round(rezero_mm, 2),
               "rezero": None if rezero_mm is None else bool(rezero_mm <= T.REZERO_MM)},
        "n1": {"bbox_ratio": None if ratio is None else round(ratio, 3), "ok": bool(n1_ok)},
        "gates": {"divergence": not diverged, "warnings": not warn,
                  "penetration": bool(pen_ok), "n1_bbox": bool(n1_ok),
                  "settle": "n/a" if settled is None else bool(settled)},
    }
    for k in ("max_lean_deg", "max_slide_m", "end_lean_deg", "end_slide_m"):
        if k in x:
            out[k] = x[k]
    return out


# --- articulation: the A6/A6b/A8/A8b protocol on drive ---------------------------------
#: Outcome of one articulation attempt, in precedence order: span below
#: :func:`~simsure.sim.probe_scenes.degenerate_floor`; diverged; opened clean; opened but
#: a reading failed (penetration growth, no rest, N1); neither declared way opened.
OUTCOMES = ("degenerate", "diverged", "opened", "opened_unclean", "stuck")


def open_and_return(model, data, R, force, q_rest, *, on_step=None, on_rewind=None,
                    try_both_directions: bool = False, trace_path=None,
                    lock_others: bool = True) -> dict:
    """The A6/A6b/A8/A8b articulation protocol on :func:`drive`, from a settled ``q_rest``.

    ``force`` is the limit in actuator units (``R["actuate_dof"]``: N·m or N at the
    DOF; else N at the handle). Base free iff the model has a freejoint.

    1. Degenerate once, on the declared span: below
       :func:`~simsure.sim.probe_scenes.degenerate_floor`. Under 15 deg / 5 cm is only
       ``small_travel``; full travel still opens.
    2. Drive toward the farther limit. If not opened and ≥ REVERSE_MIN_SPAN_FRAC of the
       span lies the other way, rewind and drive that way (asset authored mid-range).
       Both fail = ``stuck``.
    3. No axis flip in the gate. ``try_both_directions`` gives a stuck leaf one
       open-only drive on the reversed axis after the verdict: ``opens_flipped`` is a
       diagnostic only.

    ``on_rewind`` runs on every rewind (a video caller drops its frames).
    ``lock_others=False`` leaves the other hinges/slides free (A5, :class:`JointWatch`)."""
    span = float(R["hi"] - R["lo"])
    floor = PS.degenerate_floor(model, data, R)
    degenerate = span < floor
    small = (not degenerate) and span < (PS.DEGENERATE_HINGE_RAD if R["jtype"] == "hinge"
                                         else PS.DEGENERATE_SLIDE_M)
    s0 = _state(model, data)
    apply, limit = PS._actuator(model, R, force)
    kw = dict(joint=R["jname"], apply=apply, effort=limit,
              q_rest=q_rest, free_qadr=PS._free_qadr(model), on_step=on_step,
              lock_others=lock_others)

    def rewind():
        _restore(model, data, s0)
        if on_rewind is not None:
            on_rewind()

    primary = 1.0 if R["hi"] - q_rest >= q_rest - R["lo"] else -1.0
    ro = drive(model, data, sign=primary, trace_path=trace_path, **kw)
    rd, direction, retried = drive_reading(ro), "primary", False
    other = (q_rest - R["lo"]) if primary > 0 else (R["hi"] - q_rest)
    if not rd["opened"] and not rd["diverged"] \
            and other >= max(floor, T.REVERSE_MIN_SPAN_FRAC * span):
        rewind()
        ro2 = drive(model, data, sign=-primary, **kw)
        rd2, retried = drive_reading(ro2), True
        if rd2["opened"] or rd2["open_fraction"] > rd["open_fraction"]:
            ro, rd, direction = ro2, rd2, "reversed"
    R["open_sign"] = rd["sign"]
    opened = bool(rd["opened"] and not degenerate)
    outcome = ("degenerate" if degenerate else "diverged" if rd["diverged"]
               else ("opened" if rd["clean"] else "opened_unclean") if opened else "stuck")
    flip = {"opens_flipped": None}
    if try_both_directions and outcome == "stuck":
        end, axis = _state(model, data), np.array(model.jnt_axis[R["jid"]])
        rng, lo_hi = np.array(model.jnt_range[R["jid"]]), (R["lo"], R["hi"])
        _restore(model, data, s0)          # no on_rewind: the verdict's frames stay
        q_f = PS.flip_joint_direction(model, data, R, q_rest)
        sign_f = 1.0 if R["hi"] - q_f >= q_f - R["lo"] else -1.0
        rdf = drive_reading(drive(
            model, data, sign=sign_f, full=False, **{**kw, "q_rest": q_f, "on_step": None}))
        flip = {"opens_flipped": bool(rdf["opened"]),
                "open_fraction_flipped": round(float(rdf["open_fraction"]), 3)}
        model.jnt_axis[R["jid"]], model.jnt_range[R["jid"]] = axis, rng
        R["lo"], R["hi"] = lo_hi
        _restore(model, data, end)
    return {"q_rest": q_rest, "avail": float(rd["avail"]), "peak": float(rd["peak"]),
            "open_fraction": float(rd["open_fraction"]), "opened": opened,
            "outcome": outcome, "stuck": outcome == "stuck",
            "degenerate_range": bool(degenerate), "small_travel": bool(small),
            "span": span, "degenerate_floor": round(floor, 5),
            "direction": direction, "direction_retried": retried,
            # always False (the gate never flips the axis); kept for record readers
            "axis_flipped": False, "flip_recovered": False, **flip,
            "declared_direction": R.get("declared_direction"),
            "opposite_travel": R.get("opposite_travel"),
            "travel_back": rd["travel_back"], "q_end": float(rd["q_end"]),
            "returned": rd["returned"], "simulatable": rd["clean"],
            "diverged": rd["diverged"], "fatal": rd["fatal"],
            "qacc_sustained_s": rd["qacc_sustained_s"], "settled": rd["settled"],
            "pen_growth_mm": rd["pen_growth_mm"], "pen_growth_pair": rd["pen_growth_pair"],
            "a4": rd["a4"], "n1": rd["n1"], "gates": rd["gates"],
            **{k: rd[k] for k in ("max_lean_deg", "max_slide_m", "end_lean_deg",
                                  "end_slide_m") if k in rd},
            "metrics": ro.metrics}


def isolation_reading(watch: JointWatch, exempt: dict | None = None,
                      baseline: JointWatch | None = None,
                      children: set[str] | frozenset = frozenset(),
                      carriers: set[str] | frozenset = frozenset()) -> dict:
    """A5 for one driven joint: per other joint its coupled excursion = peak excursion
    during the drive minus its peak drift WITHOUT the drive over as many steps
    (``baseline``), against :func:`~simsure.core.thresholds.a5_tol`.

    A joint that drifts past its tolerance by itself (A3's question) is flagged
    ``drifting`` and still counted on its net excursion: the scene is deterministic, so
    the drive changes a neighbour only through a real coupling. ``exempt`` joints (name ->
    why; the ``rotating_part`` class, as A3) are recorded, not counted. ``children``
    (:func:`chain_children` of the driven joint: they ride on it, so their excursion is
    the chain's, not a collision coupling between separate parts) are recorded as
    ``chain_child`` and listed in ``chain_children``, not counted. ``passed`` = no
    counted joint over its tolerance; None (n/a) when nothing is counted. ``worst`` =
    the largest coupled excursion / tolerance."""
    exempt = exempt or {}
    steps = len(watch.hist)
    base = baseline.at(steps) if baseline is not None else {}
    others, worst = {}, None
    for name, typ, mx in zip(watch.names, watch.types, watch.max):
        tol, b = T.a5_tol(typ), base.get(name, 0.0)
        c = max(0.0, float(mx) - b)
        row = {"type": typ, "max_disp": round(c, 5), "drift": round(b, 5),
               "tol": round(tol, 5), "ratio": round(c / tol, 3)}
        if b > tol:
            row["drifting"] = True
        if name in exempt:
            row["exempt"] = exempt[name]
        elif name in children:
            row["chain_child"] = True
        elif name in carriers:
            row["carrier"] = True
        else:
            row["counted"] = True
            if worst is None or row["ratio"] > others[worst]["ratio"]:
                worst = name
        others[name] = row
    counted = [r for r in others.values() if r.get("counted")]
    w = others.get(worst, {})
    return {"passed": None if not counted else all(r["ratio"] <= T.A5_RATIO_MAX
                                                   for r in counted),
            "n_counted": len(counted), "worst": worst, "worst_disp": w.get("max_disp"),
            "worst_ratio": w.get("ratio"), "worst_type": w.get("type"),
            "drive_steps": steps, "others": others,
            "chain_children": sorted(n for n, r in others.items() if r.get("chain_child")),
            "carriers": sorted(n for n, r in others.items() if r.get("carrier"))}


def drive_fields(res: dict) -> dict:
    """Record fields every articulation gate writes from :func:`open_and_return`
    (the record field names plus the drive readings)."""
    r = lambda x, n=4: None if x is None else round(float(x), n)     # noqa: E731
    return {
        "q_rest": r(res["q_rest"]), "peak_open": r(res["peak"]),
        "avail_range": r(res["avail"]), "direction": res["direction"],
        "outcome": res["outcome"], "stuck": res["stuck"],
        "degenerate_range": res["degenerate_range"], "small_travel": res["small_travel"],
        "degenerate_floor": res["degenerate_floor"],
        "axis_flipped": res["axis_flipped"], "direction_retried": res["direction_retried"],
        "flip_recovered": res["flip_recovered"], "opens_flipped": res["opens_flipped"],
        **({"open_fraction_flipped": res["open_fraction_flipped"]}
           if "open_fraction_flipped" in res else {}),
        "declared_direction": res["declared_direction"],
        "opposite_travel": res["opposite_travel"],
        "open_fraction": r(res["open_fraction"], 3), "opened": res["opened"],
        "travel_back": res["travel_back"],
        "q_end": r(res["q_end"]), "returned": res["returned"],
        "simulatable": res["simulatable"], "diverged": res["diverged"],
        "fatal": res["fatal"], "qacc_sustained_s": res["qacc_sustained_s"],
        "settled": res["settled"], "pen_growth_mm": res["pen_growth_mm"],
        "pen_growth_pair": res["pen_growth_pair"],
        "A4_dynamic": res["a4"], "N1_bbox": res["n1"], "gates": res["gates"],
        "metrics": res["metrics"],
    }


#: The ``k`` ladder A6b climbs: a ratio to the leaf's own gravity load, so geometric.
#: 0.68 = ``K_TORQUE_DEFAULT``, the rung where A6b applies A6's torque.
K_SWEEP = (0.34, 0.68, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0)


#: The sweep's ceiling: over-forcing blows up the solver (most A6 failures under a
#: large force are divergence), so "needs more than k_max" stays a verdict apart from
#: "diverged".
K_MAX = K_SWEEP[-1]


def trial_fields(t: dict) -> dict:
    """One sweep rung, compact."""
    return {k: t.get(k) for k in (
        "k", "torque_Nm", "outcome", "open_fraction", "opened", "returned",
        "simulatable", "diverged", "pen_growth_mm", "settled", "direction",
        "tipped", "skated", "max_lean_deg", "max_slide_m", "floor_blocked")
        if k in t}


def k_sweep(trial, ks, *, still=lambda t: True) -> dict:
    """Climb ``ks``. ``trial(k, last)`` runs one rung and returns its record (with
    ``outcome``); only the ``last`` rung runs ``opens_flipped``. ``still(t)`` = carcass
    stayed put (A8b); a clean open that moved it is ``carcass_moved``.

    Returns ``verdict``, ``win`` (the clean open, the divergence, else the
    furthest-opening rung), ``trials`` and ``k`` (the k of each event)."""
    ks = sorted(float(x) for x in ks)
    trials, k = [], {"open": None, "diverged": None, "unclean": None, "moved": None}
    win = None
    for i, kk in enumerate(ks):
        t = trial(kk, i == len(ks) - 1)
        trials.append(t)
        if win is None or (t.get("open_fraction") or 0) > (win.get("open_fraction") or 0):
            win = t
        o = t["outcome"]
        if o == "degenerate":
            win = t
            break
        if o == "opened":
            k["open" if still(t) else "moved"], win = kk, t
            break
        if o == "diverged":
            k["diverged"] = kk
            if k["unclean"] is None:
                win = t
            break
        if o == "opened_unclean" and k["unclean"] is None:
            k["unclean"] = kk
    name = (A6B_OPENS if k["open"] is not None else
            "carcass_moved" if k["moved"] is not None else
            A6B_OPENED_UNCLEAN if k["unclean"] is not None else
            A6B_DIVERGED if k["diverged"] is not None else
            A6B_DEGENERATE if win and win["outcome"] == "degenerate" else
            A6B_NEEDS_MORE_THAN_K_MAX)
    return {"verdict": name, "win": win, "trials": trials, "k": k}


def sweep_fields(sw: dict) -> dict:
    """The record fields of a :func:`k_sweep`, shared by A6b and A8b."""
    k, win = sw["k"], sw["win"] or {}
    r = lambda x: None if x is None else round(x, 4)                  # noqa: E731
    return {
        "verdict": sw["verdict"], "k_open": r(k["open"]), "k_diverged": r(k["diverged"]),
        "k_opened_unclean": r(k["unclean"]),
        # only a clean open has a margin
        "margin_k": r(k["open"]),
        "best_open_fraction": max((t.get("open_fraction") or 0 for t in sw["trials"]),
                                  default=None),
        "opened": k["open"] is not None, "stuck": sw["verdict"] == A6B_NEEDS_MORE_THAN_K_MAX,
        # direction fields so A6b passes can be audited
        **{f: win.get(f) for f in (
            "outcome", "direction", "direction_retried", "axis_flipped", "opens_flipped",
            "open_fraction_flipped", "declared_direction", "opposite_travel",
            "degenerate_range", "small_travel", "degenerate_floor", "travel_back",
            "pen_growth_mm", "pen_growth_pair", "settled", "diverged", "fatal",
            "A4_dynamic", "N1_bbox",
            "gates", "metrics") if f in win},
        "trials": [trial_fields(t) for t in sw["trials"]],
    }
