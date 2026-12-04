"""The floor battery: one settle and tilt ramp per object, read by G1, G6, N5 and I2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from simsure.sim import probe_scenes as PS
from simsure.core.mjproto import mujoco
from simsure.core import thresholds as T
from simsure.core.readings import i2_verdict
from simsure.sim.rollouts.primitives import scale_contacts, settle, tilt_ramp
from simsure.sim.rollouts.protocol import floor_pen_end_mm, floor_pen_max_mm, g1_reading


# --- the floor battery: SETTLE then TILT RAMP --------------------------------------
def floor_battery(asset_dir, model_xml: str = "model.xml", *, info: dict | None = None,
                  support: str | None = None) -> dict:
    """G1, G6, I2, N5 and wheel readings from one floor scene.

    1. **settle** (dropped, every hinge/slide pinned at its authored value): G1, fatal
       checks, N5 sink at rest. G1 asks whether the body rests; a leaf that swings or
       folds under gravity is A3 (:mod:`simsure.sim.a3_settle`, joints free), not G1.
    2. :func:`scale_contacts`, re-pin (the pin's solref follows the new dt), re-settle
       at 0 deg.
    3. **roll** (wheeled only): wheels free on a ROLL_DEG slope, should travel
       ROLL_MIN_FRAC·L. Diagnostic only (``G6.wheels.roll``). Re-pin, re-settle.
    4. **ramp** toward the weakest support edge until tip or slip (wheels locked:
       also the parked test).

    G6 = critical tilt angle: ``tip_deg`` is the quasi-static angle from the support
    polygon (``analytic_tip_deg``), the ramp confirms it (``ramp_agrees``) and stands
    in only without a polygon. Pass = ``tip_deg`` >= TIP_MIN_DEG of the support class
    (floor for wheeled). Not the resting tilt (that is G1).
    """
    from simsure.sim import floor_scene
    from simsure.sim import wheels as W

    info = dict(info or {})
    if not info:
        try:
            info = json.loads((Path(asset_dir) / "convert_info.json").read_text())
        except (OSError, ValueError):
            info = {}
    if support is None:
        from simsure.core import profiles as _P
        support = T.support_class({"support": info.get("support"),
                                   "grounding_class": info.get(_P.GROUNDING_KEY)})
    try:
        model, data = floor_scene.build_floor_scene(asset_dir, model_xml)
    except ValueError as e:
        bad = {"ok": False, "reason": str(e)}
        return {"G1": dict(bad), "G6": dict(bad), "I2": dict(bad),
                "N5": dict(bad)}
    qadr = floor_scene.free_joint_qadr(model)
    keep = (model.dof_frictionloss.copy(), model.dof_solref.copy(), model.dof_solimp.copy())
    floor_scene.pin_articulation(model)

    # 1) settle, joints pinned
    ro = settle(model, data, seconds=floor_scene.SETTLE_SECONDS,
                         free_qadr=qadr, dropped=True)
    met = ro.phase("settle")
    g1 = g1_reading(met)
    g1["metrics"] = met
    settle_pen = floor_pen_end_mm(met)
    L = float(met.get("size_L") or 0.0)
    out: dict = {"G1": g1}
    n5 = {"ok": True, "gate": "N5", "diagnostic": True, "source": "settle+ramp",
          "settle_floor_pen_mm": PS._r(settle_pen, 1)}
    if ro.fatal is not None:
        why = {"ok": True, "passed": False, "reason": "settle aborted",
               "fatal": ro.fatal, "support": support}
        out["G6"] = {**why, "gate": "G6"}
        out["I2"] = {"ok": True, "gate": "I2", "passed": None,
                     "reason": "settle aborted", "fatal": ro.fatal}
        out["N5"] = {**n5, "fatal": ro.fatal, "tunnelled": None, "sank": None,
                     "passed": False}
        return out

    # 2) scale contacts, re-pin at the new dt, re-settle
    wh = W.detect(model, data, info)
    scale = scale_contacts(model, L)
    floor_scene.pin_articulation(model)
    q0 = data.qpos.copy()
    zmin = {"z": np.inf}

    def rest(phase):
        return tilt_ramp(model, data, angles=[0.0], dwell_s=T.RAMP_REST_S,
                                  direction_xy=(1.0, 0.0), free_qadr=qadr, phase=phase,
                                  stop_on_event=False, size_L=L)

    phases = [rest("ramp_rest")]

    # 3) roll (wheeled only)
    roll = None
    if wh["status"] == "wheels":
        dofs = []
        for nm in wh["wheel_joints"] + wh["swivel_joints"]:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm)
            if j >= 0:
                dofs.append(int(model.jnt_dofadr[j]))
        pinned = (model.dof_frictionloss.copy(), model.dof_solref.copy(),
                  model.dof_solimp.copy())
        for k, arr in enumerate((model.dof_frictionloss, model.dof_solref, model.dof_solimp)):
            arr[dofs] = keep[k][dofs]
        rdir = W.roll_direction(model, data, wh["wheel_joints"])
        wq0 = {nm: float(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, nm)]]) for nm in wh["wheel_joints"]}
        r = tilt_ramp(model, data, angles=[T.ROLL_DEG], dwell_s=T.ROLL_SECONDS,
                               direction_xy=rdir, free_qadr=qadr, phase="roll",
                               stop_on_event=False, size_L=L)
        phases.append(r)
        turned = max([abs(float(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, nm)]]) - q) for nm, q in wq0.items()],
            default=0.0)
        travel = float(r.readings["slide_m"])
        roll = {"slope_deg": T.ROLL_DEG, "seconds": T.ROLL_SECONDS,
                "direction_xy": r.readings["direction_xy"],
                "travel_m": round(travel, 4), "need_m": round(T.ROLL_MIN_FRAC * L, 4),
                "wheel_turn_rad": round(turned, 3),
                "lean_max_deg": r.readings["lean_max_deg"], "fatal": r.fatal,
                "diagnostic": True,
                "passed": bool(r.fatal is None and travel >= T.ROLL_MIN_FRAC * L
                               and r.readings["lean_max_deg"] < T.TILT_FAIL_DEG)}
        for k, arr in enumerate((model.dof_frictionloss, model.dof_solref, model.dof_solimp)):
            arr[:] = pinned[k]
        if r.fatal is None:
            phases.append(rest("roll_rest"))

    # 4) ramp
    tol = T.SUPPORT_TOL_FRAC * L
    fatal = next((p.fatal for p in phases if p.fatal is not None), None)
    st = PS.support_state(model, data, tol)
    margin = None if not np.isfinite(st["margin"]) else float(st["margin"])
    analytic = PS.analytic_tip_deg(margin, st["com_height"])
    mu = floor_scene.floor_friction_effective(model, data)
    mu_range = floor_scene.floor_friction_range(model, data)
    band = PS._friction_band(mu_range, model.opt.cone)
    ramp = None
    if fatal is None and len(st["poly"]) >= 3 and margin is not None and margin > 0:
        top = max(analytic or 0.0, band[1] if band else 0.0) + T.RAMP_PAST_DEG
        angles = T.ramp_angles(min(T.RAMP_MAX_DEG, top))

        def margin_fn(m, d):
            z = floor_scene.lowest_collider_z(m, d)
            if z is not None:
                zmin["z"] = min(zmin["z"], z)
            return PS.support_state(m, d, tol)["margin"]

        ramp = tilt_ramp(
            model, data, angles=angles, dwell_s=T.ramp_dwell_s(st["com_height"]),
            direction_xy=st["weakest_xy"], free_qadr=qadr, margin_fn=margin_fn,
            slip_speed=T.RAMP_SLIP_SPEED_NORM * np.sqrt(T.GRAVITY * L), size_L=L)
        phases.append(ramp)
        fatal = ramp.fatal

    # --- G6
    rr = ramp.readings if ramp is not None else {}
    measured = rr.get("tip_deg")
    # not min(analytic, ramp): the ramp tips early on objects rocking on uneven feet
    # (a bench rocking 4-8 deg at 2-5 deg tilt), a wobble, not the margin
    tip = analytic if analytic is not None else measured
    wheeled = wh["status"] == "wheels"
    mounted = support in T.MOUNTED_SUPPORT
    thr = (None if mounted else
           T.TIP_MIN_DEG["floor"] if wheeled else T.TIP_MIN_DEG.get(support,
                                                                  T.TIP_MIN_DEG["floor"]))
    if mounted:
        passed, why = None, "mounted: no tip question"
    elif fatal is not None:
        passed, why = False, "ramp aborted"
    elif len(st["poly"]) < 3:
        passed, why = False, "no support polygon"
    elif margin is None or margin <= 0:
        passed, why = False, "CoM outside its support"
    else:
        passed, why = bool(tip is not None and tip >= thr), None
    g6 = {
        "ok": True, "gate": "G6", "reading": "critical_tilt_deg",
        "tip_deg": PS._r(tip), "critical_tilt_deg": PS._r(tip), "min_tip_deg": thr,
        "support": support, "analytic_tip_deg": analytic, "ramp_tip_deg": measured,
        "ramp_mode": rr.get("mode"), "ramp_held_deg": rr.get("held_deg"),
        "ramp_lean_max_deg": rr.get("lean_max_deg"),
        "ramp_agrees": (None if analytic is None or measured is None
                        else bool(abs(measured - analytic) <= T.RAMP_STEP_DEG + 1.0)),
        "margin_m": None if margin is None else round(margin, 4),
        "com_over_support": bool(margin is not None and margin > 0),
        "com_height_m": round(st["com_height"], 4),
        "support_vertices": int(len(st["poly"])),
        "support_area_m2": round(PS._poly_area(st["poly"]), 5),
        "support_tol_m": round(tol, 5), "total_mass_kg": round(st["mass"], 4),
        "direction_xy": rr.get("direction_xy"), "dwell_s": rr.get("dwell_s"),
        "leaf_drift": round(PS._leaf_drift(model, data, q0), 4), "scale": scale,
        "wheels": {**{k: wh[k] for k in ("status", "wheel_joints", "swivel_joints",
                                          "fused_hulls", "vlm_mobility")},
                   "roll": roll if roll is not None else (
                       {"n/a": "wheels fused: fewer than two can turn"}
                       if wh["status"] == "wheels_fused" else None),
                   "parked": wheeled},
        "fatal": fatal, "passed": passed,
        "metrics": [m for p in phases for m in p.metrics],
    }
    if why:
        g6["reason"] = why
    out["G6"] = g6

    # --- I2: slip onset vs the contact's own friction angle
    slip = rr.get("slip_deg")
    mode = rr.get("mode")
    i2 = {"ok": True, "gate": "I2", "reading": "slip_onset_deg", "slip_deg": slip,
          "mu_effective": mu, "mu_min": None if mu_range is None else mu_range[0],
          "cone": "elliptic" if model.opt.cone else "pyramidal",
          "friction_band_deg": None if band is None else [PS._r(band[0]), PS._r(band[1])],
          "mode": mode, "held_deg": rr.get("held_deg"), "max_deg": rr.get("max_deg")}
    if ramp is None:
        # the ramp never starts when the object cannot stand: no support polygon, CoM
        # outside it, or a fatal while settling. There is no slope to slip on, and G6
        # already fails it with that reason.
        i2["n/a"] = (f"no ramp: {why or 'object not standing'}"
                     + (" (G6 fails it)" if passed is False else ""))
    elif band is None or ramp.fatal is not None:
        i2["passed"] = None
        i2["reason"] = ("no floor contact" if band is None
                        else "ramp aborted (N5 carries it)")
    else:
        i2["tip_deg"] = rr.get("tip_deg")
        i2["verdict"] = i2_verdict(mode, slip, rr.get("held_deg"), rr.get("tip_deg"), band)
        i2["tol_deg"] = T.I2_SLIP_TOL_DEG
        i2["passed"] = i2["verdict"] == "consistent"
    out["I2"] = i2

    # --- N5: contact sanity over settle and ramp
    pen = max([settle_pen] + [floor_pen_max_mm(m)
                              for p in phases for m in p.metrics])
    zfin = floor_scene.lowest_collider_z(model, data)
    zlow = min(zmin["z"], zfin if zfin is not None else np.inf)
    tunnelled = bool(np.isfinite(zlow) and zlow < -T.n5_tunnel_m(L))
    sank = bool(pen > T.n5_sink_mm(L))
    n5.update(floor_pen_mm=PS._r(pen, 1), lowest_z_m=(None if not np.isfinite(zlow)
                                                   else round(float(zlow), 4)),
              tunnelled=tunnelled, sank=sank, fatal=fatal,
              sink_limit_mm=round(T.n5_sink_mm(L), 1),
              tunnel_limit_m=round(T.n5_tunnel_m(L), 4),
              passed=not (tunnelled or sank or fatal is not None))
    out["N5"] = n5
    return out
