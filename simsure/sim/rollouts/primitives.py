"""The rollout primitives: :func:`settle`, :func:`drive` (the A6/A6b/A8/A8b
rollout), :func:`tilt_ramp`, and the joint helpers they share."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from simsure.core import mjproto as MP
from simsure.core.mjproto import mujoco
from simsure.core import thresholds as T
from simsure.sim.mj_compat import mass_diag
from simsure.sim.rollouts.monitor import Phase, Rollout, run


# --- primitives ------------------------------------------------------------------------
def settle(model, data, *, seconds: float, free_qadr: int | None = None,
           dropped: bool = True, base_body: str = "base", size_L: float | None = None,
           trace_path: str | Path | None = None, on_step=None) -> Rollout:
    """SETTLE: step the placed asset under gravity, every joint free. ``free_qadr`` =
    base freejoint (None = welded). ``dropped`` enables the ballistic-jump and
    gravity-response checks (free base released above its support only)."""
    return run(model, data, [Phase("settle", seconds)], base_body=base_body,
               free_qadr=free_qadr, dropped=dropped and free_qadr is not None,
               size_L=size_L, trace_path=trace_path, on_step=on_step)


def settle_pinned(model, data, **kw) -> Rollout:
    """:func:`settle` with every hinge/slide pinned where it stands (the authored q on a
    fresh scene), then released: the start pose of every drive (A6/A6b/A8/A8b).
    Every arm starts its drive from the same q and carcass pose; with joints free, a
    lid without damping could fall open during the settle on one arm and not another. The
    released joint's velocity is zeroed (the pin leaves a tiny elastic creep)."""
    from simsure.sim import floor_scene
    keep = (model.dof_frictionloss.copy(), model.dof_solref.copy(), model.dof_solimp.copy())
    floor_scene.pin_articulation(model)
    try:
        ro = settle(model, data, **kw)
    finally:
        model.dof_frictionloss[:], model.dof_solref[:], model.dof_solimp[:] = keep
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            data.qvel[model.jnt_dofadr[j]] = 0.0
    mujoco.mj_forward(model, data)
    return ro


def scale_contacts(model, L: float) -> dict:
    """Make contacts resolve an object of size ``L``: dt from :func:`thresholds.ramp_dt`
    and every geom's solref = (:func:`thresholds.solref_tc`, 1). MuJoCo's default 0.02 s
    solref is softer than a 3 cm object's own time scale (55 ms / 10) and topples it.
    Returns what it set."""
    dt0 = float(model.opt.timestep)
    dt = T.ramp_dt(L, dt0)
    model.opt.timestep = dt
    tc = T.solref_tc(L, dt)
    model.geom_solref[:, 0] = tc
    model.geom_solref[:, 1] = 1.0
    return {"dt": dt, "dt_model": dt0, "solref_tc": round(tc, 6), "size_L": round(L, 4)}


def tilt(model, angle_deg: float, direction_xy=(1.0, 0.0), g: float = T.GRAVITY) -> None:
    """Tilt gravity about a horizontal axis: a tilted floor without moving the floor."""
    d = np.asarray(direction_xy, float)[:2]
    n = float(np.linalg.norm(d))
    d = d / n if n > 1e-12 else np.array([1.0, 0.0])
    a = np.radians(float(angle_deg))
    model.opt.gravity[:] = g * np.array([np.sin(a) * d[0], np.sin(a) * d[1], -np.cos(a)])


def contact_slip_speed(model, data, free_joint: int) -> float:
    """Largest horizontal speed of the free body's material point at any world
    contact (v + omega x (p - x)): zero while it sticks or rolls."""
    b = int(model.jnt_bodyid[free_joint])
    a = int(model.jnt_dofadr[free_joint])
    v = np.asarray(data.qvel[a:a + 3], float)
    w = data.xmat[b].reshape(3, 3) @ np.asarray(data.qvel[a + 3:a + 6], float)
    x = np.asarray(data.xpos[b], float)
    best = 0.0
    for c in range(data.ncon):
        con = data.contact[c]
        if 0 not in (int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])):
            continue
        vp = v + np.cross(w, np.asarray(con.pos, float) - x)
        best = max(best, float(np.hypot(vp[0], vp[1])))
    return best


def tilt_ramp(model, data, *, angles, dwell_s: float, direction_xy, free_qadr: int,
              margin_fn: Callable | None = None, slip_speed: float | None = None,
              phase: str = "ramp", stop_on_event: bool = True,
              base_body: str = "base", size_L: float | None = None,
              trace_path: str | Path | None = None) -> Rollout:
    """TILT RAMP: quasi-static gravity tilt of an asset resting on a floor.

    The caller pins joints and calls :func:`scale_contacts` first. Gravity steps through
    ``angles`` (deg) toward ``direction_xy``, each held ``dwell_s``
    (:func:`thresholds.ramp_dwell_s`). At each dwell end:

    * **tipped**: ``margin_fn(model, data)`` < 0 (CoM past the support edge), or the
      base leaned past RAMP_FALL_DEG at any step.
    * **slid**: a floor contact point slides faster than ``slip_speed`` (m/s). A speed,
      not a distance: soft-contact creep summed over a ramp reads as early slip. At the
      contact, not the base: a rolling object moves its base without slipping.

    The first event ends the ramp (``stop_on_event``); gravity is reset on return.
    ``readings``: ``mode`` (tipped / slid / held), ``angle_deg``, ``tip_deg``,
    ``slip_deg``, ``held_deg`` (last angle with no event), ``lean_max_deg``,
    ``slide_m``. ``margin_fn`` may take side-readings (N5's lowest collider z)."""
    angles = [float(a) for a in angles]
    n = max(1, int(round(dwell_s / model.opt.timestep)))
    p0 = np.array(data.qpos[free_qadr:free_qadr + 3])
    fj = next(j for j in range(model.njnt) if int(model.jnt_qposadr[j]) == free_qadr)
    st = {"mode": None, "angle": None, "held": 0.0, "lean_max": 0.0, "slide": 0.0}

    def lean_of(d):
        w, x, y, z = np.asarray(d.qpos[free_qadr + 3:free_qadr + 7], float)
        q = np.array([w, x, y, z]) / (np.linalg.norm([w, x, y, z]) + 1e-12)
        w, x, y, z = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])

    up0 = lean_of(data)

    a_prev = [float(np.degrees(np.arccos(np.clip(-model.opt.gravity[2] / max(
        float(np.linalg.norm(model.opt.gravity)), 1e-9), -1.0, 1.0))))]
    half = max(1, n // 2)

    def control(m, d, i):
        # ease in over half a dwell: a gravity step makes a tall object rock
        k, j = divmod(i, n)
        if k >= len(angles):
            return
        if j == 0 and k > 0:
            a_prev[0] = angles[k - 1]
        if j <= half:
            tilt(m, a_prev[0] + (angles[k] - a_prev[0]) * j / half, direction_xy)

    def on_step(i, d):
        up = lean_of(d)
        lean = float(np.degrees(np.arccos(np.clip(float(up @ up0), -1.0, 1.0))))
        st["lean_max"] = max(st["lean_max"], lean)
        if (i + 1) % n:
            if lean > T.RAMP_FALL_DEG and st["mode"] is None:
                st["mode"], st["angle"] = "tipped", angles[i // n]
                return stop_on_event
            return None
        k = i // n
        a = angles[k]
        slide = float(np.linalg.norm(np.asarray(d.qpos[free_qadr:free_qadr + 2]) - p0[:2]))
        st["slide"] = max(st["slide"], slide)
        if st["mode"] is None:
            if margin_fn is not None and margin_fn(model, d) < 0.0:
                st["mode"], st["angle"] = "tipped", a
            elif (slip_speed is not None
                  and contact_slip_speed(model, d, fj) > slip_speed):
                st["mode"], st["angle"] = "slid", a
            else:
                st["held"] = a
            if st["mode"] is not None and stop_on_event:
                return True
        return None

    seconds = n * len(angles) * float(model.opt.timestep)
    try:
        ro = run(model, data, [Phase(phase, seconds, control)], base_body=base_body,
                 free_qadr=free_qadr, size_L=size_L, trace_path=trace_path,
                 on_step=on_step)
    finally:
        tilt(model, 0.0)
    mode = st["mode"] or ("aborted" if ro.fatal else "held")
    ro.readings = {
        "mode": mode, "angle_deg": st["angle"],
        "tip_deg": st["angle"] if mode == "tipped" else None,
        "slip_deg": st["angle"] if mode == "slid" else None,
        "held_deg": st["held"], "max_deg": angles[-1] if angles else 0.0,
        "dwell_s": round(n * float(model.opt.timestep), 4),
        "lean_max_deg": round(st["lean_max"], 2), "slide_m": round(st["slide"], 4),
        "direction_xy": [round(float(x), 4) for x in np.asarray(direction_xy, float)[:2]],
    }
    return ro


def lock_joints(model, data, keep: str) -> list:
    """Pin every hinge/slide joint except ``keep`` at its current value (zero-width
    limit). Returns the undo list for :func:`unlock_joints`."""
    undo = []
    for j in range(model.njnt):
        if int(model.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) == keep:
            continue
        undo.append((j, int(model.jnt_limited[j]), np.array(model.jnt_range[j])))
        q = float(data.qpos[model.jnt_qposadr[j]])
        model.jnt_limited[j] = 1
        model.jnt_range[j] = [q, q]
    return undo


def unlock_joints(model, undo: list) -> None:
    for j, lim, rng in undo:
        model.jnt_limited[j] = lim
        model.jnt_range[j] = rng


def drive(model, data, *, joint: str, apply: Callable[[Any, float | None], None],
          effort: float | Callable[[Any], float], sign: float, q_rest: float | None = None, full: bool = True,
          base_body: str = "base", free_qadr: int | None = None,
          lock_others: bool = True, on_step=None,
          trace_path: str | Path | None = None) -> Rollout:
    """DRIVE: move ``joint`` toward the limit ``sign`` selects (+1 = ``hi``), other
    hinge/slide joints locked, base free iff ``free_qadr`` is given.

    ``apply(data, u)`` applies a signed generalized effort along +q (N·m hinge, N slide;
    ``None`` = off). ``effort`` is the test limit: a number, or ``effort(data)`` when it
    depends on pose (handle force x lever). Velocity-limited servo:

        v_ref = clip((q_goal - q) / DRIVE_TAU_S, ±vmax),  vmax = avail / DRIVE_OPEN_TIME_S
        e     = v_ref - v
        I     = clip(I + effort / (vmax DRIVE_RAMP_S) · e dt, ±effort)    (per phase)
        u     = clip(M_jj e / DRIVE_TAU_V_S + I, ±effort)

    P gain = the DOF's inertia over a fixed time constant, not the limit: a gain scaled
    with the limit chatters at high k and manufactures divergence. The integral reaches
    the full limit ~DRIVE_RAMP_S into a stall, so a stuck leaf gets exactly the test
    effort. No gravity feed-forward: when gravity helps the opening it would eat the
    limit.

    Phases: ``open`` (to DRIVE_HOLD_FRAC of the travel, at most DRIVE_OPEN_S); then,
    only when ``full`` and it opened (≥ OPEN_FRAC): ``hold``, ``return`` (lands at ~0
    speed, not slamming the stop) and ``settle`` (actuator off).

    ``extra``: travel available, signed peak travel both ways, end q, carcass
    lean/slide (free base), bbox diagonal before/after. Read with :func:`drive_reading`."""
    from simsure.sim.records import _up, model_size_L
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    if jid < 0:
        raise ValueError(f"joint {joint!r} not in model")
    qadr, dadr = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
    lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
    q0 = float(data.qpos[qadr]) if q_rest is None else float(q_rest)
    sign = 1.0 if sign > 0 else -1.0
    avail = abs((hi if sign > 0 else lo) - q0)
    L0 = model_size_L(model, data)
    undo = lock_joints(model, data, joint) if lock_others else []
    vmax = max(avail, 1e-9) / T.DRIVE_OPEN_TIME_S
    lim = effort if callable(effort) else (lambda d, e=float(effort): e)
    tol = T.DRIVE_REACH_FRAC * avail
    q_hold = q0 + sign * T.DRIVE_HOLD_FRAC * avail

    dt = float(model.opt.timestep)

    def servo(goal):
        acc = {"I": 0.0}

        def control(m, d, i):
            if i == 0:
                acc["I"] = 0.0
            e_lim = lim(d)
            err = float(np.clip((goal - d.qpos[qadr]) / T.DRIVE_TAU_S, -vmax, vmax)
                        - d.qvel[dadr])
            acc["I"] = float(np.clip(acc["I"] + e_lim / (vmax * T.DRIVE_RAMP_S) * err * dt,
                                     -e_lim, e_lim))
            u = mass_diag(m, d, dadr) * err / T.DRIVE_TAU_V_S + acc["I"]
            apply(d, float(np.clip(u, -e_lim, e_lim)))
        return control

    def off(m, d, i):
        apply(d, None)

    st = {"peak": 0.0, "back": 0.0, "lean": 0.0, "slide": 0.0}
    if free_qadr is not None:
        a = free_qadr
        up0, xy0 = _up(data.qpos[a + 3:a + 7]), np.array(data.qpos[a:a + 2])

    def hook(i, d):
        x = (float(d.qpos[qadr]) - q0) * sign
        st["peak"], st["back"] = max(st["peak"], x), max(st["back"], -x)
        if free_qadr is not None:
            c = float(np.clip(_up(d.qpos[a + 3:a + 7]) @ up0, -1.0, 1.0))
            st["lean"] = max(st["lean"], float(np.degrees(np.arccos(c))))
            st["slide"] = max(st["slide"], float(np.linalg.norm(d.qpos[a:a + 2] - xy0)))
        if on_step is not None:
            on_step(i, d)

    opened = lambda: st["peak"] >= T.OPEN_FRAC * avail        # noqa: E731
    go_on = lambda: full and opened()                          # noqa: E731
    phases = [
        Phase("open", T.DRIVE_OPEN_S, servo(q_hold),
              until=lambda m, d, i: abs(d.qpos[qadr] - q_hold) <= tol),
        Phase("hold", T.DRIVE_HOLD_S, servo(q_hold), when=go_on),
        Phase("return", T.DRIVE_RETURN_S, servo(q0), when=go_on,
              until=lambda m, d, i: (abs(d.qpos[qadr] - q0) <= tol
                                     and abs(d.qvel[dadr]) <= T.DRIVE_REACH_FRAC * vmax)),
        Phase("settle", T.DRIVE_SETTLE_S, off, when=go_on),
    ]
    try:
        ro = run(model, data, phases, base_body=base_body, free_qadr=free_qadr,
                 target_joint=joint, size_L=L0, trace_path=trace_path, on_step=hook)
    finally:
        apply(data, None)
        unlock_joints(model, undo)
    ro.extra = {"joint": joint, "sign": sign, "q_rest": q0, "avail": avail,
                "range": [lo, hi], "vmax": vmax,
                "travel_peak": st["peak"], "travel_back": st["back"],
                "q_end": float(data.qpos[qadr]), "size_L0": L0,
                "size_L_end": model_size_L(model, data), "dt": float(model.opt.timestep)}
    if free_qadr is not None:
        ro.extra.update(max_lean_deg=st["lean"], max_slide_m=st["slide"],
                        end_lean_deg=float(np.degrees(np.arccos(np.clip(
                            _up(data.qpos[a + 3:a + 7]) @ up0, -1.0, 1.0)))),
                        end_slide_m=float(np.linalg.norm(data.qpos[a:a + 2] - xy0)))
    return ro


def _state(model, data):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    s = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, s, spec)
    return s


def _restore(model, data, s) -> None:
    mujoco.mj_setState(model, data, s, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model, data)


class JointWatch:
    """A5 joint isolation: the running peak excursion of every hinge/slide but the driven
    one from its value at :meth:`bind`, recorded per step.

    Two uses, same scene: the BASELINE (bind with ``driven=None``, then a plain
    :func:`settle` as long as a full drive: how far each joint drifts by itself) and the
    DRIVE (bind after the settle, pass as ``open_and_return(lock_others=False)``'s
    ``on_step`` and :meth:`reset` as its ``on_rewind``). Read with
    :func:`isolation_reading`."""

    def __init__(self):
        self.names, self.types = [], []
        self.qadr = self.q0 = self.max = np.zeros(0)
        self.hist: list = []

    def bind(self, model, data, driven: str | None) -> None:
        self.names, self.types, qadr = [], [], []
        for j in range(model.njnt):
            if int(model.jnt_type[j]) not in MP.HINGE_SLIDE:
                continue
            name = MP.id2name(model, MP.OBJ_JOINT, j) or f"joint{j}"
            if name == driven:
                continue
            self.names.append(name)
            self.types.append("hinge" if int(model.jnt_type[j]) == MP.JNT_HINGE
                              else "slide")
            qadr.append(int(model.jnt_qposadr[j]))
        self.qadr = np.array(qadr, int)
        self.q0 = np.array(data.qpos[self.qadr], float)
        self.reset()

    def reset(self) -> None:
        self.max = np.zeros(len(self.names))
        self.hist = []

    def __call__(self, i, d) -> None:
        self.max = np.maximum(self.max, np.abs(d.qpos[self.qadr] - self.q0))
        self.hist.append(self.max.copy())

    def at(self, steps: int) -> dict:
        """{joint: peak excursion over the first ``steps`` steps}."""
        if not self.hist:
            return dict.fromkeys(self.names, 0.0)
        h = self.hist[min(max(steps, 1), len(self.hist)) - 1]
        return dict(zip(self.names, (float(x) for x in h)))


def chain_children(model, joint: str) -> set[str]:
    """Joints that move WITH ``joint`` through the kinematic chain: every hinge/slide on a
    body in the subtree of ``joint``'s body, plus later joints on that same body (MuJoCo
    composes a body's joints in order). A5 does not count them."""
    jid = MP.name2id(model, MP.OBJ_JOINT, joint)
    if jid < 0:
        return set()
    root = int(model.jnt_bodyid[jid])
    out = set()
    for j in range(model.njnt):
        b = int(model.jnt_bodyid[j])
        if j == jid or (b == root and j < jid):
            continue
        while b > 0 and b != root:
            b = int(model.body_parentid[b])
        name = MP.id2name(model, MP.OBJ_JOINT, j)
        if b == root and name:
            out.add(name)
    return out


def chain_carriers(model, joint: str) -> set[str]:
    """Joints that CARRY ``joint``: every hinge/slide on an ancestor body of its body,
    plus earlier joints on that same body. Driving ``joint`` with them free pushes them
    by reaction (a lamp head driven on a free arm), which is not a coupling between
    separate parts; A5 records them as ``carrier`` and does not count them."""
    jid = MP.name2id(model, MP.OBJ_JOINT, joint)
    if jid < 0:
        return set()
    b = int(model.jnt_bodyid[jid])
    anc = set()
    x = int(model.body_parentid[b])
    while x > 0:
        anc.add(x)
        x = int(model.body_parentid[x])
    out = set()
    for j in range(model.njnt):
        if int(model.jnt_type[j]) not in MP.HINGE_SLIDE:
            continue
        jb = int(model.jnt_bodyid[j])
        if jb in anc or (jb == b and j < jid):
            name = MP.id2name(model, MP.OBJ_JOINT, j)
            if name:
                out.add(name)
    return out
