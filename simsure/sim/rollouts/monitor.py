"""The rollout runner: :func:`run` steps a model through named phases with a
:class:`~simsure.sim.records.MetricRecorder` and a :class:`FatalMonitor` attached,
and returns per-phase metrics (plus a 50 Hz trace when a path is given)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from simsure.core import mjproto as MP
from simsure.core.mjproto import mujoco
from simsure.core import thresholds as T
from simsure.sim.records import MetricRecorder, issue, phase as _phase


#: VGEOMFULL fills during rendering only; not physics.
NONFATAL_WARNINGS = frozenset({"VGEOMFULL"})


_WARN = ("INERTIA", "CONTACTFULL", "CNSTRFULL", "VGEOMFULL",
         "BADQPOS", "BADQVEL", "BADQACC", "BADCTRL")


class FatalMonitor:
    """Online tripwire for a rollout. Construct it before the first step.

    * turns MuJoCo's auto-reset OFF (``mjDSBL_AUTORESET``): with it on, a bad state
      silently resets and the run reads as healthy;
    * fatal on a physics warning delta, a non-finite state, or |qacc| > QACC_EXPLODE;
    * ``dropped`` free body: fatal when the first sample moves more than
      JUMP_FACTOR x ballistic + JUMP_EXTRA_M, or has not fallen
      GRAVITY_RESPONSE_FRAC of ballistic by sample GRAVITY_RESPONSE_SAMPLES.

    :meth:`check` returns the first fatal issue (sticky), else None.
    """

    def __init__(self, model, data, *, free_qadr: int | None = None,
                 dropped: bool = False):
        if not MP.is_native(model):
            model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
        self.dt = float(model.opt.timestep)
        self.w0 = np.array([data.warning[i].number for i in range(len(data.warning))])
        self.k = max(1, int(round(1.0 / (T.SAMPLE_HZ * self.dt))))
        self.free_qadr = free_qadr if dropped else None
        if self.free_qadr is not None:
            a = self.free_qadr
            self.p0 = np.array(data.qpos[a:a + 3])
            dadr = None
            for j in range(model.njnt):
                if int(model.jnt_qposadr[j]) == a:
                    dadr = int(model.jnt_dofadr[j])
            self.v0 = float(np.linalg.norm(data.qvel[dadr:dadr + 3])) if dadr is not None else 0.0
        self.g = float(np.linalg.norm(model.opt.gravity))
        self.step = 0
        self.fatal: dict | None = None

    def check(self, data) -> dict | None:
        if self.fatal is not None:
            return self.fatal
        self.step += 1
        f = None
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
                and np.all(np.isfinite(data.qacc))):
            f = issue("physics.state.nonfinite")
        if f is None:
            w = np.array([data.warning[i].number for i in range(len(data.warning))])
            hit = [_WARN[i] if i < len(_WARN) else str(i)
                   for i in np.nonzero(w - self.w0 > 0)[0]]
            hit = [h for h in hit if h not in NONFATAL_WARNINGS]
            if hit:
                f = issue(f"physics.warning.{hit[0].lower()}", warnings=hit)
        if f is None and data.qacc.size and float(np.max(np.abs(data.qacc))) > T.QACC_EXPLODE:
            f = issue("physics.qacc.explode", qacc=float(np.max(np.abs(data.qacc))))
        if f is None and self.free_qadr is not None:
            a = self.free_qadr
            disp = float(np.linalg.norm(np.asarray(data.qpos[a:a + 3]) - self.p0))
            if self.step == self.k:
                lim = T.JUMP_FACTOR * T.ballistic_m(self.k * self.dt, self.v0, self.g) \
                    + T.JUMP_EXTRA_M
                if disp > lim:
                    f = issue("physics.drop.ballistic_jump", disp_m=disp, limit_m=lim)
            if self.step == T.GRAVITY_RESPONSE_SAMPLES * self.k:
                need = T.GRAVITY_RESPONSE_FRAC * T.ballistic_m(self.step * self.dt, 0.0, self.g)
                if disp < need:
                    f = issue("physics.drop.no_gravity_response", disp_m=disp, need_m=need)
        if f is not None:
            f.setdefault("detail", {})["step"] = self.step
            self.fatal = f
        return self.fatal


@dataclass
class Phase:
    """``control(model, data, i)`` runs before each ``mj_step``; ``until`` after it ends
    the phase early."""
    name: str
    seconds: float
    control: Callable[[Any, Any, int], None] | None = None
    until: Callable[[Any, Any, int], bool] | None = None
    #: False when reached skips the phase (no segment, no steps)
    when: Callable[[], bool] | None = None


@dataclass
class Rollout:
    metrics: list[dict]
    fatal: dict | None
    steps: int
    trace_path: str | None = None
    issues: list[dict] = field(default_factory=list)
    readings: dict = field(default_factory=dict)
    #: primitive-specific, not per-phase (drive: travel, carcass)
    extra: dict = field(default_factory=dict)

    def phase(self, name: str, seg: int = -1) -> dict | None:
        return _phase(self.metrics, name, seg)


def run(model, data, phases: list[Phase], *, base_body: str = "base",
        free_qadr: int | None = None, dropped: bool = False,
        target_joint: str | None = None, size_L: float | None = None,
        trace_path: str | Path | None = None, on_step=None,
        qacc_threshold: float | None = None) -> Rollout:
    """Step ``phases`` in order; abort on the first fatal (that phase carries ``fatal``).
    ``on_step(i, data)`` runs after every step (``i`` within the phase); returning
    ``True`` ends the rollout."""
    mon = FatalMonitor(model, data, free_qadr=free_qadr, dropped=dropped)
    rec = MetricRecorder(model, base_body=base_body, free_qadr=free_qadr,
                         target_joint=target_joint, size_L=size_L,
                         keep_trace=trace_path is not None, qacc_threshold=qacc_threshold)
    steps, stop = 0, False
    for ph in phases:
        if ph.when is not None and not ph.when():
            continue
        rec.mark(ph.name, seconds=ph.seconds, data=data)
        for i in range(int(round(ph.seconds / model.opt.timestep))):
            if ph.control is not None:
                ph.control(model, data, i)
            mujoco.mj_step(model, data)
            steps += 1
            rec.capture(data)
            if mon.check(data) is not None:
                rec.set_fatal(mon.fatal)
                break
            if on_step is not None and on_step(i, data) is True:
                stop = True
                break
            if ph.until is not None and ph.until(model, data, i):
                break
        if mon.fatal is not None or stop:
            break
    metrics = rec.metrics()
    path = str(rec.save_trace(trace_path)) if trace_path is not None else None
    return Rollout(metrics=metrics, fatal=mon.fatal, steps=steps, trace_path=path,
                   issues=[mon.fatal] if mon.fatal else [])
