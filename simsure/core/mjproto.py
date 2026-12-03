"""The model/data protocol the shared readers run on, MuJoCo or not.

The gate readers (`records.MetricRecorder`, `rollouts.monitor.FatalMonitor`/`JointWatch`,
`probe_scenes` torque and pull geometry, `wheels`, `mount.opening_direction`) read a
compiled model and its data through MuJoCo's array layout (`jnt_qposadr`,
`geom_xpos`, ...). The MuJoCo verifier passes an `MjModel`/`MjData`; the Newton
verifier passes `simsure.verify.newton.nview.NModel`/`NData`, which carry the same
arrays built from the Newton model and state, plus ``native = True``. The few
operations that need the physics engine itself (names, kinematics, Jacobians, mass
matrix, gravity bias) go through the functions here: on a native model they call its
own methods, on a MuJoCo model the matching MuJoCo function.

This module never imports MuJoCo at load. :data:`mujoco` is a lazy proxy: the shared
modules bind it in place of ``import mujoco``, so importing them costs nothing and
only a MuJoCo code path ever loads the package.
"""
from __future__ import annotations

import importlib

import numpy as np


class _LazyModule:
    """``import mujoco`` on first attribute access, not at import time."""

    def __init__(self, name: str):
        self._name = name
        self._mod = None

    def __getattr__(self, k):
        if self._mod is None:
            self._mod = importlib.import_module(self._name)
        return getattr(self._mod, k)


mujoco = _LazyModule("mujoco")

# MuJoCo's enum values (stable across versions; `tests/test_newton_nomujoco.py` checks
# them against the installed MuJoCo). Compared as ints: in MuJoCo 3.15
# `np.int32 in (mjtJoint.X, ...)` is False.
JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE = 0, 1, 2, 3
HINGE_SLIDE = (JNT_SLIDE, JNT_HINGE)
GEOM_PLANE, GEOM_HFIELD, GEOM_SPHERE, GEOM_CAPSULE, GEOM_ELLIPSOID = 0, 1, 2, 3, 4
GEOM_CYLINDER, GEOM_BOX, GEOM_MESH, GEOM_SDF = 5, 6, 7, 8
CONE_PYRAMIDAL, CONE_ELLIPTIC = 0, 1
# (option flag bits differ between MuJoCo versions: the MuJoCo paths read them from
# the enum; a native model has no such flags)
OBJ_BODY, OBJ_JOINT, OBJ_GEOM = "body", "joint", "geom"


def is_native(model) -> bool:
    return bool(getattr(model, "native", False))


def _obj(kind: str):
    return getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}")


def name2id(model, kind: str, name) -> int:
    """`mj_name2id`: -1 when absent."""
    if is_native(model):
        return model.name2id(kind, name)
    if name is None:
        return -1
    return int(mujoco.mj_name2id(model, _obj(kind), name))


def id2name(model, kind: str, i: int) -> str | None:
    """`mj_id2name`: None when unnamed or out of range."""
    if is_native(model):
        return model.id2name(kind, i)
    return mujoco.mj_id2name(model, _obj(kind), int(i))


def forward(model, data) -> None:
    """Recompute positions-dependent quantities (`mj_forward`)."""
    if is_native(model):
        data.forward()
    else:
        mujoco.mj_forward(model, data)


def kinematics(model, data) -> None:
    """Body/geom/joint frames from ``data.qpos`` (`mj_kinematics`)."""
    if is_native(model):
        data.forward()
    else:
        mujoco.mj_kinematics(model, data)


def jacp(model, data, point, body: int) -> np.ndarray:
    """(3, nv) translational Jacobian of a world point fixed on ``body`` (`mj_jac`)."""
    if is_native(model):
        return data.jacp(np.asarray(point, float), int(body))
    out = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, out, None, np.asarray(point, float), int(body))
    return out


def gravity_bias(model, data) -> np.ndarray:
    """``qfrc_bias`` with every velocity zeroed (gravity only, no Coriolis): the reading
    `probe_scenes.torque_reference` takes. The MuJoCo path zeroes qvel, runs
    `mj_forward` and restores qvel and the warmstart, as it always did."""
    if is_native(model):
        return data.gravity_bias()
    qvel = data.qvel.copy()
    qacc_warm = data.qacc_warmstart.copy()
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    out = np.array(data.qfrc_bias, float)
    data.qvel[:] = qvel
    data.qacc_warmstart[:] = qacc_warm
    mujoco.mj_forward(model, data)
    return out


def mass_diag(model, data, dof: int) -> float:
    """M[dof, dof], the joint-space inertia the DOF sees (after a forward)."""
    if is_native(model):
        return float(data.mass_diag(int(dof)))
    qm = getattr(data, "qM", None)
    if qm is not None:
        return float(qm[model.dof_Madr[dof]])
    e = np.zeros(model.nv)
    e[dof] = 1.0
    out = np.zeros(model.nv)
    mujoco.mj_mulM(model, data, out, e)
    return float(out[dof])
