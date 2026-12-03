"""The record schema: phases, per-phase metrics, provenance, named
contact exclusions and dotted issue codes.

A rollout stores **measurements**, not booleans. :class:`MetricRecorder` streams one
~1 KB metric dict per phase segment while the sim runs; verdict functions read only
those dicts, so a threshold change is a re-score of stored records, never a re-sim.

Every :meth:`MetricRecorder.mark` opens a NEW segment, also when the phase name
repeats (a rewind or a direction flip), so a predicate scoped to a phase never reads
frames from a discarded attempt.

Metric keys (lengths m, angles deg, times s, penetrations mm):

    phase, seg, seconds, t0, t1, steps, fatal (the issue dict that aborted it, or None)
    nonfinite, warn_delta{NAME: n}, qacc_peak, qacc_steps_above
    pen_mm{pair_class: {start, max, held, end, growth}}    growth = max - start;
                               held = deepest depth seen on 2 consecutive steps (a
                               one-step contact glitch, e.g. MuJoCo box-box at a
                               shared edge reporting -0.8 m, is not a penetration)
    lean_max_deg, lean_end_deg, slide_max_m, slide_end_m       (base body)
    joint_drift_end            max |q_end - q_start| over hinge/slide DOFs (m|rad)
    travel{joint, signed_peak, end}                  (only with a target joint)
    tail_rms_speed, tail_rms_speed_norm, tail_disp_m, tail_disp_norm
                               over the last TAIL_S; norm = /sqrt(gL) and /L.
                               Speed and qacc are POINT-EQUIVALENT: a rotational
                               DOF's rate is multiplied by L, so m/s and rad/s never
                               mix. qacc_steps_above counts steps with
                               that |qacc| > QACC_SUSTAINED_G * g. With a target
                               joint, tail speed leaves its DOF out.
    t_last_moving_s            last time max|qvel| > REST_SPEED, from segment start
    energy_growth_frac         (peak - start) / max(|start|, peak KE)
    size_L                     bbox diagonal the norms use

Pair classes come from the geom's role: ``floor`` (world geoms), ``base`` (geoms
welded to the base body), ``leaf`` (everything else on the asset), ``robot``.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from simsure.core import thresholds as T

from simsure.core import mjproto as P
from simsure.core.mjproto import mujoco   # lazy: loaded only by a MuJoCo code path


def _mujoco_version() -> str | None:
    try:
        return mujoco.__version__
    except Exception:                                               # noqa: BLE001
        return None

SCHEMA_VERSION = "6.0"

ROLES = ("floor", "base", "leaf", "robot")
_WARNING_NAMES = ("INERTIA", "CONTACTFULL", "CNSTRFULL", "VGEOMFULL",
                  "BADQPOS", "BADQVEL", "BADQACC", "BADCTRL")


# --- issues and aggregation ------------------------------------------------------
SEVERITIES = ("pass", "warn", "fail")
NA = "n/a"


def issue(code: str, severity: str = "fail", subject: str | None = None,
          **detail) -> dict:
    """One finding: a dotted code (``physics.warning.badqacc``), a severity and
    optionally what it is about. ``severity`` is ``fail``, ``warn`` or ``n/a``."""
    if severity not in (*SEVERITIES, NA):
        raise ValueError(f"unknown severity {severity!r}")
    out = {"code": code, "severity": severity}
    if subject is not None:
        out["subject"] = subject
    if detail:
        out["detail"] = detail
    return out


# --- provenance --------------------------------------------------------------------
#: the checkout root (simsure/sim/records.py -> repo); no `.git` in an installed wheel
_REPO = Path(__file__).resolve().parents[2]
_MESH_SUFFIXES = (".obj", ".stl", ".msh", ".ply")


@lru_cache(maxsize=1)
def git_commit() -> str | None:
    """The code identity records carry, first found of:

    1. `[run] code_sha` (`SIMSURE_RUN_CODE_SHA`), tagged ``-snapshot``;
    2. HEAD of this checkout (``-dirty`` with local edits), only when `_REPO/.git`
       exists: an installed package sitting inside some other git repo must not stamp
       that repo's commit;
    3. a `SNAPSHOT_SHA` file at the root of a `git archive` snapshot, tagged ``-snapshot``;
    4. `simsure-<version>`."""
    from simsure import config as _config
    from simsure._version import __version__
    sha = (_config.load().run.code_sha or "").strip()
    if sha:
        return f"{sha}-snapshot"
    if (_REPO / ".git").exists():
        try:
            head = subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, timeout=10).stdout.strip()
            dirty = subprocess.run(["git", "-C", str(_REPO), "status", "--porcelain",
                                    "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:                                           # noqa: BLE001
            head, dirty = "", ""
        if head:
            return head + ("-dirty" if dirty else "")
    if (_REPO / "SNAPSHOT_SHA").is_file():
        words = (_REPO / "SNAPSHOT_SHA").read_text().split()
        if words:
            return f"{words[0]}-snapshot"
    return f"simsure-{__version__}"


def _sha1_file(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(model_xml: str | Path | None = None, *, source: str,
               hull_cache_key: str | None = None) -> dict:
    """What a stored verdict needs to be reproduced: MuJoCo version, the model file
    and its mesh files hashed, the code commit, and the dataset ``source``.

    ``source`` is required on purpose: every record writer must name its dataset."""
    if not source:
        raise ValueError("provenance needs the dataset name in `source`")
    out: dict[str, Any] = {"schema": SCHEMA_VERSION, "source": str(source),
                           "mujoco": _mujoco_version(),
                           "git_commit": git_commit()}
    if model_xml is not None:
        p = Path(model_xml)
        out["model_xml"] = p.name
        out["model_sha1"] = _sha1_file(p) if p.exists() else None
        meshes = sorted(q for q in p.parent.rglob("*")
                        if q.suffix.lower() in _MESH_SUFFIXES and q.is_file())
        h = hashlib.sha1()
        for q in meshes:
            h.update(str(q.relative_to(p.parent)).encode())
            h.update(_sha1_file(q).encode())
        out["meshes_sha1"] = h.hexdigest() if meshes else None
        out["n_mesh_files"] = len(meshes)
    if hull_cache_key is not None:
        out["hull_cache_key"] = hull_cache_key
    return out


# --- model reading -----------------------------------------------------------------
def contact_exclusions(model) -> dict:
    """Every contact exclusion in the model as NAMED body pairs, plus whether
    MuJoCo's parent-child filter is on. Recorded so `exclude` is never invisible."""
    def bname(b):
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
    pairs = []
    for sig in np.asarray(model.exclude_signature[:model.nexclude]).tolist():
        b1, b2 = int(sig) >> 16, int(sig) & 0xFFFF
        pairs.append(sorted([bname(b1), bname(b2)]))
    return {"pairs": pairs,
            "filterparent": not bool(model.opt.disableflags
                                     & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))}


def base_body_id(model, base_body: str = "base") -> int:
    """The carcass: the body named ``base``, else the first body under the world."""
    bid = P.name2id(model, P.OBJ_BODY, base_body)
    return int(bid) if bid >= 0 else (1 if model.nbody > 1 else 0)


def geom_roles(model, base_body: str = "base") -> np.ndarray:
    """Role index (into :data:`ROLES`) for every geom."""
    bid = base_body_id(model, base_body)
    base_weld = int(model.body_weldid[bid])
    roles = np.empty(model.ngeom, dtype=np.int8)
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        name = P.id2name(model, P.OBJ_BODY, b) or ""
        if b == 0:
            roles[g] = 0                                  # world geoms: the floor
        elif name.startswith("robot"):
            roles[g] = 3
        elif int(model.body_weldid[b]) == base_weld or b == bid:
            roles[g] = 1
        else:
            roles[g] = 2
    return roles


def model_size_L(model, data) -> float:
    """Bounding-box diagonal of the non-world colliders in the current pose, m."""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    pts = []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) == 0:
            continue
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        pts.append(data.geom_xpos[g] + (c + corners * h) @ data.geom_xmat[g].reshape(3, 3).T)
    if not pts:
        return 0.0
    pts = np.vstack(pts)
    return T.size_L(pts.min(0), pts.max(0))


def _pair_class_names() -> list[str]:
    n = len(ROLES)
    return ["-".join(sorted((ROLES[i], ROLES[j]))) for i in range(n) for j in range(n)]


def _up(quat) -> np.ndarray:
    w, x, y, z = np.asarray(quat, float) / (np.linalg.norm(quat) + 1e-12)
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def _warnings(data) -> np.ndarray:
    return np.array([data.warning[i].number for i in range(len(data.warning))], int)


def _r(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return x if not np.isfinite(x) else round(x, nd)


# --- the streaming recorder -----------------------------------------------------------
class MetricRecorder:
    """Stream per-phase metrics (and optionally a 50 Hz float32 trace) from a sim.

    ``free_qadr`` is the base freejoint's qpos address; with it the base pose is read
    from qpos (post-integration), else from ``xpos/xquat``.
    """

    def __init__(self, model, *, base_body: str = "base", free_qadr: int | None = None,
                 target_joint: str | None = None, size_L: float | None = None,
                 keep_trace: bool = False, qacc_threshold: float | None = None):
        self.m = model
        self.dt = float(model.opt.timestep)
        if not P.is_native(model):
            model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        self.bid = base_body_id(model, base_body)
        self.free_qadr = free_qadr
        roles = geom_roles(model, base_body)
        n = len(ROLES)
        self._names = _pair_class_names()
        self._cls_of = (np.minimum(roles[:, None], roles[None, :]) * n
                        + np.maximum(roles[:, None], roles[None, :]))
        self._ncls = n * n
        self.size_L = size_L
        #: counted in point-equivalent m/s^2 (see `_scale`); default = the scale-free
        #: sustained-divergence bar QACC_SUSTAINED_G * g.
        self.qacc_threshold = float(T.QACC_SUSTAINED_G * T.GRAVITY if qacc_threshold is None
                                    else qacc_threshold)
        # rotational DOFs (hinge, ball, free angular): their rate x L is a point speed,
        # so speeds and accelerations mix no units. Filled once L is known.
        rot = np.zeros(model.nv, bool)
        for j in range(model.njnt):
            t, d = model.jnt_type[j], int(model.jnt_dofadr[j])
            if t == P.JNT_HINGE:
                rot[d] = True
            elif t == P.JNT_BALL:
                rot[d:d + 3] = True
            elif t == P.JNT_FREE:
                rot[d + 3:d + 6] = True
        self._rot = rot
        self._scale = None
        # the driven DOF is left out of the rest speed: its motion is the task's
        # (``returned`` reads it)
        self._still = np.ones(model.nv, bool)
        self.target = None
        if target_joint:
            jid = P.name2id(model, P.OBJ_JOINT, target_joint)
            if jid >= 0:
                self.target = (target_joint, int(model.jnt_qposadr[jid]),
                               int(model.jnt_dofadr[jid]))
                self._still[self.target[2]] = False
        self._hs = np.array([int(model.jnt_qposadr[j]) for j in range(model.njnt)
                             if int(model.jnt_type[j]) in P.HINGE_SLIDE], int)
        self._tail_n = max(1, int(round(T.TAIL_S / self.dt)))
        self._every = max(1, int(round(1.0 / (T.SAMPLE_HZ * self.dt))))
        self.keep_trace = keep_trace
        self._samples: list[np.ndarray] = []
        self._phase_ids: list[int] = []
        self._done: list[dict] = []
        self._seg: dict | None = None
        self._nseg: dict[str, int] = {}

    # -- segments ------------------------------------------------------------------
    def mark(self, phase: str, seconds: float | None = None, data=None) -> None:
        """Close the current segment and open a new one named ``phase``. Pass ``data``
        so the baselines (pose, joints, warnings) are the state BEFORE the segment's
        first step; without it they are the first captured frame."""
        self._close()
        k = self._nseg.get(phase, 0)
        self._nseg[phase] = k + 1
        self._seg = {"phase": phase, "seg": k, "seconds": seconds, "steps": 0,
                     "fatal": None, "_start": None,
                     "_base": None if data is None else self._baseline(data)}

    def _baseline(self, data) -> dict:
        pos, quat = self._base_pose(data)
        return {"pos0": pos, "up0": _up(quat), "warn0": _warnings(data),
                "q0": np.array(data.qpos[self._hs]) if self._hs.size else None,
                "tq0": float(data.qpos[self.target[1]]) if self.target else None}

    def set_fatal(self, fatal: dict | None) -> None:
        """Record the fatal issue (:func:`issue` dict) that ended this segment."""
        if self._seg is not None and fatal and self._seg["fatal"] is None:
            self._seg["fatal"] = fatal

    def _base_pose(self, data):
        if self.free_qadr is not None:
            a = self.free_qadr
            return np.array(data.qpos[a:a + 3]), np.array(data.qpos[a + 3:a + 7])
        return np.array(data.xpos[self.bid]), np.array(data.xquat[self.bid])

    def capture(self, data) -> None:
        """Call right after each ``mj_step``."""
        s = self._seg
        if s is None:
            self.mark("run")
            s = self._seg
        pos, quat = self._base_pose(data)
        up = _up(quat)
        ncon = int(data.ncon)
        pen = np.zeros(self._ncls)
        if ncon:
            dist = np.asarray(data.contact.dist[:ncon], float)
            g = np.asarray(data.contact.geom[:ncon], int)
            cls = self._cls_of[g[:, 0], g[:, 1]]
            np.minimum.at(pen, cls, dist)
        pen = -np.minimum(pen, 0.0) * 1000.0                     # mm
        qv = np.asarray(data.qvel)
        e = np.asarray(data.energy, float)
        finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(qv))
                      and np.all(np.isfinite(data.qacc)))
        warn = _warnings(data)
        if s["_start"] is None:
            if self.size_L is None:
                self.size_L = model_size_L(self.m, data)
            L = self.size_L
            if self._scale is None:
                self._scale = np.where(self._rot, L or 1.0, 1.0)
            s.update(s["_base"] or self._baseline(data))
            s.update(_start=True, t0=float(data.time),
                     pen_start=pen.copy(), pen_max=pen.copy(), pen_held=np.zeros_like(pen),
                     pen_end=np.zeros_like(pen),
                     e0=None, e_peak=-np.inf, ke_peak=0.0,
                     lean_max=0.0, slide_max=0.0, qacc_peak=0.0, qacc_above=0,
                     nonfinite=False, last_moving=-1, tpeak=0.0, tail_speed=np.zeros(self._tail_n),
                     tail_pos=np.zeros((self._tail_n, 3)), L=L)
        # point-equivalent speed (m/s) and acceleration (m/s^2): rotational DOFs x L
        qacc_n = float(np.linalg.norm(data.qacc * self._scale)) if self.m.nv else 0.0
        speed = float(np.linalg.norm((qv * self._scale)[self._still])) if self.m.nv else 0.0
        i = s["steps"]
        s["steps"] = i + 1
        s["t1"] = float(data.time)
        s["pen_max"] = np.maximum(s["pen_max"], pen)
        s["pen_held"] = np.maximum(s["pen_held"], np.minimum(pen, s["pen_end"]))
        s["pen_end"] = pen
        lean = float(np.degrees(np.arccos(np.clip(float(up @ s["up0"]), -1.0, 1.0))))
        slide = float(np.linalg.norm(pos[:2] - s["pos0"][:2]))
        s["lean_max"] = max(s["lean_max"], lean)
        s["slide_max"] = max(s["slide_max"], slide)
        s["lean_end"], s["slide_end"] = lean, slide
        s["qacc_peak"] = max(s["qacc_peak"], qacc_n) if np.isfinite(qacc_n) else np.inf
        s["qacc_above"] += int(not np.isfinite(qacc_n) or qacc_n > self.qacc_threshold)
        s["nonfinite"] |= not finite
        if self.m.nv and float(np.max(np.abs(qv))) > T.REST_SPEED:
            s["last_moving"] = i
        s["tail_speed"][i % self._tail_n] = speed
        s["tail_pos"][i % self._tail_n] = pos
        s["warn_end"] = warn
        tot = float(e.sum())
        if np.isfinite(tot):
            if s["e0"] is None:
                s["e0"] = tot
            s["e_peak"] = max(s["e_peak"], tot)
            s["ke_peak"] = max(s["ke_peak"], float(e[1]))
        if self._hs.size:
            s["qend"] = np.array(data.qpos[self._hs])
        if self.target:
            d = float(data.qpos[self.target[1]]) - s["tq0"]
            if abs(d) > abs(s["tpeak"]):
                s["tpeak"] = d
            s["tend"] = d
        if self.keep_trace and i % self._every == 0:
            row = [float(data.time), *pos, *quat,
                   float(data.qpos[self.target[1]]) if self.target else np.nan,
                   float(qv[self.target[2]]) if self.target else np.nan,
                   float(pen.max()), qacc_n, float(e[1]), float(e[0]), float(ncon)]
            self._samples.append(np.asarray(row, np.float32))
            self._phase_ids.append(len(self._done))

    def _close(self) -> None:
        s = self._seg
        self._seg = None
        if s is None:
            return
        if not s["_start"]:
            self._done.append({"phase": s["phase"], "seg": s["seg"], "steps": 0,
                               "seconds": s["seconds"], "fatal": s["fatal"]})
            return
        names = self._names
        pen = {}
        for c in np.nonzero((s["pen_max"] > 0) | (s["pen_start"] > 0))[0]:
            pen[names[c]] = {"start": _r(s["pen_start"][c], 6), "max": _r(s["pen_max"][c], 6),
                             "held": _r(s["pen_held"][c], 6), "end": _r(s["pen_end"][c], 6),
                             "growth": _r(s["pen_max"][c] - s["pen_start"][c], 6)}
        n = min(s["steps"], self._tail_n)
        idx = np.arange(s["steps"] - n, s["steps"]) % self._tail_n
        tsp, tpos = s["tail_speed"][idx], s["tail_pos"][idx]
        rms = float(np.sqrt(np.mean(tsp ** 2))) if n else 0.0
        disp = float(np.max(np.linalg.norm(tpos - tpos[0], axis=1))) if n else 0.0
        L = s["L"]
        g = float(np.linalg.norm(self.m.opt.gravity)) or T.GRAVITY
        wd = s["warn_end"] - s["warn0"]
        e0 = s["e0"]
        egrow = None
        if e0 is not None:
            egrow = (s["e_peak"] - e0) / max(abs(e0), s["ke_peak"], 1e-6)
        out = {
            "phase": s["phase"], "seg": s["seg"], "seconds": s["seconds"],
            "t0": _r(s["t0"]), "t1": _r(s["t1"]), "steps": s["steps"], "fatal": s["fatal"],
            "nonfinite": bool(s["nonfinite"]),
            "warn_delta": {_WARNING_NAMES[k] if k < len(_WARNING_NAMES) else str(k): int(v)
                           for k, v in enumerate(wd) if v > 0},
            "qacc_peak": _r(s["qacc_peak"], 1), "qacc_steps_above": int(s["qacc_above"]),
            "pen_mm": pen,
            "lean_max_deg": _r(s["lean_max"], 6), "lean_end_deg": _r(s["lean_end"], 6),
            "slide_max_m": _r(s["slide_max"], 6), "slide_end_m": _r(s["slide_end"], 6),
            "joint_drift_end": (_r(float(np.max(np.abs(s["qend"] - s["q0"]))), 6)
                                if s.get("q0") is not None and "qend" in s else 0.0),
            "tail_rms_speed": _r(rms, 5), "tail_disp_m": _r(disp, 5),
            "tail_rms_speed_norm": _r(rms / np.sqrt(g * L), 5) if L else None,
            "tail_disp_norm": _r(disp / L, 5) if L else None,
            "t_last_moving_s": _r((s["last_moving"] + 1) * self.dt, 4),
            "energy_growth_frac": _r(egrow, 4),
            "size_L": _r(L, 4),
        }
        if self.target:
            out["travel"] = {"joint": self.target[0], "signed_peak": _r(s["tpeak"], 5),
                             "end": _r(s.get("tend", 0.0), 5)}
        self._done.append(out)

    # -- output ------------------------------------------------------------------------
    def metrics(self) -> list[dict]:
        """Every closed segment, in order (closes the open one)."""
        self._close()
        return list(self._done)

    TRACE_COLUMNS = ("t", "x", "y", "z", "qw", "qx", "qy", "qz", "q_target",
                     "qdot_target", "pen_max_mm", "qacc_norm", "ke", "pe", "ncon")

    def save_trace(self, path: str | Path) -> Path:
        """Write the 50 Hz float32 trace as npz, atomically (temp + os.replace)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = (np.vstack(self._samples) if self._samples
               else np.zeros((0, len(self.TRACE_COLUMNS)), np.float32))
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, samples=arr, phase_index=np.asarray(self._phase_ids, np.int16),
                            columns=np.array(self.TRACE_COLUMNS),
                            phases=np.array([f"{d['phase']}#{d['seg']}" for d in self.metrics()]))
        os.replace(tmp, path)
        return path


def phase(metrics: list[dict], name: str, seg: int = -1) -> dict | None:
    """The ``seg``-th segment of phase ``name`` (default: the last one)."""
    hits = [m for m in metrics if m.get("phase") == name]
    return hits[seg] if hits else None
