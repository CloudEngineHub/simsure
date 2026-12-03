"""Text edits on emitted MJCF: joint attrs and ranges, frictionloss floor, noslip and
rest-clear switches, mass scaling, atomic writes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from simsure.core.mjcf_text import with_memory, with_noslip
from simsure.refine import colliders, meshprep
from simsure.sim import probe_scenes as PS
from simsure.refine.convert.roles import DEGENERATE_FLOOR_MARGIN
from simsure.core.fileio import atomic_write


#: The carcass<->leaf contact must not depend on how the harness holds the asset.
#:
#: MuJoCo's parent-child contact filter (`<flag filterparent>`, on by default) skips a
#: pair whose welds are parent and child -- but only ``if (weld1 && weld2)``, i.e. never
#: when one of them is the world. So a welded carcass has `body_weldid == 0`, the guard
#: is false, and A6 sees the leaf hit the body it hangs off; `floor_scene` then adds a
#: freejoint for every free-base gate, the weld stops being 0, and A8/G1/G6/G6b/I2
#: silently lose that contact. Without this flag most A8 passes on as-shipped assets
#: are leaves sitting inside a carcass.
#:
#: Disabling the filter in the model, not in the probe, is what makes the two agree --
#: a probe-side flag would fix A8 and leave G1/G6/G6b/I2 wrong, and a per-pair
#: `<contact><pair>` would need `n_carcass x n_leaf` of them (thousands on a decomposed
#: cabinet) to say the same thing.
#:
#: Safe here because the converter emits exactly one moving chain: every non-target
#: articulation is welded into the carcass (`run()` flattens nested ones), so `base` and
#: the target leaf are the only parent-child weld pair in the file, and that is the pair
#: we want. `tests/test_contact_filter.py` asserts no other contact appears.
#: The collision-exclude `<exclude>` is unaffected and still suppresses the pair where a
#: rung asks for it.
FILTERPARENT = "disable"


#: The `frictionloss` rung's `k` in `frictionloss = k * tau_ref`. 1.2 because `tau_fric`
#: must exceed the gravitational holding torque to hold at all. The residual creep above
#: k = 1 is set by `solreffriction`, not by k (k = 1.0 to 3.0 give identical drift), so k
#: only locates the k < 1 / k >= 1 threshold and a sweep needs {0.8, 1.0, 1.2}.
#:
#: Two constants, two populations. On a gravity-loaded joint friction must hold the leaf
#: shut against `tau_g` (A3 is measured on it): `FRICTIONLOSS_K_GRAVITY`. On a degenerate
#: joint -- a truly vertical hinge or a horizontal slide, where `qfrc_bias` is exactly 0
#: (about a quarter of articulated objects) -- there is no load to hold, so the floor term
#: `FRICTIONLOSS_K_FLOOR * m_leaf*g*r_cg` only gives the joint some resistance.
#: `joint_resistance[].sized_by` says which population a joint is in, so the two are
#: never pooled in a rate.
#:
#: Neither can block A6/A8 by arithmetic: the handle pull is the joint's frictionloss +
#: |gravity torque| + a move term (`PS.pull_torque`), so whatever this rung writes is
#: added to the pull.
FRICTIONLOSS_K_GRAVITY = 1.2      # vs |qfrc_bias|: hold the leaf against its own weight


#: The floor term as a fraction of `K_TORQUE_DEFAULT`. The pull adds frictionloss on
#: top, so this no longer has to stay below the pull; the value is kept so converter
#: output does not move.
FRICTIONLOSS_FLOOR_OF_PROBE = 0.5


#: The floor coefficient itself (~0.34). Derived so it cannot drift away from the pull
#: it is defined against; `tests/test_convert_physics_repairs.py` asserts the inequality that matters.
FRICTIONLOSS_K_FLOOR = FRICTIONLOSS_FLOOR_OF_PROBE * PS.K_TORQUE_DEFAULT


#: The floor term's ceiling, as a force at the leaf's far rim (N; a slide: at the
#: DOF). The floor is linear in leaf mass (0.34 m g on a slide), so a 20 kg drawer would
#: get 67 N of friction and a 60 kg one 200 N: a joint no person or robot arm would call
#: free. Real breakaway forces are 5-30 N for cabinet doors and drawers, so the floor
#: stops at 20 N (= `PS.REFERENCE_FORCE_N`, the 6 kg reference leaf: lighter leaves keep
#: their mass-scaled floor). Gravity-loaded joints keep `FRICTIONLOSS_K_GRAVITY * tau_g`
#: in full: holding a leaf against its weight is not capped.
FRICTIONLOSS_FLOOR_MAX_N = PS.REFERENCE_FORCE_N


def frictionloss_floor(tau_floor: float, rim_arm: float) -> tuple[float, bool]:
    """The `frictionloss` floor term ``FRICTIONLOSS_K_FLOOR * m g r_cg``, capped at
    ``FRICTIONLOSS_FLOOR_MAX_N`` at the far rim (``rim_arm`` m; 1.0 for a slide).
    Returns (frictionloss before ``frictionloss_k``, capped?). A rim of 0 (no collider
    on the leaf) leaves the floor uncapped."""
    fl = FRICTIONLOSS_K_FLOOR * float(tau_floor)
    cap = FRICTIONLOSS_FLOOR_MAX_N * float(rim_arm)
    if rim_arm > 0.0 and fl > cap:
        return cap, True
    return fl, False


#: `priority` on the object's own geoms, so the asset's mu wins MuJoCo's contact mix
#: instead of being max'd away by the floor plane's default `1 0.005 0.0001`. MuJoCo
#: takes the elementwise max of the two frictions when priorities are equal, and the
#: higher-priority geom's friction outright when they differ, so without this every
#: material except rubber would be overridden to mu = 1.0 by the floor.
#:
#: The priority goes on the object, never on the floor: priority on the floor would pin
#: every contact at the floor's mu, which is the same defect facing the other way.
#: `floor_scene.build_floor_scene` must therefore leave its plane at the default 0.
GEOM_PRIORITY = 1


def _set_joint_attrs(model: str, name: str, frictionloss: float, damping: float) -> str:
    """Set `frictionloss`/`damping` on the named `<joint>` in an MJCF string.

    A rewrite rather than a build-time f-string because the values are not known until
    the model compiles: sizing them needs `qfrc_bias` at the rest pose, which needs the
    finished model. Any existing value of either attribute is replaced, not appended:
    MuJoCo takes the last of a repeated attribute, so appending would leave the model's
    real value depending on attribute order.
    """
    def repl(m: re.Match) -> str:
        tag = re.sub(r'\s(?:frictionloss|damping)="[^"]*"', "", m.group(0)[:-2]).rstrip()
        return f'{tag} frictionloss="{frictionloss:.6g}" damping="{damping:.6g}"/>'

    pat = re.compile(r'<joint\b[^>]*\bname="' + re.escape(name) + r'"[^>]*/>')
    return pat.sub(repl, model, count=1)


def _set_joint_range(model: str, name: str, lo: float, hi: float) -> str:
    """Set `range` on the named `<joint>` in an MJCF string (any existing value replaced)."""
    def repl(m: re.Match) -> str:
        tag = re.sub(r'\srange="[^"]*"', "", m.group(0)[:-2]).rstrip()
        return f'{tag} range="{lo:.6g} {hi:.6g}"/>'

    pat = re.compile(r'<joint\b[^>]*\bname="' + re.escape(name) + r'"[^>]*/>')
    return pat.sub(repl, model, count=1)


def _spinner_joints(info: dict) -> set:
    """Joint names a convert_info marks `leaf_spinner` (target, multi-joint rows, extras)."""
    out = {"j_target"} if info.get("leaf_spinner") else set()
    rows = list((info.get("multi_joint_build") or {}).get("joints") or [])
    rows += list(info.get("extra_joints") or [])
    for r in rows:
        if isinstance(r, dict) and (r.get("leaf_spinner")
                                    or (r.get("target_info") or {}).get("leaf_spinner")):
            out.add(r.get("joint") or r.get("name"))
    return out - {None}


def raise_slides_to_probe_floor(model_dir: Path, *, stage: str = "final") -> dict:
    """The range-floor repair on a finished model dir. Every non-spinner slide of
    ``model.xml`` whose span is under `PS.degenerate_floor` on the compiled model is
    raised to it x `DEGENERATE_FLOOR_MARGIN`, in every ``model*.xml`` of the dir. The
    in-build pass (`Converter._raise_to_probe_floor`) runs before the carve; the carve,
    the multi-joint finish and a hull merge change the leaf's geom AABBs and so the
    floor, and the probe would then score a just-raised slide `degenerate`. Records
    ``range_floored_probe_<stage>`` in convert_info; returns
    ``{joint: {from, to, probe_floor_m}}``."""
    import mujoco
    model_dir = Path(model_dir)
    xml = model_dir / "model.xml"
    ci = model_dir / "convert_info.json"
    info = json.loads(ci.read_text()) if ci.exists() else {}
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    spin = _spinner_joints(info)
    changed = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        a, b = float(m.jnt_range[j][0]), float(m.jnt_range[j][1])
        floor = PS.degenerate_floor(m, d, {"jtype": "slide", "jid": j})
        if name in spin or not (0 < b - a < floor):
            continue
        changed[name] = {"from": [a, b], "to": [a, a + floor * DEGENERATE_FLOOR_MARGIN],
                         "probe_floor_m": round(floor, 6)}
    if not changed:
        return {}
    for p in sorted(model_dir.glob("model*.xml")):
        t = p.read_text()
        for name, c in changed.items():
            t = _set_joint_range(t, name, *c["to"])
        atomic_write(p, t)
    mujoco.MjModel.from_xml_path(str(xml))                    # must still compile
    if ci.exists():
        info[f"range_floored_probe_{stage}"] = changed
        info.setdefault("notes", []).append(
            f"slide range raised to the probe's floor ({stage}): {sorted(changed)}")
        atomic_write(ci, json.dumps(info, indent=2, default=str))
    return changed


def _reverse_joint(model: str, name: str, travel: float) -> str:
    """The named `<joint>` opening the other way: axis negated, range ``[0, travel]``.
    Rest stays at q = 0 (``rot(q, a)`` at q = 0 is the identity either way)."""
    def repl(m: re.Match) -> str:
        tag = m.group(0)
        ax = re.search(r'\saxis="([^"]*)"', tag)
        axis = -np.array([float(x) for x in ax.group(1).split()]) if ax else -np.array([0, 0, 1.0])
        tag = re.sub(r'\s(?:axis|range)="[^"]*"', "", tag[:-2]).rstrip()
        return f'{tag} axis="{_fmt(axis)}" range="0 {travel:.6g}"/>'

    pat = re.compile(r'<joint\b[^>]*\bname="' + re.escape(name) + r'"[^>]*/>')
    out, n = pat.subn(repl, model, count=1)
    if n != 1:
        raise RuntimeError(f"joint_direction: joint {name!r} not found to reverse")
    return out


_fmt = meshprep.fmt


def _xml_name(s: str) -> str:
    """A URDF joint name made safe to use as an MJCF body name.

    Source joint names are free text and do reach here: an intermediate chain link is
    named after the joint above it, and a name carrying a quote would end the attribute
    early and produce a model that compiles into something else entirely.
    """
    return re.sub(r"[^0-9A-Za-z_.-]", "_", str(s)) or "j"


def friction_scale() -> float:
    """The joint-friction sweep multiplier, from config `refine.friction_scale`
    (env `SIMSURE_REFINE_FRICTION_SCALE`, default 1.0). Used to sweep
    `FRICTIONLOSS_K_GRAVITY` over {0.8, 1.0, 1.2} without touching every call site.

    It scales both terms, so a sweep cannot silently re-proportion the gravity-loaded
    and degenerate populations against each other.
    """
    from simsure import config as _config
    return float(_config.load().refine.friction_scale)


def joint_noslip() -> bool:
    """MuJoCo's no-slip pass (:func:`with_noslip`) on arms with the `frictionloss` rung,
    on by default: it removes nearly all A3 creep. Joints that jam under it are leaves
    touching the carcass at rest (see `rest_clear`). `SIMSURE_REFINE_JOINT_NOSLIP=0` turns
    it off for A/B runs."""
    from simsure import config as _config
    return bool(_config.load().refine.joint_noslip)


def rest_clear() -> bool:
    """`colliders.clear_rest_overlap` on every model built with no-slip, on by default.
    `SIMSURE_REFINE_REST_CLEAR=0` turns it off for A/B runs."""
    from simsure import config as _config
    return bool(_config.load().refine.rest_clear)


def collision_hulls(model) -> int:
    """Collider meshes (group 3) in a finished model: an ``MjModel`` or a ``model.xml``
    path. Count from the written model, not during emit: the leaf carve, the hull merge
    and the rest-overlap clear split or drop colliders after emit."""
    if not hasattr(model, "geom_group"):
        import mujoco
        model = mujoco.MjModel.from_xml_path(str(model))
    return int(sum(1 for g in range(model.ngeom) if model.geom_group[g] == 3))


def clear_rest_overlap(asset: Path, repairs) -> dict | None:
    """The no-slip pass (:func:`noslip_option`) makes a leaf-carcass collider overlap at
    rest a hard lock: clear every such pair first (`colliders.clear_rest_overlap`).
    None when the model is built without no-slip or the flag is off."""
    if not (repairs.frictionloss and joint_noslip() and rest_clear()):
        return None
    try:
        return colliders.clear_rest_overlap(asset)
    except Exception as e:                                            # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def noslip_option(model: str, repairs) -> str:
    """No-slip only on an arm with the `frictionloss` rung, flag on. The
    no-slip pass needs a dense constraint matrix (8 * nefc^2 bytes), so the arena is
    sized with it (:func:`with_memory`)."""
    if repairs.frictionloss and joint_noslip():
        return with_memory(with_noslip(model))
    return model


_MASS_TAG = re.compile(r"<(?:geom|inertial)\b[^>]*>")


_MASS_ATTR = re.compile(r'(?<=\s)(mass|density|diaginertia|fullinertia)="([^"]*)"')


def _scale_masses(xml: str, k: float) -> str:
    """Every `<geom>` mass/density and `<inertial>` mass/inertia in ``xml``, times ``k``.
    Inertia is linear in mass at fixed geometry, so this scales the whole object."""
    def attr(m: re.Match) -> str:
        vals = " ".join(f"{float(v) * k:.10g}" for v in m.group(2).split())
        return f'{m.group(1)}="{vals}"'
    return _MASS_TAG.sub(lambda t: _MASS_ATTR.sub(attr, t.group(0)), xml)


def _round_or_none(x: float | None, nd: int) -> float | None:
    return None if x is None else round(float(x), nd)
