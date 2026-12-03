"""A6 and A6b: robot-free articulation with the carcass welded (or held by its mount).

**A6** :func:`probe` pulls at the handle (collider, lever, load path: what a robot would
grab). **A6b** :func:`probe_dof` applies a torque at the joint DOF and sweeps ``k`` for
the smallest one that opens (the mechanism alone; an upper bound on A6).

Both are one :func:`welded_rollout`: load, settle 0.5 s with the joints pinned at the
authored q (released before the drive), set up the pull
(:func:`simsure.sim.probe_scenes.setup_pull`, :func:`~simsure.sim.probe_scenes.pull_force`),
then :func:`simsure.sim.rollouts.protocol.open_and_return`. The scenes and force law live in
:mod:`simsure.sim.probe_scenes`, the drive in :mod:`simsure.sim.rollouts`.

**The force is gravity-relative, not a newton value**
(:func:`~simsure.sim.probe_scenes.torque_force`): what holds the leaf (frictionloss +
|gravity torque|) plus ``max(k * tau_ref, margin * need)`` to move it, ``tau_ref =
max(|qfrc_bias| at rest, m_leaf * g * r_cg)``, applied at the handle as ``F = tau /
L_arm``. A6b applies ``k * tau_ref`` at the DOF and climbs ``k``. ``legacy_flat``
/ ``legacy_light`` are kept for comparison only.
"""
from __future__ import annotations
from pathlib import Path

from simsure.core.thresholds import A6B_NA, A6B_OPENS
from simsure.sim import probe_scenes as PS
from simsure.sim.probe_scenes import (
    DEFAULT_FORCE_LAW,
    DT_SETTLE,
    FORCE_LAW_TORQUE,
    GRAVITY,
    K_TORQUE_DEFAULT,
    _load,
    _resolve,
    resolve_force_law,
    torque_reference,
)
from simsure.sim.rollouts.primitives import settle_pinned
from simsure.sim.rollouts.protocol import (
    K_SWEEP,
    drive_fields as _drive_fields,
    k_sweep,
    open_and_return,
    sweep_fields,
)


def welded_rollout(asset_dir, model_xml="model.xml", *, force=None, joint=None, hbody=None,
                   at_dof=False, law=DEFAULT_FORCE_LAW, force_k=K_TORQUE_DEFAULT,
                   low_pull=False, try_both_directions=False, video=False,
                   tau_ref=None, watch=None) -> dict:
    """One welded drive (A6 at the handle, A6b at the DOF). Returns ``info``, ``R``, the
    :func:`~simsure.sim.probe_scenes.pull_force` dict ``pf``, the settle's ``settle_fatal``,
    the :func:`~simsure.sim.rollouts.protocol.open_and_return` result ``res`` (None when ``pf`` is
    n/a) and the video ``frames``. ``joint``/``hbody`` drive a non-target joint.
    ``watch`` (a :class:`~simsure.sim.rollouts.primitives.JointWatch`, A5): the other hinges/slides
    stay FREE during the drive and it records their excursion from the settled pose."""
    info, model, data = _load(Path(asset_dir), model_xml)
    R = _resolve(model, info, jname=joint, hbody_name=hbody)
    frames, renderer = [], None
    if video:
        # baked cameras when convert_info carries front_azimuth, else the leaf's front
        from simsure.render.multiview import ThreeView  # [render] extra
        renderer = ThreeView(model, data, target_body=info.get("target_body"), info=info)

    def on_step(i, d):
        if renderer is not None and i % 8 == 0:
            frames.append(renderer.frame(d))

    try:
        # joints pinned at the authored q, then released: one start pose per asset
        settle_fatal = settle_pinned(model, data, seconds=DT_SETTLE, dropped=False,
                                              on_step=on_step).fatal
        q_rest = float(data.qpos[R["qadr"]])
        PS.setup_pull(model, data, R, at_dof=at_dof, low_pull=low_pull)
        pf = PS.pull_force(model, data, R, force=force, law=law, force_k=force_k,
                           at_dof=at_dof, tau_ref=tau_ref)
        res = None
        step, rewind = on_step, frames.clear
        if watch is not None:
            watch.bind(model, data, R["jname"])

            def step(i, d):
                on_step(i, d)
                watch(i, d)

            def rewind():
                frames.clear()
                watch.reset()
        if pf["na_reason"] is None:
            res = open_and_return(model, data, R, pf["force"], q_rest, on_step=step,
                                  on_rewind=rewind,
                                  try_both_directions=try_both_directions,
                                  lock_others=watch is None)
    finally:
        if renderer is not None:
            renderer.close()
    return {"info": info, "R": R, "pf": pf, "settle_fatal": settle_fatal, "res": res,
            "frames": frames}


def probe(asset_dir, force=None, video=False, model_xml="model.xml",
          joint: str | None = None, hbody: str | None = None, write: bool = True,
          try_both_directions: bool = False, light_leaf_scaling: bool | None = None,
          low_pull: bool = False, force_law: str | None = None,
          force_k: float = K_TORQUE_DEFAULT):
    """**A6**. ``force=None`` derives the pull from the leaf's own load under ``force_law``
    (default ``torque``; ``light_leaf_scaling=True`` = ``legacy_light``); a number probes
    at those newtons. ``write=False`` skips ``force_probe.json``. ``try_both_directions``
    runs the ``opens_flipped`` diagnostic (never the verdict); ``low_pull`` pulls at the
    bottom of the leaf's equal-arm band."""
    asset_dir = Path(asset_dir)
    law = resolve_force_law(force_law, light_leaf_scaling)
    w = welded_rollout(asset_dir, model_xml, force=force, joint=joint, hbody=hbody,
                       law=law, force_k=force_k, low_pull=low_pull,
                       try_both_directions=try_both_directions, video=video)
    R, pf, res = w["R"], w["pf"], w["res"]
    head = {"asset": asset_dir.name, **PS.pull_fields(w["info"], R),
            "force_law": law, "force_k": round(float(force_k), 4)}
    if res is None:
        # unmeasurable, not weak: no newton floor is substituted (a floor would turn the
        # mass-scaled law into a constant). Out of the denominator, not a failure.
        ti = pf["torque"]
        head.pop("pull_height_m")
        verdict = {**head, "pull_arm_m": round(float(ti["pull_arm_m"]), 4),
                   "force_law_status": "n/a", "na_reason": pf["na_reason"],
                   "force_N": None, "force_source": "n/a_unmeasurable",
                   "leaf_mass_kg": round(float(ti["leaf_mass_kg"]), 3),
                   **PS.torque_fields(ti, applied=False),
                   "open_fraction": None, "opened": None, "returned": None,
                   "simulatable": None, "gates": {}, "articulates": None}
    else:
        f, m = pf["force"], pf["m_leaf"]
        verdict = {
            **head, "force_N": round(float(f), 2), "force_source": pf["source"],
            # six decimals: at three, "0.0" cannot tell "under half a gram" from zero
            "leaf_mass_kg": round(float(m), 6),
            "force_per_weight": round(float(f / max(m * GRAVITY, 1e-9)), 3),
            "force_k": head["force_k"] if law == FORCE_LAW_TORQUE else None,
            "force_law_status": "ok", **PS.torque_fields(pf["torque"]),
            **_drive_fields(res), "settle_fatal": w["settle_fatal"],
            "articulates": bool(res["opened"] and res["simulatable"])}
        if video and w["frames"]:
            try:
                import imageio
                out = asset_dir / "force_probe.mp4"
                imageio.mimsave(str(out), w["frames"], fps=30, macro_block_size=1)
                verdict["video"] = str(out)
            except Exception as e:                                    # noqa: BLE001
                verdict["video_error"] = str(e)
    if write:
        PS.write_json(asset_dir, "force_probe.json", verdict)
    return verdict


# --- A6b: actuation at the joint DOF -----------------------------------------
def probe_dof(asset_dir, model_xml: str = "model.xml", *, joint: str | None = None,
              hbody: str | None = None, ks=K_SWEEP, write: bool = True,
              try_both_directions: bool = False) -> dict:
    """**A6b**: torque at the joint DOF, carcass welded; the smallest ``k`` (times the
    leaf's gravitational load, :func:`~simsure.sim.probe_scenes.torque_reference`) that opens
    cleanly. Scale-free, and blind to a swallowed handle or a lever-less pull point.

    Each rung is a fresh welded scene, so every k starts from the same settled pose.
    Verdicts: :data:`simsure.core.thresholds.A6B_OPENS` and the names after it.
    ``try_both_directions`` runs ``opens_flipped`` on the last rung of a stuck sweep; it
    never opens."""
    asset_dir = Path(asset_dir)
    info, model, data = _load(asset_dir, model_xml)
    R = _resolve(model, info, jname=joint, hbody_name=hbody)
    # the gravity term of tau_ref is the torque the joint carries at the start pose
    settle_pinned(model, data, seconds=DT_SETTLE, dropped=False)
    ref = torque_reference(model, data, R)
    verdict: dict = {
        "asset": asset_dir.name, "gate": "A6b",
        "joint": R["jname"], "joint_type": R["jtype"], "range": [R["lo"], R["hi"]],
        "leaf_mass_kg": round(ref["leaf_mass_kg"], 3),
        **PS.torque_fields(ref, applied=False),
        "k_max": float(max(ks)), "k_sweep": [float(x) for x in ks],
    }
    if ref["tau_ref"] <= 0.0:
        verdict.update(
            verdict=A6B_NA, k_open=None, k_diverged=None, margin_k=None,
            opened=None, articulates_dof=None, trials=[],
            na_reason=("leaf_mass_unmeasurable" if ref["leaf_mass_kg"] <= 0.0
                       else "zero_reference_torque"))
    else:
        def trial(k, last):
            w = welded_rollout(asset_dir, model_xml, joint=joint, hbody=hbody, at_dof=True,
                               force_k=k, tau_ref=ref["tau_ref"],
                               try_both_directions=try_both_directions and last)
            return {"k": round(float(k), 4), "torque_Nm": round(w["pf"]["force"], 4),
                    **_drive_fields(w["res"])}
        sw = k_sweep(trial, ks)
        verdict.update(sweep_fields(sw), articulates_dof=sw["verdict"] == A6B_OPENS)
    if write:
        PS.write_json(asset_dir, "a6b_dof_probe.json", verdict)
    return verdict
