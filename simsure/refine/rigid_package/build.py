"""The Objaverse-rigid build: one rigid package -> the release arm -> both tiers -> verdict.

The run root and the keep root are arguments.

Input layout, under ``work_root``:

    work/<uid>/pkg_rigid/        the rigid package (`model.urdf` + `meshes/`, emit_package)
    work/<uid>/route.json        `up_raw`
    work/<uid>/screen.json       optional: `category`
    work/<uid>/object_prior.json the VLM prior (`convert_authored(prior_dir=...)`)
    intake/routes.json           `routed[<uid>]`: title (`name`) and synsets

Objaverse articulated objects do not come through here: they are staged by
`sources.objaverse.art` and built by the PhysXVerse converter.
"""
from __future__ import annotations

import json
import shutil
import traceback
from pathlib import Path
from simsure.core.fileio import atomic_json

#: The kept tiers: a model judged one of these is copied to the
#: keep dir.
KEPT_TIERS = ("verified", "partial")


def read(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def meta_of(uid: str, work_root: Path, intake: dict | None = None) -> dict:
    """What the prompts are told about an object: its title and its synsets.

    Without them the model knows nothing about what it is looking at (a toy gun can
    come back as a door). The title and synset are hints, not labels: the prompts say so, and `kind`/`category` are still judged on
    the render.
    """
    if intake is None:
        intake = read(Path(work_root) / "intake" / "routes.json", {}).get("routed", {}).get(uid, {})
    syn = [s.get("name") for s in (intake.get("synsets") or []) if s.get("name")]
    return {"uid": uid, "title": intake.get("name") or "",
            "synsets": sorted(set(syn))[:4],
            "animated": bool(intake.get("animationCount"))}


def product_arm(override: str | None = None) -> str:
    """The arm g4 gates: the override, else the export's release arm."""
    if override:
        return override
    from simsure.core.arms import RELEASE_ARM
    return RELEASE_ARM


def release_verdict(result: dict, rigid: bool) -> dict:
    """The export's verdict (`criteria.judge`) on one g4 `result`."""
    from simsure.core import criteria
    art = not rigid
    s = dict(result.get("static") or {}, outcome="loaded" if result.get("ok") else "failed",
             articulated=art)
    d = dict(result.get("gates") or {}, articulated=art)
    return criteria.judge(s, d, articulated=art).as_record()


def convert_and_gate(uid: str, pkg: Path, arm: str, *, rigid: bool, up_raw,
                     stratum, domain, adir: Path, prior_dir: Path,
                     joint: str | None = None) -> dict:
    """One arm: convert_authored -> dynamic battery -> static profile.

    ``joint``: the URDF joint to gate; the others weld into the body (the multi-joint
    rule: gate each joint on the released geometry with the rest locked). ``adir``: the
    output dir; ``prior_dir``: the object's work dir."""
    from simsure.refine.rigid_package.convert import convert_authored
    from simsure.verify.mujoco import dynamic, release_model
    from simsure.core.arms import probe_kwargs
    from simsure.core.profiles import error_text
    from simsure.verify.mujoco.profile_run import run_profile

    try:
        info = convert_authored(pkg, adir, arm=arm, name=f"ovj2_{uid[:12]}",
                                up_axis=up_raw, prior_dir=prior_dir, rigid=rigid,
                                joint_override=joint)
        # the arm's probe-side repair (joint_direction) acts through these kwargs;
        # without them the record says the repair is on while the probes run as on
        # the bare arm
        pk = probe_kwargs(arm)
        # An authored joint's direction comes from geometry, never the probe. The sweep
        # made +q the free side and verify_joint rejects `inward`; letting the probe also
        # try -q (the joint_direction repair) lets it push leaves through their own body
        # and score "opens". The repair stays on for sourced joints, whose sign is a
        # guess.
        if not rigid:
            pk["try_both_directions"] = False
        gates = dynamic.run_asset(adir, bool(info.get("target_joint")),
                                  stratum=stratum, domain=domain, probe_kw=pk)
        # A5 gates acceptance (absent = not_measured = fail). This model has one leaf
        # (convert_authored), so n/a single joint
        gates["A5_isolation"] = release_model.a5_for_model(adir, bool(info.get("target_joint")))
        # the static tier too, so the st_* columns are filled. Same record shape the
        # PhysXVerse build keeps.
        sp = run_profile(adir)
        static = {"profile": sp.get("profile"),
                  "static_gates_passed": sp.get("static_gates_passed"),
                  "failed_gates": sp.get("failed_gates"),
                  "gates": {k: v["status"] for k, v in (sp.get("gates") or {}).items()},
                  "diagnostics": {k: v["status"] for k, v in
                                  (sp.get("diagnostics") or {}).items()},
                  "coverage": sp.get("coverage")}
        if errs := error_text(sp.get("gates") or {}):
            static["error_text"] = errs
        return {"ok": True, "dir": str(adir), "profile": gates.get("profile"),
                "gates": gates, "static": static, "repairs": info.get("repairs"),
                "ladder_order": info.get("ladder_order"),
                "repairs_na": info.get("repairs_na")}
    except Exception as e:                                            # noqa: BLE001
        return {"ok": False, "err": f"{type(e).__name__}: {e}",
                "tb": traceback.format_exc()[-800:]}


def g4_rigid(uid: str, work_root: Path, converted_root: Path, *, arm: str | None = None,
             keep_dir: Path | None = None, record_path: Path | None = None,
             prior_dir: Path | None = None) -> dict:
    """The release arm for one rigid object.

    ``converted_root``: the model goes to `<converted_root>/<arm>/<uid>/`. ``keep_dir``:
    copy a verified/partial model there (None = keep nothing). ``record_path``: where the
    result is written (None = not written). ``prior_dir``: the dir holding
    `object_prior.json` (default the object's work dir)."""
    from simsure.core.readings import a3_class

    wd = Path(work_root) / "work" / uid
    rt = read(wd / "route.json", {})
    pkg = wd / "pkg_rigid"
    if not (pkg / "model.urdf").exists():
        res = {"ok": False, "why": f"no package at {pkg.name}"}
        if record_path is not None:
            atomic_json(record_path, res)
        return res
    scr = read(wd / "screen.json", {})
    m = meta_of(uid, work_root)
    cat = (sorted(m["synsets"])[0] if m["synsets"] else None) or scr.get("category")
    stratum, domain = a3_class(category=cat, articulated=False, name=m["title"])
    arm = product_arm(arm)
    res = {"uid": uid, "rigid": True, "arm": arm,
           "result": convert_and_gate(uid, pkg, arm, rigid=True,
                                      up_raw=rt.get("up_raw"),
                                      stratum=stratum, domain=domain,
                                      adir=Path(converted_root) / arm / uid,
                                      prior_dir=Path(prior_dir) if prior_dir else wd,
                                      joint=None)}
    return _g4_finish(res, True, keep_dir, record_path)


def _g4_finish(res: dict, rigid: bool, keep_dir: Path | None,
               record_path: Path | None) -> dict:
    res["ok"] = res["result"].get("ok", False)
    kd = keep_dir
    if kd is not None:
        # copy only a verified/partial release-arm model to the keep root; the
        # run's converted/ is deleted with the work dirs. A re-gate that no longer
        # passes must not leave an older kept copy behind.
        from simsure.verify.mujoco.static_tier import keep_model
        v = release_verdict(res["result"], rigid)
        res["release"] = v
        src = res.get("ship_dir") or res["result"].get("dir")
        if res["ok"] and v["tier"] in KEPT_TIERS and src:
            kd.parent.mkdir(parents=True, exist_ok=True)
            res["kept"] = keep_model(Path(src), kd)
        else:
            shutil.rmtree(kd, ignore_errors=True)
    if record_path is not None:
        atomic_json(record_path, res)
    return res
