"""Gate one standard URDF: front end -> the refinement ladder -> every gate -> a verdict.

    simsure refine-urdf out/model.urdf --out <dir> [--prior-dir <dir>] [--static-only]

Writes `<out>/src/<oid>/` (the source layout, `to_source`), `<out>/work/<arm>/` (the
built asset) and `<out>/<arm>/<oid>.json` (the record + verdict).

The verdict is judged against what the input declares. A URDF that declares a movable
joint must articulate: losing it (or never building it) fails `kept_articulation`, and
`opens` is required. `sim_only_verified` is the weaker reading, "simulates as built".
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from simsure.core import progress
from simsure.core.fileio import atomic_json

def default_arm() -> str:
    """The export's `fixed/main` arm. Imported, not restated: a second copy here would
    drift the moment the export moves its main arm. The point of this run is that a
    user's URDF goes through the same pipeline as the released assets."""
    from simsure.core.arms import RELEASE_ARM
    return RELEASE_ARM


def gate_one(oid: str, arm: str, src_root: Path, work: Path, dynamic_too: bool) -> dict:
    """Static tier (convert + compile + G3/G5/G7/M*), then the rollouts on the built asset."""
    from simsure.refine.multijoint import perjoint_and_a5
    from simsure.sources import base as datasets
    from simsure.verify.mujoco import static_tier as corpus, dynamic
    from simsure.core.readings import a3_class
    from simsure.core.arms import probe_kwargs

    t0 = time.time()
    rec: dict = {"object_id": oid, "arm": arm, "src_root": str(src_root)}
    cfor = datasets.spec("generic_urdf").converter_for
    progress.step(f"{arm}: build the model + static checks")
    static = corpus._record_arm(oid, arm, src_root, work, cfor)
    rec["static"] = static
    if dynamic_too and static.get("outcome", "failed") != "failed" and static.get("name"):
        d = work / static["name"]
        progress.step(f"{arm}: dynamic checks (rollouts, per-joint sweep)")
        try:
            info = json.loads((d / "convert_info.json").read_text())
            articulated = bool(info.get("target_joint"))
            stratum, domain = a3_class(info.get("category"), None, articulated,
                                               name=info.get("object_name"))
            dyn = dynamic.run_asset(d, articulated, stratum=stratum, domain=domain,
                                    probe_kw=probe_kwargs(arm),
                                    profile=dynamic.profile_record(d, info))
            dyn["articulated"] = articulated
            dyn["tax_stratum"], dyn["domain"] = stratum, domain
            dyn["n_articulations"] = info.get("n_articulations")
            # A5 (and, at the release arm, the release model) exactly as the corpus
            # runners do; without the block A5 reads `not_measured` and fails the object.
            # Models are kept next to the build, never under the corpus keep root.
            perjoint_and_a5(dyn, oid, arm, work / "_perjoint", src_root,
                            keep_dst=work / "kept", cfor=cfor)
            rec["dynamic"] = dyn
        except Exception as e:                                       # noqa: BLE001
            rec["dynamic"] = {"error": f"{type(e).__name__}: {e}"}
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


MOVABLE = ("revolute", "prismatic", "continuous")


def declares_joints(urdf: Path) -> bool | None:
    """Does this input URDF declare a movable joint? `None` if it cannot be read."""
    import xml.etree.ElementTree as ET
    try:
        return any(j.get("type") in MOVABLE for j in ET.parse(urdf).getroot().iter("joint"))
    except (OSError, ET.ParseError):
        return None


def verdict(rec: dict, expected: bool | None = None) -> dict:
    """The export's acceptance, `criteria.judge`, plus what the input declares.

    One acceptance function, not a restatement of the criteria: a gate the profile
    excuses (G1/G6 `n/a` on a mounted or unposed object) must not block verification.
    The per-gate keys are `True`/`False`/`None` (pass / fail / excused or unmeasured) for display;
    `verified` is the judge's, `None` only when the sole reason is `not_measured`.
    """
    from simsure.core import criteria

    s, d = rec.get("static") or {}, rec.get("dynamic") or {}
    gates = s.get("gates") or {}
    art = bool(d.get("articulated"))
    # The released model: a multi-joint object at the release arm is judged on its
    # release model, anything else by `judge` unchanged (`criteria.judge_object`).
    j = criteria.judge_object(s, d, articulated=art)
    st = criteria.dynamic_status(d) or {}
    flag = {"pass": True, "fail": False}.get
    v = {
        "loads": criteria.loaded(s.get("outcome")),
        "G3": _pf(gates.get("G3")), "G7": _pf(gates.get("G7")),
        "G1": flag(st.get("settles")), "G6": flag(st.get("stable")),
        "A3": flag(st.get("holds_shut")) if art else None,
        "opens": flag(st.get("articulates")) if art else None,
        "articulated": d.get("articulated"),
        "n_parts": len(s.get("masses_kg") or []) or None,
        "total_mass_kg": s.get("total_mass_kg"),
        "criteria": j.as_record(),
    }
    required = ["loads", "G3", "G7", "G1", "G6"] + (["A3", "opens"] if art else [])
    # "simulates as whatever was built"; not the release criterion for an articulated GT
    v["sim_only_verified"] = None if j.failed_all == ["not_measured"] else j.accepted
    v["verified"] = v["sim_only_verified"]
    # `expected` = the ground truth declares a joint. Losing every joint is then a
    # failure of its own, and `opens` is required whether or not anything got built.
    v["expected_articulated"] = expected
    if expected:
        v["kept_articulation"] = art
        required.append("kept_articulation")
        if not art:
            v["opens"] = False                    # nothing was built that could open
            required.append("opens")
            v["verified"] = False
    # a judge failure with no per-gate False (e.g. G3 never written) names its reason
    v["failed"] = ([k for k in required if v[k] is False]
                   or ([] if v["verified"] is not False else list(j.failed_all)))
    return v

def _pf(status):
    if status is None:
        return None
    return True if status == "pass" else (False if status == "fail" else None)


def gate_urdf(urdf: str | Path, oid: str, out: str | Path, *, sidecar=None,
              arm: str | None = None, dynamic_too: bool = True,
              copy_files=None) -> dict:
    """Front end + gate one object. Returns the record, verdict included."""
    from simsure.sources.generic_urdf.to_source import to_source
    from simsure.sources.generic_urdf import names
    from simsure.sources.generic_urdf.urdf_tree import UnsupportedURDF

    out = Path(out)
    arm = arm or default_arm()
    rec_path = out / arm / f"{oid}.json"
    expected = declares_joints(Path(urdf))
    try:
        layout = to_source(urdf, out / "src", oid, sidecar, copy_files)
    except UnsupportedURDF as e:
        rec = {"object_id": oid, "arm": arm, "static": {"outcome": "failed",
               "error": f"UnsupportedURDF: {e}"}, "dynamic": {}}
        layout = None
    else:
        work = out / "work" / arm / oid
        work.mkdir(parents=True, exist_ok=True)
        rec = gate_one(oid, arm, out / "src", work, dynamic_too)
        md = work / str((rec.get("static") or {}).get("name"))
        if (md / "model.xml").is_file():
            # the user's link and joint names -> the model's (also `<model>/name_map.json`)
            rec["name_map"] = names.write(md, layout)
    rec["source_urdf"] = str(urdf)
    rec["layout"] = layout
    rec["verdict"] = verdict(rec, expected)
    atomic_json(rec_path, rec)
    return rec
