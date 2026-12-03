"""`run_profile`: score one MJCF asset against a profile (static gates actually run).

It is the one profile function that needs MuJoCo (`verify.mujoco.static`), so it lives in the
MuJoCo verifier and `simsure.core.profiles` stays engine-free.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from simsure.core.profiles import (AXES, DIAGNOSTIC, PROFILES, Axes, not_applicable, read_axes,
                                   resolve_profile, status_for)


def run_profile(asset_dir: str | Path, profile: str | None = None,
                grounding: str | None = None) -> dict[str, Any]:
    """Score one asset against a profile. Static gates are actually run; every other
    attribute is reported with why it was not decided here; every gate the profile
    EXCLUDES is reported as `n/a` in `not_applicable`, never as a pass and never as a
    silent absence."""
    # mujoco: only the MJCF path needs it
    from simsure.verify.mujoco.static.asset import Asset
    from simsure.verify.mujoco.static.run import CHECK_NAMES, run
    a = Asset.load(asset_dir)
    axes = read_axes(a.info, grounding=grounding)
    prof = resolve_profile(profile) if profile else axes.profile
    if profile:
        # an explicit --profile overrides the record; keep the axes consistent with
        # what was actually scored, or the report lies about why a gate was n/a.
        art, grd = AXES[prof]
        axes = Axes(art, grd, axes.declared, axes.assumed, "override")
    attrs = list(PROFILES[prof])

    findings = run(a)
    gates = {attr: status_for(attr, findings, CHECK_NAMES) for attr in attrs}
    na = not_applicable(prof)
    diagnostics = {attr: status_for(attr, findings, CHECK_NAMES)
                   for attr in DIAGNOSTIC if attr not in gates and attr not in na}

    decided = [k for k, v in gates.items() if v["status"] in ("pass", "fail")]
    failed = [k for k, v in gates.items() if v["status"] == "fail"]
    #: a check that crashed is not a pass: the roll-up is False and names it
    errored = [k for k, v in gates.items() if v["status"] == "error"]
    return {
        "asset": a.name,
        **axes.as_record(),
        # how the harness pinned this asset: free vs welded base. Not `grounding`,
        # which names the asset-level pose axis above.
        "base_attachment": (findings["A1b"].detail.get("base_attachment")
                            if findings.get("A1b") else None),
        # honest roll-up: this is the verdict of the gates we RAN, not of the profile
        "static_gates_passed": not failed and not errored,
        "failed_gates": failed,
        "gate_errors": errored,
        "coverage": {
            "gating_attributes": len(attrs),
            "decided_here": len(decided),
            "needs_rollout": sum(1 for v in gates.values() if v["status"] == "needs-rollout"),
            "partial": sum(1 for v in gates.values() if v["status"] == "partial"),
            "unimplemented": sum(1 for v in gates.values() if v["status"] == "unimplemented"),
            # gates the FINDING could not decide (e.g. A1b with two roots), as opposed
            # to gates the PROFILE excused, which are not in the denominator at all.
            "not_decided_na": sum(1 for v in gates.values() if v["status"] == "n/a"),
            "not_applicable": len(na),
        },
        "gates": gates,
        "not_applicable": na,
        "diagnostics": diagnostics,
        "findings": {k: f.as_dict() for k, f in findings.items()},
    }
