"""Shared fixtures: static, dynamic and release record stubs."""
from __future__ import annotations

#: every static gating check of the articulated profiles, passing
STATIC_OK = {c: "pass" for c in ("G2", "G3", "G4", "G7", "M1", "M2", "M5", "A1", "A7", "S1")}


def _static(loads=True, g3="pass", g7="pass"):
    return {"outcome": "loaded" if loads else "failed",
            "gates": {**STATIC_OK, "G3": g3, "G7": g7}}


def _dyn(rests=True, stable=True, opens=True, self_opens=False):
    return {"G1_floor_settle": {"rests": rests},
            "G6_stability": {"passed": stable},
            "I2_slip": {"passed": True},
            "A3_auto_actuation": {"auto_opens": self_opens, "stratum": None,
                                  "domain": None},
            "A6b_joint_dof": {"not_run": "A8b opened it"},
            "A8b_free_dof": {"articulates_free_dof": opens},
            "A5_isolation": {"passed": True}}


def _release(rigid=False, opens=True, **dyn):
    d = {k: v for k, v in _dyn(**dyn).items() if k not in ("A6b_joint_dof",
                                                           "A8b_free_dof")}
    d.update({"A6b_joint_dof": {"not_run": "x"}, "A8b_free_dof": {"not_run": "x"}})
    if not rigid:
        d["opens_perjoint"] = {"passed": opens, "movable": ["j_target"]}
    else:
        d["A5_isolation"] = {"n/a": "not articulated"}
    return {"movable": [] if rigid else ["j_target"], "rigid": rigid,
            "tags": ["joints_failed"] if rigid else [], "static": _static(),
            "dynamic": d}
