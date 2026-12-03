"""N5 — contact sanity: a diagnostic on every profile, never a gate."""
from __future__ import annotations

from simsure.verify.mujoco import dynamic as D
from simsure.core import gate_docs, profiles as P
from simsure.core import thresholds as T
from simsure.sim.rollouts import battery


# --- registration ---------------------------------------------------------------------
def test_n5_is_a_diagnostic_never_a_gate_and_never_excused():
    """It exists so `mounted` objects are not unmeasured on contact, not to fail
    anything: in no profile, and in no profile's `not_applicable` either."""
    assert "N5" in P.DIAGNOSTIC
    assert not any("N5" in codes for codes in P.PROFILES.values())
    assert gate_docs.GATES["N5"].gating is False
    for name in P.PROFILES:
        assert "N5" not in P.not_applicable(name), name


# --- read off the battery ---------------------------------------------------------------
def test_n5_is_the_batterys_reading_and_a_broken_battery_is_recorded_not_raised():
    rec = {}
    D._n5(rec, lambda key: {"ok": True, "gate": key, "passed": False, "tunnelled": True})
    assert rec["N5_contact"]["tunnelled"] is True and rec["N5_contact"]["passed"] is False

    def boom(key):
        raise RuntimeError("no model")

    rec = {}
    D._n5(rec, boom)
    assert "error" in rec["N5_contact"] and "passed" not in rec["N5_contact"]


def test_a_clean_box_passes_n5_from_one_settle_and_one_ramp(tmp_path):
    from tests.toy_asset import make_toy_asset
    n5 = battery.floor_battery(make_toy_asset(tmp_path / "toy"))["N5"]
    assert n5["source"] == "settle+ramp" and n5["passed"] is True
    assert n5["sank"] is False and n5["tunnelled"] is False and n5["fatal"] is None
    assert n5["floor_pen_mm"] < n5["sink_limit_mm"] >= T.SINK_FAIL_MM == D.N5_SINK_MM
    # size-relative with the absolute values as floors
    assert T.n5_sink_mm(0.03) == T.SINK_FAIL_MM and T.n5_sink_mm(5.0) == 75.0
    assert T.n5_tunnel_m(0.03) == T.TUNNEL_M and T.n5_tunnel_m(5.0) == 0.05
