"""Three dynamic-tier rules, pinned: spinners, the hollow threshold and the friction
sizing."""
from __future__ import annotations

import pytest

from simsure.core import readings as RD
from simsure.refine.convert import mjcf_edit, roles
from simsure.sim import probe_scenes as PS


# --- 1. spinners -------------------------------------------------------------------

#: What `is_spinner` must answer, written out rather than derived from the code.
#: Asserting `is_spinner(rec) == spinner_target(rec["leaf_spinner"], rec["range_role"])`
#: would restate the body of `is_spinner` and could never fail; a table of known answers can.
_SPINNER_TABLE = [
    ({"leaf_spinner": True}, True),
    ({"leaf_spinner": False}, False),
    ({"leaf_spinner": True, "range_role": "hinge_bounded"}, True),
    ({"leaf_spinner": False, "range_role": "spinner_unbounded"}, False),
    ({"range_role": "spinner_unbounded"}, True),
    ({"range_role": "hinge_bounded"}, False),
    ({}, False),                       # is_spinner coerces the tri-state to a bool
    (None, False),
]


def test_the_spinner_rule_is_one_table_answered_the_same_way_at_every_entry_point():
    """The tri-state is the load-bearing part."""
    for rec, expected in _SPINNER_TABLE:
        assert RD.is_spinner(rec) is expected, rec
        r = rec or {}
        # one rule, two entry points. `spinner_target` is tri-state and `is_spinner` a
        # bool, so this half compares `bool(...)`; the `None`s are asserted below.
        assert bool(RD.spinner_target(
            r.get("leaf_spinner"), r.get("range_role"))) is expected, rec

    assert RD.spinner_target(None, None) is None
    assert RD.leaf_is_spinner(None) is None
    assert RD.leaf_is_spinner({}) is None
    # a KNOWN non-spinner is still False, not None
    assert RD.spinner_target(None, "hinge_bounded") is False
    assert RD.spinner_target(False, None) is False

    # the whole record, as `_freebase_rollout` would build it: leaf on the floor for the
    # entire rollout, did not open, range is fine
    for info, expected in (({"range_role": "spinner_unbounded"}, False),  # wheel
                           ({"leaf_spinner": True}, False),
                           ({"range_role": "hinge_bounded"}, True),       # real leaf
                           ({"leaf_spinner": False}, True),
                           ({}, True)):                    # unmeasured -> not suppressed
        a8 = {"leaf_on_floor_frac": 1.0, "opened": False, "degenerate_range": False,
              "floor_blocked": True, "range_too_small": False,
              "leaf_spinner": RD.leaf_is_spinner(info)}
        assert RD.floor_blocked_from_record(a8) is expected, info

    # a record that never asked defers to convert_info; one that DID measure does not.
    # With `leaf_is_spinner` returning a hard `False` this failed.
    rec = {"leaf_on_floor_frac": 1.0, "opened": False, "floor_blocked": True,
           "range_too_small": False, "leaf_spinner": RD.leaf_is_spinner(None)}
    assert rec["leaf_spinner"] is None
    assert RD.floor_blocked_from_record(
        rec, {"range_role": "spinner_unbounded"}) is False
    assert RD.floor_blocked_from_record(
        {**rec, "leaf_spinner": False}, {"range_role": "spinner_unbounded"}) is True

    # ...and a record written before the fix carries no `leaf_spinner` at all
    old = {"leaf_on_floor_frac": 1.0, "opened": False, "floor_blocked": True,
           "range_too_small": False}
    assert RD.floor_blocked_from_record(old) is True
    assert RD.floor_blocked_from_record(
        old, {"range_role": "spinner_unbounded"}) is False


def test_the_stored_record_readers_apply_the_spinner_clause_too():
    a8 = {"leaf_on_floor_frac": 1.0, "opened": False, "floor_blocked": True,
          "range_too_small": False, "verdict_from": "probe_force",
          "open_fraction": 0.0, "peak_open": 0.0}
    assert RD.floor_blocked_verdict(a8) is True                 # nothing known
    assert RD.floor_blocked_verdict(
        a8, {"range_role": "spinner_unbounded"}) is False             # arm record knows
    assert RD.floor_blocked_verdict(a8, {"range_role": "hinge_bounded"}) is True


# --- 3. the hollow threshold follows the pull --------------------------------------

def test_the_hollow_tolerance_scales_with_the_probe_and_stays_under_the_failure_band():
    """Merged pair. The 603 objects the hollow rung cleared at 2.0 mm split at ~1 mm:
    survivors 0.00, casualties 1.10. A tolerance at or above that band re-admits the
    casualties."""
    assert roles.hollow_pen_mm(1.0) == pytest.approx(roles.HOLLOW_PEN_FULL_MM)
    assert roles.hollow_pen_mm(2.0) == pytest.approx(2 * roles.HOLLOW_PEN_FULL_MM)
    assert roles.HOLLOW_PEN_MM == pytest.approx(
        roles.HOLLOW_PEN_FULL_MM * PS.K_TORQUE_DEFAULT)
    assert roles.HOLLOW_PEN_MM < 1.10


# --- 4. friction sized against the probe it fights ------------------------------------

def test_the_friction_rung_cannot_starve_the_probe_it_is_measured_by():
    """A degenerate joint is one gravity never loaded, so friction above the pull there
    manufactures an articulation failure and reports it as a repair."""
    assert mjcf_edit.FRICTIONLOSS_K_FLOOR < PS.K_TORQUE_DEFAULT
    assert mjcf_edit.FRICTIONLOSS_K_FLOOR == pytest.approx(
        mjcf_edit.FRICTIONLOSS_FLOOR_OF_PROBE * PS.K_TORQUE_DEFAULT)
