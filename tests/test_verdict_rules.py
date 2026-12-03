"""Verdict rules: S1 (inward opening) gates articulated profiles, and the prim_release
fallback replaces only a failed main verdict."""
from research_fixtures import _dyn, _static

from simsure.core import criteria
from simsure.core.verdict import release_of


# --- S1 ----------------------------------------------------------------------------
def _s1(value):
    s = _static()
    if value is None:
        del s["gates"]["S1"]
    else:
        s["gates"]["S1"] = value
    return s


def test_an_inward_opening_is_not_verified():
    v = criteria.judge(_s1("fail"), _dyn(), articulated=True)
    assert not v.accepted and "opens_inward" in v.failed_all


def test_a_record_without_s1_is_not_measured():
    a = criteria.judge(_s1(None), _dyn(), articulated=True)
    b = criteria.judge(_s1("pass"), _dyn(), articulated=True)
    assert b.accepted and not a.accepted and a.unmeasured == ["S1"]


def test_a_rigid_object_is_never_asked():
    v = criteria.judge(_s1("fail"), _dyn(), articulated=False)
    assert "opens_inward" not in v.failed_all


# --- release fallback ------------------------------------------------------------------
OK = {"verdict": {"accepted": True, "tier": "verified", "failure": None}}
BAD = {"verdict": {"accepted": False, "tier": "partial", "failure": "will_not_open"}}


def test_fallback_used_only_when_main_fails_and_it_passes():
    r = release_of({"release_v6": BAD, "prim_release": OK}, "release_v6", "prim_release")
    assert r["arm"] == "prim_release" and r["accepted"]
    assert r["fallback_from"] == "release_v6" and r["main_failure"] == "will_not_open"


def test_main_pass_is_never_replaced():
    r = release_of({"release_v6": OK, "prim_release": BAD}, "release_v6", "prim_release")
    assert r["arm"] == "release_v6" and r["accepted"] and "fallback_from" not in r


def test_both_fail_keeps_the_main_failure():
    r = release_of({"release_v6": BAD, "prim_release": BAD}, "release_v6", "prim_release")
    assert r["arm"] == "release_v6" and r["failure"] == "will_not_open"


def test_no_fallback_and_no_record():
    assert release_of({}, "release_v6")["failure"] == "no_record"
    assert release_of({"release_v6": BAD}, "release_v6", None)["arm"] == "release_v6"
