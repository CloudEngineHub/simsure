"""The dynamic tier's per-object budget: a slow object must become DATA, not a hole."""
from __future__ import annotations

from simsure.runner import dynamic_run as DR
from simsure.verify.mujoco import dynamic as D

LADDER = tuple(f"S{i}" for i in range(16))


def test_the_budget_binds_but_clears_the_measured_worst_case(monkeypatch):
    """A 16-arm budget must bind (under one convert budget, <= 2 h) yet clear the
    measured worst case; a one-arm run gets the floor, not a sixteenth."""
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_CONVERT_S", "10800")
    b = DR.object_budget_s(LADDER)
    assert 2265 < b < 10800 and b <= 2 * 3600, b
    assert DR.object_budget_s(("rho_shell",)) == DR.DYN_BUDGET_FLOOR_S
    assert DR.object_budget_s(("rho_shell",)) > 226      # the measured one-arm max


def test_the_env_override_wins_outright(monkeypatch):
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_DYN_S", "42")
    assert DR.object_budget_s(LADDER) == 42


def test_a_blown_budget_records_every_arm_as_failed(monkeypatch):
    """The row must carry a reason AND an entry per arm."""
    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_DYN_S", "1")

    def _slow(*a, **k):
        import time
        time.sleep(30)

    monkeypatch.setattr(DR, "run_one", _slow)
    rec = DR._worker(("oid1", "furniture_like", "/tmp/pxv_budget_test", LADDER, True))

    assert rec["object_id"] == "oid1"
    assert rec["stratum"] == "furniture_like", "the stratum must survive, or the record cannot be restratified"
    assert rec.get("budget_exceeded") is True
    assert "timeout" in rec["error"]
    assert set(rec["arms"]) == set(LADDER), "every arm needs an entry, not just the one that blew"
    assert all("TimeoutError" in v["error"] for v in rec["arms"].values())


def test_the_alarm_is_disarmed_afterwards(monkeypatch):
    """A leaked alarm would fire inside the NEXT object and blame it for this one."""
    import signal

    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_DYN_S", "600")
    monkeypatch.setattr(DR, "run_one", lambda *a, **k: {"object_id": "ok"})
    DR._worker(("oid1", "rigid", "/tmp/pxv_budget_test", LADDER, False))
    # `alarm(0)` returns the seconds left on any previously scheduled alarm; 0 means none.
    assert signal.alarm(0) == 0


def test_the_budget_is_not_swallowed_by_a_gate(monkeypatch):
    """`parallel.Budget` is not an Exception: `_gate`'s `except Exception` would record it as a
    gate error and the object would keep running past its budget on a one-shot alarm."""
    import time

    monkeypatch.setenv("SIMSURE_RUN_BUDGETS_DYN_S", "1")
    ran = []

    def _slow_object(*a, **k):
        rec = {}

        def slow():
            t = time.time()
            while time.time() - t < 3.0:
                pass
            return {"ok": True}
        D._gate(rec, "G1_floor_settle", slow)
        ran.append("after the first gate")      # must never be reached
        D._gate(rec, "G6_stability", slow)
        return {"object_id": "oid1", "arms": {}}

    monkeypatch.setattr(DR, "run_one", _slow_object)
    t0 = time.time()
    rec = DR._worker(("oid1", "rigid", "/tmp/pxv_budget_test", LADDER, False))
    assert rec.get("budget_exceeded") is True, rec
    assert not ran, "the budget was swallowed by _gate"
    assert time.time() - t0 < 2.9


def test_the_budget_is_not_an_exception():
    """Both tiers share `parallel.Budget`: if it were an Exception, any `except Exception`
    between the alarm and `_worker` would eat it."""
    from simsure.runner import parallel
    assert issubclass(parallel.Budget, BaseException)
    assert not issubclass(parallel.Budget, Exception)
