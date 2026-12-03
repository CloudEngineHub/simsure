"""One crashing static check costs that check, never the asset's other verdicts, and
never reads as a pass."""
from simsure.core import profiles
from simsure.verify.mujoco.static import run as static_run


def test_a_crashing_check_is_an_error_not_a_pass_and_the_rest_still_run(monkeypatch, tmp_path):
    from tests.test_colliders import _asset
    a = _asset(tmp_path, overlap=0.0)

    def boom(_):
        raise RuntimeError("synthetic")
    monkeypatch.setitem(static_run.CHECKS, "G4", boom)
    fs = static_run.run(a)
    assert "error" in fs["G4"].detail and not fs["G4"].passed
    assert "G3" in fs and "error" not in (fs["G3"].detail or {})
    assert profiles.status_for("G4", fs)["status"] == "error"
