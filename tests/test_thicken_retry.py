"""`thicken`'s coarse CoACD retry: it fires only where G7 would still see a wafer hull, and
its result is kept only when it removes the wafer. CoACD is stubbed."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from simsure.refine import meshprep
from simsure.core import arms as AR
from simsure.refine.convert import build as CB, hulls as H, roles, hulls as CH
from simsure.refine.convert.build import BuildLog


#: The coarse retry is `thicken`'s second trigger.
RETRY_ON = AR.Repairs(coacd=True, thicken=True)
RETRY_OFF = AR.Repairs(coacd=True)


def _box(x, y, z, rot=None):
    b = trimesh.creation.box(extents=(x, y, z))
    if rot is not None:
        b.apply_transform(trimesh.transformations.rotation_matrix(rot, [1, 0, 0]))
    return b


def _waf(x=0.02, y=0.02, z=5e-5):
    """A wafer that SURVIVES S6 -- tilted, so `_degenerate`'s axis-aligned test misses it."""
    return _box(x, y, z, rot=np.pi / 6)


def _conv(**kw):
    """A Converter with only the fields `_coacd_retry` touches."""
    c = object.__new__(CB.Converter)
    c.log = BuildLog()
    c.repairs = kw.pop("repairs", RETRY_ON)
    c._obj_diag = kw.pop("diag", 1.0)
    c.notes = []
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _counting(monkeypatch):
    calls = []

    def stub(mesh, **kw):
        calls.append(kw)
        return [_box(0.1, 0.1, 0.1)]

    monkeypatch.setattr(meshprep, "coacd_parts", stub)
    return calls


def _fill(conv, hulls, part, survivors: bool):
    hs = conv._survivors(hulls)[0] if survivors else hulls
    return (sum(float(abs(h.convex_hull.volume)) for h in hs)
            / float(abs(part.convex_hull.volume)))


def test_thicken_is_the_release_step_after_coacd():
    """`thicken` follows `coacd` in the release pipeline."""
    assert AR.RELEASE_STEPS[:2] == (("coacd",), ("thicken",))
    assert AR.arm_repairs(f"{AR.RELEASE_ARM}-thicken").thicken is False


# --- the wafer rule is G7's, not a copy of it, and it reads the OBJECT's scale ------

def test_the_wafer_rule_is_g7s_and_s6_is_blind_to_a_rotated_slab():
    tilted = _box(0.02, 0.02, 5e-5, rot=np.pi / 6)
    assert float(tilted.extents.min()) > roles.MIN_THICKNESS, \
        "the fixture is not actually tilted; it would be caught by S6 and prove nothing"
    assert H._degenerate(tilted) is None, "S6 can see this one — the gap has closed"
    assert H._wafer_hulls([tilted], 1.0) == 1

    # 0.4 mm: a wafer on a 1 m cabinet, a legitimate collider on a 3 cm knob
    h = _box(0.01, 0.01, 4.0e-4)
    assert H._wafer_hulls([h], 1.0) == 1        # 0.4 mm < 0.2 % of 1 m
    assert H._wafer_hulls([h], 0.03) == 0       # and > 0.2 % of 3 cm
    for diag in (0.01, 1.0, 10.0):              # boundaries and one interior
        assert H._wafer_hulls([_box(0.02, 0.02, 0.02, rot=np.pi / 6)], diag) == 0

    # ...and the scale is the OBJECT's, spanning every part, not the current part's
    c = object.__new__(CB.Converter)
    c.log = BuildLog()
    c.R = np.eye(3)
    c.s = 1.0
    c._obj_diag = None
    # small part OFFSET and big one FIRST: concentric or big-last would hide a bug
    big = _box(1.0, 0.5, 1.5)
    small = _box(0.03, 0.03, 0.03)
    small.apply_translation([5.0, 0.0, 0.0])
    c.groups = {
        "g": type("G", (), {"links": [type("L", (), {"mesh_part": 0})(),
                                      type("L", (), {"mesh_part": 1})()]})(),
    }
    c._cache = {0: big, 1: small}

    want = float(np.linalg.norm([5.0 + 0.015 + 0.5, 0.5, 1.5]))
    assert c.object_diag_m == pytest.approx(want, rel=1e-6)
    assert c.object_diag_m > float(np.linalg.norm(big.extents)), \
        "the diagonal is the union over parts, not the biggest single part"

    c._cache = {}          # cached: a second computation would now return 0.0
    c.groups = {}
    assert c.object_diag_m == pytest.approx(want, rel=1e-6)

    empty = object.__new__(CB.Converter)
    empty.log = BuildLog()
    empty.R, empty.s, empty._obj_diag, empty._cache, empty.groups = \
        np.eye(3), 1.0, None, {}, {}
    assert empty.object_diag_m == 0.0, "no loadable part must read 0.0, not infinity"


# --- the trigger ------------------------------------------------------------------

def test_the_trigger_fires_only_on_a_wafer_g7_will_actually_see(monkeypatch):
    calls = _counting(monkeypatch)
    part = _box(0.05, 0.05, 0.05)

    # no wafer -> no CoACD
    c = _conv()
    hulls = [_box(0.02, 0.02, 0.02), _box(0.03, 0.03, 0.03)]
    assert c._coacd_retry(hulls, part, 3, False) is hulls
    assert calls == [], "CoACD ran on a part with no wafer"
    assert c.log.coacd_retried == []

    # off the rung -> no CoACD, even with a wafer
    c = _conv(repairs=RETRY_OFF)
    hulls = [_waf()]
    assert c._coacd_retry(hulls, part, 3, False) is hulls
    assert calls == [], "CoACD ran with coacd_retry off"
    assert c.log.coacd_retried == []

    # a wafer S6 will thicken -> no CoACD
    c = _conv()
    flat = _box(0.02, 0.02, 5e-5)                      # NOT rotated: S6 can see it
    assert H._degenerate(flat) is not None, "the fixture must be visible to S6"
    assert H._wafer_hulls([flat], 1.0) == 1, "and a wafer before the filter"
    assert H._wafer_hulls(c._survivors([flat])[0], 1.0) == 0, "and fat after it"
    assert c._coacd_retry([flat], part, 2, False) == [flat]
    assert calls == [], "the retry ran on a hull S6 was about to thicken"
    assert c.log.coacd_retried == []

    # a wafer S6 cannot see -> it fires
    c = _conv()
    c._coacd_retry([_waf()], part, 2, False)
    assert len(calls) == 1, "the retry did not run on a wafer that reaches the model"

    # ...at the coarse profile, not the shipped one
    (kw,) = calls
    assert kw["threshold"] == roles.COACD_THRESHOLD_COARSE > roles.COACD_THRESHOLD
    assert kw["max_hulls"] == roles.COACD_MAX_HULLS_COARSE < roles.COACD_MAX_HULLS
    # 50 is CoACD's own default, the value a coarse profile has to beat
    assert kw["preprocess_resolution"] < 50, \
        "the retry is voxelising at least as finely as the default; it is not coarse"
    assert kw["seed"] == 0, "an unseeded retry is not reproducible"

    # the relative branch fires inside the rung, not only in the helper
    calls.clear()
    thin = _box(0.02, 0.02, 4.0e-4, rot=np.pi / 6)      # 0.4 mm: above the hard floor
    assert H._wafer_hulls([thin], 0.0) == 0, "the fixture must need the relative branch"
    _conv(diag=1.0)._coacd_retry([thin], part, 1, False)
    assert calls, "a 0.4 mm hull on a 1 m object is a wafer and must trigger the retry"
    calls.clear()
    _conv(diag=0.03)._coacd_retry([thin], part, 1, False)
    assert calls == [], "0.4 mm on a 3 cm object is a legitimate collider"

    # ...and the trigger's floor sits ABOVE the gate's: `object_diag_m` only
    # approximates G7's diagonal (up to 11.5 % apart), and a low read would let a hull
    # G7 fails slip under the trigger
    assert roles.TRIGGER_DIAG_MARGIN > 1.0
    calls.clear()
    diag = 0.40                                     # G7 floor = 0.8 mm
    just_under_gate = _box(0.02, 0.02, 0.00079, rot=np.pi / 6)   # 0.79 mm: G7 FAILS it
    assert H._wafer_hulls([just_under_gate], diag) == 1, "the gate must fail this hull"
    _conv(diag=diag * 0.90)._coacd_retry([just_under_gate], part, 1, False)
    assert calls, "the rung missed a hull G7 fails because its own diagonal read low"


# --- acceptance condition 1: every wafer gone, judged where G7 will judge it -------

def test_a_retry_is_accepted_only_when_it_clears_EVERY_wafer(monkeypatch):
    """`after < before` is not good enough, and this is the expensive way to learn it."""
    part = _box(0.05, 0.05, 0.05)

    # the drop-vs-thicken split in `_survivors` is the difference between S5 and S6
    flat = _box(0.02, 0.02, 5e-5)
    kept, slivers = _conv()._survivors([flat, _box(0.02, 0.02, 0.02)])
    assert slivers == 1 and len(kept) == 2, "S15 has thicken on: the sliver is extruded"
    c_off = _conv(repairs=RETRY_OFF)
    kept, slivers = c_off._survivors([flat, _box(0.02, 0.02, 0.02)])
    assert slivers == 1 and len(kept) == 1, "below S6 the sliver is dropped"

    # accepted: replaces the hulls, records both counts and the carcass flag
    coarse = [_box(0.02, 0.02, 0.01), _box(0.02, 0.02, 0.01)]
    monkeypatch.setattr(meshprep, "coacd_parts", lambda *a, **k: coarse)
    c = _conv()
    fine = [_waf(), _box(0.02, 0.02, 0.01)]
    out = c._coacd_retry(fine, part, 7, True)
    assert out is coarse
    (rec,) = c.log.coacd_retried
    assert rec["accepted"] is True
    assert rec["wafers"] == [1, 0]
    assert rec["hulls"] == [2, 2]
    assert rec["part"] == 7
    assert rec["rejected_because"] == ""
    assert rec["carcass"] is True
    # the PART's own size, so a run can show whether the rung reached big parts
    assert rec["part_diag_m"] == pytest.approx(
        float(np.linalg.norm([0.05, 0.05, 0.05])), rel=1e-3)
    c2 = _conv()   # ...and False when the part is not a carcass
    c2._coacd_retry(fine, part, 7, False)
    assert c2.log.coacd_retried[0]["carcass"] is False

    # accepted even though the coarse side still LOOKS thin before S6 runs on it
    monkeypatch.setattr(meshprep, "coacd_parts",
                        lambda *a, **k: [_box(0.02, 0.02, 5e-5)])   # flat: S6 extrudes it
    c = _conv()
    out = c._coacd_retry([_waf(), _box(0.02, 0.02, 0.02)], part, 5, False)
    (rec,) = c.log.coacd_retried
    assert rec["wafers"] == [1, 0] and rec["accepted"] is True
    assert len(out) == 1 and out is not fine

    # rejected (and recorded): a wafer remains
    monkeypatch.setattr(meshprep, "coacd_parts", lambda *a, **k: [_waf()])
    c = _conv()
    fine = [_waf(), _box(0.02, 0.02, 0.01)]
    assert c._coacd_retry(fine, part, 7, False) is fine
    (rec,) = c.log.coacd_retried
    assert rec["accepted"] is False
    assert rec["rejected_because"] == "wafers remain"
    assert rec["wafers"] == [1, 1]

    # rejected: 3 -> 1 is a REDUCTION, and still fails G7
    monkeypatch.setattr(meshprep, "coacd_parts",
                        lambda *a, **k: [_waf(), _box(0.02, 0.02, 0.01)])
    c = _conv()
    fine = [_waf(), _waf(), _waf()]
    out = c._coacd_retry(fine, part, 7, False)
    (rec,) = c.log.coacd_retried
    assert rec["wafers"] == [3, 1], "the fixture must REDUCE but not clear the wafers"
    assert rec["accepted"] is False
    assert rec["rejected_because"] == "wafers remain"
    assert out is fine


# --- acceptance condition 2: the cavity must not be refilled ----------------------

def test_the_fill_guard_rejects_a_CROSSING_measured_where_the_model_will_see_it(
        monkeypatch):
    part = _box(0.4, 0.4, 0.4)                    # envelope 0.064 m^3

    # a genuine refill: fills the envelope exactly -> fill 1.0
    monkeypatch.setattr(meshprep, "coacd_parts", lambda *a, **k: [_box(0.4, 0.4, 0.4)])
    c = _conv()
    fine = [_waf(0.4, 0.4), _box(0.1, 0.1, 0.1)]   # thin shell + a lump: low fill
    out = c._coacd_retry(fine, part, 2, True)
    (rec,) = c.log.coacd_retried
    assert rec["wafers"] == [1, 0], "the fixture must fix the wafer, or it tests nothing"
    assert rec["accepted"] is False
    assert rec["rejected_because"] == "cavity refilled"
    assert out is fine

    # a part ALREADY at the fill fraction was not made worse by the retry
    c = _conv()
    fine = [_box(0.4, 0.4, 0.4), _waf()]
    out = c._coacd_retry(fine, part, 2, True)
    (rec,) = c.log.coacd_retried
    assert rec["fill"][0] >= roles.CAVITY_FILL_FRAC
    assert rec["accepted"] is True and out is not fine

    # exactly ON the line is not a crossing (threshold set TO the measured fill)
    fine = [_box(0.35, 0.35, 0.35), _waf()]
    coarse = [_box(0.39, 0.39, 0.39)]
    monkeypatch.setattr(meshprep, "coacd_parts", lambda *a, **k: coarse)
    c = _conv()
    fill_old = _fill(c, fine, part, survivors=True)
    fill_new = _fill(c, coarse, part, survivors=True)
    assert fill_new > fill_old, "the fixture must RAISE the fill or it tests nothing"
    monkeypatch.setattr(CH, "CAVITY_FILL_FRAC", fill_old)
    out = c._coacd_retry(fine, part, 9, True)
    (rec,) = c.log.coacd_retried
    assert rec["wafers"] == [1, 0]
    assert rec["accepted"] is True, "a part AT the threshold was not pushed across it"
    assert out is coarse

    # the FINE fill is measured after thicken: S6 extrudes the flat hull, so the part was
    # already above the threshold and the retry crossed nothing
    flat = _box(0.2, 0.2, 5e-5)
    fine = [flat, _box(0.25, 0.25, 0.25), _waf()]
    coarse = [_box(0.3, 0.3, 0.3)]
    monkeypatch.setattr(meshprep, "coacd_parts", lambda *a, **k: coarse)
    c = _conv()
    raw = _fill(c, fine, part, survivors=False)
    surv = _fill(c, fine, part, survivors=True)
    assert surv > raw, "the fixture must have something for S6 to thicken"
    monkeypatch.setattr(CH, "CAVITY_FILL_FRAC", (raw + surv) / 2)
    out = c._coacd_retry(fine, part, 3, True)
    (rec,) = c.log.coacd_retried
    assert rec["wafers"] == [1, 0]
    assert rec["accepted"] is True, "already above the threshold after S6: no crossing"
    assert out is coarse

    # the COARSE fill too, and this is the dangerous direction: a coarse result whose raw
    # fill sits just under the threshold, which S6 then lifts past it, is a real refill
    fine = [_box(0.1, 0.1, 0.1), _waf()]
    coarse = [_box(0.3, 0.3, 0.3), _box(0.2, 0.2, 5e-5)]
    monkeypatch.setattr(meshprep, "coacd_parts", lambda *a, **k: coarse)
    c = _conv()
    raw = _fill(c, coarse, part, survivors=False)
    surv = _fill(c, coarse, part, survivors=True)
    assert surv > raw
    monkeypatch.setattr(CH, "CAVITY_FILL_FRAC", (raw + surv) / 2)
    assert _fill(c, fine, part, survivors=True) < (raw + surv) / 2, \
        "the fine side must start BELOW the threshold or this is not a crossing"
    out = c._coacd_retry(fine, part, 3, True)
    (rec,) = c.log.coacd_retried
    assert rec["wafers"] == [1, 0], "the retry must clear the wafers, or it tests nothing"
    assert rec["accepted"] is False, "S6 lifts this coarse result past the threshold"
    assert rec["rejected_because"] == "cavity refilled"
    assert out is fine


# --- failure modes ----------------------------------------------------------------

def test_no_failure_of_the_retry_can_lose_the_part(monkeypatch):
    """Zero hulls has zero wafers, so a naive `after < before` would accept a part with no
    collider at all."""
    part = _box(0.05, 0.05, 0.05)

    def _timeout(*a, **k):
        raise meshprep.CoacdTimeout(90.0, 1000, 2000)
    monkeypatch.setattr(meshprep, "coacd_parts", _timeout)
    c = _conv()
    fine = [_waf()]
    assert c._coacd_retry(fine, part, 4, False) is fine
    assert c.log.coacd_retried == [], "a timeout is not a firing of the rung"
    assert any("exceeded" in n and "wafer" in n for n in c.notes)

    monkeypatch.setattr(meshprep, "coacd_parts",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("qhull")))
    c = _conv()
    assert c._coacd_retry(fine, part, 4, False) is fine
    assert any("thicken coarse retry failed" in n for n in c.notes)

    monkeypatch.setattr(meshprep, "coacd_parts", lambda *a, **k: [])
    c = _conv()
    assert c._coacd_retry(fine, part, 4, False) is fine
    assert c.log.coacd_retried == []


# --- the residual pass: S6's repair, S15's trigger ----------------------------------

def test_the_residual_pass_extrudes_what_the_retry_could_not_clear(monkeypatch):
    c = _conv(diag=1.0)
    tilted = _waf()
    assert H._degenerate(tilted) is None, "S6 must be blind to this, or it proves nothing"
    out = c._extrude_residual_wafers([tilted, _box(0.02, 0.02, 0.02)], 4)
    assert H._wafer_hulls(out, 1.0) == 0, "a wafer survived the residual pass"
    assert len(out) == 2, "the pass must replace hulls, never drop or add them"
    (rec,) = c.log.residual_wafers
    assert rec == {"part": 4, "extruded": 1, "unfixable": 0, "floor_mm": rec["floor_mm"]}
    assert rec["floor_mm"] > 0

    # off below the rung
    c = _conv(repairs=RETRY_OFF, diag=1.0)
    hulls = [_waf()]
    assert c._extrude_residual_wafers(hulls, 1) is hulls
    assert c.log.residual_wafers == []

    # and it must not fatten anything already fine
    c = _conv(diag=1.0)
    fat = [_box(0.02, 0.02, 0.02), _box(0.03, 0.03, 0.03)]
    assert c._extrude_residual_wafers(list(fat), 1) == fat, \
        "a hull that is not a wafer was rewritten"
    assert c.log.residual_wafers == []

    # scale-aware, not S6's flat 6 mm (37 % of a 1.6 cm part)
    c = _conv(diag=0.05)
    thin = _box(0.01, 0.01, 5e-5, rot=np.pi / 6)
    out = c._extrude_residual_wafers([thin], 1)
    assert H._wafer_hulls(out, c.object_diag_m * roles.TRIGGER_DIAG_MARGIN) == 0
    grown = abs(out[0].convex_hull.volume)
    flat6 = abs(H._thicken(thin, t=6e-3).convex_hull.volume)
    assert grown < flat6 / 2, "the scale-aware thickness is not being applied"

    # a wafer no thickness can clear is RECORDED, not silently kept
    monkeypatch.setattr(CH, "_thicken", lambda *a, **k: None)
    c = _conv(diag=1.0)
    out = c._extrude_residual_wafers([_waf()], 6)
    assert H._wafer_hulls(out, 1.0) == 1, "the fixture must stay a wafer"
    (rec,) = c.log.residual_wafers
    assert rec["extruded"] == 0 and rec["unfixable"] == 1

    # an extrusion that leaves the wafer must not be counted as a fix
    monkeypatch.setattr(CH, "_thicken", lambda m, t=6e-3: m)
    c = _conv(diag=1.0)
    out = c._extrude_residual_wafers([_waf()], 8)
    (rec,) = c.log.residual_wafers
    assert rec["extruded"] == 0, "an extrusion that left the wafer was counted as a fix"
    assert rec["unfixable"] == 1
    assert H._wafer_hulls(out, 1.0) == 1, "and the caller must still see the wafer"
