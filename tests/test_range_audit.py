"""The range audit's classifier (`refine.range_audit.classify`)."""
import math

from simsure.refine.range_audit import classify


def _row(**kw):
    r = {"type": "revolute", "range": [0.0, 1.0], "scale": 1.0, "is_target": False,
         "notes_kind": {}, "pick": "declared"}
    r.update(kw)
    return r


def test_symmetric_source_is_one_sided_and_halved():
    c = classify(_row(src_range=[-math.pi / 4, math.pi / 4], range=[0.0, math.pi / 4]))
    assert c["kinds"] == ["one_sided"]
    assert abs(c["ratio"] - 0.5) < 1e-9
    assert c["old_rel"] == [-math.pi / 4, math.pi / 4]


def test_negative_one_sided_source_is_only_a_flip():
    c = classify(_row(src_range=[-1.2, 0.0], range=[0.0, 1.2]))
    assert c["kinds"] == ["unchanged"]
    assert c["old_rel"] == [0.0, 1.2]


def test_slide_compared_in_metres():
    c = classify(_row(type="prismatic", src_range=[0.0, 0.1], scale=0.5, range=[0.0, 0.05]))
    assert c["kinds"] == ["unchanged"]


def test_widened_and_stale_flag():
    w = classify(_row(src_range=[0.0, 0.05], range=[0.0, math.pi / 2],
                      range_widened="hinge 2.9 deg->90 deg"))
    assert w["kinds"] == ["widened"] and w["ratio"] > 30
    s = classify(_row(src_range=[0.0, 1.0], range=[0.0, 1.0],
                      notes_kind={"widened": "hinge 11.5 deg->90 deg"}))
    assert s["kinds"] == ["stale_flag"]


def test_zero_extend_and_float_noise():
    z = classify(_row(src_range=[0.25, 0.87], range=[0.0, 0.87]))
    assert z["kinds"] == ["zero_extend"]
    # a lower limit of 3e-6 on a 2 mm slide is noise, not a declared side
    n = classify(_row(type="prismatic", src_range=[3e-6, 0.002], range=[0.0, 0.002]))
    assert n["kinds"] == ["unchanged"]


def test_reverse_pick_folds_into_old_range():
    c = classify(_row(src_range=[-0.3, 1.0], range=[0.0, 0.3], pick="reverse"))
    assert "reversed" in c["kinds"] and "one_sided" in c["kinds"]
    assert c["old_rel"] == [-1.0, 0.3]          # declared way is now the -q side


def test_extra_joint_without_source_uses_opposite_travel():
    c = classify(_row(range=[0.0, 0.5], decl_dir="symmetric", opp=0.5))
    assert c["kinds"] == ["one_sided"]
    assert c["old_rel"] == [-0.5, 0.5]
