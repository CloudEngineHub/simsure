"""The up axis is +Y; the scale comes from the declared size."""
from __future__ import annotations

import json

import numpy as np
import pytest

from simsure.refine.convert import build, roles
from simsure.core.arms import Repairs

from payload import ANY, SRC


def _an_object() -> str:
    return ANY


# --- the frame itself ---------------------------------------------------------

def test_no_declared_dimension_can_move_the_up_axis(tmp_path):
    """The frame is always +Y, and the declaration is recorded but powerless."""
    oid = _an_object()
    conv = build.converter_for(oid, "S0", tmp_path / "one", SRC)
    conv.run()
    ax = json.loads((conv.out / "convert_info.json").read_text())["axes"]
    assert ax["up"] == "Y"
    assert ax["up_decided_by"] == "gltf_convention"
    assert ax["frame_rule"] == "gltf_yup"
    assert isinstance(ax["declared_h_smallest"], bool)

    seen = 0
    for d in sorted(SRC.iterdir())[:8]:
        if not d.is_dir():
            continue
        conv = build.Converter(d.name, tmp_path / d.name, SRC, repairs=Repairs())
        R, s, up = conv.compute_frame()
        assert up == 1, f"{d.name}: up axis moved off +Y"
        assert np.isclose(abs(np.linalg.det(R)), 1.0), "R must stay a proper rotation"
        seen += 1
    assert seen, "no staged object to test"


# --- scale, decoupled from the axis -------------------------------------------

def test_the_scale_is_one_rule_and_its_residual_is_axis_free(tmp_path):
    oid = _an_object()
    conv = build.converter_for(oid, "S0", tmp_path / "res", SRC)
    conv.run()
    ax = json.loads((conv.out / "convert_info.json").read_text())["axes"]
    assert ax["declared_residual"] is not None
    assert ax["declared_residual"] >= 0.0
    assert ax["scale_source"] == "declared_height"

    # the test of the test: a permuted declaration must leave the residual UNCHANGED
    # (it is axis-free) while `aspect_err` is free to move.
    ext = np.array([0.5, 2.0, 1.0])
    a = build.Converter._declared_residual(ext, (0.5, 1.0, 2.0), 1.0)
    b = build.Converter._declared_residual(ext, (2.0, 0.5, 1.0), 1.0)
    assert a == pytest.approx(b) and a == pytest.approx(0.0)
    # and a genuinely wrong size must show up
    assert build.Converter._declared_residual(ext, (1.0, 2.0, 4.0), 1.0) > 0.4

    conv = build.Converter(oid, tmp_path / "scale", SRC, repairs=Repairs())
    R, s, up = conv.compute_frame()
    dims = conv._declared_dims()
    ext = conv._allv.max(0) - conv._allv.min(0)
    assert s == pytest.approx(conv._declared_scale(ext, dims)["s"])
    assert conv._axes["scale_rule"] in ("height", "longest")


def test_scale_rule_switches_to_longest_only_on_a_bad_height_reading():
    laptop = build.Converter._declared_scale(np.array([0.35, 0.25, 0.23]), (0.35, 0.24, 0.02))
    assert laptop["aspect_err"] > roles.SCALE_ASPECT_ERR
    assert laptop["fit_longest"] < laptop["fit_height"] - roles.SCALE_LONGEST_MARGIN
    assert laptop["rule"] == "longest"
    assert laptop["s"] == pytest.approx(1.0)
    assert laptop["s_height"] == pytest.approx(0.08)

    cabinet = build.Converter._declared_scale(np.array([0.6, 1.8, 0.4]), (0.6, 0.4, 1.8))
    assert cabinet["rule"] == "height" and cabinet["s"] == pytest.approx(1.0)
    assert cabinet["aspect_err"] == pytest.approx(0.0)

    # aspect_err alone is not enough: a bad aspect whose longest-side fit is no better
    # (the size is right, only the proportions differ) keeps the height rule.
    squat = build.Converter._declared_scale(np.array([1.0, 1.0, 1.0]), (2.0, 0.5, 1.0))
    assert squat["aspect_err"] > roles.SCALE_ASPECT_ERR
    assert squat["rule"] == "height" and squat["s"] == pytest.approx(1.0)


def test_an_unparseable_dimension_degrades_instead_of_killing_the_build(tmp_path):
    """8 corpus objects died at this parse: no build, no record, no gate result."""
    oid = _an_object()
    conv = build.Converter(oid, tmp_path, SRC, repairs=Repairs())
    conv.meta = dict(conv.meta, dimension="not a size")
    R, s, up = conv.compute_frame()
    assert up == 1, "a broken declaration must not move the axis either"
    assert s == roles.FALLBACK_SCALE_M_PER_UNIT
    assert conv._axes["scale_source"] == "raw_extent"
    assert conv._axes["aspect_err"] is None and conv._axes["declared_residual"] is None
    assert any("unparseable" in n for n in conv.notes), (
        "a non-metric build must SAY it is non-metric or M1 reads it as a real size")

    for bad in (None, "", "1*2", "0*0*0", "a*b*c", "1*2*3*4"):
        conv.meta = dict(conv.meta, dimension=bad)
        assert conv._declared_dims() is None, bad
    conv.meta = dict(conv.meta, dimension=" 80*35*180 ")
    assert conv._declared_dims() == pytest.approx((0.8, 0.35, 1.8))

    conv = build.Converter(oid, tmp_path / "nodim", SRC, repairs=Repairs())
    conv.meta = dict(conv.meta, dimension=None)
    info = conv.run()
    assert (conv.out / "model.xml").exists()
    assert info["axes"]["scale_source"] == "raw_extent"
    assert info["axes"]["up"] == "Y"
    assert info["scale_m_per_unit"] == roles.FALLBACK_SCALE_M_PER_UNIT
    import mujoco
    mujoco.MjModel.from_xml_path(str(conv.out / "model.xml"))
