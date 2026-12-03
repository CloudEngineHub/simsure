"""Part mass on the base build (every arm): a part with no source density is priced by
its material class (not a flat 600 kg/m^3), Artiverse's numeric densities are read, the
prior's height scales on every arm, and the prior never sets a part mass the part could not
physically have."""
from __future__ import annotations

import types

import numpy as np
import pytest

from simsure.refine.convert import build
from simsure.refine.convert.build import BuildLog


def _stub(cls, part_meta, meta=None):
    from simsure.core import arms
    c = object.__new__(cls)
    c.log = BuildLog()
    c.part_meta, c.meta = part_meta, meta or {"category": "cabinet"}
    c.log.mass_source_parts, c._prior_arg = {}, {}
    c.repairs = arms.Repairs()
    return c


def test_a_part_with_no_source_density_takes_its_material_density():
    from simsure.core import materials
    from simsure.refine.convert.build import Converter
    c = _stub(Converter, {0: {"name": "door", "material": "Wood",
                              "density": "0.75 g/cm^3"},
                          1: {"name": "door", "material": "glass", "density": ""},
                          2: {"name": "Group_7", "material": "", "density": ""}})
    assert c._density_spec(0, False, False) == ("Wood", "0.75 g/cm^3", 750.0)
    mat, txt, rho = c._density_spec(1, False, False)
    assert (mat, txt) == ("glass", "") and rho == materials.get("glass").density
    mat, txt, rho = c._density_spec(2, True, False)
    assert txt == "" and rho == materials.get(mat).density and mat in materials.MATERIALS
    assert [c.log.mass_source_parts[k]["from"] for k in "012"] == \
        ["source", "source_material", "default"]


def test_artiverse_numeric_density_is_the_source_density():
    pytest.importorskip("trimesh")
    from simsure.sources.artiverse.converter import ArtiverseConverter
    c = _stub(ArtiverseConverter, {4: {"name": "handle", "material": "light_metal",
                                       "density_kg_m3": 2654.73},
                                   5: {"name": "door", "material": "wood",
                                       "density_kg_m3": None}})
    assert c.source_density(4) == pytest.approx(2654.73)
    assert c._density_spec(4, False, True)[2] == pytest.approx(2654.73)
    assert c.source_density(5) is None
    c._density_spec(5, False, False)
    assert c.log.mass_source_parts["5"]["from"] == "source_material"


def test_the_prior_height_scales_on_every_arm():
    """The VLM height is read on every arm (it only sets the scale of an object with no
    parseable declared size, `compute_frame`)."""
    from simsure.core import arms
    from simsure.refine.convert import build, roles
    c = object.__new__(build.Converter)
    c.log = BuildLog()
    c.repairs = arms.Repairs()
    c._prior_arg = {"size": {"height_m": 0.8}}
    c._prior_height_cache = roles._UNSET
    assert c._prior_height_m() == 0.8


# --- the prior mass ceiling ---------------------------------------------------------
class _Mesh:
    def __init__(self, extents):
        self.extents = np.asarray(extents, float)


def _conv(prior: dict, extents=(0.05, 0.05, 0.10), density=None):
    """Enough Converter to run `_prior_mass` against a known part geometry. ``density``:
    the source's own density for the part (None = ships none, so the prior applies)."""
    c = types.SimpleNamespace(
        part_meta={7: {"name": "Head"}},
        source_density=lambda _p: density,
        log=build.BuildLog(),
        _prior=lambda: prior,
        mesh=lambda _p: _Mesh(extents),
        _bake=lambda m: m,
    )
    c._part_mass_ceiling = types.MethodType(build.Converter._part_mass_ceiling, c)
    c._prior_mass = types.MethodType(build.Converter._prior_mass, c)
    return c


def test_an_impossible_prior_is_rejected_on_both_paths_and_recorded():
    """The Bald Man case, on both substitution paths."""
    c = _conv({"7": {"mass_kg": 40.0}})
    assert c._prior_mass(7, 0.0103) == 0.0103          # derived mass survives intact
    assert not c.log.vlm_prior_parts
    assert len(c.log.vlm_prior_rejected) == 1
    r = c.log.vlm_prior_rejected[0]
    assert r["prior_kg"] == 40.0 and r["kept_kg"] == 0.0103
    assert r["over_by"] > 1.0 and r["name"] == "Head"
    assert set(r) >= {"part", "name", "kept_kg", "prior_kg", "ceiling_kg",
                      "over_by", "via"}

    c = _conv({"7": {"size_scale": 100.0}})
    assert c._prior_mass(7, 0.01) == 0.01
    assert c.log.vlm_prior_rejected and c.log.vlm_prior_rejected[0]["via"] == "size_scale"


def test_the_guard_is_targeted_and_not_a_kill_switch():
    """The half a test can get wrong: rejecting everything would "fix" M2 by disabling the
    prior."""
    c = _conv({"7": {"mass_kg": 0.4}})
    assert c._prior_mass(7, 0.0103) == 0.4
    assert len(c.log.vlm_prior_parts) == 1
    assert not c.log.vlm_prior_rejected

    c = _conv({"7": {"mass_kg": 40.0}})
    c.mesh = lambda _p: None
    assert c._part_mass_ceiling(7) is None
    assert c._prior_mass(7, 0.0103) == 40.0
    assert c.log.vlm_prior_parts and not c.log.vlm_prior_rejected

    c = _conv({"7": {"mass_kg": 2.0}}, extents=(0.5, 0.5, 0.0))
    assert c._part_mass_ceiling(7) is None
    assert c._prior_mass(7, 0.01) == 2.0

    c = _conv({"7": {"mass_kg": 40.0}}, density=600.0)
    assert c._prior_mass(7, 0.0103) == 0.0103
    assert not c.log.vlm_prior_parts and not c.log.vlm_prior_rejected


def test_the_ceiling_is_the_one_M2_gates_on():
    """Gate and repair must agree, or the rung fixes a number the gate still fails."""
    from simsure.core.materials import mass_bracket
    c = _conv({}, extents=(0.05, 0.05, 0.10))
    assert c._part_mass_ceiling(7) == pytest.approx(
        mass_bracket((0.05, 0.05, 0.10))[1])
