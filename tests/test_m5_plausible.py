"""M5_plausible: size and mass a real object could have."""
from __future__ import annotations

import json

import pytest

from simsure.verify.mujoco.static import asset as static_asset, mass as static_mass
from simsure.verify.mujoco.static import mesh as static_mesh, run as static_run
from simsure.core import thresholds as TH


def _box_asset(tmp_path, name, half, mass, *, extra="", prior=None, info=None):
    """One free box body ``2*half`` m big weighing ``mass`` kg (+ optional bodies)."""
    hx, hy, hz = half
    xml = f"""
<mujoco model="{name}">
  <worldbody>
    <body name="base" pos="0 0 {hz}">
      <freejoint/>
      <geom type="box" size="{hx} {hy} {hz}" mass="{mass}"/>
    </body>{extra}
  </worldbody>
</mujoco>"""
    d = tmp_path / name
    d.mkdir()
    (d / "model.xml").write_text(xml)
    (d / "convert_info.json").write_text(json.dumps({"name": name, **(info or {})}))
    if prior is not None:
        (d / "object_prior.json").write_text(json.dumps(prior))
    return static_asset.Asset.load(d)


def _prior(h, w=None, dpt=None):
    size = {"height_m": h}
    if w is not None:
        size["width_m"] = w
    if dpt is not None:
        size["depth_m"] = dpt
    return {"size": size}


def _vol(half):
    return 8 * half[0] * half[1] * half[2]


HALF = (0.25, 0.2, 0.4)            # a 0.5 x 0.4 x 0.8 m cabinet-sized box
CAP = TH.m3p_rho_max((0.5 * 0.4 * 0.8) ** (1 / 3))   # ceiling at this box's cube side
MID_RHO = (TH.M3P_BULK_RHO_MIN_KG_M3 * CAP) ** 0.5


def test_plausible_box_passes(tmp_path):
    a = _box_asset(tmp_path, "ok", HALF, MID_RHO * _vol(HALF), prior=_prior(0.8, 0.5, 0.4))
    f = static_mass.check_m5_plausible(a)
    assert f.passed, f.detail
    assert f.detail["ratio_h"] == pytest.approx(1.0, rel=1e-3)
    assert f.value == pytest.approx(MID_RHO, rel=1e-3)


def test_too_light_or_too_heavy_for_its_box_fails(tmp_path):
    for name, rho, why in (("light", 0.5 * TH.M3P_BULK_RHO_MIN_KG_M3, "bulk_density_low"),
                           ("heavy", 2 * CAP, "bulk_density_high")):
        f = static_mass.check_m5_plausible(_box_asset(tmp_path, name, HALF, rho * _vol(HALF)))
        assert not f.passed and why in f.detail["failure"], name


def test_density_keeping_unit_error_is_left_to_the_size_clause(tmp_path):
    """x10 size with mass x1000 keeps bulk density: only the prior can catch it."""
    big = tuple(10 * x for x in HALF)
    no_prior = _box_asset(tmp_path, "big_np", big, MID_RHO * _vol(big))
    assert static_mass.check_m5_plausible(no_prior).passed
    with_prior = _box_asset(tmp_path, "big_p", big, MID_RHO * _vol(big),
                            prior=_prior(0.8, 0.5, 0.4))
    f = static_mass.check_m5_plausible(with_prior)
    assert not f.passed and set(f.detail["failure"]) == {"size_vs_prior"}


def test_lying_flat_object_is_not_failed_on_height(tmp_path):
    """A remote control: the prior's 'height' is its length; we build it lying down."""
    half = (0.1, 0.03, 0.01)                     # 20 x 6 x 2 cm, Z up
    a = _box_asset(tmp_path, "flat", half, 0.15, prior=_prior(0.2, 0.06, 0.02))
    f = static_mass.check_m5_plausible(a)
    assert 1 / f.detail["ratio_h"] > TH.M3P_SIZE_FOLD_BIG     # height alone is far off
    assert f.passed, f.detail


def test_standing_long_object_vs_a_lying_prior_is_not_failed(tmp_path):
    """The mirror case: built standing 1 m tall, prior gave it lying (H 0.05, L 1)."""
    half = (0.05, 0.02, 0.5)
    a = _box_asset(tmp_path, "stand", half, 1.0, prior=_prior(0.05, 1.0, 0.1))
    f = static_mass.check_m5_plausible(a)
    assert f.detail["ratio_h"] > TH.M3P_SIZE_FOLD_BIG
    assert f.passed, f.detail


def test_size_fold_edge(tmp_path):
    k = TH.M3P_SIZE_FOLD_BIG
    inside = _box_asset(tmp_path, "in", HALF, MID_RHO * _vol(HALF),
                        prior=_prior(0.8 / (k * 0.95), 0.5 / (k * 0.95), 0.4 / (k * 0.95)))
    outside = _box_asset(tmp_path, "out", HALF, MID_RHO * _vol(HALF),
                         prior=_prior(0.8 / (k * 1.05), 0.5 / (k * 1.05), 0.4 / (k * 1.05)))
    assert static_mass.check_m5_plausible(inside).passed
    assert not static_mass.check_m5_plausible(outside).passed


def test_scale_model_smaller_than_the_prior_passes(tmp_path):
    """A 30 cm figurine the prior priced as a 1.8 m person: the small side is off."""
    half = (0.04, 0.05, 0.15)
    a = _box_asset(tmp_path, "fig", half, 0.3, prior=_prior(1.8, 0.5, 0.3))
    f = static_mass.check_m5_plausible(a)
    assert f.detail["ratio_largest"] < 1 / 4
    assert f.passed, f.detail


def test_bulk_ceiling_falls_with_size(tmp_path):
    """Steel-dense is real for a padlock, not for a 2 m door."""
    rho = 0.5 * (TH.M3P_RHO_MAX_SMALL_KG_M3 + TH.M3P_RHO_MAX_LARGE_KG_M3)
    small = (0.02, 0.03, 0.04)
    door = (0.5, 0.5, 0.5)                       # a 1 m cube
    assert static_mass.check_m5_plausible(_box_asset(tmp_path, "lock", small, rho * _vol(small))).passed
    f = static_mass.check_m5_plausible(_box_asset(tmp_path, "door", door, rho * _vol(door)))
    assert not f.passed and "bulk_density_high" in f.detail["failure"]
    assert TH.m3p_rho_max(0.1) == TH.M3P_RHO_MAX_SMALL_KG_M3
    assert TH.m3p_rho_max(3.0) == TH.M3P_RHO_MAX_LARGE_KG_M3
    assert TH.M3P_RHO_MAX_LARGE_KG_M3 < TH.m3p_rho_max(0.5) < TH.M3P_RHO_MAX_SMALL_KG_M3


def test_prior_argument_wins_over_the_file(tmp_path):
    a = _box_asset(tmp_path, "arg", HALF, MID_RHO * _vol(HALF), prior=_prior(0.05))
    assert not static_mass.check_m5_plausible(a).passed
    f = static_mass.check_m5_plausible(a, prior=_prior(0.8))
    assert f.passed and f.detail["prior_from"] == "arg"


def test_no_prior_is_size_na(tmp_path):
    a = _box_asset(tmp_path, "np", HALF, MID_RHO * _vol(HALF))
    f = static_mass.check_m5_plausible(a)
    assert f.passed and f.detail["size_vs_prior"].startswith("n/a")


def test_one_dense_body_fails_even_when_the_whole_is_plausible(tmp_path):
    """A light carcass with one leaf x100: bulk can stay in band, the body cannot."""
    lh = (0.02, 0.15, 0.3)                       # a 4 x 30 x 60 cm door
    leaf_mass = (2 * TH.M3P_BODY_CEILING_FACTOR * TH.m3p_rho_max(_vol(lh) ** (1 / 3))
                 * _vol(lh))
    extra = f"""
    <body name="leaf" pos="-0.3 0 0.4">
      <joint type="hinge" axis="0 0 1"/>
      <geom type="box" size="{lh[0]} {lh[1]} {lh[2]}" mass="{leaf_mass}"/>
    </body>"""
    big = (2.0, 2.0, 2.0)                        # a big light base keeps bulk in band
    a = _box_asset(tmp_path, "dense", big, MID_RHO * _vol(big), extra=extra)
    f = static_mass.check_m5_plausible(a)
    assert not f.passed and "body_density_high" in f.detail["failure"]
    assert f.detail["worst_body"]["name"] == "leaf"


def test_thin_sheet_is_not_read_as_infinitely_dense(tmp_path):
    """A 30 x 20 cm sheet 0.1 mm thick at paper density: the extent floor keeps it sane."""
    half = (0.15, 0.1, 0.00005)
    a = _box_asset(tmp_path, "sheet", half, 0.005)
    f = static_mass.check_m5_plausible(a)
    assert f.passed, f.detail


def test_no_colliders_is_na(tmp_path):
    xml = """<mujoco><worldbody><body name="b"><freejoint/>
      <geom type="box" size=".1 .1 .1" contype="0" conaffinity="0" mass="1"/>
    </body></worldbody></mujoco>"""
    d = tmp_path / "nc"
    d.mkdir()
    (d / "model.xml").write_text(xml)
    f = static_mass.check_m5_plausible(static_asset.Asset.load(d))
    assert f.passed and "n/a" in f.detail


def test_wired_into_every_profile():
    """Implausible size/mass fails the release, every profile."""
    from simsure.core.criteria import CODE_REASON
    from simsure.core import profiles as P
    assert static_run.CHECKS["M5"] is static_mass.check_m5_plausible
    assert "M5" in P._CORE and CODE_REASON["M5"] == "implausible_size_mass"


def _vis(half):
    return (f'<geom type="box" size="{half[0]} {half[1]} {half[2]}" contype="0" '
            f'conaffinity="0" mass="0"/>')


def _vis_asset(tmp_path, name, col_half, vis_half, mass, prior=None):
    """A collider box with a visual box of another size on the same body."""
    xml = f"""
<mujoco model="{name}">
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="{col_half[0]} {col_half[1]} {col_half[2]}" mass="{mass}"/>
      {_vis(vis_half)}
    </body>
  </worldbody>
</mujoco>"""
    d = tmp_path / name
    d.mkdir()
    (d / "model.xml").write_text(xml)
    if prior is not None:
        (d / "object_prior.json").write_text(json.dumps(prior))
    return static_asset.Asset.load(d)


def test_size_comes_from_the_visual_mesh(tmp_path):
    """Colliders a touch bigger than the visual (normal hull slack) pass; size and
    density are read off the visual box."""
    vh = HALF
    ch = tuple(1.05 * x for x in HALF)
    a = _vis_asset(tmp_path, "vis", ch, vh, MID_RHO * _vol(vh), prior=_prior(0.8, 0.5, 0.4))
    f = static_mass.check_m5_plausible(a)
    assert f.passed, f.detail
    assert f.detail["size_from"] == "visual"
    assert f.detail["largest_m"] == pytest.approx(0.8, rel=1e-6)
    assert f.value == pytest.approx(MID_RHO, rel=1e-3)


def test_thickened_mm_object_fails_on_collider_vs_visual(tmp_path):
    """A 9 mm object whose colliders were thickened to 5 cm passes M1
    on the collider box; the visual box gives it away."""
    vh = (0.0045, 0.003, 0.001)
    ch = (0.025, 0.02, 0.01)
    a = _vis_asset(tmp_path, "thick", ch, vh, 0.002)
    assert static_mesh.check_m1_scale(a).passed               # the hole this closes
    f = static_mass.check_m5_plausible(a)
    assert not f.passed and "collider_bigger_than_visual" in f.detail["failure"]


def test_thin_steel_plate_keeps_the_small_object_ceiling(tmp_path):
    """A 70 x 21 cm, 5 mm steel plate at steel density: real (uniphys UP_00000104).
    The ceiling goes by the box's cube side, not its longest side."""
    half = (0.35, 0.105, 0.0025)
    a = _box_asset(tmp_path, "plate", half, 7850 * _vol(half))
    f = static_mass.check_m5_plausible(a)
    assert f.passed, f.detail


def test_height_only_prior_uses_an_independent_declared_box(tmp_path):
    """UniPhys laptops: declared 32*22*1.8 cm (closed), mesh rests open ~0.2 m tall.
    The height-only prior (0.02 m) read the 0.32 m longest side as 16x too big."""
    half = (0.16, 0.11, 0.1)                       # 0.32 x 0.22 x 0.2 m, open laptop
    a = _box_asset(tmp_path, "lap", half, 1.5,
                   info={"vlm_size": {"prior_h_m": 0.02}, "declared_dimension_cm": "32*22*1.8"})
    f = static_mass.check_m5_plausible(a)
    assert f.passed, f.detail
    assert f.detail["prior_from"] == "convert_info+declared"


def test_declared_box_that_copies_the_built_box_is_ignored(tmp_path):
    """GRUtopia/Objaverse write their BUILT extents as "dimension": no evidence."""
    a = _box_asset(tmp_path, "cp", HALF, MID_RHO * _vol(HALF),
                   info={"vlm_size": {"prior_h_m": 0.05}, "declared_dimension_cm": "50*40*80"})
    f = static_mass.check_m5_plausible(a)
    assert f.detail["prior_from"] == "convert_info"
    assert "size_vs_prior" in f.detail["failure"]


def test_unit_error_still_fails_with_a_declared_box(tmp_path):
    """x10 build of a declared 32*22*1.8 cm laptop: its longest side is 10x too."""
    half = (1.6, 1.1, 1.0)
    a = _box_asset(tmp_path, "x10", half, MID_RHO * _vol(half),
                   info={"vlm_size": {"prior_h_m": 0.02}, "declared_dimension_cm": "32*22*1.8"})
    f = static_mass.check_m5_plausible(a)
    assert "size_vs_prior" in f.detail["failure"], f.detail


# --- M1 above 6 m needs a size prior that confirms the height ------------------------
TANK = (5.0, 1.6, 1.25)            # a 10 x 3.2 x 2.5 m tank


@pytest.mark.parametrize("half,mass,prior_h,ok", [
    (TANK, 1800.0, 2.5, True),                     # 10 m tank, prior height agrees
    (TANK, 500.0, None, False),                    # large without a prior
    ((2.0, 2.0, 5.0), 500.0, 1.0, False),          # x10 build: 10 m tall vs 1 m prior
    ((16.0, 2.0, 1.25), 5000.0, 2.5, True),        # 32 m: up to 100 m passes with a prior
    ((60.0, 2.0, 1.25), 5000.0, 2.5, False),       # over 100 m fails even with one
    ((0.006, 0.004, 0.005), 0.001, 0.01, True),    # 5 mm-2 cm passes when the prior agrees
    ((0.006, 0.004, 0.005), 0.001, 0.05, False),   # ...not when the prior says 5 cm
])
def test_m1_outside_the_plain_band_needs_a_prior_that_confirms_it(
        tmp_path, half, mass, prior_h, ok):
    info = {"vlm_size": {"prior_h_m": prior_h}} if prior_h else None
    f = static_mesh.check_m1_scale(_box_asset(tmp_path, "m1", half, mass, info=info))
    assert bool(f.passed) is ok, f.detail
    if half == TANK and ok:
        assert f.detail["large_confirmed_by_prior"]
    if prior_h is None:
        assert f.detail["ratio_h"] is None


# --- a full prior confirms on the longest side, not on a pose-dependent height
def test_m1_lying_object_is_not_confirmed_by_a_matching_height(tmp_path):
    """A 15.5 m shovel lying flat, 1.2 m in Z; prior H 1.2 W 0.25 D 0.05: the height
    matches by pose alone, the longest side is 13x the prior's."""
    a = _box_asset(tmp_path, "shovel", (7.75, 0.2, 0.6), 50.0, prior=_prior(1.2, 0.25, 0.05))
    f = static_mesh.check_m1_scale(a)
    assert f.detail["ratio_h"] == pytest.approx(1.0, rel=1e-3)
    assert not f.passed and f.detail["confirmed_on"] == "ratio_largest", f.detail


def test_m1_lying_vehicle_with_a_full_prior_passes(tmp_path):
    """A 10 m tank on its side still has its 10 m longest side: scale is fine."""
    a = _box_asset(tmp_path, "tankside", (5.0, 1.25, 1.6), 1800.0, prior=_prior(2.5, 3.2, 10.0))
    f = static_mesh.check_m1_scale(a)
    assert f.passed and f.detail["large_confirmed_by_prior"], f.detail


def test_m1_prior_from_asset_overlay(tmp_path):
    """`Asset.prior` (a record kept outside the model dir) is read like the file."""
    a = _box_asset(tmp_path, "ov", TANK, 1800.0)
    assert not static_mesh.check_m1_scale(a).passed
    a2 = _box_asset(tmp_path, "ov2", TANK, 1800.0)
    a2.prior = json.loads(json.dumps(_prior(2.5, 3.2, 10.0)))
    f = static_mesh.check_m1_scale(a2)
    assert f.passed and f.detail["prior_from"] == "asset", f.detail


def test_m1_declared_box_does_not_confirm_itself(tmp_path):
    """A 12 m build scaled from a declared 10 m box: the declared W/D cannot confirm it;
    the VLM height (4.5 m vs built 9 m, 2x+) decides."""
    a = _box_asset(tmp_path, "house", (6.0, 4.0, 4.6), 5000.0,
                   info={"vlm_size": {"prior_h_m": 4.5}, "declared_dimension_cm": "1000*800*900"})
    f = static_mesh.check_m1_scale(a)
    assert f.detail["confirmed_on"] == "ratio_h" and not f.passed, f.detail
