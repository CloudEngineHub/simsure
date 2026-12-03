"""Static-gate tests: one planted defect per fixture, plus the clean asset."""
from __future__ import annotations

import json

import numpy as np
import pytest

from tests.toy_asset import make_toy_asset, write_asset
from simsure.core import static_pure as SP
from simsure.verify.mujoco.static import asset as static_asset, mass as static_mass
from simsure.verify.mujoco.static import mesh as static_mesh, run as static_run
from simsure.verify.mujoco.static import tree as static_tree
from simsure.core import static_pure
from simsure.core import profiles
from simsure.verify.mujoco import profile_run


# --- fixture helpers -------------------------------------------------------------
def _sphere_vertices(n: int) -> str:
    """n points on a sphere — MuJoCo hulls them, giving ~2n faces."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    p = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi),
                  np.cos(phi)], axis=1) * 0.05
    return " ".join(f"{x:.5f}" for x in p.ravel())


_BOX_V = " ".join(f"{x:g}" for x in np.array(
    [[sx, sy, sz] for sx in (-.1, .1) for sy in (-.1, .1) for sz in (-.1, .1)]).ravel())
_WAFER_V = " ".join(f"{x:g}" for x in np.array(
    [[sx, sy, sz] for sx in (-.2, .2) for sy in (-.2, .2)
     for sz in (-.0001, .0001)]).ravel())


def _asset(tmp_path, name, body_xml, asset_xml="", info=None):
    xml = f"""
<mujoco model="{name}">
  <compiler angle="radian"/>
  <asset>{asset_xml}</asset>
  <worldbody>{body_xml}</worldbody>
</mujoco>"""
    return write_asset(tmp_path, name, xml, info)


# --- the clean asset must pass everything ----------------------------------------
def test_toy_asset_passes_every_static_gate(tmp_path):
    d = make_toy_asset(tmp_path)
    fs = static_run.run(d)
    bad = {k: f.detail for k, f in fs.items() if not f.passed}
    assert not bad, f"clean fixture failed static gates: {bad}"


# --- A1b: hierarchy --------------------------------------------------------------
def test_a1b_not_fooled_by_a_multi_hull_leaf(tmp_path):
    """A volume proxy that sums per-geom AABBs lets a lid split into many hulls
    outweigh a carcass split into few thin panels, so a correct chest reads as
    inverted."""
    hulls = "".join(
        f'<geom type="box" size="0.05 0.25 0.05" pos="{x:.2f} 0 0" mass="0.5"/>'
        for x in np.linspace(-0.35, 0.35, 8))
    d = _asset(tmp_path, "chest", f"""
      <body name="base">
        <geom name="p0" type="box" size="0.4 0.3 0.01" pos="0 0 -0.2" mass="3"/>
        <geom name="p1" type="box" size="0.4 0.01 0.2" pos="0 0.3 0" mass="3"/>
        <geom name="p2" type="box" size="0.4 0.01 0.2" pos="0 -0.3 0" mass="3"/>
        <body name="lid" pos="0 -0.3 0.2">
          <joint name="hinge" type="hinge" axis="1 0 0" range="0 1.5"/>
          {hulls}
        </body>
      </body>""", info={"target_joint": "hinge", "target_body": "lid",
                        "carcass_body": "base"})
    f = static_tree.check_a1b_hierarchy(static_asset.Asset.load(d))
    assert f.passed, f.detail


def test_a1b_fires_when_the_leaf_colliders_sit_in_a_jointless_m_child(tmp_path):
    """PhysXVerse puts a leaf's colliders in a jointless `{leaf}_m` child, so asking
    `is_movable` of the biggest body never fires. A1b weighs rigid groups instead."""
    def build(name, leaf_half):
        return _asset(tmp_path, name, f"""
          <body name="base">
            <body name="base_m"><geom type="box" size="0.05 0.05 0.05" mass="1"/></body>
            <body name="leaf" pos="0 0 0.1">
              <joint name="hinge" type="hinge" axis="1 0 0" range="0 1.5"/>
              <body name="leaf_m">
                <geom type="box" size="{leaf_half} {leaf_half} {leaf_half}" mass="1"/>
              </body>
            </body>
          </body>""", info={"target_joint": "hinge", "target_body": "leaf",
                            "carcass_body": "base"})
    f = static_tree.check_a1b_hierarchy(static_asset.Asset.load(build("inverted", 0.2)))
    assert not f.passed and f.detail["largest_body"] == "leaf", f.detail
    assert static_tree.check_a1b_hierarchy(static_asset.Asset.load(build("fine", 0.03))).passed


# --- A7: attachment --------------------------------------------------------------
def test_a7_does_not_gate_mass_welded_to_a_collidered_sibling(tmp_path):
    d = _asset(tmp_path, "pivot_split", """
      <body name="base">
        <geom type="box" size="0.3 0.3 0.5" mass="20"/>
        <body name="leaf" pos="0.3 0 0">
          <joint name="hinge" type="hinge" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="1 1 1"/>
          <body name="leaf_m">
            <geom type="box" size="0.02 0.3 0.5" mass="4"/>
          </body>
        </body>
      </body>""")
    f = static_tree.check_a7_attachment(static_asset.Asset.load(d))
    assert f.passed, f.detail
    # not silently dropped: the layout fact is still reported, as a diagnostic
    assert f.detail["mass_on_welded_body"]["leaf"] == 1.0
    assert "mass_without_collider" not in f.detail


def test_a7_flags_a_leaf_detached_through_the_welded_child(tmp_path):
    """The same `_m` split, for A7: a detachment test that needs one body to be both
    movable and collidered never runs on a PhysXVerse asset. Per rigid composite it
    runs."""
    d = _asset(tmp_path, "split_floater", """
      <body name="base">
        <geom type="box" size="0.3 0.3 0.5" mass="20"/>
        <body name="leaf" pos="1.2 0 0">
          <joint name="hinge" type="hinge" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="1 1 1"/>
          <body name="leaf_m">
            <geom type="box" size="0.02 0.3 0.5" mass="4"/>
          </body>
        </body>
      </body>""")
    f = static_tree.check_a7_attachment(static_asset.Asset.load(d))
    assert not f.passed and "leaf" in f.detail["detached_links"]


# --- G3: collision / visual split ------------------------------------------------
def test_g3_ignores_a_geom_flagged_against_nothing(tmp_path):
    """Regression (B1): the PhysXVerse converter emitted its visual meshes as ``contype="0"
    conaffinity="2"``."""
    d = _asset(tmp_path, "inert_flagged", """
      <body name="base">
        <geom name="vis" type="box" size="0.2 0.2 0.2" group="2"
              contype="0" conaffinity="2" mass="5"/>
      </body>""")
    a = static_asset.Asset.load(d)
    assert a.contact_flagged_geoms() == [0]      # the author flagged it...
    assert a.collision_geoms() == []             # ...but it can never touch anything
    f = static_mesh.check_g3_collision_split(a)
    assert not f.passed and "ghost" in f.detail["failure"]


def test_g5_budgets_what_the_author_shipped_not_what_can_touch(tmp_path):
    """G5 asks a BUDGET question, so it counts geoms the author flagged as colliders
    even when they have no eligible partner — otherwise an over-budget hull would be
    invisible to it precisely when the flags are also wrong."""
    d = _asset(tmp_path, "fat_inert", """
      <body name="base">
        <geom name="big" type="mesh" mesh="m" contype="0" conaffinity="2" mass="5"/>
      </body>""", asset_xml=f'<mesh name="m" vertex="{_sphere_vertices(400)}"/>')
    a = static_asset.Asset.load(d)
    assert a.collision_geoms() == [] and a.contact_flagged_geoms() == [0]
    assert not static_mesh.check_g5_budget(a).passed


# --- G7: mesh hygiene ------------------------------------------------------------
def test_g7_counts_every_wafer_even_past_the_ten_it_lists(tmp_path):
    """The `*_mm` map is capped at 10 for a human reader, which makes an asset with 3
    wafers and one with 400 the same record -- and leaves no way to tell whether a
    repair reduced them. The counts are separate, always present, and never truncated."""
    # DISTINCT meshes, not 14 geoms sharing one: G7 iterates unique `geom_dataid`s, so
    # fourteen geoms on one mesh are one wafer to it, not fourteen.
    geoms = "".join(
        f'<geom name="thin{i}" type="mesh" mesh="m{i}" mass="0.1" pos="{i * 0.5} 0 0"/>'
        for i in range(14))
    meshes = "".join(f'<mesh name="m{i}" vertex="{_WAFER_V}"/>' for i in range(14))
    d = _asset(tmp_path, "manywafers", f'<body name="base">{geoms}</body>',
               asset_xml=meshes)
    f = static_mesh.check_g7_hygiene(static_asset.Asset.load(d))
    assert not f.passed
    assert len(f.detail["wafer_hulls_mm"]) == 10, "the listing cap has changed"
    assert f.detail["n_wafer_hulls"] == 14, "the count follows the listing cap"
    for k in ("n_degenerate_meshes", "n_orphaned_meshes", "n_duplicate_shells"):
        assert f.detail[k] == 0, f"{k} must be a measured zero, not absent"


#: a 3 cm plate 0.6 mm thick: thin in ABSOLUTE terms, proportionate to its object.
#: Its rim faces are ~9e-6 m2 against ~4.5e-4 for the flats, so a threshold between
#: them makes some faces degenerate while every vertex stays reachable.
_PROPORTIONATE_V = " ".join(f"{x:g}" for x in np.array(
    [[sx, sy, sz] for sx in (-.015, .015) for sy in (-.015, .015)
     for sz in (-.0002, .0002)]).ravel())   # 0.4 mm: under the 0.5 mm gate ceiling

#: the SAME 0.6 mm plate, and a 2 m box beside it so the object is large.
_BIGBOX_V = " ".join(f"{x:g}" for x in np.array(
    [[sx, sy, sz] for sx in (-1., 1.) for sy in (-1., 1.) for sz in (-1., 1.)]).ravel())


def test_g7_wafer_test_is_relative_to_the_object_it_belongs_to(tmp_path):
    small = _asset(tmp_path / "s", "small", """
      <body name="base"><geom name="plate" type="mesh" mesh="m" mass="0.1"/></body>""",
                   asset_xml=f'<mesh name="m" vertex="{_PROPORTIONATE_V}"/>')
    f = static_mesh.check_g7_hygiene(static_asset.Asset.load(small))
    assert f.passed, f.detail
    assert f.detail["object_diagonal_m"] < 0.1

    big = _asset(tmp_path / "b", "big", """
      <body name="base">
        <geom name="plate" type="mesh" mesh="m" mass="0.1"/>
        <geom name="bulk" type="mesh" mesh="big" mass="50"/>
      </body>""",
                 asset_xml=f'<mesh name="m" vertex="{_PROPORTIONATE_V}"/>'
                           f'<mesh name="big" vertex="{_BIGBOX_V}"/>')
    f = static_mesh.check_g7_hygiene(static_asset.Asset.load(big))
    assert not f.passed, f.detail
    assert "plate" in f.detail["wafer_hulls_mm"]

    # ...but the relative term is capped at 0.5 mm (`G7_WAFER_CEIL_M`): 0.6 mm passes
    v6 = _PROPORTIONATE_V.replace("0.0002", "0.0003")
    big6 = _asset(tmp_path / "b6", "big6", """
      <body name="base">
        <geom name="plate" type="mesh" mesh="m" mass="0.1"/>
        <geom name="bulk" type="mesh" mesh="big" mass="50"/>
      </body>""",
                  asset_xml=f'<mesh name="m" vertex="{v6}"/><mesh name="big" vertex="{_BIGBOX_V}"/>')
    f = static_mesh.check_g7_hygiene(static_asset.Asset.load(big6))
    assert f.passed, f.detail


def test_g7_hard_floor_fails_a_sliver_at_any_scale(tmp_path, monkeypatch):
    # 0.06 mm hull on a 1.7 cm object: rel_floor = 0.002 x 0.0173 = 0.035 mm, so the
    # relative term does NOT fire and only the 0.1 mm hard floor can catch it.
    v = " ".join(f"{x:g}" for x in np.array(
        [[sx, sy, sz] for sx in (-.005, .005) for sy in (-.005, .005)
         for sz in (-.00003, .00003)]).ravel())
    d = _asset(tmp_path, "sliver", """
      <body name="base"><geom name="thin" type="mesh" mesh="m" mass="0.1"/></body>""",
               asset_xml=f'<mesh name="m" vertex="{v}"/>')
    f = static_mesh.check_g7_hygiene(static_asset.Asset.load(d))
    assert not f.passed and "thin" in f.detail["wafer_hulls_mm"], f.detail
    # the relative term alone must not explain it, or the hard floor is untested
    assert f.detail["wafer_floor_mm"] == pytest.approx(
        SP.WAFER_HARD_FLOOR_M * 1000), f.detail
    # ...and with the hard floor removed it must PASS, which is what pins the term
    # the rule lives in `static_pure.is_wafer` (shared with the USD gates): patch it there
    monkeypatch.setattr(static_pure, "WAFER_HARD_FLOOR_M", 0.0)
    assert static_mesh.check_g7_hygiene(static_asset.Asset.load(d)).passed


def test_g7_an_orphaned_vertex_DOES_gate(monkeypatch, tmp_path):
    """A vertex the hull can only reach through a degenerate face is genuinely lost
    geometry, so it still gates."""
    from simsure.verify.mujoco.static import mesh
    monkeypatch.setattr(mesh, "DEGENERATE_FACE_AREA", 1.0e9)   # every face "degenerate"
    d = _asset(tmp_path, "orphan", """
      <body name="base"><geom name="ok" type="mesh" mesh="m" mass="5"/></body>""",
               asset_xml=f'<mesh name="m" vertex="{_BOX_V}"/>')
    f = static_mesh.check_g7_hygiene(static_asset.Asset.load(d))
    assert f.detail.get("orphaned_vertices")
    assert not f.passed


# --- M2: mass that is physically POSSIBLE for a body that size -------------------
# M2 asks the same question of a ring and a wardrobe by bracketing each body against
# its OWN bounding box.
def test_m2_does_not_reject_gold_lead_or_brass(tmp_path):
    for name, size, rho in (("gold_ring", "0.008 0.008 0.001", 19300),
                            ("lead_weight", "0.03 0.02 0.02", 11340),
                            ("copper_bar", "0.10 0.02 0.02", 8960),
                            ("brass_knob", "0.02 0.02 0.02", 8500)):
        sx, sy, sz = (float(v) for v in size.split())
        mass = rho * (2 * sx) * (2 * sy) * (2 * sz)     # SOLID, the worst case
        d = _asset(tmp_path, f"m2_{name}",
                   f'<body name="base"><geom type="box" size="{size}" '
                   f'mass="{mass:.6g}"/></body>')
        assert static_mass.check_m2_mass(static_asset.Asset.load(d)).passed, f"{name} at {rho} kg/m^3"


def test_m2_ceiling_agrees_with_the_density_the_converter_can_bake(tmp_path):
    """Gate and bake must not contradict each other in the same file: the converter
    clamps density at MassPolicy.max_density, so nothing it produces can exceed that
    times the volume."""
    from simsure.refine.properties import DEFAULT_POLICY, RHO_MAX_KG_M3
    assert RHO_MAX_KG_M3 == DEFAULT_POLICY.max_density


def test_m2_has_no_lower_bound_and_that_is_deliberate(tmp_path):
    d = _asset(tmp_path, "impossibly_light",
               '<body name="base"><geom type="box" size="1.0 0.5 0.3" '
               'mass="1e-6"/></body>')
    assert static_mass.check_m2_mass(static_asset.Asset.load(d)).passed
    from simsure.core.materials import mass_bracket
    assert mass_bracket((2.0, 1.0, 0.6))[0] == 0.0


def test_m2_scales_with_the_object_which_is_the_whole_point(tmp_path):
    """The SAME mass is a pass on one body and a fail on another twenty times smaller.
    An absolute band cannot express that, which is why M2f could not."""
    big = _asset(tmp_path, "big_1kg",
                 '<body name="base"><geom type="box" size="0.2 0.2 0.2" '
                 'mass="1.0"/></body>')
    tiny = _asset(tmp_path, "tiny_1kg",
                  '<body name="base"><geom type="box" size="0.002 0.002 0.002" '
                  'mass="1.0"/></body>')
    assert static_mass.check_m2_mass(static_asset.Asset.load(big)).passed
    assert not static_mass.check_m2_mass(static_asset.Asset.load(tiny)).passed


def test_m2_ceiling_does_not_depend_on_how_the_body_is_posed(tmp_path):
    # 0.4 x 0.4 x 0.008 m -> ceiling 25.6 kg. At 100 kg it is impossible either way;
    # the tilt inflates the WORLD box 53.4x, taking that ceiling to 1,368 kg, so a gate
    # on the world box would pass it.
    plate = ('<geom type="box" size="0.20 0.20 0.004" mass="100"/>')
    flat = _asset(tmp_path, "plate_flat", f'<body name="base">{plate}</body>')
    # 45 deg about two axes -- the pose that inflates a thin plate's world AABB most
    tilt = _asset(tmp_path, "plate_tilted",
                  f'<body name="base" euler="0.7854 0.7854 0">{plate}</body>')
    ff, ft = static_mass.check_m2_mass(static_asset.Asset.load(flat)), static_mass.check_m2_mass(static_asset.Asset.load(tilt))
    assert not ff.passed, "100 kg in a 0.4 x 0.4 x 0.008 m box must be impossible"
    assert not ft.passed, "the tilt decided the verdict"
    assert (ff.detail["physically_impossible"]["base"]["ceiling_kg"]
            == pytest.approx(ft.detail["physically_impossible"]["base"]["ceiling_kg"],
                             rel=1e-6))


def test_m2_visual_clause_does_not_fire_on_its_own_rounding(tmp_path):
    """A sub-gram body whose colliders carry ALL of its mass."""
    for m in ("3.56082e-05", "0.00251", "6.2e-06"):
        d = _asset(tmp_path, f"tiny_{m.replace('.','_').replace('-','_')}",
                   f'<body name="base"><geom type="box" size="0.003 0.002 0.001" '
                   f'mass="{m}"/></body>')
        a = static_asset.Asset.load(d)
        f = static_mass.check_m2_mass(a)
        assert f.detail["visual_mass_check"] == "ok", f"{m}: {f.detail}"


def test_m2_visual_clause_still_catches_a_milligram_of_real_leak(tmp_path):
    """A guard of `max(1e-6, ...)` -- the converter's own MIN_MASS_KG -- would be a
    whole real body's worth of slack. A leak an order of magnitude above the lightest
    body the converter emits must not hide under the floor."""
    d = _asset(tmp_path, "tiny_leak", """
      <body name="base">
        <geom name="hull" type="box" size="0.003 0.002 0.001" mass="1e-5"/>
        <geom name="render" type="box" size="0.003 0.002 0.001" contype="0"
              conaffinity="0" mass="1e-5"/>
      </body>""")
    f = static_mass.check_m2_mass(static_asset.Asset.load(d))
    assert not f.passed and f.detail["visual_mass_check"] == "LEAKING"
    assert f.detail["visual_geoms_carry_mass"]["base"]["over_by"] == pytest.approx(2.0, rel=1e-3)


# --- M3: inertia -----------------------------------------------------------------
def test_m3_com_check_does_not_depend_on_how_the_body_is_posed(tmp_path):
    """M3, like M2, reads the body's own frame, not its world box."""
    body = ('<inertial pos="0 0 0.30" mass="10" diaginertia="1 1 1"/>'
            '<geom type="box" size="0.20 0.20 0.004" mass="10"/>')
    flat = _asset(tmp_path, "com_flat", f'<body name="base">{body}</body>')
    tilt = _asset(tmp_path, "com_tilt",
                  f'<body name="base" euler="0.7854 0.7854 0">{body}</body>')
    for d, why in ((flat, "flat"), (tilt, "tilted")):
        f = static_mass.check_m3_inertia(static_asset.Asset.load(d))
        assert not f.passed, f"{why}: a CoM 0.3 m off a 8 mm plate must fail"
        assert f.detail["com_outside_body"]["base"]["frame"] == "body"


# --- M4: materials ---------------------------------------------------------------
def _annotate(d, material: str, geoms: list[str], friction=None):
    ann = {"schema": "part_materials/1", "asset": d.name,
           "default_material": "wood_panel",
           "parts": {"p0": {"role": "static", "body": "base", "geoms": geoms,
                            "material": material, "source": "test"}},
           "handle_geoms": [], "notes": []}
    (d / "part_materials.json").write_text(json.dumps(ann))


def test_m4_flags_a_friction_its_material_could_not_have(tmp_path):
    """I2 does not ask "must slide at 45 deg" (that tests the friction table, since
    only mu >= 1 sticks); M4 asks the table directly. Steel at mu = 0.6 is
    plausible; the corpus default 1.0 on steel is not."""
    for mu, ok in ((0.6, True), (1.0, False)):
        d = _asset(tmp_path, f"steel{mu}",
                   f'<body name="base"><geom name="g0" type="box" size="0.2 0.2 0.2" '
                   f'mass="5" friction="{mu} 0.02 0.0005"/></body>')
        _annotate(d, "steel", ["g0"])
        f = static_mass.check_m4_materials(static_asset.Asset.load(d))
        assert ("mu_implausible" not in f.detail) is ok, f.detail
        if not ok:
            assert f.passed is False
            assert f.detail["mu_implausible"]["g0"]["plausible"] == [0.15, 0.8]


# --- profiles --------------------------------------------------------------------
def test_an_untested_attribute_is_never_reported_as_a_pass(tmp_path):
    """The honesty property: an attribute this run did not decide must never read as a
    pass just because the static gates were clean. A6/A8 (diagnostics) and G6 have a
    test but it needs a rollout, which this static run did not do."""
    r = profile_run.run_profile(make_toy_asset(tmp_path))
    cells = {a: r["gates"].get(a) or r["diagnostics"][a] for a in ("A6", "A8", "G6")}
    for attr, cell in cells.items():
        assert cell["status"] == "needs-rollout", attr
    assert r["coverage"]["decided_here"] < r["coverage"]["gating_attributes"]


def test_a_decided_gate_names_the_check_that_decided_it(tmp_path):
    """`by` is the import path of a function that exists, not a module name that was
    renamed away."""
    import importlib
    r = profile_run.run_profile(make_toy_asset(tmp_path))
    decided = {a: c for a, c in r["gates"].items() if c["status"] in ("pass", "fail")}
    assert decided
    for attr, cell in decided.items():
        mod, _, fn = cell["by"].rpartition(".")
        assert getattr(importlib.import_module(mod), fn) is static_run.CHECKS[attr], attr
    # the needs-rollout captions name functions of this package (Newton's need its env)
    for attr, by in {**profiles.DYNAMIC, **profiles.PARTIAL}.items():
        path = by.split(":")[0].split(" ")[0] if by.startswith("simsure.") else None
        if attr in ("G4",):
            path = by.split(": ")[1].split(";")[0]
        if path is None or ".newton." in path:
            continue
        mod, _, fn = path.rpartition(".")
        assert hasattr(importlib.import_module(mod), fn), f"{attr}: {path}"


def test_every_gating_attribute_has_a_declared_status(tmp_path):
    """No attribute in any profile may fall through to an undocumented default."""
    known = set(static_run.CHECKS) | set(profiles.DYNAMIC) | set(profiles.PARTIAL)
    for name, attrs in profiles.PROFILES.items():
        missing = set(attrs) - known
        assert not missing, f"{name} has undeclared attributes: {missing}"
