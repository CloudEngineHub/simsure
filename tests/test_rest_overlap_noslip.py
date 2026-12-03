"""The no-slip lock: a leaf collider that overlaps the carcass at rest
is held by hard no-slip friction and cannot open; `colliders.clear_rest_overlap` clears
the overlap (rest-only carve, else contact bits) and the leaf opens again."""
from __future__ import annotations

import re

import mujoco
import numpy as np
import pytest
import trimesh

pytest.importorskip("coacd")             # the [refine] extra
pytest.importorskip("manifold3d")

from simsure.refine import colliders  # noqa: E402
from simsure.sim import cavity as sim_cavity  # noqa: E402
from simsure.core import arms, mjcf_text
from simsure.refine.convert import mjcf_edit
from tests.test_colliders import _asset  # noqa: E402

TORQUE = 2.0          # N m on the hinge DOF: ~20x the frictionloss below
FRICTIONLOSS = 0.1


def _ship_with_noslip(asset):
    """The release pipeline's tail on the fixture: joint friction + no-slip."""
    x = (asset / "model.xml").read_text()
    x = x.replace('range="0 1.5"/>', f'range="0 1.5" frictionloss="{FRICTIONLOSS}"/>')
    (asset / "model.xml").write_text(mjcf_text.with_noslip(x))


def _opens(asset, seconds=1.5) -> float:
    """q reached under a constant opening torque from rest."""
    m = mujoco.MjModel.from_xml_path(str(asset / "model.xml"))
    assert m.opt.noslip_iterations == 10
    d = mujoco.MjData(m)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "j_target")
    dof = int(m.jnt_dofadr[j])
    for _ in range(int(seconds / m.opt.timestep)):
        d.qfrc_applied[dof] = TORQUE
        mujoco.mj_step(m, d)
    return float(d.qpos[m.jnt_qposadr[j]])


def _free(tmp_path) -> float:
    """How far the same door opens in the same time when its rest is clear (3 mm gap)."""
    a = _asset(tmp_path / "free", overlap=-0.003)
    _ship_with_noslip(a)
    return _opens(a)


def _rest_pen_mm(asset) -> float:
    J = sim_cavity.Joint(asset)
    return 1e3 * max((p for *_, p in J.overlaps(0.0)), default=0.0)


def test_a_rest_overlap_locks_the_leaf_under_noslip(tmp_path):
    a = _asset(tmp_path, overlap=0.002)
    _ship_with_noslip(a)
    assert _rest_pen_mm(a) > 1.0
    assert _opens(a) < 0.1 * _free(tmp_path)     # locked: the bug this file is about


def test_clearing_the_rest_overlap_opens_it(tmp_path):
    """The door's rim cut costs it 16 % of its cover (refused at 0.85): the carcass
    gives way at rest instead."""
    a = _asset(tmp_path, overlap=0.002)
    _ship_with_noslip(a)
    r = colliders.clear_rest_overlap(a)
    assert r["pairs"] and not r["remaining"]
    jr = r["joints"]["j_target"]
    assert not jr["leaf_carve"]["kept"] and jr["method"] == "carcass_carve"
    assert jr["carcass_carve"]["carcass_cover"] >= 0.98
    assert _rest_pen_mm(a) <= 1e3 * colliders.T.REST_OVERLAP_TOL_M
    assert _opens(a) > 0.9 * _free(tmp_path)


def test_the_leaf_gives_way_first_when_its_cover_allows(tmp_path):
    a = _asset(tmp_path, overlap=0.002)
    _ship_with_noslip(a)
    r = colliders.clear_rest_overlap(a, min_cover=0.8)
    jr = r["joints"]["j_target"]
    assert jr["method"] == "leaf_carve" and "carcass_carve" not in jr
    assert not r["remaining"]
    assert _opens(a) > 0.9 * _free(tmp_path)


def test_a_clear_rest_is_left_alone(tmp_path):
    a = _asset(tmp_path, overlap=-0.003)         # 3 mm gap
    before = (a / "model.xml").read_text()
    r = colliders.clear_rest_overlap(a)
    assert r["pairs"] == [] and r["joints"] == {}
    assert (a / "model.xml").read_text() == before


def test_refused_carves_fall_back_to_contact_bits_and_it_still_opens(tmp_path, monkeypatch):
    a = _asset(tmp_path, overlap=0.002)
    _ship_with_noslip(a)
    monkeypatch.setattr(colliders, "CARCASS_MAX_LOSS", -1.0)    # carcass carve refused
    r = colliders.clear_rest_overlap(a, min_cover=1.01)         # leaf carve refused
    jr = r["joints"]["j_target"]
    assert not jr["leaf_carve"]["kept"] and not jr["carcass_carve"]["kept"]
    assert jr["method"] == "contact_bits" and r["contact_bits"]["kept"]
    assert not r["remaining"]
    x = (a / "model.xml").read_text()
    assert "<exclude" not in x                   # never a body-level exclude
    assert _opens(a) > 0.9 * _free(tmp_path)


def test_the_no_exclude_model_sees_pairs_the_contact_bits_switched_off(tmp_path, monkeypatch):
    """G2 and S1 judge the no-exclude model. Stripping `<exclude>` alone leaves the
    contact-bit pairs off, so a leaf could go through its carcass unseen."""
    from simsure.verify.mujoco.static.contact import no_exclude_model, rest_overlap
    a = _asset(tmp_path, overlap=0.004)
    _ship_with_noslip(a)
    monkeypatch.setattr(colliders, "CARCASS_MAX_LOSS", -1.0)
    r = colliders.clear_rest_overlap(a, min_cover=1.01)
    assert r["joints"]["j_target"]["method"] == "contact_bits"
    shipped = mujoco.MjModel.from_xml_path(str(a / "model.xml"))
    d = mujoco.MjData(shipped)
    mujoco.mj_forward(shipped, d)
    assert rest_overlap(shipped, d)["rest_pen_mm"] < 1.0          # off in the ship
    m = no_exclude_model(a)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert rest_overlap(m, d)["rest_pen_mm"] > 3.0                # seen by the gate


def test_contact_bits_drop_exactly_the_named_pairs(tmp_path):
    """Three leaf boxes and three carcass boxes, all overlapping in a row; excluding
    (l0, c0) and (l1, c1) must keep every other leaf-carcass pair colliding."""
    d = tmp_path / "meshes"
    d.mkdir()
    geoms_l, geoms_c, assets = [], [], []
    for i in range(3):
        for side, out in (("l", geoms_l), ("c", geoms_c)):
            n = f"{side}{i}"
            b = trimesh.creation.box((0.1, 0.1, 0.1))
            b.apply_translation((0.15 * i, 0.0 if side == "c" else 0.09, 0.0))
            b.export(d / f"{n}.obj")
            assets.append(f'<mesh name="{n}" file="{n}.obj"/>')
            out.append(f'<geom name="{n}" type="mesh" mesh="{n}"/>')
    # a wide plate overlapping every leaf box too: leaves overlap ALL carcass geoms
    plate = trimesh.creation.box((0.5, 0.1, 0.1))
    plate.apply_translation((0.15, 0.04, 0.0))
    plate.export(d / "c3.obj")
    assets.append('<mesh name="c3" file="c3.obj"/>')
    geoms_c.append('<geom name="c3" type="mesh" mesh="c3"/>')
    xml = ('<mujoco><compiler meshdir="meshes"/><option><flag filterparent="disable"/></option>'
           f'<asset>{"".join(assets)}</asset><worldbody><body name="base">\n'
           + "\n".join(geoms_c) + '\n<body name="leaf"><joint name="j_target" type="slide"/>\n'
           + "\n".join(geoms_l) + "\n</body></body></worldbody></mujoco>")
    (tmp_path / "model.xml").write_text(xml)

    def pairs():
        m = mujoco.MjModel.from_xml_path(str(tmp_path / "model.xml"))
        dd = mujoco.MjData(m)
        mujoco.mj_forward(m, dd)
        nm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        return {tuple(sorted((nm(c.geom1), nm(c.geom2)))) for c in dd.contact[:dd.ncon]}

    before = pairs()
    assert {("c0", "l0"), ("c1", "l1"), ("c3", "l0"), ("c3", "l2")} <= before
    r = colliders.exclude_geom_pairs(tmp_path, [("l0", "c0"), ("l1", "c1")])
    assert r["kept"]
    assert pairs() == before - {("c0", "l0"), ("c1", "l1")}
    assert re.search(r'<geom name="l2" type="mesh"', (tmp_path / "model.xml").read_text())


def test_the_converter_clears_only_models_that_ship_with_noslip(tmp_path, monkeypatch):
    a = _asset(tmp_path, overlap=0.002)
    assert mjcf_edit.clear_rest_overlap(a, arms.Repairs(frictionloss=False)) is None
    monkeypatch.setenv("SIMSURE_REFINE_REST_CLEAR", "0")
    assert mjcf_edit.clear_rest_overlap(a, arms.Repairs(frictionloss=True)) is None
    monkeypatch.delenv("SIMSURE_REFINE_REST_CLEAR")
    r = mjcf_edit.clear_rest_overlap(a, arms.Repairs(frictionloss=True))
    assert r["pairs"] and not r["remaining"]
    assert np.isfinite(_rest_pen_mm(a))


def _collides(bits, a, b):
    (ta, aa), (tb, ab) = bits.get(a, (1, 1)), bits.get(b, (1, 1))
    return bool((ta & ab) | (tb & aa))


def test_past_31_groups_the_smaller_side_takes_the_bits():
    """35 leaf hulls, each excluded from its own subset of 6 carcass hulls: 41 partner
    groups do not fit one bit each, the 6 carcass groups do."""
    import itertools
    subsets = [s for k in (1, 2, 3) for s in itertools.combinations(range(6), k)][:35]
    pairs = [(f"l{i}", f"c{j}") for i, s in enumerate(subsets) for j in s]
    partners, side = {}, {}
    for a, b in pairs:
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
        side[a], side[b] = "leaf", "carc"
    assert colliders._bits_per_geom(partners) is None
    bits = colliders._bits_bipartite(partners, side)
    excl = {frozenset(p) for p in pairs}
    names = sorted(partners) + ["default_a", "default_b"]
    for a, b in itertools.combinations(names, 2):
        assert _collides(bits, a, b) == (frozenset((a, b)) not in excl), (a, b)


def test_every_mask_fits_a_signed_32_bit_int():
    """MuJoCo reads contype/conaffinity as signed ints: 2^31 failed to load ("problem
    reading attribute conaffinity", GRUtopia noslip rerun). Fill both schemes to the brim."""
    INT_MAX = 2 ** 31 - 1
    per = {f"l{i}": {f"c{i}"} for i in range(colliders._PAIR_BITS // 2)}
    per.update({f"c{i}": {f"l{i}"} for i in range(colliders._PAIR_BITS // 2)})
    bits = colliders._bits_per_geom(per)
    assert bits is not None and max(max(v) for v in bits.values()) <= INT_MAX
    # bipartite at its limit: _PAIR_BITS - 1 carcass groups, all distinct (c_j <-> l_j,
    # l_{j+1}), one leaf group more, so the carcass side takes the bits
    partners, side = {}, {}
    for i in range(colliders._PAIR_BITS + 1):
        for j in range(colliders._PAIR_BITS - 1):
            if i in (j, j + 1):
                partners.setdefault(f"l{i}", set()).add(f"c{j}")
                partners.setdefault(f"c{j}", set()).add(f"l{i}")
                side[f"l{i}"], side[f"c{j}"] = "leaf", "carc"
    bb = colliders._bits_bipartite(partners, side)
    assert bb is not None and max(max(v) for v in bb.values()) <= INT_MAX


def test_a_rest_carve_whose_hulls_meet_again_on_the_way_out_is_not_a_clear(tmp_path, monkeypatch):
    a = _asset(tmp_path, overlap=0.002)
    _ship_with_noslip(a)
    monkeypatch.setattr(colliders, "_sweep_hits", lambda *a, **k: 0.1)
    r = colliders.clear_rest_overlap(a)
    jr = r["joints"]["j_target"]
    assert "overlap again" in jr["carcass_carve"]["reason"]
    assert jr["method"] == "contact_bits" and not r["remaining"]
    assert _opens(a) > 0.9 * _free(tmp_path)
