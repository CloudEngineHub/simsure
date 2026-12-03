"""`verify.newton.static_usd`: the static gates on a USD with no MuJoCo — import guard (mujoco
blocked) and each check on small synthetic USDs built with pxr."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]

def _blocked(code: str) -> subprocess.CompletedProcess:
    pre = "import sys; sys.modules['mujoco'] = None\n"
    return subprocess.run([sys.executable, "-c", pre + code], cwd=REPO, capture_output=True,
                          text=True, env={**os.environ, "PYTHONPATH": str(REPO)})


def test_restpose_quaternions_without_mujoco():
    from simsure.sim import restpose as R
    assert np.allclose(R.mat2quat(np.eye(3)), [1, 0, 0, 0])
    assert np.allclose(np.abs(R.mat2quat(np.diag([1.0, -1.0, -1.0]))), [0, 1, 0, 0])
    q = np.array([0.9, 0.1, -0.3, 0.2])
    q /= np.linalg.norm(q)
    assert np.allclose(R.mat2quat(R.quat2mat(q)), q)


# --- synthetic USDs ----------------------------------------------------------------------
def _cube_mesh(stage, path, lo, hi, *, collider: bool, group: int | None = None):
    from pxr import UsdGeom, UsdPhysics, Vt, Gf
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    v = lo + c * (hi - lo)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in v]))
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([i for q in quads for i in q])
    if collider:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        m.CreatePurposeAttr("guide")
    if group is not None:
        from pxr import Sdf
        m.GetPrim().CreateAttribute("mjc:group", Sdf.ValueTypeNames.Int).Set(group)
    return m


def _body(stage, path, mass=None, pos=(0, 0, 0)):
    from pxr import UsdGeom, UsdPhysics, Gf
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
    if mass is not None:
        UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(float(mass))
    return x


def _cabinet(tmp: Path, *, door_gap=0.0, filled=False, thin=None, vis_group2=False,
             extra_root=False) -> Path:
    """A 0.5 m open-front box carcass (5 panel colliders, 2 cm) welded to the world, a
    door on a hinge at its front-left edge; visuals = the same panels as meshes."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    p = tmp / "cab.usda"
    st = Usd.Stage.CreateNew(str(p))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/obj")
    st.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(_body(st, "/obj/base", mass=5.0).GetPrim())
    t, s = 0.02, 0.5
    panels = {"bottom": ([0, 0, 0], [s, s, t]), "top": ([0, 0, s - t], [s, s, s]),
              "left": ([0, 0, 0], [s, t, s]), "right": ([0, s - t, 0], [s, s, s]),
              "back": ([s - t, 0, 0], [s, s, s])}
    for k, (lo, hi) in panels.items():
        _cube_mesh(st, f"/obj/base/{k}_c", lo, hi, collider=True, group=3)
        _cube_mesh(st, f"/obj/base/{k}_vis", lo, hi, collider=False, group=2)
    if filled:
        _cube_mesh(st, "/obj/base/block_c", [t, t, t], [s - t, s - t, s - t], collider=True,
                   group=3)
    if thin is not None:
        _cube_mesh(st, "/obj/base/sliver_c", [0.1, 0.1, 0.2], [0.3, 0.3, 0.2 + thin],
                   collider=True, group=3)
    fj = UsdPhysics.FixedJoint.Define(st, "/obj/base/world_weld")
    fj.CreateBody1Rel().SetTargets(["/obj/base"])
    # door: hinge at the front-left edge (x = 0, y = 0), axis z, closes the front face
    _body(st, "/obj/base/door", mass=1.0)
    x0 = -t - door_gap
    _cube_mesh(st, "/obj/base/door/panel_c", [x0, 0, 0], [x0 + t, s, s], collider=True,
               group=2 if vis_group2 else 3)
    _cube_mesh(st, "/obj/base/door/panel_vis", [x0, 0, 0], [x0 + t, s, s], collider=False,
               group=2)
    j = UsdPhysics.RevoluteJoint.Define(st, "/obj/base/door/j_door")
    j.CreateBody0Rel().SetTargets(["/obj/base"])
    j.CreateBody1Rel().SetTargets(["/obj/base/door"])
    j.CreateAxisAttr("Z")
    j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLowerLimitAttr(-90.0)          # opens outward = toward -x: [-90, 0]
    j.CreateUpperLimitAttr(0.0)
    if extra_root:
        _body(st, "/obj/stray", mass=0.5, pos=(2.0, 0, 0))
        _cube_mesh(st, "/obj/stray/c", [0, 0, 0], [0.1, 0.1, 0.1], collider=True, group=3)
    st.GetRootLayer().Save()
    return p


def _asset(p, masses=None):
    from simsure.verify.newton import static_usd as S
    a = S.UsdAsset(p, newton=False)
    for name, m in (masses or {"base": 5.0, "door": 1.0}).items():
        a.body_mass[a.body_names.index(name)] = m
    return S, a


def test_cabinet_tree_profile_and_static_gates(tmp_path):
    S, a = _asset(_cabinet(tmp_path))
    assert a.body_names[1:] == ["base", "door"]
    assert a.roots() == [1] and a.weld_root(1) == 0 and a.weld_root(2) == 2
    tgt = S.canon_target(a)
    assert tgt.name == "j_door" and tgt.kind == S.HINGE
    # one-sided [lo, 0]: canon flips it, so closed = 0 and open = lo
    assert S.canon_range(tgt) == pytest.approx((0.0, -np.pi / 2))
    info = S.ship_info(a, {"grounding_class": "standing", "vlm_size": {"prior_h_m": 9.0}}, tgt)
    assert "vlm_size" not in info            # canon copies only the object-prior fields
    assert P_profile(info) == "Articulated-Standing"
    assert S.select_profile_usd(a.stage, {"grounding_class": "mounted"}) == "Articulated-Mounted"
    f = S.run_checks(a, info, tgt)
    for k in ("A1", "A7", "G3", "G7", "M1", "M2", "M5"):
        assert f[k].passed, (k, f[k].detail)
    assert "n/a" in f["M4"].detail
    assert f["G7"].detail["n_wafer_hulls"] == 0
    assert f["M1"].detail["largest_dim_m"] == pytest.approx(0.52, abs=1e-6)


def P_profile(info):
    from simsure.core import profiles as P
    return P.read_axes(info).profile


def test_a1_fails_on_a_second_root(tmp_path):
    S, a = _asset(_cabinet(tmp_path, extra_root=True), {"base": 5.0, "door": 1.0, "stray": 0.5})
    f = S.check_a1_tree(a)
    assert not f.passed and f.detail["n_roots"] == 2


def test_g7_fails_on_a_wafer_and_names_the_carcass(tmp_path):
    S, a = _asset(_cabinet(tmp_path, thin=5e-5))
    f = S.check_g7_hygiene(a)
    assert not f.passed and f.detail["n_wafer_hulls"] == 1
    assert f.detail["wafer_on_carcass"] == 1 and f.detail["wafer_joints"] == []


def test_g3_fails_on_a_group2_mesh_collider(tmp_path):
    S, a = _asset(_cabinet(tmp_path, vis_group2=True))
    f = S.check_g3_collision_split(a)
    assert not f.passed and f.detail["visual_meshes_colliding"] == ["panel_c"]


def test_a7_fails_on_a_detached_leaf(tmp_path):
    S, a = _asset(_cabinet(tmp_path, door_gap=1.0))
    f = S.check_a7_attachment(a)
    assert not f.passed and "door" in f.detail["detached_links"]


def test_m2_fails_on_an_impossible_mass(tmp_path):
    S, a = _asset(_cabinet(tmp_path), {"base": 5.0, "door": 5.0e4})
    f = S.check_m2_mass(a)
    assert not f.passed and "door" in f.detail["physically_impossible"]


def test_m2_visual_mass_leak_reads_the_visual_prims(tmp_path):
    """A body mass authored on the body (an explicit inertial) is not a leak; mass authored
    on a VISUAL prim of such a body is."""
    p = _cabinet(tmp_path)
    from pxr import Usd, UsdPhysics
    S, a = _asset(p)
    assert S.check_m2_mass(a).passed                      # base: authored 5 kg, no visual mass
    st = Usd.Stage.Open(str(p))
    UsdPhysics.MassAPI.Apply(st.GetPrimAtPath("/obj/base/back_vis")).CreateMassAttr(2.0)
    st.GetRootLayer().Save()
    S, a = _asset(p)
    f = S.check_m2_mass(a)
    assert not f.passed and f.detail["visual_geoms_carry_mass"]["base"]["colliders_only_kg"] == \
        pytest.approx(3.0)


def test_g4_cavity_open_box_passes_filled_box_fails(tmp_path):
    pytest.importorskip("scipy")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    S, a = _asset(_cabinet(tmp_path / "a"))
    ok = S.check_g4_cavity(a, S.canon_target(a))
    assert ok.passed and ok.detail["cavity_vox"] > 1000 and ok.detail["fill"] < 0.1
    S, b = _asset(_cabinet(tmp_path / "b", filled=True))
    bad = S.check_g4_cavity(b, S.canon_target(b))
    assert not bad.passed and bad.detail["fill"] > 0.5


def test_static_record_end_to_end_with_mujoco_blocked(tmp_path):
    """Newton builds the masses; the whole record with `mujoco` blocked."""
    pytest.importorskip("newton")
    p = _cabinet(tmp_path)
    r = _blocked("import json\nfrom simsure.verify.newton.static_usd import static_record\n"
                 f"r = static_record({str(p)!r}, {{'grounding_class': 'standing'}})\n"
                 "assert sys.modules['mujoco'] is None\nprint(json.dumps(r))")
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    assert rec["profile"] == "Articulated-Standing" and rec["failed_gates"] == []
    assert rec["gates"]["G2"] == "needs-rollout" and rec["gates"]["G4"] == "pass"
    assert rec["total_mass_kg"] == pytest.approx(6.0, rel=1e-5)


def test_check_names_are_the_checks_run_checks_runs():
    """`by` of a decided Newton gate is the import path of the USD check itself."""
    import importlib
    from simsure.verify.newton import static_usd as S
    for attr, path in S.CHECK_NAMES.items():
        mod, _, fn = path.rpartition(".")
        assert mod == "simsure.verify.newton.static_usd", attr
        assert callable(getattr(importlib.import_module(mod), fn)), attr
