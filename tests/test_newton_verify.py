"""MuJoCo-free USD verifier (`verify.newton.verify`): inputs built on the Newton model, and
the whole chain runs with `mujoco` blocked from import."""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _slab(tmp_path: Path) -> tuple[Path, Path]:
    """A 1 x 10 x 20 cm slab authored standing on its 1 x 10 edge, one rigid body, and an
    export dir whose prior says `loose`: its test pose lies it on a big face."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    usd = tmp_path / "model.usda"
    st = Usd.Stage.CreateNew(str(usd))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    a = UsdGeom.Xform.Define(st, "/A").GetPrim()
    st.SetDefaultPrim(a)
    body = UsdGeom.Xform.Define(st, "/A/base").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.5)
    c = UsdGeom.Cube.Define(st, "/A/base/c")
    c.CreateSizeAttr(1.0)
    c.AddScaleOp().Set(Gf.Vec3f(0.01, 0.10, 0.20))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(a)
    st.Save()
    exp = tmp_path / "export"
    (exp / "sim" / "fixed_main").mkdir(parents=True)
    (exp / "sim" / "fixed_main" / "convert_info.json").write_text(
        json.dumps({"support": "loose", "grounding_class": "unposed"}))
    return usd, exp


def test_collider_cloud_reads_the_newton_model(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    from simsure.verify.newton import verify as V
    usd, _ = _slab(tmp_path)
    pts, com = V.collider_cloud(usd)
    ext = pts.max(0) - pts.min(0)
    assert np.allclose(sorted(ext), [0.01, 0.10, 0.20], atol=1e-4)
    assert np.allclose(com, (pts.max(0) + pts.min(0)) / 2, atol=1e-4)
    assert V.movable_joints(usd) == []


def test_loose_slab_is_tested_lying_on_a_big_face(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    pytest.importorskip("trimesh")
    from simsure.verify.newton import verify as V
    usd, exp = _slab(tmp_path)
    info = V.export_inputs(exp)["convert_info"]
    tp = V.test_pose(usd, info)
    assert tp["test_pose_from"] == "stable"
    assert abs(tp["rotation_deg"] - 90.0) < 1.0           # standing edge -> big face
    assert V.test_pose(usd, {"support": "floor"}) is None  # tested as authored


def test_reference_carries_profile_and_no_mujoco_fields(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    pytest.importorskip("trimesh")
    from simsure.verify.newton import verify as V
    usd, exp = _slab(tmp_path)
    ref = V.build_reference(usd, exp, static={"gates": {}})
    assert ref["arm"] == "usd_native" and ref["n_articulations"] == 0
    assert "mjcf" not in ref and "name_map" not in ref
    assert ref["dynamic"]["support"] == "loose"
    assert ref["dynamic"]["profile"] == "Rigid-Unposed"
    assert ref["dynamic"]["test_pose"]["test_pose_from"] == "stable"


def test_hull_mass_properties_moves_the_com_onto_the_hull(tmp_path):
    """Newton takes a convexHull collider's unset CoM from the SOURCE mesh; USD and
    MuJoCo (`inertia="convex"`) use the hull. Two closed cubes in one collider mesh (a
    big one and a small one far off) separate the two."""
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    trimesh = pytest.importorskip("trimesh")
    import warp as wp
    from pxr import Usd, UsdGeom, UsdPhysics
    from simsure.verify.newton import gates as G
    from simsure.verify.newton.roundtrip import MESH_MAXHULLVERT, builder

    big = trimesh.creation.box((0.1, 0.1, 0.1))
    small = trimesh.creation.box((0.02, 0.02, 0.02))
    small.apply_translation((0.3, 0.0, 0.0))
    mesh = trimesh.util.concatenate([big, small])

    def body_com(fix):
        st = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        a = UsdGeom.Xform.Define(st, "/A").GetPrim()
        st.SetDefaultPrim(a)
        b = UsdGeom.Xform.Define(st, "/A/base").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(b)
        m = UsdGeom.Mesh.Define(st, "/A/base/c")
        m.CreatePointsAttr(mesh.vertices.tolist())
        m.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        m.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist())
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        UsdPhysics.MassAPI.Apply(m.GetPrim()).CreateMassAttr(1.0)
        UsdPhysics.ArticulationRootAPI.Apply(a)
        n = G.hull_mass_properties(st)["authored"] if fix else 0
        with wp.ScopedDevice("cpu"):
            bb = builder()
            bb.add_usd(st, floating=True, mesh_maxhullvert=MESH_MAXHULLVERT)
            mm = bb.finalize(device="cpu")
        return n, mm.body_com.numpy()[0], float(mm.body_mass.numpy()[0])

    hull_c = mesh.convex_hull.center_mass
    _, c0, m0 = body_com(False)
    n, c1, m1 = body_com(True)
    assert n == 1 and abs(m1 - 1.0) < 1e-5 and abs(m0 - 1.0) < 1e-5
    assert np.allclose(c1, hull_c, atol=1e-4)
    assert abs(c0[0] - hull_c[0]) > 0.02       # the source-mesh CoM Newton takes otherwise


def test_cli_verify_engine_newton_with_mujoco_blocked(tmp_path):
    """`simsure verify --engine newton` (and `--static-only`) writes `<out>/<oid>.json`
    with `mujoco` blocked."""
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    pytest.importorskip("trimesh")
    usd, exp = _slab(tmp_path)
    out = tmp_path / "out"
    code = textwrap.dedent(f"""
        import sys
        sys.modules["mujoco"] = None
        from simsure.cli import main
        base = ["verify", "--engine", "newton", "--usd", {str(usd)!r},
                "--export-dir", {str(exp)!r}, "--out", {str(out)!r}]
        rc = main(base + ["--static-only", "--oid", "static"])
        rc2 = main(base)
        print("RC", rc, rc2)
    """)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                       text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    rcs = [int(x) for x in r.stdout.split("RC ")[-1].split()[:2]]
    assert all(c in (0, 3) for c in rcs), r.stdout
    st = json.loads((out / "static.json").read_text())
    assert st["profile"] == "Rigid-Unposed" and "gates" in st
    rec = json.loads((out / "export.json").read_text())
    assert rec["arm"] == "newton_native" and "verdict" in rec


def test_verify_simulates_with_mujoco_refused_to_simsure(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    pytest.importorskip("trimesh")
    usd, exp = _slab(tmp_path)
    out = tmp_path / "rec.json"
    code = textwrap.dedent(f"""
        import builtins
        _imp = builtins.__import__
        def guarded(name, globals=None, *a, **k):
            who = str((globals or {{}}).get("__name__", ""))
            if (name == "mujoco" or name.startswith("mujoco.")) and who.startswith("simsure"):
                raise ImportError(f"{{who}} imported {{name}}")
            return _imp(name, globals, *a, **k)
        builtins.__import__ = guarded
        import json
        from simsure.verify.newton import verify
        rec = verify.verify({str(usd)!r}, {str(exp)!r}, device="cpu")
        open({str(out)!r}, "w").write(json.dumps(rec, default=str))
    """)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                       text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads(out.read_text())
    g1 = rec["dynamic"]["G1_floor_settle"]
    assert "error" not in g1 and g1["rests"] is True, g1
    assert "error" not in rec["dynamic"]["I2_slip"], rec["dynamic"]["I2_slip"]
    assert rec["verdict"]["tier"] == "verified", rec["verdict"]
