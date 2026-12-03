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


def test_export_inputs_read_an_export_or_an_example_dir(tmp_path):
    """`convert_info.json` from `<dir>/sim/fixed_main/` (an export) or `<dir>/` (an
    example); neither: FileNotFoundError naming both places."""
    from simsure.verify.newton import verify as V
    ex = tmp_path / "example"
    ex.mkdir()
    (ex / "convert_info.json").write_text(json.dumps({"support": "floor"}))
    x = V.export_inputs(ex)
    assert x["convert_info"] == {"support": "floor"} and x["asset"] == {}
    exp = tmp_path / "export"
    (exp / "sim" / "fixed_main").mkdir(parents=True)
    (exp / "sim" / "fixed_main" / "convert_info.json").write_text(json.dumps({"a": 1}))
    (exp / "convert_info.json").write_text(json.dumps({"a": 2}))      # not read
    assert V.export_inputs(exp)["convert_info"] == {"a": 1}
    with pytest.raises(FileNotFoundError, match="sim/fixed_main"):
        V.export_inputs(tmp_path)


class _Builder:
    """What `roundtrip.finalize` reads of a Newton ModelBuilder."""

    def __init__(self, masses, inertias, warn):
        self.body_mass, self.body_inertia, self.warn = masses, inertias, warn

    def finalize(self, device):
        import warnings
        if self.warn:
            warnings.warn(f"Inertia validation corrected {self.warn} bodies. Set "
                          "validate_inertia_detailed=True for detailed per-body warnings.")
        return "model"


def test_finalize_drops_the_inertia_warning_for_massless_stand_ins_only(recwarn):
    """The USD writer's massless stand-in body (1e-6 kg, 1e-12 kg m^2) is below
    Newton's inertia floor; Newton raising it changes no test, so that warning goes.
    A warning that counts any other body stays."""
    from simsure.dataset import usd as U
    from simsure.verify.newton import roundtrip as RT
    assert RT.STANDIN_KG == U.MASSLESS_KG
    standin, door = (1e-6, np.zeros((3, 3))), (38.9, np.diag([7.0, 9.2, 2.5]))
    b = _Builder(*zip(standin, door), warn=1)
    assert RT.finalize(b, "cpu") == "model" and len(recwarn) == 0
    b = _Builder(*zip(standin, door, (1e-6, np.diag([1.0, 1.0, 3.0]))), warn=2)
    RT.finalize(b, "cpu")
    assert len(recwarn) == 1 and "corrected 2 bodies" in str(recwarn.pop().message)
    b = _Builder(*zip(door), warn=1)                        # no stand-in at all
    RT.finalize(b, "cpu")
    assert len(recwarn) == 1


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
        rc = main(base + ["--static-only", "--oid", "static", "--quiet"])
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
    # progress on stderr for the full run, one line per test group; none under --quiet;
    # stdout keeps its one result line per run
    assert "[export 0:" in r.stderr and "] floor scene: G1, G6, I2, N5" in r.stderr, r.stderr
    assert "] G2 contacts at rest" in r.stderr
    assert "[static " not in r.stderr
    assert "[export " not in r.stdout and "\nexport: " in "\n" + r.stdout, r.stdout
    # stdout is the result lines and nothing else: no Warp banner, no "Module ... load"
    # lines, no Newton custom-attribute warnings; no "no CUDA-capable device" on a CPU run
    lines = r.stdout.splitlines()
    assert [ln.split(":")[0] for ln in lines[:2]] == ["static", "export"], r.stdout
    assert len(lines) == 3 and lines[2].startswith("RC "), r.stdout
    assert "CUDA-capable" not in r.stderr and "Module " not in r.stderr, r.stderr[-2000:]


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


def _two_doors(tmp_path: Path) -> tuple[Path, Path]:
    """A box carcass with two hinged doors whose joint prims sit deep in the tree, as
    mujoco-usd-converter writes them: `j_1` keeps its MJCF name as the prim name; the
    other's MJCF name `door-b` is not a valid prim name, so the prim is `door_b` and the
    MJCF name is its displayName."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    usd = tmp_path / "doors.usda"
    st = Usd.Stage.CreateNew(str(usd))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    a = UsdGeom.Xform.Define(st, "/obj").GetPrim()
    st.SetDefaultPrim(a)
    UsdPhysics.ArticulationRootAPI.Apply(a)

    def body(path, mass, pos, size):
        b = UsdGeom.Xform.Define(st, path)
        b.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(b.GetPrim())
        UsdPhysics.MassAPI.Apply(b.GetPrim()).CreateMassAttr(mass)
        c = UsdGeom.Cube.Define(st, path + "/c")
        c.CreateSizeAttr(1.0)
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())

    body("/obj/Geometry/base", 5.0, (0, 0, 0.25), (0.4, 0.4, 0.5))
    for k, (name, y) in enumerate((("j_1", -0.1), ("door_b", 0.1))):
        d = f"/obj/Geometry/base/door{k}"
        body(d, 0.5, (-0.21, y, 0.25), (0.01, 0.19, 0.45))
        j = UsdPhysics.RevoluteJoint.Define(st, f"{d}/{name}")
        j.CreateBody0Rel().SetTargets(["/obj/Geometry/base"])
        j.CreateBody1Rel().SetTargets([d])
        j.CreateAxisAttr("Z")
        j.CreateLocalPos0Attr(Gf.Vec3f(-0.21, y - 0.095, 0.0))
        j.CreateLocalPos1Attr(Gf.Vec3f(0.0, -0.095, 0.0))
        j.CreateLowerLimitAttr(-90.0)
        j.CreateUpperLimitAttr(0.0)
        if name == "door_b":
            j.GetPrim().SetDisplayName("door-b")
    st.Save()
    exp = tmp_path / "export"
    (exp / "sim" / "fixed_main").mkdir(parents=True)
    (exp / "sim" / "fixed_main" / "convert_info.json").write_text(
        json.dumps({"support": "floor", "grounding_class": "standing"}))
    return usd, exp


def test_record_names_joints_by_their_mjcf_names(tmp_path):
    """The Newton record names joints as the MuJoCo record does (`j_1`, not
    `_obj_Geometry_base_door0_j_1`); the prim paths are in `native.joint_paths`."""
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    pytest.importorskip("trimesh")
    from simsure.verify.newton import gates as G
    from simsure.verify.newton import verify as V
    usd, exp = _two_doors(tmp_path)
    s = G.Sim(usd, floating=False, ground=False)
    assert sorted(r["mjcf"] for r in s.hs) == ["door-b", "j_1"]
    ref = V.build_reference(usd, exp, static={"gates": {}})
    rec = G.gate_usd(usd, ref, gates=("A3",))
    a3 = rec["dynamic"]["A3_auto_actuation"]
    assert "error" not in a3, a3
    assert set(a3["joint_drift"]) == {"j_1", "door-b"}, a3["joint_drift"]
    assert rec["native"]["joint_paths"] == {
        "j_1": "/obj/Geometry/base/door0/j_1", "door-b": "/obj/Geometry/base/door1/door_b"}
    assert "_obj_" not in json.dumps(rec["dynamic"]) + json.dumps(rec["static"])
