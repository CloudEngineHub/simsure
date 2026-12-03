"""The MuJoCo-free Newton battery: no `mujoco` import, no MuJoCo call and no read of the
solver's MuJoCo mirror from our code; the numpy convex depth that replaced
`mj_geomDistance`; the enum constants that stand in for MuJoCo's."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OURS = ("simsure",)


def _run(code: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)


def test_mujoco_enum_constants():
    mujoco = pytest.importorskip("mujoco")
    from simsure.core import mjproto as MP
    J, G = mujoco.mjtJoint, mujoco.mjtGeom
    assert (MP.JNT_FREE, MP.JNT_BALL, MP.JNT_SLIDE, MP.JNT_HINGE) == (
        int(J.mjJNT_FREE), int(J.mjJNT_BALL), int(J.mjJNT_SLIDE), int(J.mjJNT_HINGE))
    for k in ("PLANE", "HFIELD", "SPHERE", "CAPSULE", "ELLIPSOID", "CYLINDER", "BOX", "MESH"):
        assert getattr(MP, f"GEOM_{k}") == int(getattr(G, f"mjGEOM_{k}")), k
    assert MP.CONE_ELLIPTIC == int(mujoco.mjtCone.mjCONE_ELLIPTIC)


# --- convex depth --------------------------------------------------------------------
def _oracle(A, B):
    """Exact depth from the hull of the full Minkowski difference."""
    from scipy.spatial import ConvexHull
    h = ConvexHull((A[:, None, :] - B[None, :, :]).reshape(-1, 3))
    c = h.equations[:, 3]
    return float(np.min(-c)) if np.all(c < 0) else 0.0


def test_convex_depth_matches_minkowski_oracle():
    from scipy.spatial import ConvexHull

    from simsure.verify.newton.convex_depth import Convex, penetration_depth
    rng = np.random.default_rng(1)
    for _ in range(120):
        A = rng.normal(size=(rng.integers(8, 80), 3)) * rng.uniform(0.05, 1, 3)
        B = rng.normal(size=(rng.integers(8, 80), 3)) * rng.uniform(0.05, 1, 3) \
            + rng.normal(size=3) * 0.8
        A, B = A[ConvexHull(A).vertices], B[ConvexHull(B).vertices]
        assert penetration_depth(Convex(A), Convex(B)) == pytest.approx(_oracle(A, B), abs=1e-9)


def test_convex_depth_known_cases():
    from simsure.verify.newton.convex_depth import Convex, penetration_depth
    from simsure.core import mjproto as MP
    box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) \
        * [0.1, 0.2, 0.3]
    # concentric: the origin is the CSO's centre, a degenerate start for plain GJK
    assert penetration_depth(Convex(box), Convex(box)) == pytest.approx(0.2)
    assert penetration_depth(Convex(gtype=MP.GEOM_BOX, size=[0.1, 0.2, 0.3]),
                             Convex(box + [0.15, 0, 0])) == pytest.approx(0.05)
    assert penetration_depth(Convex(box), Convex(box + [0.25, 0, 0])) == 0.0   # apart
    assert penetration_depth(Convex(box), Convex(box + [0.2, 0, 0])) == 0.0    # touching
    s = Convex(gtype=MP.GEOM_SPHERE, size=[0.1, 0, 0])
    assert penetration_depth(s, Convex(gtype=MP.GEOM_SPHERE, size=[0.1, 0, 0],
                                       pos=[0.15, 0, 0])) == pytest.approx(0.05, abs=1e-6)
    # an elongated pair where a centre-to-centre ray over-reads (MPR's failure mode)
    rod = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) \
        * [0.5, 0.01, 0.01]
    R = np.array([[np.cos(0.3), -np.sin(0.3), 0], [np.sin(0.3), np.cos(0.3), 0], [0, 0, 1]])
    other = rod @ R.T + [0.6, 0.015, 0.0]
    assert penetration_depth(Convex(rod), Convex(other)) == pytest.approx(_oracle(rod, other),
                                                                           abs=1e-9)


def test_convex_depth_matches_mj_geomDistance():
    mujoco = pytest.importorskip("mujoco")
    from simsure.verify.newton.convex_depth import penetration_depth
    from simsure.verify.newton.gates import _geom_local_points
    xml = """<mujoco><asset><mesh name="a" vertex="{a}"/><mesh name="b" vertex="{b}"/></asset>
    <worldbody><body><freejoint/><geom name="ga" type="mesh" mesh="a"/></body>
    <body pos="0.12 0.03 -0.02" euler="20 30 40"><freejoint/><geom name="gb" type="mesh" mesh="b"/></body>
    <body pos="0.05 0.0 0.1"><freejoint/><geom name="gc" type="box" size="0.05 0.08 0.04"/></body>
    <body pos="-0.05 0.05 0.1"><freejoint/><geom name="gd" type="capsule" size="0.03 0.05"/></body>
    </worldbody></mujoco>"""
    rng = np.random.default_rng(3)
    pts = [" ".join(f"{x:.5f}" for x in rng.normal(size=(40, 3)).ravel() * 0.08) for _ in range(2)]
    m = mujoco.MjModel.from_xml_string(xml.format(a=pts[0], b=pts[1]))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    from simsure.verify.newton.gates import _convex
    fr = np.zeros(6)
    n = 0
    for g1 in range(m.ngeom):
        for g2 in range(g1 + 1, m.ngeom):
            ref = max(0.0, -mujoco.mj_geomDistance(m, d, g1, g2, 0.1, fr))
            got = penetration_depth(_convex(m, d, g1), _convex(m, d, g2))
            tol = 1e-6 if m.geom_type[g1] != 3 and m.geom_type[g2] != 3 else 2e-4
            assert got == pytest.approx(ref, abs=tol), (g1, g2)
            n += ref > 0
    assert n >= 2
    assert _geom_local_points(m, 0).shape[1] == 3


# --- the runtime guard: a battery on a synthetic asset --------------------------------
GUARD = r"""
import builtins, json, sys, threading
OURS = %(ours)r
hits = []

# 1) MuJoCo C calls made from our frames
def prof(frame, event, arg):
    if event == "c_call":
        mod = getattr(arg, "__module__", "") or ""
        if mod.startswith("mujoco") and not mod.startswith("mujoco_warp"):
            who = frame.f_globals.get("__name__", "")
            if who.startswith(OURS):
                hits.append(("call", who, getattr(arg, "__name__", str(arg))))

# 2) `import mujoco` from our frames (after this point)
_imp = builtins.__import__
def guarded_import(name, globals=None, *a, **k):
    if (name == "mujoco" or name.startswith("mujoco.")) and globals \
            and str(globals.get("__name__", "")).startswith(OURS):
        hits.append(("import", globals.get("__name__"), name))
    return _imp(name, globals, *a, **k)
builtins.__import__ = guarded_import

from simsure.core import mjproto as MP
_lazy = MP._LazyModule.__getattr__
def lazy_get(self, k):
    hits.append(("lazy", sys._getframe(1).f_globals.get("__name__"), k))
    return _lazy(self, k)
MP._LazyModule.__getattr__ = lazy_get

# 3) the solver's MuJoCo mirror read from our frames
import newton
S = newton.solvers.SolverMuJoCo
_ga = S.__getattribute__
MIRROR = {"mj_model", "mj_data", "mjw_model", "mjw_data"}
def ga(self, name):
    if name in MIRROR:
        who = sys._getframe(1).f_globals.get("__name__", "")
        if who.startswith(OURS):
            hits.append(("mirror", who, name))
    return _ga(self, name)
S.__getattribute__ = ga

from simsure.sim import floor_scene
from simsure.verify.newton import gates as G
from simsure.core import thresholds as T
# short windows (a test, not a verdict): the reading code is what is checked
floor_scene.SETTLE_SECONDS = 0.3
T.RAMP_REST_S = 0.1
T.ramp_angles = lambda top: [1.0, 2.0]
T.ramp_dwell_s = lambda h, g=9.81: 0.04
import simsure.sim.probe_scenes as PS
PS.DT_SETTLE = 0.05

usd = sys.argv[1]
sys.setprofile(prof)
threading.setprofile(prof)
out = {}
s = G.Sim(usd, floating=True, ground=True)
fb = G.floor_battery(s, "floor", info={})
out["G1"] = fb["G1"]["rests"]
out["G6_tip"] = fb["G6"]["tip_deg"]
out["I2"] = fb["I2"].get("mode") or fb["I2"].get("n/a")
w = G.Sim(usd, floating=False, ground=False)
R = w.joint("hinge")
out["A6b"] = G.a6b(w, R, ks=(4.0,))["verdict"]
w2 = G.Sim(usd, floating=False, ground=False)
out["A3_drift"] = G.a3_settle(w2)["joint_drift"]
g2 = G.g2_rest(G.Sim(usd, floating=False, ground=False, strip_filters=True))
out["G2"] = g2["rest_pen_mm"]
sys.setprofile(None)
threading.setprofile(None)
print("RESULT", json.dumps({"out": out, "hits": hits[:20], "n_hits": len(hits)}, default=str))
"""


def _hinge_usd(path: Path) -> None:
    """A box carcass with a lid on a limited hinge, as the round trip writes USD."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/A").GetPrim()
    st.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)

    def body(name, pos, size, mass):
        b = UsdGeom.Xform.Define(st, f"/A/{name}")
        b.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(b.GetPrim())
        UsdPhysics.MassAPI.Apply(b.GetPrim()).CreateMassAttr(mass)
        c = UsdGeom.Cube.Define(st, f"/A/{name}/col")
        c.CreateSizeAttr(1.0)
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        return b.GetPrim()

    base = body("base", (0, 0, 0.1), (0.4, 0.3, 0.2), 2.0)
    lid = body("lid", (0, 0, 0.21), (0.4, 0.3, 0.02), 0.3)
    j = UsdPhysics.RevoluteJoint.Define(st, "/A/hinge")
    j.CreateBody0Rel().SetTargets([base.GetPath()])
    j.CreateBody1Rel().SetTargets([lid.GetPath()])
    j.CreateAxisAttr("Y")
    j.CreateLocalPos0Attr(Gf.Vec3f(-0.2, 0.0, 0.11))
    j.CreateLocalPos1Attr(Gf.Vec3f(-0.2, 0.0, 0.0))
    j.CreateLowerLimitAttr(-90.0)
    j.CreateUpperLimitAttr(0.0)
    st.Save()


def test_battery_reads_nothing_from_mujoco(tmp_path):
    """A floor battery (G1/G6/I2), an A6b drive, an A3 settle and G2 on CPU with a guard
    on: no MuJoCo C call, no `import mujoco` and no read of the solver's MuJoCo mirror
    from our modules. (Newton's solver itself runs MuJoCo-Warp: allowed.)"""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    usd = tmp_path / "lid.usda"
    _hinge_usd(usd)
    r = _run("import sys; sys.argv = ['x', %r]\n" % str(usd) + GUARD % {"ours": OURS})
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
    assert line is not None, r.stderr[-4000:]
    res = json.loads(line[len("RESULT "):])
    assert res["n_hits"] == 0, res["hits"]
    out = res["out"]
    assert out["G1"] is True
    assert out["G6_tip"] is not None and out["G6_tip"] > 10.0
    assert out["A6b"] in ("opens", "opened_unclean")
    assert out["G2"] < 1.0
    assert set(out["A3_drift"]) == {"_A_hinge"}
