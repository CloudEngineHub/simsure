"""`simsure usd` (`simsure.dataset.usd`): MJCF -> USD structure.

The hardening steps run on a hand-built USD (pxr only). The full conversion needs
`mujoco-usd-converter` (Newton env) and skips without it; the load check also needs newton."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CABINET = ROOT / "examples" / "cabinet_mjcf" / "cabinet.xml"

#: the cabinet with parent-child contact on and the handle kept off the carcass by bits
CABINET_BITS = CABINET.read_text().replace(
    '<compiler angle="radian"/>',
    '<compiler angle="radian"/>\n  <option><flag filterparent="disable"/></option>').replace(
    'size="0.01" density="2000"/>', 'size="0.01" density="2000" contype="2" conaffinity="2"/>')

BASE_GEOMS = ("bottom", "top", "back", "left", "right")
DOOR_GEOMS = ("leaf", "handle", "handle_post_top", "handle_post_bottom")


def _stage_like_the_converter(path: Path):
    """What `mujoco-usd-converter` writes for the cabinet, reduced to what `harden` reads:
    bodies with RigidBodyAPI and no mass, colliders named after their geoms, one revolute
    joint carrying Newton's limit sentinels, a physics scene."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(st, "/example_cabinet").GetPrim()
    st.SetDefaultPrim(root)
    UsdPhysics.Scene.Define(st, "/PhysicsScene")
    for body, geoms in (("base", BASE_GEOMS), ("door", DOOR_GEOMS)):
        b = UsdGeom.Xform.Define(st, f"/example_cabinet/Geometry/{body}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(b)
        for g in geoms:
            UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(st, f"{b.GetPath()}/{g}").GetPrim())
    j = UsdPhysics.RevoluteJoint.Define(st, "/example_cabinet/Physics/door_hinge").GetPrim()
    for a in ("newton:limitStiffness", "newton:limitDamping"):
        j.CreateAttribute(a, Sdf.ValueTypeNames.Float, custom=False).Set(float("-inf"))
    st.Save()


def test_harden_authors_what_the_mjcf_means(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    from simsure.dataset import usd as U
    src = mujoco.MjModel.from_xml_string(CABINET_BITS)
    p = tmp_path / "model.usda"
    _stage_like_the_converter(p)
    done = U.harden(p, src)
    done.append(U.author_body_inertia(p, src))
    st = Usd.Stage.Open(str(p))
    j = st.GetPrimAtPath("/example_cabinet/Physics/door_hinge")
    assert UsdPhysics.Joint(j).GetCollisionEnabledAttr().Get() is True
    assert not j.GetAttribute("newton:limitStiffness") and not j.GetAttribute("newton:limitDamping")
    assert np.allclose(j.GetAttribute("mjc:solreflimit").Get(), src.jnt_solref[0])
    assert np.allclose(j.GetAttribute("mjc:solimplimit").Get(), src.jnt_solimp[0])
    assert st.GetPrimAtPath("/PhysicsScene").GetAttribute("mjc:option:integrator").Get() == "euler"
    for name in ("base", "door"):
        b = st.GetPrimAtPath(f"/example_cabinet/Geometry/{name}")
        bid = mujoco.mj_name2id(src, mujoco.mjtObj.mjOBJ_BODY, name)
        m = UsdPhysics.MassAPI(b)
        assert m.GetMassAttr().Get() == pytest.approx(src.body_mass[bid], rel=1e-6)
        assert np.allclose(m.GetDiagonalInertiaAttr().Get(), src.body_inertia[bid], rtol=1e-5)
        assert np.allclose(m.GetCenterOfMassAttr().Get(), src.body_ipos[bid], atol=1e-6)
    # the handle (bits 2) never touches the carcass (bits 1): each base geom filters it
    for g in BASE_GEOMS:
        p = st.GetPrimAtPath(f"/example_cabinet/Geometry/base/{g}")
        tg = UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets()
        assert [t.name for t in tg] == ["handle"], g
    assert any("filteredPairs: 5 collider pairs" in d for d in done), done


def test_massless_body_keeps_a_stand_in_mass(tmp_path):
    """A geom-less joint frame body has mass 0 in MuJoCo; USD mass 0 means "compute from
    shapes", so it gets `MASSLESS_KG` instead."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    from simsure.dataset import usd as U
    src = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="frame"><joint type="slide"/>'
        '<body name="part"><geom type="box" size=".1 .1 .1"/></body></body></worldbody></mujoco>')
    st = Usd.Stage.CreateNew(str(tmp_path / "m.usda"))
    for name in ("frame", "part"):
        UsdPhysics.RigidBodyAPI.Apply(st.DefinePrim(f"/{name}"))
    st.Save()
    U.author_body_inertia(tmp_path / "m.usda", src)
    st = Usd.Stage.Open(str(tmp_path / "m.usda"))
    assert UsdPhysics.MassAPI(st.GetPrimAtPath("/frame")).GetMassAttr().Get() == pytest.approx(U.MASSLESS_KG)
    assert UsdPhysics.MassAPI(st.GetPrimAtPath("/part")).GetMassAttr().Get() == pytest.approx(8.0)


def test_flat_plate_inertia_moves_inside_the_bound(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdPhysics
    from simsure.dataset import usd as U
    st = Usd.Stage.CreateInMemory()
    b = st.DefinePrim("/b")
    UsdPhysics.RigidBodyAPI.Apply(b)
    UsdPhysics.MassAPI.Apply(b).CreateDiagonalInertiaAttr().Set(Gf.Vec3f(1.0, 2.0, 3.0))
    assert U.widen_flat_inertia(st) == 1
    i = sorted(UsdPhysics.MassAPI(b).GetDiagonalInertiaAttr().Get())
    assert i[0] + i[1] >= i[2] * (1 + U.INERTIA_MARGIN) * (1 - 1e-6)


def test_visual_model_is_preferred(tmp_path):
    from simsure.dataset import usd as U
    fm = tmp_path / "sim" / "fixed_main"
    fm.mkdir(parents=True)
    (fm / "model.xml").write_text("<mujoco/>")
    assert U.source_mjcf(tmp_path) == fm / "model.xml"
    (fm / "model_visual.xml").write_text("<mujoco/>")
    assert U.source_mjcf(tmp_path) == fm / "model_visual.xml"


def test_an_example_dir_converts_its_own_model(tmp_path):
    """No sim/fixed_main/: the model next to convert_info.json (the examples' layout)."""
    from simsure.dataset import usd as U
    (tmp_path / "model.xml").write_text("<mujoco/>")
    assert U.source_mjcf(tmp_path) == tmp_path / "model.xml"


def test_cabinet_converts_to_a_hardened_usd(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("mujoco_usd_converter")
    from pxr import Usd, UsdPhysics
    mx = tmp_path / "cabinet.xml"
    mx.write_text(CABINET_BITS)
    check = importlib.util.find_spec("newton") is not None
    out = tmp_path / "out"
    # its own process: the converter registers the Newton/MuJoCo USD schemas, which only
    # works before pxr's schema registry is first used (other tests here use pxr)
    r = subprocess.run([sys.executable, "-m", "simsure", "usd", str(tmp_path), "--mjcf", str(mx),
                        "--out", str(out), "--json", *([] if check else ["--no-check"])],
                       capture_output=True, text=True, timeout=600,
                       env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads(r.stdout[r.stdout.index("{"):r.stdout.rindex("}") + 1])
    # the load check compiles Newton's MuJoCo model in memory: no MJCF saved, no log line
    assert "Saved mujoco model" not in r.stdout + r.stderr
    assert sorted(p.name for p in out.iterdir()) == ["model.usdc"]     # no textures, no temp dir
    src = mujoco.MjModel.from_xml_path(str(mx))
    st = Usd.Stage.Open(str(out / "model.usdc"))
    prims = list(st.Traverse())
    joints = [p for p in prims if p.IsA(UsdPhysics.Joint)]
    rev = [p for p in joints if p.IsA(UsdPhysics.RevoluteJoint)]
    assert len(rev) == 1
    j = UsdPhysics.RevoluteJoint(rev[0])
    assert j.GetCollisionEnabledAttr().Get() is True
    lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
    assert sorted(abs(x) for x in (lo, hi)) == pytest.approx(np.degrees(src.jnt_range[0]), abs=1e-3)
    assert rev[0].GetAttribute("mjc:solreflimit").Get() is not None
    bodies = {p.GetName(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    assert set(bodies) >= {"base", "door"}
    total = sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in bodies.values())
    assert total == pytest.approx(float(src.body_subtreemass[0]), rel=1e-6)
    cols = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(cols) == src.ngeom == 9
    assert any(p.HasAPI(UsdPhysics.FilteredPairsAPI) for p in cols)
    assert any(h.startswith("body mass/inertia") for h in rec["hardened"])
    if check:
        assert rec["load_ok"], rec["load_problems"]
        assert rec["newton"]["joints"] == [int(mujoco.mjtJoint.mjJNT_HINGE)]


def test_cli_usd_needs_the_converter(monkeypatch, tmp_path, capsys):
    from simsure import cli
    real = importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda n, *a: None if n == "mujoco_usd_converter" else real(n, *a))
    assert cli.main(["usd", str(tmp_path), "--no-check"]) == 1
    assert "mujoco-usd-converter" in capsys.readouterr().err
