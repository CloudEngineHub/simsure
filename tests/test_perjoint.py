"""Per-joint tier: one multi-joint model per object, each joint driven with the
others locked, the per-asset battery per joint, sequential retests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
trimesh = pytest.importorskip("trimesh")

from simsure.core import arms
from simsure.refine.convert import build
from simsure.refine import multijoint as RMJ  # noqa: E402
from simsure.verify.mujoco import multijoint as MJ  # noqa: E402
from simsure.verify.mujoco import perjoint  # noqa: E402

OID = "pj000001"


def _box(path: Path, centre, extents):
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=extents,
                         transform=trimesh.transformations.translation_matrix(centre)
                         ).export(path)


def _object(root: Path, parts: list, joints: list) -> Path:
    """PhysXVerse layout. ``parts`` = [(name, centre, extents)], part 0 the carcass;
    ``joints`` = [(name, type, parent_part, part, pivot, axis, lo, hi)], lo/hi None =
    continuous."""
    d = root / OID
    for i, (_, c, e) in enumerate(parts):
        _box(d / f"partobj/{i}/{i}.obj", c, e)
    links = "<link name='l_world'/>" + "".join(
        f"<link name='l_{i}'><visual><geometry><mesh filename='partobj/{i}/{i}.obj'/>"
        f"</geometry></visual></link><link name='abstract_{i}'/>" for i in range(len(parts)))
    js = ("<joint name='w' type='fixed'><parent link='l_world'/><child link='l_0'/>"
          "<origin xyz='0 0 0'/></joint>")
    for name, typ, par, i, pivot, axis, lo, hi in joints:
        lim = "" if lo is None else f"<limit lower='{lo}' upper='{hi}'/>"
        js += (f"<joint name='{name}' type='{typ}'><parent link='l_{par}'/>"
               f"<child link='abstract_{i}'/><origin xyz='{' '.join(map(str, pivot))}'/>"
               f"<axis xyz='{' '.join(map(str, axis))}'/>{lim}</joint>"
               f"<joint name='f{i}' type='fixed'><parent link='abstract_{i}'/>"
               f"<child link='l_{i}'/><origin xyz='{' '.join(str(-x) for x in pivot)}'/>"
               f"</joint>")
    (d / f"{OID}.urdf").write_text(f"<robot name='n'>{links}{js}</robot>")
    (d / f"{OID}.json").write_text(json.dumps(
        {"object_name": "cab", "category": "cabinet", "dimension": "100*100*100",
         "parts": [{"label": i, "name": n, "material": "wood", "density": "0.6 g/cm^3"}
                   for i, (n, _, _) in enumerate(parts)]}))
    return root


def _blocked(root: Path) -> Path:
    """A drawer sticking out of the carcass front, and a door hinged in front of it:
    the drawer cannot slide out until the door swings open."""
    return _object(root, [
        ("body", (0, 0, 0.5), (1.0, 1.0, 1.0)),
        ("drawer", (0.55, 0, 0.3), (0.1, 0.6, 0.2)),
        ("door", (0.63, 0, 0.5), (0.04, 0.8, 0.9)),
    ], [
        ("drawer", "prismatic", 0, 1, (0.55, 0, 0.3), (1, 0, 0), 0, 0.4),
        ("door", "revolute", 0, 2, (0.63, 0.4, 0.5), (0, 0, 1), 0, 1.5),
    ])


def _cfor(**rep):
    def make(oid, arm, out, src):
        return build.Converter(oid, out, src_root=src,
                           repairs=arms.Repairs(**rep))
    return make


def test_a_view_locks_every_joint_but_one_and_siblings_stay_their_own_bodies(tmp_path):
    from tests.test_multijoint_export import OID as NOID, _nested_object
    src = _nested_object(tmp_path / "src")
    b = RMJ.build(NOID, "S0", src, tmp_path / "mj", cfor=build.converter_for)
    ship = Path(b["ship_dir"])
    drawer = next(r for r in b["joints"] if r["source_name"] == "drawer")
    info = MJ.write_view(ship, drawer, tmp_path / "v")
    assert len(info["locked"]) == 2 and info["n_joints"] == 3
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "v" / "model.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert m.njnt == 1 and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, 0) == drawer["joint"]
    # the nested knob rides the drawer it hangs off
    knob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "p2")
    k0 = d.geom_xpos[knob].copy()
    d.qpos[0] = 0.3
    mujoco.mj_forward(m, d)
    assert np.linalg.norm(d.geom_xpos[knob] - k0) == pytest.approx(0.3, abs=1e-6)
    # the locked door is welded but is NOT `base`: an exclude naming base leaves it live
    door = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "p3")
    assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[door])) != "base"
    vi = json.loads((tmp_path / "v" / "convert_info.json").read_text())
    assert vi["target_joint"] == drawer["joint"] and vi["target_joint_type"] == "slide"
    with pytest.raises(ValueError):
        MJ.lock_joints_xml((ship / "model.xml").read_text(), "nope")


def test_a_drawer_behind_a_closed_door_opens_once_the_door_is_opened_first(tmp_path):
    src = _blocked(tmp_path / "src")
    r = RMJ.sweep_object(OID, "S0", tmp_path / "w", src_root=src,
                             cfor=build.converter_for)
    rows = {j["source_name"]: j for j in r["joints"]}
    assert rows["door"]["articulates"] is True
    drawer = rows["drawer"]
    assert drawer["joint"] in {j["joint"] for j in r["joints"]}
    assert rows["door"]["joint"] in drawer["blocked_by"], drawer
    assert drawer["needed_sequence"] == [rows["door"]["joint"]], drawer
    assert drawer["articulates"] is True and drawer["articulates_alone"] is False
    assert r["n_needed_sequence"] == 1 and r["n_joints"] == 2
    assert all(j["locked"] == 1 for j in r["joints"])
    assert {"outcome", "opens_flipped", "small_travel", "A4_rezero", "N1_ok"} <= set(drawer)


def test_failed_builds_are_listed_and_spinners_are_not_in_the_denominator(tmp_path):
    src = _object(tmp_path / "src", [
        ("body", (0, 0, 0.5), (1.0, 1.0, 1.0)),
        ("door", (0.55, 0, 0.5), (0.1, 0.8, 0.8)),
        ("wheel", (0, 0.55, 0.1), (0.2, 0.1, 0.2)),
        ("flap", (-0.55, 0, 0.5), (0.1, 0.8, 0.8)),
    ], [
        ("door", "revolute", 0, 1, (0.55, 0.4, 0.5), (0, 0, 1), 0, 1.5),
        ("wheel", "continuous", 0, 2, (0, 0.55, 0.1), (0, 1, 0), None, None),
        ("flap", "revolute", 0, 3, (-0.55, 0.4, 0.5), (0, 0, 1), 0, 0),
    ])
    r = RMJ.sweep_object(OID, "S0", tmp_path / "w", src_root=src,
                             cfor=build.converter_for)
    assert r["n_failed_builds"] == 1 and r["failed_builds"][0]["source_name"] == "flap"
    assert "travel" in r["failed_builds"][0]["why"]
    wheel = next(j for j in r["joints"] if j["source_name"] == "wheel")
    assert wheel["continuous"] or wheel["spinner"]
    assert r["n_spinner_or_continuous"] == 1 and r["n_joints"] == 1


def test_frictionloss_builds_on_the_shipped_model(tmp_path):
    """`frictionloss` sizes the joint resistance once, on the shipped model, after its
    rest pose."""
    from tests.test_multijoint_export import OID as NOID, _nested_object
    src = _nested_object(tmp_path / "src")
    b = RMJ.build(NOID, "S0", src, tmp_path / "mj",
                 cfor=_cfor(frictionloss=True))
    ship = Path(b["ship_dir"])
    info = json.loads((ship / "convert_info.json").read_text())
    assert "frictionloss" in set(info["repairs"])
    assert len(info["joint_resistance"]) == 3
    m = mujoco.MjModel.from_xml_path(str(ship / "model.xml"))
    assert (m.dof_frictionloss > 0).all() and (m.dof_damping == 0).all()


def _two_door_cabinet(root: Path) -> Path:
    """An open-front cabinet (5 slabs) with two half doors set flush INTO its opening,
    each hinged on its own side. CoACD bridges the opening, so an uncarved door sits
    inside a carcass hull: each door needs its own carve."""
    src = _object(root, [
        ("body", (0, 0, 0.5), (1.0, 1.0, 1.0)),
        ("door", (0.48, -0.2355, 0.5), (0.04, 0.469, 0.94)),
        ("door", (0.48, 0.2355, 0.5), (0.04, 0.469, 0.94)),
    ], [
        ("left", "revolute", 0, 1, (0.5, -0.47, 0.5), (0, 0, -1), 0, 1.5),
        ("right", "revolute", 0, 2, (0.5, 0.47, 0.5), (0, 0, 1), 0, 1.5),
    ])
    t, slabs = 0.03, []
    for e, c in (((t, 1, 1), (-0.5 + t / 2, 0, 0.5)), ((1, t, 1), (0, -0.5 + t / 2, 0.5)),
                 ((1, t, 1), (0, 0.5 - t / 2, 0.5)), ((1, 1, t), (0, 0, t / 2)),
                 ((1, 1, t), (0, 0, 1 - t / 2))):
        slabs.append(trimesh.creation.box(e, trimesh.transformations.translation_matrix(c)))
    trimesh.util.concatenate(slabs).export(src / OID / "partobj/0/0.obj")
    return src


def _notes(b) -> list:
    """The build's convert notes (CoACD timeouts, fallbacks), for assert messages."""
    info = Path(b["ship_dir"]) / "convert_info.json"
    return json.loads(info.read_text()).get("notes", []) if info.exists() else []


def _opens(b, tmp_path) -> dict:
    out = {}
    for r in b["joints"]:
        view = tmp_path / f"view_{r['articulation']}"
        MJ.write_view(Path(b["ship_dir"]), r, view)
        out[r["joint"]] = perjoint.joint_row(perjoint.drive_joint(view, "S0"))["articulates"]
    return out


def test_the_release_model_carves_every_leaf_so_both_doors_open(tmp_path, monkeypatch):
    """`hollow` on the multi-joint model carves every leaf, not only the target, so a
    non-target door is not left jammed. Uncarved, a door is stuck; carved,
    both open alone, and the build records which repair each leaf got."""
    pytest.importorskip("coacd")
    pytest.importorskip("manifold3d")
    from simsure.sim import cavity as sim_cavity
    # TODO(hack): one CoACD thread in this test, and a 600 s CoACD budget so one thread
    # (about 60 s on this carcass) never falls back to GSD — multi-threaded CoACD 1.0.11
    # can return different hulls run to run: its merge step depends on thread scheduling
    # (seen on the fridge example's carcass; one run in 78 here) — real fix:
    # coacd>=1.0.14, which is thread-safe but gives other hulls than the release —
    # unblock: a release rebuild that accepts the new hulls.
    # The budgeted CoACD child process reads OMP_NUM_THREADS at start.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("SIMSURE_REFINE_COACD_BUDGET_S", "600")
    src = _two_door_cabinet(tmp_path / "src")
    raw = RMJ.build(OID, "S0", src, tmp_path / "raw", cfor=_cfor(coacd=True))
    raw_open = _opens(raw, tmp_path / "raw_v")
    assert not all(raw_open.values()), (raw_open, _notes(raw))
    b = RMJ.build(OID, "S0", src, tmp_path / "mj", cfor=_cfor(coacd=True, hollow=True))
    ship = Path(b["ship_dir"])
    assert all(r.get("joint") for r in b["joints"]), b   # variants carve only their own leaf: matched by visuals
    for r in b["joints"]:
        assert (r["leaf_repair"] or {}).get("repair") in ("carve", "yield"), r
        J = sim_cavity.Joint(ship, r["joint"])
        assert max((p for q in J.grid() for *_, p in J.overlaps(q)), default=0.0) < 1e-4
    assert all(_opens(b, tmp_path / "v").values()), _notes(b)


def test_keep_ship_copies_the_all_joints_model_at_the_release_arm(tmp_path, monkeypatch):
    """The export ships every joint: the dyn sweep's ship model must survive the scratch."""
    from simsure.verify.mujoco import release_model as D
    from simsure.core.arms import RELEASE_ARM, builds_release
    mj = tmp_path / "work" / "mj"
    ship = mj / "ship" / "obj"
    ship.mkdir(parents=True)
    (ship / "model.xml").write_text("<mujoco/>")
    (mj / "build.json").write_text(json.dumps({"ship_dir": str(ship), "joints": []}))
    keep = tmp_path / "keep"
    got = D.keep_ship("cat/src/id1", RELEASE_ARM, mj, "artiverse", root=keep)
    dst = keep / "_ships" / "artiverse" / "cat__src__id1"
    assert got and (dst / "ship" / "model.xml").is_file() and (dst / "build.json").is_file()
    assert D.keep_ship("x", "S0", mj, "artiverse", root=keep) is None   # not the release arm
    # a fallback release arm keeps too, in its own dir (never over the main arm's)
    got = D.keep_ship("cat/src/id1", "prim_release", mj, "artiverse", root=keep)
    assert got == str(keep / "_ships_prim_release" / "artiverse" / "cat__src__id1")
    assert builds_release("prim_release") and not builds_release("S0")
    # keeping off without a root, whatever the config says
    monkeypatch.setenv("SIMSURE_RUN_KEEP_MODELS", str(keep))
    assert D.keep_ship("x", RELEASE_ARM, mj, "artiverse") is None


def test_every_mapping_problem_multijoint_writes_is_matched():
    """`refine.multijoint.build` words the problems that void a joint's per-joint pass;
    `perjoint.MAPPING_BROKEN` matches them by prefix. Both change together: this reads
    the strings out of the source. Records written before 0.1.5 still match."""
    import inspect
    import re
    src = inspect.getsource(RMJ)
    written = re.findall(r'\.append\("(variant target joint[^"]*|exclude names[^"]*)"\)', src)
    assert len(written) == 2, written
    for p in written:
        assert perjoint.mapping_broken({"problems": [p]}), p
        assert "ship" not in p
    for old in ("variant target joint not found in the shipped model",
                "exclude names a body the ship lacks"):
        assert perjoint.mapping_broken({"problems": [old]})
    assert not perjoint.mapping_broken({"problems": ["geoms differ (2 vs 3)"]})
    assert "ship" not in perjoint.weld_reason({"problems": [written[0]]})
