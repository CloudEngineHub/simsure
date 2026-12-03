"""`verify.newton.gates`: the readers the native battery adds (floor geometry and contacts off
an MjData-shaped view, the USD opener, the gate-by-gate merge) and the record contract
(`criteria` must score what the battery writes)."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from simsure.verify.newton import gates as G  # noqa: E402

BOX = """<mujoco><option timestep="0.002"/><worldbody>
<geom name="floor" type="plane" size="0 0 1" friction="0.4 0.005 0.0001"/>
<body name="base" pos="0.3 0 0.099"><freejoint/>
<geom type="box" size="0.2 0.1 0.1" friction="0.7 0.005 0.0001" mass="2"/></body>
</worldbody></mujoco>"""


def _box():
    m = mujoco.MjModel.from_xml_string(BOX)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_floor_readers_on_resting_box():
    m, d = _box()
    assert G.lowest_collider_z(m, d) == pytest.approx(-0.001, abs=1e-6)
    st = G.support_state(m, d, tol=0.005)
    # footprint 0.4 x 0.2, CoM over its centre: margin = half the short side
    assert st["margin"] == pytest.approx(0.1, abs=1e-6)
    assert st["com_height"] == pytest.approx(0.1, abs=2e-3)
    assert len(st["poly"]) == 4
    ids = G._floor_contact_ids(m, d)
    assert ids and len(ids) == d.ncon
    # MuJoCo mixes friction by max: the box's 0.7, not the floor's 0.4
    assert G.floor_friction_effective(m, d) == pytest.approx(0.7)
    assert G.floor_pen_now_mm(m, d) == pytest.approx(1.0, abs=0.05)


def test_floor_geom_never_counts_as_support():
    """The floor is the world body's: its (unbounded) plane must not join the footprint,
    whatever it is called (Newton names it `ground_plane_<n>`, not `_floor`)."""
    m, d = _box()
    pts = G.support_points(m, d, tol=0.005)
    assert np.all(np.abs(pts[:, 0] - 0.3) <= 0.2 + 1e-9)


def test_contacts_adapter_indexing():
    from simsure.verify.newton.nview import Contacts
    c = Contacts(np.array([-0.002, 0.001]), np.array([[0, 3], [3, 4]]),
                 np.zeros((2, 3)), np.array([[0.4, 0.4, 0.005, 1e-4, 1e-4]] * 2),
                 np.zeros((2, 3, 3)))
    x = c[0]
    assert (x.geom1, x.geom2, x.dist) == (0, 3, -0.002)
    assert c.friction[1][0] == pytest.approx(0.4)


def test_remap_reference_names():
    hs = [{"jname": "_obj_Geometry_base_leaf_j_target", "label": "/obj/Geometry/base/leaf/j_target"},
          {"jname": "_obj_Geometry_base_drawer_j1", "label": "/obj/Geometry/base/drawer/j1"}]
    assert G._remap({"j_target": "spinner", "j1": "x", "zz": 1}, hs) == {
        "_obj_Geometry_base_leaf_j_target": "spinner", "_obj_Geometry_base_drawer_j1": "x",
        "zz": 1}


def test_records_rename_joints_to_mjcf_names():
    rows = {"_obj_Geometry_base_leaf_j_target": ("j_target", "/obj/Geometry/base/leaf/j_target"),
            "_obj_Geometry_base_d_j_1": ("j_1", "/obj/Geometry/base/d/j_1"),
            "_a_x_j_2": ("j_2", "/a/x/j_2"), "_a_y_j_2": ("j_2", "/a/y/j_2"),
            "j_3": ("j_3", "/j_3")}
    ren = G.mjcf_rename(rows)
    # a name two joints share keeps the Newton-layout form; an unchanged name is no entry
    assert ren == {"_obj_Geometry_base_leaf_j_target": "j_target",
                   "_obj_Geometry_base_d_j_1": "j_1"}
    dyn = {"A3": {"joint_drift": {"_obj_Geometry_base_d_j_1": 0.1, "_a_x_j_2": 0.0},
                  "worst_drift_joint": "_obj_Geometry_base_d_j_1", "pe_J": [1.0, 2.0]},
           "perjoint": [{"joint": "_obj_Geometry_base_leaf_j_target", "k": 1}],
           "movable": ("_obj_Geometry_base_leaf_j_target",), "n": 3, "other": "text"}
    assert G.rename_joints(dyn, ren) == {
        "A3": {"joint_drift": {"j_1": 0.1, "_a_x_j_2": 0.0}, "worst_drift_joint": "j_1",
               "pe_J": [1.0, 2.0]},
        "perjoint": [{"joint": "j_target", "k": 1}], "movable": ("j_target",), "n": 3,
        "other": "text"}


def test_reference_joint_map_through_canon_names():
    """A SimReady reference ran on canon's renamed model (`name_map.joints`)."""
    hs = [{"jname": "_RootNode_Joints_joint_pulley_01_joint_00",
           "label": "/RootNode/Joints/joint_pulley_01_joint_00"},
          {"jname": "_RootNode_Joints_joint_lid_joint_00",
           "label": "/RootNode/Joints/joint_lid_joint_00"}]
    ref = {"name_map": {"joints": {"joint_pulley_01_joint_00": "j_target",
                                   "joint_lid_joint_00": "j_1"}}}
    jm = G.ref_joint_map(ref, hs)
    assert jm == {"j_target": "_RootNode_Joints_joint_pulley_01_joint_00",
                  "j_1": "_RootNode_Joints_joint_lid_joint_00"}
    # the A3 spinner exemption is keyed on j_target in the reference
    assert G._remap({"j_target": "spinner"}, hs, jm) == {
        "_RootNode_Joints_joint_pulley_01_joint_00": "spinner"}
    assert G.ref_joint_map({}, hs) == {}


def test_ref_drive_joint_target_vs_perjoint():
    assert G.ref_drive_joint({"A8b_free_dof": {"joint": "j_target"}}) == "j_target"
    assert G.ref_drive_joint({"A8b_free_dof": {"not_run": "x"},
                              "A6b_joint_dof": {"joint": "j_target"}}) == "j_target"
    # a release model drove every joint (opens_perjoint): no single target
    assert G.ref_drive_joint({"opens_perjoint": {"passed": True},
                              "A8b_free_dof": {"joint": "j_target"}}) is None
    assert G.ref_drive_joint({"A8b_free_dof": {"not_run": "release model"}}) is None


def test_canon_range_bounds_unlimited_joints():
    h = {"jtype": "hinge", "limited": False, "lo": -5.7e11, "hi": 5.7e11}
    G._canon_range(h)
    assert (h["lo"], h["hi"]) == pytest.approx((0.0, np.pi)) and h["canon_range"]
    s = {"jtype": "slide", "limited": True, "lo": -1e10, "hi": 1e10}
    G._canon_range(s)
    assert (s["lo"], s["hi"]) == (0.0, 0.0)
    ok = {"jtype": "hinge", "limited": True, "lo": 0.0, "hi": 1.2}
    G._canon_range(ok)
    assert (ok["lo"], ok["hi"]) == (0.0, 1.2) and "canon_range" not in ok


def test_wheel_info_names_target_natively():
    hs = [{"jname": "_R_joint_pulley", "label": "/R/joint_pulley"}]
    out = G._wheel_info({}, {"leaf_spinner": True}, {"j_target": "_R_joint_pulley"}, hs)
    assert out == {"target_joint": "_R_joint_pulley", "leaf_spinner": True}
    # convert_info's own flag wins; its target is found by suffix
    out = G._wheel_info({"target_joint": "joint_pulley", "leaf_spinner": False},
                        {"leaf_spinner": True}, {}, hs)
    assert out == {"target_joint": "_R_joint_pulley", "leaf_spinner": False}


def test_mount_planes_skip_the_base():
    newton = pytest.importorskip("newton")
    b = newton.ModelBuilder()
    body = b.add_body()
    s0 = b.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    G._add_mount_planes(b, [{"face": "back", "normal": [-1.0, 0.0, 0.0], "offset": 0.11}])
    assert len(b.shape_type) == 2
    # the base never collides with its own mount plane
    assert (min(s0, 1), max(s0, 1)) in b.shape_collision_filter_pairs


LEAF = """<mujoco><worldbody><body name="base"><geom type="box" size="0.3 0.3 0.3"/>
<body name="leaf" pos="0.3 -0.3 0"><joint name="hinge" axis="0 0 1"/>
<geom name="_obj_leaf_panel" type="box" size="0.01 0.3 0.3" pos="0 0.3 0"/>
<geom name="_obj_leaf_handle_bar" type="box" size="0.01 0.01 0.05" pos="0.03 0.55 0"/>
</body></body></worldbody></mujoco>"""


def test_handle_row_finds_prefixed_handle_else_free_edge():
    class S:
        m = mujoco.MjModel.from_xml_string(LEAF)
    R = {"jid": 0, "hbody": 2, "hgeom": -1, "actuate_dof": True}
    h = G._handle_row(S, R, {"handle_geom": "handle_bar"})
    assert h["hgeom"] == 2 and h["actuate_dof"] is False and R["actuate_dof"] is True
    # no handle named: the geom farthest from the axis, body-local
    f = G._handle_row(S, R, {})
    assert f["hgeom"] == -1
    assert f["fallback_local"] == pytest.approx([0.03, 0.55, 0.0])


def test_native_record_is_judged_by_criteria():
    """The dynamic block the battery writes reads through `criteria`'s readers."""
    from simsure.core import criteria
    dyn = {
        "profile": "Articulated-Standing",
        "G1_floor_settle": {"ok": True, "rests": True, "fatal": None},
        "G6_stability": {"ok": True, "passed": True, "fatal": None},
        "I2_slip": {"ok": True, "mode": "tipped", "slip_deg": None, "held_deg": 10.0,
                    "tip_deg": 11.0, "friction_band_deg": [35.26, 45.0], "passed": True},
        "A3_auto_actuation": {"exploded": False, "fatal": None, "auto_opens": False,
                              "auto_opens_creep": False, "motion": {}, "exempt_joints": {}},
        "A8b_free_dof": {"verdict": "opens", "articulates_free_dof": True, "fatal": None},
        "A6b_joint_dof": {"not_run": "A8b already opened it free-standing",
                          "fallback_for": "A8_free_base"},
        "A5_isolation": {"n/a": "single joint"},
    }
    from simsure.core import readings as RD
    dyn["N1_divergence"] = RD.n1_reading(dyn)
    st = criteria.gate_statuses({"gates": {}}, dyn, "Articulated-Standing")
    for g in ("G1", "G6", "I2", "A3", "N1"):
        assert st[g] == "pass", g
    assert st["A6b|A8b"] == "pass"
    assert st["A5"] == "excused"
    dyn["A8b_free_dof"] = {"verdict": "needs_more_than_k_max", "articulates_free_dof": False}
    dyn["A6b_joint_dof"] = {"verdict": "needs_more_than_k_max", "articulates_dof": False,
                            "torque_ref_Nm": 1.0}
    st = criteria.gate_statuses({"gates": {}}, dyn, "Articulated-Standing")
    assert st["A6b|A8b"] == "fail"
    # a multi-joint object: `opens_perjoint` decides opening
    dyn["opens_perjoint"] = {"passed": True, "movable": ["j1"]}
    st = criteria.gate_statuses({"gates": {}}, dyn, "Articulated-Standing")
    assert st["A6b|A8b"] == "pass"


def test_open_stage_selects_newton_variant_and_roots(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))
    a = UsdGeom.Xform.Define(st, "/A").GetPrim()
    st.SetDefaultPrim(a)
    for name in ("Newton", "PhysX"):
        vs = a.GetVariantSets().AddVariantSet(name)
        for v in ("Enabled", "Disabled"):
            vs.AddVariant(v)
        vs.SetVariantSelection("Disabled" if name == "Newton" else "Enabled")
    for b in ("/A/body", "/A/lid"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, b).GetPrim())
    j = UsdPhysics.RevoluteJoint.Define(st, "/A/hinge")
    j.CreateBody0Rel().SetTargets(["/A/body"])
    j.CreateBody1Rel().SetTargets(["/A/lid"])
    st.Save()
    s, defects = G.open_stage(tmp_path / "a.usda")
    vs = s.GetDefaultPrim().GetVariantSets()
    assert vs.GetVariantSelection("Newton") == "Enabled"
    assert vs.GetVariantSelection("PhysX") == "Disabled"
    assert defects == ["no_articulation_root"]
    assert s.GetDefaultPrim().HasAPI(UsdPhysics.ArticulationRootAPI)


def test_floating_frees_a_lone_world_welded_body(tmp_path):
    """A base-fixed rigid MJCF round-trips as one world FixedJoint; `add_usd(floating=
    True)` keeps it fixed (empty joint_q). `_unweld_lone_root` drops it so Newton adds the
    free base joint; a stage with a real joint between bodies is left alone."""
    pytest.importorskip("pxr")
    newton = pytest.importorskip("newton")
    import warp as wp
    from pxr import Usd, UsdGeom, UsdPhysics
    from simsure.verify.newton.roundtrip import builder

    def stage(with_lid):
        st = Usd.Stage.CreateInMemory()
        a = UsdGeom.Xform.Define(st, "/A").GetPrim()
        st.SetDefaultPrim(a)
        bodies = ["/A/body"] + (["/A/lid"] if with_lid else [])
        for b in bodies:
            UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, b).GetPrim())
            UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(st, b + "/c").GetPrim())
        w = UsdPhysics.FixedJoint.Define(st, "/A/body/weld")
        w.CreateBody0Rel().SetTargets(["/A"])
        w.CreateBody1Rel().SetTargets(["/A/body"])
        if with_lid:
            j = UsdPhysics.RevoluteJoint.Define(st, "/A/hinge")
            j.CreateBody0Rel().SetTargets(["/A/body"])
            j.CreateBody1Rel().SetTargets(["/A/lid"])
        UsdPhysics.ArticulationRootAPI.Apply(a)
        return st

    st = stage(False)
    assert G._unweld_lone_root(st) == ["/A/body/weld"]
    assert G._unweld_lone_root(stage(True)) == []
    with wp.ScopedDevice("cpu"):
        b = builder()
        b.add_usd(st, floating=True)
        m = b.finalize(device="cpu")
    assert m.joint_q.numpy().shape == (7,)
    assert int(m.joint_type.numpy()[0]) == int(newton.JointType.FREE)


def test_plane_xform_maps_z_to_any_normal_including_down():
    """Newton's `add_shape_plane(plane=...)` uses quat_between_vectors(+Z, n): identity for
    n = -Z, so a ceiling mount plane would face up. `_plane_xform` must map +Z onto n for
    every n, the anti-parallel one included, and sit at the given point."""
    wp = pytest.importorskip("warp")
    for n in ([0, 0, -1], [0, 0, 1], [1, 0, 0], [0, -1, 0], [0.3, -0.2, -0.93]):
        n = np.asarray(n, float) / np.linalg.norm(n)
        x = G._plane_xform(n, [0.1, 0.2, 0.3])
        z = wp.quat_rotate(wp.transform_get_rotation(x), wp.vec3(0.0, 0.0, 1.0))
        assert np.allclose(np.asarray(z), n, atol=1e-6)
        assert np.allclose(np.asarray(wp.transform_get_translation(x)), [0.1, 0.2, 0.3])


def test_newton_import_keeps_full_hulls():
    """MuJoCo hulls the whole mesh; Newton caps at 64 vertices unless told not to."""
    pytest.importorskip("newton")
    from simsure.verify.newton.roundtrip import MESH_MAXHULLVERT
    from newton._src.geometry.utils import remesh_convex_hull
    rng = np.random.default_rng(0)
    v = rng.normal(size=(2000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)                  # all on the hull
    hv, hf = remesh_convex_hull(v.astype(np.float32), maxhullvert=MESH_MAXHULLVERT)
    assert len(hv) > 64
    # and MuJoCo (Newton forwards the same value to its mesh compile) accepts it
    mujoco = pytest.importorskip("mujoco")
    spec = mujoco.MjSpec()
    spec.add_mesh(name="m", uservert=v.astype(np.float64).ravel(),
                  maxhullvert=MESH_MAXHULLVERT)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m")
    m = spec.compile()
    assert m.mesh_vertnum[0] > 64


def test_recentre_keeps_world_geometry_and_lands_offset_mesh_on_floor():
    """A convex mesh collider whose prim origin is far outside its hull got no ground
    contacts in Newton (free fall). Recentring keeps world points and makes it rest."""
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    import warp as wp
    from pxr import Usd, UsdGeom, UsdPhysics
    from simsure.verify.newton.roundtrip import MESH_MAXHULLVERT, builder

    st = Usd.Stage.CreateInMemory()
    a = UsdGeom.Xform.Define(st, "/A").GetPrim()
    st.SetDefaultPrim(a)
    body = UsdGeom.Xform.Define(st, "/A/body").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(1.0)
    m = UsdGeom.Mesh.Define(st, "/A/body/c")
    off = np.array([2.8, -1.5, 0.0])
    cube = np.array([[x, y, z] for x in (-.03, .03) for y in (-.03, .03) for z in (0, .06)]) + off
    tri = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6,
           0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3]
    m.CreatePointsAttr(cube.tolist())
    m.CreateFaceVertexCountsAttr([3] * 12)
    m.CreateFaceVertexIndicesAttr(tri)
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    # as the round trip writes it (objaverse 07c7ecff): no contact gap, the body's CoM at
    # the collider far from the body origin. Without recentring this free-falls.
    from pxr import Sdf
    m.GetPrim().CreateAttribute("newton:contactGap", Sdf.ValueTypeNames.Float).Set(0.0)
    ma = UsdPhysics.MassAPI(body)
    ma.CreateCenterOfMassAttr(tuple(map(float, off + [0, 0, .03])))
    ma.CreateDiagonalInertiaAttr((1e-3, 1e-3, 3e-4))
    UsdGeom.Xformable(body).AddTranslateOp().Set((0.0, 0.0, 0.5))
    world0 = UsdGeom.Xformable(m.GetPrim()).ComputeLocalToWorldTransform(0)
    p0 = [world0.Transform(tuple(map(float, q))) for q in cube]
    assert G.recentre_mesh_colliders(st) == 1
    assert G.recentre_mesh_colliders(st) == 0                       # idempotent
    w = UsdGeom.Xformable(m.GetPrim()).ComputeLocalToWorldTransform(0)
    p1 = [w.Transform(tuple(map(float, q))) for q in m.GetPointsAttr().Get()]
    assert np.allclose(np.asarray(p0), np.asarray(p1), atol=1e-6)
    with wp.ScopedDevice("cpu"):
        import newton
        b = builder()
        b.add_usd(st, floating=True, mesh_maxhullvert=MESH_MAXHULLVERT)
        b.add_ground_plane()
        model = b.finalize(device="cpu")
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False,
                                             nconmax=200, njmax=600)
        pipe = newton.CollisionPipeline(model)
        cb = pipe.contacts()
        s0, s1, ctl = model.state(), model.state(), model.control()
        for _ in range(600):
            pipe.collide(s0, cb)
            solver.step(s0, s1, ctl, cb, 0.002)
            s0, s1 = s1, s0
        z = float(s0.body_q.numpy()[0][2])
    assert z > 0.3                                                  # rests (body origin 0.5 up)


def test_release_reference_swaps_in_the_release_model():
    """A multi-joint reference is judged on its release block (support, test pose,
    exemptions, static); welded joint names come back, None for a rigid release."""
    ship = {"static": {"gates": {"G4": "excused"}}, "dynamic": {
        "articulated": True, "perjoint": {"release": {
            "movable": ["j_target"], "welded": {"j_1": "stuck"}, "rigid": False,
            "static": {"gates": {"G4": "pass"}},
            "dynamic": {"support": "tabletop", "test_pose": {"quat": [1, 0, 0, 0]}}}}},
        "n_articulations": 2}
    r, w = G.release_reference(ship)
    assert w == ["j_1"] and r["n_articulations"] == 1
    assert r["dynamic"]["support"] == "tabletop" and r["static"]["gates"]["G4"] == "pass"
    ship["dynamic"]["perjoint"]["release"]["rigid"] = True
    r, w = G.release_reference(ship)
    assert w is None and r["n_articulations"] == 0
    plain = {"static": {}, "dynamic": {"support": "floor"}, "n_articulations": 1}
    assert G.release_reference(plain) == (plain, [])


def test_weld_usd_joints_replaces_a_hinge_with_a_fixed_joint():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/A")
    for b in ("/A/body", "/A/lid"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, b).GetPrim())
    j = UsdPhysics.RevoluteJoint.Define(st, "/A/hinge")
    j.CreateBody0Rel().SetTargets(["/A/body"])
    j.CreateBody1Rel().SetTargets(["/A/lid"])
    j.CreateLocalPos0Attr((0.1, 0.0, 0.2))
    assert G.weld_usd_joints(st, ["/A/hinge", "/A/missing"]) == ["/A/hinge"]
    assert not st.GetPrimAtPath("/A/hinge").IsActive()
    f = UsdPhysics.FixedJoint(st.GetPrimAtPath("/A/hinge_release_weld"))
    assert [str(t) for t in f.GetBody1Rel().GetTargets()] == ["/A/lid"]
    assert tuple(f.GetLocalPos0Attr().Get()) == pytest.approx((0.1, 0.0, 0.2))


def test_floor_contacts_ignore_speculative_ones():
    """Newton hands over contacts up to rigid_gap (dist > 0); MuJoCo reports only
    dist <= 0. Only touching floor contacts count."""
    class C:
        geom = np.array([[0, 1], [0, 1], [1, 2], [2, 0]])
        dist = np.array([-0.001, 0.05, -0.002, 0.0])
        friction = np.zeros((4, 5))

    class V:
        ncon = 4
        contact = C()

    class M:
        geom_bodyid = np.array([0, 1, 1])
    assert G._floor_contact_ids(M(), V()) == [0, 3]


def _wheel_usd(path, mesh_child: bool):
    """A welded base and one X-axis hinge whose leaf is a cube centred ON the axis (a
    wheel: CoM lever 0). ``mesh_child``: the set-2 layout, colliders on a welded
    ``<leaf>_m`` child of a geomless joint body; else the collider sits on the joint body."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.CreateNew(str(path))
    a = UsdGeom.Xform.Define(st, "/A").GetPrim()
    st.SetDefaultPrim(a)
    UsdPhysics.ArticulationRootAPI.Apply(a)
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, "/A/base").GetPrim())
    c = UsdGeom.Cube.Define(st, "/A/base/c")
    c.CreateSizeAttr(0.2)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(5.0)
    w = UsdPhysics.FixedJoint.Define(st, "/A/base/weld")
    w.CreateBody1Rel().SetTargets(["/A/base"])
    leaf = UsdGeom.Xform.Define(st, "/A/base/leaf")
    leaf.AddTranslateOp().Set(Gf.Vec3d(0.0, 1.0, 0.0))
    UsdPhysics.RigidBodyAPI.Apply(leaf.GetPrim())
    j = UsdPhysics.RevoluteJoint.Define(st, "/A/base/leaf/j_target")
    j.CreateBody0Rel().SetTargets(["/A/base"])
    j.CreateBody1Rel().SetTargets(["/A/base/leaf"])
    j.CreateAxisAttr("X")
    j.CreateLocalPos0Attr(Gf.Vec3f(0.0, 1.0, 0.0))
    j.CreateLowerLimitAttr(0.0)
    j.CreateUpperLimitAttr(90.0)
    body = "/A/base/leaf"
    if mesh_child:
        body = "/A/base/leaf/leaf_m"
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, body).GetPrim())
        f = UsdPhysics.FixedJoint.Define(st, body + "/weld")
        f.CreateBody0Rel().SetTargets(["/A/base/leaf"])
        f.CreateBody1Rel().SetTargets([body])
    c = UsdGeom.Cube.Define(st, body + "/c")
    c.CreateSizeAttr(0.4)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdPhysics.MassAPI.Apply(c.GetPrim()).CreateMassAttr(2.0)
    st.Save()


@pytest.mark.parametrize("mesh_child", [True, False])
def test_torque_reference_reads_the_leaf_colliders_on_the_m_child(tmp_path, mesh_child):
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    from simsure.core import thresholds as T
    p = tmp_path / "wheel.usda"
    _wheel_usd(p, mesh_child)
    s = G.Sim(p, floating=False, ground=False, device="cpu")
    (R,) = s.hs
    assert s.m.body_names[R["hbody"]].endswith("leaf_m" if mesh_child else "leaf")
    ref = G._torque_ref(s, R)
    spread = float(np.hypot(0.2, 0.2))                 # cube corners about the X axis
    assert ref["leaf_mass_kg"] == pytest.approx(2.0, rel=1e-5)
    assert ref["r_cg"] == pytest.approx(spread, rel=1e-4)
    assert ref["tau_ref"] == pytest.approx(2.0 * T.GRAVITY * spread, rel=1e-4)


def _hull_mesh(st, path, pts):
    import trimesh
    from pxr import UsdGeom, UsdPhysics
    h = trimesh.convex.convex_hull(pts)                   # outward-wound faces
    m = UsdGeom.Mesh.Define(st, path)
    m.CreatePointsAttr([tuple(map(float, p)) for p in h.vertices])
    tri = np.asarray(h.faces)
    m.CreateFaceVertexCountsAttr([3] * len(tri))
    m.CreateFaceVertexIndicesAttr([int(i) for i in tri.ravel()])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    return m


#: a 2 mm thick triangular plate across a cube corner (x + y + z from 0.3 to 0.306):
#: the centre of its local AABB, (0.153, 0.153, 0.153), is 88 mm OUTSIDE it
PLATE = np.array([[0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]], float)
PLATE = np.vstack([PLATE, PLATE + 0.002])
GAP = 0.005


def _plate_and_cube_usd(path):
    """The plate on a welded base; a 60 mm cube on a hinged leaf's welded ``_m`` child
    (the set-2 layout: Newton filters only the jointed parent-child pair), GAP past the
    plate on the side where the plate's AABB centre lies (inside the cube)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    a = UsdGeom.Xform.Define(st, "/A").GetPrim()
    st.SetDefaultPrim(a)
    UsdPhysics.ArticulationRootAPI.Apply(a)
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, "/A/base").GetPrim())
    w = UsdPhysics.FixedJoint.Define(st, "/A/base/weld")
    w.CreateBody1Rel().SetTargets(["/A/base"])
    UsdPhysics.MassAPI.Apply(_hull_mesh(st, "/A/base/plate", PLATE).GetPrim()).CreateMassAttr(1.0)
    n = np.ones(3) / np.sqrt(3.0)
    far = 0.306 / np.sqrt(3.0)                            # the plate's far face, along n
    centre = n * (far + GAP + 0.03 * np.sqrt(3.0))        # the cube's corner GAP past it
    leaf = UsdGeom.Xform.Define(st, "/A/base/leaf")
    leaf.AddTranslateOp().Set(Gf.Vec3d(*map(float, centre)))
    UsdPhysics.RigidBodyAPI.Apply(leaf.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, "/A/base/leaf/leaf_m").GetPrim())
    f = UsdPhysics.FixedJoint.Define(st, "/A/base/leaf/leaf_m/weld")
    f.CreateBody0Rel().SetTargets(["/A/base/leaf"])
    f.CreateBody1Rel().SetTargets(["/A/base/leaf/leaf_m"])
    cube = np.array([[x, y, z] for x in (-.03, .03) for y in (-.03, .03) for z in (-.03, .03)])
    UsdPhysics.MassAPI.Apply(_hull_mesh(st, "/A/base/leaf/leaf_m/cube", cube).GetPrim()) \
        .CreateMassAttr(1.0)
    j = UsdPhysics.RevoluteJoint.Define(st, "/A/base/leaf/j_target")
    j.CreateBody0Rel().SetTargets(["/A/base"])
    j.CreateBody1Rel().SetTargets(["/A/base/leaf"])
    j.CreateAxisAttr("Z")
    j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, centre)))
    for p in ("/A/base/plate", "/A/base/leaf/leaf_m/cube"):
        st.GetPrimAtPath(p).CreateAttribute("newton:contactGap", Sdf.ValueTypeNames.Float).Set(0.0)
    st.Save()
    return st


def test_align_mesh_seeds_keeps_world_geometry_and_seeds_inside(tmp_path):
    pytest.importorskip("pxr")
    from pxr import UsdGeom
    st = _plate_and_cube_usd(tmp_path / "pc.usda")
    m = UsdGeom.Mesh(st.GetPrimAtPath("/A/base/plate"))
    xf = UsdGeom.Xformable(m.GetPrim())

    def world():
        T = xf.ComputeLocalToWorldTransform(0)
        return np.asarray([T.Transform(tuple(map(float, p))) for p in m.GetPointsAttr().Get()])
    w0 = world()
    assert G._seed_depth(np.asarray(m.GetPointsAttr().Get(), float))[0] < -0.08
    G.recentre_mesh_colliders(st)
    assert G.align_mesh_seeds(st) == {"aligned": 1, "still_outside": 0, "skipped_scaled": 0}
    assert G.align_mesh_seeds(st)["aligned"] == 0                     # idempotent
    assert np.allclose(w0, world(), atol=1e-6)
    d, dm = G._seed_depth(np.asarray(m.GetPointsAttr().Get(), float))
    assert d >= G.SEED_MIN_FRAC * dm > 0.0


@pytest.mark.parametrize("align", [True, False])
def test_separated_hulls_read_apart_only_with_an_interior_seed(tmp_path, monkeypatch, align):
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    _plate_and_cube_usd(tmp_path / "pc.usda")
    if not align:
        monkeypatch.setattr(G, "align_mesh_seeds", lambda st: {})
    s = G.Sim(tmp_path / "pc.usda", floating=False, ground=False, device="cpu")
    G._contacts_at(s)
    v = s.view
    deepest = max([-float(v.contact.dist[i]) for i in range(int(v.ncon))] + [0.0])
    assert G._pair_pen_mm(s)[0] == 0.0                    # exact: apart
    if align:
        assert deepest < 1e-4
    else:
        assert deepest > 0.01                             # the phantom contact
