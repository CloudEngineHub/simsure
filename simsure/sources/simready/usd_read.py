"""One SimReady package -> a plain-Python model: bodies, meshes, joints, mass, friction.

A package is `<name>/{simready_usd/<root>.usd, simready_usd/payloads/..., .metadata/...}`.
The root USD carries three engine variant sets on its default prim (`PhysX`, `MuJoCo`,
`Newton`; PhysX is the one enabled as released). We read it with MuJoCo = Enabled and
the other two Disabled: that is the payload NVIDIA provides for MuJoCo, and the gates run
in MuJoCo.

What the MuJoCo variant declares (e.g. `appliance_dishwasher_a01`):

* every mesh is its own collider, `physics:approximation = convexHull` (`MjcCollisionAPI`,
  `mjc:inertia = convex`): one hull per mesh, which MuJoCo makes of any mesh geom;
* masses on the mesh (`PhysicsMassAPI`: mass, centre of mass, diagonal inertia, principal
  axes) and, for some bodies, again on the body prim; the bound physics material carries
  density, static/dynamic friction and restitution;
* joints are plain `UsdPhysics` (revolute limits in degrees, prismatic in stage units),
  `body0`/`body1` pointing at a mesh under the rigid body, a frame `localPos/localRot`
  in that target prim's frame, and an axis token (`X`/`Y`/`Z`) in the joint frame;
* joint damping only as a `UsdPhysics` drive with no target (`drive:<angular|linear>:
  physics:damping`); `physxJoint:jointFriction` exists only in the PhysX variant.

Instanced meshes (`instanceable = true`) are instance proxies, so every traversal here
passes `Usd.TraverseInstanceProxies`; a plain `Traverse()` sees no mesh at all.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

#: the engine variant we read, and the ones switched off
ENGINE = "MuJoCo"
OTHER_ENGINES = ("PhysX", "Newton")


class ReadError(ValueError):
    """The package cannot be read into a model (no root USD, no mesh, a bad joint)."""

    def __init__(self, kind: str, msg: str):
        super().__init__(f"{kind}: {msg}")
        self.kind = kind


@dataclass
class Mesh:
    path: str
    body: str                       # owning rigid body prim path ('' = the root unit)
    T_world: list                   # 4x4, stage units, may carry scale
    verts: np.ndarray = field(repr=False)      # (n, 3) in the mesh prim's local frame
    faces: np.ndarray = field(repr=False)      # (m, 3) triangles
    collider: bool = False
    visual: bool = True             # False: a guide-purpose collider, never drawn
    approximation: str | None = None
    mass: float | None = None       # PhysicsMassAPI on the mesh
    com: list | None = None
    diag_inertia: list | None = None
    principal_axes: list | None = None  # quat (w, x, y, z)
    density: float | None = None    # bound physics material
    friction: float | None = None   # dynamic friction
    static_friction: float | None = None
    restitution: float | None = None
    visual_material: str | None = None
    physics_material: str | None = None


@dataclass
class Body:
    path: str
    T_world: list
    mass: float | None = None
    com: list | None = None
    diag_inertia: list | None = None
    principal_axes: list | None = None
    kinematic: bool = False
    density: float | None = None    # body MassAPI: for its colliders without their own


@dataclass
class Joint:
    path: str
    type: str                       # revolute | prismatic | fixed | <other usd type>
    body0: str                      # rigid body path ('' = world)
    body1: str
    pos_world: list                 # joint frame origin, stage units
    axis_world: list | None         # unit axis, world frame (None for fixed)
    lower: float | None             # radians (revolute) / stage units (prismatic)
    upper: float | None
    damping: float | None = None    # per radian (revolute) / per stage unit (prismatic)
    stiffness: float | None = None
    enabled: bool = True
    exclude_from_articulation: bool = False
    #: physics:collisionEnabled; UsdPhysics default False = the two bodies never collide
    collision_enabled: bool = False
    notes: list = field(default_factory=list)


@dataclass
class Package:
    name: str
    root_usd: str
    meters_per_unit: float
    up_axis: str
    bodies: list
    meshes: list
    joints: list
    semantics: dict
    metadata: dict
    notes: list
    #: body pairs that must not collide (physics:filteredPairs, mapped to owner bodies)
    filtered_pairs: list = field(default_factory=list)


def root_usd(pkg: Path) -> Path:
    """The package's root USD: `.metadata/com.nvidia.simready.root_usds.json`, else the
    single `simready_usd/*.usd*`."""
    f = pkg / ".metadata" / "com.nvidia.simready.root_usds.json"
    try:
        entries = json.loads(f.read_text()).get("entries") or []
    except (OSError, ValueError, AttributeError):
        entries = []
    if len(entries) == 1 and (pkg / entries[0]).is_file():
        return pkg / entries[0]
    cands = sorted(p for p in (pkg / "simready_usd").glob("*.usd*") if p.is_file())
    if len(cands) != 1:
        raise ReadError("no_root_usd", f"{pkg}: {len(entries)} root entries, {len(cands)} candidates")
    return cands[0]


def open_stage(usd: Path, engine: str = ENGINE):
    """The stage with `engine` Enabled and the other engine variants Disabled. A package
    without that variant set is opened as is (recorded by the caller)."""
    from pxr import Usd
    st = Usd.Stage.Open(str(usd), Usd.Stage.LoadAll)
    if st is None:
        raise ReadError("does_not_open", str(usd))
    dp = st.GetDefaultPrim()
    if not dp:
        raise ReadError("no_default_prim", str(usd))
    vs = dp.GetVariantSets()
    names = set(vs.GetNames())
    for n in names:
        want = "Enabled" if n == engine else "Disabled"
        v = vs.GetVariantSet(n)
        if want in v.GetVariantNames():
            v.SetVariantSelection(want)
    return st, engine in names


def _m4(gf) -> np.ndarray:
    """Gf.Matrix4d (row-vector convention) -> numpy 4x4 acting on column vectors."""
    return np.array(gf, dtype=float).T


def _quat(q) -> np.ndarray:
    """Gf.Quat -> 3x3 rotation."""
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _get(prim, name):
    a = prim.GetAttribute(name)
    return a.Get() if a and a.HasAuthoredValue() else None


def _num(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _triangulate(counts, idx) -> np.ndarray:
    tris, k = [], 0
    for c in counts:
        for i in range(1, c - 1):
            tris.append((idx[k], idx[k + i], idx[k + i + 1]))
        k += c
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def _material_names(prim) -> tuple[str | None, object | None]:
    """(visual material name, bound physics material prim)."""
    from pxr import UsdShade
    api = UsdShade.MaterialBindingAPI(prim)
    vis = api.ComputeBoundMaterial()[0]
    phys = api.ComputeBoundMaterial("physics")[0]
    return (vis.GetPrim().GetName() if vis else None), (phys.GetPrim() if phys else None)


def _owner(prim, bodies: set[str]) -> str:
    p = prim
    while p and p.GetPath().pathString != "/":
        if p.GetPath().pathString in bodies:
            return p.GetPath().pathString
        p = p.GetParent()
    return ""


def read(pkg: str | Path, engine: str = ENGINE) -> Package:
    from pxr import Usd, UsdGeom, UsdPhysics
    pkg = Path(pkg)
    usd = root_usd(pkg)
    st, has_engine = open_stage(usd, engine)
    notes = [] if has_engine else [f"no {engine} variant set: read the stage as published"]
    mpu = float(UsdGeom.GetStageMetersPerUnit(st))
    up = str(UsdGeom.GetStageUpAxis(st))
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    prims = list(st.Traverse(Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)))

    body_prims = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    bodies, body_set = [], {p.GetPath().pathString for p in body_prims}
    for p in body_prims:
        rb = UsdPhysics.RigidBodyAPI(p)
        if rb.GetRigidBodyEnabledAttr().Get() is False:
            notes.append(f"rigid body disabled: {p.GetPath()}")
        b = Body(p.GetPath().pathString, _m4(xc.GetLocalToWorldTransform(p)).tolist(),
                 kinematic=bool(rb.GetKinematicEnabledAttr().Get()))
        if p.HasAPI(UsdPhysics.MassAPI):
            _mass_into(b, UsdPhysics.MassAPI(p))
        bodies.append(b)
    body_by_path = {b.path: b for b in bodies}

    meshes = []
    for p in prims:
        if not p.IsA(UsdGeom.Mesh):
            continue
        im = UsdGeom.Imageable(p)
        # Visibility and purpose are rendering only: an invisible or guide mesh with
        # CollisionAPI still collides in every engine. Palatial authors every collider
        # that way (invisible + guide); such a mesh is a collider and never a visual.
        guide = (im.ComputeVisibility() == UsdGeom.Tokens.invisible
                 or im.ComputePurpose() == UsdGeom.Tokens.guide)
        if guide and not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        g = UsdGeom.Mesh(p)
        pts, cnt, idx = (g.GetPointsAttr().Get(), g.GetFaceVertexCountsAttr().Get(),
                         g.GetFaceVertexIndicesAttr().Get())
        if not pts or not cnt or not idx:
            continue
        m = Mesh(path=p.GetPath().pathString, body=_owner(p, body_set),
                 T_world=_m4(xc.GetLocalToWorldTransform(p)).tolist(),
                 verts=np.asarray(pts, dtype=float), faces=_triangulate(list(cnt), list(idx)),
                 visual=not guide)
        if p.HasAPI(UsdPhysics.CollisionAPI):
            en = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            m.collider = en is not False
            m.approximation = _get(p, "physics:approximation")
        if p.HasAPI(UsdPhysics.MassAPI):
            _mass_into(m, UsdPhysics.MassAPI(p))
        vis, phys = _material_names(p)
        m.visual_material = vis
        if phys is not None:
            m.physics_material = phys.GetName()
            pm = UsdPhysics.MaterialAPI(phys)
            m.friction = _num(pm.GetDynamicFrictionAttr().Get())
            m.static_friction = _num(pm.GetStaticFrictionAttr().Get())
            m.restitution = _num(pm.GetRestitutionAttr().Get())
        # UsdPhysics density precedence: the collider's own MassAPI, then its body's
        # MassAPI, then the bound physics material
        if not m.density:
            bd = body_by_path.get(m.body)
            m.density = (bd.density if bd is not None and bd.density else None) or (
                _num(UsdPhysics.MaterialAPI(phys).GetDensityAttr().Get())
                if phys is not None else None)
        meshes.append(m)
    if not meshes:
        raise ReadError("no_mesh", f"{usd}: no visible mesh")

    joints = [_joint(p, xc, body_set) for p in prims if p.IsA(UsdPhysics.Joint)]
    filtered = set()
    for p in prims:
        if not p.HasAPI(UsdPhysics.FilteredPairsAPI):
            continue
        a = _owner(p, body_set)
        for tgt in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets():
            tp = st.GetPrimAtPath(tgt)
            b = _owner(tp, body_set) if tp else ""
            if a and b and a != b:
                filtered.add(tuple(sorted((a, b))))
    sem = {}
    for p in prims:
        for s in p.GetAppliedSchemas():
            if s.startswith("SemanticsLabelsAPI:"):
                k = s.split(":", 1)[1]
                v = _get(p, f"semantics:labels:{k}")
                if v and k not in sem:
                    sem[k] = [str(x) for x in v]
    return Package(name=pkg.name, root_usd=str(usd), meters_per_unit=mpu, up_axis=up,
                   bodies=bodies, meshes=meshes, joints=joints, semantics=sem,
                   metadata=_metadata(pkg, st), notes=notes,
                   filtered_pairs=sorted(filtered))


def _mass_into(o, api) -> None:
    o.mass = _num(api.GetMassAttr().Get())
    if o.mass is not None and o.mass <= 0:
        o.mass = None                               # UsdPhysics: <= 0 means "derive"
    if api.GetCenterOfMassAttr().HasAuthoredValue():
        o.com = list(map(float, api.GetCenterOfMassAttr().Get()))
    if api.GetDiagonalInertiaAttr().HasAuthoredValue():
        d = list(map(float, api.GetDiagonalInertiaAttr().Get()))
        o.diag_inertia = d if any(x > 0 for x in d) else None
    if api.GetPrincipalAxesAttr().HasAuthoredValue():
        q = api.GetPrincipalAxesAttr().Get()
        o.principal_axes = [float(q.GetReal()), *map(float, q.GetImaginary())]
    if hasattr(o, "density"):
        d = _num(api.GetDensityAttr().Get())
        if d and d > 0:
            o.density = d


_AXIS = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}


def _joint(p, xc, body_set: set[str]) -> Joint:
    from pxr import UsdPhysics
    j = UsdPhysics.Joint(p)
    st = p.GetStage()

    def side(rel):
        t = rel.GetTargets()
        if not t:
            return "", np.eye(4)
        tp = st.GetPrimAtPath(t[0])
        return _owner(tp, body_set) if tp else "", (
            _m4(xc.GetLocalToWorldTransform(tp)) if tp else np.eye(4))

    b0, T0 = side(j.GetBody0Rel())
    b1, T1 = side(j.GetBody1Rel())
    lp0 = np.asarray(j.GetLocalPos0Attr().Get() or (0, 0, 0), float)
    lr0 = j.GetLocalRot0Attr().Get()
    # the joint frame in world, from the body0 side (body1's is the same frame at rest
    # when the asset is assembled; a mismatch is recorded, not repaired)
    pos = (T0 @ np.r_[lp0, 1.0])[:3]
    R0 = T0[:3, :3]
    S = np.linalg.norm(R0, axis=0)
    R0n = R0 / np.where(S > 0, S, 1.0)
    Rj = R0n @ (_quat(lr0) if lr0 is not None else np.eye(3))
    notes = []
    lp1 = np.asarray(j.GetLocalPos1Attr().Get() or (0, 0, 0), float)
    pos1 = (T1 @ np.r_[lp1, 1.0])[:3]
    if np.linalg.norm(pos1 - pos) > 1e-3 * max(1.0, np.linalg.norm(pos)):
        notes.append(f"frames disagree by {np.linalg.norm(pos1 - pos):.4g} stage units")
    kind = p.GetTypeName()
    typ = {"PhysicsRevoluteJoint": "revolute", "PhysicsPrismaticJoint": "prismatic",
           "PhysicsFixedJoint": "fixed"}.get(kind, kind)
    axis = lo = hi = damp = stiff = None
    if typ in ("revolute", "prismatic"):
        tok = str(_get(p, "physics:axis") or "X")
        axis = (Rj @ _AXIS.get(tok, _AXIS["X"])).tolist()
        lo, hi = _num(_get(p, "physics:lowerLimit")), _num(_get(p, "physics:upperLimit"))
        dname = "angular" if typ == "revolute" else "linear"
        damp = _num(_get(p, f"drive:{dname}:physics:damping"))
        stiff = _num(_get(p, f"drive:{dname}:physics:stiffness"))
        if typ == "revolute":
            # UsdPhysics: angles in degrees, angular drive gains per degree
            lo = None if lo is None else np.deg2rad(lo)
            hi = None if hi is None else np.deg2rad(hi)
            damp = None if damp is None else damp * 180.0 / np.pi
            stiff = None if stiff is None else stiff * 180.0 / np.pi
    en = _get(p, "physics:jointEnabled")
    return Joint(path=p.GetPath().pathString, type=typ, body0=b0, body1=b1,
                 pos_world=pos.tolist(), axis_world=axis, lower=lo, upper=hi,
                 damping=damp, stiffness=stiff, enabled=en is not False,
                 exclude_from_articulation=bool(_get(p, "physics:excludeFromArticulation")),
                 collision_enabled=bool(_get(p, "physics:collisionEnabled")),
                 notes=notes)


def _metadata(pkg: Path, st) -> dict:
    out = {}
    f = pkg / "com.nvidia.simready.packaging.json"
    try:
        out["packaging"] = json.loads(f.read_text())
    except (OSError, ValueError):
        pass
    lic = pkg / ".metadata" / "LICENSE.txt"
    if lic.is_file():
        # the CC legal code opens with its title line ("Attribution 4.0 International")
        first = next((l.strip() for l in lic.read_text(errors="replace").splitlines()
                      if l.strip()), "")
        out["license"] = first[:120]
    cld = st.GetRootLayer().customLayerData or {}
    sm = cld.get("SimReady_Metadata") or {}
    for k in ("asset_type", "asset_name", "profile", "uuid"):
        if k in cld or k in sm:
            out[k] = cld.get(k, sm.get(k))
    val = (sm.get("validation") or {})
    if val:
        feats = {}
        for _, day in sorted((val.get("validated_features") or {}).items()):
            for fid, r in day.items():
                feats[fid] = bool(r.get("passed"))
        out["validation"] = {"profile": val.get("profile"),
                             "profile_version": val.get("profile_version"),
                             "features": feats}
    return out


def summary(p: Package) -> dict:
    """A JSON-able digest (no vertex arrays)."""
    ms = []
    for m in p.meshes:
        d = asdict(m)
        d.pop("verts"), d.pop("faces")
        d["n_verts"], d["n_faces"] = len(m.verts), len(m.faces)
        ms.append(d)
    return {"name": p.name, "root_usd": p.root_usd, "meters_per_unit": p.meters_per_unit,
            "up_axis": p.up_axis, "bodies": [asdict(b) for b in p.bodies], "meshes": ms,
            "joints": [asdict(j) for j in p.joints], "semantics": p.semantics,
            "metadata": p.metadata, "notes": p.notes}
