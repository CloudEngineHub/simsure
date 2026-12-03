"""MJCF -> USD for one asset: the writer of SimSure-100K's `model.usdc` + `Textures/`.

    simsure usd <asset_dir> [--out DIR] [--mjcf FILE] [--no-check]

Runs in the Newton env plus `mujoco-usd-converter` (docs/NEWTON.md#writing-the-usd-model).

1. NVIDIA's `mujoco-usd-converter` writes the USD from `sim/fixed_main/model_visual.xml`
   (the model plus visual meshes, written by the dataset's placement script) when present,
   else `sim/fixed_main/model.xml` (a dir with no `sim/fixed_main/`, such as an example:
   the files in the dir itself). The release welds are in that MJCF, so they carry over.
2. `harden` authors what the MJCF means but the converter leaves implicit: parent-child
   contact, raw MuJoCo joint limits, the integrator, masses of unmassed bodies, contype /
   conaffinity exclusions, flat-plate inertia margin.
3. `author_body_inertia` authors every body's mass, inertia, principal axes and CoM from
   the compiled source.
4. Load check (needs `newton`): Newton imports the USD and its MuJoCo model must have the
   source's movable joints, colliders and total mass (within `MASS_TOL`). If MuJoCo's
   inertia check refuses a borderline inertia, the largest moment is balanced and the
   check re-run.

`mujoco-usd-converter` registers the Newton and MuJoCo USD schemas when imported; that only
takes effect before pxr's schema registry is first used, so `convert` in a process that
already opened a USD stage fails ("Cannot find a valid schema ... NewtonSceneAPI"). The CLI
runs it in a fresh process.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

#: relative tolerance on total mass in the load check
MASS_TOL = 0.01
#: what a source body of zero mass gets: UsdPhysics reads mass 0 as "compute from shapes"
MASSLESS_KG = 1e-6
#: relative slack a body's principal inertia keeps inside A + B >= C after `harden`
INERTIA_MARGIN = 1e-5
_INTEGRATORS = {0: "euler", 1: "rk4", 2: "implicit", 3: "implicitfast"}


def source_mjcf(asset_dir: Path) -> Path:
    """The MJCF `convert` reads: `model_visual.xml` (with visual meshes) if present, else
    `model.xml`, in `sim/fixed_main/` of an exported asset, else in ``asset_dir`` itself
    (`verify.newton.verify.model_dir`: the examples' layout)."""
    from simsure.verify.newton.verify import model_dir
    fm = model_dir(asset_dir)
    vis = fm / "model_visual.xml"
    return vis if vis.is_file() else fm / "model.xml"


def to_usd(mjcf: Path, out_dir: Path) -> Path:
    """`mujoco-usd-converter` -> `<out_dir>/<name>.usdc` (+ `Textures/`); returns the file."""
    import mujoco_usd_converter as C
    import usdex.core
    # warnings and errors only, as the converter's own CLI without --verbose (no
    # "Status: ..." line per file it writes)
    if not usdex.core.isDiagnosticsDelegateActive():
        usdex.core.activateDiagnosticsDelegate()
    usdex.core.setDiagnosticsLevel(usdex.core.DiagnosticsLevel.eWarning)
    out_dir.mkdir(parents=True, exist_ok=True)
    return Path(C.Converter(layer_structure=False).convert(str(mjcf), str(out_dir)).path)


def harden(usd: Path, source) -> list[str]:
    """Author, in the USD, what our MJCF means but the converter leaves implicit.

    * ``physics:collisionEnabled = true`` on every joint when the source disables
      `filterparent`: UsdPhysics' default (false) filters parent-child contact, so a
      door would pass through its own carcass in Newton and PhysX alike.
    * ``mjc:option:integrator``: the converter does not author MuJoCo's default (Euler),
      and Newton's own default is implicitfast.
    * joint-limit softness: the converter writes ``newton:limitStiffness`` /
      ``limitDamping = -inf`` on every joint, Newton's "engine default" sentinel, which
      prices limits at Newton's ``limit_ke = 1e4`` (a fridge door at 3x its gravity torque
      swung to 1.74x its range, plain MuJoCo 1.08x). The sentinels are removed and
      ``mjc:solreflimit``/``solimplimit`` authored with the source's values, so Newton
      uses MuJoCo's limits raw.
    * masses of bodies the converter left unmassed (`bake_missing_mass`), flat-plate
      inertia margin (`widen_flat_inertia`).
    * collider exclusions: the source's contype/conaffinity masks as
      ``physics:filteredPairs`` (`filter_bitmask_pairs`).
    Returns what was changed."""
    import mujoco
    from pxr import Sdf, Usd, UsdPhysics, Vt
    st = Usd.Stage.Open(str(usd))
    done = []
    if source.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT:
        n = 0
        for p in st.Traverse():
            if p.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(p).CreateCollisionEnabledAttr().Set(True)
                n += 1
        done.append(f"collisionEnabled=true on {n} joints (source filterparent disabled)")
    hs = [j for j in range(source.njnt) if int(source.jnt_type[j]) in (2, 3)]   # slide, hinge
    if hs:
        names = {mujoco.mj_id2name(source, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in hs}
        ref0, imp0 = source.jnt_solref[hs[0]], source.jnt_solimp[hs[0]]
        n = 0
        for p in st.Traverse():
            if not (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)):
                continue
            # exact name first; else the longest source name the prim name ends with at a
            # word boundary (`j11` must not take `j1`'s limits)
            nm = p.GetName()
            j = names.get(nm)
            if j is None:
                hits = [k for k in names if k and nm.endswith("_" + k)]
                j = names[max(hits, key=len)] if hits else None
            ref = source.jnt_solref[j] if j is not None else ref0
            imp = source.jnt_solimp[j] if j is not None else imp0
            p.CreateAttribute("mjc:solreflimit", Sdf.ValueTypeNames.DoubleArray,
                              custom=False).Set(Vt.DoubleArray([float(x) for x in ref]))
            p.CreateAttribute("mjc:solimplimit", Sdf.ValueTypeNames.DoubleArray,
                              custom=False).Set(Vt.DoubleArray([float(x) for x in imp]))
            for a in ("newton:limitStiffness", "newton:limitDamping"):
                if p.GetAttribute(a):
                    p.RemoveProperty(a)
            n += 1
        done.append(f"mjc:solreflimit/solimplimit authored on {n} joints (raw MuJoCo limits)")
    n_bake, n_tiny, n_unmatched = bake_missing_mass(st, source)
    if n_bake or n_unmatched:
        done.append(f"MassAPI from the compiled source on {n_bake} bodies the converter left "
                    f"unmassed ({n_tiny} massless -> {MASSLESS_KG:g} kg; {n_unmatched} unmatched)")
    n_in = widen_flat_inertia(st)
    if n_in:
        done.append(f"diagonalInertia: {n_in} bodies on the A + B >= C bound moved inside it "
                    f"by {INERTIA_MARGIN:g} (float32 rounding broke Newton's compile)")
    n_pairs = filter_bitmask_pairs(st, source)
    if n_pairs:
        done.append(f"physics:filteredPairs: {n_pairs} collider pairs the source excludes by "
                    f"contype/conaffinity")
    tok = _INTEGRATORS.get(int(source.opt.integrator))
    for p in st.Traverse():
        if p.IsA(UsdPhysics.Scene) and tok:
            a = p.GetAttribute("mjc:option:integrator") or p.CreateAttribute(
                "mjc:option:integrator", Sdf.ValueTypeNames.Token, custom=False)
            a.Set(tok)
            done.append(f"mjc:option:integrator={tok} on {p.GetPath()}")
    st.GetRootLayer().Save()
    return done


def bake_missing_mass(st, source) -> tuple[int, int, int]:
    """The converter authors MassAPI only for an explicit `<inertial>` or a body whose mass
    comes from non-colliding geoms; any other body's mass is left for the importer to
    accumulate from its shapes. A welded body of density-0 visual geoms (mass 0 in MuJoCo)
    then got 7.25 kg in Newton, and a body whose mass sat in a dropped geom lost it. So every
    rigid body with no authored mass gets the compiled source mass, CoM and principal
    inertia, as the converter's own `bake_body_mass` writes them. Matched by prim name, then
    display name. Returns (baked, of those massless, unmatched bodies)."""
    import mujoco
    from pxr import Gf, UsdPhysics
    names = {}
    for b in range(1, source.nbody):
        nm = mujoco.mj_id2name(source, mujoco.mjtObj.mjOBJ_BODY, b)
        if nm:
            names[nm] = b
    n = tiny = miss = 0
    for p in st.Traverse():
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        ma = UsdPhysics.MassAPI(p)
        m0 = ma.GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
        if m0:
            continue
        b = names.get(p.GetName())
        if b is None:
            import usdex.core               # installed with mujoco-usd-converter
            b = names.get(usdex.core.getDisplayName(p) or "")
        if b is None:
            miss += 1
            continue
        mass = float(source.body_mass[b])
        inertia = [float(x) for x in source.body_inertia[b]]
        if mass <= 0:
            mass, inertia, tiny = MASSLESS_KG, [MASSLESS_KG * 1e-6] * 3, tiny + 1
        ma = UsdPhysics.MassAPI.Apply(p)
        ma.CreateMassAttr().Set(mass)
        ma.CreateCenterOfMassAttr().Set(Gf.Vec3f(*[float(x) for x in source.body_ipos[b]]))
        q = source.body_iquat[b]
        ma.CreatePrincipalAxesAttr().Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]),
                                                   float(q[3])).GetNormalized())
        ma.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*inertia))
        n += 1
    return n, tiny, miss


def widen_flat_inertia(st) -> int:
    """A flat plate's inertia sits on the bound (Iz = Ix + Iy). The USD stores it as float3
    + a quatf frame, and Newton's MuJoCo compile then reads A + B a few ulp below C and
    refuses the model. Raise the two smaller moments so A + B = C (1 + margin): a 1e-5
    relative change. Returns bodies changed."""
    from pxr import Gf, UsdPhysics
    n = 0
    for p in st.Traverse():
        if not p.HasAPI(UsdPhysics.MassAPI):
            continue
        a = UsdPhysics.MassAPI(p).GetDiagonalInertiaAttr()
        v = a.Get() if a else None
        if v is None or not any(v):
            continue
        I = [float(x) for x in v]
        order = sorted(range(3), key=lambda i: I[i])
        lo, mid, hi = (I[i] for i in order)
        need = hi * (1 + INERTIA_MARGIN) - (lo + mid)
        if hi <= 0 or need <= 0:
            continue
        # split the shortfall over the two smaller moments in proportion (a zero moment
        # of a thin rod takes it all on the other)
        tot = lo + mid
        for i, x in zip(order[:2], (lo, mid)):
            I[i] = x + need * (x / tot if tot > 0 else 0.5)
        a.Set(Gf.Vec3f(*I))
        n += 1
    return n


def filter_bitmask_pairs(st, source) -> int:
    """Author `physics:filteredPairs` for every collider pair on two bodies that the source
    keeps apart with contype/conaffinity bits; returns the pair count. USD has no bitmasks
    and the converter writes none, so without this they collide on import (a globe's leaf
    sat in 81 contacts at rest and never moved). Prims are found by name: the converter
    names a collider prim after its MJCF geom."""
    import mujoco
    from pxr import UsdPhysics
    vis = (source.geom_contype == 0) & (source.geom_conaffinity == 0)
    cols = [g for g in range(source.ngeom) if not vis[g]]
    by_name = {p.GetName(): p for p in st.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    groups: dict[tuple, list[int]] = {}
    for g in cols:
        key = (int(source.geom_bodyid[g]), int(source.geom_contype[g]),
               int(source.geom_conaffinity[g]))
        groups.setdefault(key, []).append(g)
    keys = sorted(groups)
    n = 0
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] == b[0] or (a[1] & b[2]) or (b[1] & a[2]):
                continue                         # same body never collides; or they do
            targets = [by_name[nm].GetPath() for g in groups[b]
                       if (nm := mujoco.mj_id2name(source, mujoco.mjtObj.mjOBJ_GEOM, g))
                       in by_name]
            if not targets:
                continue
            for g in groups[a]:
                nm = mujoco.mj_id2name(source, mujoco.mjtObj.mjOBJ_GEOM, g)
                if nm not in by_name:
                    continue
                rel = UsdPhysics.FilteredPairsAPI.Apply(by_name[nm]).GetFilteredPairsRel()
                for t in targets:
                    rel.AddTarget(t)
                n += len(targets)
    return n


def author_body_inertia(usd: Path, src, balance: bool = False) -> str:
    """Author each rigid body's mass properties from the source MjModel (mass, principal
    inertia + axes, CoM, in the body frame) on its `RigidBodyAPI` prim. The converter
    writes per-collider masses only, so Newton would derive a body's inertia from its hulls
    (>5 % off on 7 of 97 assets checked); the body-level values are the ones the source
    compiles and the verifier gated. `balance`: MuJoCo's balanceinertia, the largest moment
    clipped to the sum of the other two (a borderline inertia float32 pushed past it)."""
    import mujoco
    from pxr import Gf, Usd, UsdPhysics
    st = Usd.Stage.Open(str(usd))
    names = {mujoco.mj_id2name(src, mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(1, src.nbody)}
    n = 0
    for p in st.Traverse():
        b = names.get(p.GetName())
        if b is None or not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        m = UsdPhysics.MassAPI.Apply(p)
        mass, I = float(src.body_mass[b]), [float(x) for x in src.body_inertia[b]]
        if mass <= 0:
            # UsdPhysics reads mass 0 as "compute from shapes": keep `bake_missing_mass`'s
            # stand-in for a massless body, as the released USD models have it
            mass, I = MASSLESS_KG, [MASSLESS_KG * 1e-6] * 3
        m.CreateMassAttr().Set(mass)
        if balance:
            k = max(range(3), key=lambda i: I[i])
            I[k] = min(I[k], (sum(I) - I[k]) * (1 - 1e-6))
        m.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*I))
        w, x, y, z = (float(v) for v in src.body_iquat[b])
        m.CreatePrincipalAxesAttr().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        m.CreateCenterOfMassAttr().Set(Gf.Vec3f(*[float(v) for v in src.body_ipos[b]]))
        n += 1
    st.GetRootLayer().Save()
    return (f"body mass/inertia/axes/com authored from the source on {n} bodies"
            + (" (largest principal moment balanced to A+B>=C)" if balance else ""))


def _key(m) -> dict:
    """What the load check compares: movable joints by type, colliders, total mass."""
    import mujoco
    vis = (m.geom_contype == 0) & (m.geom_conaffinity == 0)
    movable = [int(t) for t in m.jnt_type if int(t) != int(mujoco.mjtJoint.mjJNT_FREE)]
    return {"joints": sorted(movable), "colliders": int((~vis).sum()),
            "mass_kg": float(m.body_subtreemass[0])}


_SVD_PATCHED = False


def _patch_newton_mesh_svd() -> None:
    """Newton 1.7.0 `_make_nonplanar_mujoco_mesh` (SolverMuJoCo, every mesh shape) runs
    `np.linalg.svd(centered, full_matrices=True)` on the N x 3 vertex array: an N x N `u`
    it never uses (250k vertices -> 469 GiB). `full_matrices=False` gives the same singular
    values and the same 3 x 3 `vh` for N >= 3 (the function rejects N < 3)."""
    global _SVD_PATCHED
    if _SVD_PATCHED:
        return
    import numpy as np
    from newton._src.solvers.mujoco import solver_mujoco as SM
    orig = SM._make_nonplanar_mujoco_mesh

    # TODO(hack): wraps a private Newton function to drop full_matrices=True — Newton 1.7.0
    # allocates an unused N x N SVD factor per mesh (OOM on big meshes) — the real fix is
    # full_matrices=False upstream in newton/_src/solvers/mujoco/solver_mujoco.py — remove
    # once constraints/newton.txt pins a Newton release with that fix.
    def thin(vertices, indices, maxhullvert, *a, **k):
        svd = np.linalg.svd
        np.linalg.svd = lambda m, full_matrices=True, **kw: svd(m, full_matrices=False, **kw)
        try:
            return orig(vertices, indices, maxhullvert, *a, **k)
        finally:
            np.linalg.svd = svd
    SM._make_nonplanar_mujoco_mesh = thin
    _SVD_PATCHED = True


def newton_load(usd: Path, **solver_kw):
    """(Newton model, SolverMuJoCo on C MuJoCo) for `usd`, on the CPU: a compile check of
    the USD, not a simulation (the verifier steps MuJoCo-Warp; `verify.newton`)."""
    import newton
    import warp as wp

    from simsure.verify.newton.roundtrip import MESH_MAXHULLVERT, builder, finalize
    _patch_newton_mesh_svd()
    with wp.ScopedDevice("cpu"):
        b = builder()
        b.add_usd(str(usd), mesh_maxhullvert=MESH_MAXHULLVERT)
        model = finalize(b, "cpu")
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True,
                                             skip_visual_only_geoms=False, **solver_kw)
    return model, solver


def convert(asset_dir: str | Path, out: str | Path | None = None, mjcf: str | Path | None = None,
            check: bool = True) -> dict:
    """Write `<out>/model.usdc` + `<out>/Textures/` for one asset (default `out`: the asset
    dir). Returns the record: what `harden` changed, the load check and timings. Existing
    `model.usdc` / `Textures/` in `out` are replaced only after the new ones are complete."""
    import mujoco
    asset_dir = Path(asset_dir)
    out = Path(out) if out is not None else asset_dir
    mx = Path(mjcf) if mjcf is not None else source_mjcf(asset_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".usd_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.time()
    try:
        usd = to_usd(mx, tmp)
        src = mujoco.MjModel.from_xml_path(str(mx))
        hardened = harden(usd, src)
        usdc = tmp / "model.usdc"
        usd.rename(usdc)
        t_usd = time.time() - t0
        # The converter writes per-collider mass only; Newton would derive each body's
        # inertia from the hulls, so the source body's own mass properties are always
        # authored. If float32 rounding of a borderline inertia then fails MuJoCo's inertia
        # check, it is balanced.
        hardened.append(author_body_inertia(usdc, src))
        rec = {"mjcf": str(mx), "hardened": hardened}
        if check:
            rec.update(_check(usdc, src, hardened))
        for name in ("model.usdc", "Textures"):
            dst = out / name
            if dst.is_dir():
                shutil.rmtree(dst)
            elif dst.exists():
                dst.unlink()
            if (tmp / name).exists():
                os.replace(tmp / name, dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    tex = out / "Textures"
    files = [out / "model.usdc", *(f for f in tex.rglob("*") if f.is_file())] if tex.is_dir() \
        else [out / "model.usdc"]
    rec.update({"usd": str(out / "model.usdc"), "seconds_usd": round(t_usd, 2),
                "seconds": round(time.time() - t0, 2),
                "bytes": sum(f.stat().st_size for f in files)})
    return rec


def _check(usdc: Path, src, hardened: list[str]) -> dict:
    """Newton's load check (see the module doc); appends a balance step to `hardened` when
    MuJoCo's inertia check needs it."""
    import mujoco
    import newton
    integ = _INTEGRATORS[int(src.opt.integrator)]
    mccd = not (src.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD)

    def run():
        model, solver = newton_load(usdc, integrator=integ, enable_multiccd=mccd)
        a, b = _key(src), _key(solver.mj_model)
        # colliders as Newton imported them (shape flag COLLIDE_SHAPES): its MuJoCo model
        # zeroes the contact masks of static shapes nothing else can touch (an asset loaded
        # alone, no free joint), so contype/conaffinity undercount there
        flags = model.shape_flags.numpy()
        b["colliders"] = int(((flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0).sum())
        bad = []
        if a["joints"] != b["joints"]:
            bad.append(f"joints {a['joints']} -> {b['joints']}")
        if a["colliders"] != b["colliders"]:
            bad.append(f"colliders {a['colliders']} -> {b['colliders']}")
        if abs(a["mass_kg"] - b["mass_kg"]) > MASS_TOL * max(a["mass_kg"], 1e-9):
            bad.append(f"mass {a['mass_kg']:.6g} -> {b['mass_kg']:.6g}")
        return a, b, bad

    try:
        a, b, bad = run()
    except ValueError as e:
        if "inertia must satisfy" not in str(e):
            raise
        hardened.append(author_body_inertia(usdc, src, balance=True))
        a, b, bad = run()
    return {"source": a, "newton": b, "load_ok": not bad, "load_problems": bad}
