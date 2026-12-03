"""GRScenes `instance.usd` -> the staged source layout the PhysXVerse converter reads.

The converter's input contract is three things in one directory (`sources.physxverse.fetch`
writes them, `refine.convert.build.Converter` reads them):

    <oid>.json     finaljson: object_name, category, dimension, parts[]
    <oid>.urdf     the link/joint graph, meshes named `partobj/<pid>/<pid>.obj`
    partobj/<pid>/<pid>.obj

Emitting exactly that is what lets GRScenes run the existing ladder and gate battery
instead of a second pipeline. Nothing in the converter is changed by this module.

Four conventions have to be bridged, and three of them are silent: they produce a
model that builds, runs and reports a plausible wrong number.

1. **The geometry is Z-up; every stage declares `upAxis = Y`.** Measured, not
   assumed, and measured by part role rather than by shape: over 150 objects
   (world-frame joint axes) 111 of 114 prismatic slides are
   horizontal if Z is up. Nothing in a furniture library slides vertically. The
   slides split X 74 / Y 37, so this rules Z in without ruling X or Y out. The
   decisive evidence is that the release's own metric sizes are only sensible with Z up (desk
   75 cm, microwave 27 cm, chair 81 cm, plate 1.7 cm thick, door 2.80 m) and that
   staged this way all 24 sampled objects render upright, which a wrong up axis does
   not.
   `Converter.compute_frame` takes `up = +Y` unconditionally (right for PhysXVerse),
   so a GRScenes object staged verbatim is laid on its side
   before a single gate runs, and G1 then charges the fall to the asset. So the mesh,
   the pivots and the joint axes are all rotated by `RX_M90` here, and what is staged
   is genuinely Y-up. See `UP_AXIS_EVIDENCE` for what is explicitly not evidence: the
   tallest axis, the stack direction and the hinge axis all fail to discriminate.

2. **`localRot0` rotates the joint axis, and it is never identity.** The axis attribute
   is a token (`X`, `Y`, `Z`) in the joint's own frame, and the frame is
   `localRot0`. Every chest of drawers in the sample declares `axis = X` and rotates it
   by -90 deg about Z, so the true slide direction is **+Y**: read the token alone and
   every drawer slides out through the side panel. Reading it alone does not fail, it
   just moves the wrong way.

3. **A DOF must not point straight at the mesh.** PhysXVerse routes every movable joint
   through a mesh-less `abstract_*` pivot whose fixed child carries the geometry, and
   `Converter.articulations` uses "has a fixed child" as its test for "this chain
   reaches a mesh". A leaf attached directly to its DOF is dropped with
   "reaches no mesh-bearing link", so the articulation rate would silently become a
   measurement of nothing. `_urdf` inserts the pivots.

4. **Meshes and joints are both staged in object-global coordinates.** Vertices are
   baked through each mesh's local-to-world transform, and a joint's pivot and axis
   through **body0's** local-to-world transform. The pivot translation on the DOF is
   then cancelled by an equal and opposite origin on the fixed joint below it, as in
   PhysXVerse. The group Xforms are not identity in general: faucets, hobs and pedal-bin
   trashcans have rotated and sometimes scaled parent groups. See `_joints`.

**What GRScenes does not provide**, and what therefore has to come from us or stay
unmeasured: no `PhysicsCollisionAPI` on any prim (0/160 sampled), no `PhysicsMassAPI`,
no `PhysicsRigidBodyAPI`, no density, and no part names. A part is `Group_140`, so
`HANDLE_RE` and `_joint_role` would have nothing to read; `part_names` derives names
from the joint graph instead. What it *does* provide, and PhysXVerse does not, is a
trustworthy metric scale.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

#: Z-up -> Y-up: (x, y, z) -> (x, z, -y). Applied to vertices, pivots and joint axes
#: alike, so the staged asset is in the frame `compute_frame` assumes.
RX_M90 = np.array([[1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0],
                   [0.0, -1.0, 0.0]])

#: Why finding 1 above is a measurement and not a guess. Quoted in the staged meta so a
#: record carries its own justification.
UP_AXIS_EVIDENCE = (
    "stage upAxis=Y on 100% of objects, but the geometry is Z-up. Measured over 150 "
    "objects (grutopia.frame_audit, world-frame joint axes): 111 of 114 prismatic "
    "slides are horizontal with Z up (slides split X 74 / Y 37 / Z 3); Z is the height of every "
    "object whose size is recognisable (desk 0.75 m, microwave 0.27 m, chair 0.81 m, "
    "plate 1.7 cm thick, architectural door 2.80 m), and staged at Rx(-90) all 24 render "
    "UPRIGHT, which a wrong up axis does not. (An earlier version of this string said "
    "\"G1 rests 24/24\"; the 24-object pilot runs the STATIC battery only, so that was "
    "a number from an instrument that never ran. G1 has run on the showcase roster.) "
    "NOT evidence: "
    "the tallest axis (Z on only 44%), the drawer-stack direction (inconclusive, best "
    "38.9% of 18) and the hinge axis (inconclusive, best 35.4% of 130)."
)

#: Unused: parts are not found by the name `Group*`, which only the articulated objects
#: use (Unreal-exported rigid props name theirs `SM_<ID>`). :func:`_part_prims` finds
#: them by structure, whatever the exporter called them.
_GROUP_RE = re.compile(r"^Group[_-]?(.*)$")


class UsdSourceError(RuntimeError):
    """This object cannot be staged, with the reason a report can count."""


def _pid_for(name: str, order: list[str]) -> int:
    """A stable small integer per group: the converter keys parts by int."""
    return order.index(name)


def _has_geometry(prim) -> bool:
    from pxr import Usd, UsdGeom
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh) and (UsdGeom.Mesh(p).GetPointsAttr().Get() or None):
            return True
    return False


def _part_prims(stage) -> list:
    """The part containers, found by structure rather than by name.

    A part is an `Xform` whose subtree carries real geometry and which has **no
    descendant Xform that also does**: the innermost grouping level. That holds across
    every layout this release uses:

    * `Group_00 / Component_8`         (articulated objects)
    * `Group_chair_seat_00 / SM_01_…`  (rigid props, semantic group names)
    * `SM_<ID> / component3`           (rigid props from the Unreal pipeline)

    and it does not fire on `Root` or `Instance`, which contain geometry but always
    have a qualifying descendant. Matching the name `Group*` instead would drop the
    whole `SM_`-rooted population.
    """
    from pxr import UsdGeom

    cands = [p for p in stage.Traverse()
             if p.GetTypeName() == "Xform" and _has_geometry(p)]
    out = []
    for c in cands:
        inner = any(o is not c and str(o.GetPath()).startswith(str(c.GetPath()) + "/")
                    for o in cands)
        if not inner:
            out.append(c)
    return out


def _group_meshes(stage, group_prim, xform_cache):
    """Every mesh under `group_prim`, baked to world coordinates.

    Walks the whole subtree rather than direct children: the layout assets nest a real
    mesh inside a point-less prim that is itself typed `Mesh`, and a direct-children
    read finds only the empty parent. (That same nesting is why `UsdGeom.BBoxCache`
    prunes and reports an empty bound for those objects: a size of `-6.8e38` rather
    than an error.)
    """
    from pxr import Usd, UsdGeom
    import trimesh

    out = []
    for p in Usd.PrimRange(group_prim):
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts = m.GetPointsAttr().Get()
        counts = m.GetFaceVertexCountsAttr().Get()
        idx = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not idx:
            continue
        V = np.asarray(pts, dtype=np.float64)
        xf = np.array(xform_cache.GetLocalToWorldTransform(p), dtype=np.float64)
        V = V @ xf[:3, :3] + xf[3, :3]          # USD matrices are row-vector convention
        faces, k = [], 0
        for c in counts:
            fan = idx[k:k + c]
            for i in range(1, c - 1):           # triangulate the polygon fan
                faces.append((fan[0], fan[i], fan[i + 1]))
            k += c
        if not faces:
            continue
        out.append(trimesh.Trimesh(vertices=V, faces=np.asarray(faces, dtype=np.int64),
                                   process=False))
    return out


#: Body0 and body1 must put the joint at the same world point. Above this (stage units,
#: cm) the joint is malformed in the source, and the record says so rather than the
#: staging silently picking one side.
PIVOT_AGREE_TOL = 0.5


def _joints(stage):
    """Every physics joint, with its pivot and axis in object-global coordinates.

    `localPos0` / `localRot0` are in body0's local frame, not the object's. The world
    pivot is `M0 * localPos0`, where `M0` is body0's local-to-world transform. That is
    the same transform `_group_meshes` bakes into every vertex. Group Xforms are not
    identity in general: faucets, hobs and pedal-bin trashcans carry a rotated
    (sometimes scaled) parent group, and raw `localPos0` would put their pivots up to
    metres from the part.

    The check: a well-formed joint has `M0 * localPos0 == M1 * localPos1`.
    `pivot_disagree_cm` records the residual per joint so a malformed source joint is
    visible instead of being resolved by fiat.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    axes = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = []
    for p in stage.Traverse():
        tn = str(p.GetTypeName())
        if tn == "PhysicsRevoluteJoint":
            kind, spec = "revolute", UsdPhysics.RevoluteJoint(p)
        elif tn == "PhysicsPrismaticJoint":
            kind, spec = "prismatic", UsdPhysics.PrismaticJoint(p)
        else:
            continue
        j = UsdPhysics.Joint(p)
        b0 = [t for t in j.GetBody0Rel().GetTargets()]
        b1 = [t for t in j.GetBody1Rel().GetTargets()]
        if not b0 or not b1:
            continue
        P0, P1 = stage.GetPrimAtPath(b0[0]), stage.GetPrimAtPath(b1[0])
        M0 = xc.GetLocalToWorldTransform(P0)
        M1 = xc.GetLocalToWorldTransform(P1)

        token = axes.get(str(spec.GetAxisAttr().Get()), Gf.Vec3d(0, 0, 1))

        def in_world(M, rot):
            # Convention 2: the token lives in localRot's frame; that frame lives in
            # the body's frame; the body lives in the world. All three, in order.
            a = Gf.Vec3d(token)
            if rot is not None:
                a = Gf.Rotation(rot).TransformDir(a)
            w = np.array(M.TransformDir(a), dtype=float)       # carries scale too
            n = float(np.linalg.norm(w))
            return w / n if n > 1e-12 else w

        axis = in_world(M0, j.GetLocalRot0Attr().Get())
        axis1 = in_world(M1, j.GetLocalRot1Attr().Get())
        lp0 = j.GetLocalPos0Attr().Get() or Gf.Vec3f(0, 0, 0)
        lp1 = j.GetLocalPos1Attr().Get() or Gf.Vec3f(0, 0, 0)
        piv = np.array(M0.Transform(Gf.Vec3d(lp0)), dtype=float)
        piv1 = np.array(M1.Transform(Gf.Vec3d(lp1)), dtype=float)
        out.append(dict(
            # Full paths, matching `_part_prims`' path keys: a leaf name is not unique
            # (two containers under different parents can share one), which would bind
            # a joint to the wrong body.
            name=p.GetName(), kind=kind,
            parent=str(b0[0]), child=str(b1[0]),
            axis=axis, pivot=piv,
            lo=spec.GetLowerLimitAttr().Get(), hi=spec.GetUpperLimitAttr().Get(),
            pivot_disagree_cm=float(np.linalg.norm(piv - piv1)),
            # |cos| between the two sides' axes; 1.0 = the same line. Sign is not
            # compared: body1's frame may legitimately flip the token.
            axis_agree=float(abs(np.dot(axis, axis1))),
        ))
    return out


def _urdf(order, joints, carcass) -> str:
    """The link/joint graph in PhysXVerse's own shape.

    Every movable DOF goes `carcass --(dof)--> abstract_N --fixed--> l_N`, with the
    fixed joint carrying `-pivot`, so the leaf mesh (already in global coordinates)
    lands back where it was authored (conventions 3 and 4).
    """
    def fmt(v):
        return " ".join(f"{x:.6g}" for x in v)

    L = ['<?xml version="1.0"?>', '<robot name="grutopia">', '  <link name="l_world"/>']
    for name in order:
        pid = _pid_for(name, order)
        L.append(f'  <link name="l_{pid}">')
        L.append('    <visual><geometry>'
                 f'<mesh filename="partobj/{pid}/{pid}.obj"/></geometry></visual>')
        L.append('  </link>')
    cpid = _pid_for(carcass, order)
    L.append('  <joint name="j_world" type="fixed">')
    L.append('    <parent link="l_world"/>'
             f'<child link="l_{cpid}"/><origin xyz="0 0 0"/>')
    L.append('  </joint>')

    for n, j in enumerate(joints):
        ppid = _pid_for(j["parent"], order)
        cpid_ = _pid_for(j["child"], order)
        piv = RX_M90 @ j["pivot"]
        axis = RX_M90 @ j["axis"]
        nrm = float(np.linalg.norm(axis))
        axis = axis / nrm if nrm > 1e-12 else np.array([0.0, 0.0, 1.0])
        lo, hi = float(j["lo"] or 0.0), float(j["hi"] or 0.0)
        if j["kind"] == "revolute":
            lo, hi = np.radians(lo), np.radians(hi)   # URDF hinge limits are radians
        # prismatic limits stay in mesh units: `joint_spec` multiplies a slide range
        # by `s`, exactly as it does the vertices.
        L.append(f'  <link name="abstract_{n}"/>')
        L.append(f'  <joint name="j_{n}" type="{j["kind"]}">')
        L.append(f'    <parent link="l_{ppid}"/><child link="abstract_{n}"/>')
        L.append(f'    <origin xyz="{fmt(piv)}"/><axis xyz="{fmt(axis)}"/>')
        L.append(f'    <limit lower="{lo:.6g}" upper="{hi:.6g}" effort="100" velocity="1"/>')
        L.append('  </joint>')
        L.append(f'  <joint name="j_{n}_fix" type="fixed">')
        L.append(f'    <parent link="abstract_{n}"/><child link="l_{cpid_}"/>')
        L.append(f'    <origin xyz="{fmt(-piv)}"/>')      # CONVENTION 4
        L.append('  </joint>')
    L.append('</robot>')
    return "\n".join(L) + "\n"


def stage_usd(usd_path: Path, oid: str, category: str, dest: Path) -> dict:
    """Write `<dest>/<oid>/` in the converter's source layout. Returns the meta."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise UsdSourceError(f"{usd_path}: USD would not open")
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())

    groups = {}
    for p in _part_prims(stage):
        ms = _group_meshes(stage, p, xc)
        if ms:
            # keyed by PATH: two containers can share a leaf name, and the joints
            # address their bodies by path anyway
            groups[str(p.GetPath())] = ms
    if not groups:
        raise UsdSourceError("no Xform subtree carries a point-bearing mesh")

    joints = [j for j in _joints(stage)
              if j["parent"] in groups and j["child"] in groups]
    order = sorted(groups)
    children = {j["child"] for j in joints}
    roots = [g for g in order if g not in children]
    if not roots:
        raise UsdSourceError("every group is a joint child: no carcass")
    # The carcass is the root group with the most geometry. A joint graph can have
    # several roots when a part was exported unattached.
    carcass = max(roots, key=lambda g: sum(len(m.vertices) for m in groups[g]))
    order = [carcass] + [g for g in order if g != carcass]

    out = Path(dest) / oid
    (out / "partobj").mkdir(parents=True, exist_ok=True)
    import trimesh

    parts, allv = [], []
    for name in order:
        pid = _pid_for(name, order)
        merged = trimesh.util.concatenate(groups[name])
        merged.vertices = merged.vertices @ RX_M90.T          # CONVENTION 1
        d = out / "partobj" / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        merged.export(d / f"{pid}.obj")
        allv.append(merged.vertices)
        parts.append({
            "label": pid,
            # GRScenes has no part names, materials or densities. `name` is filled
            # below by `part_names` from the joint graph (drawer / door / lid / ...)
            # and the source's group labels: read off structure, never invented,
            # and never a handle word unless the source's own label says handle.
            "name": "", "material": "", "density": "",
            "usd_group": name.rsplit("/", 1)[-1], "usd_path": name,
            "n_vertices": int(len(merged.vertices)),
        })

    V = np.vstack(allv)
    ext_cm = V.max(0) - V.min(0)                      # stage units are cm (mpu = 0.01)
    (out / f"{oid}.urdf").write_text(_urdf(order, joints, carcass))

    meta = {
        "object_name": category,
        "category": category,
        # `_declared_dims` parses "W*D*H" in cm and `compute_frame` takes H, the third
        # field, as the height it scales by. The staged mesh is Y-up, so the height is
        # `ext_cm[1]` and the order here is (x, z, y); xyz order would put the depth where
        # the height belongs and build the asset at the wrong scale, which no gate
        # reports because the model is self-consistent.
        #
        # GRScenes declares a unit (metersPerUnit = 0.01), not a dimension, so this is
        # the mesh's own extent: `aspect_err` computed from it is not an independent
        # check on the scale, it is 0 by construction. `scale_source` says so.
        # W is the wider of the two horizontal extents and D the shallower, matching
        # `compute_frame`'s own `depth = min(rest)` assignment; the other order would
        # stamp a false "declared dimension disagrees with mesh aspect" on every object.
        "dimension": f"{max(ext_cm[0], ext_cm[2]):.6g}*"
                     f"{min(ext_cm[0], ext_cm[2]):.6g}*{ext_cm[1]:.6g}",
        "scale_source": "usd_metersPerUnit",
        "aspect_err_kind": "none_declared",
        "up_axis_note": UP_AXIS_EVIDENCE,
        "source": "grscenes",
        "n_joints_declared": len(joints),
        "parts": parts,
        "joints": [{"name": j["name"], "type": j["kind"],
                    "parent": _pid_for(j["parent"], order),
                    "child": _pid_for(j["child"], order),
                    "lo": j["lo"], "hi": j["hi"]} for j in joints],
    }
    (out / f"{oid}.json").write_text(json.dumps(meta, indent=1))
    # Part names, read off the joint graph and the source's group labels (the release
    # has none). Done from the staged files so the in-place relabel of an existing
    # stage cache and a fresh stage cannot disagree.
    from simsure.sources.grutopia.part_names import relabel
    relabel(out, apply=True)
    return json.loads((out / f"{oid}.json").read_text())
