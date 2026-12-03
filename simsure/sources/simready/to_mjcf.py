"""A SimReady package -> MJCF, as released: their colliders, masses, friction, joints.

The result goes to `verify.mujoco.gate_mjcf`, which canonicalises names and runs the gates
on exactly what NVIDIA's MuJoCo payload declares. Nothing here repairs the asset; every
place a USD concept has no one-to-one MJCF form is recorded in `to_mjcf.json`.

The mapping (UsdPhysics -> MJCF):

* rigid body -> `<body>` at the prim's world pose (scale stripped, baked into meshes);
* every visible mesh -> a visual geom (group 2, contype = conaffinity = 0, massless);
  a guide-purpose collider (Palatial) -> collider geom only;
  a mesh with `PhysicsCollisionAPI` -> also a collider geom (group 3) on the same mesh
  asset. MuJoCo collides any mesh as its convex hull, which is exactly the authored
  `physics:approximation = convexHull`; anything else is recorded as approximated;
* mass, UsdPhysics precedence: a body's `PhysicsMassAPI` mass wins over its colliders
  (explicit `<inertial>` when centre of mass and diagonal inertia are authored, else that
  mass spread over the colliders by convex volume); otherwise each collider takes its own
  authored mass, else density from its own MassAPI, its body's MassAPI, its bound physics
  material, else the UsdPhysics default 1000 (counted: `mass_defaulted_colliders`; such
  a total is not staged as `declared`);
  mesh inertia is `convex`, the authored `mjc:inertia = convex`;
* friction = the bound physics material's dynamic friction (MuJoCo has one sliding
  coefficient); MuJoCo's default where no material is bound (recorded);
* revolute/prismatic -> hinge/slide in the child body, limits as authored (degrees ->
  radians), an unlimited joint stays unlimited (`canon` makes it a spinner); a drive with
  no target -> joint `damping`, per radian (UsdPhysics angular gains are per degree);
* fixed -> the child body nested with no joint;
* a loop-closing joint (`tree.Tree.cuts`) -> an `<equality>`: `connect` at a revolute's
  pivot, `weld` for a fixed one (a prismatic is left open, recorded);
* a planar collider (no volume: MuJoCo's qhull refuses it) stays visual only, recorded.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import trimesh

from simsure.sources.simready import tree as TR
from simsure.sources.simready import usd_read as U

#: UsdPhysics: a collider with no mass, no density and no bound material density
DEFAULT_DENSITY = 1000.0


def _f(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def _quat_wxyz(R: np.ndarray) -> np.ndarray:
    return np.asarray(trimesh.transformations.quaternion_from_matrix(
        np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])), float)


#: a hull below this (m^3, 1 mm^3) is a sliver MuJoCo refuses ("mesh volume is too small")
MIN_HULL_M3 = 1e-9


def _planar(v: np.ndarray, rel: float = 1e-6) -> bool:
    """No volume: the smallest principal extent is ~0 against the largest, or the convex
    hull is a sliver under MIN_HULL_M3 (vertices in metres)."""
    v = np.asarray(v, float)
    if len(v) < 4:
        return True
    s = np.linalg.svd(v - v.mean(0), compute_uv=False)
    if s[-1] <= rel * max(s[0], 1e-12):
        return True
    try:
        return bool(trimesh.Trimesh(v).convex_hull.volume < MIN_HULL_M3)
    except Exception:                                                # noqa: BLE001
        return True


def _safe(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_]", "_", s.rsplit("/", 1)[-1]) or "x"


def _mesh_in_body(m: U.Mesh, Tb: np.ndarray, mpu: float) -> trimesh.Trimesh:
    T = np.linalg.inv(Tb) @ np.asarray(m.T_world, float)
    v = (np.c_[m.verts, np.ones(len(m.verts))] @ T.T)[:, :3] * mpu
    return trimesh.Trimesh(v, m.faces, process=False)


def write(p: U.Package, out: str | Path) -> dict:
    out = Path(out)
    tmp = out.parent / f".{out.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "meshes").mkdir(parents=True)
    t = TR.build(p)
    mpu = p.meters_per_unit
    notes = list(p.notes) + list(t.notes)
    up = np.eye(4)
    if p.up_axis.upper() == "Y":                  # Y-up stage -> MuJoCo Z-up
        up[:3, :3] = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
        notes.append("stage is Y-up: rotated +90 deg about X")
    bodies = {b.path: b for b in p.bodies}
    names: dict[str, str] = {}

    def bname(b: str) -> str:
        if b not in names:
            n, k = _safe(b if b != TR.ROOT else "root"), 1
            while n in names.values():
                n, k = f"{_safe(b)}_{k}", k + 1
            names[b] = n
        return names[b]

    assets, approx, unbound, defaulted, mesh_rows = [], [], 0, 0, []
    counter = [0]

    def geoms(b: str, Tb: np.ndarray, explicit_mass: float | None) -> list[str]:
        nonlocal unbound, defaulted
        rows = []
        ms = t.meshes_of.get(b, [])
        cols = [m for m in ms if m.collider]
        vols = {}
        for m in ms:
            counter[0] += 1
            name = f"m{counter[0]}_{_safe(m.path)}"
            tm = _mesh_in_body(m, Tb, mpu)
            tm.export(tmp / "meshes" / f"{name}.obj", file_type="obj")
            flat = _planar(tm.vertices)
            # a convex-inertia mesh needs a hull even when only drawn: flat ones get shell
            assets.append(f'    <mesh name="{name}" file="meshes/{name}.obj" '
                          f'inertia="{"shell" if flat else "convex"}"/>')
            if m.visual:
                rows.append(f'      <geom name="{name}_vis" type="mesh" mesh="{name}" group="2" '
                            f'contype="0" conaffinity="0" density="0"/>')
            if m.collider:
                if m.approximation not in (None, "convexHull", "none"):
                    approx.append(m.approximation)
                if flat:
                    # a flat mesh (a screen, a label) has no convex hull: MuJoCo's qhull
                    # refuses it, so the whole model would not compile
                    notes.append(f"collider {m.path} is planar (no volume): visual only")
                    continue
                try:
                    vols[name] = float(abs(tm.convex_hull.volume))
                except Exception:                                    # noqa: BLE001
                    vols[name] = 0.0
                mesh_rows.append((name, m))
        tot = sum(vols.values()) or 1.0
        for name, m in [(n, m) for n, m in mesh_rows if n in vols]:
            fr = ""
            if m.friction is not None:
                fr = f' friction="{m.friction:.6g} 0.005 0.0001"'
            elif m.physics_material is None:
                unbound += 1
            if explicit_mass is not None:
                mass = f' mass="{explicit_mass * vols[name] / tot:.9g}"'
            elif m.mass is not None:
                mass = f' mass="{m.mass:.9g}"'
            else:
                defaulted += not m.density
                mass = f' density="{(m.density or DEFAULT_DENSITY) / mpu ** 3:.9g}"'
            rows.append(f'      <geom name="{name}_col" type="mesh" mesh="{name}" group="3"'
                        f'{mass}{fr}/>')
        if not cols and ms:
            notes.append(f"body {b} has no collider")
        return rows

    def body_xml(b: str, parent_T: np.ndarray, joint_xml: list[str], ind: int) -> list[str]:
        Tb = t.body_T[b]
        Tw = up @ Tb
        rel = np.linalg.inv(parent_T) @ Tw
        pos, quat = rel[:3, 3] * mpu, _quat_wxyz(rel[:3, :3])
        pad = " " * ind
        L = [f'{pad}<body name="{bname(b)}" pos="{_f(pos)}" quat="{_f(quat)}">']
        L += [pad + "  " + s.strip() for s in joint_xml]
        bd = bodies.get(b)
        explicit = None
        if bd is not None and bd.mass is not None:
            if bd.com is not None and bd.diag_inertia is not None:
                s = t.body_scale.get(b, np.ones(3))
                pa = bd.principal_axes or [1.0, 0, 0, 0]
                if np.linalg.norm(pa) < 1e-9:
                    # authored (0,0,0,0): no rotation is meant; MuJoCo refuses a zero quat
                    notes.append(f"body {b}: principalAxes (0,0,0,0) read as identity")
                    pa = [1.0, 0, 0, 0]
                L.append(f'{pad}  <inertial pos="{_f(np.asarray(bd.com) * s * mpu)}" '
                         f'quat="{_f(pa)}" mass="{bd.mass:.9g}" '
                         f'diaginertia="{_f(np.asarray(bd.diag_inertia) * mpu ** 2)}"/>')
            else:
                explicit = bd.mass
        L += [pad + "  " + s.strip() for s in geoms(b, Tb, explicit)]
        for e in t.children(b):
            jx = []
            if e.joint is not None:
                j = e.joint
                Tc = up @ t.body_T[e.child]
                pw = (up @ np.r_[np.asarray(j.pos_world, float), 1.0])[:3]
                pl = (np.linalg.inv(Tc) @ np.r_[pw, 1.0])[:3] * mpu
                al = np.linalg.inv(Tc)[:3, :3] @ (up[:3, :3] @ e.axis)
                kind = "hinge" if j.type == "revolute" else "slide"
                lim = ""
                if e.lower is not None and e.upper is not None:
                    k = 1.0 if kind == "hinge" else mpu
                    lim = f' limited="true" range="{e.lower * k:.9g} {e.upper * k:.9g}"'
                else:
                    lim = ' limited="false"'
                dyn = ""
                if j.damping:
                    dyn += f' damping="{j.damping / (1.0 if kind == "hinge" else mpu):.9g}"'
                if j.stiffness:
                    dyn += f' stiffness="{j.stiffness / (1.0 if kind == "hinge" else mpu):.9g}"'
                    notes.append(f"joint {j.path}: drive stiffness kept as a spring to q=0")
                jx.append(f'<joint name={quoteattr(t.joint_name(j.path))} type="{kind}" '
                          f'pos="{_f(pl)}" axis="{_f(al)}"{lim}{dyn}/>')
            L += body_xml(e.child, Tw, jx, ind + 2)
        L.append(f"{pad}</body>")
        return L

    world = body_xml(t.root, np.eye(4), [], 4)
    # loop-closing joints cut from the tree: a revolute pivot becomes a `connect` (the
    # anchor point shared; MuJoCo's connect frees all three rotations, the hinge's other
    # two are held by the tree's own joints), a weld a `weld`; a prismatic has no
    # equality of its own and is left open
    eq = []
    for e in t.cuts:
        b1, b2 = bname(e.parent), bname(e.child)
        if e.joint is None:
            eq.append(f'    <weld body1="{b1}" body2="{b2}"/>')
        elif e.joint.type == "revolute":
            T1 = up @ t.body_T[e.parent]
            pw = (up @ np.r_[np.asarray(e.joint.pos_world, float), 1.0])[:3]
            a = (np.linalg.inv(T1) @ np.r_[pw, 1.0])[:3] * mpu
            eq.append(f'    <connect body1="{b1}" body2="{b2}" anchor="{_f(a)}"/>')
        else:
            notes.append(f"closed loop: prismatic {e.joint.path} left open (no equality)")
    # UsdPhysics: a joint with physics:collisionEnabled false (the default) means its two
    # bodies never collide, and physics:filteredPairs says the same for any pair. MuJoCo's
    # filterparent only covers that while the parent moves: once a gate mounts the base
    # (welded to the world) the carcass hull would collide with every part hinged to it.
    # So every such pair becomes an explicit <exclude>.
    excl = set()
    for e in t.edges + t.cuts:
        if e.joint is not None and not e.joint.collision_enabled and e.parent != e.child:
            excl.add(tuple(sorted((e.parent, e.child))))
    in_tree = {t.root} | {e.child for e in t.edges}
    excl |= {pr for pr in p.filtered_pairs if pr[0] in in_tree and pr[1] in in_tree}
    contact = [f'    <exclude body1="{bname(a)}" body2="{bname(b)}"/>' for a, b in sorted(excl)]
    if contact:
        notes.append(f"{len(contact)} body pairs excluded from contact (joint "
                     f"collisionEnabled=false / filteredPairs)")
    if approx:
        notes.append(f"{len(approx)} colliders declare {sorted(set(approx))}: built as "
                     f"MuJoCo convex hulls")
    if unbound:
        notes.append(f"{unbound} colliders bind no physics material: MuJoCo default friction")
    if defaulted:
        notes.append(f"{defaulted} colliders author no mass or density: UsdPhysics default "
                     f"{DEFAULT_DENSITY:g} kg/m^3")
    xml = "\n".join([f'<mujoco model={quoteattr(p.name)}>',
                     '  <compiler angle="radian" autolimits="false"/>',
                     "  <asset>", *assets, "  </asset>", "  <worldbody>", *world,
                     "  </worldbody>",
                     *(["  <contact>", *contact, "  </contact>"] if contact else []),
                     *(["  <equality>", *eq, "  </equality>"] if eq else []),
                     "</mujoco>"]) + "\n"
    (tmp / "model.xml").write_text(xml)
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(tmp / "model.xml"))
    info = {"package": p.name, "root_usd": p.root_usd, "root_body": t.root,
            "bodies": int(m.nbody - 1), "joints": int(m.njnt),
            "mass_kg": float(m.body_subtreemass[0]), "mass_defaulted_colliders": defaulted,
            "notes": notes,
            "semantics": p.semantics, "metadata": p.metadata}
    (tmp / "to_mjcf.json").write_text(json.dumps(info, indent=1, default=float))
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    return info
