"""Bake physical properties (mass/density from material, friction, contact
stiffness) into a converted asset — one implementation for every source.

Every physical property is estimated once, at convert time, and written into the
MJCF, so an experiment loads a fully-specified asset and never mutates the model
mid-simulation. A property that needs changing is changed here (asset build, or a
``rebake``) — never during the physics rollout.

What this module does, given an asset dir (``model.xml`` + ``meshes/``) and a
:mod:`simsure.core.materials` annotation:

1. **Volume.** Measure each collision geom's volume the way MuJoCo does (one probe
   compile at a known density), and each source part's hull volume + bbox.
2. **Mass.** ``mass = material.density x V_eff``. For a part manufactured as a
   shell/panel (``material.hollow``), ``V_eff = min(hull volume, shell volume)`` —
   the shell term is what stops a convex-decomposed drawer box (CoACD solid-fills
   the cavity) from weighing 60 kg, and the ``min`` keeps a genuinely solid panel
   at its true volume. A part built from several source meshes is the sum over its
   components, so a glass door in a wood cabinet is weighed as glass.
3. **Sanity band.** A per-role mass range (leaf / static / handle) is a last
   guard against pathological geometry, not the mass model. When it binds, the
   physical mass is recorded next to the clamped one, so a clamped mass never
   passes as a physical one.
4. **Friction / contact.** Body geoms take their material's friction; the handle
   takes the gripper-pad contact policy (grippy friction, firm ``solref``, contact
   ``priority``) because that is a property of the pad-on-handle pair, not of steel.
5. **Verify.** Recompile and record the achieved body masses in
   ``physical_properties.json``; densities are corrected once so the baked mass
   equals the target.

Every step is idempotent, so re-running them on an already-converted asset is safe.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import numpy as np

from simsure.core import materials as mat_mod
from simsure.core.materials import Annotation, Part, ROLE_HANDLE, ROLE_LEAF, ROLE_STATIC

from simsure.core.materials import (DEFAULT_POLICY, HANDLE_FRICTION, HANDLE_MASS_KG, LEAF_MASS_KG, MIN_BRACKET_VOL_M3, RHO_MAX_KG_M3, RHO_MIN_KG_M3, STATIC_MASS_KG, MassPolicy, mass_bracket)  # noqa: F401  (re-exported)
# A synthesized handle is geometry we invented so the gripper has something to hold;
# the source object never had it. Weighing the deliberately chunky proxy bar as a
# solid steel casting adds mass the real object does not have (~0.5 kg on a toilet
# lid — enough to stop a marginal lid opening under the 20 N probe). Give it the mass
# of a real cabinet pull instead.
SYNTH_HANDLE_MASS_KG = 0.15
# Density used when a part has no geometry to weigh at all.
FURNITURE_DENSITY = float(mat_mod.MATERIALS["wood_panel"].density)

BODY_FRICTION = list(mat_mod.MATERIALS["wood_panel"].friction)
HANDLE_SOLREF = [0.02, 1.0]
HANDLE_SOLIMP = [0.99, 0.999, 0.001, 0.5, 2.0]
HANDLE_PRIORITY = 2


# --- the mass model --------------------------------------------------------------

def shell_volume(extents, wall: float, policy: MassPolicy = DEFAULT_POLICY) -> float:
    """Material volume of a part manufactured as a shell/panel of thickness ``wall``.

    Two shapes cover furniture: a panel (one extent much smaller than the others —
    door, side, shelf, glass pane) is a sheet plus lips/frame; anything blockier (a
    carcass, a drawer box) is a five-sided box shell. Both are computed from the
    bbox, deliberately not from mesh surface area: game/scan assets ship
    double-sided and detail faces, so their area is not trustworthy.
    """
    e = sorted(float(max(x, 0.0)) for x in extents)
    if e[2] <= 0.0:
        return 0.0
    if e[0] < 0.25 * e[1]:                      # panel/plate
        return e[1] * e[2] * wall * policy.panel_lip
    a, b, c = e                                  # box shell
    return 2.0 * (a * b + b * c + a * c) * wall * policy.box_open_frac


#: A profiler `solid` answer on a dense material the table builds hollow (metal, glass,
#: ceramic) holds only up to this piece volume; above it the piece is a shell. Nothing
#: real in that class is a solid block of >10 L (a 20 cm steel cube is 8 L, 63 kg): a
#: VLM `solid` on a door leaf or sash it called metal_hardware builds multi-tonne doors
#: that fail M5.
SOLID_DENSE_MAX_M3 = 0.010
SOLID_DENSE_MIN_DENSITY = 2000.0


def effective_build(material: str, hull_volume: float, build: str | None) -> str | None:
    """``build`` with an implausible `solid` on a big dense piece turned into `shell`."""
    m = mat_mod.get(material)
    if (build == "solid" and m.hollow and m.density >= SOLID_DENSE_MIN_DENSITY
            and float(hull_volume) > SOLID_DENSE_MAX_M3):
        return "shell"
    return build


def piece_mass(material: str, hull_volume: float, extents,
               policy: MassPolicy = DEFAULT_POLICY,
               build: str | None = None) -> tuple[float, float]:
    """(mass kg, effective material volume m^3) for one piece of one material.

    ``build`` is the profiler's per-part ``solid`` / ``shell``; it decides
    the shell term when given (:func:`effective_build` caps a `solid` big dense piece).
    ``None`` keeps the material table's ``hollow`` flag.
    """
    m = mat_mod.get(material)
    v = float(max(hull_volume, 0.0))
    build = effective_build(material, v, build)
    if (m.hollow if build is None else build == "shell"):
        sv = shell_volume(extents, m.wall, policy)
        if sv > 0.0:
            v = min(v, sv) if v > 0.0 else sv
    return m.density * v, v


def shell_mass(extents, material: str = mat_mod.DEFAULT_MATERIAL,
               policy: MassPolicy = DEFAULT_POLICY) -> float:
    """Mass of a shell/panel of ``material`` filling this bbox — the geometry-free
    form of the mass model, for callers that must weigh a part identically across
    variants of its colliders."""
    return mat_mod.get(material).density * shell_volume(
        extents, mat_mod.get(material).wall, policy)


def part_mass(part: Part, hull_volume: float, extents,
              policy: MassPolicy = DEFAULT_POLICY, build: str | None = None) -> dict:
    """Target mass for a part, with the reasoning kept for the record.

    ``hull_volume``/``extents`` describe the part's colliders and are used when the
    annotation carries no per-source-mesh components (older assets, primitives).
    ``build`` (solid | shell, the profiler's answer) overrides each piece's material
    ``hollow`` flag; :func:`bake` records it.
    """
    if part.mass_kg is not None:
        return {"mass_kg": float(part.mass_kg), "basis": "explicit_mass",
                "material": part.material}
    if part.density_kg_m3 is not None:
        return {"mass_kg": float(part.density_kg_m3) * max(hull_volume, 0.0),
                "basis": "explicit_density", "material": part.material}
    comps = [c for c in part.components if c.volume_m3 > 0.0]
    if comps:
        total = 0.0
        breakdown = []
        for c in comps:
            m, veff = piece_mass(c.material, c.volume_m3, c.extents, policy, build)
            total += m
            breakdown.append({"node": c.node, "material": c.material,
                              "volume_m3": round(c.volume_m3, 9),
                              "material_volume_m3": round(veff, 9),
                              "mass_kg": round(m, 4)})
            if effective_build(c.material, c.volume_m3, build) != build:
                breakdown[-1]["build"] = "shell (solid capped: big dense piece)"
        return {"mass_kg": total, "basis": "components", "components": breakdown,
                "material": part.dominant_material()}
    m, veff = piece_mass(part.material, hull_volume, extents, policy, build)
    rec = {"mass_kg": m, "basis": "collider_volume", "material": part.material,
           "material_volume_m3": round(veff, 9)}
    if effective_build(part.material, hull_volume, build) != build:
        rec["build"] = "shell (solid capped: big dense piece)"
    return rec


# --- MJCF geometry measurement ---------------------------------------------------

def _geom_volume_primitive(g: ET.Element) -> float:
    """Analytic volume of a non-mesh geom (MuJoCo size/fromto semantics)."""
    t = g.get("type", "sphere")
    size = [float(x) for x in (g.get("size") or "").split()] or [0.0]
    fromto = g.get("fromto")
    half_len = None
    if fromto:
        f = np.array([float(x) for x in fromto.split()], float)
        half_len = float(np.linalg.norm(f[3:] - f[:3])) / 2.0
    if t == "box":
        s = (size + [size[-1]] * 3)[:3]
        return 8.0 * s[0] * s[1] * s[2]
    if t == "sphere":
        return 4.0 / 3.0 * math.pi * size[0] ** 3
    if t in ("capsule", "cylinder"):
        r = size[0]
        h = half_len if half_len is not None else (size[1] if len(size) > 1 else r)
        vol = math.pi * r * r * (2.0 * h)
        if t == "capsule":
            vol += 4.0 / 3.0 * math.pi * r ** 3
        return vol
    if t == "ellipsoid":
        s = (size + [size[-1]] * 3)[:3]
        return 4.0 / 3.0 * math.pi * s[0] * s[1] * s[2]
    return 0.0   # plane / hfield / sdf: no mass


def _meshdir(root: ET.Element, asset_dir: Path) -> Path:
    comp = root.find("compiler")
    md = (comp.get("meshdir") if comp is not None else None) or "."
    p = Path(md)
    return p if p.is_absolute() else asset_dir / p


def _mesh_volumes(root: ET.Element, asset_dir: Path) -> dict[str, float]:
    """MuJoCo's own volume for every ``<mesh>``, from one probe compile at density
    1000 (body_mass/1000 = volume). Using MuJoCo's number rather than trimesh's
    means the density we write reproduces the mass we intend, whatever convention
    the compiler uses for mesh inertia.

    The probe bodies carry no joint on purpose: a free body must have positive mass,
    and a paper-thin visual mesh (the ones the asset declares ``inertia="shell"``)
    has none — one such mesh would fail the compile and cost every volume.
    Falls back to trimesh hulls if the compile fails anyway."""
    import mujoco

    asset = root.find("asset")
    meshes = list(asset.iter("mesh")) if asset is not None else []
    if not meshes:
        return {}
    probe = ET.Element("mujoco")
    ET.SubElement(probe, "compiler", {"angle": "radian",
                                      "meshdir": str(_meshdir(root, asset_dir).resolve())})
    pa = ET.SubElement(probe, "asset")
    wb = ET.SubElement(probe, "worldbody")
    names = []
    for i, m in enumerate(meshes):
        nm = m.get("name") or Path(m.get("file", "")).stem
        if not nm:
            continue
        attrs = {k: v for k, v in m.attrib.items() if k != "inertia"}
        attrs["name"] = nm
        ET.SubElement(pa, "mesh", attrs)
        b = ET.SubElement(wb, "body", {"name": f"probe_{i}"})
        ET.SubElement(b, "geom", {"type": "mesh", "mesh": nm, "density": "1000"})
        names.append((f"probe_{i}", nm))
    try:
        pm = mujoco.MjModel.from_xml_string(ET.tostring(probe, encoding="unicode"))
    except Exception as e:                       # noqa: BLE001
        print(f"[properties] mesh volume probe failed ({type(e).__name__}); "
              f"falling back to trimesh hulls")
        return _mesh_volumes_trimesh(root, asset_dir, {n for _b, n in names})
    out = {}
    for bname, mname in names:
        bid = mujoco.mj_name2id(pm, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            out[mname] = float(pm.body_mass[bid]) / 1000.0
    return out


def _mesh_volumes_trimesh(root: ET.Element, asset_dir: Path,
                          wanted: set[str]) -> dict[str, float]:
    """Convex-hull volume per mesh — the fallback when MuJoCo won't measure them."""
    import trimesh

    md = _meshdir(root, asset_dir)
    asset = root.find("asset")
    out: dict[str, float] = {}
    for m in (asset.iter("mesh") if asset is not None else []):
        nm = m.get("name") or Path(m.get("file", "")).stem
        if nm not in wanted:
            continue
        f = md / (m.get("file") or f"{nm}.obj")
        if not f.exists():
            continue
        try:
            mesh = trimesh.load(str(f), force="mesh", process=False)
            vol = float(abs(mesh.convex_hull.volume))
            scale = m.get("scale")
            if scale:
                vol *= float(np.prod(np.abs([float(x) for x in scale.split()])))
            out[nm] = vol
        except Exception:                        # noqa: BLE001
            continue
    return out


def _mesh_extents(root: ET.Element, asset_dir: Path, wanted: set[str]) -> dict[str, tuple]:
    """bbox extents of the named meshes (trimesh), for the shell model."""
    import trimesh

    md = _meshdir(root, asset_dir)
    asset = root.find("asset")
    out: dict[str, tuple] = {}
    for m in (asset.iter("mesh") if asset is not None else []):
        nm = m.get("name") or Path(m.get("file", "")).stem
        if nm not in wanted:
            continue
        f = md / (m.get("file") or f"{nm}.obj")
        if not f.exists():
            continue
        try:
            mesh = trimesh.load(str(f), force="mesh", process=False)
            ext = np.asarray(mesh.extents, float)
            scale = m.get("scale")
            if scale:
                ext = ext * np.abs(np.array([float(x) for x in scale.split()], float))
            out[nm] = tuple(float(x) for x in ext)
        except Exception:
            continue
    return out


def _is_collision(g: ET.Element) -> bool:
    """A geom that can initiate contact. Visual-only geoms (contype=0) carry no mass:
    MuJoCo derives body mass from every geom regardless of contype, so a visual mesh
    left at a real density double-counts the collider's mass."""
    ct = g.get("contype")
    ca = g.get("conaffinity")
    if ct is None and ca is None:
        return g.get("group") != "2"     # group 2 = our visual convention
    return ct is None or ct != "0"


def _walk_bodies(root: ET.Element):
    """Yield (body_name, body_elem, geom_elem) for every geom under <worldbody>."""
    wb = root.find("worldbody")
    if wb is None:
        return
    stack = [(wb, "world")]
    while stack:
        el, name = stack.pop()
        for ch in el:
            if ch.tag == "geom":
                yield name, el, ch
            elif ch.tag == "body":
                stack.append((ch, ch.get("name") or ""))


# --- annotation inference (assets with no annotation) -----------------------------

_HANDLE_TOKENS = ("handle", "knob", "grip", "pull")


def infer_annotation(asset_dir: str | Path, info: dict | None = None) -> Annotation:
    """Derive a part annotation from an already-written ``model.xml`` alone.

    Used for assets converted before the annotation existed, and by ``rebake``:
    each geom's material is classified from its own name, then geoms are grouped
    into parts by (body, role, material) — so a steel-named shelf inside a wooden
    carcass still becomes its own part. Coarser than what a converter records (no
    source-mesh components, no PBR evidence), but it makes every existing asset
    re-bakeable and annotatable.
    """
    asset_dir = Path(asset_dir)
    root = ET.parse(asset_dir / "model.xml").getroot()
    if info is None:
        p = asset_dir / "convert_info.json"
        info = json.loads(p.read_text()) if p.exists() else {}
    target_body = info.get("target_body") or ""
    handle_body = info.get("handle_body") or target_body
    # what kind of object this is, for the category default (a toilet lid is not MDF)
    category = " ".join(str(info.get(k, "")) for k in
                        ("name", "object_name", "model_cat", "artiverse_category",
                         "category")) or asset_dir.name

    ann = Annotation(asset=info.get("name") or asset_dir.name)
    for bname, _belem, g in _walk_bodies(root):
        if not _is_collision(g):
            continue
        gname = g.get("name") or g.get("mesh") or ""
        is_handle = (any(t in gname.lower() for t in _HANDLE_TOKENS)
                     and bname in (handle_body, target_body))
        role = (ROLE_HANDLE if is_handle
                else ROLE_LEAF if bname == target_body else ROLE_STATIC)
        material, source = mat_mod.classify(gname, None, role, category=category)
        tag = {ROLE_HANDLE: "handle", ROLE_LEAF: "leaf"}.get(role, "body")
        key = f"{bname}:{tag}"
        if source == "node_name" and material != mat_mod.DEFAULT_MATERIAL:
            key += f":{material}"      # a named material splits its own part
        p = ann.parts.get(key)
        if p is None:
            p = Part(key=key, role=role, body=bname, material=material, source=source)
            if role == ROLE_HANDLE and info.get("handle_source") == "synthesized":
                p.mass_kg = SYNTH_HANDLE_MASS_KG
                p.source = "synthesized_handle"
            ann.parts[key] = p
        p.geoms.append(gname or f"__unnamed_{len(p.geoms)}")
    ann.notes.append("annotation inferred from model.xml (no converter evidence)")
    return ann


# --- the bake ---------------------------------------------------------------------

def bake(asset_dir: str | Path, annotation: Annotation | None = None,
         policy: MassPolicy = DEFAULT_POLICY, info: dict | None = None,
         write: bool = True, builds: dict | None = None) -> dict:
    """Bake mass/friction/contact into ``<asset_dir>/model.xml``. Returns the record
    written to ``physical_properties.json`` (also embedded in convert_info).
    ``builds`` is ``{part key: solid | shell}`` (:func:`prior_build_overrides`)."""
    asset_dir = Path(asset_dir)
    xml_path = asset_dir / "model.xml"
    tree = ET.parse(xml_path)
    root = tree.getroot()

    if annotation is None:
        annotation = mat_mod.load(asset_dir) or infer_annotation(asset_dir, info)

    # geom name -> part. A part may instead declare only its body (a URDF link, whose
    # geom names the converter never sees); it then claims that body's geoms.
    geom_part: dict[str, Part] = {}
    for p in annotation.parts.values():
        for gn in p.geoms:
            geom_part[gn] = p
    body_part: dict[str, Part] = {}
    for p in annotation.parts.values():
        if p.body and not p.geoms:
            body_part[p.body] = p if p.body not in body_part else body_part[p.body]

    # ---- measure
    mesh_vol = _mesh_volumes(root, asset_dir)
    wanted_ext: set[str] = set()
    entries = []      # (body_name, geom_elem, part, volume, mesh_name)
    for bname, _b, g in _walk_bodies(root):
        gname = g.get("name") or ""
        mname = g.get("mesh") if (g.get("type") == "mesh" or g.get("mesh")) else None
        vol = mesh_vol.get(mname, 0.0) if mname else _geom_volume_primitive(g)
        part = geom_part.get(gname) or (body_part.get(bname) if _is_collision(g) else None)
        if part is not None and gname and gname not in part.geoms:
            part.geoms.append(gname)
            geom_part[gname] = part
        if part is None and _is_collision(g):
            key = f"{bname}:body"
            part = annotation.parts.get(key)
            if part is None:
                material, source = mat_mod.classify(gname or mname, None, ROLE_STATIC)
                part = Part(key=key, role=ROLE_STATIC, body=bname,
                            material=material, source=source)
                annotation.parts[key] = part
            part.geoms.append(gname)
            geom_part[gname] = part
        if part is not None and not part.body:
            part.body = bname
        if mname:
            wanted_ext.add(mname)
        entries.append((bname, g, part, vol, mname))
    ext_by_mesh = _mesh_extents(root, asset_dir, wanted_ext)

    # ---- per-part collider volume + bbox (union over its geoms)
    part_vol: dict[str, float] = {}
    part_ext: dict[str, list] = {}
    for bname, g, part, vol, mname in entries:
        if part is None or not _is_collision(g):
            continue
        part_vol[part.key] = part_vol.get(part.key, 0.0) + vol
        e = ext_by_mesh.get(mname) if mname else None
        if e is None and mname is None:
            s = [float(x) for x in (g.get("size") or "0").split()] or [0.0]
            e = tuple(2.0 * x for x in (s + [s[-1]] * 3)[:3])
        if e:
            part_ext.setdefault(part.key, []).append(e)

    def _extents(key):
        es = part_ext.get(key)
        if not es:
            return (0.0, 0.0, 0.0)
        # the part's overall size: the per-axis max over its convex hulls is a fair
        # bbox proxy for one physical piece decomposed into several colliders
        return tuple(float(x) for x in np.asarray(es, float).max(axis=0))

    # ---- target mass per part, then the per-body role band
    records: dict[str, dict] = {}
    for key, part in annotation.parts.items():
        vol = part_vol.get(key, 0.0)
        b = (builds or {}).get(key)
        rec = part_mass(part, vol, _extents(key), policy, build=b)
        rec.update({"build": b, "build_from": "vlm" if b else "material_table",
                    "role": part.role, "body": part.body, "n_geoms": len(part.geoms),
                    "collider_volume_m3": round(vol, 9),
                    "material_source": part.source, "locked": part.locked})
        records[key] = rec

    body_parts: dict[str, list[str]] = {}
    for key, part in annotation.parts.items():
        body_parts.setdefault(part.body, []).append(key)

    clamps: list[str] = []
    for bname, keys in body_parts.items():
        keys = [k for k in keys if part_vol.get(k, 0.0) > 0.0]
        if not keys:
            continue
        roles = {annotation.parts[k].role for k in keys}
        body_role = (ROLE_LEAF if ROLE_LEAF in roles
                     else ROLE_HANDLE if roles == {ROLE_HANDLE} else ROLE_STATIC)
        # an explicit per-part mass is a decision (a human, or a synthesized handle):
        # it counts toward the body's band but is never rescaled away
        fixed = [k for k in keys if annotation.parts[k].mass_kg is not None]
        free = [k for k in keys if k not in fixed]
        total = sum(records[k]["mass_kg"] for k in keys)
        m_fixed = sum(records[k]["mass_kg"] for k in fixed)
        m_free = total - m_fixed
        lo, hi = policy.band(body_role)
        clamped = float(np.clip(total, lo, hi))
        if free and total > 0 and abs(clamped - total) > 1e-9 and m_free > 0:
            f = max(clamped - m_fixed, 0.0) / m_free
            for k in free:
                records[k]["physical_mass_kg"] = round(records[k]["mass_kg"], 4)
                records[k]["mass_kg"] *= f
                records[k]["clamped"] = True
            clamps.append(f"{bname} ({body_role}): material mass {total:.2f} kg "
                          f"clamped to {clamped:.2f} kg")

    # ---- write densities / friction / contact onto the geoms
    # The pad-contact policy follows the GRASPED geoms, which are usually colliders
    # of the leaf part (same material, weighed once) rather than a handle part.
    handle_geoms = set(annotation.handle_geoms)
    handle_geoms |= {gn for p in annotation.parts.values() if p.role == ROLE_HANDLE
                     for gn in p.geoms}
    if not handle_geoms:
        # no converter declaration: fall back to the naming contract (handle_bar &
        # friends), so an asset never loses its firm pad-on-handle contact
        handle_geoms = {(g.get("name") or "") for _b, g, _p, _v, _m in entries
                        if any(t in (g.get("name") or "").lower() for t in _HANDLE_TOKENS)
                        and _is_collision(g)}
    n_visual = n_handle = n_body = 0
    for bname, g, part, vol, mname in entries:
        if not _is_collision(g):
            g.set("density", "0")
            g.attrib.pop("mass", None)
            n_visual += 1
            continue
        if part is None:
            continue
        pv = part_vol.get(part.key, 0.0)
        rho = (records[part.key]["mass_kg"] / pv) if pv > 0 else FURNITURE_DENSITY
        rho = float(np.clip(rho, policy.min_density, policy.max_density))
        g.set("density", f"{rho:.6g}")
        g.attrib.pop("mass", None)      # an explicit mass= would override density
        if (g.get("name") or "") in handle_geoms:
            g.set("friction", " ".join(f"{x:g}" for x in HANDLE_FRICTION))
            g.set("solref", " ".join(f"{x:g}" for x in HANDLE_SOLREF))
            g.set("solimp", " ".join(f"{x:g}" for x in HANDLE_SOLIMP))
            g.set("priority", str(HANDLE_PRIORITY))
            n_handle += 1
        else:
            g.set("friction", " ".join(
                f"{x:g}" for x in mat_mod.get(records[part.key]["material"]).friction))
            n_body += 1
        records[part.key]["density_kg_m3"] = round(rho, 3)

    counts = {"handle": n_handle, "body": n_body, "visual": n_visual}
    if not write:
        return _summary(annotation, records, clamps, {}, policy, counts)

    xml_path.write_text(ET.tostring(root, encoding="unicode"))

    # ---- verify: recompile, correct densities once so the baked mass is the target
    achieved = _body_masses(xml_path)
    for bname, keys in body_parts.items():
        keys = [k for k in keys if part_vol.get(k, 0.0) > 0.0]
        if not keys or bname not in achieved:
            continue
        want = sum(records[k]["mass_kg"] for k in keys)
        got = achieved[bname]
        if want > 0 and got > 0 and abs(got - want) / want > 0.01:
            f = want / got
            for _bn, g, part, _vol, _mn in entries:
                if part is not None and part.key in keys and _is_collision(g):
                    d = float(g.get("density", FURNITURE_DENSITY)) * f
                    d = float(np.clip(d, policy.min_density, policy.max_density))
                    g.set("density", f"{d:.6g}")
                    records[part.key]["density_kg_m3"] = round(d, 3)
    xml_path.write_text(ET.tostring(root, encoding="unicode"))
    achieved = _body_masses(xml_path)

    annotation.save(asset_dir)
    rec = _summary(annotation, records, clamps, achieved, policy, counts)
    (asset_dir / "physical_properties.json").write_text(json.dumps(rec, indent=1))
    return rec


def _body_masses(xml_path: Path) -> dict[str, float]:
    import mujoco
    try:
        m = mujoco.MjModel.from_xml_path(str(xml_path))
    except Exception:
        return {}
    out = {}
    for b in range(m.nbody):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if nm and nm != "world":
            out[nm] = float(m.body_mass[b])
    return out


def _summary(annotation: Annotation, records: dict, clamps: list[str],
             achieved: dict, policy: MassPolicy, counts: dict) -> dict:
    return {
        "schema": "physical_properties/1",
        "asset": annotation.asset,
        "policy": asdict(policy),
        "materials": annotation.materials(),
        "parts": records,
        "part_masses_kg": {k: round(v["mass_kg"], 4) for k, v in records.items()},
        "body_masses_kg": {k: round(v, 4) for k, v in achieved.items()},
        "clamps": clamps,
        "handle_friction": HANDLE_FRICTION,
        "handle_solref": HANDLE_SOLREF,
        "handle_priority": HANDLE_PRIORITY,
        "n_geoms": counts,
        "notes": annotation.notes,
    }


# --- convenience for converters ----------------------------------------------------

def bake_with_parts(asset_dir: str | Path, parts, asset_name: str = "",
                    default_material: str = mat_mod.DEFAULT_MATERIAL,
                    policy: MassPolicy = DEFAULT_POLICY,
                    overrides: dict | None = None, info: dict | None = None,
                    handle_geoms=(), builds: dict | None = None) -> dict:
    """Build the annotation from a converter's part list (keeping any ``locked``
    material a human/VLM previously set for this asset) and bake it."""
    ann = mat_mod.build(asset_name or Path(asset_dir).name, parts,
                        default=default_material, handle_geoms=handle_geoms)
    ann.notes.extend(mat_mod.apply_overrides(ann, overrides or {}))
    ann = mat_mod.merge_locked(ann, mat_mod.load(asset_dir))
    return bake(asset_dir, ann, policy=policy, info=info, builds=builds)


def prior_build_overrides(prior: dict | None, part_keys) -> tuple[dict, list[str]]:
    """`({part key: "solid" | "shell"}, notes)` — the profiler's per-part build,
    matched to the part keys by `_match_prior_parts`. Empty when the prior has no `build`."""
    from simsure.priors import reader as object_prior
    try:
        want = object_prior.build_of(prior)
    except Exception as exc:                                        # noqa: BLE001
        return {}, [f"prior build unreadable ({type(exc).__name__}); ignored"]
    return _match_prior_parts(want, part_keys, "build")


#: Component material sources the prior's part material replaces: the name / role /
#: category guesses and the default. PBR evidence (a material named in the glTF, a
#: metallic or see-through surface) is the asset's own statement and stays.
VLM_OVERRIDABLE = ("node_name", "role", "category", "default")


def _density_from(source: str) -> str:
    """A component's material source in `convert_info.mass_source_parts` terms."""
    if source == "vlm_material":
        return "vlm_material"
    if source == "default":
        return "default"
    if source in VLM_OVERRIDABLE:
        return "name_guess"
    return "source_material"


def apply_prior_materials(prior: dict | None, parts) -> tuple[dict, list[str]]:
    """Set the prior's per-part material (schema 6) on every component whose material
    is only a guess (`VLM_OVERRIDABLE`); returns ``({part key: record}, notes)`` for
    `convert_info.mass_source_parts`. A `whole object` answer covers every part with
    no answer of its own. Mutates ``parts`` (`materials.Part`)."""
    from simsure.priors import reader as object_prior
    try:
        want = dict(object_prior.materials_of(prior))
    except Exception as exc:                                        # noqa: BLE001
        want, notes = {}, [f"prior material unreadable ({type(exc).__name__}); ignored"]
    else:
        notes = []
    want.pop(object_prior.WHOLE_OBJECT, None)
    # GLB parts carry no names the model saw: an unmatched part takes the whole-object
    # answer, else the majority of the parts it named (`whole_object_material`)
    whole = object_prior.whole_object_material(prior)
    matched, more = _match_prior_parts(want, [p.key for p in parts], "material")
    notes += more
    out: dict = {}
    for p in parts:
        v = matched.get(p.key) or whole
        pieces = p.components or [p]
        guess = sorted({c.material for c in pieces if c.source in VLM_OVERRIDABLE})
        if v and p.mass_kg is None and p.density_kg_m3 is None:
            for c in pieces:
                if c.source in VLM_OVERRIDABLE:
                    c.material, c.source = v["material"], "vlm_material"
            if p.components:
                p.material = p.dominant_material()
        froms = [_density_from(c.source) for c in pieces]
        out[p.key] = {"from": max(set(froms), key=froms.count),
                      "material": p.material, "components_from": dict(
                          (f, froms.count(f)) for f in sorted(set(froms)))}
        if v:
            out[p.key].update(vlm=v, guess=guess)
    return out, notes


def _match_prior_parts(want: dict, part_keys, what: str) -> tuple[dict, list[str]]:
    """``({part key: value}, notes)``: a prior's per-part answers, matched to the
    annotation keys (exact key, then the name after the colon, then the role)."""
    notes: list[str] = []
    if not want:
        return {}, notes
    keys = list(part_keys)
    lower = {k.lower(): k for k in keys}
    # Annotation keys are `role:name` — `base:carcass`, `leaf:leaf`, `leaf:handle`.
    # Match on the name before the role, because the role alone is ambiguous by
    # construction: `leaf` prefixes both `leaf:leaf` and `leaf:handle`, so a flat
    # either-side match would drop every leaf mass on a real asset.
    # Name-first resolves all three of the prompt's roles: `leaf` -> `leaf:leaf`,
    # `handle` -> `leaf:handle`, `base` -> (no part named base) -> `base:carcass`.
    def _tier(idx: int) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for k in keys:
            bits = k.lower().split(":")
            if len(bits) > idx or idx == -1:
                out.setdefault(bits[idx], []).append(k)
        return out

    by_name, by_role = _tier(-1), _tier(0)

    out: dict = {}
    for role, val in want.items():
        r = str(role).strip().lower()
        hit = lower.get(r)
        ambiguous = 0
        for tier in (by_name, by_role):
            if hit is not None:
                break
            cands = list(dict.fromkeys(tier.get(r) or []))
            if len(cands) == 1:
                hit = cands[0]
            elif len(cands) > 1:
                # ambiguous at this tier: try the next one before giving up, but
                # remember it, because writing one part's mass onto the wrong part is
                # worse than leaving both on the computed value
                ambiguous = len(cands)
        if hit is None and ambiguous:
            notes.append(f"prior {what} for '{role}' matches {ambiguous} parts; ignored")
            continue
        if hit is None:
            notes.append(f"prior {what} for unknown part '{role}' ignored")
            continue
        out[hit] = val
    return out, notes


def write_noexclude(asset_dir: str | Path) -> Path | None:
    """Write ``model_noexclude.xml`` — the baked model with its contact excludes gone.

    This is what the penetration gate (G2/A4) must sweep. ``model.xml`` already carries
    the base<->leaf ``<exclude>``, so sweeping *it* asks whether two bodies that cannot
    collide are overlapping: the answer is 0.0 mm by construction, and a gate that
    cannot fail measures nothing. Leaf-into-carcass overlap is exactly what G2 exists
    to catch, so every converter must emit this file.

    Call after :func:`bake` — the bake rewrites ``model.xml``, so a variant derived
    before it would miss every mass, friction and contact edit.

    Returns the path written, or ``None`` when the model declares no excludes (then
    ``model.xml`` already is the no-exclude model and a copy would only rot).
    """
    asset_dir = Path(asset_dir)
    xml_path = asset_dir / "model.xml"
    tree = ET.parse(xml_path)
    root = tree.getroot()

    removed = 0
    for contact in list(root.findall("contact")):
        for excl in list(contact.findall("exclude")):
            contact.remove(excl)
            removed += 1
        # an emptied <contact> is legal but pointless; drop it so the diff is minimal
        if len(contact) == 0:
            root.remove(contact)
    if not removed:
        return None

    out = asset_dir / "model_noexclude.xml"
    tree.write(out, encoding="unicode")
    return out

