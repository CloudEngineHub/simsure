"""Stage one PhysX-Mobility object into the layout the shared converter reads.

PhysX-Mobility has the same annotation as PhysXVerse, over PartNet-Mobility meshes: the
same `finaljson` schema (five annotated dimensions, per-part `density`, `group_info`
kinematics) and the same URDF idiom (`l_<label>` links, `abstract_*` chains for compound
joints). The tests, converter and arms are properties of that schema, so a
PhysX-Mobility run reuses all of them rather than forking them.

**Two things differ, and this module is both of them.**

1. **The archive.** One 894 MB local zip (`PhysX-Mobility.zip`), not three HTTP-ranged
   byte splits.

2. **One part is many meshes.** PhysXVerse writes one OBJ per part at
   `partobj/<oid>/<label>/<label>.obj`, and its URDF gives each link exactly one
   `<visual>`. PhysX-Mobility keeps PartNet's per-face-group OBJs at
   `partseg/<oid>/objs/original-<n>.obj` and hangs **all of a part's meshes on one
   link** as several `<visual>` elements: 91,898 OBJs across 2,024 objects, up to 249
   on one. The shared `refine.convert.urdf.parse_urdf_text` reads
   `visual/geometry/mesh` (singular) and matches `/(\\d+)/\\d+\\.obj$`, so it would
   see one mesh per link and no part id.

So staging merges each part's OBJs into one mesh and rewrites the URDF to point at
it. Nothing else about the URDF is touched: joints, origins, axes, limits, inertials
and the `abstract_*` chain are copied through verbatim, because those are the
annotation under test.

The merge is safe to key on the part label: over all 2,024 objects, `l_<N>` is
`parts[label == N]` on every mesh-bearing link (no link spans two labels, no visual OBJ
belongs to no part, no part lacks a link). The mapping is still derived from
`parts[].obj` rather than from the link name.

**Textures survive the merge.** `trimesh.util.concatenate` packs the source materials
into one atlas and rewrites the UVs, which is exactly the `atlas.png` + per-vertex-UV
form `Converter.texture_for` expects. Packing pads, so a 249-OBJ part packs to a
16384x4096 sheet. The atlas is downscaled to :data:`ATLAS_MAX` on the long side, which
UVs are invariant to. This matters beyond looks: the VLM prior's only input is a render
of this geometry, and a flat-grey sheet is a different question to ask.

**The source's convex colliders are staged too, unreferenced.** PartNet-Mobility has
`original-<n>.obj.convex.stl` beside most OBJs, and their URDF cites none of them. They
are copied to `partobj/<label>/convex/` so an arm using their own colliders is a
converter change and not another staging run.
"""
from __future__ import annotations

import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from simsure.sources import staging

# The release is one local zip: `[sources.physxmobility] archive` (see `archive_path`).

#: Top-level directory inside the archive.
ROOT = "PhysX_mobility"

# Staged objects, in the shared layout: `[sources.physxmobility] cache` ("off" disables
# it). A separate cache from PhysXVerse's on purpose: these directories hold merged
# geometry that does not exist in either archive, and their `views.png` and prior
# answers describe a different corpus.

#: Bump to invalidate every staged PhysX-Mobility object. The merge, the atlas cap and
#: the URDF rewrite are all part of what a stage is, so changing any of them makes the
#: cached copies wrong. Separate from PhysXVerse's `STAGE_VERSION`, which they cannot
#: affect.
STAGE_VERSION = 1

#: Longest edge of a packed atlas, in pixels. `trimesh`'s packer pads to powers of two
#: per source material, so a many-OBJ part lands at 16384x4096 for perhaps 1 MB of real
#: texel content: tens of MB of PNG per object across a 2,024-object corpus. UVs are
#: normalised, so downscaling is lossless in the only sense that matters here.
ATLAS_MAX = 2048

_OBJ_NAME = re.compile(r"([^/]+)\.obj$")


def archive_path() -> Path:
    from simsure.sources import _roots
    return Path(_roots.get("physxmobility", "archive",
                           _roots.cache_root() / "raw" / "PhysX-Mobility.zip"))


def raw_cache_dir() -> Path | None:
    """Where staged PhysX-Mobility objects are kept, or None when caching is off."""
    from simsure.sources import _roots
    return _roots.raw_cache("physxmobility")


_ZIP: zipfile.ZipFile | None = None


def open_archive() -> zipfile.ZipFile:
    """The archive, opened once per process.

    A corpus run touches 2,024 objects and every open re-reads a 297,000-entry central
    directory. The archive is immutable, so one handle serves the whole process.
    """
    global _ZIP
    if _ZIP is None:
        p = archive_path()
        if not p.exists():
            raise FileNotFoundError(
                f"PhysX-Mobility archive not found at {p}: download it with `simsure "
                f"fetch physxmobility`, or set `[sources.physxmobility] archive`.")
        _ZIP = zipfile.ZipFile(p)
    return _ZIP


def object_ids() -> list[str]:
    """Every object that has both an annotation and a URDF."""
    zf = open_archive()
    meta, urdf = set(), set()
    for n in zf.namelist():
        if n.startswith(f"{ROOT}/finaljson/") and n.endswith(".json"):
            meta.add(n.rsplit("/", 1)[-1][:-5])
        elif n.startswith(f"{ROOT}/urdf/") and n.endswith(".urdf"):
            urdf.add(n.rsplit("/", 1)[-1][:-5])
    return sorted(meta & urdf)


def load_index() -> tuple[dict[str, dict], dict[str, str]]:
    """(finaljson by object id, URDF text by object id): the whole 2,024, ~9 MB."""
    zf = open_archive()
    meta = {oid: json.loads(zf.read(f"{ROOT}/finaljson/{oid}.json"))
            for oid in object_ids()}
    urdf = {oid: zf.read(f"{ROOT}/urdf/{oid}.urdf").decode() for oid in meta}
    return meta, urdf


def part_obj_map(meta: dict) -> dict[int, list[str]]:
    """`{part label: [source OBJ stem, ...]}` from the annotation.

    Order is theirs, so a re-stage of the same object merges in the same order and
    produces the same vertex indices. A stage has to be reproducible for the hull
    cache in front of CoACD to mean anything.
    """
    return {p["label"]: list(p.get("obj", [])) for p in meta.get("parts", [])}


def _merge_part(objs: Path, stems: list[str], dest: Path) -> dict:
    """Merge one part's OBJs into `dest/<label>.obj` (+ `atlas.png`). Returns a note."""
    import trimesh

    meshes, missing = [], []
    for stem in stems:
        f = objs / f"{stem}.obj"
        if not f.exists():
            missing.append(stem)
            continue
        m = trimesh.load(f, force="mesh", process=False)
        if m is not None and len(getattr(m, "faces", ())):
            meshes.append(m)
    if not meshes:
        return {"merged": 0, "missing": missing, "textured": False}

    merged = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    dest.mkdir(parents=True, exist_ok=True)

    img = getattr(getattr(merged.visual, "material", None), "image", None)
    uv = getattr(merged.visual, "uv", None)
    textured = (img is not None and uv is not None
                and len(uv) == len(merged.vertices) and max(img.size) > 1)
    if textured:
        if max(img.size) > ATLAS_MAX:
            k = ATLAS_MAX / max(img.size)
            img = img.resize((max(1, int(img.size[0] * k)),
                              max(1, int(img.size[1] * k))))
        img.convert("RGB").save(dest / "atlas.png")

    # `include_texture` also controls whether `vt` lines are written, and MuJoCo reads
    # texcoords out of the OBJ.
    obj = trimesh.exchange.obj.export_obj(merged, include_texture=textured,
                                          include_normals=False)
    (dest / f"{dest.name}.obj").write_text(obj if isinstance(obj, str) else obj.decode())
    for junk in list(dest.glob("material*.png")) + list(dest.glob("*.mtl")):
        junk.unlink(missing_ok=True)          # trimesh sidecars; the MJCF binds atlas.png
    if not textured:
        # No atlas: keep the source flat colour (face-weighted over the merged OBJs),
        # or the part renders grey.
        import numpy as np

        kd, w = [], []
        for m in meshes:
            d = getattr(getattr(m.visual, "material", None), "diffuse", None)
            if d is None:
                d = getattr(m.visual, "main_color", None)
            if d is not None:
                kd.append(np.asarray(d, float)[:3] / 255.0)
                w.append(len(m.faces))
        if kd:
            from simsure.refine.convert.build import Converter
            Converter.write_part_colour(dest, np.average(kd, axis=0, weights=w),
                                        "+".join(f"{s}.mtl" for s in stems))
    return {"merged": len(meshes), "missing": missing, "textured": bool(textured)}


def _copy_convex(objs: Path, stems: list[str], dest: Path) -> int:
    """The source's convex hulls for this part, staged but not referenced."""
    n = 0
    for stem in stems:
        f = objs / f"{stem}.obj.convex.stl"
        if not f.exists():
            continue
        (dest / "convex").mkdir(parents=True, exist_ok=True)
        (dest / "convex" / f"{stem}.stl").write_bytes(f.read_bytes())
        n += 1
    return n


def _extract_partseg(zf: zipfile.ZipFile, oid: str, into: Path) -> int:
    """Unpack this object's raw `partseg/<oid>/` (OBJs, MTLs, images) to disk.

    Loaded from disk rather than through a hand-written zip resolver. Their OBJs carry
    `mtllib` sidecars whose `map_Kd` climbs a directory into `../images/`; through a
    custom resolver trimesh returns its 16x8 placeholder instead of the texture and the
    merge still succeeds, with a grey atlas as the only symptom. The filesystem resolver
    is the path trimesh tests, and an object's raw files are ~1 MB.
    """
    n = 0
    prefix = f"{ROOT}/partseg/{oid}/"
    for i in zf.infolist():
        if i.is_dir() or not i.filename.startswith(prefix):
            continue
        t = into / i.filename[len(prefix):]
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_bytes(zf.read(i))
        n += 1
    return n


def rewrite_urdf(text: str, oid: str, obj_of: dict[str, int]) -> str:
    """Their URDF with each link's many `<visual>` replaced by the merged part mesh.

    `obj_of` maps a source OBJ stem to its part label. Joints, origins, axes, limits,
    inertials and the mesh-free `abstract_*` chain are untouched. The kinematics are
    the annotation under test and must reach the converter exactly as released.

    The new filename, `./../partobj/<oid>/<label>/<label>.obj`, is PhysXVerse's own URDF
    form, not a path into this stage (which writes `partobj/<label>/`). It does not need
    to resolve: `parse_urdf_text` reads only the part id from it (`/<label>/<n>.obj`), and
    the converter opens `<stage>/partobj/<label>/<label>.obj` itself
    (`refine.convert.source`), as it does for a PhysXVerse stage.
    """
    root = ET.fromstring(text)
    for el in root.findall("link"):
        vis = el.findall("visual")
        if not vis:
            continue
        labels = set()
        for v in vis:
            mesh = v.find("geometry/mesh")
            if mesh is None:
                continue
            m = _OBJ_NAME.search(mesh.get("filename", ""))
            if m and m.group(1) in obj_of:
                labels.add(obj_of[m.group(1)])
        if len(labels) != 1:
            # Never seen in the release; if their data ever changes, this must be loud
            # rather than silently dropping half a link's geometry.
            raise ValueError(
                f"{oid}: link {el.get('name')} spans part labels {sorted(labels)}; "
                f"the one-mesh-per-link rewrite cannot represent it")
        label = labels.pop()
        for v in vis:
            el.remove(v)
        v = ET.SubElement(el, "visual")
        g = ET.SubElement(v, "geometry")
        ET.SubElement(g, "mesh", {
            "filename": f"./../partobj/{oid}/{label}/{label}.obj", "scale": "1 1 1"})
        ET.SubElement(v, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    return ET.tostring(root, encoding="unicode")


def fetch_object(oid: str, out_dir: Path) -> Path:
    """Stage `oid` into `out_dir/oid`, in the shared PhysXVerse layout."""
    zf = open_archive()
    dest = Path(out_dir) / oid
    dest.mkdir(parents=True, exist_ok=True)

    meta = json.loads(zf.read(f"{ROOT}/finaljson/{oid}.json"))
    urdf = zf.read(f"{ROOT}/urdf/{oid}.urdf").decode()

    parts = part_obj_map(meta)
    obj_of = {stem: label for label, stems in parts.items() for stem in stems}

    # Raw sources land inside the stage and are deleted at the end, so a stage killed
    # mid-merge leaves them where the surrounding `stage_into` already sweeps. It
    # extracts into a private temp directory and only renames a complete stage into
    # place, so a half-written `.src/` is never visible to another reader.
    raw = dest / ".src"
    n_raw = _extract_partseg(zf, oid, raw)
    objs = raw / "objs"

    notes: dict[str, dict] = {}
    try:
        for label, stems in parts.items():
            pdir = dest / "partobj" / str(label)
            note = _merge_part(objs, stems, pdir)
            note["convex"] = _copy_convex(objs, stems, pdir) if note["merged"] else 0
            note["source_objs"] = len(stems)
            notes[str(label)] = note
    finally:
        shutil.rmtree(raw, ignore_errors=True)

    (dest / f"{oid}.json").write_text(json.dumps(meta))
    (dest / f"{oid}.urdf").write_text(rewrite_urdf(urdf, oid, obj_of))
    (dest / "stage_notes.json").write_text(json.dumps(
        {"object_id": oid, "stage_version": STAGE_VERSION,
         "raw_entries": n_raw, "parts": notes}, indent=1))

    # Same guard as PhysXVerse's, for the same reason: a stage that produced no usable
    # geometry must fail here, not as a FileNotFoundError inside the converter one
    # layer down and attributed to the wrong arm.
    if not any(n["merged"] for n in notes.values()):
        raise FileNotFoundError(
            f"{oid}: staged {len(parts)} parts but merged no geometry — the archive "
            f"may be missing this object's partseg/objs")
    return dest


def stage_object(oid: str, fallback_root: Path) -> Path:
    """The directory to pass as ``src_root``; ``<returned>/<oid>`` is the object."""
    return staging.stage_into(oid, fallback_root, cache_root=raw_cache_dir(),
                           fetch_fn=fetch_object, version=STAGE_VERSION)


def is_staged(oid: str, root: Path | None = None) -> bool:
    """Whether the shared cache already holds a complete stage of `oid`."""
    root = root if root is not None else raw_cache_dir()
    return root is not None and staging.marker_ok(Path(root) / oid, oid, STAGE_VERSION)

