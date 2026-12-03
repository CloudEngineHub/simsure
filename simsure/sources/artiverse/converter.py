"""Artiverse through the shared repair ladder (`refine.convert`).

The rungs, the gate battery and what "vanilla" means all live in
`refine.convert.build.Converter`, and every one of them is dataset-independent. What is
dataset-specific is reading the raw asset, which `Converter._load_source` isolates into
six attributes and five accessors. This module supplies those and nothing else, so an
Artiverse arm means exactly what the same PhysXVerse arm means.

Four ways Artiverse differs from PhysXVerse, and what each costs:

* **Metric already.** Their meshes are in metres (fridge 1.749 m, armoire 2.112 m,
  microwave 0.475 m) and origin-centred, so there is no `dimension` field to trust and
  no `scale_convention` caveat class at all. PhysXVerse's whole "scale by declared
  height, absorb the error into width/depth" apparatus is inert here — see
  :meth:`ArtiverseConverter.compute_frame`.
* **Z-up, not Y-up.** glTF's Y-up convention does not apply; their URDFs stand up in Z.
* **Real per-part densities.** `material.json` is keyed by part id and carries a
  material class plus a kg/m^3 density. PhysXVerse ships free-text we regex. So S0's
  mass here is genuinely theirs, which is a stronger baseline than PhysXVerse can
  offer, where no arm is mass-vanilla.
* **One link per part, several visual meshes per link.** PhysXVerse is one OBJ per
  part under `partobj/<n>/<n>.obj`; Artiverse splits a link by material into
  `objs/<pid>_<name>__materialK.obj`. :meth:`ArtiverseConverter.mesh` concatenates
  them, so a part id still addresses exactly one mesh downstream.

Their collision tags point at the raw visual OBJ (verified on the sampled assets), so
S0's "visual as collider" is their real shipped behaviour and not an assumption we
imposed — the same footing the PhysXVerse vanilla arms stand on.

`simsure run artiverse` runs it; this module only supplies the reader.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import trimesh

from simsure.priors.overlay import prior_overlay_dir
from simsure.sources import artiverse as _artiverse
from simsure.refine.convert.build import Converter
from simsure.refine.convert.urdf import Joint, Link, parse_urdf_text
from simsure.refine.convert.joints import RANK_UNKNOWN
from simsure.refine.convert.roles import DEFAULT_DENSITY

#: The extracted dataset. `manifest.json` (all roots) and `subset_v1.json` (a stratified
#: pilot covering every category and source) sit beside `data/`.
DATA_ROOT = _artiverse.root()

#: `link_<pid>_<name>` — Artiverse's link naming, and the only place a part id comes
#: from. Their `articulations.json` keys the same integer as `pid`, and `material.json`
#: keys it as a string, so one integer addresses a part in all three files.
_LINK_RE = re.compile(r"^link_(\d+)_(.+)$")


#: Category -> how the object meets the world, for the profile axis.
#:
#: Why a table and not a VLM call: `grounding_class` decides the profile, and the
#: profile decides which gates an object is even asked: `standing` runs G1/G6/G6b and
#: free-base A8; `mounted` runs none of them, because gravity settling is meaningless
#: for a wall cabinet. Artiverse ships no `object_prior.json`, so without a prior every
#: object reads `unknown`, which `profiles.DEFAULT_GROUNDING`
#: scores as `standing`. That is the documented safe abstention (a wrong `standing`
#: fails visibly; a wrong `unposed` hides a real toppling defect), but it collapses the
#: 2x3 profile product to a single cell for the whole dataset.
#:
#: Grounding is overwhelmingly a property of the category, not of the instance, and
#: Artiverse has clean category names for every object (84 categories). So this is one
#: decision per category for the axis that changes which gates run, and it covers the
#: whole release.
#:
#: This is a heuristic and is tagged as one (`grounding_source:
#: artiverse_category_table`). It does not replace the object prior: it supplies only
#: grounding, not the prior's per-part mass, and a real prior beside an asset still wins:
#: see :meth:`ArtiverseConverter._prior_fields`. Judgement calls are marked below so a
#: reviewer can argue with the specific ones rather than the whole table.
_MOUNTED = {
    # wall / ceiling / built-in / fixed to a fixture: not on the floor at all
    "ceiling_fan", "door", "monitor_arm", "picture_frame", "switch", "towel_ring",
    "wall_cabinet", "wall_clock", "window",
    # a faucet is bolted to a basin or deck, never free-standing
    "faucet",
}
_UNPOSED = {
    # no canonical upright: handheld things that lie however they land
    "cap_pen", "mechanical_pen", "clasp_knife", "scissors", "pliers", "wrench",
    "eyeglasses", "flashlight", "lighter", "memory_stick", "remote",
    "game_controller", "camera",
    # JUDGEMENT: a folded ladder has no upright it holds; upright is its USE pose
    "telescoping_ladder",
    # JUDGEMENT: a skateboard rests wheels-down but is as often on its side
    "skateboard",
}
#: everything else is `standing` — furniture, appliances, bins, seating, and the
#: tabletop objects that do have a canonical upright (bottle, toaster, laptop, stapler)
GROUNDING_BY_CATEGORY_SOURCE = "artiverse_category_table"

#: Categories that are fixed to a wall, ceiling or fixture by definition, with the
#: support the scene should use. For these the table beats any VLM answer that is not
#: `mounted`: the VLM calls most wall cabinets floor/tabletop and some towel rings and
#: switches `loose`. Gates come out the same for `unposed`, but the exported support
#: label must say mounted.
#: Not here: `picture_frame` (often a tabletop stand) and `monitor_arm` (desk-clamped);
#: those keep the prior's answer like every other category.
MOUNTED_BY_DEFINITION: dict[str, str] = {
    "wall_cabinet": "wall", "wall_clock": "wall", "towel_ring": "wall",
    "switch": "wall", "ceiling_fan": "ceiling",
    "door": "builtin", "window": "builtin", "faucet": "builtin",
}
GROUNDING_OVERRIDE_SOURCE = "category_table_override"

#: `wall_cabinet` is not wall-only in Artiverse: of 204, only 78 are under 0.40 m deep
#: (upper-cabinet depth); the rest include base, corner and 1.8 m pantry units with toe
#: kicks. All are fixed into a cabinet run, so the grounding stays `mounted`, but the
#: overridden support follows depth: shallow -> `wall`, deep -> `builtin`.
WALL_UNIT_MAX_DEPTH_M = 0.40


def grounding_for(category: str) -> str:
    """`standing` / `unposed` / `mounted` for an Artiverse category."""
    c = (category or "").strip().lower()
    if c in _MOUNTED:
        return "mounted"
    if c in _UNPOSED:
        return "unposed"
    return "standing"


def _mtl_kd(obj: Path) -> tuple[float, float, float] | None:
    """The Kd of an OBJ's material when its .mtl also sets `map_Kd`, else None.

    Read from the source .mtl, not from trimesh: trimesh reports diffuse 0.4 for every
    textured material whatever the file says. Artiverse ships one material per OBJ."""
    try:
        with open(obj, "r", errors="ignore") as fh:
            lib = next((ln.split(None, 1)[1].strip() for ln in fh
                        if ln.startswith("mtllib ")), None)
        mtl = obj.parent / lib if lib else obj.with_suffix(".mtl")
        # per `newmtl` block: the Kd that goes with this texture, not the last one
        blocks, cur = [], None
        for ln in mtl.read_text(errors="ignore").splitlines():
            t = ln.split()
            if not t:
                continue
            if t[0] == "newmtl":
                cur = {"kd": None, "map": False}
                blocks.append(cur)
            elif cur is not None and t[0] == "Kd" and len(t) >= 4:
                cur["kd"] = tuple(float(x) for x in t[1:4])
            elif cur is not None and t[0] == "map_Kd":
                cur["map"] = True
        return next((b["kd"] for b in blocks if b["map"]), None)
    except (OSError, ValueError):
        return None


def _glb_looks(glb: Path) -> tuple[dict[str, tuple[tuple[float, float, float], bool]], bool]:
    """``({material name: (baseColorFactor rgb, has a baseColorTexture)}, has COLOR_0)``
    from a part's GLB.

    The GLB (`urdf_w_collider/glbs/<stem>.glb`) is what Artiverse's split OBJ/MTL files
    were made from, and the split loses colour: some objects have a flat MTL Kd that is
    not the GLB colour (e.g. a display's light blue-grey `material_0` exported as
    Kd 1 1 1), a textured Kd that is not the GLB tint, or vertex colours the OBJ does not
    carry. Read from the JSON chunk only;
    ``({}, False)`` when unreadable."""
    import json
    import struct
    try:
        b = glb.read_bytes()
        j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
    except (OSError, ValueError, struct.error):
        return {}, False
    out = {}
    for i, m in enumerate(j.get("materials") or []):
        pbr = m.get("pbrMetallicRoughness") or {}
        rgb = tuple(float(c) for c in (pbr.get("baseColorFactor") or [1, 1, 1, 1])[:3])
        out[m.get("name") or f"material_{i}"] = (rgb, "baseColorTexture" in pbr)
    vcol = any("COLOR_0" in (p.get("attributes") or {})
               for me in j.get("meshes") or [] for p in me.get("primitives") or [])
    return out, vcol


#: GLB (Y-up) -> the split OBJ's frame (Z-up): (x, y, z) -> (x, -z, y)
_GLB_TO_OBJ = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def _glb_colour_faces(glb: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """(face centroids, face rgb) of every `COLOR_0` primitive in a GLB, node transforms
    applied; None if there are none. Decoded from the binary chunk: trimesh's glTF
    loader keeps the material and drops `COLOR_0`."""
    import json
    import struct
    try:
        b = glb.read_bytes()
        n = struct.unpack("<I", b[12:16])[0]
        j = json.loads(b[20:20 + n])
    except (OSError, ValueError, struct.error):
        return None
    base = 20 + n + 8
    dts = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
           5125: np.uint32, 5126: np.float32}
    ncs = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt, nc = np.dtype(dts[a["componentType"]]), ncs[a["type"]]
        item = dt.itemsize * nc
        stride = bv.get("byteStride") or item
        off = base + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.frombuffer(b, np.uint8, stride * (a["count"] - 1) + item, off)
        x = np.lib.stride_tricks.as_strided(raw, (a["count"], item), (stride, 1))
        x = np.ascontiguousarray(x).view(dt).reshape(a["count"], nc).astype(float)
        return x / np.iinfo(dt).max if dt.kind in "iu" and a.get("normalized") else x

    def local(nd):
        if "matrix" in nd:
            return np.asarray(nd["matrix"], float).reshape(4, 4).T
        import trimesh
        M = trimesh.transformations.quaternion_matrix(
            np.roll(nd.get("rotation", [0, 0, 0, 1]), 1))
        M[:3, :3] = M[:3, :3] * np.asarray(nd.get("scale", [1, 1, 1]), float)
        M[:3, 3] = nd.get("translation", [0, 0, 0])
        return M

    nodes = j.get("nodes") or []
    parent = {c: p for p, nd in enumerate(nodes) for c in nd.get("children", [])}
    cen, col = [], []
    try:
        for k, nd in enumerate(nodes):
            if "mesh" not in nd:
                continue
            W, q = np.eye(4), k
            while q is not None:
                W = local(nodes[q]) @ W
                q = parent.get(q)
            for p in j["meshes"][nd["mesh"]]["primitives"]:
                at = p.get("attributes") or {}
                if "COLOR_0" not in at or p.get("mode", 4) != 4:
                    continue
                v = acc(at["POSITION"]) @ W[:3, :3].T + W[:3, 3]
                f = (acc(p["indices"]).astype(int).reshape(-1, 3) if "indices" in p
                     else np.arange(len(v)).reshape(-1, 3))
                cen.append(v[f].mean(axis=1))
                col.append(acc(at["COLOR_0"])[f[:, 0], :3])
    except (KeyError, IndexError, ValueError, TypeError):
        return None
    return (np.concatenate(cen), np.concatenate(col)) if cen else None


def _glb_face_colours(glb: Path, m) -> np.ndarray | None:
    """Per-face rgb of ``m`` from the GLB's vertex colours (`COLOR_0`), or None.

    A few objects colour by vertex, which the split OBJ drops. Their colours are
    constant per face, so each face of ``m`` takes the colour of the
    GLB face at the same centroid, in the GLB frame or rotated to the OBJ's Z-up one.
    None when the GLB has no vertex colours or some face has no match within 1e-4 of
    the bbox diagonal."""
    from scipy.spatial import cKDTree
    got = _glb_colour_faces(glb)
    if got is None or not len(m.faces):
        return None
    cen, col = got
    tol = 1e-4 * max(float(np.linalg.norm(m.extents)), 1e-9)
    for R in (_GLB_TO_OBJ, np.eye(3)):
        d, i = cKDTree(cen @ R.T).query(m.triangles_center)
        if np.all(d <= tol):
            return col[i]
    return None


def _palette_visual(m, face_rgb: np.ndarray) -> None:
    """Give ``m`` a palette texture: one 4x4 texel tile per distinct face colour, every
    vertex's UV at the centre of its colour's tile. Visual only: vertices and faces are
    untouched. Used when a part merges several looks (`mesh`), so trimesh's concatenate
    packs them into the one atlas the single `p<label>_vis` material binds, instead of
    keeping one colour for the whole part (about a third of objects). A vertex shared
    by faces of different colours takes its first face's colour."""
    import trimesh
    from PIL import Image
    face_rgb = np.round(np.clip(np.asarray(face_rgb, float), 0, 1) * 255).astype(np.uint8)
    pal, idx = np.unique(face_rgb, axis=0, return_inverse=True)
    idx = np.asarray(idx).reshape(-1)
    n, T = len(pal), 4
    a = np.zeros((T, n * T, 3), np.uint8)
    for k, c in enumerate(pal):
        a[:, k * T:(k + 1) * T] = c
    vtile = np.zeros(len(m.vertices), int)
    v, first = np.unique(np.asarray(m.faces).reshape(-1), return_index=True)
    vtile[v] = idx[first // 3]
    uv = np.column_stack([(vtile + 0.5) / n, np.full(len(vtile), 0.5)])
    m.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.SimpleMaterial(image=Image.fromarray(a)))


def _bake_tint(m, obj: Path, log: list, kd=None) -> None:
    """Multiply a textured material's image by its source Kd, in place.

    MuJoCo (and the exported .mtl) shows a texture at Kd 1; a part's materials are packed
    into one atlas, so a per-material tint can only survive by being baked into its own
    pixels. 96 % of Artiverse textured materials set Kd 1 (nothing to do); a few set a
    real tint (e.g. 0.57 grey, 0.50/0.50/0.78 blue). Kd 0 next to a texture would render
    black and is treated as unset. Visual only: vertices and faces are untouched.
    ``kd`` overrides the MTL (the GLB's baseColorFactor, see `_glb_looks`)."""
    mat = getattr(getattr(m, "visual", None), "material", None)
    img = getattr(mat, "image", None)
    if img is None:
        return
    kd = kd if kd is not None else _mtl_kd(Path(obj))
    if kd is None or all(k >= 0.999 for k in kd) or all(k <= 1e-3 for k in kd):
        return
    a = np.asarray(img.convert("RGBA"), dtype=float)
    a[..., :3] *= np.asarray(kd, dtype=float)
    from PIL import Image
    mat.image = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    log.append(Path(obj).name)


def _urdf_path(root: Path) -> Path:
    """Their URDF, which is named for the model id and not for the directory."""
    d = root / "urdf_w_collider"
    hits = sorted(d.glob("*.urdf"))
    if not hits:
        raise FileNotFoundError(f"no .urdf under {d}")
    return hits[0]


class ArtiverseConverter(Converter):
    """`Converter` reading an Artiverse model dir.

    ``oid`` is the dataset-relative root, ``<category>/<source>/<id>``, and
    ``src_root`` is the directory holding ``data/`` (default :data:`DATA_ROOT`). That
    keeps one string identifying an object everywhere — records, shards and reports —
    the way a PhysXVerse ``oid`` does.
    """

    # ---- the source contract -------------------------------------------------
    def _load_source(self, oid: str, src_root: Path | None) -> None:
        root = Path(src_root or DATA_ROOT)
        # accept both a root holding `data/` and a direct path to the model dir
        self.src = root / "data" / oid if (root / "data" / oid).is_dir() else root / oid
        if not self.src.is_dir():
            raise FileNotFoundError(f"no Artiverse model dir for {oid!r} under {root}")

        urdf = _urdf_path(self.src)
        self.model_id = urdf.stem
        self.links, self.joints = parse_urdf_text(urdf.read_text())

        # Part id comes from the link name, not the mesh filename. `parse_urdf_text`'s
        # regex is PhysXVerse's `partobj/<n>/<n>.obj` and matches nothing here, so
        # every link would arrive with `mesh_part=None` and the converter would see an
        # object with no geometry, silently. So it is re-derived here.
        self._part_files: dict[int, list[Path]] = {}
        objs = self.src / "urdf_w_collider" / "objs"
        by_link = _visual_meshes(urdf.read_text())
        #: links that name a part id but carry no geometry — their multi-DoF proxies
        self.proxy_links: list[str] = []
        #: per part: "textured" | "colour" | "grey" (see `texture_for`)
        self.texture_status: dict[str, str] = {}
        #: material OBJs whose source Kd tint was baked into their texture (`_bake_tint`)
        self.texture_tinted: list[str] = []
        #: parts whose several looks were packed through a palette texture (`mesh`)
        self.texture_palette: list[str] = []
        #: material OBJs whose colour came from the GLB, not the split MTL (`_glb_looks`)
        self.texture_glb_colour: list[str] = []
        for name, link in self.links.items():
            m = _LINK_RE.match(name)
            if not m:
                continue
            files = [objs / Path(f).name for f in by_link.get(name, []) ]
            files = [f for f in files if f.exists()]
            if not files:
                # A geometry-less link is a pivot, not a part. Artiverse encodes a
                # multi-DoF joint as an intermediate body plus the real link, and both
                # are named for the same part:
                #   link_3_switch__universal_axis1_proxy   (mass 1e-06, no <visual>)
                #   link_3_switch                          (the geometry)
                # Assigning `mesh_part` from the name alone gives both `mesh_part=3`, so
                # the converter emits mesh `p3` twice and MuJoCo refuses the model
                # ("repeated name 'p3' in mesh"), on every multi-DoF mechanism
                # (universal, cylindrical, multi_dof).
                #
                # Leaving `mesh_part=None` is not a workaround: it is what the link is.
                # `_insert_pivots` then leaves it alone (already a pivot) and the chain
                # comes out as the converter's own compound-articulation shape, which
                # `dof_trials`/`target_dof_index` already sweep per DOF.
                self.proxy_links.append(name)
                continue
            pid = int(m.group(1))
            link.mesh_part = pid
            self._part_files[pid] = files

        cat, source = oid.split("/")[0], oid.split("/")[1]
        self.meta = {
            "object_name": cat.replace("_", " "),
            "category": cat,
            "source": source,
            # No declared dimension exists in Artiverse, and that is not a defect here:
            # the meshes are already metric, so `_declared_dims()` returning None is
            # the right answer and `compute_frame` below never consults it.
            "dimension": None,
            # Their ranges are on the URDF joints themselves, including the ones
            # PhysXVerse would call `continuous`, so there is nothing to recover.
            "group_info": {},
        }

        mats = {}
        f = self.src / "material.json"
        if f.exists():
            try:
                mats = json.loads(f.read_text())
            except (ValueError, OSError):
                mats = {}
        self._materials = mats

        self.part_meta = {}
        for name, link in self.links.items():
            if link.mesh_part is None:
                continue
            pid = link.mesh_part
            mm = mats.get(str(pid)) or {}
            self.part_meta[pid] = {
                "label": pid,
                # `link_6_handle` -> "handle". This is what HANDLE_RE and the leaf-role
                # heuristics read, and Artiverse names parts semantically (base, drawer,
                # door, handle, shelf, lid), so the role signal is free here where
                # PhysXVerse has to infer it.
                "name": (_LINK_RE.match(name).group(2) or "").replace("_", " "),
                "material": mm.get("material") or mm.get("exterior_material") or "",
                "submaterial": mm.get("submaterial") or "",
                # kg/m^3 straight from them; `density_of` below reads this field and
                # never the free-text one PhysXVerse parses.
                "density_kg_m3": mm.get("density"),
                "priority_rank": RANK_UNKNOWN,
            }

        self._attach_world()
        self._insert_pivots()

        slug = re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_")[:26]
        self.name = f"av_{slug}_{self.model_id[:6]}"

    def _attach_world(self) -> None:
        """Add the mesh-less ``l_world`` root PhysXVerse URDFs ship and Artiverse's do not.

        `Converter.run` finds the carcass with
        ``next(j for j in self.joints if j.parent == "l_world")`` — a bare `next`, so a
        missing root is a `StopIteration` with no message. PhysXVerse writes a mesh-less ``l_world`` link plus a `fixed`
        ``l_world -> <carcass>`` joint; Artiverse just makes the carcass the URDF root.
        Synthesising their shape keeps the fix in the adapter, where the dataset
        difference actually is, instead of special-casing the shared converter.

        The root is the link that is never a child. When their graph has several
        (disconnected parts do occur), the one owning the largest subtree wins and the
        rest are recorded — welding the wrong component to the world would silently
        make the real carcass a floating leaf.
        """
        children = {j.child for j in self.joints}
        roots = [n for n in self.links if n not in children]
        if not roots:
            raise ValueError(f"{self.src.name}: URDF has no root link (cycle?)")

        kids: dict[str, list[str]] = {}
        for j in self.joints:
            kids.setdefault(j.parent, []).append(j.child)

        def subtree(n: str) -> int:
            seen, stack = set(), [n]
            while stack:
                c = stack.pop()
                if c in seen:
                    continue
                seen.add(c)
                stack.extend(kids.get(c, []))
            return len(seen)

        roots.sort(key=lambda n: (-subtree(n), n))
        root = roots[0]
        #: the components not welded to the world. `self.notes` does not exist yet
        #: (`_load_source` runs before `__init__` initialises it), so this is carried
        #: as an attribute and folded into the record by `run`'s caller.
        self._extra_roots = roots[1:]

        self.links["l_world"] = Link(name="l_world", mesh_part=None)
        self.joints.append(Joint("joint_fixed_world1", "fixed", "l_world", root,
                                 np.zeros(3), None, None, None))

    def _insert_pivots(self) -> None:
        """Split every movable joint into PhysXVerse's pivot + fixed-child pair.

        Their URDFs never put a mesh on a moving link. A DOF goes
        ``l_1 --prismatic--> abstract_1_0 --fixed--> l_0``, where ``abstract_1_0`` is a
        mesh-less pivot and ``l_0`` carries the geometry. Artiverse instead points the
        movable joint straight at the mesh-bearing link.

        The converter reads that difference as *absence of geometry*: `_articulations`
        treats ``_fixed_child(j.child) is not None`` as "this link carries the mesh",
        so every Artiverse leaf without a handle child would be dropped with "movable
        joint ... reaches no mesh-bearing link": a plain door or drawer would lose the one
        joint the object exists to test.

        Rewriting the topology here, rather than teaching the shared converter a second
        shape, is deliberate: target selection, group welding, handle recovery and the
        rest are tuned and measured against the pivot form, and a second accepted shape
        would be a second untested path through all of it.

        Offsets stay zero on both halves. Artiverse meshes are in global coordinates
        and its movable joints already declare a zero origin, so there is no
        pivot-cancelling offset to carry — which is also why `_weld_groups`'s
        "intra-group fixed joint has nonzero origin" warning stays silent here.
        """
        from simsure.refine.convert.urdf import MOVABLE_TYPES

        for j in list(self.joints):
            if j.type not in MOVABLE_TYPES:
                continue
            child = self.links.get(j.child)
            if child is None or child.mesh_part is None:
                continue                      # already a pivot; nothing to split
            parent_pid = (self.links.get(j.parent) or Link("")).mesh_part
            pivot = f"abstract_{parent_pid}_{child.mesh_part}"
            self.links[pivot] = Link(name=pivot, mesh_part=None)
            # The pivot-cancelling offset, and it is not optional.
            #
            # Artiverse meshes are in global coordinates while the movable joint carries
            # the hinge's global position. Inserting a pivot puts the pivot body at that
            # origin, and the leaf's already-global mesh would be offset by it a second
            # time, emitting the door in front of its carcass (A7 `detached_links`; no
            # repair rung moves a body frame, so the ladder could not fix it).
            #
            # PhysXVerse's own URDF ships the cancellation on this joint; `_weld_groups`
            # calls it "the deliberate pivot-cancelling offset". Artiverse's fixed joints
            # are all zero-origin, because these pivots are ours, so the cancellation is
            # ours to supply.
            self.joints.append(Joint(f"{j.name}_fix", "fixed", pivot, j.child,
                                     -np.asarray(j.origin, float), None, None, None))
            j.child = pivot                   # the DOF now drives the pivot

    def _prior_root_dir(self) -> Path | None:
        root = _artiverse.prior_root()
        if root is None:
            return None
        d = Path(root) / self.oid
        return d if any((d / f).is_file() for f in self.PRIOR_ANSWER_FILES) else None

    @property
    def prior_dir(self) -> Path:
        """`<[sources.artiverse] prior_root>/<oid>/` when it holds an answer, else the release dir.

        The release tree is shared and read-only, so a prior generated for Artiverse is
        written beside it. The release dir stays the fallback so a prior shipped there
        later is still read; with neither, the category table supplies grounding.
        The prior overlay (`priors.overlay.prior_overlay_dir`) wins over both.
        """
        return (self._overlay_prior_dir() or self._prior_root_dir() or self.src)

    def _overlay_prior_dir(self) -> Path | None:
        """`<overlay>/artiverse/<oid>/` when it holds an answer. Artiverse ids are
        `category/source/hash`, unique in their own store, so no content match."""
        return prior_overlay_dir("artiverse", self.oid)

    @property
    def prior_source(self) -> str:
        if self._overlay_prior_dir() is not None:
            return "overlay"
        return "prior_root" if self._prior_root_dir() is not None \
            else super().prior_source

    def _depth_m(self) -> float | None:
        """Front-to-back extent of the whole object, metres, in their frame (Y is depth:
        see `compute_frame`). None when no part has geometry."""
        vs = [m.vertices for m in (self.mesh(p) for p in self.part_meta) if m is not None]
        if not vs:
            return None
        v = np.concatenate(vs)
        return float(v[:, 1].max() - v[:, 1].min())

    def _mounted_support(self, cat: str) -> str:
        """The support an overridden by-definition object gets. `wall_cabinet` splits by
        depth (see WALL_UNIT_MAX_DEPTH_M); the other categories have one answer."""
        if cat == "wall_cabinet":
            d = self._depth_m()
            if d is not None and d >= WALL_UNIT_MAX_DEPTH_M:
                return "builtin"
        return MOUNTED_BY_DEFINITION[cat]

    def _prior_fields(self) -> dict:
        """Grounding from the category table, unless a real prior is found.

        Order matters and is deliberate: a per-object prior (see `prior_dir`) wins outright.
        The table only fills the axis when nothing answered it, so generating real
        priors later strictly overrides this without a code change, and the two are
        always distinguishable by `grounding_source`.

        The prior's per-part mass is untouched by this: it needs a real prior and is a
        no-op on Artiverse without one. `grounding_class` and the mass hypothesis are two
        different things the same file happens to carry, and supplying one must not be
        reported as supplying the other.
        """
        from simsure.core import profiles as _p

        fields = super()._prior_fields()
        cat = (self.meta.get("category") or "").strip().lower()
        if fields.get(_p.GROUNDING_KEY) in (None, "", "unknown"):
            fields[_p.GROUNDING_KEY] = grounding_for(cat)
            fields[_p.GROUNDING_SOURCE_KEY] = GROUNDING_BY_CATEGORY_SOURCE
        elif fields.get(_p.GROUNDING_KEY) != "mounted" and cat in MOUNTED_BY_DEFINITION:
            # The one place the table beats an answered prior; see
            # MOUNTED_BY_DEFINITION. The VLM's own answer stays on the record.
            fields["grounding_vlm"] = fields[_p.GROUNDING_KEY]
            fields["support_vlm"] = fields.get(_p.SUPPORT_KEY)
            fields["grounding_source_vlm"] = fields.get(_p.GROUNDING_SOURCE_KEY)
            fields[_p.GROUNDING_KEY] = "mounted"
            fields[_p.SUPPORT_KEY] = self._mounted_support(cat)
            fields[_p.GROUNDING_SOURCE_KEY] = GROUNDING_OVERRIDE_SOURCE
        return fields

    def _copy_record(self) -> None:
        """Artiverse ships no single object-metadata file, so assemble one.

        `material.json` and `<id>.articulations.json` between them are what their
        record actually is; the object-level fields (category, source, id) live only in
        the directory path. Written out together so a converted asset still answers
        "what did the dataset say about this object" without the dataset mounted.
        """
        art = {}
        f = self.src / f"{self.model_id}.articulations.json"
        if f.exists():
            try:
                art = json.loads(f.read_text())
            except (ValueError, OSError):
                art = {}
        (self.out / "record.json").write_text(json.dumps({
            "dataset": "artiverse",
            "object_id": self.oid,
            "model_id": self.model_id,
            "category": self.meta.get("category"),
            "source": self.meta.get("source"),
            "material": self._materials,
            "articulations": art.get("articulations"),
            "connectivity": art.get("connectivity"),
            "unwelded_roots": self._extra_roots,
            # their multi-DoF intermediates; carried so a reader can tell a
            # 2-DoF mechanism from a 1-DoF one without re-reading the URDF
            "proxy_links": self.proxy_links,
            "texture_status": self.texture_status,
            "texture_tinted": self.texture_tinted,
            "texture_palette": self.texture_palette,
            "texture_glb_colour": self.texture_glb_colour,
        }, indent=1))

    # ---- the five accessors --------------------------------------------------
    def mesh(self, part: int):
        """Every visual OBJ of this link, concatenated into one mesh.

        A link split by material is still one part downstream (one collider, one mass,
        one row in every record), so the split has to be undone here rather than
        leaking into the part id space.

        Colour comes from the part's GLB where it has one (`_glb_looks`): the textured
        tint, the flat colour and vertex colours. When the merged part carries more than
        one look (several flat colours, flat next to textured, or vertex colours), each
        untextured piece gets a palette texture (`_palette_visual`) so the concatenate
        packs every look into the one atlas; otherwise a flat piece keeps its colour as
        the material diffuse, which `texture_for` reads. Geometry is never touched.
        """
        if part not in self._cache:
            files = self._part_files.get(part) or []
            loaded, faces_rgb = [], []
            glbs: dict[str, tuple] = {}
            for f in files:
                try:
                    m = trimesh.load(f, force="mesh", process=False)
                except Exception:                                   # noqa: BLE001
                    continue
                if m is None or not len(getattr(m, "vertices", ())):
                    continue
                stem, _, mname = Path(f).stem.partition("__")
                glb = self.src / "urdf_w_collider" / "glbs" / f"{stem}.glb"
                if stem not in glbs:
                    glbs[stem] = _glb_looks(glb)
                looks, vcol = glbs[stem]
                look = looks.get(mname)
                mat = getattr(m.visual, "material", None)
                if getattr(mat, "image", None) is not None:
                    _bake_tint(m, f, self.texture_tinted, kd=look[0] if look else None)
                    loaded.append(m)
                    faces_rgb.append(None)
                    continue
                kd = np.asarray(getattr(mat, "diffuse", None) if mat is not None else
                                [255, 255, 255], float)[:3] / 255.0
                rgb = np.asarray(look[0], float) if look else kd
                if look and not np.allclose(rgb, kd, atol=0.01):
                    self.texture_glb_colour.append(Path(f).name)
                fc = _glb_face_colours(glb, m) if vcol else None
                if fc is not None:
                    fc = fc * rgb
                    self.texture_glb_colour.append(Path(f).name + ":vertex")
                else:
                    fc = np.tile(rgb, (len(m.faces), 1))
                loaded.append(m)
                faces_rgb.append(fc)
            flat = [np.round(fc * 255) for fc in faces_rgb if fc is not None]
            distinct = {tuple(c) for fc in flat for c in np.unique(fc, axis=0)}
            if flat and (len(distinct) > 1 or len(flat) < len(loaded)):
                for m, fc in zip(loaded, faces_rgb):
                    if fc is not None:
                        _palette_visual(m, fc)
                self.texture_palette.append(str(part))
            else:
                for m, fc in zip(loaded, faces_rgb):
                    if fc is not None and getattr(m.visual, "material", None) is not None:
                        m.visual.material.diffuse = np.append(
                            np.round(fc[0] * 255), 255).astype(np.uint8)
            if not loaded:
                self._cache[part] = None
            elif len(loaded) == 1:
                self._cache[part] = loaded[0]
            else:
                self._cache[part] = trimesh.util.concatenate(loaded)
        return self._cache[part]

    def texture_for(self, part: int, mesh_dir: Path) -> str | None:
        """The part's look: its packed texture, else a flat colour, else ``None`` (grey).

        Artiverse ships one OBJ + MTL + texture per material (`urdf_w_collider/objs/`),
        and :meth:`mesh` concatenates a link's materials into one part. trimesh's
        concatenate already packs their images into one atlas and rewrites the UVs, so a
        part needs one MuJoCo material, and the geom stays the single `p<label>_vis` that
        colliders, multijoint, grasp intents and the export all key on. Nothing here
        touches geometry: the OBJ the caller exported is read, never rewritten.

        - ``textured``: the packed atlas, bound only if the exported OBJ carries UVs (a
          part the converter rebuilt, e.g. thickened or hulled, has fresh vertices and
          no `vt`; a texture on it would render as garbage). Material ``rgba`` stays 1:
          the packed material's diffuse is trimesh's 0.4 default, and multiplying a
          texture by it darkens every part.
        - ``colour``: no usable UVs (or no image) -> the texture's mean colour, else the
          source Kd, as a flat material.
        - ``grey``: nothing to go on; the caller keeps its default ``rgba``.

        Recorded per part in ``texture_status`` (written to `record.json`).
        """
        import hashlib
        import io

        m = self.mesh(part)
        if m is None:
            self.texture_status[str(part)] = "grey"
            return None
        vis = getattr(m, "visual", None)
        mat = getattr(vis, "material", None)
        img = getattr(mat, "image", None)
        uv = getattr(vis, "uv", None)
        if img is not None and uv is not None and len(uv) == len(m.vertices) \
                and self._exported_has_uv(part, mesh_dir):
            buf = io.BytesIO()
            img.convert("RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB").save(
                buf, format="PNG")
            data = buf.getvalue()
            digest = hashlib.md5(data).hexdigest()[:12]           # noqa: S324 - not security
            name = f"tex_{digest}"
            if digest not in self._textures:
                self._textures[digest] = name
                (mesh_dir / f"{name}.png").write_bytes(data)
                self.assets.append(f'    <texture name="{name}" type="2d" file="{name}.png"/>')
                self.assets.append(f'    <material name="mat_{digest}" texture="{name}" '
                                   f'specular="0.2" shininess="0.3"/>')
            self.texture_status[str(part)] = "textured"
            return f"mat_{digest}"
        rgb = None
        if img is not None:
            a = np.asarray(img.convert("RGB"), dtype=float).reshape(-1, 3)
            if len(a):
                rgb = a.mean(axis=0) / 255.0
        if rgb is None:
            kd = getattr(mat, "diffuse", None)
            if kd is not None and len(kd) >= 3:
                rgb = np.asarray(kd[:3], dtype=float) / 255.0
        if rgb is None:
            self.texture_status[str(part)] = "grey"
            return None
        hexc = "".join(f"{int(round(c * 255)):02x}" for c in rgb)
        name = f"mat_rgb_{hexc}"
        if name not in self._textures:
            self._textures[name] = name
            self.assets.append(f'    <material name="{name}" rgba="{rgb[0]:.4g} {rgb[1]:.4g} '
                               f'{rgb[2]:.4g} 1" specular="0.2" shininess="0.3"/>')
        self.texture_status[str(part)] = "colour"
        return name

    @staticmethod
    def _exported_has_uv(part: int, mesh_dir: Path) -> bool:
        """Whether the visual OBJ the caller just exported for ``part`` has `vt` lines.
        The two emit paths name it `p<label>_vis.obj` (colliders from CoACD) or
        `p<label>.obj` (visual is the collider); a handle exported as `handle_bar.obj`
        is checked under that name too."""
        for n in (f"p{part}_vis.obj", f"p{part}.obj"):
            f = Path(mesh_dir) / n
            if f.is_file():
                with open(f, "rb") as fh:
                    return any(line.startswith(b"vt ") for line in fh)
        f = Path(mesh_dir) / "handle_bar.obj"
        if f.is_file():
            with open(f, "rb") as fh:
                return any(line.startswith(b"vt ") for line in fh)
        return False

    def source_density(self, part: int) -> float | None:
        """Their annotated kg/m^3 (`density_kg_m3`), or None. Read here because the mass
        model's PhysXVerse free-text field is absent on Artiverse parts, which would price
        every part at `DEFAULT_DENSITY`."""
        d = (self.part_meta.get(part) or {}).get("density_kg_m3")
        try:
            d = float(d)
        except (TypeError, ValueError):
            return None
        return d if np.isfinite(d) and d > 0 else None

    def density_of(self, part: int) -> float:
        """Their annotated kg/m^3, which is real data rather than parsed prose."""
        d = (self.part_meta.get(part) or {}).get("density_kg_m3")
        try:
            d = float(d)
        except (TypeError, ValueError):
            return DEFAULT_DENSITY
        return d if np.isfinite(d) and d > 0 else DEFAULT_DENSITY

    def group_range(self, j: Joint):
        """None: their URDF carries `lower`/`upper` on every movable joint.

        PhysXVerse needs `group_info` because its URDF drops the range for continuous
        joints. Nothing is dropped here, so recovering a range would mean inventing
        one — and `degenerate_range` is the repair that is supposed to own
        widening an unopenable range, in the open where it can be attributed.
        """
        return None

    #: Artiverse's authored frame: X = width, Y = depth, Z = up, uniform across the
    #: release. Not a guess and not a per-object heuristic: measured by part role,
    #: which is the only test that cannot be confounded by "the longest axis is up"
    #: (a desk is wider than it is tall):
    #:
    #:   door hinge (parallel to up)         Z  82.3 %   (n=532)
    #:   drawer slide (perpendicular to up)  Y  99.2 %   (n=2088)
    #:   lid hinge (perpendicular to up)     X  87.8 %   (n=41)
    #:
    #: over 1,200 objects, and Z-dominant for doors / Y-dominant for drawers in all
    #: nine sources separately — so this is the dataset's convention, not one
    #: pipeline's. The residual 17.7 % of X "doors" are drop-down oven and dishwasher
    #: doors, which really do hinge horizontally.
    #:
    #: The tallest-axis reading is the one that looks ambiguous (X 47.8 % / Z 45.8 %)
    #: and it is the one to distrust: width exceeds height on half of this furniture.
    AXES = {"width": 0, "depth": 1, "up": 2}

    def compute_frame(self):
        """Identity frame at unit scale: they are already metric and already Z-up.

        The PhysXVerse path scales by declared height and rotates from glTF Y-up. Both
        would be damage here: there is no declared dimension to scale by, and
        rotating a Z-up asset lays it on its side — which G1 would then report as a
        rest-pose failure of the asset.

        Depth is pinned to Y by the convention above, not taken as the shallower of
        the two horizontal axes. PhysXVerse's shallower-axis rule picks X on 18.4 % of
        a 500-object sample, rotating those 90 deg about Z relative to the rest of the
        release, and checked against each object's own drawer-slide axis (the slide
        direction is the depth direction) it is wrong on 5.1 %. A per-object heuristic
        cannot beat a convention that holds at 99.2 %, and an inconsistent front is
        worse than a uniform one — everything front-dependent downstream (camera
        framing, the "front faces -X" assumption, clip azimuths) is calibrated on the
        release, not on one asset.
        """
        pts = [self.mesh(l.mesh_part).vertices for l in self.links.values()
               if l.mesh_part is not None and self.mesh(l.mesh_part) is not None]
        if not pts:
            raise ValueError(f"{self.name}: no loadable part meshes")
        self._allv = np.vstack(pts)

        up, s = self.AXES["up"], 1.0
        depth, width = self.AXES["depth"], self.AXES["width"]
        e = np.eye(3)
        R = np.array([e[depth], e[width], e[up]])   # rows: depth->X, width->Y, up->Z
        if np.linalg.det(R) < 0:
            R[1] = -R[1]                            # keep it a proper rotation

        self._axes = {
            "up": "XYZ"[up], "depth": "XYZ"[depth], "width": "XYZ"[width],
            # pinned by the release convention above, never by this object's slides
            "depth_from": "convention",
            # No declaration exists, so there is no residual to report. `None` is the
            # honest value and the static tier reads it as "no caveat"; a 0.0 here
            # would claim a perfect fit to an annotation that was never made.
            "aspect_err": None,
            "aspect_err_kind": "none_declared",
            "frame_rule": "artiverse_zup_metric_ydepth",
            "declared_residual": None,
            "scale_source": "artiverse_metric",
            "declared_h_smallest": None,
            # which evidence fixed the frame, so a reader can retrace it instead of
            # taking the word "convention" on faith
            "up_decided_by": "artiverse_part_role_measurement",
        }
        self._frame_decided_by = "artiverse_part_role_measurement"
        return R, s, up


def _visual_meshes(urdf_text: str) -> dict[str, list[str]]:
    """``{link name: [visual mesh filename, ...]}``, in document order.

    `parse_urdf_text` keeps only the first visual mesh of a link because a PhysXVerse
    link only ever has one. Artiverse links have one per material, so reading only the
    first silently drops most of the geometry of every multi-material part.
    """
    import xml.etree.ElementTree as ET

    out: dict[str, list[str]] = {}
    for el in ET.fromstring(urdf_text).findall("link"):
        files = [m.get("filename") for m in el.findall("visual/geometry/mesh")
                 if m.get("filename")]
        out[el.get("name")] = files
    return out


def converter_for(oid: str, arm: str, out_root: Path, src_root: Path | None = None,
                  **kw) -> ArtiverseConverter:
    """An Artiverse converter for one arm, mirroring `refine.convert.build.converter_for`:
    a named or custom arm (`core.arms.arm_repairs`), or `prim_release`."""
    from simsure.core.arms import PRIM_ARMS, arm_repairs
    from simsure.refine.convert.mjcf_edit import friction_scale

    if arm in PRIM_ARMS:                  # release pipeline, box colliders
        kw = {**kw, "prim_colliders": True}
        reps = PRIM_ARMS[arm]
    else:
        reps = arm_repairs(arm)
    if reps is None:
        raise ValueError(f"unknown Artiverse arm {arm!r}")
    # The same keywords as `refine.convert.build.converter_for`, so an arm means the
    # same build on every source.
    return ArtiverseConverter(oid, out_root, src_root=src_root, repairs=reps,
                              frictionloss_k=friction_scale(), **kw)


def roots(subset: bool = False) -> list[str]:
    """The dataset-relative roots, `<category>/<source>/<id>`.

    Defaults to all of them. `subset_v1.json` is a stratified pilot for wiring checks
    only, so a partial run is never quoted as the release. Ask for it explicitly
    (`subset=True`, `--subset`) and the sample records which it was in its `source`
    field, so a run can always say what it covered. Both are chunked: the download was two tars, so
    the roots live under `chunk1`/`chunk2` and `chunks[].roots` respectively rather
    than in one flat list, and both store them with the `data/` prefix the tar carried.
    Reading either as a flat list yields zero objects and a run that measures nothing.
    """
    f = DATA_ROOT / ("subset_v1.json" if subset else "manifest.json")
    doc = json.loads(f.read_text())
    out: list[str] = []
    if subset:
        for k in sorted(k for k in doc if k.startswith("chunk")):
            out += doc[k]
    else:
        for c in doc.get("chunks", []):
            out += c.get("roots") or []
    seen: set[str] = set()
    got: list[str] = []
    for r in out:
        r = re.sub(r"^data/", "", str(r)).strip("/")
        if r and r not in seen:
            seen.add(r)
            got.append(r)
    return sorted(got)
