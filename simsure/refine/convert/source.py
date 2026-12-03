"""`SourceMixin`: load the staged source, its prior dir, meshes, textures and shipped or
predicted colliders.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import trimesh

from simsure.refine.convert.roles import _UNSET
from simsure.refine.convert.urdf import Group, parse_urdf
from simsure.refine.convert.mass import _prior_info_fields


#: stage-record fields the stager stamps (wording, evidence notes) that do not change the
#: object; a re-stage with newer code may rewrite them (GRUtopia `up_axis_note`)
STAGE_STAMP_KEYS = ("up_axis_note",)


def _same_stage_record(a: bytes, b: bytes) -> bool:
    """Two staged ``<oid>.json`` describe the same object: equal once the stamp fields
    (`STAGE_STAMP_KEYS`) are dropped."""
    try:
        ja, jb = json.loads(a), json.loads(b)
    except ValueError:
        return False
    if not (isinstance(ja, dict) and isinstance(jb, dict)):
        return False
    for k in STAGE_STAMP_KEYS:
        ja.pop(k, None)
        jb.pop(k, None)
    return ja == jb


class SourceMixin:
    """SourceMixin methods of `Converter` (see `build.Converter`)."""

    def _load_source(self, oid: str, src_root: Path) -> None:
        """Read the raw asset and populate the source contract the rest of this class
        assumes. Overridden per dataset; the body here is PhysXVerse's layout.

        The contract is exactly six attributes, and a second dataset supplies them
        rather than re-implementing the ladder:

        ``src``        the raw model dir
        ``meta``       object-level: ``object_name``, ``category``, ``dimension``,
                       ``group_info``
        ``links``      ``{name: Link}``, with ``Link.mesh_part`` keyed to ``part_meta``
        ``joints``     ``[Joint]``
        ``part_meta``  ``{part_id: {name, density, material, priority_rank}}``
        ``name``       the converted asset's directory name

        Everything downstream reads parts through :meth:`mesh`, :meth:`texture_for`,
        :meth:`density_of`, :meth:`group_range` and :meth:`compute_frame`, so a dataset
        whose meshes or scale convention differ overrides those five and nothing else.
        See `simsure.sources.artiverse.converter` for the Artiverse implementation.
        """
        self.src = Path(src_root) / oid
        self.meta = json.loads((self.src / f"{oid}.json").read_text())
        self.links, self.joints = parse_urdf(self.src / f"{oid}.urdf")
        self.part_meta = {p["label"]: p for p in self.meta.get("parts", [])}
        slug = re.sub(r"[^a-z0-9]+", "_", self.meta["object_name"].lower()).strip("_")[:26]
        # `px_` / `pxm_`: the source is part of the asset's name, so a stray MJCF, clip
        # or scratch directory on disk says which corpus it came from.
        self.name = f"{self.prefix}_{slug}_{oid[:6]}"

    def _prior_fields(self) -> dict:
        """The object prior's contribution to `convert_info.json`.

        A method rather than a bare call so a dataset with no per-object prior can
        supply the axis another way. `grounding_class` decides the profile, and the
        profile decides which gates an object is asked, so leaving it `unknown` for a
        whole source collapses the 2x3 profile product to one cell.
        """
        from simsure.refine import grasp_intents      # part geoms + kept intents
        fields = grasp_intents.with_part_fields(_prior_info_fields(self.prior_dir), self)
        fields["prior_source"] = self.prior_source
        if getattr(self, "_overlay_mismatch", None):
            fields["prior_overlay_mismatch"] = list(self._overlay_mismatch)
        return fields

    @property
    def prior_dir(self) -> Path:
        """Where this object's VLM prior files live (`object_prior.json`,
        `object_grounding.json`, `views.png`).

        The raw asset dir here. A dataset whose release tree is shared and read-only
        overrides this to point at a separate prior root; every prior read goes
        through it, so the mass, handle, height and grounding rungs cannot disagree
        about which file they consulted.

        The prior overlay (`priors.overlay.prior_overlay_root`) wins when it holds an
        answer for this object: a re-asked prior is written there, not beside the raw
        asset.
        """
        return self._overlay_prior_dir() or self.src

    def _overlay_prior_dir(self) -> Path | None:
        """``<overlay>/<store>/<oid>/`` holding a prior answer for this object, or None.

        Matched by content, not by the store name: a corpus run may stage the raw dir
        into scratch, and PhysXVerse, GRScenes and Objaverse ids are all 32-hex, so an
        overlay dir counts only when its copied ``<oid>.json`` is byte-identical to the
        source's."""
        if getattr(self, "_overlay_dir_cache", _UNSET) is not _UNSET:
            return self._overlay_dir_cache
        from simsure.priors import overlay as _paths
        found = None
        root = _paths.prior_overlay_root()
        oid = getattr(self, "oid", None) or Path(self.src).name
        near = []                      # overlay dirs for this oid whose record differs
        try:
            mine = (Path(self.src) / f"{oid}.json").read_bytes() if root else None
            for store in (sorted(p for p in Path(root).iterdir() if p.is_dir())
                          if mine and Path(root).is_dir() else []):
                d = _paths.prior_overlay_dir(store.name, oid)
                if d is None or not (d / f"{oid}.json").is_file():
                    continue
                theirs = (d / f"{oid}.json").read_bytes()
                if theirs == mine or _same_stage_record(theirs, mine):
                    found = d
                    break
                near.append(store.name)
        except OSError:
            found = None
        # An overlay that exists for this oid but does not match would otherwise fall
        # back silently to the release prior. Record it so the arm says so.
        self._overlay_mismatch = near if found is None else []
        if self._overlay_mismatch:
            import warnings
            warnings.warn(f"{oid}: prior overlay exists in {near} but its <oid>.json differs "
                          f"from the staged one; building WITHOUT the overlay prior")
        self._overlay_dir_cache = found
        return found

    @property
    def prior_source(self) -> str:
        """Which store `prior_dir` resolved to, recorded on the arm: `overlay` (the
        prior overlay), `release` when a prior answer sits beside the raw asset,
        else `none`."""
        if self._overlay_prior_dir() is not None:
            return "overlay"
        if getattr(self, "_overlay_mismatch", None):
            return "overlay_mismatch"
        return ("release" if any((self.src / f).is_file()
                                 for f in self.PRIOR_ANSWER_FILES) else "none")

    def _copy_record(self) -> None:
        """Preserve the source's own metadata beside the converted asset.

        PhysXVerse's is a file, so this copies it. A dataset whose object metadata is
        assembled rather than shipped overrides this and writes it — the point is that
        `record.json` exists and holds whatever the source said, not that a particular
        file was copied.
        """
        shutil.copy(self.src / f"{self.oid}.json", self.out / "record.json")

    def _weld_groups(self) -> None:
        parent_of = {j.child: j.parent for j in self.joints if j.type == "fixed"}

        def find(n: str) -> str:
            seen: set[str] = set()
            while n in parent_of and n not in seen:
                seen.add(n)
                n = parent_of[n]
            return n

        self.owner = {n: find(n) for n in self.links}
        self.groups: dict[str, Group] = {}
        for n, l in self.links.items():
            self.groups.setdefault(self.owner[n], Group(root=self.owner[n])).links.append(l)
        # A fixed joint hanging off a pivot link carries the deliberate
        # pivot-cancelling offset, so only flag offsets on the *other* intra-group
        # joints -- those would double-shift a mesh that is already global-coord.
        pivots = {j.child for j in self.joints if j.type in ("revolute", "prismatic", "continuous")}
        for j in self.joints:
            if (j.type == "fixed" and j.parent not in pivots
                    and self.owner[j.child] == self.owner[j.parent]
                    and np.linalg.norm(j.origin) > 1e-9):
                self.notes.append(f"intra-group fixed joint {j.name} has nonzero origin; mesh may be offset")

    def source_origin(self) -> dict | None:
        """Where the mesh came from upstream, or None on a release that is its own source.

        UniPhys-40K is new annotations over meshes pulled from Objaverse, PartNet, ABO,
        HSSD and 3D-FUTURE. The join key to those meshes is `source.original_id`. It
        lives in the staged finaljson, which is deleted with the scratch directory after
        a corpus run, so it is lifted into `convert_info` here.
        """
        up = self.meta.get("uniphys")
        src = (up or {}).get("source") if isinstance(up, dict) else None
        if not isinstance(src, dict):
            return None
        out = {k: src.get(k) for k in ("dataset", "original_id", "license_ref")
               if src.get(k)}
        return out or None

    def source_adapt(self) -> dict | None:
        """What the reader declined to build, as counts, or None on a native release.

        Part of the gap between "annotated articulated" and "articulates" happens in the
        reader, not the simulator: a part declaring `motion_types: ["C"]` with a null
        axis cannot become a joint, and the object then builds as a rigid prop. A rigid
        prop is never asked `opens`, so the loss would read as a pass. These counts make
        it visible in the record.
        """
        up = self.meta.get("uniphys")
        rec = (up or {}).get("adapt") if isinstance(up, dict) else None
        if not isinstance(rec, dict):
            return None
        return {
            "declared_no_spec": len(rec.get("declared_no_spec") or []),
            "dof_dropped_label_claimed": len(rec.get("dof_dropped_label_claimed") or []),
            "member_dropped_claimed": len(rec.get("member_dropped_claimed") or []),
            "range_missing": len(rec.get("range_missing") or []),
            "annotated_no_mesh": len(rec.get("annotated_no_mesh") or []),
            "multi_dof_groups": len(rec.get("multi_dof_groups") or []),
            "base_from_movable": bool(rec.get("base_from_movable")),
            # The one normalisation applied before this arm: the reader picked which
            # declared value is the height rather than trusting the documented slot.
            # Recorded because `S0` is otherwise the source untouched.
            "dimension_reordered": bool(rec.get("dimension_reordered")),
            "n_parts_annotated": rec.get("n_parts_annotated"),
            "n_parts_meshed": rec.get("n_parts_meshed"),
            "n_movable_groups": rec.get("n_movable_groups"),
            "n_dofs": rec.get("n_dofs"),
        }

    def mesh(self, part: int) -> trimesh.Trimesh | None:
        """This part's geometry, loaded with `skip_materials=True`.

        PhysXVerse ships a baked `atlas.png` beside every part and the `.mtl` binds it
        with `map_Kd`, so a materials-aware load decodes it. An atlas can be hundreds of
        MB decoded per part against a few kB of geometry, enough to run a worker out of
        memory on a many-part object.

        Nothing is lost for rendering: `texture_for` needs `visual.uv`, which comes from
        the OBJ's `vt` lines and survives `skip_materials`, and the atlas bytes, which it
        copies straight to MuJoCo. No reader here touches `visual.material`.
        """
        if part not in self._cache:
            f = self.src / "partobj" / str(part) / f"{part}.obj"
            try:
                self._cache[part] = trimesh.load(
                    f, force="mesh", process=False, skip_materials=True,
                ) if f.exists() else None
            except Exception:
                self._cache[part] = None
        return self._cache[part]

    def texture_for(self, part: int, mesh_dir: Path) -> str | None:
        """Copy this part's baked atlas into ``mesh_dir`` and return its material name.

        PhysXVerse ships every part as OBJ + MTL + ``atlas.png``, with one UV per vertex.
        MuJoCo reads the ``vt`` lines out of the OBJ but ignores the .mtl sidecar, so
        without an explicit ``<texture>``/``<material>`` pair the UVs are loaded and then
        discarded and every asset renders in the flat default grey.

        Atlases are keyed by content, not by part. Parts of one object usually share a
        single atlas, so hashing collapses them to one texture; but some objects ship
        several distinct atlases, and keying per object would texture parts with the
        wrong image. Returns ``None`` when the
        part has no atlas or no usable UVs, and the caller keeps its flat ``rgba``.
        """
        src = self.src / "partobj" / str(part) / "atlas.png"
        if not src.exists():
            return self._flat_colour_for(part)
        m = self.mesh(part)
        uv = getattr(getattr(m, "visual", None), "uv", None) if m is not None else None
        if uv is None or len(uv) != len(m.vertices):
            # _thicken and convex_hull build fresh geometry and lose the UVs; a mesh
            # whose texcoords do not match its vertices would render as garbage.
            self.notes.append(f"part {part} has no usable UVs; left untextured")
            return None
        digest = hashlib.md5(src.read_bytes()).hexdigest()[:12]  # noqa: S324 - not security

        name = f"tex_{digest}"
        if digest not in self._textures:
            self._textures[digest] = name
            shutil.copy(src, mesh_dir / f"{name}.png")
            self.assets.append(f'    <texture name="{name}" type="2d" file="{name}.png"/>')
            self.assets.append(
                f'    <material name="mat_{digest}" texture="{name}" specular="0.2" shininess="0.3"/>')
        return f"mat_{digest}"

    @staticmethod
    def write_part_colour(part_dir: Path, rgb, source: str) -> None:
        """Stager side of `_flat_colour_for`: record a no-atlas part's flat colour."""
        rgb = [round(float(c), 6) for c in list(rgb)[:3]]
        (Path(part_dir) / "colour.json").write_text(
            json.dumps({"rgb": rgb, "source": source}))

    def _flat_colour_for(self, part: int) -> str | None:
        """A part with no atlas: its source flat colour as a material, or None (grey).

        Stagers write `partobj/<label>/colour.json` (``{"rgb": [r, g, b], "source": ...}``,
        floats in [0, 1]) for a part whose source material has a Kd and no image; the
        converter loads OBJs with `skip_materials`, so without it every such part
        renders in the default grey."""
        f = self.src / "partobj" / str(part) / "colour.json"
        try:
            rgb = [float(c) for c in json.loads(f.read_text())["rgb"][:3]]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if len(rgb) != 3 or not all(np.isfinite(rgb)):
            return None
        rgb = [min(max(c, 0.0), 1.0) for c in rgb]
        name = "mat_rgb_" + "".join(f"{int(round(c * 255)):02x}" for c in rgb)
        if name not in self._textures:
            self._textures[name] = name
            self.assets.append(f'    <material name="{name}" rgba="{rgb[0]:.4g} {rgb[1]:.4g} '
                               f'{rgb[2]:.4g} 1" specular="0.2" shininess="0.3"/>')
        return name

    @staticmethod
    def _drop_trimesh_sidecars(mesh_dir: Path) -> None:
        """Delete the .mtl/.png trimesh writes beside each exported OBJ.

        The OBJ export has to stay ``include_texture=True`` because that flag also
        controls the ``vt`` lines, and MuJoCo reads the texcoords out of the OBJ —
        exporting without it renders the atlas meaningless. But trimesh then also drops
        a sidecar pair, and every PhysXVerse part names its material ``material_0``, so
        each part overwrites the last: ~1.7 MB of unreferenced PNG per asset. MJCF binds
        ``tex_<hash>.png`` instead, so these are dead weight.
        """
        for f in list(mesh_dir.glob("material*.png")) + list(mesh_dir.glob("*.mtl")):
            try:
                f.unlink()
            except OSError:
                pass
