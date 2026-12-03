"""Per-part material annotation — one mechanism for every asset source.

One shared material model replaces per-converter mass constants, so a converter can
say "this door is glass and that carcass is sheet steel".

The split of responsibilities:

* this module decides, per part, what it is made of (a :class:`Material`:
  density, nominal wall thickness, surface friction) and records that decision as
  a portable annotation next to the asset (``part_materials.json``);
* :mod:`simsure.refine.properties` turns (material, geometry, role) into the
  density / friction / contact parameters baked into the MJCF at convert time.

Evidence for a part's material, lowest precedence first:

1. ``default_material`` for the asset (furniture -> wood panel);
2. the part's ROLE (a handle/knob is metal hardware unless something says else);
3. PBR evidence from the source GLB — ``metallicFactor``, base-colour alpha /
   transmission (glass), which is a *rendering* signal but a real one;
4. keywords in the PBR **material name** ("Glass", "Chrome", "Oak");
5. keywords in the part's **scene-graph node name** — what a human labelled it;
6. an explicit override (VLM annotation or hand edit) — always wins, and is
   marked ``locked`` so a re-convert cannot silently undo it.

The annotation is a plain JSON sidecar, so a VLM annotation or a hand edit writes the
same file that a converter writes automatically.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

ANNOTATION_FILE = "part_materials.json"
SCHEMA = "part_materials/1"

# --- roles ---------------------------------------------------------------------
# A part's role drives the mass sanity band and the contact parameters, NOT its
# density (that is the material's job).
ROLE_LEAF = "leaf"        # the moving part the robot pulls
ROLE_STATIC = "static"    # carcass / frame, welded to the world
ROLE_HANDLE = "handle"    # the graspable fitting on the leaf
ROLES = (ROLE_LEAF, ROLE_STATIC, ROLE_HANDLE)


@dataclass(frozen=True)
class Material:
    """A material as physics needs it.

    ``density`` is the SOLID density of the material. ``hollow``/``wall`` say the
    part is manufactured as a shell or panel of that material rather than a solid
    billet — which is what stops a convex-decomposed drawer box (solid-filled by
    CoACD) from weighing 60 kg. ``friction`` is the MuJoCo slide/spin/roll triple
    for a surface of this material (the gripper-pad-on-handle pair is a CONTACT
    policy and lives in :mod:`simsure.refine.properties`, not here).
    """

    name: str
    density: float                    # kg/m^3, solid
    friction: tuple[float, float, float] = (0.9, 0.02, 0.0005)
    hollow: bool = True               # shell/panel construction
    wall: float = 0.015               # m, nominal panel/wall thickness
    note: str = ""


def _M(name, density, friction=(0.9, 0.02, 0.0005), hollow=True, wall=0.015, note=""):
    return Material(name, density, tuple(friction), hollow, wall, note)


# Densities are textbook solid values; wall thicknesses are the nominal
# manufactured section for that material in furniture/appliances.
MATERIALS: dict[str, Material] = {
    # --- wood family (the furniture default) ---
    "wood_panel": _M("wood_panel", 650.0, wall=0.015,
                     note="generic furniture panel, 15 mm — the default when the "
                          "wood is unknown; say mdf/plywood/softwood when it is"),
    "solid_wood": _M("solid_wood", 700.0, wall=0.020,
                     note="oak/beech/maple hardwood plank, 20 mm"),
    "softwood": _M("softwood", 400.0, wall=0.018,
                   note="pine/fir/spruce — 1.6x lighter than hardwood, and the "
                        "commonest wood in Artiverse after MDF"),
    "mdf": _M("mdf", 700.0, wall=0.015,
              note="MDF/particleboard panel — denser than plywood, not lighter"),
    "plywood": _M("plywood", 550.0, wall=0.012),
    "cardboard": _M("cardboard", 200.0, friction=(0.6, 0.02, 0.0005), wall=0.004),
    # --- metals ---
    "steel": _M("steel", 7850.0, friction=(0.6, 0.02, 0.0005), wall=0.0012,
                note="appliance sheet steel, 1.2 mm"),
    "stainless_steel": _M("stainless_steel", 7900.0, friction=(0.55, 0.02, 0.0005),
                          wall=0.0010),
    "aluminium": _M("aluminium", 2700.0, friction=(0.6, 0.02, 0.0005), wall=0.0015),
    "metal_hardware": _M("metal_hardware", 7500.0, friction=(0.7, 0.05, 0.0005),
                         wall=0.002,
                         note="handle/knob/hinge — tube or cast bar, 2 mm section"),
    # --- brittle / mineral ---
    "glass": _M("glass", 2500.0, friction=(0.4, 0.01, 0.0005), wall=0.005,
                note="cabinet/oven pane, 5 mm"),
    "acrylic": _M("acrylic", 1190.0, friction=(0.5, 0.02, 0.0005), wall=0.004,
                  note="PMMA/plexiglass pane — LOOKS like glass, weighs half"),
    "ceramic": _M("ceramic", 2300.0, friction=(0.5, 0.02, 0.0005), wall=0.010,
                  note="toilet/sink vitreous china"),
    "stone": _M("stone", 2650.0, friction=(0.7, 0.02, 0.0005), hollow=False,
                note="granite/marble worktop — solid"),
    # --- polymers / soft ---
    "plastic": _M("plastic", 1050.0, friction=(0.5, 0.02, 0.0005), wall=0.003,
                  note="ABS/PP/PE appliance shell, drawer bin"),
    "pvc": _M("pvc", 1400.0, friction=(0.5, 0.02, 0.0005), wall=0.003,
              note="PVC — 1.3x the other commodity plastics (window/pipe/trim)"),
    "rubber": _M("rubber", 1100.0, friction=(1.2, 0.05, 0.001), wall=0.004,
                 note="door seal / gasket / caster tyre — mid of natural 870, "
                      "silicone 1000, synthetic 1040"),
    "fabric": _M("fabric", 300.0, friction=(0.8, 0.05, 0.001), hollow=False,
                 note="upholstery, curtain"),
    "foam": _M("foam", 48.0, friction=(1.0, 0.05, 0.001), hollow=False,
               note="one value for the 40 (polyurethane) .. 60 (memory) range"),
}

DEFAULT_MATERIAL = "wood_panel"


def get(name: str | None) -> Material:
    """Material by name; unknown/empty -> the furniture default (never raises, so a
    hand-edited annotation with a typo degrades instead of killing a batch)."""
    return MATERIALS.get((name or "").strip().lower(), MATERIALS[DEFAULT_MATERIAL])


def is_known(name: str | None) -> bool:
    return (name or "").strip().lower() in MATERIALS


# --- evidence 5: node-name keywords --------------------------------------------
# Ordered: first match wins. Deliberately conservative — a name only decides the
# material when it actually NAMES a material (or a part whose material is not in
# doubt, like a hinge). "door"/"panel"/"Object006" fall through to the default.
NAME_RULES: list[tuple[str, str]] = [
    # acrylic before glass: "acrylic glass" / "plexiglass" name both, and calling a
    # PMMA pane glass doubles its mass (1190 -> 2500)
    (r"acryl|plexi|pmma|perspex", "acrylic"),
    # "pane" needs the word boundary: "carcass_panel_0" is not a sheet of glass
    (r"glass|window|\bpanes?\b|vitr|mirror", "glass"),
    (r"stainless|inox", "stainless_steel"),
    # "light_metal" is Artiverse's coarse class for aluminium; it must beat the
    # generic metal->steel rule below (2700 vs 7850 is a 2.9x mass error)
    (r"alumin|light[ _-]?metal", "aluminium"),
    (r"steel|metal|chrome|iron|brass|copper|bronze|zinc|tin\b", "steel"),
    (r"handle|knob|pull\b|latch|hinge|bolt|screw|lock|hasp|fitting|hardware", "metal_hardware"),
    (r"ceramic|porcelain|vitreous|china\b|sink|toilet|bowl", "ceramic"),
    (r"marble|granite|stone|concrete|slate|quartz", "stone"),
    (r"pvc|polyvinyl|vinyl", "pvc"),
    (r"plastic|abs\b|polymer|polyethylene|polypropyl|\bp[ep]\b|nylon|resin", "plastic"),
    (r"rubber|silicone|seal\b|gasket|tyre|tire\b", "rubber"),
    (r"fabric|cloth|leather|textile|upholst|cushion|curtain|fur\b|polyester|cotton|linen|canvas",
     "fabric"),
    (r"foam|sponge", "foam"),
    (r"mdf|chipboard|particle[ _]?board", "mdf"),
    (r"plywood", "plywood"),
    # softwood before the hardwood rule: "solid_wood_softwood" says both
    (r"softwood|\bpine\b|\bfir\b|spruce|cedar", "softwood"),
    (r"oak|walnut|birch|beech|mahogany|teak|maple|timber|lumber|plank|hardwood",
     "solid_wood"),
    (r"wood|wooden", "wood_panel"),
    (r"cardboard|paper", "cardboard"),
]
# "wood" et al. also appear in *asset* names ("wooden chest"), so callers pass the
# PART name, not the asset name.

_NAME_RE = [(re.compile(p, re.I), m) for p, m in NAME_RULES]


def from_name(name: str | None) -> str | None:
    """Material named by a part/material name, or None when the name says nothing."""
    if not name:
        return None
    for rx, mat in _NAME_RE:
        if rx.search(name):
            return mat
    return None


# --- evidence 3/4: PBR ----------------------------------------------------------
# glTF PBR is a rendering description, but two of its channels are honest physical
# statements: a metallic surface is metal, and a transparent one is glass.
METALLIC_MIN = 0.6
ALPHA_MAX = 0.6            # base-colour alpha below this = see-through


def pbr_evidence(visual: Any) -> dict | None:
    """Extract the PBR facts we use from a trimesh visual/material object.

    Returns ``{"material_name", "metallic", "roughness", "alpha"}`` (missing keys
    omitted) or None. Defensive: trimesh hands back PBRMaterial, SimpleMaterial or
    None depending on the exporter, and a missing channel must not crash a convert.
    """
    mat = getattr(visual, "material", None) if visual is not None else None
    if mat is None:
        mat = visual  # caller may pass the material directly
    if mat is None:
        return None
    out: dict[str, Any] = {}
    nm = getattr(mat, "name", None)
    if nm:
        out["material_name"] = str(nm)
    for src, dst in (("metallicFactor", "metallic"), ("roughnessFactor", "roughness")):
        v = getattr(mat, src, None)
        if v is not None:
            try:
                out[dst] = float(v)
            except (TypeError, ValueError):
                pass
    base = getattr(mat, "baseColorFactor", None)
    if base is None:
        base = getattr(mat, "diffuse", None)
    try:
        if base is not None and len(base) >= 4:
            a = float(base[3])
            # trimesh gives 0-255 for uint8 colours, 0-1 for float factors
            out["alpha"] = a / 255.0 if a > 1.0 else a
    except (TypeError, ValueError):
        pass
    return out or None


def from_pbr(ev: dict | None) -> tuple[str | None, str]:
    """(material, evidence-tag) from PBR facts. Name keywords beat the numbers —
    "Glass" on a fully opaque preview material is still glass."""
    if not ev:
        return None, ""
    byname = from_name(ev.get("material_name"))
    if byname:
        return byname, "pbr_name"
    if ev.get("alpha") is not None and ev["alpha"] < ALPHA_MAX:
        return "glass", "pbr_alpha"
    if ev.get("metallic") is not None and ev["metallic"] >= METALLIC_MIN:
        return "steel", "pbr_metallic"
    return None, ""


# --- evidence 2: role -----------------------------------------------------------
ROLE_MATERIAL = {ROLE_HANDLE: "metal_hardware"}

# --- evidence 1: what KIND of object is this ------------------------------------
# The weakest evidence, and the one that matters most when there is no other: a
# toilet lid is moulded plastic on a vitreous-china bowl, an oven door is sheet
# steel, a wardrobe is MDF. Defaulting all three to 15 mm MDF is what made a
# converted toilet lid weigh 4.5 kg (and stop opening under the 20 N probe).
# First match wins; roles not listed fall back to the entry's ``static``.
CATEGORY_DEFAULTS: list[tuple[str, dict[str, str]]] = [
    (r"toilet|\bwc\b|urinal|sink|washbasin|basin|bidet",
     {ROLE_STATIC: "ceramic", ROLE_LEAF: "plastic"}),
    (r"fridge|refriger|freezer|oven|stove|range\b|microwave|dishwash|washer|"
     r"washing|dryer|appliance|toaster",
     {ROLE_STATIC: "steel", ROLE_LEAF: "steel"}),
    (r"safe\b|vault|strongbox|locker|filing|file cabinet|toolbox|mailbox",
     {ROLE_STATIC: "steel", ROLE_LEAF: "steel"}),
    (r"trash|bin\b|waste|recycl|bucket|crate",
     {ROLE_STATIC: "plastic", ROLE_LEAF: "plastic"}),
]
_CATEGORY_RE = [(re.compile(p, re.I), d) for p, d in CATEGORY_DEFAULTS]


def category_defaults(category: str | None) -> dict[str, str]:
    """role -> default material for an asset of this kind (empty when unknown)."""
    if not category:
        return {}
    for rx, d in _CATEGORY_RE:
        if rx.search(category):
            return d
    return {}


def classify(node_name: str | None = None,
             pbr: dict | None = None,
             role: str | None = None,
             default: str = DEFAULT_MATERIAL,
             category: str | None = None) -> tuple[str, str]:
    """(material, source) for one part, applying the precedence in the module doc.

    ``pbr`` is the dict from :func:`pbr_evidence`; ``category`` is the asset's
    name/kind, used only for the weakest default. Never raises and always returns a
    material: an un-annotatable part is honestly recorded as ``default``.
    """
    m = from_name(node_name)
    if m:
        return m, "node_name"
    m, tag = from_pbr(pbr)
    if m:
        return m, tag
    if role and role in ROLE_MATERIAL:
        return ROLE_MATERIAL[role], "role"
    cat = category_defaults(category)
    if cat:
        m = cat.get(role or ROLE_STATIC) or cat.get(ROLE_STATIC)
        if m:
            return m, "category"
    return default, "default"


# --- the annotation -------------------------------------------------------------

@dataclass
class Component:
    """One source-mesh piece inside a part: the finest granularity at which we
    know a material. Converters that merge several scene-graph nodes into one
    collider group (e.g. a concatenated carcass) keep the per-node material here, and
    the part's mass is the SUM over components — so a glass door in a wood cabinet
    is still weighed as glass."""

    node: str
    material: str = DEFAULT_MATERIAL
    source: str = "default"
    volume_m3: float = 0.0                       # hull volume of this piece
    extents: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pbr: dict | None = None


@dataclass
class Part:
    """A part = the geoms of one physical piece, plus what it is made of.

    ``geoms`` are MJCF geom names; a part may be a subset of a body (a handle
    inside a leaf) but never spans bodies.
    """

    key: str
    role: str = ROLE_STATIC
    body: str = ""
    geoms: list[str] = field(default_factory=list)
    material: str = DEFAULT_MATERIAL
    source: str = "default"
    node: str = ""
    components: list[Component] = field(default_factory=list)
    mass_kg: float | None = None            # hard override: this part weighs THIS
    density_kg_m3: float | None = None      # hard override: use THIS density
    locked: bool = False                    # human/VLM authored — re-convert keeps it

    def dominant_material(self) -> str:
        """Material of the largest component (or the part's own)."""
        if not self.components:
            return self.material
        return max(self.components, key=lambda c: c.volume_m3).material


@dataclass
class Annotation:
    """Every part of one asset, with provenance. Serialised to ``part_materials.json``.

    ``handle_geoms`` names the geoms that get the gripper-pad CONTACT policy. It is
    separate from ``role``, which is about mass: on most assets the graspable hulls
    are colliders of the leaf part (they are the same lump of wood/steel and must not
    be weighed twice), yet they still need the firm, priority contact.
    """

    asset: str = ""
    default_material: str = DEFAULT_MATERIAL
    parts: dict[str, Part] = field(default_factory=dict)
    handle_geoms: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # -- serialisation
    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "asset": self.asset,
            "default_material": self.default_material,
            "parts": {k: _part_to_dict(p) for k, p in self.parts.items()},
            "handle_geoms": self.handle_geoms,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Annotation":
        ann = cls(asset=d.get("asset", ""),
                  default_material=d.get("default_material", DEFAULT_MATERIAL),
                  handle_geoms=list(d.get("handle_geoms", [])),
                  notes=list(d.get("notes", [])))
        for k, pd in (d.get("parts") or {}).items():
            ann.parts[k] = _part_from_dict(k, pd)
        return ann

    def save(self, asset_dir: str | Path) -> Path:
        p = Path(asset_dir) / ANNOTATION_FILE
        p.write_text(json.dumps(self.to_dict(), indent=1))
        return p

    def materials(self) -> dict[str, str]:
        """part key -> dominant material (for convert_info summaries)."""
        return {k: p.dominant_material() for k, p in self.parts.items()}


def _part_to_dict(p: Part) -> dict:
    d = asdict(p)
    d.pop("key", None)
    if not d["components"]:
        d.pop("components")
    for k in ("mass_kg", "density_kg_m3", "pbr"):
        if d.get(k) is None:
            d.pop(k, None)
    if not d.get("locked"):
        d.pop("locked", None)
    if not d.get("node"):
        d.pop("node", None)
    return d


def _part_from_dict(key: str, d: dict) -> Part:
    comps = [Component(node=c.get("node", ""), material=c.get("material", DEFAULT_MATERIAL),
                       source=c.get("source", "default"),
                       volume_m3=float(c.get("volume_m3", 0.0)),
                       extents=tuple(c.get("extents", (0.0, 0.0, 0.0))),
                       pbr=c.get("pbr"))
             for c in (d.get("components") or [])]
    return Part(key=key, role=d.get("role", ROLE_STATIC), body=d.get("body", ""),
                geoms=list(d.get("geoms", [])),
                material=d.get("material", DEFAULT_MATERIAL),
                source=d.get("source", "default"), node=d.get("node", ""),
                components=comps,
                mass_kg=d.get("mass_kg"), density_kg_m3=d.get("density_kg_m3"),
                locked=bool(d.get("locked", False)))


def load(asset_dir: str | Path) -> Annotation | None:
    """Read an asset's annotation, or None when it has none (legacy asset)."""
    p = Path(asset_dir) / ANNOTATION_FILE
    if not p.exists():
        return None
    try:
        return Annotation.from_dict(json.loads(p.read_text()))
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


# --- building an annotation from converter evidence ------------------------------

def make_component(node: str, mesh: Any = None, role: str | None = None,
                   default: str = DEFAULT_MATERIAL,
                   material: str | None = None,
                   category: str | None = None,
                   pbr: dict | None = None) -> Component:
    """Classify one source mesh piece. ``mesh`` is a trimesh: its geometry gives the
    volume/extents used to weigh the piece, and its visual the PBR evidence — pass
    ``pbr`` explicitly for pipelines that decode geometry straight from the glTF
    accessors (sets 1 and 2), where trimesh never sees the material."""
    ev = pbr
    vol = 0.0
    ext = (0.0, 0.0, 0.0)
    if mesh is not None:
        if ev is None:
            ev = pbr_evidence(getattr(mesh, "visual", None))
        vol, ext = hull_volume_extents(mesh)
    if material and is_known(material):
        return Component(node=node, material=material.lower(), source="explicit",
                         volume_m3=vol, extents=ext, pbr=ev)
    mat, src = classify(node, ev, role, default, category)
    return Component(node=node, material=mat, source=src, volume_m3=vol,
                     extents=ext, pbr=ev)


def hull_volume_extents(mesh: Any) -> tuple[float, tuple[float, float, float]]:
    """(convex-hull volume, bbox extents) of a trimesh — the two geometric facts
    the mass model needs. MuJoCo integrates the CONVEX hull of a mesh geom, so the
    hull volume (not the raw mesh volume) is what a density multiplies."""
    try:
        ext = tuple(float(x) for x in mesh.extents)
    except Exception:
        ext = (0.0, 0.0, 0.0)
    vol = 0.0
    try:
        vol = float(abs(mesh.convex_hull.volume))
    except Exception:
        try:
            vol = float(abs(mesh.volume))
        except Exception:
            vol = 0.0
    return vol, ext


def build(asset: str, parts: Iterable[Part], default: str = DEFAULT_MATERIAL,
          notes: Sequence[str] = (), handle_geoms: Sequence[str] = ()) -> Annotation:
    ann = Annotation(asset=asset, default_material=default, notes=list(notes),
                     handle_geoms=list(handle_geoms))
    for p in parts:
        ann.parts[p.key] = p
    return ann


def apply_overrides(ann: Annotation, overrides: dict[str, str | dict]) -> list[str]:
    """Apply ``{part_key: material}`` or ``{part_key: {...fields}}`` (VLM answer,
    CLI flag, hand edit) on top of an annotation. Overridden parts are ``locked``.
    Returns human-readable notes; unknown keys/materials are reported, not raised —
    a batch must not die on one typo."""
    notes: list[str] = []
    for key, val in (overrides or {}).items():
        p = ann.parts.get(key)
        if p is None:
            notes.append(f"override for unknown part '{key}' ignored")
            continue
        fields = {"material": val} if isinstance(val, str) else dict(val)
        mat = fields.get("material")
        if mat is not None:
            if not is_known(mat):
                notes.append(f"unknown material '{mat}' for part '{key}' ignored")
            else:
                p.material = str(mat).lower()
                p.source = "override"
                for c in p.components:
                    c.material, c.source = p.material, "override"
        for f in ("mass_kg", "density_kg_m3"):
            if fields.get(f) is not None:
                setattr(p, f, float(fields[f]))
                p.source = "override"
        if fields.get("role") in ROLES:
            p.role = fields["role"]
        p.locked = True
        notes.append(f"{key}: {p.material}"
                     + (f", mass {p.mass_kg} kg" if p.mass_kg else "")
                     + " (override)")
    return notes


def merge_locked(fresh: Annotation, previous: Annotation | None) -> Annotation:
    """Carry hand/VLM-authored (``locked``) part records from a previous annotation
    onto a freshly derived one, so re-converting an asset never silently discards a
    human's answer. Parts that no longer exist are dropped with a note."""
    if previous is None:
        return fresh
    for key, old in previous.parts.items():
        if not old.locked:
            continue
        cur = fresh.parts.get(key)
        if cur is None:
            fresh.notes.append(f"locked annotation for '{key}' dropped (part gone)")
            continue
        cur.material, cur.source, cur.locked = old.material, "override", True
        cur.mass_kg, cur.density_kg_m3 = old.mass_kg, old.density_kg_m3
        for c in cur.components:
            c.material, c.source = old.material, "override"
    return fresh


# --- mass policy ----------------------------------------------------------------
# Mass bands (kg) per role. These are sanity guards on pathological geometry (a
# collider that swallowed the whole scene), not a shaping of the physics: the mass a
# part gets is the mass its material and size say it has. The probe scales its force
# to the object, so the bands can be what is physically plausible:
#   * leaf   — a flap/lid at the light end, a solid 2 m hardwood door at the heavy.
#   * static — carcass, welded to the world (mass matters only for consistency).
#   * handle — a fitting: grams to a few kilos.
LEAF_MASS_KG = (0.2, 60.0)


STATIC_MASS_KG = (1.0, 500.0)


HANDLE_MASS_KG = (0.01, 5.0)


# --- friction / contact (a PAIR policy, not a material property) -----------------
HANDLE_FRICTION = [2.8, 0.05, 0.0005]   # grippy gripper pad on a handle: rubber/
                                        # urethane pads plausibly reach mu ~2.5-3.
                                        # The handle's contact priority makes this
                                        # the authoritative pad-handle friction.


@dataclass(frozen=True)
class MassPolicy:
    leaf_kg: tuple[float, float] = LEAF_MASS_KG
    static_kg: tuple[float, float] = STATIC_MASS_KG
    handle_kg: tuple[float, float] = HANDLE_MASS_KG
    panel_lip: float = 1.5       # panels carry lips/frames/rails beyond the bare sheet
    box_open_frac: float = 0.83  # a carcass shell is ~5 of the bbox's 6 faces
    min_density: float = 1.0     # MuJoCo rejects a zero-mass dynamic body
    max_density: float = 20000.0

    def band(self, role: str) -> tuple[float, float]:
        return {ROLE_LEAF: self.leaf_kg, ROLE_HANDLE: self.handle_kg}.get(
            role, self.static_kg)


DEFAULT_POLICY = MassPolicy()


#: The densest thing a body could honestly be made of.
#:
#: Not the materials table's maximum (`stainless_steel` 7900): sources declare denser
#: real materials (brass, copper, gold, lead), `parse_density` feeds those straight
#: into rho*V, and a 7900 ceiling would reject correctly massed metal parts such as a
#: gold ring.
#:
#: `MassPolicy.max_density` is the clamp the converter already applies (the
#: `properties.py` density clamp): nothing can be baked above it, so gate and bake
#: agree by construction.
RHO_MAX_KG_M3 = DEFAULT_POLICY.max_density


#: Below this bbox volume there is nothing to bracket. A tolerance, not `<= 0`: a body
#: whose extents are positive but tiny (a near-planar collider at 1e-9 m) yields a
#: ceiling of nothing and would fire on any mass. Matches `convert.MIN_HULL_VOL`, the
#: volume below which MuJoCo rejects a mesh outright.
MIN_BRACKET_VOL_M3 = 1.0e-9


#: Kept for callers that want the table's lightest entry; the bracket has no lower
#: bound — see :func:`mass_bracket`.
RHO_MIN_KG_M3 = min(m.density for m in MATERIALS.values())


def mass_bracket(extents, policy: MassPolicy = DEFAULT_POLICY) -> tuple[float, float]:
    """``(0.0, heaviest)`` — the mass a body of this bounding box cannot exceed.

    `MassPolicy.band` is an absolute range tuned for furniture (carcass 1-500 kg); on a
    general corpus it rejects a ring or a burger for weighing under a kilogram, i.e.
    it measures how big the object is. This does not: the ceiling is a solid block of
    the densest material filling the body's own bbox. Nothing can outweigh solid and
    the bbox over-states the true volume, so it fires only on the impossible.

    There is no lower bound on purpose. A minimum-wall-shell floor fires on almost
    nothing real, its effective density is lighter than air, and because a shell floor
    grows as L^2 while a solid ceiling grows as L^3, a two-sided bracket is not
    scale-free. The check is one-sided: "could a body this size weigh this much".

    Not a density band either: implied density varies strongly with size for one
    material, is undefined for parts with zero hull volume, and rejects correctly
    modelled hollow carcasses. A one-sided ceiling at the densest possible material
    cannot reject a light carcass at all.

    Returns ``(0.0, inf)`` for a degenerate bbox: a planar or zero-volume body cannot
    be bracketed and must not be failed for it (A7 and G7 own that defect). The
    tolerance is on VOLUME rather than on any single extent, because a body whose bbox
    volume rounds to nothing gives a ceiling of nothing and would fire on any mass.
    """
    e = sorted(float(max(x, 0.0)) for x in extents)
    solid = e[0] * e[1] * e[2]
    if solid <= MIN_BRACKET_VOL_M3:
        return 0.0, float("inf")
    return 0.0, RHO_MAX_KG_M3 * solid
