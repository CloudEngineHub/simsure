"""``object_prior.json`` — the VLM's look at an object, in independent blocks.

The reader half: schemas, `load*`, the `*_of` accessors. The prompts and `ask*` calls
are in `simsure.priors.author.object_prior`.

The class, size, handle, build and material blocks are asked in one call with one
cached answer, because separate calls cost separate renders to learn things a single
look already settles. Grounding has its own focused call: it is the block a focused
call answers better (see :func:`grounding_schema`).

===========  ==================================================================
``grounding``  The profiler, its own focused call: ``support`` (floor / tabletop /
               wall / ceiling / builtin / loose / unknown), ``mobility`` and
               ``interactions`` (part, action). The
               standing / mounted / unposed axis is read off ``support``
               (``simsure.core.profiles.SUPPORT_TO_GROUNDING``), never asked twice.
               ``taxonomy.py`` has no pose or mounting field, so this cannot be
               derived; it selects which gates run, which is why a confident guess
               is worse than an abstention.
``class``      ``furniture`` / ``indoor-environment object`` / ``other``. The
               reporting label, and a per-object second opinion on the sample
               bucket.
``size``       Overall dimensions in metres, not per-part kilograms. Sources give a
               density; what is missing is volume, and mass rises steeply with the
               scale, so the scale is the mass. Mass goes as s², not s³, in practice:
               `part_volume` is `min(area·s²·t, hull·s³)` and the shell term binds
               nearly everywhere. ``parts[*].mass_kg`` rides along optionally
               because a VLM mass is the one estimate that does not route through s.
``handle``     A part name, never a pixel click. Still gated downstream by
               ``HANDLE_SIZE_RATIO`` — this says which part, not that it is usable.
``build``      Per part, ``solid`` or ``shell``. The mass model prices a
               solid part on its volume and a shell on area x gauge; a part with no
               answer keeps the shell model (`mass_model.part_volume`).
``material``   Per part, one class of `materials.MATERIALS` + confidence.
               The density of a part whose source ships none; it beats the
               converter's name / role guess (`Converter._density_spec`).
===========  ==================================================================

Every block is independently omittable, following the ``materials`` precedent
("omit a part when you cannot tell"): a block the model cannot answer, or answers
outside its closed set, is simply absent and the consumer keeps its existing
default. Closed answer sets throughout: six labels are checkable, a free value is
not.

Both name strings go in the prompt. ``category`` is the coarse label the dataset
chose and ``object_name`` is what the author called it; they often disagree, and
neither settles it alone. The model gets both, plus the images, and says which it
believes.

`simsure prior author` is the command line.
"""
from __future__ import annotations

from pathlib import Path

from simsure.core import materials as _materials
from simsure.priors import records as vc

#: Bump on any change to the prompt or the answer contract. It is part of the cache
#: key, so a bump invalidates every stored answer cleanly instead of mixing two
#: contracts in one corpus. 5 added per-part `build`; 6 added per-part `material`. Older
#: versions `load` still reads: `LEGACY_VERSIONS`.
SCHEMA_VERSION = 6

#: The focused grounding call has its own version, so a change to that prompt does
#: not invalidate the answers of the main prior call.
#: The contract: support classes are decided in order (ceiling, wall, builtin, floor,
#: tabletop, loose last). `loose` = no designed upright, works in any orientation
#: (remote, phone, pen, ball), decided from the object, never from use; a designed base
#: decides tabletop/floor. `builtin` covers cabinet-run units, under-counter appliances
#: and bolted-down pieces even when they reach the floor; wall cabinets and flat things
#: with no stand are `wall`. The source's category / object_name go in as a hint the
#: views overrule. Versions 2-4 gave classes other meanings, so they are not read;
#: version 1 is (`LEGACY_VERSIONS`).
GROUNDING_SCHEMA_VERSION = 5

#: Older record versions `load` still reads, tagged: prior 3 differs from 4 only by
#: the grounding block (dropped on read), 4 from 5 only by the missing `build` block,
#: 5 from 6 by the missing `material` block; grounding 1 answered `value` (mapped to
#: `support`). Earlier versions changed what the other blocks mean, so they stay stale.
LEGACY_VERSIONS = {"object_prior": (3, 4, 5), "object_grounding": (1,)}

#: The legacy answer set: still read from a main prior record that carries a
#: `grounding.value` when no focused record exists.
GROUNDING = ("standing", "unposed", "mounted", "unknown")
CLASSES = ("furniture", "indoor-environment object", "other")
BELIEVES = ("category", "object_name", "both", "neither")
CONFIDENCE = ("low", "medium", "high")
HANDLE_KINDS = ("bar", "knob", "recessed", "edge", "none", "unknown")
#: How a part is made, as the mass model needs it (`mass_model.part_volume`).
BUILDS = ("solid", "shell")
_BUILD_ALIASES = {"hollow": "shell", "thin shell": "shell", "thin": "shell",
                  "filled": "solid"}
#: What a part is made of: the converter's own vocabulary (`materials.MATERIALS`, the
#: classes its density table knows), never a second taxonomy.
MATERIAL_CLASSES = tuple(_materials.MATERIALS)
#: Spellings of a class, never a new class (an answer outside the set is an abstention)
_MATERIAL_ALIASES = {
    "wood": "wood_panel", "wooden": "wood_panel", "wood panel": "wood_panel",
    "painted wood": "wood_panel", "veneer": "wood_panel", "laminate": "wood_panel",
    "hardwood": "solid_wood", "solid wood": "solid_wood", "oak": "solid_wood",
    "pine": "softwood", "particleboard": "mdf", "chipboard": "mdf",
    "metal": "steel", "sheet metal": "steel", "iron": "steel", "cast iron": "steel",
    "stainless": "stainless_steel", "stainless steel": "stainless_steel",
    "aluminum": "aluminium", "light metal": "aluminium",
    "metal hardware": "metal_hardware", "hardware": "metal_hardware",
    "brass": "metal_hardware", "chrome": "metal_hardware",
    "plexiglass": "acrylic", "pmma": "acrylic", "porcelain": "ceramic",
    "marble": "stone", "granite": "stone", "concrete": "stone",
    "abs": "plastic", "polypropylene": "plastic", "polyethylene": "plastic",
    "silicone": "rubber", "leather": "fabric", "textile": "fabric", "cloth": "fabric",
    "upholstery": "fabric", "paper": "cardboard", "sponge": "foam",
}

#: Only spellings of the same answer, never a new answer. A value outside the set
#: is an abstention, which is the honest outcome.
_SUPPORT_ALIASES = {
    "floor standing": "floor", "freestanding": "floor", "free standing": "floor",
    "table": "tabletop", "table top": "tabletop", "counter": "tabletop",
    "countertop": "tabletop", "desk": "tabletop", "shelf": "tabletop",
    "wall mounted": "wall", "ceiling mounted": "ceiling", "hanging": "ceiling",
    "built in": "builtin", "fixture": "builtin",
    "handheld": "loose", "hand held": "loose", "no fixed pose": "loose",
}
_MOBILITY_ALIASES = {"wheeled": "wheels", "wheel": "wheels", "casters": "wheels",
                     "castors": "wheels", "no": "none", "static": "none"}
_ACTION_ALIASES = {"pick up": "pick_up", "lift": "pick_up",
                   "pull open": "pull_open_by_handle", "pull": "pull_open_by_handle",
                   "push": "push_open", "rotate": "turn", "twist": "turn"}
#: Always offered as a part, so an object with no part names (GRScenes ships none)
#: can still be picked up whole. Not an invented part: it names no geometry subset.
WHOLE_OBJECT = "whole object"
_CLASS_ALIASES = {
    "indoor environment": "indoor-environment object",
    "indoor environment object": "indoor-environment object",
    "environment": "indoor-environment object",
}

#: The focused travel call, likewise versioned on its own.
#:
#: Not a block on the main prior: that would bump `SCHEMA_VERSION`, a cache key, and
#: re-ask every stored answer for one new field. A focused call also answers better,
#: and this question needs inputs the main prompt does not carry: the movable part
#: names and the object's own size.
TRAVEL_SCHEMA_VERSION = 1

#: How far a moving part travels, asked because nothing else can answer it. A flat
#: substitute for a tiny declared range (90 deg / 10 cm) is often half the object on
#: small items: a 5 mm trigger widened to 10 cm on a 25 cm toy gun.
#:
#: The vocabulary is `convert._joint_role`'s, not a second one: that module decides
#: the same question from part-name regexes. The model answers in plain words and the
#: aliases map them in.
TRAVEL_ROLES = ("closure", "spinner", "micro", "unknown")

_TRAVEL_ALIASES = {
    # things with a closed state and an open one
    "door": "closure", "lid": "closure", "drawer": "closure", "cover": "closure",
    "hatch": "closure", "flap": "closure", "panel": "closure", "gate": "closure",
    "swings open": "closure", "slides out": "closure", "opens": "closure",
    "swing": "closure", "slide": "closure",
    # things that turn with no open state at all
    "wheel": "spinner", "knob": "spinner", "dial": "spinner", "roller": "spinner",
    "caster": "spinner", "spins": "spinner", "rotates freely": "spinner",
    "continuous": "spinner", "turns": "spinner",
    # things whose small travel is the mechanism
    "trigger": "micro", "button": "micro", "switch": "micro", "latch": "micro",
    "lever": "micro", "small": "micro", "small travel": "micro",
    "presses": "micro", "clicks": "micro", "toggle": "micro",
}

#: degrees / metres. A hinge past 360 or a slide past 3 m is a parse error, not an
#: answer; the range is deliberately wide because a garage door really does slide 3 m.
_TRAVEL_DEG = (0.05, 360.0)
_TRAVEL_M = (0.0005, 3.0)

#: metres — anything outside this is not an indoor object, it is a parse error
_SIZE_M = (0.005, 30.0)
_MASS_KG = (0.001, 5000.0)


_MATERIAL_BLOCK = {"fields": {
    "parts": {"map_of": {"material": {"enum": MATERIAL_CLASSES,
                                      "aliases": _MATERIAL_ALIASES, "required": True},
                         "confidence": {"enum": CONFIDENCE}},
              "map_scalar": "material", "required": True},
}}


def schema(parts: list[str] | None = None) -> dict:
    """The schema descriptor for one object prior.

    ``parts`` closes the ``handle.part`` answer set: when the caller knows the part
    names, a handle that is not one of them is an abstention rather than a name
    nothing downstream can resolve. With no part list it stays free text (the
    converter matches it), which is the weakest field in the schema and the reason
    to pass the list whenever it exists.
    """
    part_spec = ({"enum": tuple(parts), "required": True} if parts
                 else {"text": 120, "required": True})
    return vc.make_schema(
        "object_prior", SCHEMA_VERSION,
        {
            "class": {"fields": {
                "value": {"enum": CLASSES, "aliases": _CLASS_ALIASES, "required": True},
                "believes": {"enum": BELIEVES},
                "why": {"text": 240},
            }},
            "size": {"fields": {
                # height is the load-bearing one: scale is H/ext[up], so it sets the
                # mass. width/depth are recorded for the permutation-invariant fit.
                "height_m": {"number": _SIZE_M, "required": True},
                "width_m": {"number": _SIZE_M},
                "depth_m": {"number": _SIZE_M},
                "confidence": {"enum": CONFIDENCE},
                # `map_scalar` names what a bare `{"Lid": 3.0}` means here.
                "parts": {"map_of": {"mass_kg": {"number": _MASS_KG}},
                          "map_scalar": "mass_kg"},
            }},
            "handle": {"fields": {
                "part": part_spec,
                "kind": {"enum": HANDLE_KINDS},
                "confidence": {"enum": CONFIDENCE},
            }},
            # per part, how it is made: the mass model's volume term
            "build": {"fields": {
                "parts": {"map_of": {"build": {"enum": BUILDS, "aliases": _BUILD_ALIASES}},
                          "map_scalar": "build", "required": True},
            }},
            # per part, what it is made of: the density of a part the source gives
            # none for
            "material": _MATERIAL_BLOCK,
        },
        prompt_file="OBJECT_PRIOR_PROMPT.md",
        answer_file="object_prior_answer.json",
        record_file="object_prior.json",
    )


def offered_parts(parts: list[str] | None) -> list[str]:
    """The part names the profiler may answer with: unique, in order, capped, plus
    :data:`WHOLE_OBJECT`. The VLM chooses from these or abstains; it never invents one.
    """
    seen, out = set(), []
    for p in parts or []:
        n = str(p).strip()
        if n and n.lower() not in seen and n.lower() != WHOLE_OBJECT:
            seen.add(n.lower())
            out.append(n)
    return out[:60] + [WHOLE_OBJECT]


def grounding_schema(parts: list[str] | None = None) -> dict:
    """The profiler: one focused call, its own cache, its own files.

    Focused because on hand-labelled objects the focused, describe-first prompt
    answered far better than a multi-block one, and only it answered `mounted`
    correctly. `what` stays first: describing the object before labelling it helps.

    ``parts`` closes the `interactions[].part` answer set; :data:`WHOLE_OBJECT` is
    always in it. Without a part list only the whole object can be named.
    """
    from simsure.core import profiles as _p
    return vc.make_schema(
        "object_grounding", GROUNDING_SCHEMA_VERSION,
        {
            "grounding": {"fields": {
                "what": {"text": 240},
                "support": {"enum": _p.SUPPORT_ANSWERS, "aliases": _SUPPORT_ALIASES,
                            "required": True},
                "mobility": {"enum": _p.MOBILITIES, "aliases": _MOBILITY_ALIASES},
                "interactions": {"list_of": {
                    "part": {"enum": tuple(offered_parts(parts)), "required": True},
                    "action": {"enum": _p.INTERACTION_ACTIONS,
                               "aliases": _ACTION_ALIASES, "required": True},
                }},
                "confidence": {"enum": CONFIDENCE},
                "why": {"text": 240},
            }},
        },
        prompt_file="OBJECT_GROUNDING_PROMPT.md",
        answer_file="object_grounding_answer.json",
        record_file="object_grounding.json",
    )


def travel_schema(parts: list[str] | None = None) -> dict:
    """A schema for how far each moving part travels — one question, its own cache.

    Keyed by part name, because "how far does it open" has no single answer for an
    object: a dishwasher's door swings 90 deg and its rack slides 40 cm. `map_of`
    returns only the parts the model answered, so an object it says nothing useful
    about falls through to the geometric heuristics unchanged.

    Part keys are not closed by the schema — `map_of` validates values, not keys.
    The consumer matches an answered name against the joint's own subtree part names
    (`convert.Converter._travel_prior_for`), so a hallucinated key simply never
    matches anything and costs nothing. That is weaker than an enum and it is why
    the part list still goes into the prompt.
    """
    return vc.make_schema(
        "object_travel", TRAVEL_SCHEMA_VERSION,
        {
            "travel": {"fields": {
                "parts": {"map_of": {
                    "role": {"enum": TRAVEL_ROLES, "aliases": _TRAVEL_ALIASES},
                    "travel_deg": {"number": _TRAVEL_DEG},
                    "travel_m": {"number": _TRAVEL_M},
                    "confidence": {"enum": CONFIDENCE},
                }, "required": True},
            }},
        },
        prompt_file="OBJECT_TRAVEL_PROMPT.md",
        answer_file="object_travel_answer.json",
        record_file="object_travel.json",
    )


def load_travel(asset_dir: str | Path) -> dict | None:
    """The stored travel record for an asset dir, or None. Never raises.

    The same two checks `load` makes: a record from another `TRAVEL_SCHEMA_VERSION`
    is stale, and a record that is not a dict is dropped (it would otherwise raise out
    of the converter via `travel_parts_of`).

    A stale or malformed record degrades to "no prior", never to an exception.
    """
    d = Path(asset_dir)
    sch = travel_schema()
    rec = vc.load_record(d, sch)              # None on a corrupt or non-dict file
    if vc.record_is_stale(rec, sch, d / "views.png"):
        return None
    return rec


def travel_parts_of(prior: dict | None) -> dict[str, dict]:
    """`{part name: {role, travel_deg, travel_m, ...}}` from a travel record.

    Non-dict entries are dropped rather than returned: the validator cannot have
    produced one, so anything else is a hand-edited or hand-written answer file, and
    the consumer's `h.get("role")` is what would raise.
    """
    got = _block(prior, "travel").get("parts")
    if not isinstance(got, dict):
        return {}
    return {k: v for k, v in got.items() if isinstance(v, dict)}

def load(asset_dir: str | Path) -> dict | None:
    """The stored prior for an asset dir, or ``None``. Never raises.

    The focused grounding record wins over the main prior's grounding when both
    exist: it answers the question better.

    Either record alone is enough to return something: an object with only a
    focused grounding answer still gets its profile selected.

    Legacy fallback: an older record (`LEGACY_VERSIONS`) whose views still match is
    read, tagged: its class/size/handle as they are (`_legacy_prior`), and a grounding
    version-1 `value` mapped to `support` (standing -> floor, unposed -> loose,
    mounted -> wall) with `grounding_source: legacy_v1`. A current record always wins
    over a legacy one. A record without `build` keeps the shell mass model.
    """
    from simsure.core import profiles as _p
    d = Path(asset_dir)
    views = d / "views.png"

    def _read(sch):
        """`(record, legacy)`: the current record, else an older-version record whose
        views still match (flagged legacy), else `(None, False)`."""
        r = vc.load_record(d, sch)
        if not vc.record_is_stale(r, sch, views):
            return r, False
        v = ((r or {}).get("_meta") or {}).get("schema_version")
        if (v in LEGACY_VERSIONS.get(sch["name"], ())
                and not vc.record_is_stale(r, {**sch, "version": v}, views)):
            return r, True
        return None, False

    rec, rec_legacy = _read(schema())
    focused, foc_legacy = _read(grounding_schema())
    out = dict(rec or {})
    if rec_legacy:
        # an older main record carried a `grounding` block; it is a legacy
        # grounding answer, never the profile's current one
        old_g = out.pop("grounding", None)
        out["_legacy_prior"] = True
    else:
        old_g = None
    g, meta, legacy = None, None, False
    if focused and focused.get("grounding"):
        g, meta, legacy = focused["grounding"], focused.get("_meta", {}), foc_legacy
    elif isinstance(old_g, dict) and old_g.get("value"):
        g, meta, legacy = old_g, None, True       # not a focused answer
    if g is None:
        return out or None
    if legacy:
        g = {**g, "support": _p.GROUNDING_TO_SUPPORT.get(g.get("value"), "unknown")}
        out["_grounding_legacy"] = True
    out["grounding"] = g
    # Keep the focused record's provenance with the answer it belongs to: the two
    # calls can be served by different backends, and `grounding_source` must name
    # the one that actually answered this block.
    if meta is not None:
        out["_grounding_meta"] = meta
    return out


from simsure.core.prior_fields import _block, size_of  # noqa: F401  (re-exported)


def support_of(prior: dict | None) -> str:
    """floor / tabletop / wall / ceiling / builtin / loose / ``unknown``.

    A `low`-confidence answer is `unknown`: it then runs the standing gates, tagged,
    instead of selecting a profile on a guess.
    """
    g = _block(prior, "grounding")
    s = g.get("support")
    if not s or g.get("confidence") == "low":
        return "unknown"
    return s


def grounding_of(prior: dict | None) -> str:
    """``standing`` / ``unposed`` / ``mounted`` / ``unknown`` — the grounding axis.

    Read off :func:`support_of` through ``simsure.core.profiles.SUPPORT_TO_GROUNDING``.
    A record with no ``support`` but a legacy ``value`` is read as that value.

    No prior at all is ``unknown``, which scores as ``standing`` and is tagged —
    the gates keep running, nothing is hidden, and the rate stays recomputable once
    the answer exists.
    """
    from simsure.core import profiles as _p
    g = _block(prior, "grounding")
    if "support" in g:
        return _p.grounding_for_support(support_of(prior))
    # as written, even out of set: `read_axes` scores it `standing` and marks it
    # `invalid`, which keeps the evidence about a misbehaving writer
    return g.get("value") or "unknown"


def mobility_of(prior: dict | None) -> str | None:
    return _block(prior, "grounding").get("mobility")


def interactions_of(prior: dict | None) -> list[dict]:
    """``[{"part", "action"}, ...]`` as the VLM chose them (before the geometry
    filter). ``action: none`` entries are dropped: nothing to test."""
    got = _block(prior, "grounding").get("interactions")
    if not isinstance(got, list):
        return []
    return [it for it in got if isinstance(it, dict) and it.get("part")
            and it.get("action") not in (None, "none")]


def filter_interactions(intents: list[dict], part_dims: dict[str, dict]
                        ) -> tuple[list[dict], list[dict]]:
    """The geometry filter on the VLM's intents. Returns (kept, dropped).

    ``part_dims``: ``{part name: {"min_width_m": float, "has_collider": bool}}``,
    measured on the converted asset (:func:`part_dims_from_model`). Every intent
    needs a measured part with a collider; a part with no measurement is dropped,
    never assumed to fit.

    There is no jaw-width cut here: a part's thinnest side says nothing about whether
    it has a graspable feature (a basket's rim, a chair's rail). The grasp sampler is
    the real test: it looks for antipodal pairs within the jaw on the part's collider,
    and an intent with none is n/a there, with that reason.
    """
    kept, dropped = [], []
    for it in intents:
        d = part_dims.get(it.get("part"))
        why = None
        if not d:
            why = "part not measured"
        elif not d.get("has_collider"):
            why = "no collider"
        (dropped if why else kept).append({**it, **({"why": why} if why else {})})
    return kept, dropped


def part_dims_from_model(model, data, part_geoms: dict[str, list[str]]) -> dict:
    """``{part: {"min_width_m", "has_collider"}}`` from a compiled MuJoCo model.

    ``part_geoms`` names each part's geoms (the converter knows which geoms a part
    became). Width is the smallest principal extent of the part's collider vertices
    in world frame (all geoms when it has no collider), i.e. how wide the jaw must
    open across its thinnest direction. :data:`WHOLE_OBJECT` may be passed with every
    geom.
    """
    import mujoco
    import numpy as np

    out = {}
    for part, names in part_geoms.items():
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names]
        ids = [i for i in ids if i >= 0]
        col = [i for i in ids if model.geom_contype[i] or model.geom_conaffinity[i]]
        pts = []
        for i in (col or ids):
            if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                m = model.geom_dataid[i]
                a, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
                v = np.asarray(model.mesh_vert[a:a + n], float)
            else:                                     # primitives: local AABB corners
                c, h = model.geom_aabb[i][:3], model.geom_aabb[i][3:]
                v = c + np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                                  for z in (-1, 1)]) * h
            pts.append(v @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i])
        if not pts:
            out[part] = {"min_width_m": None, "has_collider": False}
            continue
        p = np.vstack(pts)
        p = p - p.mean(0)
        axes = np.linalg.svd(p, full_matrices=False)[2] if len(p) > 2 else np.eye(3)
        ext = np.ptp(p @ axes.T, axis=0)
        out[part] = {"min_width_m": round(float(ext.min()), 4),
                     "has_collider": bool(col)}
    return out


def class_of(prior: dict | None) -> str | None:
    return _block(prior, "class").get("value")


def height_m_of(prior: dict | None) -> float | None:
    return _block(prior, "size").get("height_m")


def part_masses_of(prior: dict | None) -> dict[str, float]:
    """``{part: kg}`` — a VLM mass, the only estimate that does not route through s."""
    return {k: v["mass_kg"] for k, v in (_block(prior, "size").get("parts") or {}).items()
            if "mass_kg" in v}


def build_of(prior: dict | None) -> dict[str, str]:
    """``{part name: "solid" | "shell"}`` from the `build` block. Empty = not asked
    (an older record) or not answered: every part then keeps the shell model."""
    parts = _block(prior, "build").get("parts")
    return {k: v["build"] for k, v in (parts if isinstance(parts, dict) else {}).items()
            if isinstance(v, dict) and v.get("build") in BUILDS}


def materials_of(prior: dict | None) -> dict[str, dict]:
    """``{part name: {"material": class, "confidence": low|medium|high|None}}`` from the
    `material` block. Empty = not asked (an older record) or not answered."""
    parts = _block(prior, "material").get("parts")
    return {k: {"material": v["material"], "confidence": v.get("confidence")}
            for k, v in (parts if isinstance(parts, dict) else {}).items()
            if isinstance(v, dict) and v.get("material") in MATERIAL_CLASSES}


def whole_object_material(prior: dict | None) -> dict | None:
    """The `whole object` answer; else, when the model named only sub-parts, the
    majority class among them, tagged
    ``derived: majority``. ``None`` when nothing was answered."""
    m = materials_of(prior)
    if WHOLE_OBJECT in m:
        return m[WHOLE_OBJECT]
    if not m:
        return None
    from collections import Counter
    top = Counter(v["material"] for v in m.values()).most_common(1)[0][0]
    return {"material": top, "confidence": "low", "derived": "majority"}


def height_of(prior: dict | None) -> float | None:
    """The prior's overall upright height in metres, or ``None``.

    The accessor lives here, next to the schema, so reader and writer share one
    layout.
    """
    h = _block(prior, "size").get("height_m")
    return float(h) if isinstance(h, (int, float)) and float(h) > 0 else None


def handle_of(prior: dict | None) -> str | None:
    """The handle part, or None when the model says there is no handle.

    The schema makes ``part`` required whenever a part list exists, so a ``kind: none``
    answer still names a part (e.g. scissors). ``kind`` is the abstention;
    ``none``/``unknown`` must not hand the `handle` repair a pull point."""
    h = _block(prior, "handle")
    if h.get("kind") in ("none", "unknown"):
        return None
    return h.get("part")


def convert_info_fields(prior: dict | None) -> dict:
    """Exactly what the converter must merge into ``convert_info.json``.

    The key names are imported from the consumer, not spelled here: a mismatch would
    leave the axis ``unknown`` and score every object ``*-Standing``, which looks like
    working. The string exists once, in :mod:`simsure.core.profiles`.

    Not plain ``grounding``: the converter already writes ``grounding: "freejoint"``.
    """
    from simsure.core import profiles as _p
    return {
        _p.GROUNDING_KEY: grounding_of(prior),
        # From the focused record when one answered, because the two calls may run
        # on different backends and this field names who answered this block.
        _p.GROUNDING_SOURCE_KEY: (
            "legacy_v1" if (prior or {}).get("_grounding_legacy") else
            vc.provenance({"_meta": (prior or {}).get("_grounding_meta")})
            if (prior or {}).get("_grounding_meta") else vc.provenance(prior)),
        "grounding_focused": bool((prior or {}).get("_grounding_meta")),
        # the profiler fields under the axis; interactions before the geometry
        # filter, which needs the built model (`filter_interactions`)
        _p.SUPPORT_KEY: support_of(prior),
        _p.MOBILITY_KEY: mobility_of(prior),
        _p.INTERACTIONS_KEY: interactions_of(prior),
        "object_class": class_of(prior),
        # class/size/handle read off an older record (`load`, `LEGACY_VERSIONS`)
        "object_prior_legacy": bool((prior or {}).get("_legacy_prior")),
        # From the record, not the module constant: this field says which contract
        # produced the answer.
        "object_prior_schema": (
            f"{(prior or {}).get('_meta', {}).get('schema', 'object_prior')}"
            f"/{(prior or {}).get('_meta', {}).get('schema_version', SCHEMA_VERSION)}"),
        # Both records' validator problems; the focused record's live under
        # `_grounding_meta`.
        "object_prior_problems": (
            list((prior or {}).get("_meta", {}).get("problems", []))
            + list((prior or {}).get("_grounding_meta", {}).get("problems", []))),
    }


def info_fields_for(asset_dir: str | Path) -> dict:
    """:func:`convert_info_fields` for the prior stored beside ``asset_dir``.

    The one loader every converter uses, so "where does the prior live" is answered in
    one place. Pass the directory holding the raw asset: the prior is written next to
    the source, and a converter's fresh output directory cannot contain one. The wrong
    directory silently leaves every object `unknown`, scored as `standing`.

    Never raises: with no prior, or a broken one, the fields still exist and grounding
    reads `unknown` with source `none`, which `read_axes` scores `standing` and tags
    `assumed`. A malformed answer must cost the asset its annotation, not its build.
    """
    try:
        return convert_info_fields(load(asset_dir))
    except Exception:                                                   # noqa: BLE001
        return convert_info_fields(None)

