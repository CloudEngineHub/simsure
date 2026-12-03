"""Author ``object_prior.json`` / grounding / travel with a VLM ([vlm] extra).

The author half: the prompts and the `ask*` calls. Schemas and readers are in
:mod:`simsure.priors.reader`.

    from simsure.priors.author import object_prior as op
    rec = op.ask(asset_dir, views, oid=oid, category=cat, object_name=name)
"""
from __future__ import annotations

from pathlib import Path

from simsure.core import materials as _materials
from simsure.priors.author import backends as vc
from simsure.priors.reader import (
    WHOLE_OBJECT,
    grounding_schema,
    offered_parts,
    schema,
    travel_schema,
)


#: Neutral on purpose: no "X is the common answer", and no hint of which answer hides
#: a defect. Each label gets plain examples and nothing else.
GROUNDING_PROMPT = """# How does this object meet the world, and how is it handled?

Look at `{views}` — four rendered views of ONE object, in the pose its file has.
{name_help}{part_help}
Answer these fields, in this order.

`what` — one sentence: what the object is, and where it would be in a real room.

`support` — what holds the object when it is in normal use. Judge from the views;
part names can be wrong. Go down this list and take the FIRST that fits:
  * `ceiling`  — hangs from the ceiling: pendant lamp (shade on a cord or rod with
    a canopy at the top), ceiling fan, chandelier.
  * `wall`     — hangs on or is fixed to a wall. It has a flat back and nothing to
    stand on: wall clock, mirror, picture frame, towel rail, a flat screen or panel
    with no stand, a switch or socket on its plate, a shield or other display
    piece, a thin flat board; also a wall cabinet (an upper kitchen cabinet that
    hangs on the wall above the worktop), even when it is part of a fitted run.
  * `builtin`  — fixed into a cabinet run, a counter or the building; NOT
    free-standing, even when it reaches the floor: a base or tall unit of a fitted
    kitchen run (plain box, no feet, often a recessed toe kick, plain sides made to
    stand in a row: a base cabinet under a worktop, a tall larder or oven housing), an under-counter or built-in
    appliance (dishwasher, oven, a microwave with a trim frame), sink, faucet,
    window, door in its frame, a bench or post bolted down on base plates.
  * `floor`    — stands FREE on the floor on its own base, legs or wheels:
    wardrobe, dresser, fridge, chair, floor lamp, washing machine; also a car,
    cart or other vehicle on its wheels, a boat on its hull, a LARGE statue.
  * `tabletop` — stands free on a table, counter or shelf on its own base:
    microwave, table lamp, kettle, bottle, monitor on its stand, toaster; also a
    figurine, doll, toy, statue or animal model that stands on its feet, legs or
    base, a toy or scale-model vehicle on its wheels, a model ship on its hull.
  * `loose`    — the LAST choice: the object has NO designed upright and works in
    any orientation: remote control, phone, doughnut, lighter, pen, hand tool,
    weapon, glasses, ball, cable, a felt pad. Before you answer `loose`, ask: is
    there a side it is MADE to stand or sit on, the right way up? If yes, it is
    NOT loose but `tabletop` (or `floor` if large), even when small and carried:
    a mug, bottle or plate on its bottom, a lamp on its base, a computer mouse on
    its underside, a helmet on its rim or display stand, a figure on its feet
    (also in a T-pose or mid-step), a bag, backpack, case or kit on its bottom, a
    model rocket on its fins, an ornament on its base, a skateboard on its wheels.
    Being held, worn or carried decides nothing either way: only whether it has a
    designed upright does.
  * `unknown`  — you cannot tell.

`mobility` — `wheels` if it rolls on wheels or casters, else `none`.

`interactions` — how a person handles it with one hand: a list of
{{"part": ..., "action": ...}}.
  * `part`: copy one name EXACTLY from the part list, or `{whole}`. Never invent a
    name. If no listed part fits, leave that interaction out.
  * `action`: `pick_up` (lift the object by this part), `pull_open_by_handle` (grip
    this handle to open a door, drawer or lid), `push_open` (push this part to open
    it; it has no handle), `turn` (grip and rotate: a knob, a dial, a tap handle).
  A mug: [{{"part": "Handle", "action": "pick_up"}}, {{"part": "Body", "action":
  "pick_up"}}]. A wardrobe nobody lifts, with handles on its doors:
  [{{"part": "Door Handle", "action": "pull_open_by_handle"}}]. An empty list is a
  valid answer.

`confidence` — low | medium | high, for `support`.

Reply with ONLY this JSON:
{{"grounding": {{"what": "<one sentence>",
                "support": "floor|tabletop|wall|ceiling|builtin|loose|unknown",
                "mobility": "none|wheels",
                "interactions": [{{"part": "<name from the list>", "action": "<action>"}}],
                "confidence": "low|medium|high", "why": "few words"}}}}
"""


def name_hint(category: str | None = None, object_name: str | None = None) -> str:
    """The source's names as a hint line, or "" when the source names nothing.

    Without names the model reads flat props rendered alone as fixtures (plates as
    ceiling lights, books and blankets as wall panels). The views still win when the
    two disagree.
    """
    name, cat = (str(x or "").strip() for x in (object_name, category))
    if name and cat and name.lower() != cat.lower():
        label = f"'{name}' (category '{cat}')"
    elif name or cat:
        label = f"'{name or cat}'"
    else:
        return ""
    return (f"\nThe source labels this object {label}; use it to read the views, but "
            "judge support from the views.\n")


def grounding_prompt(views_name: str = "views.png", parts: list[str] | None = None,
                     category: str | None = None,
                     object_name: str | None = None) -> str:
    listed = "\n".join(f"    {p}" for p in offered_parts(parts))
    part_help = f"\nPart names in this object:\n{listed}\n"
    return GROUNDING_PROMPT.format(views=views_name, part_help=part_help,
                                   name_help=name_hint(category, object_name),
                                   whole=WHOLE_OBJECT)


def ask_grounding(asset_dir, views, *, oid: str = "", parts: list[str] | None = None,
                  category: str | None = None, object_name: str | None = None,
                  backend=None, force: bool = False) -> dict | None:
    """The focused profiler call. Cached and recorded separately from the prior.

    Gets the part names (to close `interactions`) and the source's category /
    object_name as a hint the views overrule (:func:`name_hint`).
    """
    be = (backend if isinstance(backend, vc.Backend) or backend is None
          else vc.get_backend(backend))
    return vc.ask(views, grounding_prompt(Path(views).name, parts, category, object_name),
                  grounding_schema(parts), backend=be, record_dir=asset_dir, oid=oid,
                  force=force)


# --------------------------------------------------------------------------- #
# the prompt
# --------------------------------------------------------------------------- #
def prompt(category: str | None = None, object_name: str | None = None,
           parts: list[str] | None = None, views_name: str = "views.png") -> str:
    """The question, with BOTH name strings and the closed answer sets."""
    part_help = ""
    if parts:
        listed = "\n".join(f"    {p}" for p in parts[:60])
        part_help = ("\nPart names in this object (use these verbatim for "
                     f"`handle.part`, `build.parts` and `material.parts`):\n{listed}\n")
    return f"""# Object prior

Look at `{views_name}` (labelled multi-view render of ONE object) and write
`object_prior_answer.json` in this directory.

Two name strings ship with this object and they often disagree:

  * dataset category : {category or "(none)"}
  * author's name    : {object_name or "(none)"}

Measured on a staged sample they disagree about what the thing is **57% of the
time**: sometimes the name refines the category (`Furniture` + `Wardrobe` -> a
wardrobe), sometimes it is a product SKU or another language, sometimes the
category was right and the name is not (`Beverage Container` + `Iced Tea`). You
can see the object; neither string can. Say which you believe in `class.believes`.
{part_help}
```json
{{
  "class":     {{"value": "furniture|indoor-environment object|other",
                "believes": "category|object_name|both|neither", "why": "few words"}},
  "size":      {{"height_m": <metres>, "width_m": <metres>, "depth_m": <metres>,
                "confidence": "low|medium|high",
                "parts": {{"<part name>": {{"mass_kg": <kg>}}}}}},
  "handle":    {{"part": "<part name>", "kind": "bar|knob|recessed|edge|none|unknown",
                "confidence": "low|medium|high"}},
  "build":     {{"parts": {{"<part name>": "solid|shell"}}}},
  "material":  {{"parts": {{"<part name>": {{"material": "<one class below>",
                                           "confidence": "low|medium|high"}}}}}}
}}
```

**Omit any block you cannot answer** — the whole block, not a guessed value. An
omitted block falls back to the existing default; a confident wrong one does not,
and is far more expensive. Use only the listed words: an answer outside the set is
discarded exactly like an omission.

## class

Is this a piece of **furniture** (something a room is furnished with, that a robot
opens or moves), an **indoor-environment object** (fixture, appliance, fitting —
part of the room rather than furniture), or **other** (a prop, a product, a
vehicle, an outdoor thing)? This is compared against a hand-maintained set of
categories; systematic disagreement is how we find that set drawn wrong.

## size — dimensions, not kilograms

Give the object's **overall dimensions in metres** as it would be in a real room
(`height_m` is the upright height and matters most: the whole object is scaled by
it, and mass rises roughly as the SQUARE of that scale — measured 2.0-2.1,
not the cube, because most parts price as a shell). Density is already known per
material; what nothing can recover is how big the thing is.

`parts[*].mass_kg` is optional and only worth giving when you actually know a real
mass for a named part — it is the one estimate that does not go through the scale.

## handle

`handle.part` is the **name of the graspable part** — never a pixel coordinate,
never a description. Omit the block if no part is separately graspable, or answer
`"kind": "none"` when the object genuinely has no handle (a push door, a lid lifted
by its rim).

## build — is each part a solid body or a thin shell?

For **every listed part**, `solid` or `shell`. This sets how the part's mass is
computed: a solid part weighs its whole volume, a shell weighs only its walls.

* **solid** — the part is filled material: a cast or weighted lamp base, a
  counterweight, a solid wood leg or post, a stone or marble piece, a filled block.
* **shell** — the part is a thin wall around air, or a thin sheet: a lampshade, a
  sheet-metal panel or door, a fan cage, a hollow plastic housing, a bottle wall,
  a cabinet side.

Judge how the real object is made, not how the mesh looks. Leave out a part you
cannot judge; it is then priced as a shell.

{material_section(parts)}"""


def material_section(parts: list[str] | None = None) -> str:
    """The `material` question, shared by the full prompt and :func:`material_prompt`
    (the same words in both, so a merged answer means what a full one means)."""
    classes = "\n".join(
        f"  * `{k}` ({m.density:g} kg/m3)" + (f" - {m.note}" if m.note else "")
        for k, m in _materials.MATERIALS.items())
    who = ("**every listed part**" if parts else
           f"the object as a whole (key `{WHOLE_OBJECT}`), plus any clearly separate "
           "part made of something else, under a short name")
    return f"""## material — what is each part made of?

For {who}: the ONE class below that the real part is mostly made of, and how sure
you are. It sets the part's density (and the wall gauge of a thin part) when the
dataset gives none. Classes, with their density:

{classes}

Judge the real object, not the render colours: a painted cabinet door is still
`wood_panel`, a chrome-look plastic knob is `plastic`. Pick the closest class; use
`confidence: low` when the views cannot settle it. Leave out a part only when it is
not visible at all.
"""


# --------------------------------------------------------------------------- #
# the call
# --------------------------------------------------------------------------- #
def ask(asset_dir: str | Path, views: str | Path, *, oid: str = "",
        category: str | None = None, object_name: str | None = None,
        parts: list[str] | None = None, backend: vc.Backend | str | None = None,
        force: bool = False) -> dict | None:
    """One cached object prior for one asset. ``None`` = no answer yet.

    Cached on ``oid + views hash + schema version``; an existing record is returned
    without querying anything.
    """
    sch = schema(parts)
    be = backend if isinstance(backend, vc.Backend) or backend is None else vc.get_backend(backend)
    return vc.ask(views, prompt(category, object_name, parts, Path(views).name), sch,
                  backend=be, record_dir=asset_dir, oid=oid, force=force)


TRAVEL_PROMPT = """# How far does each moving part travel?

Look at `{views}` — four rendered views of ONE object, about **{size}** at its
longest side.
{part_help}
For each part that MOVES, say what kind of motion it has and how far it goes. Skip
every part that does not move — a frame, a body, a foot. Answering fewer parts well
beats answering all of them.

  `role` — one of:
    * `closure`  — it has a closed state and an open one: a door, a lid, a drawer,
      a hatch. Opening it is the point of the mechanism.
    * `spinner`  — it turns and has no open state at all: a wheel, a caster, a
      free-turning knob. "How far did it open" is not a question about it.
    * `micro`    — its travel is SMALL AND THAT IS CORRECT: a trigger, a button, a
      switch, a latch, a safety catch. A few millimetres or a few degrees is the
      whole mechanism, not a defect.
    * `unknown`  — you cannot tell.

  `travel_deg` — for something that ROTATES, how many degrees from shut to fully
    open. A cupboard door is about 90. A trigger is a few.
  `travel_m`   — for something that SLIDES, how far in metres. A drawer in a desk
    is perhaps 0.4. A pistol trigger is about 0.005.

Give whichever of the two fits the motion; give neither if you are unsure of the
magnitude but sure of the `role` — the role alone is useful.

Reply with ONLY this JSON:
{{"travel": {{"parts": {{
    "<part name>": {{"role": "closure|spinner|micro|unknown",
                    "travel_deg": <degrees>, "travel_m": <metres>,
                    "confidence": "low|medium|high"}}
}}}}}}

## why this is asked

A range too small to look like an opening is currently treated as a broken
annotation and replaced with a flat 90 deg or 10 cm. On a 20 cm object that
substitute is half the object, and on a pistol whose trigger correctly declares
5 mm it invents a 10 cm trigger pull. Your answer is what tells the pipeline which
small ranges are correct — so `micro` on a trigger is worth as much as a number.
"""


def travel_prompt(parts: list[str] | None = None, extent_m: float | None = None,
                  views_name: str = "views.png") -> str:
    """The question. `extent_m` is the object's longest side, and it is in the prompt
    because "how far does it slide" is unanswerable without knowing how big the thing
    is — a 40 cm drawer is a desk and an absurdity on a jewellery box."""
    part_help = ""
    if parts:
        listed = "\n".join(f"    {x}" for x in parts[:60])
        part_help = ("\nPart names in this object (use one of these verbatim as the "
                     f"key):\n{listed}\n")
    size = f"{extent_m:.2f} m" if extent_m else "an unknown size"
    return TRAVEL_PROMPT.format(views=views_name, part_help=part_help, size=size)


def ask_travel(asset_dir, views, *, oid: str = "", parts: list[str] | None = None,
               extent_m: float | None = None, backend=None,
               force: bool = False) -> dict | None:
    """The focused travel call. Cached and recorded separately from the prior.

    Gets the part names and the object's size, not the category or author name: the
    two name strings often disagree about what the object is, and this question is
    about its parts rather than its label.
    """
    be = (backend if isinstance(backend, vc.Backend) or backend is None
          else vc.get_backend(backend))
    return vc.ask(views, travel_prompt(parts, extent_m, Path(views).name),
                  travel_schema(parts), backend=be, record_dir=asset_dir, oid=oid,
                  force=force)
