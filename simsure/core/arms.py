"""Arms: the release pipeline as repair sets, and the arm helpers every tier shares."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from simsure import config as _config


@dataclass(frozen=True)
class Repairs:
    """Which repairs are switched on. ``Repairs()`` is the asset as its source provides it."""
    coacd: bool = False          # decompose colliders instead of hulling the visual
    thicken: bool = False        # extrude thin parts into slabs; two triggers:
                                 # axis-aligned `_degenerate`, and the coarse CoACD
                                 # retry where a rotated wafer was left
    hollow: bool = False         # carve the leaf's colliders clear of the carcass
    rest_pose: bool = False      # straighten a standing asset that does not settle
                                 # as authored (`restpose.standing_rest_pose`)
    joint_range: bool = False    # a usable range: infer one for a limitless joint,
                                 # widen one too small to open (two triggers)
    joint_direction: bool = False   # probe both signs of the joint axis
    friction: bool = False       # per-geom mu from the part's material class
    frictionloss: bool = False   # static resistance at the DOF, sized per joint

    def as_record(self) -> dict:
        # TODO(hack): `ladder_order` is the constant "v6" (the step order the arm
        # names were numbered on) — kept so records stay byte-identical with the
        # equivalence reference outputs — drop the key — at the next record-schema bump.
        return {"repairs": sorted(k for k, v in self.__dict__.items() if v),
                "ladder_order": "v6"}


#: The release pipeline, as steps. One step may switch on two repairs: the "joint refinement" is
#: `joint_range` + `joint_direction`. S0 (the asset as its source provides it) -> S1 `coacd`
#: -> S2 `thicken` -> S3 `hollow` -> `rest_pose` -> joint refinement -> `frictionloss`. `rest_pose`
#: comes before `frictionloss` because the joint friction is sized from gravity in the
#: pose the asset rests in.
RELEASE_STEPS: tuple[tuple[str, ...], ...] = (
    ("coacd",), ("thicken",), ("hollow",), ("rest_pose",),
    ("joint_range", "joint_direction"), ("frictionloss",))

#: The release arm's name. The multi-joint release model (`refine.multijoint.run_perjoint`)
#: is built on the release arms only.
RELEASE_ARM = "release_v6"

#: `release_v6` + per-material `friction` (19-class mu table + geom priority,
#: `_friction_attr`): the Objaverse-rigid release arm and the friction stamp's converter.
RELEASE_V7_STEPS: tuple[tuple[str, ...], ...] = (*RELEASE_STEPS, ("friction",))


def _on(steps) -> Repairs:
    return Repairs(**{r: True for step in steps for r in step})


#: Arms with a name. `S0` = the asset as its source provides it (`verify --probes authored`).
NAMED_ARMS: dict[str, Repairs] = {
    "S0": Repairs(),
    RELEASE_ARM: _on(RELEASE_STEPS),
    "release_v7": _on(RELEASE_V7_STEPS),
}

#: Primitive colliders. Coarse boxes let most `will_not_open` objects open, where zero-clearance
#: CoACD hulls jam the leaf. `prim_release` = the release pipeline with one box per
#: connected component (`colliders.prim_boxes`) in place of CoACD; a part with more than
#: `PRIM_MAX_BOXES` components keeps CoACD. Mass is the release rule (visual mesh, spread
#: over the part's colliders by volume). Tried when release_v6 fails.
#: Two things differ from `RELEASE_ARM`: the collider source, and the drive direction.
#: `joint_direction` is on here, but `probe_kwargs` reads `arm_repairs`, which does not
#: know `prim_release`, so its probes drive one way only (`try_both_directions=False`).
#: Kept so records stay byte-identical with the released ones.
PRIM_ARMS: dict[str, Repairs] = {"prim_release": _on(RELEASE_STEPS)}

#: Separators of a CUSTOM arm: `<named arm>-<repair>[+<repair>...]` is that arm with
#: those repairs off, e.g. `release_v6-frictionloss`, `release_v6-thicken+hollow`.
ARM_MINUS, ARM_PLUS = "-", "+"


def arm_repairs(arm: str) -> "Repairs | None":
    """The `Repairs` an arm name means: a named arm (`NAMED_ARMS`), or a custom arm
    `<named arm>-<repair>[+<repair>...]` = that arm with each named repair switched off.
    None for any other name (`prim_release` is read from `PRIM_ARMS`).

    Raises KeyError on a custom arm that names an unknown repair or one its base arm
    does not have on, so a typo cannot run as the base arm under a new name."""
    if arm in NAMED_ARMS:
        return NAMED_ARMS[arm]
    base, sep, rest = arm.partition(ARM_MINUS)
    if not sep or base not in NAMED_ARMS:
        return None
    reps = NAMED_ARMS[base]
    off = rest.split(ARM_PLUS)
    known = [f.name for f in dataclasses.fields(Repairs)]
    for r in off:
        if r not in known:
            raise KeyError(f"{arm!r}: no repair {r!r}; known: {known}")
        if not getattr(reps, r):
            raise KeyError(f"{arm!r}: {base} does not switch {r!r} on")
    if len(set(off)) != len(off):
        raise KeyError(f"{arm!r} names a repair twice")
    return dataclasses.replace(reps, **{r: False for r in off})


#: The fallback release arm: built only where the main arm fails (box colliders).
#: Released like the main arm, so it keeps models and builds + gates the multi-joint
#: release model too, under its own `_<arm>` keep dir.
FALLBACK_ARMS: tuple[str, ...] = ("prim_release",)


def release_arms() -> tuple[str, ...]:
    """Arms whose models can be released: the main arm, then the fallback."""
    return (RELEASE_ARM, *FALLBACK_ARMS)


def keep_subdir(arm: str) -> str:
    """'' for the main arm (`<keep>/<oid>`); `_<arm>` for a fallback."""
    return "" if arm == RELEASE_ARM else f"_{arm}"


def probe_kwargs(arm: str) -> dict:
    """The opt-in probe behaviour this arm's :class:`Repairs` switch on.

    ``joint_direction`` -> ``try_both_directions``: the sign of `+q opens` is our
    inference; when it is wrong the probe drives the leaf into the carcass and the record
    reads `did_not_open`, a failure of the guess charged to the asset. Keyed off
    `arm_repairs`, so `prim_release` (not a named arm) gets the plain probes.
    """
    rp = arm_repairs(arm) or Repairs()
    return {"try_both_directions": bool(rp.joint_direction)}


def builds_release(arm: str) -> bool:
    """Is ``arm`` one the multi-joint release model is built on? Only the release arms.
    A custom arm built from one (`release_v6-frictionloss`) is judged per asset like
    every other arm."""
    return arm in release_arms()


def ship_label(dataset: str | None) -> str:
    """The `_ships/<label>/` dir a kept model goes under: the source's release name.
    PhysX-Mobility runs on the PhysXVerse runner, so a runner name of `physxverse` (or none) is resolved by the
    active release (`[run] source`)."""
    if (dataset or "physxverse") == "physxverse":
        return (_config.load().run.source or "physxverse").strip()
    return dataset


def uses_coacd(arm: str) -> bool:
    """Does this arm pay the CoACD bill? Decides which per-object budget applies; a
    CoACD arm on the vanilla budget times out on objects it could finish."""
    if arm_repairs(arm) is not None:
        return arm_repairs(arm).coacd
    return arm in PRIM_ARMS          # parts with too many components still run CoACD
