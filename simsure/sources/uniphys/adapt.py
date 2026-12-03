"""One UniPhys-40K entity -> the staged shape `refine.convert` reads.

The convention bridge. Each mapping below is a measured claim about UniPhys, not an
assumption, because a convention mismatch does not raise. The ones that decide code are:

* **Up is +Y.** Every probed object's part-mesh bbox has ``min(Y) ~ 0`` — the asset
  rests on the Y=0 plane. PhysXVerse is +Y too and `convert.compute_frame` hardcodes
  it, so no rotation is applied here. `up_axis_evidence` in the record carries the
  per-object measurement so the claim can be checked over a whole run instead of
  trusted.
* **`object.json:volume` is `[L, W, H]` in cm**, height last — the same slot
  PhysXVerse's ``"W*D*H"`` string puts it in, and the only entry `_declared_dims`
  actually uses. 30 of 40 probed objects agree that ``volume[2]`` is the Y extent;
  the L/W disagreement is the usual close-extents coin flip and costs nothing,
  because only the height sets the metric scale.
* **Meshes are not normalised.** The longest axis ranges 0.1 - 325 mesh units across
  objects, so the declared height is the only metric anchor. Same as PhysXVerse.
* **Part meshes are in object-global coordinates** (the README builds `full_model` by
  concatenating them), so every link origin is ``0 0 0``, exactly as PhysXVerse writes.
* **`motion_info.<T>.pos` is the hinge position in mesh units**, not a child-frame
  transform — verified by matching each caster wheel's `pos` against its own part
  bbox centre. That is what PhysXVerse's joint ``<origin>`` holds, so it maps across
  directly and the fixed joint below the pivot negates it.
* **`range` is radians for `C`, mesh units for `B`.** PhysXVerse's URDF ``<limit>``
  wants exactly that; its `group_info` spec instead wants revolute lo/hi in units
  of PI (`convert.Converter.group_range`), so the spec divides and the URDF does not.
* **`motion_types` uses the same A/B/C/D alphabet as PhysXVerse** — B prismatic,
  C revolute, A contact-only, D fixed.

Two things UniPhys has that PhysXVerse does not — a real object mass in kg and a
per-part friction — are carried under a `uniphys` key and `parts[].uniphys_*`, never
merged into a PhysXVerse field name, so no reader can mistake one for the other.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: UniPhys motion label -> URDF joint type. `A` (contact-only, no relative motion) and
#: `D` (rigid) are not DOFs and never become joints.
MOTION_URDF = {"B": "prismatic", "C": "revolute"}

#: Order DOFs take when one part declares several. A chair declares `["B", "C"]` for
#: its seat plate: the gas lift carries the swivel, not the other way round, so the
#: slide is the parent joint. Applied by sort, so the emitted chain is deterministic
#: whatever order the annotation lists them in.
DOF_ORDER = ("B", "C")

#: `affordance` is 1-10, "a smaller value means higher affordance" (dataset README) --
#: the same direction and the same meaning as PhysXVerse's `priority_rank`
#: (1 = most likely to be touched). Carried straight across; the converter uses it only
#: to break exact hull-volume ties between groups.
_AFFORDANCE_IS_PRIORITY_RANK = True

#: Written into the finaljson so a record says which reader produced it. Bump when a
#: mapping above changes meaning; a staged object below this version is re-adapted.
#: Ratio |min|/extent below which an axis counts as sitting ON the ground plane.
#: 1 % of the object's own size: tight enough that an origin-centred asset (~0.5)
#: never qualifies, loose enough to survive a mesh whose floor is a hair off zero.
_FLOOR_TOL = 0.01

#: How much better (mean relative error, absolute) another axis assignment must fit
#: before the declared height is moved out of the last slot.
_REORDER_MARGIN = 0.05

#: Written into every staged object's marker; a staged object of another version is a
#: cache miss and re-stages.
ADAPT_VERSION = 3


def is_movable_group(v) -> bool:
    """Is this `group_info` value a movable group, or a plain list of part labels?

    The discriminator is element type, not length. A movable group is
    ``[[labels], "parent", [ax,ay,az, ox,oy,oz, lo, hi], TYPE]`` — four elements — and
    the base group is a bare list of labels, which is also four elements whenever the
    carcass has four parts. `convert.Converter.group_range` checks `v[0]` is a list and
    `v[3]` is a string; a `len(v) == 4` test would read a four-part carcass as a joint.
    """
    return (isinstance(v, (list, tuple)) and len(v) == 4
            and isinstance(v[0], (list, tuple)) and isinstance(v[3], str))


def movable_groups(group_info: dict | None) -> list:
    """Every movable group in a finaljson's `group_info`, in insertion order."""
    return [v for v in (group_info or {}).values() if is_movable_group(v)]


class AdaptError(ValueError):
    """This entity cannot be expressed in the staged contract at all.

    Raised, not swallowed: a half-adapted object reaching the converter is the failure
    mode `fetch.stage_object`'s marker protocol exists to prevent, and an object that
    silently loses its articulation gates as a rigid prop — which looks exactly like a
    pass (`convert.DroppedArticulation` documents the same trap).
    """


@dataclass
class Dof:
    """One degree of freedom, already in the staged contract's units."""

    part: int
    kind: str                      # "B" | "C"
    axis: np.ndarray               # unit, mesh frame
    pos: np.ndarray                # hinge position, mesh units
    lo: float                      # radians (C) or mesh units (B)
    hi: float
    damping: float | None = None


@dataclass
class Group:
    """A rigid set of part labels: `root` carries the pivot, the rest are fixed to it."""

    labels: list[int]
    dofs: list[Dof] = field(default_factory=list)

    @property
    def root(self) -> int:
        return self.labels[0]


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _vec3(x) -> np.ndarray | None:
    if not isinstance(x, (list, tuple)) or len(x) != 3:
        return None
    v = [_num(c) for c in x]
    if any(c is None for c in v):
        return None
    return np.asarray(v, float)


def obj_vertices(path: Path) -> np.ndarray:
    """The `v` lines only. trimesh would do this, but the adapter runs before any
    mesh library is wanted and a 47-part object should not pay a loader per part."""
    out: list[list[float]] = []
    with path.open() as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                if len(p) >= 4:
                    out.append([float(p[1]), float(p[2]), float(p[3])])
    return np.asarray(out, float) if out else np.zeros((0, 3))


def _map_kd(part_obj: Path) -> Path | None:
    """The texture this part's MTL binds, or None.

    UniPhys ships one `material.mtl` + `material_<n>.png` per entity and every part
    names a single `usemtl`. A part naming more than one is left untextured rather
    than textured with a guess — `convert.texture_for` keys atlases by content, so a
    wrong atlas is a wrong image on a real render, not a harmless default.
    """
    mtllib, used = None, set()
    with part_obj.open() as f:
        for line in f:
            if line.startswith("mtllib "):
                mtllib = line.split(None, 1)[1].strip()
            elif line.startswith("usemtl "):
                used.add(line.split(None, 1)[1].strip())
    if mtllib is None or len(used) != 1:
        return None
    mtl = part_obj.parent / mtllib
    if not mtl.exists():
        return None
    want, cur = next(iter(used)), None
    for line in mtl.read_text(errors="replace").splitlines():
        if line.startswith("newmtl "):
            cur = line.split(None, 1)[1].strip()
        elif cur == want and line.strip().startswith("map_Kd "):
            img = part_obj.parent / line.split(None, 1)[1].strip()
            return img if img.exists() else None
    return None


def _flat_kd(part_obj: Path) -> tuple[list[float], str] | None:
    """``(Kd, "<mtl>:<name>")`` of this part's single material, or None.

    The stage copies the OBJ and not the MTL, so a part with no image would render grey
    whatever its Kd. Same single-`usemtl` rule as
    `_map_kd`: a part naming several materials gets no guess."""
    mtllib, used = None, set()
    with part_obj.open() as f:
        for line in f:
            if line.startswith("mtllib "):
                mtllib = line.split(None, 1)[1].strip()
            elif line.startswith("usemtl "):
                used.add(line.split(None, 1)[1].strip())
    if mtllib is None or len(used) != 1:
        return None
    mtl = part_obj.parent / mtllib
    if not mtl.exists():
        return None
    want, cur = next(iter(used)), None
    for line in mtl.read_text(errors="replace").splitlines():
        t = line.split()
        if t and t[0] == "newmtl":
            cur = line.split(None, 1)[1].strip()
        elif cur == want and len(t) >= 4 and t[0] == "Kd":
            try:
                return [float(x) for x in t[1:4]], f"{mtllib}:{want}"
            except ValueError:
                return None
    return None


def _f(x) -> str:
    """Full-precision float literal for a URDF attribute.

    `repr` on a numpy scalar prints ``np.float64(0.5)`` under numpy 2, which
    `convert.parse_urdf_text` then feeds to `float()` and dies on. Every number that
    reaches an XML attribute goes through here.
    """
    return repr(float(x))


#: PNG magic. `convert.texture_for` `shutil.copy`s the staged `atlas.png` straight into
#: the MJCF asset dir and MuJoCo decodes it by the extension, so the bytes under that
#: name have to actually be a PNG.
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _stage_atlas(img: Path, dst: Path, label: int, rec: dict,
                 transcoded: dict[Path, Path]) -> None:
    """Put this part's bound texture at `dst` as a real PNG.

    UniPhys names JPEGs `.png`: about 18 % of atlases are JPEG bytes under a `.png`
    filename, which is what the MTL's `map_Kd` says. Hard-linked through, MuJoCo fails
    with `Error: error decoding PNG file` and the asset produces no record at all.

    Transcoding happens once, at stage time, and the result is cached with the object.
    A format Pillow cannot read leaves the part untextured (flat grey) and is recorded:
    a wrong atlas is a wrong image on a real render, and no atlas is honest.
    """
    head = b""
    try:
        with img.open("rb") as f:
            head = f.read(8)
    except OSError as e:                                             # noqa: BLE001
        rec["atlas_unreadable"].append({"part": label, "error": str(e)[:120]})
        return

    if head == _PNG_MAGIC:
        # Hard-link: every part of an entity usually binds the same image, and
        # `convert.texture_for` keys atlases by content so the duplicates collapse to
        # one MuJoCo texture anyway. A copy per part would pay the bytes twice.
        try:
            os.link(img, dst)
        except OSError:
            shutil.copy(img, dst)
        return

    # Not a PNG. Transcode once per source image, not once per part.
    if img in transcoded:
        try:
            os.link(transcoded[img], dst)
            return
        except OSError:
            shutil.copy(transcoded[img], dst)
            return
    try:
        from PIL import Image

        with Image.open(img) as im:
            # 8-bit RGB/RGBA only. MuJoCo accepts grey and palette too, but a CMYK or
            # 16-bit source would be a second decode failure of the same shape.
            im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
            im.save(dst, format="PNG")
    except Exception as e:                                           # noqa: BLE001
        rec["atlas_untranscodable"].append(
            {"part": label, "magic": head[:4].hex(), "error": f"{type(e).__name__}: {e}"[:120]})
        return
    transcoded[img] = dst
    rec["atlas_transcoded"].append({"part": label, "magic": head[:4].hex()})


def _link(e: Path) -> Path:
    """The entity directory inside an unpacked `UP_XXXXXXXX.zip`.

    The archive wraps the entity in a directory of its own id, and the dataset README
    warns that "a release archive may include source-specific grouping directories
    above each entity", so the entity is found by its `meta_data.json` rather than by
    assuming a depth.
    """
    if (e / "meta_data.json").exists():
        return e
    for d in sorted(p for p in e.rglob("meta_data.json")):
        return d.parent
    raise AdaptError(f"no meta_data.json under {e}")


def read_entity(entity: Path) -> dict:
    """Parse one entity's annotations. No geometry, no decisions."""
    e = _link(Path(entity))
    meta = json.loads((e / "meta_data.json").read_text())
    obj = json.loads((e / "annotations" / "object.json").read_text())
    parts: dict[int, dict] = {}
    for pj in sorted((e / "annotations").glob("part_*.json")):
        m = re.fullmatch(r"part_(\d+)", pj.stem)
        if m is None:
            continue
        parts[int(m.group(1))] = json.loads(pj.read_text())
    return {"dir": e, "meta": meta, "object": obj, "parts": parts}


def _dofs_of(label: int, pj: dict, rec: dict) -> list[Dof]:
    """Every usable DOF this part declares, in `DOF_ORDER`.

    A part that declares `motion_types: ["C"]` and then carries no `motion_info` entry,
    a null axis or a zero-length axis is the dataset's own gap, not ours. It is counted
    (`declared_no_spec`) and the part stays rigid — but it is counted, because the
    difference between "annotated articulated" and "buildable articulated" is the whole
    point of running the gates over an annotation release.
    """
    ki = pj.get("kinematic_info") or {}
    declared = [t for t in (ki.get("motion_types") or []) if t in MOTION_URDF]
    mi = ki.get("motion_info") or {}
    out: list[Dof] = []
    for kind in sorted(set(declared), key=lambda t: DOF_ORDER.index(t)):
        spec = mi.get(kind)
        axis = _vec3((spec or {}).get("axis"))
        if not isinstance(spec, dict) or axis is None or np.linalg.norm(axis) < 1e-9:
            rec["declared_no_spec"].append({"part": label, "motion": kind})
            continue
        pos = _vec3(spec.get("pos"))
        if pos is None:
            pos = np.zeros(3)
            rec["pos_defaulted"].append({"part": label, "motion": kind})
        rng = spec.get("range")
        lo = _num((rng or [None, None])[0]) if isinstance(rng, (list, tuple)) and len(rng) == 2 else None
        hi = _num((rng or [None, None])[1]) if isinstance(rng, (list, tuple)) and len(rng) == 2 else None
        if lo is None or hi is None:
            # No declared travel. PhysXVerse writes continuous joints the same way and
            # the converter has a documented path for it (assume +-180 deg, and say so),
            # so the honest emission is a limitless joint, not a fabricated range.
            lo = hi = None
            rec["range_missing"].append({"part": label, "motion": kind})
        if lo is not None and hi is not None and hi < lo:
            lo, hi = hi, lo
            rec["range_reversed"].append({"part": label, "motion": kind})
        out.append(Dof(part=label, kind=kind, axis=axis / np.linalg.norm(axis),
                       pos=pos, lo=lo, hi=hi,
                       damping=_num(spec.get("damping"))))
    return out


def _resolve_groups(parts: dict[int, dict], meshed: set[int], rec: dict) -> list[Group]:
    """UniPhys `dependency` sets -> disjoint rigid groups, deterministically.

    `dependency` is the set of labels that move with a part, including itself, and the
    dataset does not promise the sets are disjoint: the probed chair declares part 6
    with ``dependency [9, 2, 6]`` while part 9 separately declares ``[9]``. Emitting
    both puts `l_9` under two parent joints, which `convert.check_tree` refuses (such a
    shape can blow up `_subtree_parts`).

    So: movable parts are taken in ascending label order (the only order the data
    gives), each one claims the labels nobody has claimed yet, and a part whose own
    label is already claimed loses its DOF entirely. Every loss is recorded. Static
    parts fall into group 0, the carcass, which is also the parent of every movable
    group — UniPhys has no parent field, and `dependency` describes co-motion, not a
    hierarchy.

    Flattening to one level loses little: a nested articulation would show up as one
    movable group's membership containing another group's root, which a 200-object
    probe never showed (0 of 138 movable groups). `member_dropped_claimed` /
    `dof_dropped_label_claimed` count every overlap this resolution broke.
    """
    claimed: dict[int, int] = {}
    movable: list[Group] = []
    for label in sorted(parts):
        if label not in meshed:
            continue
        dofs = _dofs_of(label, parts[label], rec)
        if not dofs:
            continue
        if label in claimed:
            rec["dof_dropped_label_claimed"].append(
                {"part": label, "claimed_by": claimed[label]})
            continue
        mi = (parts[label].get("kinematic_info") or {}).get("motion_info") or {}
        dep = mi.get("dependency")
        members = [label]
        if isinstance(dep, (list, tuple)):
            for d in dep:
                d = int(d) if isinstance(d, (int, float, str)) and str(d).lstrip("-").isdigit() else None
                if d is None or d == label or d not in meshed:
                    continue
                if d in claimed:
                    rec["member_dropped_claimed"].append(
                        {"part": d, "wanted_by": label, "claimed_by": claimed[d]})
                    continue
                members.append(d)
        gidx = len(movable) + 1
        for d in members:
            claimed[d] = label
        movable.append(Group(labels=members, dofs=dofs))
        if len(dofs) > 1:
            rec["multi_dof_groups"].append({"root": label,
                                            "kinds": [d.kind for d in dofs]})
    static = [l for l in sorted(meshed) if l not in claimed]
    if not static:
        # Every meshed part moves. There is no carcass to hang the pivots on, and a
        # tree needs a root: the lowest-labelled movable group gives up its DOF and
        # becomes the base. Recorded, because it changes what the object is.
        if not movable:
            raise AdaptError("no meshed parts")
        base = movable.pop(0)
        rec["base_from_movable"] = {"root": base.root,
                                    "kinds": [d.kind for d in base.dofs]}
        static = base.labels
    return [Group(labels=static)] + movable


def _urdf(oid: str, groups: list[Group], meshed: set[int]) -> str:
    """The staged URDF, in PhysXVerse's exact layout.

    ``parent -movable-> abstract pivot -fixed-> mesh link`` is the only layout the
    converter reads (`convert.DroppedArticulation`); a standard URDF whose joint
    child carries the mesh loses every joint there and falls through to `run_rigid`.
    A multi-DOF group becomes the documented chain of mesh-free pivots, only the last
    of which carries the fixed joint down to the geometry.

    Joint origins compose by addition (no rotation in the rest pose), so DOF *i* gets
    ``pos_i - pos_(i-1)`` and the terminal fixed joint negates the running sum — which
    is what puts the object-global mesh back where it was.
    """
    L: list[str] = ["<?xml version='1.0' encoding='utf-8'?>", '<robot name="scene">']
    inertial = ('    <inertial>\n'
                '      <origin xyz="0 0 0" rpy="0 0 0" />\n'
                '      <mass value="1.0" />\n'
                '      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0" />\n'
                '    </inertial>')

    def link(name: str, part: int | None = None) -> None:
        L.append(f'  <link name="{name}">')
        L.append(inertial)
        if part is not None:
            L.append('    <visual>\n      <geometry>\n'
                     f'        <mesh filename="./../partobj/{oid}/{part}/{part}.obj" scale="1 1 1" />\n'
                     '      </geometry>\n'
                     '      <origin xyz="0 0 0" rpy="0 0 0" />\n'
                     '    </visual>')
        L.append("  </link>")

    def fixed(name: str, parent: str, child: str, xyz="0 0 0") -> None:
        L.append(f'  <joint name="{name}" type="fixed">\n'
                 f'    <parent link="{parent}" />\n    <child link="{child}" />\n'
                 f'    <origin xyz="{xyz}" rpy="0 0 0" />\n  </joint>')

    link("l_world")
    for lab in sorted(meshed):
        link(f"l_{lab}", lab)

    base = groups[0]
    fixed(f"joint_fixed_world{base.root}", "l_world", f"l_{base.root}")
    for a, b in zip(base.labels, base.labels[1:]):
        fixed(f"joint_fixed_{a}_{b}", f"l_{a}", f"l_{b}")

    for g in groups[1:]:
        parent = f"l_{base.root}"
        run = np.zeros(3)
        pivots = []
        for i, d in enumerate(g.dofs):
            last = i == len(g.dofs) - 1
            name = f"abstract_{d.kind}_{base.root}_{g.root}" if not last \
                else f"abstract_{base.root}_{g.root}"
            pivots.append(name)
            link(name)
            rel = d.pos - run
            run = d.pos
            lim = (f'    <limit lower="{_f(d.lo)}" upper="{_f(d.hi)}" effort="2000.0" velocity="2.0" />\n'
                   if d.lo is not None and d.hi is not None else "")
            L.append(
                f'  <joint name="joint_{MOTION_URDF[d.kind]}_{parent}_{name}" '
                f'type="{MOTION_URDF[d.kind]}">\n'
                f'    <parent link="{parent}" />\n    <child link="{name}" />\n'
                f'    <origin xyz="{_f(rel[0])} {_f(rel[1])} {_f(rel[2])}" rpy="0 0 0" />\n'
                f'    <axis xyz="{_f(d.axis[0])} {_f(d.axis[1])} {_f(d.axis[2])}" />\n'
                f'{lim}  </joint>')
            parent = name
        neg = -run
        fixed(f"joint_fixed_{pivots[-1]}", pivots[-1], f"l_{g.root}",
              f"{_f(neg[0])} {_f(neg[1])} {_f(neg[2])}")
        for a, b in zip(g.labels, g.labels[1:]):
            fixed(f"joint_fixed_{a}_{b}", f"l_{a}", f"l_{b}")

    L.append("</robot>")
    return "\n".join(L) + "\n"


def _group_info(groups: list[Group]) -> dict:
    """PhysXVerse's `group_info`, the half of the contract the URDF cannot carry.

    `convert.Converter.group_range` matches a spec back to a URDF joint by axis +
    origin, so the spec's origin is the joint's relative origin, not the absolute
    hinge — identical for a one-DOF group, different inside a chain. Revolute lo/hi
    are in units of PI there (`return float(lo) * np.pi`); prismatic are mesh units.
    A multi-DOF group emits one entry per DOF so each joint has a spec to find.
    """
    gi: dict[str, object] = {"0": list(groups[0].labels)}
    n = 0
    for g in groups[1:]:
        run = np.zeros(3)
        for d in g.dofs:
            rel = d.pos - run
            run = d.pos
            if d.lo is None or d.hi is None:
                continue              # continuous: the converter's own documented path
            lo, hi = (d.lo, d.hi) if d.kind == "B" else (d.lo / np.pi, d.hi / np.pi)
            n += 1
            gi[str(n)] = [list(g.labels), "0",
                          [*(float(x) for x in d.axis), *(float(x) for x in rel),
                           float(lo), float(hi)],
                          d.kind]
    return gi


def choose_dimension(vol, extent) -> tuple[str | None, dict | None]:
    """The `dimension` string to emit, and a record when it is not `volume` as declared.

    `convert.compute_frame` fixes up at mesh +Y and sets the metric scale as
    ``declared height / mesh-Y extent``, reading the height from the last slot. UniPhys
    documents `volume` as `[L, W, H]`, but on a 10,000-object sample the declared value
    that best fits the mesh's vertical extent is not the last one on 24 % of objects --
    a flat planner board declared 60*45*2 whose mesh stands 61 units tall would be scaled
    30x too small, and mass goes as roughly the cube of scale.

    So the triple is matched to the mesh's three extents under one uniform scale and the
    best assignment of axes (the same axis-free idea as `convert._declared_residual`),
    and the declared value assigned to mesh Y goes last. Every number emitted is one the
    release declared; only the slot changes. The up axis is not touched -- that stays
    `compute_frame`'s +Y.

    Returns `(None, None)` when the declaration is unusable.
    """
    import itertools

    v = [_num(x) for x in vol] if isinstance(vol, (list, tuple)) and len(vol) == 3 else []
    if len(v) != 3 or not all(x is not None and x > 0 for x in v):
        return None, None
    if not extent or len(extent) != 3 or min(extent) <= 0:
        return "*".join(f"{x:g}" for x in v), None
    d = np.asarray(v, float)
    best = None
    for perm in itertools.permutations(range(3)):     # perm[i] = mesh axis for d[i]
        e = np.array([extent[a] for a in perm], float)
        sc = float(np.exp(np.mean(np.log(d / e))))
        err = float(np.mean(np.abs(e * sc - d) / d))
        if best is None or err < best[0] - 1e-12:
            best = (err, perm, sc)
    err, perm, sc = best
    on_y = perm.index(1)
    # The declared order wins unless another assignment fits clearly better. A tie --
    # a cube, or two near-equal sides -- is not evidence against the declaration, and
    # moving a value on noise would trade one coin flip for another.
    declared_on_y = [p for p in itertools.permutations(range(3)) if p.index(1) == 2]
    as_declared = min(float(np.mean(np.abs(
        np.array([extent[a] for a in p], float)
        * np.exp(np.mean(np.log(d / np.array([extent[a] for a in p], float)))) - d) / d))
        for p in declared_on_y)
    if on_y == 2 or err > as_declared - _REORDER_MARGIN:
        return "*".join(f"{x:g}" for x in v), None
    order = [i for i in range(3) if i != on_y] + [on_y]
    emitted = [v[i] for i in order]
    height_rule = v[2] / float(extent[1])
    return "*".join(f"{x:g}" for x in emitted), {
        "declared": v, "emitted": emitted,
        "fit_residual": round(err, 4),
        # scale the height rule would have used, over the axis-free one
        "height_rule_over_fit": round(height_rule / sc, 4),
    }


def _finaljson(src: dict, groups: list[Group], meshed: set[int], rec: dict) -> dict:
    obj, meta = src["object"], src["meta"]
    vol = obj.get("volume")
    dim, reordered = choose_dimension(
        vol, (rec.get("up_axis_evidence") or {}).get("extent"))
    if dim is None:
        rec["dimension_unusable"] = vol
    if reordered:
        rec["dimension_reordered"] = reordered

    parts = []
    for lab in sorted(meshed):
        pj = src["parts"].get(lab) or {}
        pl = pj.get("part_level") or {}
        bi = pj.get("basic_info") or {}
        d = _num(bi.get("density"))
        parts.append({
            "label": lab,
            "name": pl.get("part_name"),
            "material": bi.get("material"),
            # PhysXVerse writes free text and `convert.density_of` regexes the number
            # back out of it; emitting the same string keeps that one reader honest
            # rather than adding a second density path it would have to learn.
            "density": f"{d:g} g/cm^3" if d is not None else None,
            "Young's Modulus (GPa)": _num(bi.get("young")),
            "Poisson's Ratio": _num(bi.get("poisson")),
            "priority_rank": _num(pl.get("affordance")),
            "Basic_description": pl.get("basic_description"),
            "Functional_description": pl.get("functional_description"),
            "Movement_description": pl.get("movement_description"),
            # UniPhys-only. Prefixed, never merged into a PhysXVerse field name.
            "uniphys_friction": _num(bi.get("friction")),
            "uniphys_hardness_hv": _num(bi.get("hardness")),
            "uniphys_graspable": pl.get("graspable"),
            "uniphys_pass_check": bi.get("pass_check"),
            "uniphys_grasp_description": pl.get("grasp_description"),
        })

    return {
        "object_name": obj.get("object_name") or meta.get("object", {}).get("object_name")
                       or meta.get("id"),
        "category": obj.get("category") or meta.get("object", {}).get("category"),
        "dimension": dim,
        "parts": parts,
        "group_info": _group_info(groups),
        "uniphys": {
            "id": meta.get("id"),
            "source": meta.get("source"),
            "annotation_version": (meta.get("annotation") or {}).get("version"),
            "mass_kg": _num(obj.get("mass")),
            "mass_rate": _num(obj.get("mass_rate")),
            "declared_volume_cm": vol,
            "adapt_version": ADAPT_VERSION,
            "adapt": rec,
        },
    }


def _up_axis_evidence(verts_by_part: dict[int, np.ndarray],
                      declared: list | None) -> dict:
    """Two independent readings of which axis is up, per object.

    Not used to decide anything — `convert.compute_frame` fixes up at +Y for every
    source. Recorded so "UniPhys is +Y" is checkable across a whole run instead of
    believed.

    `floor_axis` is None more often than not, and that is the honest answer. The test
    is "which axis has its minimum on zero", which only means anything for an asset
    placed on a ground plane. Many objects are centred on the origin instead, and there
    all three ratios sit near 0.5, so an `argmin` over them would report an axis chosen
    by rounding noise. A reading that cannot fire must not look like one that passed.

    `height_axis` is the independent one: scale by each candidate axis so it matches
    the declared height, and see which leaves the other two reproducing the declared
    L and W. It needs no ground plane.

    On a 40-object probe: floor fires on 17, all 17 say Y; the height test says Y on
    30, X on 4, Z on 6. Neither favours a non-Y axis decisively.
    """
    allv = np.vstack([v for v in verts_by_part.values() if len(v)])
    lo, hi = allv.min(0), allv.max(0)
    ext = np.maximum(hi - lo, 1e-12)
    rests = np.abs(lo) / ext                         # 0 => that axis' floor is at 0
    on_floor = [i for i in range(3) if rests[i] < _FLOOR_TOL]

    height_axis, height_err = None, None
    v = [_num(x) for x in (declared or [])] if declared else []
    if len(v) == 3 and all(x is not None and x > 0 for x in v):
        errs = []
        for u in range(3):
            s = v[2] / ext[u]
            rest = sorted((ext[i] * s for i in range(3) if i != u), reverse=True)
            dec = sorted(v[:2], reverse=True)
            errs.append((float(np.mean([abs(a - b) / b for a, b in zip(rest, dec)])), u))
        errs.sort()
        height_err, height_axis = errs[0]

    return {"extent": [float(x) for x in hi - lo],
            "min": [float(x) for x in lo],
            # exactly one axis on the floor, or None: ties and origin-centred assets
            # are not a reading.
            "floor_axis": on_floor[0] if len(on_floor) == 1 else None,
            "floor_residual": [float(x) for x in rests],
            "height_axis": height_axis,
            "height_residual": height_err}


def adapt(entity: Path, out_dir: Path, oid: str | None = None) -> dict:
    """Write `<out_dir>/<oid>/{<oid>.json,<oid>.urdf,partobj/...}`; return the record.

    The record is the audit trail: every DOF the dataset declared and this reader could
    not build, every dependency overlap it broke, and the per-object up-axis
    measurement. It is written into the finaljson under `uniphys.adapt` so it travels
    with the object into every arm's `convert_info.json`.
    """
    src = read_entity(entity)
    e, oid = src["dir"], (oid or src["meta"]["id"])
    rec: dict = {"declared_no_spec": [], "pos_defaulted": [], "range_missing": [],
                 "range_reversed": [], "dof_dropped_label_claimed": [],
                 "member_dropped_claimed": [], "multi_dof_groups": [],
                 "annotated_no_mesh": [], "empty_mesh": [],
                 "atlas_transcoded": [], "atlas_untranscodable": [],
                 "atlas_unreadable": []}
    # One transcode per source image, shared across the parts that bind it.
    transcoded: dict[Path, Path] = {}

    meshed: set[int] = set()
    verts: dict[int, np.ndarray] = {}
    for lab in sorted(src["parts"]):
        f = e / "parts" / f"part_{lab}.obj"
        if not f.exists():
            rec["annotated_no_mesh"].append(lab)
            continue
        v = obj_vertices(f)
        if len(v) < 3:
            rec["empty_mesh"].append(lab)
            continue
        meshed.add(lab)
        verts[lab] = v
    if not meshed:
        raise AdaptError(f"{oid}: no part mesh has geometry")

    groups = _resolve_groups(src["parts"], meshed, rec)
    rec["up_axis_evidence"] = _up_axis_evidence(
        verts, (src["object"] or {}).get("volume"))
    rec["n_parts_annotated"] = len(src["parts"])
    rec["n_parts_meshed"] = len(meshed)
    rec["n_movable_groups"] = len(groups) - 1
    rec["n_dofs"] = sum(len(g.dofs) for g in groups[1:])

    dst = Path(out_dir) / oid
    if dst.exists():
        # `fetch._stage_into` always builds in a private temp directory, so `dst` here
        # is either absent or a half-written attempt — never a live object. A direct
        # `adapt --out <the shared cache>` would be, though, and rmtree'ing a staged
        # object out from under a concurrent reader is not a mistake worth leaving
        # available. The marker is the same one `fetch._marker_ok` checks.
        if (dst / ".staged.json").exists():
            raise AdaptError(
                f"{dst} holds a COMPLETE stage ({oid}); refusing to overwrite it. "
                f"Adapt into a scratch directory, or delete it deliberately.")
        shutil.rmtree(dst)
    (dst / "partobj").mkdir(parents=True)
    for lab in sorted(meshed):
        pd = dst / "partobj" / str(lab)
        pd.mkdir()
        shutil.copy(e / "parts" / f"part_{lab}.obj", pd / f"{lab}.obj")
        img = _map_kd(e / "parts" / f"part_{lab}.obj")
        if img is not None:
            _stage_atlas(img, pd / "atlas.png", lab, rec, transcoded)
        if not (pd / "atlas.png").exists():
            kd = _flat_kd(e / "parts" / f"part_{lab}.obj")
            if kd is not None:
                from simsure.refine.convert.build import Converter
                Converter.write_part_colour(pd, kd[0], kd[1])

    (dst / f"{oid}.urdf").write_text(_urdf(oid, groups, meshed))
    fj = _finaljson(src, groups, meshed, rec)
    (dst / f"{oid}.json").write_text(json.dumps(fj, indent=4))
    return rec
