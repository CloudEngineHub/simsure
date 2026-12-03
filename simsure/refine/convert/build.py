"""`Converter` (all mixins in one class), its build entry points `run`/`run_rigid`, and
`converter_for`.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from simsure.core.arms import PRIM_ARMS, Repairs, arm_repairs
from simsure.refine import colliders
from simsure.refine.convert.roles import (
    COACD_MAX_HULLS, COACD_THRESHOLD, HANDLE_RE, HOLLOW_PEN_MM, LeafGeometryDropped, _UNSET,
)
from simsure.refine.convert.mjcf_edit import (
    FILTERPARENT, _fmt, _round_or_none, _xml_name, clear_rest_overlap, friction_scale,
    joint_noslip, raise_slides_to_probe_floor,
)
from simsure.refine.convert.urdf import DroppedArticulation, check_tree
from simsure.refine.convert.hulls import HullMixin
from simsure.refine.convert.source import SourceMixin
from simsure.refine.convert.mass import MassMixin
from simsure.refine.convert.frame import FrameMixin
from simsure.refine.convert.joints import JointMixin
from simsure.refine.convert.emit import EmitMixin


def converter_for(oid: str, arm: str, out_root: Path, src_root: Path, *,
                  release: str = "physxverse", prefix: str = "px"):
    """Build the Converter an arm name asks for (`core.arms`): a repair set on the shell
    mass model, or `prim_release` (the release pipeline with box colliders). ``release`` /
    ``prefix``: the release the asset is recorded and named as (`sources.base.SourceSpec`).
    """
    ident = {"release": release, "prefix": prefix}
    if arm in PRIM_ARMS:
        return Converter(oid, out_root, src_root=src_root, **ident, repairs=PRIM_ARMS[arm],
                         frictionloss_k=friction_scale(), prim_colliders=True)
    reps = arm_repairs(arm)
    if reps is None:
        raise KeyError(f"unknown arm {arm!r}")
    return Converter(oid, out_root, src_root=src_root, **ident, repairs=reps,
                     frictionloss_k=friction_scale())


def rest_penetration(mo) -> dict:
    """A rigid prop has no travel to sweep, so the honest analogue is: do its own
    parts overlap in the one pose it has?"""
    import mujoco
    d = mujoco.MjData(mo)
    mujoco.mj_forward(mo, d)
    worst = 0.0
    for c in range(d.ncon):
        worst = max(worst, -float(d.contact[c].dist))
    return {"max_penetration_mm": round(worst * 1000.0, 2), "n_contacts": int(d.ncon),
            "measured": "rest pose (no joint to sweep)"}


def sweep_penetration(xml: Path, leaf_body: str, jtype: str, notes: list) -> dict:
    """Deepest leaf<->carcass overlap across the target joint's travel (mm)."""
    import mujoco

    try:
        mo = mujoco.MjModel.from_xml_path(str(xml))
    except Exception as e:
        notes.append(f"penetration screen skipped: {e}")
        return {"ok": False, "reason": str(e)[:120]}
    d = mujoco.MjData(mo)
    leaf_ids = {
        mujoco.mj_name2id(mo, mujoco.mjtObj.mjOBJ_BODY, n)
        for n in (leaf_body, f"{leaf_body}_m")
    } - {-1}
    leaf_geoms = {g for g in range(mo.ngeom) if mo.geom_bodyid[g] in leaf_ids}
    lo, hi = (mo.jnt_range[0] if mo.jnt_limited[0] else (0.0, np.pi / 2))
    worst, worst_q = 0.0, 0.0
    for q in np.linspace(lo, hi, 19):
        d.qpos[0] = q
        mujoco.mj_forward(mo, d)
        for c in range(d.ncon):
            con = d.contact[c]
            if ((con.geom1 in leaf_geoms) != (con.geom2 in leaf_geoms)) and con.dist < worst:
                worst, worst_q = con.dist, q
    return {
        "ok": True,
        "max_penetration_mm": round(-worst * 1000, 2),
        "at_q": round(float(worst_q), 4),
        "joint_type": jtype,
    }


@dataclass
class _Bodies:
    """The emitted bodies of one articulated build (`Converter._emit_bodies`)."""
    carcass_groups: list
    carcass_geoms: list
    extra_leaves: list
    placements: list
    leaf_group: str
    leaf_geoms: list
    leaf_off: np.ndarray


@dataclass
class BuildLog:
    """What a build did and found: defect counts and diagnostics, written by the converter
    mixins (and the Objaverse ladder, `rigid_package.ladder`) and copied into
    `convert_info.json` under the same names. Never an input to the build."""

    #: `prim` arm: per part, boxes emitted, or "coacd" when it had too many components
    prim_parts: list[dict] = field(default_factory=list)
    #: parts whose CoACD decomposition visibly failed and was re-run
    adaptive_refined: list[dict] = field(default_factory=list)
    #: Hollow parts whose decomposition filled their interior. A defect count, not a
    #: repair log; see CAVITY_UNRECOVERABLE.
    cavity_filled: list[dict] = field(default_factory=list)
    #: What actually set the metric scale, and what the prior would have set. Recorded
    #: even when it changed nothing, because "the rung was inert" and "the rung never
    #: ran" are the two readings that must stay distinguishable.
    vlm_size: dict = field(default_factory=dict)
    #: Parts CoACD could not decompose inside its wall-clock budget (or crashed on),
    #: which fall back to GSD hulls. A defect count like `cavity_filled`.
    #: `meshprep.coacd_budget_s` sets the budget; re-hull a listed part on demand with a
    #: larger `budget_s`.
    coacd_timeouts: list[dict] = field(default_factory=list)
    #: `coacd_retry`: every part where the coarse profile was tried, accepted or not,
    #: with the wafer counts on both sides. Rejections are recorded too, so "fired and
    #: did not help" stays separable from "never fired".
    coacd_retried: list[dict] = field(default_factory=list)
    #: The residual pass: wafers the re-decomposition could not clear and the extrusion
    #: did. `unfixable` is the count that survived both, i.e. a G7 failure the repair
    #: tried and failed to fix.
    residual_wafers: list[dict] = field(default_factory=list)
    #: Per-part volume terms (see `_volume_terms`). A diagnostic, not a repair.
    volume_terms: list[dict] = field(default_factory=list)
    #: Per joint, what the `frictionloss` rung sized and from which term. Recorded
    #: rather than inferred: `tau_g` is exactly 0 on a horizontal slide and on a truly
    #: vertical hinge (about a quarter of articulated objects), so which term supplied
    #: the scale is the thing a reader needs to see.
    joint_resistance: list[dict] = field(default_factory=list)
    #: per priced part, the volume branch the mass model took and why:
    #: `{label: {"name", "build": solid|shell, "from": vlm|default, "branch": hull|shell}}`.
    mass_build_parts: dict[str, dict] = field(default_factory=dict)
    #: per priced part, where its density came from (`_density_spec`): `source` (the
    #: dataset ships a density), `source_material` (no density, a declared material
    #: word), `vlm_material` (the prior's part material), `name_guess` (part name / role
    #: / category), `default` (none of those); `vlm_mass` when the prior's part mass then
    #: replaced the mass
    mass_source_parts: dict[str, dict] = field(default_factory=dict)
    #: Parts whose mass the prior's base build moved, with before/after/ratio.
    vlm_prior_parts: list[dict] = field(default_factory=list)
    #: prior masses declined because they exceed the part's physical ceiling
    vlm_prior_rejected: list[dict] = field(default_factory=list)
    #: parts dropped as degenerate (no collider could be built)
    degenerate_parts: list[dict] = field(default_factory=list)


class Converter(SourceMixin, MassMixin, FrameMixin, JointMixin, HullMixin, EmitMixin):
    def __init__(self, oid: str, out_root: Path, src_root: Path | None, *,
                 repairs: Repairs,
                 multi_joint: bool = False, target_index: int | None = None,
                 target_dof_index: int | None = None,
                 prim_colliders: bool = False,
                 frictionloss_k: float = 1.0,
                 prior: dict | None = None,
                 lid_mode: str | None = None,
                 lid_joints: list[str] | None = None,
                 release: str = "physxverse", prefix: str = "px"):
        self.oid = oid
        #: what the build did and found, written into `convert_info.json` by `_info`
        self.log = BuildLog()
        #: the release the asset is recorded as (`convert_info.source`) and its name prefix
        self.release, self.prefix = release, prefix
        #: How a lift-off lid is built (`refine.lids.mode`): `joint` (default, model.xml
        #: only) or `detached` (also model_detached.xml, the lid free on the base).
        #: Default from `[refine] lid_mode`. `lid_joints` names the lid joints; empty =
        #: detected on the finished model.
        from simsure.refine.lids import mode as _lid_mode
        self.lid_mode = _lid_mode.resolve(lid_mode)
        self.lid_joints = list(lid_joints or [])
        self.lid_rec: dict | None = None
        #: the range floor on the built model (`_raise_to_probe_floor`):
        #: {joint: {from, to, probe_floor_m}}
        self.range_floored_probe: dict | None = None
        #: set by `_impose_declared_total` on the finished model
        self.mass_scale_to_declared: float | None = None
        self.mass_before_declared_kg: float | None = None
        #: Emit every movable group as a real body instead of welding all but one into
        #: the carcass. Default off: the welded mode is the right control for isolating
        #: one leaf. Rates from this mode are per joint and the welded ones are per
        #: asset; different denominators, never one table.
        self.multi_joint = bool(multi_joint)
        self.extra_joints: list[dict] = []
        #: Drive articulation `i` instead of whatever `pick_target` would choose, with
        #: every other group welded exactly as usual. This is how a per-joint sweep is
        #: done, not `multi_joint=True`: freeing the other leaves can flip `settle` and
        #: `penetration` for reasons that have nothing to do with the joint under test.
        self.target_index = target_index
        #: Drive DOF `i` of the chosen articulation's chain instead of `pick_dof`'s
        #: choice. A compound articulation is emitted as one link per DOF with the
        #: undriven ones rigidly attached, so sweeping this index over `range(n_dof)`
        #: tests every axis of a 3-DOF bottle stopper separately.
        self.target_dof_index = target_dof_index
        self.n_articulations_total = 0
        self.n_dof_trials_total = 0
        #: `prim` arm (`PRIM_ARMS`): box colliders per connected component
        self.prim_colliders = bool(prim_colliders)
        self.prim_sweep: dict | None = None
        #: the VLM prior's overall height, cached. `None` is a real answer
        #: (no prior, or the block omitted), so the sentinel is not `None`.
        self._prior_height_cache = _UNSET
        #: The object's own collider-bbox diagonal, metres, computed once (see
        #: `object_diag_m`). `None` is "not computed yet", never "zero-sized".
        self._obj_diag: float | None = None
        #: `frictionloss_k` is a scale on both friction terms, not a replacement for
        #: either: the sweep knob, default 1.0 = the sizing in `FRICTIONLOSS_K_GRAVITY` /
        #: `FRICTIONLOSS_K_FLOOR`. It scales both so a sweep cannot silently
        #: re-proportion the two populations against each other.
        #: Inert unless `frictionloss` is on, so an arm that sets it without the rung
        #: changes nothing.
        self.frictionloss_k = float(frictionloss_k)
        #: The VLM prior: an external per-part mass/size answer, keyed by the finaljson
        #: `label`. Passed in directly, or read from `object_prior.json` beside the asset.
        self._prior_arg = prior
        self._prior_cache: dict | None = None
        self._build_cache: dict | None = None
        self._vlm_material_cache: dict | None = None
        self.repairs = repairs
        #: Without `coacd` the visual mesh is the collider (MuJoCo hulls it per part).
        self.visual_as_collider = not repairs.coacd
        #: Does this arm build CoACD colliders at all? `_refine_hulls` gates on this.
        self.uses_coacd_colliders = not self.visual_as_collider
        #: CoACD knobs (the reference profile, 0.05/24).
        self.coacd_threshold = COACD_THRESHOLD
        self.coacd_max_hulls = COACD_MAX_HULLS
        #: GSD (the CoACD-timeout fallback and the carcass re-hull) hull limit per part
        self.gsd_max_hulls = colliders.GSD_MAX_HULLS
        self._load_source(oid, src_root)
        # every dataset's joints must form a tree, so the guard sits after the
        # per-dataset load rather than inside PhysXVerse's
        check_tree(self.joints)
        #: Repeated human part names: a property of the asset, so it is measured once
        #: here rather than on the prior path, and is therefore comparable across arms
        #: (including the arms that read no prior at all). `_name_lookup` refreshes it.
        self._prior_name_collisions: dict[str, int] = {}
        #: Which answered names fanned out, filled by `_to_labels` when a prior is read.
        self._prior_name_fanout: dict[str, int] = {}
        self._name_labels()
        self.out = out_root / self.name
        self.notes: list[str] = []
        #: None = the `hollow` check not attempted (rigid asset, or `hollow` off)
        self.hollow_verified: bool | None = None
        #: `colliders.carve`'s record on a `hollow` arm (pairs cut, leaf cover, kept)
        self.leaf_carve: dict | None = None
        #: multi-joint: {joint: repair, leaf cover, reason} for every leaf
        self.leaf_carves: dict | None = None
        #: `colliders.clear_rest_overlap`'s record when the model is built with no-slip
        self.rest_overlap_cleared: dict | None = None
        #: the rest-pose step's record (`_apply_rest_pose`); None when the step is off
        self.rest_pose_report: dict | None = None
        self._leaf_joints: list[str] = []
        #: multi-joint: carve every leaf (the default) or only the target (a per-target
        #: variant, `multijoint.build`: N variants x N leaves made the carve quadratic)
        self.carve_all_leaves = True
        self._cache: dict[int, trimesh.Trimesh | None] = {}
        self._weld_groups()

    # ---- emit ----------------------------------------------------------
    def _open_out(self) -> Path:
        """Fresh output dir + meshes/, and the per-run emit state `_emit_group` fills."""
        if self.out.exists():
            shutil.rmtree(self.out)
        mesh_dir = self.out / "meshes"
        mesh_dir.mkdir(parents=True)
        self.assets: list[str] = []
        self.hull_count = 0
        self._textures: dict[str, str] = {}   # atlas content hash -> texture name
        self.group_mass: dict[str, float] = {}
        self.group_links: dict[str, int] = {}
        self.handle_geom_name: str | None = None
        return mesh_dir

    def run(self) -> dict:
        """Build the model: pick the target joint, emit the bodies, write and repair the
        joint, carve, finish the model, and record what was done."""
        R, s, up = self.compute_frame()
        self.R, self.s = R, s
        arts = self.articulations()
        if not self._articulated(arts):
            return self.run_rigid()
        target_art, target, k, post_origin = self._pick_target_dof(arts)

        mesh_dir = self._open_out()
        bodies = self._emit_bodies(arts, target_art, mesh_dir, R, s, post_origin)
        spec, jtype, axis_w, lo, hi = self._target_joint(target, R, s)
        model, leaf_body, verts_w = self._assemble(target_art, target, k, bodies, jtype,
                                                   axis_w, lo, hi, R, s)
        model, lo, hi = self._settle_joints(model, target_art, spec, jtype, lo, hi)
        model = self._carve(model)
        pen = self._sweep_and_verify(model, leaf_body, jtype)
        mo = self._finish_model(mesh_dir)
        info = self._info(arts, target_art, target, bodies, jtype, lo, hi, s, verts_w,
                          leaf_body, pen, mo)
        (self.out / "convert_info.json").write_text(json.dumps(info, indent=2))
        if self.repairs.joint_range and raise_slides_to_probe_floor(self.out, stage="built"):
            # the carve moved the leaf's AABBs after the in-build range-floor pass
            info = json.loads((self.out / "convert_info.json").read_text())
        if not self.multi_joint:
            # a multi-joint ship is finished by `multijoint.build`, which applies it
            info = self.apply_lid_mode(self.out) or info
        return info

    def _articulated(self, arts) -> bool:
        """False for a rigid prop; raises when declared joints reach no mesh."""
        if not arts and self.dropped_dofs:
            # Declared movable joints, none reachable: not a rigid prop. Building it
            # rigid would let a standard-layout URDF pass the gates with its joint
            # deleted. PhysXVerse objects never hit this; generator outputs can.
            raise DroppedArticulation(
                f"{len(self.dropped_dofs)} declared movable joint(s) "
                f"{self.dropped_dofs[:5]} reach no mesh-bearing link in PhysXVerse's "
                f"layout (parent -movable-> pivot -fixed-> mesh); refusing to build a "
                f"rigid prop. A standard URDF needs the generic front end.")
        if not arts:
            # Most PhysXVerse objects declare no movable group at all. They are not
            # broken articulated assets; they are rigid props, built by `run_rigid`.
            return False
        # Genuine nesting is a joint hanging off another articulation's moving leaf
        # (a handle on a door). Checking `parent in moving_children` would be wrong:
        # that is true of every intermediate link of a multi-DOF chain.
        leaf_groups = {self.owner[fk.child]
                       for a in arts if (fk := self._fixed_child(a.terminal.child))}
        for a in arts:
            if self.owner.get(a.head.parent) in leaf_groups:
                self.notes.append(
                    f"nested articulation at {a.head.name}; "
                    + ("nested in its parent leaf" if self.multi_joint
                       else "flattened onto the carcass"))
        return True

    def _pick_target_dof(self, arts):
        """The target articulation and its driven DOF, the chain records, the handle
        parts and the target's baked axis/pivot. Returns (target_art, target, k,
        post_origin)."""
        target_art = self.pick_target(arts) if self.target_index is None \
            else arts[min(self.target_index, len(arts) - 1)]
        #: which articulation this build drives (`multijoint.build` reuses the ship as
        #: that articulation's variant instead of converting the same thing twice)
        self.picked_articulation = arts.index(target_art)
        target = self.pick_dof(target_art, driven=True)
        self.n_articulations_total = len(arts)
        # Offsets accumulate down the chain, so the pivot sits at everything above the
        # simulated DOF and the mesh at everything below it. For a simple joint both
        # collapse to `target.origin` and `leaf_off`.
        k = target_art.chain.index(target)
        post_origin = sum((j.origin for j in target_art.chain[k + 1:]), np.zeros(3))
        # Each undriven DOF becomes its own explicit link, rigidly attached (a body with
        # no joint is a fixed joint in MJCF), addressable by `target_dof_index`, one
        # build per axis.
        self.chain_links = [
            {"name": j.name, "type": j.type, "index": i, "driven": j is target}
            for i, j in enumerate(target_art.chain)]
        if target_art.n_dof > 1:
            others = [j for j in target_art.chain if j is not target]
            self.notes.append(
                f"{target_art.n_dof}-DOF chain: driving {target.name} "
                f"({target.type}, axis {np.asarray(target.axis)}, DOF {k} of "
                f"{target_art.n_dof}); rigid this build: "
                f"{', '.join(f'{j.name} ({j.type})' for j in others)}")
        self.chain_dofs = target_art.n_dof
        self.chain_dof_index = k
        self.chain_dropped = [
            {"name": j.name, "type": j.type,
             "axis": (None if j.axis is None else [float(v) for v in j.axis]),
             "lower": j.lower, "upper": j.upper}
            for j in target_art.chain if j is not target]
        leaf_subtree = set(self._subtree_parts(target_art.terminal.child))
        self.handle_parts = {
            p for p in leaf_subtree
            if HANDLE_RE.search(self.part_meta.get(p, {}).get("name", ""))
        }
        self._out_sign = self._out_sign_of(target_art)
        return target_art, target, k, post_origin

    def _emit_bodies(self, arts, target_art, mesh_dir: Path, R, s, post_origin) -> "_Bodies":
        """Emit the carcass, the non-target leaves (welded, or moving in multi-joint mode)
        and the target leaf."""
        world_joint = next(j for j in self.joints if j.parent == "l_world")
        carcass_group = self.owner[world_joint.child]
        carcass_groups = [carcass_group]
        carcass_geoms = self._emit_group(carcass_group, mesh_dir, static=True,
                                         is_carcass=True)

        # Every non-target articulation is either welded into the carcass (the default:
        # one leaf tested, the rest a solid block) or emitted as a real moving body.
        # One action per articulation: a 3-DOF chain is one leaf, so iterating its DOFs
        # would weld the same group up to three times.
        extra_leaves: list[str] = []
        self.extra_joints: list[dict] = []
        #: multi-joint only: each emitted leaf's outermost body, its geom body, its own
        #: group and the group it hangs off -- what `_nest_leaves` needs
        placements: list[dict] = []
        #: every emitted joint in articulation order, whichever is the target: the
        #: `hollow` carve runs over them in this order, so the main build and each
        #: per-target variant cut the same hulls
        self._leaf_joints: list[str] = []
        for a in arts:
            if a is target_art:
                self._leaf_joints.append("j_target")
                continue
            fk = self._fixed_child(a.terminal.child)
            if fk is None:
                continue
            if self.multi_joint:
                block = self._extra_leaf(a, mesh_dir, R, s, len(self.extra_joints))
                if block is not None:
                    extra_leaves.append(block)
                    self._leaf_joints.append(self.extra_joints[-1]["joint"])
                    body = self.extra_joints[-1]["body"]
                    placements.append({"root": body, "m": f"{body}_m",
                                       "group": self.owner[fk.child],
                                       "parent_group": self.owner.get(a.head.parent)})
                    continue
                # no usable travel: it cannot be driven, so it is carcass either way
            carcass_groups.append(self.owner[fk.child])
            carcass_geoms += self._emit_group(carcass_groups[-1], mesh_dir,
                                             static=True, is_carcass=True)
            self.notes.append(f"welded non-target joint {a.terminal.name}")

        target_fixed = self._fixed_child(target_art.terminal.child)
        if target_fixed is None:
            raise RuntimeError(f"target pivot {target_art.terminal.child} has no mesh child")
        leaf_off = post_origin + target_fixed.origin
        leaf_group = self.owner[target_fixed.child]
        leaf_geoms = self._emit_group(leaf_group, mesh_dir, static=False)
        if not leaf_geoms:
            lost = [d for d in self.log.degenerate_parts
                    if str(d.get("repair", "")).endswith("dropped")
                    or "dropped" in str(d.get("repair", ""))]
            names = ", ".join(f"{d.get('name')!r} ({d.get('why')})" for d in lost[:4])
            raise LeafGeometryDropped(
                f"the moving leaf has no geometry after "
                f"{len(lost)} degenerate part(s) were dropped"
                + (f": {names}" if names else "")
                + " — MuJoCo refuses a moving body with no mass, and would refuse the "
                  "whole model")
        return _Bodies(carcass_groups, carcass_geoms, extra_leaves, placements, leaf_group,
                       leaf_geoms, leaf_off)

    def _target_joint(self, target, R, s):
        """The target joint's spec in the model frame. Returns (spec, jtype, axis_w, lo, hi)."""
        spec = self.joint_spec(target, R, s)
        jtype, axis_w = spec["type"], spec["axis_w"]
        lo, hi = spec["lo"], spec["hi"]
        self.range_implausible = spec["range_implausible"]
        self.range_role = spec.get("range_role")
        self.range_widened = spec.get("range_widened")
        # Which sign won: the axis is flipped when the leaf's declared travel is
        # negative, and the record must say which sign opens the leaf.
        self.axis_sign = float(spec.get("axis_sign", 1.0))
        # The annotation, kept whole. Everything downstream that wants to separate
        # "the source asset works" from "our repair made it work" reads these.
        self.declared = {k: spec.get(k) for k in
                         ("declared_lower", "declared_upper", "declared_direction",
                          "range_source", "range_is_ours", "opposite_travel",
                          "micro_actuator", "range_exempt", "range_floored",
                          "prior_unit_mismatch")}
        self.notes.extend(spec["notes"])
        if not spec["usable"]:
            raise RuntimeError(f"target joint has no usable travel (declared {lo}..{hi})")
        return spec, jtype, axis_w, lo, hi

    def _assemble(self, target_art, target, k, b: "_Bodies", jtype, axis_w, lo, hi, R, s):
        """The MJCF text: base, chain links, target leaf, other leaves. Returns (model,
        leaf_body, verts_w)."""
        carcass_geoms, extra_leaves, placements, leaf_group, leaf_geoms, leaf_off = (
            b.carcass_geoms, b.extra_leaves, b.placements, b.leaf_group, b.leaf_geoms,
            b.leaf_off)
        rng = f' range="{lo:.6g} {hi:.6g}" limited="true"'
        leaf_body = f"leaf_{target.child}"
        leaf_inert = self._floor_inertial(leaf_group, leaf_geoms)
        # welded here, but A8/G6 put the base on a freejoint
        base_inert = self._floor_inertial("__carcass__", carcass_geoms)

        verts_w = (R @ self._allv.T).T * s
        z_off = -float(verts_w[:, 2].min())

        # The DOFs above the driven one, each as its own rigidly-attached link. A body
        # with no <joint> is welded to its parent, so this is geometrically one offset
        # (their sum) while keeping the chain visible in the model.
        pre = target_art.chain[:k]
        chain_open = "".join(
            f'{"  " * (3 + i)}<body name="dof{i}_{_xml_name(j.name)}" '
            f'pos="{_fmt(R @ j.origin * s)}">\n'
            for i, j in enumerate(pre))
        chain_close = "".join(f'{"  " * (3 + i)}</body>\n' for i in reversed(range(len(pre))))
        ind = "  " * (3 + len(pre))

        model = (
            f'<mujoco model="{self.name}">\n'
            f'  <compiler angle="radian" meshdir="meshes" texturedir="meshes" autolimits="true"/>\n'
            f'  <option><flag filterparent="{FILTERPARENT}"/></option>\n'
            f"  <asset>\n" + "\n".join(self.assets) + "\n  </asset>\n"
            f"  <worldbody>\n"
            f'    <body name="base" pos="0 0 {z_off:.6g}">\n'
            f"{base_inert}"
            + "".join(f"      {g}\n" for g in carcass_geoms)
            + chain_open
            + f'{ind}<body name="{leaf_body}" pos="{_fmt(R @ target.origin * s)}">\n'
            f'{ind}  <joint name="j_target" type="{jtype}" pos="0 0 0" axis="{_fmt(axis_w)}"{rng}/>\n'
            f'{ind}  <body name="{leaf_body}_m" pos="{_fmt(R @ leaf_off * s)}">\n'
            f"{leaf_inert}"
            + "".join(f"{ind}    {g}\n" for g in leaf_geoms)
            + f"{ind}  </body>\n"
            + f"{ind}</body>\n"
            + chain_close
            + "".join(extra_leaves)
            + "    </body>\n  </worldbody>\n</mujoco>\n"
        )
        if placements:
            placements.append({
                "root": f"dof0_{_xml_name(pre[0].name)}" if pre else leaf_body,
                "m": f"{leaf_body}_m", "group": leaf_group,
                "parent_group": self.owner.get(target_art.head.parent), "target": True})
            model = self._nest_leaves(model, placements)
        return model, leaf_body, verts_w

    def _settle_joints(self, model: str, target_art, spec, jtype, lo, hi):
        """Opening direction, then the first write of model.xml, then the probe-floor
        raise. Returns (model, lo, hi)."""
        # `joint_direction`: the opening direction is picked here, and the gate never
        # flips. Before the penetration sweep, so the hollow check sees the final
        # direction.
        self.direction_pick = None
        if self.repairs.joint_direction:
            model, self.direction_pick = self._pick_directions(model)
            t = self.direction_pick.get("j_target") or {}
            if t.get("picked") == "reverse":
                lo, hi = 0.0, float(t["reverse_travel"])
                self.axis_sign = -self.axis_sign
                self.declared["opposite_travel"] = float(spec["hi"])
            for e in self.extra_joints:
                p = self.direction_pick.get(e["joint"]) or {}
                if p.get("picked") == "reverse":
                    e["opposite_travel"] = float(e["range"][1])
                    e["range"] = [0.0, float(p["reverse_travel"])]
        # How badly does the leaf interpenetrate the carcass across its travel? The
        # honest measure of collider quality; measuring never alters the model, so it
        # runs on every arm.
        (self.out / "model.xml").write_text(model)
        # Range floor on the built model: the floor in `joint_spec` is estimated from the
        # source meshes; the probe scores with `probe_scenes.degenerate_floor` on the compiled model
        # (geom AABBs), which can read larger. Before the carve, so the sweep clears the
        # final travel.
        if self.repairs.joint_range:
            model, hi = self._raise_to_probe_floor(
                model, jtype, lo, hi,
                target_spinner=bool(self.leaf_share(target_art).get("leaf_spinner")))
        return model, lo, hi

    def _collision_hulls(self) -> int:
        """Collider meshes (group 3) in the written model. Counted from the file, not
        during emit: the carve and the hull merge re-split colliders after emit."""
        import mujoco
        m = mujoco.MjModel.from_xml_path(str(self.out / "model.xml"))
        return int(sum(1 for g in range(m.ngeom) if m.geom_group[g] == 3))

    def _carve(self, model: str) -> str:
        """`hollow`: carve the leaves' colliders clear of the carcass over their travel."""
        # `hollow`: clear the leaf's colliders of the carcass over the whole travel, so
        # contact can stay live. Leaf only, kept only if the leaf keeps
        # `colliders.MIN_LEAF_COVER` of its visual surface; the record says which pairs
        # were cut and why a carve was refused. The closed pose is the asset's own and
        # never moves.
        # Multi-joint: every leaf, each with its own sweep and rules
        # (`colliders.carve_leaves`); carving only the target would leave the others
        # stuck.
        self.leaf_carves = None
        if self.repairs.hollow:
            order = self._leaf_joints if self.multi_joint and self.carve_all_leaves \
                else ["j_target"]
            try:
                # `prim`: keep the panel boxes; the carcass GSD re-hull would replace them
                # with the dense hulls the arm exists to avoid
                recs = colliders.carve_leaves(
                    self.out, order, carcass=False if self.prim_colliders else None,
                    gsd_max_hulls=self.gsd_max_hulls)
            except Exception as e:                                    # noqa: BLE001
                recs = {j: {"kept": False, "reason": f"{type(e).__name__}: {e}",
                            "repair_kind": "refused"} for j in order}
            self.leaf_carve = recs["j_target"]
            if self.prim_colliders:
                # boxes yield to every leaf's sweep: no moving part inside the fixed body
                try:
                    self.prim_sweep = colliders.prim_sweep_clear(self.out, order)
                except Exception as e:                                # noqa: BLE001
                    self.prim_sweep = {"error": f"{type(e).__name__}: {e}"}
            if len(order) > 1:
                self.leaf_carves = {j: {"repair": r.get("repair_kind"),
                                        "leaf_cover": r.get("leaf_cover"),
                                        "reason": r.get("reason") or (
                                            r.get("carcass_yield") or {}).get("reason")}
                                    for j, r in recs.items()}
            model = (self.out / "model.xml").read_text()
        return model

    def _sweep_and_verify(self, model: str, leaf_body: str, jtype: str) -> dict:
        """Sweep the leaf's penetration (on the model as written so far); with `hollow`,
        verify the cavity. Contact stays live either way. Writes ``model``; returns the
        sweep."""
        pen = self._sweep_penetration(self.out / "model.xml", leaf_body, jtype)
        # With `hollow` on, the penetration measured after the carve decides whether the
        # asset counts as hollow-repaired.
        self.hollow_verified = None
        if self.repairs.hollow:
            # `_sweep_penetration` returns {"ok": False, "reason": ...} when the compile
            # failed, and the depth key is then absent. Reading it as 0.0 would score a
            # measurement that never happened as a verified-open cavity.
            ok = bool((pen or {}).get("ok"))
            if not ok:
                self.notes.append(
                    "hollow carcass: penetration unmeasurable "
                    f"({(pen or {}).get('reason', 'no sweep')}); contact left live")
                self.hollow_verified = False
            else:
                worst_mm = float(pen.get("max_penetration_mm") or 0.0)
                tol = HOLLOW_PEN_MM
                self.hollow_verified = bool(worst_mm <= tol)
                verdict = ("cavity open, contact left live" if self.hollow_verified
                           else "still solid-filled, contact left live")
                self.notes.append(
                    f"hollow carcass: closed-pose penetration {worst_mm:.1f} mm "
                    f"({verdict})")
        (self.out / "model.xml").write_text(model)
        return pen

    def _finish_model(self, mesh_dir: Path):
        """Sidecars, provenance, declared total, rest pose, joint resistance.
        Returns the compiled model the mass is read from."""
        self._drop_trimesh_sidecars(mesh_dir)
        # provenance for the manifest's asset hashing
        self._copy_record()
        self._impose_declared_total()

        # A converter that reports OK on a model MuJoCo cannot load is worse than one
        # that fails: the breakage then surfaces downstream as a mystery render/run
        # error. Compile before claiming success.
        import mujoco

        # Kept, not discarded, because `total_mass_kg` needs it. The rewrites below do
        # not touch mass (a rotation and a joint's frictionloss change neither a geom's
        # volume nor a body's inertial), so this compile is the right place to read it.
        mo = mujoco.MjModel.from_xml_path(str(self.out / "model.xml"))
        self._apply_rest_pose()

        # `frictionloss` last of all, after the rest pose. The friction is sized from
        # `qfrc_bias` at rest, which is gravity resolved onto the DOF, so it depends on
        # the pose the rest-pose step just set. Gated, so an arm without the rung pays
        # nothing.
        if self.repairs.frictionloss:
            xml = self.out / "model.xml"
            # The no-slip pass this rung writes makes a rest leaf-carcass overlap a lock;
            # cleared first, so the friction is sized on the final geometry.
            self.rest_overlap_cleared = clear_rest_overlap(self.out, self.repairs)
            xml.write_text(self._joint_resistance(xml.read_text()))
            mujoco.MjModel.from_xml_path(str(xml))     # the rewrite must still compile
        return mo

    def _apply_rest_pose(self) -> None:
        """`rest_pose`: a standing asset that does not settle as authored is turned onto
        the first nearby support face that rests (`restpose.standing_rest_pose`), on the
        finished model. The record goes to `convert_info.rest_pose`; None = step off."""
        self.rest_pose_report = None
        if not self.repairs.rest_pose:
            return
        from simsure.sim import restpose
        r = restpose.standing_rest_pose(self.out, self._prior_fields())
        self.rest_pose_report = r
        if r.get("applied"):
            self.notes.append(f"rest pose: turned {r['rotation_deg']} deg, tilt "
                              f"{r['tilt_before_deg']} -> {r['tilt_after_deg']} deg")
        elif r.get("error"):
            self.notes.append(f"rest pose not applied: {r['error']}")

    def _info(self, arts, target_art, target, b: "_Bodies", jtype, lo, hi, s, verts_w,
              leaf_body, pen, mo) -> dict:
        """`convert_info.json`: what this build did and why."""
        leaf_group = b.leaf_group
        # TODO(hack): `mode`, `coacd_volume_parts`, `shipped_collider_*`,
        # `leaf_carcass_contact` and `joint_tune` are written as constants (their research
        # arms are gone) — kept so records stay byte-identical with the equivalence
        # reference outputs — drop the keys — at the next record-schema bump.
        info = {
            "name": self.name,
            "source": self.release,
            "mode": "convert",
            "object_id": self.oid,
            "object_name": self.meta["object_name"],
            "category": self.meta.get("category"),
            "declared_dimension_cm": self.meta.get("dimension"),
            "axes": self._axes,
            "scale_m_per_unit": s,
            "scale_rule": self._axes.get("scale_rule"),   # height | longest | None
            "height_m": float(np.ptp(verts_w[:, 2])),
            # The declared longest side, in metres. Used to judge whether a small
            # declared travel is small for this object; transposition-proof because a
            # maximum does not care which axis is which.
            "object_extent_m": self._object_extent_m(),
            # Whether the relaxed degeneracy floor is armed on this asset. `extent_m`
            # above is a declared fact and stays on every record, but using it to move
            # the floor the probe scores with belongs to `degenerate_range`, so the
            # probe must not relax the floor on a vanilla arm.
            "degenerate_floor_relaxed": bool(self.repairs.joint_range),
            "target_joint": "j_target",
            "target_joint_type": jtype,
            "target_joint_range": [float(lo), float(hi)],
            "range_floored_probe": self.range_floored_probe,
            "target_joint_source": "urdf_limit" if target.lower is not None else "group_info(continuous)",
            "range_implausible": bool(self.range_implausible),
            # Which range the joint ended up with, and who decided it. A repaired range
            # that reads as a declared one would credit the dataset for our guess.
            # `spinner_unbounded` also tells the scorer not to ask "how far did it
            # open": a wheel has no open state.
            "range_role": self.range_role,
            "range_widened": self.range_widened,
            "axis_sign": getattr(self, "axis_sign", None),
            # `joint_direction`: per joint, the inward reading (`s1_inward`) both ways and which won
            # (None = rung off). `axis_sign` and the range above already include it.
            "joint_direction_pick": self.direction_pick,
            # Whose annotation the verdict rests on. `declared_direction` is read from
            # the shipped URDF limits alone; `range_is_ours` is true wherever we
            # supplied or widened the range, which includes the +/-180 fallback that
            # applies on every arm including vanilla. `opposite_travel` is what the
            # annotation permits the other way, and is what stops the direction flip
            # driving a leaf where the asset says it cannot go.
            **{f"target_joint_{k}": v
               for k, v in (getattr(self, "declared", None) or {}).items()},
            # A verdict on a 3-DOF articulation that only ever drove one axis has to
            # say so, or "does not open" reads as a property of the asset.
            "target_chain_dofs": int(self.chain_dofs),
            "target_chain_dropped": self.chain_dropped,
            # Declared movable joints this build could not reach, so did not emit. The
            # object still built because another joint was reachable; a verdict on it
            # says nothing about these.
            "dropped_dofs": list(getattr(self, "dropped_dofs", []) or []),
            # Which axis of the chain this build drove, and the whole chain as emitted.
            # Without the index, two builds of the same 3-DOF articulation are
            # indistinguishable in the records and their verdicts cannot be told apart.
            "target_chain_dof_index": int(self.chain_dof_index),
            "target_chain_links": self.chain_links,
            # The source's affordance prior for the group under test (1 = most likely
            # touched).
            # Recorded, never a gate: it orders results and breaks selection ties.
            "target_priority_rank": self.group_rank(
                self._subtree_parts(target_art.terminal.child)),
            "n_articulations": len(arts),
            # The per-joint denominator: every separately drivable DOF, counting the
            # extra axes of compound chains. Always >= n_articulations.
            "n_dof_trials": len(self.dof_trials(arts)),
            # Per joint, and only populated in multi-joint mode. Kept separate from
            # `target_joint` so a per-joint rate can never be pooled with a per-asset
            # one by accident (different denominators).
            "multi_joint": self.multi_joint,
            "extra_joints": self.extra_joints,
            # "it articulates" is not one claim: a fridge door and a tiny pull ring
            # both land here. Reported, not gated.
            **self.leaf_share(target_art),
            "leaf_mass_frac": (
                round(self.group_mass[leaf_group] / tot_mass, 5)
                if (tot_mass := sum(v for v in self.group_mass.values() if v > 0)) > 0
                and leaf_group in self.group_mass else None),
            "target_body": leaf_body,
            "handle_geom": self.handle_geom_name,
            "handle_body": f"{leaf_body}_m",
            "handle_source": (
                "physxverse_part" if self.handle_parts and self.handle_geom_name
                else "none_convex_hull_absorbed" if self.visual_as_collider
                else "none"
            ),
            "handle_part_names": [self.part_meta[p]["name"] for p in sorted(self.handle_parts)],
            # without `coacd` these are the per-part convex hulls MuJoCo implicitly
            # collides with (emitted for viz only); with it, the CoACD hulls that carry
            # contact
            "collider_kind": ("prim_boxes" if self.prim_colliders
                              else "implicit_convex_hull_per_part" if self.visual_as_collider
                              else "coacd"),
            "collision_hulls": self._collision_hulls(),
            **({"prim_parts": self.log.prim_parts, "prim_sweep": self.prim_sweep}
               if self.prim_colliders else {}),
            # Which parts needed a second CoACD pass and what it bought. Empty is
            # the expected case; a corpus-wide count is the evidence for whether
            # the refinement earns its time.
            "adaptive_refined": self.log.adaptive_refined,
            # Hollow parts whose colliders filled the interior. Countable defect,
            # not a repair: no CoACD setting recovers it (CAVITY_UNRECOVERABLE).
            "cavity_filled": self.log.cavity_filled,
            # Parts that blew the CoACD budget (or crashed it) and fell back to GSD.
            "coacd_timeouts": self.log.coacd_timeouts,
            # `hollow`: the leaf carve -- pairs cut, leaf cover, kept or why not.
            "leaf_carve": self.leaf_carve,
            # multi-joint: per joint, which repair applied (carve | yield | none | refused)
            "leaf_carves": self.leaf_carves,
            # no-slip models: rest leaf-carcass overlaps found (pairs, mm) and how each
            # joint's was cleared (leaf_carve | carcass_carve | contact_bits | none)
            "rest_overlap_cleared": self.rest_overlap_cleared,
            # every part where the coarse retry was tried, with the wafer counts
            # either side and why it was kept or dropped. An empty list means the rung
            # was off OR no part produced a wafer; `accepted` separates a firing that
            # helped from one that did not.
            "coacd_retried": self.log.coacd_retried,
            # the residual pass: wafers the retry left and the extrusion took, plus
            # the ones neither could fix.
            "residual_wafers": self.log.residual_wafers,
            "coacd_volume_parts": [],
            # solid (volume) or shell (area x gauge) per priced part, and whether
            # the profiler said so (`vlm`) or no answer left the shell model (`default`)
            "mass_build_parts": self.log.mass_build_parts,
            # where each part's density came from (`_density_spec`)
            "mass_source_parts": self.log.mass_source_parts,
            # which parts the prior's base build moved, and by how much; empty means no
            # prior named a part of this object
            "vlm_prior_parts": self.log.vlm_prior_parts,
            "vlm_prior_rejected": self.log.vlm_prior_rejected,
            # prior addressing: part names the annotation repeats, with how many parts
            # each covers. The prior answers by name, so an answer naming one of these is
            # ambiguous. A defect count of the input, not a repair.
            "prior_name_collisions": getattr(self, "_prior_name_collisions", {}),
            # ...and which of those the prior actually answered, so the repair is
            # countable and not just the defect. `{name: n_parts}` for every answered
            # name that fanned out to more than one part.
            "prior_name_fanout": getattr(self, "_prior_name_fanout", {}),
            "shipped_collider_parts": [],
            "shipped_collider_missing": [],
            "shipped_collider_full_coverage": None,
            # VLM size prior: whether it set the metric scale, and by how much it
            # disagreed with the declared height when there was one.
            "vlm_size": self.log.vlm_size,
            # `frictionloss`: per joint, what the resistance was sized from. `sized_by`
            # is the field that matters: `floor` says gravity gave no scale at all,
            # which is about a quarter of articulated objects.
            "joint_resistance": self.log.joint_resistance,
            # MuJoCo's no-slip pass on this frictionloss arm (`mjcf_edit.joint_noslip`)
            "joint_noslip": bool(self.repairs.frictionloss and joint_noslip()),
            # Per-part volume terms, side by side. Diagnostic only: nothing reads it to
            # decide anything; it shows which volume term a mass error comes from.
            "volume_terms": self.log.volume_terms,
            "masses_kg": {k: round(v, 3) for k, v in self.group_mass.items()} or {"__as_shipped__": 1.0},
            # The same quantity as the rigid path's, from the same expression.
            # Not `sum(group_mass)`: that is the mass we assigned, while this is the
            # mass MuJoCo ended up with.
            "total_mass_kg": round(float(mo.body_subtreemass[0]), 4),
            # The source's own object mass, where it ships one, beside the one
            # this build computed. None on PhysXVerse (mass=1.0 placeholders);
            # a real figure on UniPhys. Where present it sets the total; see
            # `Converter.declared_mass`.
            "declared_mass_kg": (self.declared_mass() or {}).get("declared_kg"),
            # ...and what the reader declined to build. See `source_adapt`.
            "source_adapt": self.source_adapt(),
            # k applied to every mass so the total equals the declared kg, and
            # the total before it (our model's own); None where nothing is declared
            "mass_scale_to_declared": _round_or_none(self.mass_scale_to_declared, 6),
            "mass_before_declared_kg": _round_or_none(self.mass_before_declared_kg, 6),
            "source_origin": self.source_origin(),
            "self_penetration": pen,
            "degenerate_parts": self.log.degenerate_parts,
            # attribution: which repairs ran, and whether the one that can fail on a
            # given asset actually took
            **self.repairs.as_record(),
            # the rest-pose step's record (`restpose.find_rest_pose`); None = step off
            "rest_pose": self.rest_pose_report,
            "hollow_verified": self.hollow_verified,
            "leaf_carcass_contact": "live_as_shipped",
            "joint_tune": False,
            "notes": self.notes,
        }
        # The VLM prior's fields, under the keys `core.profiles` reads. Without this
        # merge the 2x3 profile product collapses to its two `standing` cells and
        # `mounted`/`unposed` are unreachable. The field writer imports the key names
        # from the consumer rather than spelling them.
        # Read from the prior dir (beside the raw asset, or the overlay), not from
        # `self.out`: the output directory is one this converter just created and never
        # holds a prior, and reading it would silently give `unknown` grounding.
        info.update(self._prior_fields())
        return info

    def apply_lid_mode(self, model_dir: Path) -> dict | None:
        """`lid_mode` on a finished model dir (`refine.lids.mode.apply`): the
        lid joints (``lid_joints``, else detected), ``model_detached.xml`` when
        ``detached``, the interaction entries. ``joint`` with no named lid joints does
        nothing. Returns the updated convert_info, or None. A failure leaves model.xml as
        built (the writer never touches it) and is noted."""
        from simsure.refine.lids import mode as LM
        if self.lid_mode == "joint" and not self.lid_joints:
            return None
        try:
            joints = self.lid_joints
            if not joints:
                names = {str(k): (v or {}).get("name") for k, v in (self.part_meta or {}).items()}
                otext = " ".join(str(self.meta.get(k) or "") for k in ("object_name", "category"))
                joints = LM.detect(model_dir, names, otext)
            self.lid_rec = LM.apply(model_dir, self.lid_mode, joints)
        except Exception as e:                                        # noqa: BLE001
            self.lid_rec = {"lid_mode": self.lid_mode,
                            "error": f"{type(e).__name__}: {str(e)[:300]}"}
            self.notes.append(f"lid_mode {self.lid_mode} not applied: {e}")
            return None
        return json.loads((Path(model_dir) / "convert_info.json").read_text())

    # ---- rigid props (no movable joint) --------------------------------
    def run_rigid(self) -> dict:
        """Emit a jointless object as one body carrying every part's geoms, on a
        freejoint.

        Not a weld. `Rigid-Prop` gates G1 settle, G6 stability margin and G8 rest set,
        and every one of them is vacuous on a body pinned to the world: a welded mug
        cannot topple, so welding it would score the harness rather than the asset. The
        freejoint is also what `floor_scene.build_floor_scene` expects, so the rigid
        path and A8 stand the object on the same ground.

        `convert_info.json` carries no `target_joint` on purpose, which is exactly
        what `profiles.select_profile` keys on to return `Rigid-Prop`.
        """
        R, s = self.R, self.s
        # no target joint => no leaf, so none of the handle machinery applies. A rigid
        # prop has nothing to open and nothing to grasp by.
        self.handle_parts: set[int] = set()
        self._out_sign = -1.0

        mesh_dir = self._open_out()
        geoms: list[str] = []
        for grp in self.groups:
            geoms += self._emit_group(grp, mesh_dir, static=True, record_mass=True)
        if not geoms:
            raise RuntimeError("rigid object has no loadable part mesh")

        verts_w = (R @ self._allv.T).T * s
        z_off = -float(verts_w[:, 2].min())

        n_links = sum(1 for l in self.links.values() if l.mesh_part is not None
                      and self.mesh(l.mesh_part) is not None)

        model = (
            f'<mujoco model="{self.name}">\n'
            f'  <compiler angle="radian" meshdir="meshes" texturedir="meshes" autolimits="true"/>\n'
            f'  <option><flag filterparent="{FILTERPARENT}"/></option>\n'
            f"  <asset>\n" + "\n".join(self.assets) + "\n  </asset>\n"
            f"  <worldbody>\n"
            f'    <body name="base" pos="0 0 {z_off:.6g}">\n'
            f'      <freejoint name="root"/>\n'
            + "".join(f"      {g}\n" for g in geoms)
            + "    </body>\n  </worldbody>\n</mujoco>\n"
        )
        (self.out / "model.xml").write_text(model)
        self._drop_trimesh_sidecars(mesh_dir)
        self._copy_record()
        self._impose_declared_total()

        import mujoco
        mo = mujoco.MjModel.from_xml_path(str(self.out / "model.xml"))
        # a rigid prop has no joint friction to size, so the rest pose can come last
        self._apply_rest_pose()
        # TODO(hack): `mode`, `coacd_volume_parts`, `shipped_collider_*` and `joint_tune`
        # are written as constants (their research arms are gone) — kept so records stay
        # byte-identical with the equivalence reference outputs — drop the keys — at the
        # next record-schema bump.
        info = {
            "name": self.name,
            "source": self.release,
            "mode": "convert",
            "object_id": self.oid,
            "object_name": self.meta["object_name"],
            "category": self.meta.get("category"),
            "declared_dimension_cm": self.meta.get("dimension"),
            "axes": self._axes,
            "scale_m_per_unit": s,
            "scale_rule": self._axes.get("scale_rule"),   # height | longest | None
            "height_m": float(np.ptp(verts_w[:, 2])),
            # no target_joint: that omission is what routes this to Rigid-Prop
            "kinematics": "rigid",
            "grounding": "freejoint",
            "n_parts": n_links,
            "collider_kind": ("prim_boxes" if self.prim_colliders
                              else "implicit_convex_hull_per_part" if self.visual_as_collider
                              else "coacd"),
            "collision_hulls": self._collision_hulls(),
            **({"prim_parts": self.log.prim_parts, "prim_sweep": self.prim_sweep}
               if self.prim_colliders else {}),
            # Which parts needed a second CoACD pass and what it bought. Empty is
            # the expected case; a corpus-wide count is the evidence for whether
            # the refinement earns its time.
            "adaptive_refined": self.log.adaptive_refined,
            # Hollow parts whose colliders filled the interior. Countable defect,
            # not a repair: no CoACD setting recovers it (CAVITY_UNRECOVERABLE).
            "cavity_filled": self.log.cavity_filled,
            # Parts that blew the CoACD budget (or crashed it) and fell back to GSD.
            "coacd_timeouts": self.log.coacd_timeouts,
            # `hollow`: the leaf carve -- pairs cut, leaf cover, kept or why not.
            "leaf_carve": self.leaf_carve,
            # multi-joint: per joint, which repair applied (carve | yield | none | refused)
            "leaf_carves": self.leaf_carves,
            # no-slip models: rest leaf-carcass overlaps found (pairs, mm) and how each
            # joint's was cleared (leaf_carve | carcass_carve | contact_bits | none)
            "rest_overlap_cleared": self.rest_overlap_cleared,
            # every part where the coarse retry was tried, with the wafer counts
            # either side and why it was kept or dropped. An empty list means the rung
            # was off OR no part produced a wafer; `accepted` separates a firing that
            # helped from one that did not.
            "coacd_retried": self.log.coacd_retried,
            # the residual pass: wafers the retry left and the extrusion took, plus
            # the ones neither could fix.
            "residual_wafers": self.log.residual_wafers,
            "coacd_volume_parts": [],
            # solid (volume) or shell (area x gauge) per priced part, and whether
            # the profiler said so (`vlm`) or no answer left the shell model (`default`)
            "mass_build_parts": self.log.mass_build_parts,
            # where each part's density came from (`_density_spec`)
            "mass_source_parts": self.log.mass_source_parts,
            # Per-part volume terms, side by side. Diagnostic only: nothing reads it to
            # decide anything; it shows which volume term a mass error comes from.
            "volume_terms": self.log.volume_terms,
            "vlm_prior_parts": self.log.vlm_prior_parts,
            "vlm_prior_rejected": self.log.vlm_prior_rejected,
            # prior addressing: part names the annotation repeats, with how many parts
            # each covers. The prior answers by name, so an answer naming one of these is
            # ambiguous. A defect count of the input, not a repair.
            "prior_name_collisions": getattr(self, "_prior_name_collisions", {}),
            # ...and which of those the prior actually answered, so the repair is
            # countable and not just the defect. `{name: n_parts}` for every answered
            # name that fanned out to more than one part.
            "prior_name_fanout": getattr(self, "_prior_name_fanout", {}),
            "shipped_collider_parts": [],
            "shipped_collider_missing": [],
            "shipped_collider_full_coverage": None,
            # VLM size prior: whether it set the metric scale, and by how much it
            # disagreed with the declared height when there was one.
            "vlm_size": self.log.vlm_size,
            # a rigid prop has no DOF, so `frictionloss` has nothing to size: an empty list
            # here is the correct reading, not a missing measurement.
            "joint_resistance": self.log.joint_resistance,
            "masses_kg": {k: round(v, 3) for k, v in self.group_mass.items()},
            "total_mass_kg": round(float(mo.body_subtreemass[0]), 4),
            # The source's own object mass, where it ships one, beside the one
            # this build computed. None on PhysXVerse (mass=1.0 placeholders);
            # a real figure on UniPhys. Where present it sets the total; see
            # `Converter.declared_mass`.
            "declared_mass_kg": (self.declared_mass() or {}).get("declared_kg"),
            # ...and what the reader declined to build. See `source_adapt`.
            "source_adapt": self.source_adapt(),
            # k applied to every mass so the total equals the declared kg, and
            # the total before it (our model's own); None where nothing is declared
            "mass_scale_to_declared": _round_or_none(self.mass_scale_to_declared, 6),
            "mass_before_declared_kg": _round_or_none(self.mass_before_declared_kg, 6),
            "source_origin": self.source_origin(),
            "self_penetration": self._rest_penetration(mo),
            "degenerate_parts": self.log.degenerate_parts,
            # a rigid prop has no leaf, so the leaf repairs never apply, but the collider
            # repairs do
            **self.repairs.as_record(),
            "rest_pose": self.rest_pose_report,
            "hollow_verified": None,
            "leaf_carcass_contact": None,
            "joint_tune": False,
            "notes": self.notes,
        }
        # The VLM prior's fields, under the keys `core.profiles` reads. Without this
        # merge the 2x3 profile product collapses to its two `standing` cells and
        # `mounted`/`unposed` are unreachable. The field writer imports the key names
        # from the consumer rather than spelling them.
        # Read from the prior dir (beside the raw asset, or the overlay), not from
        # `self.out`: the output directory is one this converter just created and never
        # holds a prior, and reading it would silently give `unknown` grounding.
        info.update(self._prior_fields())
        (self.out / "convert_info.json").write_text(json.dumps(info, indent=2))
        return info

    _rest_penetration = staticmethod(rest_penetration)

    def _sweep_penetration(self, xml: Path, leaf_body: str, jtype: str) -> dict:
        return sweep_penetration(xml, leaf_body, jtype, self.notes)
