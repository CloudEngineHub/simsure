"""`JointMixin`: articulations, target pick, joint spec, directions, joint resistance."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from simsure.sim import probe_scenes as PS
from simsure.refine.convert.roles import (
    CLOSURE_RE, DEGENERATE_FLOOR_MARGIN, FREE_SPIN_RE, HANDLE_RE, HANDLE_SIZE_RATIO,
    PLAUSIBLE_MICRO_HINGE_RAD, PRIOR_TRAVEL_TOLERANCE, SPINNER_RE, _declared_direction,
    _positive_number, role_from_names,
)
from simsure.refine.convert.mjcf_edit import (
    FRICTIONLOSS_K_GRAVITY, _fmt, _reverse_joint, _set_joint_attrs, _set_joint_range,
    frictionloss_floor, noslip_option,
)
from simsure.refine.convert.urdf import Articulation, Joint, MOVABLE_TYPES
from simsure.refine.convert.hulls import _degenerate


#: Worst `priority_rank` we will assume when a part declares none. The source's scale is
#: 1 = most likely to be touched, so an unknown part must not be allowed to win a
#: tie-break by accident.
RANK_UNKNOWN = 99


class JointMixin:
    """JointMixin methods of `Converter` (see `build.Converter`)."""

    def group_range(self, j: Joint) -> tuple[float, float] | None:
        """Joint travel from ``group_info``, which the URDF drops for continuous joints.

        A movable group is ``[[labels], "parent", [ax,ay,az, ox,oy,oz, lo, hi], TYPE]``
        (discriminate by element type -- the value is itself a list, so a len()/isinstance
        check on the outer list misreads every movable group as a plain part list).
        Revolute lo/hi are in units of PI; prismatic are in normalized mesh units.
        Matched back to the URDF joint by axis + origin.
        """
        gi = self.meta.get("group_info") or {}
        for v in gi.values():
            if not (isinstance(v, list) and len(v) == 4 and isinstance(v[0], list) and isinstance(v[3], str)):
                continue
            spec = v[2]
            if not (isinstance(spec, list) and len(spec) == 8):
                continue
            ax, og, lo, hi = np.array(spec[:3]), np.array(spec[3:6]), spec[6], spec[7]
            if j.axis is None or np.linalg.norm(ax) < 1e-9:
                continue
            same_axis = np.linalg.norm(ax / np.linalg.norm(ax) - j.axis / np.linalg.norm(j.axis)) < 1e-3
            if same_axis and np.linalg.norm(og - j.origin) < 1e-3:
                if j.type == "prismatic":
                    return float(lo), float(hi)
                return float(lo) * np.pi, float(hi) * np.pi
        return None

    # ---- target joint --------------------------------------------------
    def _subtree_parts(self, link: str) -> list[int]:
        kids: dict[str, list[str]] = {}
        for j in self.joints:
            kids.setdefault(j.parent, []).append(j.child)
        out, stack = [], [link]
        while stack:
            c = stack.pop()
            if c in self.links and self.links[c].mesh_part is not None:
                out.append(self.links[c].mesh_part)
            stack.extend(kids.get(c, []))
        return out

    def _leaf_extent_along_m(self, dof: Joint, s: float) -> float:
        """Extent in metres of the joint's moving subtree along its axis, from the source
        meshes: the leaf length `PS.degenerate_floor` scales a slide's floor by (the
        probe reads it from the built geoms). 0.0 when the subtree has no mesh."""
        # `joint_spec` is reached on partially built converters (as `_object_extent_m`
        # notes); with no mesh cache there is no leaf to measure and the floor is the
        # 2 mm absolute one
        if not hasattr(self, "_cache"):
            return 0.0
        a = np.asarray(dof.axis if dof.axis is not None else [0.0, 0.0, 1.0], float)
        a = a / (np.linalg.norm(a) or 1.0)
        vs = [np.asarray(m.vertices) for p in self._subtree_parts(dof.child)
              if (m := self.mesh(p)) is not None and len(m.vertices)]
        if not vs:
            return 0.0
        return float(np.ptp(np.vstack(vs) @ a)) * float(s)

    def _fixed_child(self, link: str) -> Joint | None:
        """The fixed joint hanging off a pivot link: the one that carries its mesh."""
        for k in self.joints:
            if k.type == "fixed" and k.parent == link:
                return k
        return None

    def articulations(self) -> list[Articulation]:
        """Movable joints grouped into articulations, collapsing multi-DOF chains.

        Walks each chain down to the link that actually carries a mesh, so what comes
        back is one entry per *thing that moves* rather than one per DOF.
        """
        mov = [j for j in self.joints if j.type in MOVABLE_TYPES]
        # Reset per call: this is recomputed from several places, and a list that
        # accumulated across calls would report each dropped DOF more than once.
        self.dropped_dofs: list[str] = []
        if not mov:
            return []
        kids: dict[str, list[Joint]] = {}
        for j in mov:
            kids.setdefault(j.parent, []).append(j)
        mov_children = {j.child for j in mov}
        out: list[Articulation] = []

        def walk(j: Joint, prefix: list[Joint], seen: frozenset) -> None:
            chain = prefix + [j]
            if self._fixed_child(j.child) is not None:
                out.append(Articulation(chain))       # this link carries the mesh
                return
            nxt = [k for k in kids.get(j.child, []) if k.child not in seen]
            if not nxt:
                # a DOF that reaches no geometry at all: nothing to drive. Say so and
                # carry on with the rest of the asset.
                self.notes.append(
                    f"movable joint {j.name} reaches no mesh-bearing link; dropped")
                self.dropped_dofs.append(j.name)
                return
            for k in nxt:
                walk(k, chain, seen | {j.child})

        for j in mov:
            if j.parent not in mov_children:          # a chain head
                walk(j, [], frozenset({j.parent}))
        return out

    def _joint_parts(self, dof: Joint) -> list:
        """The parts this joint moves: its subtree, through any fixed child."""
        fk = self._fixed_child(dof.child)
        return self._subtree_parts(fk.child if fk is not None else dof.child)

    def travel_prior_for(self, dof: Joint) -> dict:
        """What the VLM said about this joint's travel, or `{}`.

        The prior answers per part; a joint moves a subtree of parts, so the entry is
        the one whose name matches a part in that subtree. Matching by name makes a
        hallucinated key harmless: it matches nothing and the caller falls back to the
        geometric heuristics.

        Ambiguity is resolved toward the part the joint is really about: among the
        matches, a `closure` beats a `micro`, for the same reason `_joint_role` tests
        `CLOSURE_RE` first. A "Door Latch" on a door is a door question.

        Malformed is the same as absent: every shape but the one the schema describes
        returns `{}`, so a bad record never raises out of `joint_spec`.
        """
        from simsure.priors import reader as op
        from simsure.priors import records as vc

        # `getattr`: no prior is the normal case (nothing has been asked yet on most
        # of the corpus) and must cost nothing, so every absence (no `src`, no
        # record, no entry for this joint) returns the same empty answer and the
        # caller falls through to the geometric heuristics.
        src = getattr(self, "src", None)
        if src is None:
            return {}
        if getattr(self, "_travel_rec", None) is None:
            self._travel_rec = op.load_travel(src) or {}
        answered = op.travel_parts_of(self._travel_rec)
        if not answered:
            return {}
        # One normal form, `records.norm_key`, the same one the validator matches enum
        # values with, so "Bottom  Drawer" (two spaces) still matches "Bottom Drawer".
        want = {vc.norm_key(self.part_meta.get(p, {}).get("name", ""))
                for p in self._joint_parts(dof)}
        want.discard("")
        hits = [v for k, v in answered.items()
                if isinstance(v, dict) and vc.norm_key(k) in want]
        if not hits:
            return {}
        order = {"closure": 0, "spinner": 1, "micro": 2, "unknown": 3}
        return sorted(hits, key=lambda h: order.get(h.get("role"), 9))[0]

    def _joint_role(self, dof: Joint) -> str:
        """`closure` | `spinner` | `micro` | `unknown`: what kind of motion this is.

        Consulted by `joint_range`: what an unlimited `continuous` joint should
        become, and whether a small declared range is a defect or the mechanism. The distinction that matters is not how far it turns but
        whether "how far did it open" is even a question: a door has a closed state
        and an open one, a wheel does not, and a trigger's answer is "a few
        millimetres". Scoring any of the three against the others measures nothing.

        The VLM prior wins where it answered. The part-name regexes read English part
        names that the source happens to give, so a rename or a non-English source
        drops every classification silently. The travel prior asks the model instead,
        and the regexes remain as the fallback for objects with no prior.
        """
        said = self.travel_prior_for(dof).get("role")
        if said in ("closure", "spinner", "micro"):
            return said
        parts = self._joint_parts(dof)
        names = " ".join(str(self.part_meta.get(p, {}).get("name", "")) for p in parts)
        # The regex fallback is `role_from_names`, shared so every caller classifies
        # the same name the same way.
        return role_from_names(names)

    def part_rank(self, part) -> int:
        """The source's `priority_rank` for one part: 1 = most likely to be touched.

        PhysXVerse declares it on every part, but not cleanly: mostly integers 1-10,
        some larger, and a few floats (0.2, 0.3) that break a bare `int()`. Parse
        defensively and clamp, because this only orders candidates and a malformed
        value must not win.
        """
        raw = self.part_meta.get(part, {}).get("priority_rank")
        if raw is None:
            return RANK_UNKNOWN
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return RANK_UNKNOWN
        if not np.isfinite(v) or v <= 0:
            return RANK_UNKNOWN
        return int(min(round(v), RANK_UNKNOWN))

    def group_rank(self, parts) -> int:
        """The best (lowest) declared rank in a moving group.

        Best, not mean: a drawer whose front is rank 1 and whose sides are rank 8 is a
        drawer someone opens. Averaging would bury the one part that says so.
        """
        ranks = [self.part_rank(p) for p in parts]
        return min(ranks) if ranks else RANK_UNKNOWN

    def dof_trials(self, arts: list[Articulation] | None = None
                   ) -> list[tuple[int, int, str]]:
        """Every separately drivable DOF, as `(articulation_index, dof_index, label)`.

        This is the per-joint denominator. A per-asset rate tests one joint; a
        per-articulation rate tests one DOF of each; only this counts every mechanism
        the object declares (objects often have several movable groups, and multi-DOF
        chains add more).

        Feed each tuple back as `target_index=` / `target_dof_index=` to build it.

        Ordered by the articulation's best `priority_rank`, so the mechanism a user
        would actually reach for comes first. That matters when a sweep is capped:
        truncating a rank-ordered list drops the joints nobody touches, while
        truncating enumeration order drops whatever the URDF happened to list last.
        The articulation index is carried in the tuple, so ordering never changes which
        joint a given `(ai, di)` builds.
        """
        arts = self.articulations() if arts is None else arts
        out = []
        for ai, a in enumerate(arts):
            rank = self.group_rank(self._subtree_parts(a.terminal.child))
            for di, j in enumerate(a.chain):
                out.append((rank, ai, di, f"a{ai}d{di}:{j.name}"))
        out.sort(key=lambda t: (t[0], t[1], t[2]))
        return [(ai, di, label) for _, ai, di, label in out]

    def pick_dof(self, art: Articulation, driven: bool = False) -> Joint:
        """Which single DOF of a compound articulation this build drives.

        One DOF is driven per build, on purpose: the force probe scores one
        `target_joint`, and driving a whole chain at once turns the verdict into "did
        *any* axis move". The chain is not thrown away, though: every DOF is emitted
        as its own link, the undriven ones rigidly attached, and `target_dof_index`
        selects a different one per build. So an N-DOF chain is N single-DOF trials
        rather than one collapsed guess. `dof_trials()` enumerates them.

        The order below decides which DOF a build gets by default, and it is about
        which DOF *means* opening. An unlimited (`continuous`) axis carries no travel
        to measure, so a finite one always wins. Among finite ones a slide beats a
        swing, because a screw-cap chain writes the pull as the prismatic and the twist
        as the revolute, and the pull is the opening. Ties go to the joint nearest the
        mesh.

        `target_dof_index` applies to the driven articulation only (`driven=True`):
        applied to every chain, a multi-joint build's extra leaves would take the
        target's DOF index and drive the wrong axis of their own chain.
        """
        if art.n_dof == 1:
            return art.head
        if driven and self.target_dof_index is not None:
            return art.chain[min(self.target_dof_index, art.n_dof - 1)]

        def travel(j: Joint) -> float | None:
            if j.lower is None or j.upper is None:
                return None
            return abs(float(j.upper) - float(j.lower))

        ranked = sorted(
            enumerate(art.chain),
            key=lambda t: (travel(t[1]) is not None,
                           t[1].type == "prismatic",
                           travel(t[1]) or 0.0,
                           t[0]),
            reverse=True)
        return ranked[0][1]

    def leaf_share(self, art: Articulation) -> dict:
        """What moved, not how far: size of the moving group, and whether it reads as
        a closure.

        "How far did it open" is `open_fraction`, measured on the rollout by the force
        probe. What `open_fraction` cannot tell you is which thing opened: it reads 1.0
        for a fridge door and 1.0 for a tiny swivel pull ring on a chest with no lid
        hinge. A sizeable share of objects that pass A8 move a part under 5 % of the
        object.

        It does not change a verdict. The size number and the role are recorded so the
        split can be measured.

        Size alone is not the discriminator either: a microwave can move a `Door Handle`
        at 5 % of the object and have no door, while a washing machine's real
        `Front Door` is under 1 %. So the role is carried alongside the size.
        """
        leaf = [p for p in self._subtree_parts(art.terminal.child)]
        names = [str(self.part_meta.get(p, {}).get("name", "")) for p in leaf]

        def hull_vol(parts) -> float:
            tot = 0.0
            for p in parts:
                m = self.mesh(p)
                if m is not None:
                    tot += float(abs(m.convex_hull.volume))
            return tot

        all_parts = [l.mesh_part for l in self.links.values() if l.mesh_part is not None]
        v_leaf, v_all = hull_vol(leaf), hull_vol(all_parts)
        closure = [n for n in names if CLOSURE_RE.search(n)]
        handle = [n for n in names if HANDLE_RE.search(n)]
        # A part named "Door Handle" matches both. It is a fitting: the qualifier is
        # what it is attached to, not what it is.
        closure_only = [n for n in closure if not HANDLE_RE.search(n)]
        if closure_only:
            role = "closure"
        elif handle:
            role = "fitting"
        else:
            role = "unknown"
        # Separate from `leaf_role`, whose three values (closure/fitting/unknown) are
        # read by consumers that must not change meaning. This one answers a different
        # question: does the moving part have an open state at all?
        #
        # A wheel, caster, propeller or tuning knob does not, so "did it reach 66.7 %
        # of its range" measures nothing about it and would record the asset as a
        # failure for turning correctly. Recorded unconditionally, on every arm (not
        # only with the `joint_range` repair); the dynamic gates use it to mark
        # A6/A8/G2_A4 `n/a` and leave A6b (joint-DOF torque) as the articulation test.
        spinner = [n for n in names if SPINNER_RE.search(n)]
        return {
            "leaf_part_names": names,
            "leaf_volume_frac": (round(v_leaf / v_all, 5) if v_all > 0 else None),
            "leaf_role": role,
            "leaf_role_evidence": {"closure": closure_only, "handle": handle},
            # a part named both ("Door Roller") is a closure: the qualifier says what
            # the thing is, and a closure has an open state whatever moves it.
            "leaf_spinner": bool(spinner) and not closure_only,
            "leaf_spinner_evidence": spinner,
        }

    def pick_target(self, arts: list[Articulation]) -> Articulation:
        """Which articulation gets simulated.

        A handle-named subtree is preferred (it is usually the graspable DOF and the
        one a robot would use), but only when it is comparably sized. Unconditional,
        the bonus would make any handle outrank any door: a washing machine's
        `Control Knob` would beat its `Front Door` by 171x.

        Conditional rather than reversed: in many objects the handle is the right DOF
        (faucet handles against spouts and hoses, a TV's volume knob against its
        antenna, a grenade's safety lever). So the bonus survives wherever the handled
        group is within `HANDLE_SIZE_RATIO` of the largest, and is dropped where it is
        a fitting on something far bigger.

        A free spinner never beats anything else, ranked above every other term. An
        asset gets one tested joint, and spending it on a wheel throws away whatever
        else the object opens (a vehicle with a side window and four wheels must test
        the window). This is a selection choice of ours, not an annotation defect, so
        it is unconditional rather than behind a repair flag. On an all-spinner object
        every candidate is demoted equally and the pick is unchanged.

        `FREE_SPIN_RE`, not `SPINNER_RE`: a knob, a crank, a dial and a valve have no
        open state either, but a hand turns them deliberately and they are often the
        right DOF (`Control Knob`, `Crank Arm`).
        """
        scored = []
        for a in arts:
            parts = self._subtree_parts(a.terminal.child)
            names = [str(self.part_meta.get(p, {}).get("name", "")) for p in parts]
            has_handle = any(HANDLE_RE.search(n) for n in names)
            spins = (any(FREE_SPIN_RE.search(n) for n in names)
                     and not any(CLOSURE_RE.search(n) and not HANDLE_RE.search(n)
                                 for n in names))
            rank = self.group_rank(parts)
            vol = sum(float(abs(self.mesh(p).convex_hull.volume)) for p in parts if self.mesh(p) is not None)
            scored.append((has_handle, vol, a, rank, spins))
        vmax = max((v for _, v, _, _, _ in scored), default=0.0)
        gated = []
        for has_handle, vol, a, rank, spins in scored:
            keep = has_handle and (vmax <= 0 or vol * HANDLE_SIZE_RATIO >= vmax)
            if has_handle and not keep:
                # `has_handle` only needs a handle-named part, while `vol` sums only
                # parts whose OBJ actually loaded, so vol can be 0.0 with vmax > 0;
                # guard the ratio.
                ratio = f"{vmax / vol:.0f}x" if vol > 0 else "unmeasurably"
                self.notes.append(
                    f"handle preference suppressed for {a.terminal.name}: its subtree is "
                    f"{ratio} smaller than the largest moving group")
            gated.append((keep, vol, a, rank))
        # A free spinner never beats a buildable non-spinner. Expressed as a pre-filter
        # rather than a sort key so neither ranking below changes shape: if anything
        # else can be tested, the wheels simply are not candidates. All-spinner objects
        # keep every candidate and the pick is untouched.
        #
        # `_buildable_target` matters: on a toy car that is all wheels plus glass,
        # demoting the wheels would promote a zero-thickness window that carries no
        # mass, and MuJoCo would refuse the whole model ("mass and inertia of moving
        # bodies must be larger than mjMINVAL"). So the preference yields to the
        # build: the wheel is picked on arms without `thicken`, and the window on arms
        # with it, where the glass is extruded into a 6 mm slab and can carry mass.
        buildable = [self._buildable_target(t[2]) for t in gated]
        keep_spins = [g for g, (*_, s), b in zip(gated, scored, buildable) if not s and b]
        if keep_spins and len(keep_spins) < len(gated):
            dropped = [g[2].terminal.name for g, (*_, s) in zip(gated, scored) if s]
            self.notes.append(
                f"free-spinning groups excluded from target selection ({len(dropped)} "
                f"of {len(gated)}): {', '.join(dropped[:6])} -- a wheel/caster/rotor "
                f"has no open state, and this object has another joint to test")
            gated = keep_spins
        elif not keep_spins and any(not s for *_, s in scored):
            self.notes.append(
                "free-spinning groups KEPT as target candidates: every non-spinner "
                "leaf is degenerate (planar/zero-volume) and would not carry mass. "
                "Enable the `thicken` repair to make them targetable")
        # `priority_rank` enters here and only here: as the last term, on exact
        # volume ties. It is the source's per-part affordance prior ("how likely is
        # a hand to touch this", 1 = most), and it is a weak predictor of what
        # actually moves. So it may order joints already found; it may not choose
        # one.
        #
        # The volume is not banded first: banding makes groups tie, and the winner
        # then falls to URDF enumeration order, the arbitrary tie-break
        # `dof_trials` exists to avoid.
        gated.sort(key=lambda t: (t[0], t[1], -t[3]), reverse=True)
        if not gated[0][0]:
            self.notes.append("no handle part in any moving subtree; picked the largest leaf")
        return gated[0][2]

    def _buildable_target(self, art: Articulation) -> bool:
        """Can this articulation's leaf carry mass, or would promoting it kill the build?

        Only consulted by the spinner demotion, and only to stop a preference from
        costing an asset. `_degenerate` is the same test the converter already applies
        before making a collider, so this asks the question the compiler will ask.

        With `thicken` on, a planar part is extruded into a slab and does carry mass,
        so every leaf is buildable and this stops constraining anything.

        `_bake` first, matching `_emit_group`'s call exactly. `_degenerate` compares
        `extents.min()` against `MIN_THICKNESS` in metres, and `self.mesh(p)` is the raw
        mesh in the asset's own units, so the check must run on the geometry the
        compiler sees.
        """
        if self.repairs.thicken:
            return True
        for p in self._subtree_parts(art.terminal.child):
            m = self.mesh(p)
            if m is None:
                continue
            try:
                if _degenerate(self._bake(m)) is None:
                    return True         # one loadable part is enough to carry the leaf
            except Exception:                                           # noqa: BLE001
                continue                # unbakeable is not loadable either
        return False

    def joint_spec(self, dof: Joint, R, s, label: str = "target") -> dict:
        """Everything the `<joint>` tag needs for one DOF: type, world axis, range.

        Extracted so a second joint is emitted by the same code as the first. It
        carries the two corrections that make an open-fraction meaningful, and both
        have to apply to every joint rather than only the chosen one:

        * a `continuous` joint has no `<limit>`, and left unlimited MuJoCo reports
          `range=[0,0]`, so the open fraction divides by zero or reads a bogus 100 %;
        * PhysXVerse poses meshes closed at q=0 but often declares a negative range,
          and the opener scores `(angle - joint_min)/span` assuming rest == joint_min.
          A negative-range door therefore reads 100 % open at rest, before anything
          touches it. Rebaselining keeps the larger excursion and flips the axis so
          +q opens.
        """
        notes: list[str] = []
        jtype = "slide" if dof.type == "prismatic" else "hinge"
        axis_w = R @ (dof.axis if dof.axis is not None else np.array([0.0, 0, 1]))
        # What the source declared, before anything of ours touches it. Kept verbatim so
        # a reader can always separate the annotation from our repair of it, and so the
        # probe can be told what the annotation permits rather than inferring it from a
        # range we may have invented. `declared_direction` is computed from these raw
        # values and never from the post-fallback range: an assumed +/-180 would
        # otherwise classify as "symmetric", crediting the dataset with a symmetry we
        # made up.
        decl_lo, decl_hi = dof.lower, dof.upper
        declared_direction = _declared_direction(decl_lo, decl_hi)
        range_source = "urdf_limit"
        if dof.lower is not None and dof.upper is not None:
            lo, hi = dof.lower, dof.upper
        else:
            g = self.group_range(dof)
            if g is not None:
                lo, hi = g
                range_source = "group_info"
                notes.append(
                    f"{label} joint is `continuous` (no URDF limit); range "
                    f"{np.rad2deg(lo):.0f}..{np.rad2deg(hi):.0f} deg recovered from group_info")
            else:
                lo, hi = -np.pi, np.pi
                # Ours, and on every arm including vanilla. The asset declares no range
                # at all; we supply one so the open fraction has a denominator.
                # `range_source` stops the resulting verdict reading as a property of
                # the source data.
                range_source = "assumed_180"
                notes.append(f"{label} joint is `continuous` and absent from "
                             f"group_info; assumed +/-180 deg -- OUR range, not theirs")
        implausible = jtype == "hinge" and (hi - lo) > 1.05 * np.pi
        if implausible:
            # the annotation lets a dishwasher door swing a full turn
            notes.append(f"declared travel {np.rad2deg(hi - lo):.0f} deg exceeds "
                         f"180 deg -- implausible for a door/lid")

        # `joint_range`: `continuous` joints are the largest annotation defect in
        # PhysXVerse. Vanilla keeps the +/-180 guess above, because that is what the
        # data says. This repair replaces it with what the part is: a door or a lid
        # swings 90 deg, and a wheel or a knob is genuinely continuous and must not be
        # scored on "did it reach 66.7 % of its range" at all.
        rolled = None
        travel = self.travel_prior_for(dof)
        # What kind of motion this is, resolved once. Three places read it (both `joint_range`
        # blocks and the `micro_actuator` field); each ask walks the joint's subtree and reads
        # the travel record again.
        role = self._joint_role(dof)
        # `_positive_number`: the validator only ever stores finite numbers here, but a
        # hand-written `object_travel.json` is the same file and a string in it must be
        # no prior rather than a `ValueError` out of the converter.
        said_m = _positive_number(travel.get("travel_m"))
        said_deg = _positive_number(travel.get("travel_deg"))
        # The prior's magnitude in this joint's own units (radians for a hinge, mesh
        # units for a slide), or None. Resolved once, for both blocks.
        #
        # A hinge's travel is degrees and a slide's is metres; the model answers
        # whichever field it likes, and the wrong one is an ordinary model error the
        # validator cannot catch (it never sees the joint type). Either way the
        # magnitude is dropped, the `role` is still used, and the mismatch is recorded
        # on the spec so "no prior" and "prior in the wrong unit" stay distinguishable.
        if jtype == "hinge":
            prior_travel = float(np.deg2rad(said_deg)) if said_deg else None
            prior_shown = f"{float(said_deg):.0f} deg" if said_deg else ""
            wrong_unit = f"travel_m={float(said_m):g} m" if said_m else ""
        else:
            prior_travel = float(said_m) / max(s, 1e-9) if said_m else None
            prior_shown = f"{float(said_m) * 100:.1f} cm" if said_m else ""
            wrong_unit = f"travel_deg={float(said_deg):g} deg" if said_deg else ""
        unit_mismatch = None
        if prior_travel is None and wrong_unit:
            unit_mismatch = (
                f"the VLM travel prior answered {wrong_unit} for a {jtype.upper()} "
                f"joint, whose travel is "
                f"{'degrees' if jtype == 'hinge' else 'metres'}; the magnitude is "
                f"discarded and only its `role` ({role}) is used")
            notes.append(f"{label}: {unit_mismatch}")
        if self.repairs.joint_range and implausible and dof.lower is None:
            if role == "closure":
                # The prior's own number where it gave one: a fridge door swings 120,
                # a laptop lid 130, a chest lid 100. 90 deg is the fallback for an
                # object with no prior.
                if prior_travel:
                    lo, hi = 0.0, prior_travel
                    rolled = "closure_prior"
                    notes.append(f"{label} continuous joint re-ranged to "
                                 f"{prior_shown} from the VLM travel prior")
                else:
                    lo, hi = 0.0, np.pi / 2
                    rolled = "closure_90deg"
                    notes.append(f"{label} continuous joint re-ranged to 90 deg: its "
                                 f"leaf is named as a closure (door/lid/cover)")
            elif role == "micro":
                # A trigger on a continuous joint must not get 180 deg and then be
                # scored on reaching 120 deg of it. Its own number where the prior gave
                # one, and the micro floor (8 deg) otherwise, which is the smallest
                # range that still clears the probe's relaxed degeneracy threshold for
                # a named micro-actuator.
                if prior_travel:
                    lo, hi = 0.0, prior_travel
                    rolled = "micro_prior"
                    notes.append(f"{label} continuous joint re-ranged to "
                                 f"{prior_shown} from the VLM travel prior: its leaf "
                                 f"is a micro-actuator (trigger/button/switch)")
                else:
                    lo, hi = 0.0, PLAUSIBLE_MICRO_HINGE_RAD * DEGENERATE_FLOOR_MARGIN
                    rolled = "micro_8deg"
                    notes.append(f"{label} continuous joint re-ranged to "
                                 f"{np.rad2deg(hi):.0f} deg: its leaf is named as a "
                                 f"micro-actuator, whose small travel IS the mechanism")
            elif role == "spinner":
                # A wheel has no open state, so "did it reach 66.7 % of its range" is
                # not a question about it: the joint is correctly annotated as
                # continuous and there is nothing to repair. Keep a bounded
                # parameterisation (MuJoCo reports [0,0] for an unlimited joint and the
                # open fraction then divides by zero), and mark it exempt so the scorer
                # can drop it from the denominator instead of counting it as a failure
                # to open.
                lo, hi = 0.0, np.pi
                rolled = "spinner_unbounded"
                notes.append(f"{label} is a wheel/knob/roller on a `continuous` joint: "
                             f"correctly annotated, no open state, EXEMPT from the open "
                             f"test rather than re-ranged")
            elif prior_travel:
                # Role undetermined is not magnitude undetermined: use the prior's own
                # number wherever it gave one.
                lo, hi = 0.0, prior_travel
                rolled = "unknown_prior"
                notes.append(f"{label} continuous joint re-ranged to {prior_shown} "
                             f"from the VLM travel prior; role undetermined")
            else:
                lo, hi = 0.0, np.pi
                rolled = "unknown_180deg"
                notes.append(f"{label} continuous joint re-ranged to 180 deg: role "
                             f"undetermined from part names")
            implausible = jtype == "hinge" and (hi - lo) > 1.05 * np.pi
            range_source = "rung:joint_range"
        axis_sign = 1.0
        travel_pos, travel_neg = max(hi, 0.0), max(-lo, 0.0)
        # The other side is carried, not discarded. Rebaselining keeps the larger
        # excursion and puts rest at q=0, but the smaller excursion is still a limit the
        # annotation declares: a direction flip may drive the leaf only that far the
        # other way. On a one-sided joint it is zero and no flip may happen.
        opposite_travel = min(travel_pos, travel_neg)
        if travel_neg > travel_pos:
            axis_sign = -1.0
            lo, hi = 0.0, travel_neg
            notes.append(f"rebaselined: leaf opens -q; axis flipped so +q opens, "
                         f"travel {travel_neg:.4g}")
        else:
            if travel_neg > 1e-6:
                notes.append(f"rebaselined: rest q=0 is now closed; "
                             f"{travel_neg:.4g} of opposite-side travel is carried as "
                             f"`opposite_travel`, not dropped")
            lo, hi = 0.0, travel_pos
        # A range we supplied constrains nobody's flip but our own: the dataset
        # declared no direction, so there is no annotation for a flip to contradict.
        # Say so explicitly rather than letting the invented range's symmetry stand in
        # for a declaration.
        if declared_direction == "absent":
            opposite_travel = max(travel_pos, travel_neg)
        axis_w = axis_w * axis_sign
        # `joint_range`, small ranges: the repair never invents travel past the probe's own
        # degeneracy floor. The probe fails a joint only under `PS.degenerate_floor`
        # (3 deg; a slide under max(2 mm, 5 % of the leaf's extent along its axis)) and
        # only flags `small_travel` above it. Widening a small range to a plausible one
        # gives most joints a defect the source range does not have (a button flying
        # 10 cm off its panel, a toaster lever leaving through the bottom).
        #
        # So a declared range at or above the probe's floor is kept as declared (it
        # scores `small_travel`); one below it is raised to that floor and no further,
        # and recorded in `range_floored`. Spinners are exempt. `range_widened` stays in
        # the record and is always None.
        widened = None
        exempt = None
        floored = None
        if self.repairs.joint_range:
            deg_hinge = jtype == "hinge" and 0 < hi < PS.DEGENERATE_HINGE_RAD
            deg_slide = jtype == "slide" and 0 < hi * s < PS.DEGENERATE_SLIDE_M
            declared_hi = hi          # every test below judges what the asset
                                      # declared, which is why `ours_already` exists.
            # Whose number is `hi` by now: the `joint_range` block above may have just
            # set it from the prior, and then there is no declaration to judge.
            ours_already = range_source == "rung:joint_range"
            shown = (f"{np.rad2deg(declared_hi):.1f} deg" if jtype == "hinge"
                     else f"{declared_hi * s * 100:.1f} cm")
            # The floor the probe scores with, in this joint's own units:
            # `PS.degenerate_floor` on the built model (3 deg; a slide max(2 mm, 5 % of
            # the leaf subtree's extent along the axis)). The leaf extent comes from the
            # source meshes here, the probe reads geom AABBs: the margin covers the gap.
            if jtype == "hinge":
                floor_u = PS.T.DEGEN_HINGE_RAD * DEGENERATE_FLOOR_MARGIN
            else:
                leaf_m = self._leaf_extent_along_m(dof, s)
                floor_u = (max(PS.T.DEGEN_SLIDE_M, PS.T.DEGEN_SLIDE_LEAF_FRAC * leaf_m)
                           / max(s, 1e-9)) * DEGENERATE_FLOOR_MARGIN

            if (deg_hinge or deg_slide) and ours_already:
                notes.append(f"{label} range is small but it is OURS "
                             f"(`{range_source}`), so there is no annotation to judge; "
                             f"only the probe's floor applies")
            elif deg_hinge or deg_slide:
                if role == "spinner":
                    exempt = (f"part is named a spinner ({role}): no open state, so "
                              f"a small range is not a defect")
                elif declared_hi >= floor_u:
                    exempt = (f"declared {shown} is under 15 deg / 5 cm but clears the "
                              f"probe's degeneracy floor (v6 §5): kept as declared, "
                              f"scored `small_travel`")
                    if prior_travel and declared_hi < prior_travel / PRIOR_TRAVEL_TOLERANCE:
                        # recorded, not applied: widening to the prior mostly makes
                        # things worse (see the block comment above)
                        exempt += f"; the VLM travel prior expects about {prior_shown}"

            if (deg_hinge or deg_slide) and role != "spinner" and 0 < hi < floor_u:
                def _u(v):                     # v in joint units -> what a human reads
                    return (f"{np.rad2deg(v):.1f} deg" if jtype == "hinge"
                            else f"{v * s * 100:.1f} cm")
                floored = (f"{jtype} {_u(hi)}->{_u(floor_u)}, the probe's degeneracy "
                           f"floor")
                hi = floor_u
                notes.append(f"{label} range raised to the probe's own floor "
                             f"({floored}) -- OUR repair: below it the asset cannot "
                             f"score as articulating however well it moves")

            if exempt:
                notes.append(f"{label} declared range is small but NOT judged a "
                             f"defect: {exempt}. Their annotation stands.")
        usable = hi > 1e-6
        if jtype == "slide":
            lo, hi = lo * s, hi * s
            opposite_travel = opposite_travel * s
        # The opposite side is still what the source declared: raising the range to
        # the floor does not let a flip drive the leaf further the other way.
        return {"type": jtype, "axis_w": axis_w, "axis_sign": axis_sign,
                "lo": float(lo), "hi": float(hi), "usable": usable,
                "range_implausible": bool(implausible), "notes": notes,
                "range_role": rolled, "range_widened": widened,
                # Why a small range was left alone. Named rather than implied by the
                # absence of `range_widened`, because "we chose not to widen this" and
                # "it was never small enough to consider" are different facts and the
                # repair's rate depends on telling them apart.
                "range_exempt": exempt,
                # A small bump to the floor the probe scores with, when the decision
                # above left the range under it. Its own field: it is neither "we
                # widened their range to a plausible one" nor "we left it alone", and
                # folding it into either would misprice both rates.
                "range_floored": floored,
                # Whether the moving part is named as one whose small travel is the
                # mechanism. The scorer needs it too: a trigger that travels its full
                # declared 5 mm has articulated.
                #
                # Two gates on it:
                # 1. `self.repairs.joint_range`. `PS._resolve` reads it with no arm
                #    gate, so writing it on a vanilla arm would re-score that arm
                #    against the relaxed floor. The relaxation belongs to the repair.
                # 2. `widened is None`. The flag says "its full declared travel counts
                #    as articulating", and a widened range is no longer the declared
                #    travel. Nothing widens a range now, so this gate always holds.
                #    A `range_floored` bump is not a widen: it raises the range to the
                #    micro floor and needs the flag to clear it.
                "micro_actuator": bool(self.repairs.joint_range
                                       and role == "micro" and widened is None),
                # --- whose annotation is this, and what does it permit ---------------
                "declared_lower": None if decl_lo is None else float(decl_lo),
                "declared_upper": None if decl_hi is None else float(decl_hi),
                "declared_direction": declared_direction,
                "range_source": range_source,
                "range_is_ours": range_source in ("assumed_180", "rung:joint_range")
                                 or bool(widened) or bool(floored),
                # The prior answered this joint's magnitude in the other joint type's
                # unit, so the magnitude was dropped. Recorded because "no prior" and
                # "a prior we could not use" are different facts about the same repair,
                # and without this field the fallback to the flat constant is
                # indistinguishable from never having asked.
                "prior_unit_mismatch": unit_mismatch,
                # `or 0.0` normalises the -0.0 that `max(-lo, 0.0)` produces when
                # lo == 0.0. It compares equal to zero but reads as a different number.
                "opposite_travel": float(opposite_travel) or 0.0,
                "source": "urdf_limit" if dof.lower is not None
                          else "group_info(continuous)"}

    def _extra_leaf(self, art: Articulation, mesh_dir: Path, R, s, idx: int) -> str | None:
        """A second (third, …) moving leaf, for the per-joint mode.

        `run()` otherwise welds every non-target leaf into the carcass, so a 4-drawer
        dresser is tested as one drawer plus a solid block; about half of articulated
        objects have more than one movable group.

        Returns None when the joint has no usable travel, in which case the caller
        welds it: an undriveable joint is carcass whichever mode we are in.
        """
        fk = self._fixed_child(art.terminal.child)
        if fk is None:
            return None
        dof = self.pick_dof(art)
        k = art.chain.index(dof)
        pivot = sum((j.origin for j in art.chain[:k + 1]), np.zeros(3))
        post = sum((j.origin for j in art.chain[k + 1:]), np.zeros(3))
        spec = self.joint_spec(dof, R, s, label=f"joint {idx + 1}")
        if not spec["usable"]:
            self.notes.append(
                f"non-target joint {art.terminal.name} has no usable travel; welded")
            return None
        self.notes.extend(spec["notes"])

        group = self.owner[fk.child]
        # `_emit_group` records the handle geom it finds; the target owns that field,
        # so snapshot around the call or a later leaf silently steals it. The out sign
        # is this leaf's: the hull refinement keys on it, and with the target's sign a
        # leaf's colliders would depend on which leaf was the target.
        # `handle_parts` is the target's (its subtree, which includes a leaf nested in
        # it): emitted here it would name a nested knob `handle_bar` beside the target's
        # own, and the model would not compile, or the probe would pull the knob.
        keep_handle, keep_sign = self.handle_geom_name, self._out_sign
        keep_parts = self.handle_parts
        self._out_sign = self._out_sign_of(art)
        self.handle_parts = set()
        geoms = self._emit_group(group, mesh_dir, static=False)
        self.handle_geom_name, self._out_sign = keep_handle, keep_sign
        self.handle_parts = keep_parts

        body = f"leaf_{art.terminal.child}"
        leaf_inert = self._floor_inertial(group, geoms)
        name = f"j_{idx + 1}"
        self.extra_joints.append({
            "joint": name, "type": spec["type"], "body": body,
            "range": [spec["lo"], spec["hi"]],
            "range_implausible": spec["range_implausible"],
            "source": spec["source"], "chain_dofs": art.n_dof,
            # what `_pick_directions` may reverse into, per leaf (as for the target)
            "declared_direction": spec.get("declared_direction"),
            "opposite_travel": spec.get("opposite_travel"),
            **{k2: v for k2, v in self.leaf_share(art).items()
               if k2 in ("leaf_volume_frac", "leaf_role", "leaf_spinner")},
        })
        return (
            f'      <body name="{body}" pos="{_fmt(R @ pivot * s)}">\n'
            f'        <joint name="{name}" type="{spec["type"]}" pos="0 0 0" '
            f'axis="{_fmt(spec["axis_w"])}" range="{spec["lo"]:.6g} {spec["hi"]:.6g}" '
            f'limited="true"/>\n'
            f'        <body name="{body}_m" pos="{_fmt(R @ (post + fk.origin) * s)}">\n'
            f"{leaf_inert}"
            + "".join(f"          {g}\n" for g in geoms)
            + "        </body>\n      </body>\n")

    def _out_sign_of(self, art: Articulation) -> float:
        """Which way is "out" of this leaf's face? Depth runs along X after
        compute_frame, so compare the leaf's centroid with the whole object's."""
        leaf_parts = [p for p in self._subtree_parts(art.terminal.child)
                      if self.mesh(p) is not None]
        if not leaf_parts:
            return -1.0
        lv = np.vstack([self._bake_v(self.mesh(p).vertices) for p in leaf_parts])
        allv = self._bake_v(self._allv)
        return 1.0 if lv[:, 0].mean() >= allv[:, 0].mean() else -1.0

    def _nest_leaves(self, model: str, placements: list[dict]) -> str:
        """Multi-joint: move each leaf that hangs off another emitted leaf inside it.

        `_extra_leaf` attaches every leaf to `base`, which is right for a dresser and
        wrong for objects whose movable joint sits below another: an excavator's bucket
        would stay put while its arm swings. Each moved
        body keeps its qpos0 world pose, expressed in the new parent's frame, read from
        the compiled flat model.
        """
        import xml.etree.ElementTree as ET

        import mujoco
        by_group = {p["group"]: p for p in placements}
        moves = [(p, by_group[p["parent_group"]]) for p in placements
                 if p.get("parent_group") in by_group and p["parent_group"] != p["group"]]
        if not moves:
            return model
        flat = self.out / "_flat_model.xml"
        flat.write_text(model)
        try:
            m = mujoco.MjModel.from_xml_path(str(flat))
        finally:
            flat.unlink()
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)

        def pose(name):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if b < 0:
                raise RuntimeError(f"nesting: body {name!r} not in the model")
            return d.xpos[b].copy(), d.xquat[b].copy()
        root = ET.fromstring(model)
        parent_of = {c: p for p in root.iter() for c in p}
        el = {b.get("name"): b for b in root.iter("body")}
        for child, par in moves:
            (pc, qc), (pp, qp) = pose(child["root"]), pose(par["m"])
            qpi = np.zeros(4)
            mujoco.mju_negQuat(qpi, qp)
            rel_p, rel_q = np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(rel_p, pc - pp, qpi)
            mujoco.mju_mulQuat(rel_q, qpi, qc)
            node = el[child["root"]]
            parent_of[node].remove(node)
            el[par["m"]].append(node)
            parent_of[node] = el[par["m"]]
            node.set("pos", _fmt(rel_p))
            if np.abs(rel_q - [1, 0, 0, 0]).max() > 1e-9:
                node.set("quat", _fmt(rel_q))
            self.notes.append(f"nested leaf {child['root']} inside {par['m']}")
        # the leaf tree must be acyclic: walk the target's ancestors
        anc, g = [], next(p for p in placements if p.get("target"))
        while g.get("parent_group") in by_group and g["parent_group"] != g["group"]:
            g = by_group[g["parent_group"]]
            anc.append(g["m"])
            if len(anc) > len(placements):
                raise RuntimeError("nesting: cycle in the leaf tree")
        ET.indent(root, "  ")
        return ET.tostring(root, encoding="unicode") + "\n"

    def _pick_directions(self, model: str) -> tuple[str, dict]:
        """The `joint_direction` repair: choose each emitted joint's opening direction
        here, from `static.contact.s1_inward` on this un-excluded model, so the gate
        never flips.

        Per joint: sweep the built way (``+q`` to the far limit) and the reverse way the
        annotation permits (``opposite_travel``; a range we invented permits the full
        span). Reverse the joint (axis negated, range ``[0, reverse travel]``) only when
        the built way goes into the carcass and the reverse does not. Returns the model
        and ``{joint: reading}`` for every joint swept, ``picked`` set on each."""
        import mujoco

        from simsure.verify.mujoco.static.contact import s1_inward
        flat = self.out / "_dir_model.xml"
        flat.write_text(model)
        try:
            m = mujoco.MjModel.from_xml_path(str(flat))
        finally:
            flat.unlink()
        d = mujoco.MjData(m)
        allowed = {"j_target": (self.declared.get("declared_direction"),
                                self.declared.get("opposite_travel"))}
        allowed.update({e["joint"]: (e.get("declared_direction"), e.get("opposite_travel"))
                        for e in self.extra_joints})
        out = {}
        for name, (decl, opp) in allowed.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            hi = float(m.jnt_range[jid, 1])
            back = hi if decl == "absent" else float(opp or 0.0)
            r = {"declared": s1_inward(m, jid, hi, d), "reverse_travel": round(back, 6)}
            if back > 1e-6:
                r["reverse"] = s1_inward(m, jid, -back, d)
            fwd_in = r["declared"].get("inward") is True
            rev_out = r.get("reverse", {}).get("inward") is False
            r["picked"] = "reverse" if fwd_in and rev_out else "declared"
            if r["picked"] == "reverse":
                model = _reverse_joint(model, name, back)
                self.notes.append(f"joint_direction: {name} opened into the carcass "
                                  f"its declared way; reversed (travel {back:.4g})")
            out[name] = r
        return model, out

    def _raise_to_probe_floor(self, model: str, jtype: str, lo: float, hi: float,
                              target_spinner: bool = False):
        """The `joint_range` floor, measured where the probe measures. Every slide
        whose span is under `PS.degenerate_floor` on the compiled model (max(2 mm, 5 % of
        the leaf subtree's geom-AABB extent along the axis)) is raised to it x
        `DEGENERATE_FLOOR_MARGIN`; spinners are exempt. The source-mesh extent used in
        `joint_spec` can read under it, and the probe would then score the slide
        `degenerate`. Hinges need nothing (a constant floor). Writes `model.xml`;
        returns (model, target hi) and records `range_floored_probe`."""
        import mujoco
        try:
            m = mujoco.MjModel.from_xml_path(str(self.out / "model.xml"))
        except Exception as e:                                        # noqa: BLE001
            self.notes.append(f"probe-floor pass skipped: model does not compile ({e})")
            return model, hi
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        extra = {e["joint"]: e for e in self.extra_joints}
        changed = {}
        for j in range(m.njnt):
            if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_SLIDE):
                continue
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            spinner = (target_spinner if name == "j_target"
                       else bool((extra.get(name) or {}).get("leaf_spinner")))
            a, b = float(m.jnt_range[j][0]), float(m.jnt_range[j][1])
            floor = PS.degenerate_floor(m, d, {"jtype": "slide", "jid": j})
            if spinner or not (0 < b - a < floor):
                continue
            nb = a + floor * DEGENERATE_FLOOR_MARGIN
            model = _set_joint_range(model, name, a, nb)
            changed[name] = {"from": [a, b], "to": [a, nb], "probe_floor_m": round(floor, 6)}
            if name == "j_target" and jtype == "slide":
                hi = lo + (nb - a)
            elif name in extra:
                extra[name]["range"] = [a, nb]
                extra[name]["range_floored_probe"] = changed[name]
        if changed:
            self.range_floored_probe = changed
            (self.out / "model.xml").write_text(model)
            mujoco.MjModel.from_xml_path(str(self.out / "model.xml"))  # must still compile
            self.notes.append(f"slide range raised to the probe's floor on the built model: "
                              f"{sorted(changed)}")
        return model, hi

    # ---- frictionloss: static resistance at the DOF ---------------
    def _joint_resistance(self, model: str) -> str:
        return joint_resistance(model, out=self.out, repairs=self.repairs,
                                frictionloss_k=self.frictionloss_k, log=self.log.joint_resistance)


# ---- frictionloss: static resistance at the DOF ---------------
def joint_resistance(model: str, *, out: Path, repairs, frictionloss_k: float,
                     log: list) -> str:
    """Size `frictionloss` per joint and write it in (damping is written 0; there is
    no damping repair).

    Runs on the finished model because the sizing needs the compiled dynamics: one
    `mj_forward` at the rest pose gives `qfrc_bias[dofadr]`, the gravitational
    holding torque, which is what the friction has to beat.

    The floor term is not optional. `qfrc_bias` at rest is exactly 0 whenever
    gravity has no component along the DOF (a horizontal slide, a truly vertical
    hinge), which is about a quarter of articulated assets. Sized on
    `k * |qfrc_bias|` alone those get zero friction and a 1 N nudge moves a drawer
    tens of cm in 2 s. So::

        tau_ref = max( |qfrc_bias[dofadr]| ,  m_leaf * g * r_cg )

    -- the torque gravity would exert on this leaf at its own lever if the joint
    were oriented to feel it. It is scale-free: it has the units of the leaf's own
    weight-at-lever, so it means the same thing on a wardrobe door and a 4 mm lid.
    Not `F_ref * L_arm`, which would drag in the force probe's cap and floor and
    re-create the clamp degeneracy in the term whose job is to rescue the
    degenerate case.

    Two limits:

    * Friction does not stop drift in MuJoCo's solver, it delays it (about 1.3 deg at
      10 s, 7.7 at 60 s). That passes A3's 10 s window, but a 30-60 s hold would not.
      It is much better than damping (the creep is asymptotic rather than a swing to
      fully open), but it is not a static hold. The no-slip pass removes most of it.
    * On a 2-DOF chain with both joints sized correctly, A3 fails at any k.
      Multi-DOF chains are an open failure mode.
    """
    import mujoco

    mo = mujoco.MjModel.from_xml_path(str(Path(out) / "model.xml"))
    d = mujoco.MjData(mo)
    mujoco.mj_forward(mo, d)
    g = float(np.linalg.norm(mo.opt.gravity))
    edits: dict[str, tuple[float, float]] = {}
    for jid in range(mo.njnt):
        jtype = int(mo.jnt_type[jid])
        if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE),
                         int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue                      # a freejoint has no mechanism to resist
        name = mujoco.mj_id2name(mo, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not name:
            continue
        dofadr = int(mo.jnt_dofadr[jid])
        bid = int(mo.jnt_bodyid[jid])
        hinge = jtype == int(mujoco.mjtJoint.mjJNT_HINGE)
        tau_g = abs(float(d.qfrc_bias[dofadr]))
        m_leaf = float(mo.body_subtreemass[bid])
        # One definition of r_cg, imported from the probe, so the joint is sized
        # against the same lever the probe uses. It falls back to the vertex arm for
        # a panel symmetric about its own axis, whose CoM arm vanishes.
        r_cg = PS.leaf_cg_arm_for(mo, d, jid, bid, hinge)
        tau_floor = m_leaf * g * r_cg
        tau_ref = max(tau_g, tau_floor)
        rim = PS.leaf_rim_arm_for(mo, d, jid, bid)
        floor_fl, floor_capped = frictionloss_floor(tau_floor, rim)
        # max of the two terms, not one constant times their max: a gravity-loaded
        # joint must be held against tau_g, a degenerate one must stay openable.
        fl = (frictionloss_k * max(FRICTIONLOSS_K_GRAVITY * tau_g, floor_fl)
              if repairs.frictionloss else 0.0)
        lo, hi = (float(mo.jnt_range[jid][0]), float(mo.jnt_range[jid][1]))
        span = abs(hi - lo)
        log.append({
            "joint": name,
            "type": "hinge" if hinge else "slide",
            "m_leaf_kg": round(m_leaf, 4),
            "r_cg_m": round(r_cg, 4),
            "tau_gravity": round(tau_g, 4),
            "tau_floor": round(tau_floor, 4),
            # which term supplied the scale. `floor` on a quarter of articulated
            # objects is the expected reading, not an anomaly -- see the docstring.
            "tau_ref": round(tau_ref, 4),
            # Which population this joint is in: gravity loads it, or it does not.
            # A property of the joint (`tau_g > 0`), not of which product came out
            # larger (a gravity-loaded hinge with a long lever can have
            # tau_floor > tau_gravity). The A6 reading differs between the two
            # populations, so they are never pooled.
            "sized_by": "gravity" if tau_g > 0.0 else "floor",
            # and which term actually set the number, which is a different question
            "friction_term": ("gravity"
                              if FRICTIONLOSS_K_GRAVITY * tau_g >= floor_fl
                              else "floor"),
            # the far-rim lever and whether FRICTIONLOSS_FLOOR_MAX_N cut the floor
            "rim_arm_m": round(rim, 4),
            "floor_capped": bool(floor_capped),
            "tau_ref_sized_by": "gravity" if tau_g >= tau_floor else "floor",
            "frictionloss": round(fl, 4),
            # No probe comparison: the A6/A8 pull is frictionloss +
            # |gravity torque| + a move term (`PS.pull_torque`), so this friction
            # can never exceed the pull by construction.
            "joint_span": round(span, 4),
        })
        if fl > 0:
            edits[name] = fl
    for name, fl in edits.items():
        model = _set_joint_attrs(model, name, fl, 0.0)
    return noslip_option(model, repairs)
