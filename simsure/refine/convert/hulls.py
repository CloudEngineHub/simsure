"""Collider hull helpers and `HullMixin` (hull refinement, CoACD retry, wafer
extrusion).
"""
from __future__ import annotations

import numpy as np
import trimesh

from simsure.refine import mass_model, meshprep
# The coarse retry reads the wafer rule from the gate it exists to satisfy (G7), so
# the repair and the gate cannot drift apart.
from simsure.core.static_pure import MIN_HULL_THICKNESS_M, WAFER_HARD_FLOOR_M, WAFER_REL_FRAC
from simsure.refine.convert.roles import (
    CAVITY_FILL_FRAC, COACD_MAX_HULLS_COARSE, COACD_PREPROC_RES_COARSE,
    COACD_THRESHOLD_COARSE, HOLLOW_AREA_RATIO, MAX_HANDLE_FRAC, MIN_PROTRUDE,
    TRIGGER_DIAG_MARGIN,
)


def _handle_hulls_from(hms: list[trimesh.Trimesh], out_sign: float) -> list[int]:
    """Indices of the hulls that form a handle protruding along +/-X off the leaf face.

    Used when PhysXVerse models the handle into the door mesh instead of segmenting
    it (the common case). CoACD splits the protrusion off as its own hull(s), so the
    handle is recoverable from real geometry -- no synthesised bar needed.
    """
    if len(hms) < 2:
        return []
    allv = np.vstack([np.asarray(h.vertices) for h in hms])
    frontness = allv[:, 0] * out_sign
    face = float(np.percentile(frontness, 85))  # the door surface, not its extreme
    span = float(np.linalg.norm(allv.max(0) - allv.min(0)))
    picked = []
    for i, h in enumerate(hms):
        v = np.asarray(h.vertices)
        proud = float((v[:, 0] * out_sign).max() - face)
        size = float(np.linalg.norm(np.asarray(h.extents)))
        if proud > MIN_PROTRUDE and size < MAX_HANDLE_FRAC * span:
            picked.append(i)
    return picked


#: Defined once, in `meshprep`. The private names stay as aliases because other
#: converters and the tests import them from here.
_degenerate = meshprep.degenerate


_thicken = meshprep.thicken


def _hull_vol(h) -> float:
    """Convex-hull volume of a raw CoACD piece; 0 for one qhull cannot hull (< 4
    non-coplanar points). `_survivors` drops or thickens such a piece like a sliver, so
    a volume sum taken before it must not crash on one (qhull error QH6214)."""
    from scipy.spatial import QhullError
    if len(h.vertices) < 4:
        return 0.0
    try:
        return float(abs(h.convex_hull.volume))
    except QhullError:
        return 0.0


def _wafer_hulls(hulls, obj_diag_m: float) -> int:
    """How many of these hulls G7 would call wafer-thin, by G7's own rule.

    The metric is the smallest principal extent (SVD of the vertex cloud), which is not
    what `_degenerate` above measures: that reads `trimesh.extents`, the axis-aligned
    box. A thin slab lying at an angle has a large axis-aligned box and a tiny principal
    thickness, so it is invisible to `_degenerate` and a wafer to G7. In practice the
    wafers G7 finds are almost all such rotated slabs.

    Re-decomposition is tried before extrusion because extrusion grows the wafer into
    its neighbours (the resting-penetration defect G1/G6 fail on), while
    re-decomposition returns a partition with no wafer in it.
    """
    rel_floor = WAFER_REL_FRAC * obj_diag_m
    n = 0
    for h in hulls:
        v = np.asarray(h.vertices, float)
        if len(v) < 4:
            continue
        c = v - v.mean(axis=0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        t = float(np.ptp(c @ vt.T, axis=0).min())
        if t < WAFER_HARD_FLOOR_M or (t < MIN_HULL_THICKNESS_M and t < rel_floor):
            n += 1
    return n


#: Target selection does not band hull volumes before comparing them: banding makes
#: groups tie, and then the winner can fall to URDF enumeration order. `priority_rank`
#: breaks exact ties only.


def _is_hollow(m: trimesh.Trimesh) -> bool:
    """Does this mesh enclose a cavity, or is it a solid lump?

    Surface area against the area of its own convex hull. A solid convex part comes in
    near 1.0; a box with an opening carries interior walls the hull never sees, so it
    runs well above. This is the test that separates "CoACD filled the cavity" (a
    failure worth a second pass) from "the part really is one solid block" (where a
    single hull at 100 % fill is the right answer).

    Not `m.volume`: these meshes are non-watertight, so the signed volume of an open
    shell is meaningless (the reason the mass model has a shell/hull split). Area
    survives non-watertightness.

    Deduplicates first, as a robustness guard. `Converter.mesh` loads with
    ``process=False`` (the texture atlas needs the source vertex order), so double-sided
    geometry would keep both windings and its area would double with no change of shape:
    a double-sided cube scores exactly 2.000, higher than a genuine 5-wall carcass at
    1.912. On real source meshes the guard rarely changes a verdict.

    Exact-duplicate faces are what this catches. A shell modelled as two genuinely
    offset surfaces still reads hollow, which is correct: that one really does enclose
    something.
    """
    try:
        d = m.copy()
        # merge_tex/merge_norm: collapse by position alone. This is a geometric test, and
        # trimesh will not merge two coincident vertices that carry different UVs or
        # normals, which is exactly what a baked-atlas double-sided export produces, one
        # vertex copy per shell. Without these flags the merge is blocked, `unique_faces`
        # then sees distinct indices, and the artifact keeps its ratio of 2.000:
        #   dup verts, no UVs        24 faces -> 12,  ratio 2.000 -> 1.000  (caught)
        #   dup verts, distinct UVs  24 faces -> 24,  ratio 2.000 -> 2.000  (MISSED)
        # PhysXVerse ships an atlas per part, so the textured case is the live one.
        d.merge_vertices(merge_tex=True, merge_norm=True)
        d.update_faces(d.unique_faces())          # drops re-wound duplicates too
        hull_area = float(d.convex_hull.area)
        if hull_area <= 0:
            return False
        return float(d.area) / hull_area >= HOLLOW_AREA_RATIO
    except Exception:                                                 # noqa: BLE001
        return False


def _volume_terms(mesh, material: str, scale: float, decomposed_v: float,
                  model: str = "shell", build: str | None = None) -> dict:
    """Every volume reading of one part, side by side, plus which one the model used.

    Recording them together turns "the masses are wrong" into a testable claim about a
    specific term:

    * ``shell_m3``   the physical estimate, area x gauge; binds on most parts.
    * ``hull_m3``    the whole-part convex hull; over-states volume several-fold, and is
                     what the default model uses as its ceiling.
    * ``coacd_m3``   the decomposition's summed volume; closer to the true volume.
    * ``binds``      which term won the ``min``. This is a size question, not a shape
                     one: `hull` binds when ``s < area*t/hullV``, so it is mostly small
                     objects that land on it.
    * ``area_ratio`` the deduplicated hollowness signal, so a later reader can re-derive
                     `_is_hollow` without re-loading the mesh.

    No implied density is recorded as a verdict: it goes as 1/s, so it is not a
    scale-free quantity.
    """
    try:
        area = float(mesh.area)
        hull_v = mass_model._hull_volume(mesh) * scale ** 3
        shell_v = area * scale ** 2 * mass_model.panel_thickness(material)
        d = mesh.copy()
        d.merge_vertices()
        d.update_faces(d.unique_faces())
        ha = float(d.convex_hull.area)
        # Follow the actual mass model rather than assuming shell, so a hull-model
        # CoACD arm is recorded correctly too.
        if mass_model.volume_branch(model, build) == "hull":   # hull model / solid part
            chosen, binds = hull_v, "hull"
        elif hull_v > 0 and hull_v < shell_v:
            chosen, binds = hull_v, "hull"
        else:
            chosen, binds = shell_v, "shell"
        def sig(x, n=6):
            """Significant figures. These volumes span 1e-9..1e0 m^3, so an absolute
            round() would collapse small parts, and record anything tiny as exactly 0.0,
            which a reader takes for a degenerate hull."""
            return float(f"{float(x):.{n}g}")

        return {
            "shell_m3": sig(shell_v),
            "hull_m3": sig(hull_v),
            "coacd_m3": sig(decomposed_v),
            "binds": binds,
            "coacd_would_bind": bool(decomposed_v > 0 and decomposed_v < shell_v),
            "hull_over_coacd": sig(hull_v / decomposed_v, 4) if decomposed_v > 0 else None,
            "area_ratio": sig(float(d.area) / ha, 4) if ha > 0 else None,
            "scale": sig(float(scale)),
            "chosen_m3": sig(chosen),
        }
    except Exception:                                                 # noqa: BLE001
        return {}


class HullMixin:
    """Hull refinement, CoACD retry and wafer extrusion methods of `Converter` (see
    `build.Converter`)."""

    def _refine_hulls(self, hulls, m, part, static: bool):
        """Re-decompose a part only when the first attempt visibly failed.

        Two failures matter, and both are visible without knowing the right answer:

        * **A filled cavity.** `preprocess_mode="auto"` voxelises the mesh to make it
          manifold, and at CoACD's default resolution a box with an opening (a
          microwave, a cabinet) voxelises to a solid box. The signature is a
          decomposition that came back as one or two hulls filling essentially the whole
          convex hull. The interior is then solid, so nothing fits inside and a leaf
          that swings inward is ejected.
        * **A swallowed handle.** `merge=True` fuses adjacent hulls, and a handle is a
          small protrusion next to a large slab, exactly the pair merging is designed
          to combine. When the protrusion test then finds nothing to grab, the probe
          falls back to pulling on a flat panel face.

        Refining everything would be simpler code and roughly 2-3x the CoACD cost, spent
        mostly on parts that were already fine. So detection first, and only the parts
        that failed pay.
        """
        if not hulls:
            return hulls
        try:
            hull_v = sum(_hull_vol(h) for h in hulls)
            envelope = float(abs(m.convex_hull.volume))
        except Exception:                                             # noqa: BLE001
            return hulls
        if envelope <= 0:
            return hulls
        fill = hull_v / envelope

        # A hollow part whose hulls fill its envelope has lost its cavity: nothing fits
        # inside any more, and a leaf that swings inward is ejected. Recorded, not
        # repaired (see CAVITY_UNRECOVERABLE); measuring it costs one volume sum we have
        # already computed.
        if fill >= CAVITY_FILL_FRAC and _is_hollow(m):
            self.log.cavity_filled.append(
                {"part": part, "fill": round(fill, 4), "hulls": len(hulls)})

        # The retry is never gated on a `Repairs` field: a repair gating it would change
        # two things at once (the pull point and the leaf's decomposition), so its effect
        # could not be attributed. Collider quality is our pipeline's business, not a repair of the
        # source data, so it is held constant across arms.
        want, why = None, ""
        if (not static and self.uses_coacd_colliders
                and len(hulls) > 1 and not _handle_hulls_from(hulls, self._out_sign)):
            want = dict(threshold=self.coacd_threshold / 2.0,
                        max_hulls=self.coacd_max_hulls, merge=False)
            why = "no hull protrudes far enough to grab; retrying unmerged"

        if want is None:
            return hulls
        try:
            refined = meshprep.coacd_parts(
                m, preprocess_mode="auto", mcts_max_depth=meshprep.MCTS_MAX_DEPTH,
                seed=0, budget_s=meshprep.coacd_budget_s(), **want)
        except meshprep.CoacdTimeout as e:
            # The refinement is an optional improvement on hulls we already have, so a
            # timeout here costs nothing but the retry -- unlike the first pass, whose
            # fallback is a cavity-filling convex hull. Kept distinguishable in the
            # notes so the two are never counted as the same event.
            self.notes.append(f"part {part}: adaptive re-decomposition exceeded "
                              f"{e.budget_s:g}s; kept the original hulls")
            return hulls
        except Exception as e:                                        # noqa: BLE001
            self.notes.append(f"part {part}: adaptive re-decomposition failed ({e}); "
                              f"kept the original hulls")
            return hulls
        if not refined:
            return hulls
        # Accept only if the retry achieved what it was for: a hull that protrudes far
        # enough to grab. Hull count or fill are not the goal (with `merge=False` the
        # count almost always rises), and accepting a failed retry pays its cost for
        # nothing.
        found = _handle_hulls_from(refined, self._out_sign)
        new_fill = sum(_hull_vol(h) for h in refined) / envelope
        if not found:
            self.notes.append(
                f"part {part}: adaptive re-decomposition did not improve ({why}; "
                f"{len(refined)} hull(s), still nothing protrudes); kept original")
            return hulls
        self.log.adaptive_refined.append(
            {"part": part, "why": why, "hulls": [len(hulls), len(refined)],
             "fill": [round(fill, 4), round(new_fill, 4)], "protruding": len(found)})
        self.notes.append(
            f"part {part}: re-decomposed adaptively -- {why}; "
            f"{len(hulls)} -> {len(refined)} hulls, {len(found)} now protrude")
        return refined

    @property
    def object_diag_m(self) -> float:
        """The whole object's bbox diagonal in metres, in the frame the model is baked
        into. 0.0 only when the object has no loadable part.

        G7's wafer floor is 0.2 % of this, so the coarse retry cannot decide what to
        retry without it. Computed once over every part the emit loop will reach, not
        accumulated as the loop goes: the loop decides part 0's retry before it has seen
        part 12, and an accumulated diagonal would make the threshold depend on part
        order.

        Approximates G7's measure rather than reproducing it, and not tightly (up to
        ~11.5 % apart). G7 unions the world AABBs of the compiled collision geoms; this
        unions the baked part meshes. `_thicken` extrudes 3 mm past the part bbox, and a
        part whose colliders were all dropped still counts in this union.

        Callers must therefore not treat this as G7's number. `_coacd_retry` multiplies
        it by `TRIGGER_DIAG_MARGIN` so its floor sits above the gate's rather than below.
        """
        if self._obj_diag is None:
            lo = np.full(3, np.inf)
            hi = np.full(3, -np.inf)
            for g in self.groups.values():
                for l in g.links:
                    p = l.mesh_part
                    m = self.mesh(p) if p is not None else None
                    if m is None or not len(m.vertices):
                        continue
                    v = self._bake_v(m.vertices)
                    lo = np.minimum(lo, v.min(axis=0))
                    hi = np.maximum(hi, v.max(axis=0))
            self._obj_diag = (float(np.linalg.norm(hi - lo))
                              if np.isfinite(lo).all() else 0.0)
        return self._obj_diag

    def _survivors(self, hulls) -> tuple[list, int]:
        return survivors(hulls, self.repairs.thicken)

    def _extrude_residual_wafers(self, hulls, part):
        if not self.repairs.thicken or not hulls:
            return hulls
        return extrude_residual_wafers(hulls, part, thicken=True,
                                       object_diag_m=self.object_diag_m, notes=self.notes,
                                       log=self.log.residual_wafers)

    def _coacd_retry(self, hulls, m, part, carcass: bool):
        if not self.repairs.thicken or not hulls:
            return hulls
        return coacd_retry(hulls, m, part, carcass, thicken=True,
                           object_diag_m=self.object_diag_m, notes=self.notes,
                           log=self.log.coacd_retried)


def survivors(hulls, thicken: bool) -> tuple[list, int]:
    """The hulls that will actually reach the model, and how many were degenerate.

    Split out of `_emit_group` so the coarse retry can be judged on the same set G7
    will see.
    Pure: no notes, no counters -- it is called twice on a retried part and the
    caller emits one note for whichever set it keeps.
    """
    out, slivers = [], 0
    for h in hulls:
        if _degenerate(h) is None:
            out.append(h)
            continue
        # A sliver hull is extruded by `thicken`; without it the hull is dropped,
        # which removes collision from part of the asset.
        slivers += 1
        fixed = _thicken(h) if thicken else None
        if fixed is not None:
            out.append(fixed)
    return out, slivers


def extrude_residual_wafers(hulls, part, *, thicken: bool, object_diag_m: float,
                            notes: list, log: list) -> list:
    """`thicken`, residual pass: extrude the wafers the coarse retry could not clear.

    Some wafers survive the coarse retry, and the `_degenerate` trigger cannot see them
    because it reads the axis-aligned box while G7 reads the principal extent.

    Runs after the accept/reject decision, never inside it: folding it into `survivors`
    would drive the retry's `after` count to zero on every part and the acceptance test
    would stop meaning anything.

    The extrusion itself is `_thicken`, unchanged; it clears G7's wafer test on a slab
    in any orientation. Only the trigger differs. The thickness differs too: a flat
    6 mm is a large fraction of the small parts these wafers sit on, so the pass asks
    for twice G7's own floor for this object first and falls back to 6 mm. Either way
    the result is checked against both tests before it is kept, and a hull that clears
    neither is left alone and recorded.
    """
    if not thicken or not hulls:
        return hulls
    diag = object_diag_m * TRIGGER_DIAG_MARGIN
    floor = max(WAFER_HARD_FLOOR_M, min(MIN_HULL_THICKNESS_M,
                                        WAFER_REL_FRAC * diag))
    out, fixed, failed = [], 0, 0
    for h in hulls:
        if _wafer_hulls([h], diag) == 0:
            out.append(h)
            continue
        got = None
        for t in (2.0 * floor, 6e-3):
            cand = _thicken(h, t=t)
            if (cand is not None and _degenerate(cand) is None
                    and _wafer_hulls([cand], diag) == 0):
                got = cand
                break
        if got is None:
            failed += 1
            out.append(h)
        else:
            fixed += 1
            out.append(got)
    if fixed or failed:
        log.append(
            {"part": part, "extruded": fixed, "unfixable": failed,
             "floor_mm": round(floor * 1000, 4)})
        notes.append(
            f"part {part}: thicken residual pass extruded {fixed} wafer(s) the axis-aligned trigger "
            f"could not see"
            + (f"; {failed} could not be cleared" if failed else ""))
    return out


def coacd_retry(hulls, m, part, carcass: bool, *, thicken: bool,
                object_diag_m: float, notes: list, log: list) -> list:
    """`thicken`, coarse retry: re-decompose one part at the coarse profile, but only if
    the default profile left a wafer on it, and keep the result only if it removed them.

    The targeted form of fatter colliders: coarse everywhere makes leaf-into-carcass
    penetration worse (see `COACD_THRESHOLD_COARSE`). The cost of a fat collider is paid
    by big parts jamming against each other; the benefit is on small parts. Triggering
    on the wafer keeps the two apart without a size cut.

    Two acceptance conditions, both necessary:

    * **no wafers left.** A retry that changes the decomposition without clearing the
      wafers is pure cost, and a coarser threshold does not always reduce them --
      `merge=True` can fuse two fat hulls into one flatter one.
    * **the cavity must not refill.** A coarse profile on a hollow part returns it as
      a filled block, which is the jam this repair must not cause. The test is
      `CAVITY_FILL_FRAC`, the same one `_refine_hulls` uses, and it rejects only a
      crossing: a part already at or above the fill fraction was not made
      worse by the retry and is not held against it.

    Both conditions and the counts either side go into ``log`` whether the
    retry is kept or dropped, so "fired and did not help" stays separable from
    "never fired".
    """
    # The trigger below counts wafers after the axis-aligned `_degenerate` trigger has
    # cleared its own; both run under the one `thicken` flag.
    if not thicken or not hulls:
        return hulls
    diag = object_diag_m * TRIGGER_DIAG_MARGIN
    # On the survivors, not on the raw decomposition. `thicken` extrudes every
    # axis-aligned-thin hull into a 6 mm slab, so counting before that filter would
    # fire the retry on wafers that are already repaired.
    survivors_fine = survivors(hulls, thicken)[0]
    before = _wafer_hulls(survivors_fine, diag)
    if not before:
        return hulls
    try:
        coarse = meshprep.coacd_parts(
            m, threshold=COACD_THRESHOLD_COARSE,
            max_hulls=COACD_MAX_HULLS_COARSE,
            preprocess_mode="auto",
            preprocess_resolution=COACD_PREPROC_RES_COARSE,
            mcts_max_depth=meshprep.MCTS_MAX_DEPTH, merge=True, seed=0,
            budget_s=meshprep.coacd_budget_s())
    except meshprep.CoacdTimeout as e:
        # Like `_refine_hulls`, this retry is an improvement on hulls we already
        # have, so a timeout costs only the retry -- unlike the first pass, whose
        # fallback is a cavity-filling convex hull. Kept distinguishable in the
        # notes so the two are never counted as the same event.
        notes.append(f"part {part}: thicken coarse retry exceeded {e.budget_s:g}s; "
                          f"kept the fine hulls ({before} wafer(s) remain)")
        return hulls
    except Exception as e:                                        # noqa: BLE001
        notes.append(f"part {part}: thicken coarse retry failed ({e}); "
                          f"kept the fine hulls ({before} wafer(s) remain)")
        return hulls
    if not coarse:
        return hulls

    survivors_coarse = survivors(coarse, thicken)[0]
    after = _wafer_hulls(survivors_coarse, diag)
    fill_old = fill_new = None
    try:
        envelope = float(abs(m.convex_hull.volume))
        if envelope > 0:
            # On the survivors, like the wafer counts. `thicken` extrudes wafers into
            # 6 mm slabs, so measuring the raw decomposition would understate the fill
            # and could miss a real crossing of `CAVITY_FILL_FRAC`.
            fill_old = sum(float(abs(h.convex_hull.volume))
                           for h in survivors_fine) / envelope
            fill_new = sum(float(abs(h.convex_hull.volume))
                           for h in survivors_coarse) / envelope
    except Exception:                                             # noqa: BLE001
        pass
    # `None` here is "the volumes could not be computed", not "fill 0" -- so the
    # refill guard abstains rather than silently passing an unmeasured part.
    refilled = (fill_old is not None and fill_new is not None
                and fill_new >= CAVITY_FILL_FRAC > fill_old)
    # `after == 0`, not `after < before`. G7 fails on any surviving wafer
    # (`passed = not orphaned and not thin and not dup`), so a 5 -> 4 retry buys the
    # coarse collider and changes no verdict.
    accepted = bool(after == 0 and not refilled)
    try:
        part_diag = float(np.linalg.norm(np.asarray(m.extents, float)))
    except Exception:                                             # noqa: BLE001
        part_diag = None
    rec = {
        "part": part,
        "carcass": bool(carcass),
        # Both the object diagonal and the trigger's inflated one
        # (x `TRIGGER_DIAG_MARGIN`), so the margin is visible in the record rather than
        # looking like a disagreement with the gate's `object_diagonal_m`.
        "object_diag_m": round(object_diag_m, 4),
        "trigger_diag_m": round(diag, 4),
        "trigger_diag_margin": TRIGGER_DIAG_MARGIN,
        # The part's own size. The targeting argument is that slivers live on small
        # parts and jamming on big ones, so a run where the retry fires on large parts
        # contradicts its own premise; this field shows it.
        "part_diag_m": None if part_diag is None else round(part_diag, 4),
        "wafers": [before, after],
        "hulls": [len(hulls), len(coarse)],
        "fill": [None if fill_old is None else round(fill_old, 4),
                 None if fill_new is None else round(fill_new, 4)],
        "accepted": accepted,
        "rejected_because": ("" if accepted
                             else "cavity refilled" if refilled
                             else "wafers remain" if after
                             else "no fewer wafers"),
    }
    log.append(rec)
    if not accepted:
        notes.append(
            f"part {part}: thicken coarse retry rejected ({rec['rejected_because']}); "
            f"wafers {before} -> {after}, hulls {len(hulls)} -> {len(coarse)}")
        return hulls
    notes.append(
        f"part {part}: thicken coarse retry kept -- wafers {before} -> {after}, "
        f"hulls {len(hulls)} -> {len(coarse)}")
    return coarse
