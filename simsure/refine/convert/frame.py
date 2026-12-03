"""`FrameMixin`: up axis, metric scale and the declared-size fit."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import trimesh

from simsure.refine.convert.roles import (
    DEPTH_MAX_ASPECT, DEPTH_MIN_OBJECT_M, DEPTH_PANEL_THIN, DEPTH_SLIDE_ALIGN,
    FALLBACK_SCALE_M_PER_UNIT, SCALE_ASPECT_ERR, SCALE_LONGEST_MARGIN,
    SIDEWAYS_SLIDE_CATEGORIES, _UNSET, extent_m_from_meta,
)
from simsure.refine.convert.mass import _load_prior


class FrameMixin:
    """FrameMixin methods of `Converter` (see `build.Converter`)."""

    # ---- frame: +Y is up, and the declaration is only a scale ----------
    def _declared_dims(self) -> tuple[float, float, float] | None:
        """The source's declared ``W*D*H`` in metres, or None when it cannot be read.

        Returns None rather than raising: a missing declaration costs the asset its
        metric scale, not the whole build.
        """
        raw = self.meta.get("dimension")
        try:
            parts = [float(x) / 100.0 for x in re.split(r"[*x\u00d7]", str(raw).strip())]
        except (TypeError, ValueError):
            return None
        if len(parts) != 3 or not all(np.isfinite(parts)) or min(parts) <= 0:
            return None
        return parts[0], parts[1], parts[2]

    @staticmethod
    def _declared_residual(ext, dims, s: float) -> float | None:
        """How well ``s * extents`` reproduces the declared W*D*H, ignoring which
        axis is which.

        Sorting both triples first removes the axis, so this says only whether the
        object has the declared size. `aspect_err` answers the separate axis question.

        Mean relative error over the three sorted pairs. 0 = the declaration and the
        mesh agree up to a permutation; large = the declaration is a different object.
        """
        if not dims:
            return None
        d = np.sort(np.asarray(dims, float))[::-1]
        e = np.sort(np.asarray(ext, float))[::-1] * float(s)
        return float(np.mean(np.abs(e - d) / np.maximum(d, 1e-9)))

    @staticmethod
    def _log_fit(ext, dims, s: float) -> float:
        """Mean |log(s*ext / declared)| over the sorted pairs (axis-free, symmetric)."""
        e = np.sort(np.asarray(ext, float))[::-1] * float(s)
        d = np.sort(np.asarray(dims, float))[::-1]
        return float(np.mean(np.abs(np.log(np.maximum(e, 1e-12) / np.maximum(d, 1e-12)))))

    @classmethod
    def _declared_scale(cls, ext, dims) -> dict:
        """The scale rule for a declared ``W*D*H`` (see `SCALE_LONGEST_MARGIN`).

        Returns ``{"s", "rule", "aspect_err", "s_height", "s_longest", "fit_height",
        "fit_longest"}``. `aspect_err` is the Y-up residual at the height scale and is
        the first half of the trigger for the longest rule.
        """
        W, D, H = dims
        ext = np.asarray(ext, float)
        s_h = H / max(ext[1], 1e-9)
        s_l = max(dims) / max(float(ext.max()), 1e-9)
        # pairs the shallower horizontal with D -- see the note at `aspect_err` below
        shallow = min((0, 2), key=lambda i: ext[i])
        broad = 2 - shallow
        err = (abs(ext[shallow] * s_h - D) / max(D, 1e-9)
               + abs(ext[broad] * s_h - W) / max(W, 1e-9)) / 2
        f_h, f_l = cls._log_fit(ext, dims, s_h), cls._log_fit(ext, dims, s_l)
        longest = err > SCALE_ASPECT_ERR and f_l < f_h - SCALE_LONGEST_MARGIN
        return {"s": s_l if longest else s_h, "rule": "longest" if longest else "height",
                "aspect_err": float(err), "s_height": float(s_h), "s_longest": float(s_l),
                "fit_height": f_h, "fit_longest": f_l}

    def compute_frame(self) -> tuple[np.ndarray, float, int]:
        """Rotation to our world frame + metres-per-unit.

        World convention the rest of the stack assumes: Z up, and the object's depth
        along X so its front faces the robot at -X. Placement decides the 180-degree
        flip by comparing handle-vs-centre X, so an object whose depth ran along Y
        could never be oriented.

        The up axis is +Y, always (the glTF convention). Choosing it by matching the
        declared ``W*D*H`` is a coin flip whenever two declared extents are close, and a
        wrong up axis lays the object on its side. So the declaration sets only the
        absolute size, never the up axis.

        Depth is a drawer's slide axis when the object has one (majority over drawer
        slides; see `DEPTH_SLIDE_ALIGN`), else the shallower of the two remaining axes.
        Either way it goes to X, the world convention the rest of the stack assumes
        (the front faces -X). `_axes["depth_from"]` says which rule decided.
        """
        pts = [self.mesh(l.mesh_part).vertices for l in self.links.values()
               if l.mesh_part is not None and self.mesh(l.mesh_part) is not None]
        self._allv = np.vstack(pts)
        ext = self._allv.max(0) - self._allv.min(0)

        up = 1                                    # +Y, unconditionally
        dims = self._declared_dims()
        prior_h = self._prior_height_m()
        # Precedence (one scale, decided here, never revised later):
        #   1. declared W*D*H -> the height rule, or the longest rule when the height
        #      reading disagrees badly with the declaration (`_declared_scale`);
        #   2. no parseable declaration -> the VLM prior height;
        #   3. neither -> FALLBACK_SCALE_M_PER_UNIT.
        # The prior never rescales a declared object, under either rule; it is only
        # recorded beside the chosen height so the disagreement can be measured.
        scale = None
        if dims:
            W, D, H = dims
            scale = self._declared_scale(ext, dims)
            s = scale["s"]
            scale_source = ("declared_longest" if scale["rule"] == "longest"
                            else "declared_height")
            if scale["rule"] == "longest":
                self.notes.append(
                    f"declared dimension {self.meta.get('dimension')!r} disagrees with the "
                    f"mesh under the height rule ({scale['aspect_err']*100:.0f}% aspect "
                    f"error); scaled longest side to longest extent instead "
                    f"({scale['s_longest'] / scale['s_height']:.2f}x the height scale)")
            # The declaration wins when there is one: a VLM height is an estimate
            # and the declaration is source data. The disagreement is recorded so
            # it can be measured.
            if prior_h:
                built_h = float(ext[up] * s)
                self.log.vlm_size = {"used": False, "declared_h_m": round(float(H), 4),
                                 "built_h_m": round(built_h, 4),
                                 "prior_h_m": round(float(prior_h), 4),
                                 "ratio": round(float(prior_h) / max(float(H), 1e-9), 4),
                                 "ratio_built": round(float(prior_h) / max(built_h, 1e-9), 4)}
        elif prior_h:
            # No parseable dimension: without the prior this asset would be scaled by
            # a fixed constant and be non-metric. Mass goes as ~s^2 (`part_volume` is
            # `min(area*s^2*t, hull*s^3)` and the shell term usually binds), so a
            # non-metric scale gives a meaningless mass. The prior makes it metric.
            W = D = None
            H = float(prior_h)
            s = H / max(ext[up], 1e-9)
            scale_source = "vlm_prior_height"
            self.log.vlm_size = {"used": True, "declared_h_m": None,
                             "prior_h_m": round(H, 4),
                             "ratio": round(s / FALLBACK_SCALE_M_PER_UNIT, 4)}
            self.notes.append(
                f"declared dimension {self.meta.get('dimension')!r} is unparseable; "
                f"vlm_prior height {H:g} m used for the metric scale")
        else:
            # Degrade, do not fail. The build is non-metric and says so.
            W = D = H = None
            s = FALLBACK_SCALE_M_PER_UNIT
            scale_source = "raw_extent"
            self.notes.append(
                f"declared dimension {self.meta.get('dimension')!r} is unparseable; "
                f"scaled at {s:g} m per mesh unit (raw extent) -- this asset's SIZE is "
                f"not metric and M1 should be read accordingly")

        rest = [i for i in (0, 1, 2) if i != up]
        # Depth from a drawer when there is one. "The shallower horizontal" is a coin
        # flip on near-square objects (washers, dishwashers, fridges). A drawer slides
        # along depth by definition, so its axis wins when present.
        depth_votes = self._drawer_slide_votes(up, rest, s)
        top = depth_votes.most_common(2)
        if top and (len(top) == 1 or top[0][1] > top[1][1]):
            depth, depth_from = top[0][0], "slide"
        else:                                    # no drawer, or a tie
            depth, depth_from = min(rest, key=lambda i: ext[i]), "shallower"
        width = next(i for i in rest if i != depth)
        e = np.eye(3)
        R = np.array([e[depth], e[width], e[up]])  # rows: depth->X, width->Y, up->Z
        if np.linalg.det(R) < 0:
            R[1] = -R[1]                           # keep it a proper rotation

        # `aspect_err` is the residual of the Y-up reading: how far the declared W and D
        # are from the two non-up extents once height has been made exact. A large value
        # is the transposed-declaration class (a 170 cm person declared 25 cm tall), where
        # Y-up is right and the annotation is wrong. It is not a gate; it feeds the
        # `scale_convention` caveat rate.
        # Paired on the shallower horizontal, not on `depth`: the declared D is "the
        # shallower one" by the sources' own convention, and pairing it with a
        # drawer-chosen depth invents a mismatch on a perfect declaration.
        # Always at the height scale, whichever rule set `s`: it is the trigger of the
        # longest rule (`_declared_scale`).
        err = None if not dims else scale["aspect_err"]
        if err is not None and err > SCALE_ASPECT_ERR and scale["rule"] == "height":
            self.notes.append(
                f"declared dimension disagrees with mesh aspect ({err*100:.0f}% mean error after "
                f"uniform height scale); scaled by height anyway (the longest-side fit "
                f"was not better by {SCALE_LONGEST_MARGIN})"
            )
        self._axes = {
            "up": "XYZ"[up], "depth": "XYZ"[depth], "width": "XYZ"[width],
            # `slide` = a drawer's axis; `shallower` = the fallback. The export reads
            # this to tell a measured front from a guessed one.
            "depth_from": depth_from,
            "depth_slide_votes": {"XYZ"[k]: n for k, n in sorted(depth_votes.items())},
            "aspect_err": None if err is None else round(float(err), 3),
            # Which definition of `aspect_err` this record holds, so a reader can tell
            # records with different conventions apart.
            "aspect_err_kind": "yup_residual",
            "frame_rule": "gltf_yup",
            # the axis-free scale fit -- see `_declared_residual`. A separate field
            # because it answers a different question from `aspect_err`.
            "declared_residual": (None if not dims else
                                  round(self._declared_residual(ext, dims, s), 3)),
            "scale_source": scale_source,
            # which declared-dimension rule set the scale, and both candidates
            # (metres per mesh unit) with their sorted log fits. None = no declaration.
            "scale_rule": None if scale is None else scale["rule"],
            "scale_candidates": None if scale is None else {
                k: round(scale[k], 6) for k in
                ("s_height", "s_longest", "fit_height", "fit_longest")},
            # The declared H is often the smallest of the three even for things that
            # stand up (a person declared 45*20*10). Recorded only: Y-up ignores it and
            # only the scale is affected.
            "declared_h_smallest": (None if not dims else bool(H < min(W, D) * 0.999)),
            "up_decided_by": "gltf_convention",
        }
        self._frame_decided_by = "gltf_convention"
        return R, s, up

    def _drawer_slide_votes(self, up: int, rest: list[int], s: float) -> Counter:
        """Source-frame axis index -> how many drawer slides run along it. Empty when
        the object has none (see `DEPTH_SLIDE_ALIGN` for what counts as a drawer).
        ``s`` is metres per mesh unit, for `DEPTH_MIN_OBJECT_M`."""
        votes: Counter = Counter()
        said = " ".join(str(self.meta.get(k) or "") for k in
                        ("category", "object_name")).lower()
        if any(w in said for w in SIDEWAYS_SLIDE_CATEGORIES):
            return votes
        allv = self._allv
        obj_ext = allv.max(0) - allv.min(0)
        if float(obj_ext.max()) * float(s) < DEPTH_MIN_OBJECT_M:
            return votes                         # hand-held: no front to find
        for j in self.joints:
            if j.type != "prismatic" or j.axis is None:
                continue
            a = np.abs(np.asarray(j.axis, float))
            a = a / max(float(np.linalg.norm(a)), 1e-12)
            k = int(np.argmax(a))
            if k == up or a[k] < DEPTH_SLIDE_ALIGN:
                continue                         # vertical or skewed: abstains
            vs = [self.mesh(p).vertices for p in self._subtree_parts(j.child)
                  if self.mesh(p) is not None]
            if not vs:
                continue
            v = np.vstack(vs)
            perp = next(i for i in rest if i != k)
            if obj_ext[k] > DEPTH_MAX_ASPECT * obj_ext[perp]:
                continue                         # slides to the end of a long object
            frac = float((v.max(0) - v.min(0))[perp] / max(obj_ext[perp], 1e-12))
            if frac <= DEPTH_PANEL_THIN:
                continue                         # a sliding panel, not a drawer
            votes[k] += 1
        return votes

    def _object_extent_m(self) -> float | None:
        """The object's longest side in metres, from the source's declared `dimension`.

        `getattr`: the extent is consulted from `joint_spec`, which some callers
        reach on a partially built converter.
        """
        return extent_m_from_meta(getattr(self, "meta", None))

    def _bake_v(self, v) -> np.ndarray:
        return (self.R @ np.asarray(v).T).T * self.s

    def _bake(self, m: trimesh.Trimesh) -> trimesh.Trimesh:
        out = m.copy()
        out.vertices = (self.R @ np.asarray(out.vertices).T).T * self.s
        return out

    def _prior_height_m(self) -> float | None:
        """The VLM prior's overall height in metres, or ``None``.

        Read through `priors.reader.height_of`, never by walking the JSON here, so the
        record layout is known in one place only.
        """
        # On every arm. It scales only an object with no parseable declared size
        # (`compute_frame`'s precedence).
        if self._prior_height_cache is _UNSET:
            from simsure.priors import reader as _op
            raw = self._prior_arg
            if raw is None:
                raw, _problem = _load_prior(self.prior_dir)
            self._prior_height_cache = _op.height_of(raw)
        return self._prior_height_cache
