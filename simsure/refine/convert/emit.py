"""`EmitMixin`: emit one body group (geoms, colliders, mass) and part-name labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from simsure.refine import colliders, mass_model, meshprep
from simsure.refine.convert.roles import MASS_MODEL, MIN_MASS_KG
from simsure.refine.convert.hulls import _degenerate, _thicken, _volume_terms


class EmitMixin:
    """EmitMixin methods of `Converter` (see `build.Converter`)."""

    def _labels_from_names(self, by_name: dict) -> dict:
        """``{label: value}`` from a prior's per-part answers keyed by human part name;
        an unmatched name passes through as its own key. Every label of a repeated
        name gets the answer (how a part is made / what it is made of)."""
        labels = self._name_labels()
        if not labels:
            # Artiverse builds `meta` without a part list; the prompt's names are
            # the `part_meta` names there
            for lab, pm in sorted((getattr(self, "part_meta", None) or {}).items()):
                if pm.get("name"):
                    labels.setdefault(str(pm["name"]).strip().lower(), []).append(
                        str(lab))
        out: dict = {}
        for k, v in by_name.items():
            for lab in labels.get(str(k).strip().lower()) or [str(k).strip()]:
                out[lab] = v
        return out

    def _name_lookup(self) -> dict:
        """`{lowercased human part name: "label"}`.

        `getattr`: the prior can be read from a Converter whose `meta` has not been
        set yet (and the tests build bare instances). No meta means no translation
        table, which degrades to "keys pass through", never to a crash.

        Last of the matching labels, kept for the single-label case and for callers
        that want one answer. Everything that must handle a repeated name goes through
        :meth:`_name_labels`.
        """
        return {k: v[-1] for k, v in self._name_labels().items()}

    def _name_labels(self) -> dict[str, list[str]]:
        """`{lowercased human part name: [every matching "label", in their order]}`.

        A repeated part name is an ambiguous answer, not a broken one. The prior answers
        `handle.part` and `size.parts[].mass_kg` by human name, and many objects repeat
        names ("Drawer" on a three-drawer dresser). Collapsing to one label would price
        an arbitrary drawer and leave the others on the geometric estimate.

        Keeping every candidate lets each consumer resolve by what its answer means:

        * a per-part **mass** for "Button" applies to every button (the same part
          answered once), so `_to_labels` fans the value out (below);

        `getattr`: the prior can be read from a Converter whose `meta` is not set yet
        (the tests build bare instances). No meta means no translation table, which
        degrades to "keys pass through", never to a crash.
        """
        meta = getattr(self, "meta", None) or {}
        out: dict[str, list[str]] = {}
        for pt in (meta.get("parts") or []):
            if not isinstance(pt, dict) or not pt.get("name") or pt.get("label") is None:
                continue
            out.setdefault(str(pt.get("name")).strip().lower(), []).append(
                str(pt.get("label")))
        self._prior_name_collisions = {k: len(v) for k, v in out.items() if len(v) > 1}
        return out

    def _to_labels(self, by_name: dict) -> dict:
        """Re-key a prior's parts from human names to `str(label)`, fanning out.

        A name matching several parts gives its value to all of them: the answer is a
        per-part mass for a part the annotation happens to name more than once, and ten
        identical buttons weigh what one button weighs. Pricing one arbitrary button and
        leaving nine on the geometric estimate would be a silently mixed reading.

        Accepts either key: a label passes straight through, so a hand-written prior
        that already uses ids still works.
        """
        labels = self._name_labels()
        out, fanout = {}, {}
        for k, v in (by_name or {}).items():
            key = str(k).strip()
            hits = labels.get(key.lower())
            if not hits:
                out[key] = v                 # already a label, or names nothing here
                continue
            for lab in hits:
                out[lab] = v
            if len(hits) > 1:
                fanout[key] = len(hits)
        self._prior_name_fanout = fanout
        return out

    def _emit_group(self, grp: str, mesh_dir: Path, static: bool,
                    record_mass: bool = False, is_carcass: bool = False) -> list[str]:
        """Emit one group's geoms.

        ``is_carcass`` is not ``static``: `run_rigid` emits every group with
        ``static=True``. Only the articulated path passes ``is_carcass=True``; it is
        recorded on a CoACD timeout and a coarse retry.
        """
        geoms: list[str] = []
        mass = 0.0
        emitted = 0
        for l in self.groups[grp].links:
            p = l.mesh_part
            if p is None or self.mesh(p) is None:
                continue
            m = self._bake(self.mesh(p))
            emitted += 1
            is_handle = p in self.handle_parts and not static
            g = f"p{p}"

            # Some PhysXVerse parts are single flat quads (e.g. a shelf with 4 vertices
            # and 0.000 mm thickness). MuJoCo cannot compile such a mesh at all, so the
            # whole model is unloadable. Without `thicken` the part is lost; with it the
            # part becomes the slab it was meant to be.
            bad = _degenerate(m)
            if bad:
                rec = {"part": p, "name": self.part_meta.get(p, {}).get("name"), "why": bad}
                if self.repairs.thicken:
                    fixed = _thicken(m)
                    if fixed is not None:
                        rec["repair"] = "extruded to a 6 mm slab"
                        self.log.degenerate_parts.append(rec)
                        self.notes.append(f"part {p} ({rec['name']}) {bad} -> extruded to a slab")
                        m = fixed
                    else:
                        rec["repair"] = "unrepairable; dropped"
                        self.log.degenerate_parts.append(rec)
                        self.notes.append(f"part {p} ({rec['name']}) {bad} -> unrepairable, dropped")
                        continue
                else:
                    rec["repair"] = "dropped (unloadable as shipped)"
                    self.log.degenerate_parts.append(rec)
                    self.notes.append(f"part {p} ({rec['name']}) {bad} -> dropped; MuJoCo cannot load it")
                    continue

            if self.visual_as_collider:
                # visual mesh is the collider. Group 2 keeps the collision viewer's contract
                # (2 = visual, 3 = what MuJoCo actually contacts).
                name = "handle_bar" if is_handle and self.handle_geom_name is None else g
                if name == "handle_bar":
                    self.handle_geom_name = name
                m.export(mesh_dir / f"{name}.obj")
                self.assets.append(f'    <mesh name="{name}" file="{name}.obj"/>')
                # Give the geom its derived mass and let MuJoCo compute the inertia
                # tensor from the shape.
                mat_t, rho_t, rho_fb = self._density_spec(p, static, is_handle)
                pm = mass_model.part_mass(
                    self.mesh(p), mat_t, rho_t, self.s,
                    fallback_density=rho_fb, model=MASS_MODEL,
                    build=self._part_build(p, mat_t, record=True))
                # the prior's part mass (where the source has no density), then the
                # floor; a declared total is imposed on the finished model
                pm = max(self._prior_mass(p, pm), MIN_MASS_KG)
                mass += pm
                mattr = f' mass="{pm:.6g}"'
                # The source's baked atlas if the part carries usable UVs, else flat grey.
                tex = self.texture_for(p, mesh_dir)
                look = f'material="{tex}"' if tex else 'rgba="0.75 0.72 0.68 1"'
                geoms.append(
                    f'<geom name="{name}" type="mesh" mesh="{name}" {look} '
                    f'group="2"{mattr}{self._friction_attr(p, static, is_handle)}/>'
                )
                # MuJoCo renders the full mesh but collides with its convex hull, so a
                # plain render of this arm would imply an accuracy it does not have.
                # Emit the hull explicitly as a viz-only geom (no contact, no mass) so
                # the collision render shows the real proxy -- inflation and all.
                try:
                    hull = m.convex_hull
                    hn = f"{name}_hull"
                    hull.export(mesh_dir / f"{hn}.obj")
                    self.assets.append(f'    <mesh name="{hn}" file="{hn}.obj"/>')
                    geoms.append(
                        f'<geom name="{hn}" type="mesh" mesh="{hn}" group="3" rgba="0.2 0.6 0.9 0.35" '
                        f'contype="0" conaffinity="0" density="0"/>'
                    )
                    self.hull_count += 1
                except Exception as e:
                    self.notes.append(f"hull viz geom failed for part {p}: {e}")
                continue

            # CoACD goes through meshprep, not coacd.run_coacd directly: that buys the
            # shape memo (a repeated drawer front is decomposed once, not once per copy)
            # and mcts_max_depth=2, ~1.75x faster at unchanged fidelity.

            if self.prim_colliders and (boxes := colliders.prim_boxes(
                    m, min_side=max(colliders.PRIM_MIN_SIDE,
                                    colliders.PRIM_MIN_SIDE_REL * self.object_diag_m),
                    inset=0.0 if static else colliders.PRIM_LEAF_INSET)) is not None:
                hms, slivers = self._survivors(boxes)
                self.log.prim_parts.append({"part": p, "boxes": len(hms)})
            else:
                if self.prim_colliders:
                    self.log.prim_parts.append({"part": p, "boxes": None, "kept": "coacd"})
                try:
                    coacd_hulls = meshprep.coacd_parts(
                        m,
                        threshold=self.coacd_threshold, max_hulls=self.coacd_max_hulls,
                        preprocess_mode="auto", mcts_max_depth=meshprep.MCTS_MAX_DEPTH,
                        merge=True, seed=0, budget_s=meshprep.coacd_budget_s())
                except (meshprep.CoacdTimeout, meshprep.CoacdCrash) as e:
                    # GSD, not `m.convex_hull`: a single hull fills the cavity and holds
                    # the leaf shut on most articulated objects. GSD keeps any cavity
                    # thicker than ~eps and has no wall-clock budget.
                    # A crash (CoACD segfault) is the same event: no hulls, so GSD.
                    # It is listed with the timeouts, `crash_exit` telling them apart.
                    coacd_hulls = colliders.gsd_hulls(m, max_hulls=self.gsd_max_hulls)
                    crash = isinstance(e, meshprep.CoacdCrash)
                    rec = {"part": p, "budget_s": None if crash else e.budget_s,
                           "carcass": bool(is_carcass),
                           "verts": int(len(m.vertices)), "faces": int(len(m.faces)),
                           "fallback": "gsd", "gsd_hulls": len(coacd_hulls)}
                    if crash:
                        rec["crash_exit"] = e.returncode
                    self.log.coacd_timeouts.append(rec)
                    why = (f"crashed (exit {e.returncode})" if crash
                           else f"exceeded {e.budget_s:g}s")
                    self.notes.append(f"part {p}: CoACD {why}; "
                                      f"GSD gave {len(coacd_hulls)} hulls")
                coacd_hulls = self._refine_hulls(coacd_hulls, m, p, static)
                # After `_refine_hulls`, never before: the coarse retry is triggered by
                # what G7 will actually see, and the adaptive pass can both create and
                # remove wafers.
                coacd_hulls = self._coacd_retry(coacd_hulls, m, p, is_carcass)
                hms, slivers = self._survivors(coacd_hulls)
                # The residual pass, on the survivors and after the retry has been judged:
                # whatever the re-decomposition could not clear gets extruded along its
                # principal thin axis, which the axis-aligned trigger cannot see.
                hms = self._extrude_residual_wafers(hms, p)
            m.export(mesh_dir / f"{g}_vis.obj")
            self.assets.append(f'    <mesh name="{g}_vis" file="{g}_vis.obj"/>')
            _tex = self.texture_for(p, mesh_dir)
            _vis_look = f'material="{_tex}"' if _tex else 'rgba="0.75 0.72 0.68 1"'
            geoms.append(
                # inert visual: contype=0 and conaffinity=0, so no per-geom check
                # (G3) reads it as a collider.
                f'<geom name="{g}_vis" type="mesh" mesh="{g}_vis" {_vis_look} '
                f'contype="0" conaffinity="0" group="2" density="0"/>'
            )
            rho = self.density_of(p)
            if slivers:
                self.notes.append(
                    f"part {p}: {slivers} degenerate CoACD hull(s) "
                    f"{'thickened' if self.repairs.thicken else 'dropped'}")
            if not hms:
                self.notes.append(f"part {p}: every CoACD hull degenerate; part left non-collidable")

            # the whole part is the handle
            handle_idx: list[int] = list(range(len(hms))) if is_handle else []

            # the opener's grasp PCA keys on geoms named handle_*; the largest such
            # hull must be `handle_bar` -- that name is the handle_geom contract
            prime = -1
            if handle_idx:
                prime = max(handle_idx, key=lambda i: float(np.linalg.norm(hms[i].extents)))

            # The mass model owns the part's total; hull volume only decides how it is
            # spread across the hulls, so the inertia tensor still follows the geometry.
            # (Letting MuJoCo integrate `density=rho` over the solid hulls would be the
            # solid-volume model, far less accurate than the shell model, and would make
            # the collider rung change mass too.)
            hull_vols = [float(abs(hm.convex_hull.volume)) for hm in hms]
            vol_total = sum(hull_vols)
            part_mass = None
            if vol_total > 0:
                mat_t, rho_t, rho_fb = self._density_spec(p, static, is_handle)
                part_mass = mass_model.part_mass(
                    self.mesh(p), mat_t, rho_t,
                    self.s, fallback_density=rho_fb, model=MASS_MODEL,
                    build=self._part_build(p, mat_t, record=True))
                # `_volume_terms` is a recorded diagnostic with no repair attached; every
                # term is already computed, so it costs nothing. vol_total is already
                # m^3: `hms` come from CoACD on `self._bake(...)`, and `_bake` multiplies
                # by self.s.
                vt = _volume_terms(self.mesh(p), mat_t, self.s,
                                   vol_total, model=MASS_MODEL,
                                   build=self._part_build(p, mat_t))
                if vt:
                    vt["part"] = p
                    self.log.volume_terms.append(vt)

                part_mass = self._prior_mass(p, part_mass)

            for k, hm in enumerate(hms):
                if k in handle_idx:
                    # `handle_bar` is a contract name and there can be only one: a second
                    # part with handle hulls claiming it again makes MuJoCo reject the
                    # whole model ("repeated name 'handle_bar' in mesh").
                    claim = k == prime and self.handle_geom_name is None
                    hn = "handle_bar" if claim else f"handle_col_{p}_{k}"
                    if claim:
                        self.handle_geom_name = hn
                else:
                    hn = f"{g}_c{k}"
                hm.export(mesh_dir / f"{hn}.obj")
                self.assets.append(f'    <mesh name="{hn}" file="{hn}.obj"/>')
                if part_mass is not None:
                    hm_mass = max(part_mass * hull_vols[k] / vol_total, MIN_MASS_KG)
                    mattr = f'mass="{hm_mass:.6g}"'
                    mass += hm_mass
                else:
                    mattr = f'density="{rho:.6g}"'
                    mass += hull_vols[k] * rho
                geoms.append(
                    f'<geom name="{hn}" type="mesh" mesh="{hn}" group="3" rgba="0.2 0.6 0.9 0.35" '
                    f'{mattr}{self._friction_attr(p, static, is_handle)} solref="0.02 1"/>'
                )
                self.hull_count += 1

        self.group_links[grp] = self.group_links.get(grp, 0) + emitted
        # No mass clamp, on any of these paths: a clamp would report our bound, not the
        # source's density. If rho x volume says 3,650 kg for an oven, that is the
        # finding; M2's plausibility band judges it.
        #
        # Record every group, static or not: `leaf_mass_frac = group_mass[leaf] /
        # sum(group_mass)` needs the carcass groups too.
        if mass > 0:
            self.group_mass[grp] = mass
        return geoms
