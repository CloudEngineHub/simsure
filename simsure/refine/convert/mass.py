"""`MassMixin`: declared and prior masses, densities, materials, friction attrs."""
from __future__ import annotations

import json
import re

import numpy as np

from simsure.core import materials
from simsure.refine import mass_model
from simsure.refine.convert.roles import DEFAULT_DENSITY, MASS_MODEL
from simsure.core.fileio import atomic_write
from simsure.refine.convert.mjcf_edit import GEOM_PRIORITY, _scale_masses


def _load_prior(asset_dir) -> tuple[dict, str]:
    """`(raw prior, problem)`, or `({}, "")` when there is none.

    A malformed prior is an abstention, not a crash: the same rule the VLM client
    applies to a malformed answer.

    The problem string is returned rather than swallowed, because an unreadable prior
    and an absent one produce the identical `{}` and only a note tells them apart.
    """
    from pathlib import Path as _P
    from simsure.refine.convert.build import Converter   # build imports this module
    f = _P(asset_dir) / Converter.PRIOR_FILE
    try:
        return (json.loads(f.read_text()) if f.exists() else {}), ""
    except (OSError, ValueError) as e:
        return {}, f"vlm_prior: prior unreadable ({type(e).__name__}); ignored"


def _prior_part_masses(raw: dict | None) -> dict:
    """`{part key: {"mass_kg": ...}}` from a prior, whatever shape it is in.

    Delegates to `priors.reader.part_masses_of` so the reader cannot drift from the
    writer; the flat top-level `parts` form is still accepted because a hand-written
    prior is a legitimate input.
    """
    if not raw:
        return {}
    out: dict = {}
    try:
        from simsure.priors import reader as object_prior
        out = {str(k): {"mass_kg": v}
               for k, v in (object_prior.part_masses_of(raw) or {}).items()}
    except Exception:                                               # noqa: BLE001
        out = {}
    if not out:
        flat = (raw or {}).get("parts") or {}
        out = {str(k): v for k, v in flat.items() if isinstance(v, dict)}
    return out


def _prior_info_fields(asset_dir) -> dict:
    """The object prior's contribution to `convert_info.json`, or safe defaults.

    Kept out of the class so a missing or broken prior can never fail a build: with no
    prior the fields still exist, grounding reads `unknown`, and `read_axes` scores it
    `standing` with `grounding_assumed=True`.
    """
    from simsure.priors import reader as object_prior
    # One loader, shared with the other converters: where the prior lives and what
    # fields it becomes are each answered in one place.
    return object_prior.info_fields_for(asset_dir)


class MassMixin:
    """MassMixin methods of `Converter` (see `build.Converter`)."""

    def declared_mass(self) -> dict | None:
        """The source's own object mass in kg, where it gives one.

        PhysXVerse writes `mass=1.0` placeholders, so on it the mass model (density x
        volume) is the only number there is. UniPhys gives a real per-object mass, and
        `S0` is the source as given, so on UniPhys that mass is used: it is the final
        total on every arm (`_impose_declared_total`). The steps that price parts (the
        solid/shell build, the prior's part masses) only move how that total is split
        across parts. SimReady declares one too, under the
        source-neutral `declared` key (`simready/stage.py`).
        """
        up = self.meta.get("declared") or self.meta.get("uniphys")
        m = (up or {}).get("mass_kg") if isinstance(up, dict) else None
        try:
            m = float(m)
        except (TypeError, ValueError):
            return None
        return None if not np.isfinite(m) or m <= 0 else {"declared_kg": m}

    def _impose_declared_total(self) -> None:
        """Scale every mass in the written `model.xml` so the object weighs its declared
        total, where the source declares one (UniPhys, SimReady). Our model only splits it.

        One post-pass on the finished MJCF, after every step that prices a part (the
        base model, the solid/shell build, the prior's part masses). A factor
        computed earlier would let the total drift when a later step re-prices a part.
        Prior parts are not exempt: the declared total wins. Geom masses and densities
        (MuJoCo derives the inertia from them) and explicit `<inertial>`s all scale by
        the same k, so per-part ratios and the inertia/mass ratios are kept. Records k
        and the pre-scale total.
        """
        self.mass_scale_to_declared = self.mass_before_declared_kg = None
        dm = self.declared_mass()
        if dm is None:
            return
        import mujoco
        xml = self.out / "model.xml"
        before = float(mujoco.MjModel.from_xml_path(str(xml)).body_subtreemass[0])
        if not before > 0:
            return
        k = dm["declared_kg"] / before
        atomic_write(xml, _scale_masses(xml.read_text(), k))
        self.group_mass = {g: v * k for g, v in self.group_mass.items()}
        self.mass_scale_to_declared, self.mass_before_declared_kg = k, before

    def declared_friction(self, part: int) -> float | None:
        """The source's own sliding friction for this part, where it gives one
        (`declared_friction`: SimReady; `uniphys_friction`: UniPhys)."""
        pm = self.part_meta.get(part, {})
        v = pm.get("declared_friction", pm.get("uniphys_friction"))
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if np.isfinite(v) and v > 0 else None

    def source_density(self, part: int) -> float | None:
        """The density the source gives for this part, kg/m^3, or None.
        PhysXVerse / PhysX-Mobility / UniPhys write free text (`g/cm^3`, parsed);
        Artiverse overrides this with its numeric annotation."""
        return mass_model.parse_density(
            str(self.part_meta.get(part, {}).get("density", "") or ""))

    def _density_spec(self, part: int, static: bool, is_handle: bool
                      ) -> tuple[str, str, float]:
        """``(material text, density text, fallback kg/m^3)`` for `mass_model`. A part
        whose source gives a density keeps it (the text is parsed, or the numeric value
        is the fallback). A part with none takes the density of its material class
        (`_material_for`: the declared material word, else part name / role / category;
        `materials.MATERIALS`), and that class also names the panel gauge when the source
        gave no material word.

        Precedence for a part with no source density: a declared material word
        (`source_material`), then the prior's part material (`vlm_material`, schema 6),
        then the part name / role / category guess (`name_guess`), then the furniture
        default (`default`). The guess is recorded beside a VLM answer so the two can
        be compared."""
        meta = self.part_meta.get(part, {})
        mat_txt = str(meta.get("material", "") or "")
        txt = str(meta.get("density", "") or "")
        rho = self.source_density(part)
        if rho is not None:
            self.log.mass_source_parts[str(part)] = {"from": "source",
                                                 "rho": round(float(rho), 2)}
            return mat_txt, (txt if mass_model.parse_density(txt) is not None else ""), \
                float(rho)
        declared = materials.from_name(mat_txt)
        if declared:
            mat = materials.get(declared)
            self.log.mass_source_parts[str(part)] = {"from": "source_material",
                                                 "material": declared,
                                                 "rho": round(float(mat.density), 2)}
            return mat_txt, "", float(mat.density)
        role = (materials.ROLE_HANDLE if is_handle
                else materials.ROLE_STATIC if static else materials.ROLE_LEAF)
        guess, why = materials.classify(node_name=meta.get("name"), role=role,
                                        category=(getattr(self, "meta", None) or {})
                                        .get("category"))
        rec = {"from": "default" if why == "default" else "name_guess",
               "material": guess, "evidence": why}
        vlm = self._part_vlm_material(part)
        if vlm:
            rec = {"from": "vlm_material", "material": vlm["material"],
                   "confidence": vlm.get("confidence"), "guess": guess,
                   "guess_evidence": why}
        mat = materials.get(rec["material"])
        rec["rho"] = round(float(mat.density), 2)
        self.log.mass_source_parts[str(part)] = rec
        return rec["material"], "", float(mat.density)

    def _part_vlm_material(self, part) -> dict | None:
        """The prior's ``{"material", "confidence"}`` for this part (schema 6), or None.
        Matched to labels like `_part_build`; a `whole object` answer covers every part
        with no answer of its own (a source with no part names)."""
        if getattr(self, "_vlm_material_cache", None) is None:
            try:
                raw = getattr(self, "_prior_arg", None)
                if raw is None:
                    raw, _problem = _load_prior(self.prior_dir)
                from simsure.priors import reader as _op
                by_name = _op.materials_of(raw)
            except Exception:                                           # noqa: BLE001
                by_name = {}
            self._vlm_material_cache = self._labels_from_names(by_name)
        c = self._vlm_material_cache
        from simsure.priors.reader import WHOLE_OBJECT
        return c.get(str(part)) or c.get(WHOLE_OBJECT)

    def density_of(self, part: int) -> float:
        """The source's free-text density -> kg/m^3. Multi-valued strings take the first
        (the dominant/outer material in every observed case)."""
        m = re.search(r"([\d.]+)\s*g/cm\^3", str(self.part_meta.get(part, {}).get("density", "")))
        return float(m.group(1)) * 1000.0 if m else DEFAULT_DENSITY

    # ---- the prior: an external per-part mass/size answer -----------
    #: Filename read from beside the asset when no prior is passed in. One file per
    #: object, four blocks; only the mass/size block is consumed here.
    PRIOR_FILE = "object_prior.json"

    #: Files whose presence means a dir holds a prior answer. `views.png` alone is a
    #: staged input, not an answer.
    PRIOR_ANSWER_FILES = (PRIOR_FILE, "object_grounding.json")

    def _prior(self) -> dict:
        """The external prior for this object, ``{}`` when there is none.

        Shape, keyed by the finaljson ``label`` (which is what `part_meta` is keyed by,
        so a VLM answer needs no id mapping of its own -- JSON turns int keys into
        strings, and both forms are accepted)::

            {"parts": {"0": {"mass_kg": 3.2},
                       "3": {"size_scale": 1.4}}}

        ``mass_kg`` replaces the geometric mass outright. ``size_scale`` multiplies it
        by ``scale**3``: PhysXVerse gives a real per-part density and no volume. The
        effective exponent on total mass is ~2, not 3 -- `part_volume` takes
        `min(area*s^2*t, hull*s^3)` and the shell term binds on most parts -- so a
        `size_scale` of k moves a part's mass by about k^2. A VLM is far better at "is
        this a doll's house or a house" than at "how many kg is this drawer front".
        Both may appear; ``mass_kg`` wins, and the other is still recorded.

        No plausibility clamp: a mass band would report our bound rather than the
        source's density. `MIN_MASS_KG` is a numerical floor, not a plausibility band.
        """
        if self._prior_cache is None:
            raw = self._prior_arg
            if raw is None:
                raw, problem = _load_prior(self.prior_dir)
                if problem:
                    self.notes.append(problem)
            # Read through the writer's own accessor, not by re-deriving its layout here.
            # The VLM is shown human part names ("Bottom Drawer Right") while this looks
            # parts up by `str(label)`, so translate names to labels.
            self._prior_cache = self._to_labels(_prior_part_masses(raw))
        return self._prior_cache

    def _part_build(self, part, material: str, record: bool = False) -> str | None:
        """The profiler's ``solid`` / ``shell`` for this part, or None (no answer: the
        shell model). Read from the same prior file as every other prior field, on every
        derived-mass arm: it is how the part is made, not a repair.
        ``material`` is the part's mass material (`_density_spec`): a `solid` on a big
        piece of a dense material the table builds hollow becomes `shell`
        (`properties.effective_build`, the same cap the profiler path applies).
        ``record`` writes the branch taken into `mass_build_parts`.
        """
        if self._build_cache is None:
            raw = self._prior_arg
            if raw is None:
                raw, _problem = _load_prior(self.prior_dir)
            try:
                from simsure.priors import reader as _op
                by_name = _op.build_of(raw)
            except Exception:                                           # noqa: BLE001
                by_name = {}
            self._build_cache = self._labels_from_names(by_name)
        asked = self._build_cache.get(str(part))
        b = asked
        if asked == mass_model.SOLID:
            from simsure.refine.properties import effective_build
            hull_v = mass_model._hull_volume(self.mesh(part)) * self.s ** 3
            b = effective_build(materials.from_name(material) or material, hull_v, asked)
        if record:
            rec = {"name": self.part_meta.get(part, {}).get("name"),
                   "build": b or mass_model.SHELL, "from": "vlm" if b else "default",
                   "branch": mass_model.volume_branch(MASS_MODEL, b)}
            if b != asked:
                rec["solid_capped"] = True    # VLM said solid; a big dense piece builds a shell
            self.log.mass_build_parts[str(part)] = rec
        return b

    def _part_mass_ceiling(self, part: int) -> float | None:
        """The heaviest this part could physically be, or ``None`` if unmeasurable.

        The same ceiling M2 gates on (`properties.mass_bracket`), applied to the part's
        baked mesh so it is in metres and matches what the compiler will see.

        Fails open on anything it cannot measure, the `self.mesh` lookup included: this
        is the only thing in `_prior_mass` that touches geometry, so an exception here
        would crash a conversion that otherwise works (e.g. test stubs with no mesh
        cache, or a real mesh-load failure).
        """
        try:
            m = self.mesh(part)
            if m is None:
                return None
            from simsure.core.materials import mass_bracket
            hi = mass_bracket(self._bake(m).extents)[1]
        except Exception:                                               # noqa: BLE001
            return None
        return None if not np.isfinite(hi) else float(hi)

    def _prior_mass(self, part: int, kg: float | None) -> float | None:
        """The VLM prior's mass for this part, or ``kg`` unchanged.

        A no-op unless the source gives no density for this part and the prior has an
        entry for it.

        A prior mass heavier than the part could physically be is rejected, not clamped.
        The VLM prices the real-world object rather than the asset (a figurine priced
        like a person), which fails M2. The derived mass almost always passes that
        ceiling; clamping would instead assert the part is a solid block of the densest
        material and hide the prior's error behind a plausible number. Keeping the
        derived mass discards one bad estimate and nothing else.
        """
        if kg is None:
            return kg
        # The prior's part mass applies only where the source gives no density for the
        # part.
        base = (getattr(self, "part_meta", None) is not None
                and hasattr(self, "source_density") and self.source_density(part) is None)
        if not base:
            return kg
        e = self._prior().get(str(part))
        if not e:
            return kg
        now, how = kg, None
        if isinstance(e.get("mass_kg"), (int, float)) and float(e["mass_kg"]) > 0:
            now, how = float(e["mass_kg"]), "mass_kg"
        elif isinstance(e.get("size_scale"), (int, float)) and float(e["size_scale"]) > 0:
            now, how = kg * float(e["size_scale"]) ** 3, "size_scale"
        if how is None or abs(now - kg) <= 1e-12:
            return kg
        ceiling = self._part_mass_ceiling(part)
        if ceiling is not None and now > ceiling:
            # Recorded, not silent: a step that quietly declines to fire is
            # indistinguishable from one that was never asked.
            self.log.vlm_prior_rejected.append({
                "part": part, "name": self.part_meta.get(part, {}).get("name"),
                "kept_kg": round(float(kg), 6), "prior_kg": round(float(now), 4),
                "ceiling_kg": float(f"{ceiling:.6g}"),
                "over_by": float(f"{now / max(ceiling, 1e-12):.4g}"), "via": how,
            })
            return kg
        # TODO(hack): `base` is always True (the arm that wrote False is not in this repo)
        # — kept so records stay byte-identical with the equivalence reference outputs — drop the
        # key — at the next record-schema bump.
        self.log.vlm_prior_parts.append({
            "part": part, "was_kg": round(float(kg), 4), "now_kg": round(float(now), 4),
            "ratio": round(float(now) / max(float(kg), 1e-12), 4), "via": how,
            "base": True,
        })
        if str(part) in self.log.mass_source_parts:
            self.log.mass_source_parts[str(part)]["from"] = "vlm_mass"
        return now

    # ---- friction: mu from the part's material class ----------------
    def _material_for(self, part: int, static: bool, is_handle: bool) -> tuple[str, str]:
        """(material name, evidence) for one part, via `simsure.core.materials`.

        PhysXVerse gives a bare family word per part (``"Wood"``, ``"Metal"``) that
        parses cleanly, so the declared string is the primary evidence and
        `materials.classify` is the fallback chain behind it
        (part name -> role -> the asset's category -> the furniture default).
        """
        meta = self.part_meta.get(part, {})
        m = materials.from_name(meta.get("material"))
        if m:
            return m, "declared_material"
        role = (materials.ROLE_HANDLE if is_handle
                else materials.ROLE_STATIC if static else materials.ROLE_LEAF)
        return materials.classify(node_name=meta.get("name"), role=role,
                                  category=self.meta.get("category"))

    def _friction_attr(self, part: int, static: bool, is_handle: bool) -> str:
        """The geom's ``friction`` (+ ``priority``) attributes: the `friction` repair, or the constant.

        Without the repair this is the constant ``1.0 0.02 0.001`` PhysXVerse colliders carry,
        which with `floor_scene`'s default plane (``1 0.005 0.0001``, and MuJoCo mixing
        contact friction as the elementwise max) pins every material except rubber at
        mu = 1.0. An incline test would then report a sliding angle of 45 deg for almost
        every asset, which is why I2 depends on this repair.

        With the repair, mu comes from the 19-class table (mu 0.4-1.2) and `priority` goes
        on the object's geoms so the asset's mu wins the mix outright. The floor keeps
        priority 0: priority on the floor would pin every contact at the floor's mu,
        the same defect facing the other way.
        """
        if not self.repairs.friction:
            # As given: the source's own mu where it declares one (UniPhys does, per
            # part). With `priority`, like the repair: MuJoCo mixes contact friction as
            # the elementwise max, so against the floor's 1.0 a declared 0.45 would
            # never apply.
            mu = self.declared_friction(part)
            if mu is not None:
                return f' friction="{mu:g} 0.02 0.001" priority="{GEOM_PRIORITY}"'
            return ' friction="1.0 0.02 0.001"'
        name, _ = self._material_for(part, static, is_handle)
        f = materials.get(name).friction
        return (f' friction="{f[0]:g} {f[1]:g} {f[2]:g}" priority="{GEOM_PRIORITY}"')

    def _floor_inertial(self, grp: str, geoms: list[str]) -> str:
        """An explicit floor `<inertial>` for a moving body none of whose geoms carries
        mass, else "". Every collider hull of the group was dropped and the visual is
        `density="0"`, so MuJoCo would refuse the whole model (mjMINVAL). The body
        builds as a non-collidable leaf instead, and the note says so; the gates judge
        it. Bodies with any massed geom are untouched (an `<inertial>` would override
        their geom-derived mass)."""
        if any('density="0"' not in g for g in geoms):
            return ""
        self.notes.append(f"group {grp}: no mass-bearing geom; floor inertial "
                          f"{mass_model.MIN_MASS_KG:g} kg written")
        i = mass_model.MIN_INERTIA_KGM2
        return (f'          <inertial pos="0 0 0" mass="{mass_model.MIN_MASS_KG:g}" '
                f'diaginertia="{i:g} {i:g} {i:g}"/>\n')
