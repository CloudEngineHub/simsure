"""Acceptance, in one place: an object is accepted iff every gating check of its
profile passes.

* The profile is the record's (`profile`, written by `dynamic.profile_record`), with
  the articulation axis taken from the caller. Its gating set is `profiles.PROFILES`.
* A6b and A8b, where a profile gates both, are one requirement: their union, recorded
  as ``A6b|A8b`` (:data:`OPENS_ID`). Mounted gates A6b alone.
* Each gating check is read from the dynamic record when a rollout decides it
  (:data:`DYN_READERS`), else from the static record's ``gates``.
* `n/a` (the profile, a spinner, or a probe with no reference torque excused it) is
  excused, never required. No answer (missing, `error`, `needs-rollout`) is
  ``not_measured`` and fails. Diagnostics (A6, A8, G5, ...) never count.
* :data:`NO_DECIDER` lists gating checks nothing decides yet; they are recorded on the
  verdict as ``undecided`` and not required.
* A multi-joint object is judged on its release model (:func:`judge_object`): the
  `perjoint.release` block, where opening is the per-joint rows (``opens_perjoint``)
  and every other gate ran on the released model.

Tiers are `verified` / `partial` / `failed`.

A3 (opens by itself) is a criterion. The defect rule is `readings.auto_open_defect`
(recomputed, never the baked flag).

S1 (opens inward) is a criterion: a leaf whose declared opening drives it into its own
carcass (the static kinematic sweep `static.contact.s1_inward`, measured against the
visual carcass so a phantom single-hull carcass cannot hide it) is not verified. Such
leaves can still pass A6b ∪ A8b. Only an explicit `fail` rejects: older records carry
no S1, and re-judging them must not turn every object into `not_measured`.

Never read ``A6b["opens"]``: A6b carries a verdict string, not a boolean. Use
`readings.a6b_opens`.

A6/A8 are not the bar. They apply one reference force, a coin flip near the threshold.
A6b/A8b are swept drives, and a threshold crossing in a monotone sweep is the more
stable label.

A2 has no verdict: `profiles.status_for` returns ``{"status": "partial"}`` when
`verify.mujoco.static` produced no finding, so A2 is `partial` on every record
(`NO_DECIDER`). A7 is in the same `PARTIAL` table and gates, because a finding exists
for it.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

# mujoco-free imports only (the Newton verifier judges with this module)
from simsure.core.readings import a6b_opens, a6b_unmeasurable, auto_open_defect, n1_reading
from simsure.core import profiles as P
from simsure.core.static_pure import INWARD_GATE

#: Gates measured unstable per object: G7 flips on about 1 % of objects across ladder
#: rungs that cannot touch a collision mesh, and repeated runs of the same code give
#: different patterns. G7 still gates; the record says it is noisy so a re-export that
#: moves an object is visible rather than silent.
NOISY_GATES = ("G7",)

#: Failure reasons, most-upstream first. The headline reason is the first that applies,
#: which makes headlines exclusive and summable. `failed_all` overlaps and must not be
#: summed.
REASONS = ("no_record", "does_not_load", "no_colliders", "mesh_hygiene",
           "bad_scale", "impossible_mass", "implausible_size_mass", "bad_tree",
           "interpenetrates",
           "collider_fidelity", "orphan_part", "diverges",
           "does_not_settle", "unstable", "friction", "opens_by_itself",
           "opens_inward", "will_not_open",
           "not_measured")

#: gating check -> the failure reason it reports (REASONS order decides the headline)
CODE_REASON = {"G3": "no_colliders", "G7": "mesh_hygiene", "M1": "bad_scale",
               "M2": "impossible_mass", "M5": "implausible_size_mass", "A1": "bad_tree", "G2": "interpenetrates",
               "G4": "collider_fidelity", "A7": "orphan_part", "N1": "diverges",
               "G1": "does_not_settle", "G6": "unstable", "I2": "friction",
               "A3": "opens_by_itself", INWARD_GATE: "opens_inward",
               "A6b": "will_not_open", "A8b": "will_not_open",
               "A6b|A8b": "will_not_open"}

#: One opening requirement: where a profile gates both swept drives, they are read as
#: their union and recorded under this joined ID. Gating them separately rejects objects
#: that open only with the body welded. A6 / A8 handle pulls stay diagnostic.
OPENS = ("A6b", "A8b")
OPENS_ID = "|".join(OPENS)


def union_status(statuses) -> str:
    """Either drive opened it -> pass; else one ran and did not -> fail; else no answer
    -> unmeasured; else every one excused (`n/a`, or A6b `not_run`) -> excused."""
    ss = set(statuses)
    for s in ("pass", "fail", "unmeasured"):
        if s in ss:
            return s
    return "excused"

# TODO(hack): A2 and A4 are gating in the articulated profiles but no record carries
# a verdict for them (A2 is `partial`, the A4 sweep records penetration only) -- so they
# are recorded as `undecided` and not required -- the real fix is a verdict for each
# (A4 from the sweep's penetration) -- unblock: when a decider lands, delete its code
# here and add its reader to DYN_READERS.
NO_DECIDER = ("A2", "A4")

#: A dynamic criterion is one of these, never a bare bool: reading a missing field as
#: False would fail every object whose profile excused that gate.
#:   pass / fail  — measured
#:   excused      — the gate's own profile says it does not apply (`n/a`; wall-mounted
#:                  objects are not asked to stand on a floor). Not required; recorded.
#:   unmeasured   — no answer at all. Never a pass, never a behavioural failure:
#:                  reason `not_measured`.
STATUSES = ("pass", "fail", "excused", "unmeasured")


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    tier: str                      # verified | partial | failed | no_record
    failure: str | None            # headline reason, exclusive, summable
    failed_all: list[str] = field(default_factory=list)
    noisy_gates: list[str] = field(default_factory=list)
    #: True when a noisy gate is the only thing excluding this object, i.e. a re-export
    #: could legitimately move it.
    noisy_decided: bool = False
    #: Gating checks excused (`n/a`), so not required.
    excused: list[str] = field(default_factory=list)
    #: the profile judged against, and the gating checks that failed / had no answer
    profile: str | None = None
    failed_gates: list[str] = field(default_factory=list)
    unmeasured: list[str] = field(default_factory=list)
    #: gating checks nothing decides yet (`NO_DECIDER`), recorded, not required
    undecided: list[str] = field(default_factory=list)
    #: which model was judged: `per_asset` (one movable joint, the static + dyn arm
    #: records) or `release` (a multi-joint object's release model, `judge_object`)
    model: str = "per_asset"
    #: release tags, e.g. `joints_failed` (no joint passed: released rigid)
    tags: list[str] = field(default_factory=list)
    #: the reported tier: `verified_articulated`, `verified_rigid` (rigid by nature),
    #: `verified_rigid_fallback` (every joint failed and it is released rigid, tag
    #: `joints_failed`), else `tier`. Counts keep the three verified kinds apart; `tier`
    #: stays `verified` for all three.
    ship_tier: str | None = None

    def as_record(self) -> dict:
        return {"accepted": self.accepted, "tier": self.tier,
                "failure": self.failure, "failed_all": list(self.failed_all),
                "noisy_gates": list(self.noisy_gates),
                "noisy_decided": self.noisy_decided,
                "excused": list(self.excused), "profile": self.profile,
                "failed_gates": list(self.failed_gates),
                "unmeasured": list(self.unmeasured),
                "undecided": list(self.undecided),
                "model": self.model, "tags": list(self.tags),
                "ship_tier": self.ship_tier or ship_tier_of(self)}


#: `Verdict.ship_tier` values, in report order
SHIP_TIERS = ("verified_articulated", "verified_rigid", "verified_rigid_fallback",
              "partial", "failed", "no_record")


#: released as `verified` but not counted as verified: an object declared articulated
#: whose every joint failed and was welded (tag `joints_failed`)
COUNTED_AS_FAILED = ("verified_rigid_fallback",)


def row_ship_tier(r: dict) -> str | None:
    """The ship tier of an export index row (`v1_release._row`). Rows written before the
    field existed read the release tags in `verdict_extra`."""
    if r.get("ship_tier"):
        return r["ship_tier"]
    if r.get("tier") != "verified":
        return r.get("tier")
    tags = (((r.get("verdict_extra") or {}).get("release")) or {}).get("tags") or []
    if "joints_failed" in tags:
        return "verified_rigid_fallback"
    return "verified_articulated" if r.get("split") == "articulated" else "verified_rigid"


def counts_as_verified(r: dict) -> bool:
    """Verified for every count, board and table: `verified_articulated` + `verified_rigid`."""
    return r.get("tier") == "verified" and row_ship_tier(r) not in COUNTED_AS_FAILED


def ship_tier_of(v: "Verdict", articulated: bool | None = None) -> str:
    """The reported tier of a verdict: verified split three ways (`SHIP_TIERS`).
    `articulated` is the judged model's articulation; None reads it off the profile."""
    if not v.accepted:
        return v.tier
    if "joints_failed" in v.tags:
        return "verified_rigid_fallback"
    if articulated is None:
        articulated = str(v.profile or "").startswith("Articulated")
    return "verified_articulated" if articulated else "verified_rigid"


#: The three load outcomes the static tier writes. `loaded-with-caveat` is a load.
LOAD_OUTCOMES = ("loaded", "loaded-with-caveat", "failed")


def loaded(outcome) -> bool:
    """Did this arm's asset load? The one definition; import it, never restate it.

    A record with no `outcome` has not been shown to load, so it is False.
    """
    return outcome is not None and outcome != "failed"


def _sub(rec: dict, gate: str) -> dict:
    v = rec.get(gate)
    return v if isinstance(v, dict) else {}


def static_flags(a: dict | None) -> tuple[bool, bool, bool] | None:
    """(loads, G3 pass, G7 pass) from a static arm record."""
    if not isinstance(a, dict):
        return None
    g = a.get("gates") or {}
    return (loaded(a.get("outcome")),
            g.get("G3") == "pass",
            g.get("G7") == "pass")


def _gate_status(sub: dict, field_: str) -> str:
    if "n/a" in sub:
        return "excused"
    v = sub.get(field_)
    return "pass" if v is True else ("fail" if v is False else "unmeasured")


def _a3_status(a3) -> str:
    """A3 -> `STATUSES`: pass = holds shut, fail = opens by itself (a defect)."""
    if not isinstance(a3, dict):
        return "unmeasured"
    if "n/a" in a3:
        return "excused"
    # a record with the motion reading is judged on which way the leaf went
    # (`readings.a3_defect_v2`: settling shut or a fitting falling to rest is no
    # defect); an older record keeps the drift-only rule
    from simsure.core.readings import a3_defect_v2
    d = a3_defect_v2(a3)
    if d is not None:
        return "fail" if d else "pass"
    d = auto_open_defect(a3)
    return "unmeasured" if d is None else ("fail" if d else "pass")


def dynamic_status(a: dict | None) -> dict[str, str] | None:
    """{settles, stable, holds_shut, articulates} -> one of `STATUSES`, from a dynamic
    arm record.

    `articulates`: pass if either swept drive opened it (A6b welded, A8b free-standing; A6b is
    skipped only when A8b opened it, `readings.a6b_needed`); fail if one of them was run and did not;
    unmeasured if neither answered.
    """
    if not isinstance(a, dict):
        return None
    welded = a6b_opens(a.get("A6b_joint_dof"))
    a8b = _sub(a, "A8b_free_dof")
    free = a8b.get("articulates_free_dof")
    pj = _opens_perjoint(a)
    if pj is not None:
        welded = free = pj
    if welded is True or free is True:
        opens = "pass"
    elif welded is False or free is False:
        opens = "fail"
    else:
        opens = "unmeasured"
    return {"settles": _gate_status(_sub(a, "G1_floor_settle"), "rests"),
            "stable": _gate_status(_sub(a, "G6_stability"), "passed"),
            "holds_shut": _a3_status(a.get("A3_auto_actuation")),
            "articulates": opens}


def dof_union(a: dict | None) -> bool | None:
    """A6b ∪ A8b on one dynamic arm record: the articulation criterion, for reports.
    `None` = neither probe answered."""
    s = (dynamic_status(a) or {}).get("articulates")
    return {"pass": True, "fail": False}.get(s)


def dynamic_flags(a: dict | None) -> tuple[bool, bool, bool] | None:
    """(settles, stable, articulates) as pass flags. Kept for readers that only want "did it
    pass"; the export judges on `dynamic_status`, which does not fold `excused` and
    `unmeasured` into False."""
    s = dynamic_status(a)
    if s is None:
        return None
    return tuple(s[k] == "pass" for k in ("settles", "stable", "articulates"))


def _a6b_status(a6b) -> str:
    """A6b -> `STATUSES`. `not_run` (A8/A8b already opened it free-standing, the harder
    scene) and `n/a` (no reference torque) are excused."""
    if not isinstance(a6b, dict):
        return "unmeasured"
    if "not_run" in a6b or "n/a" in a6b or a6b_unmeasurable(a6b):
        return "excused"
    v = a6b_opens(a6b)
    return "unmeasured" if v is None else ("pass" if v else "fail")


def _n1_status(d: dict) -> str:
    """N1, re-read off the record's rollouts with the current rule
    (`readings.n1_reading`: an arena-full CNSTRFULL is not divergence); the stored
    reading only when the record has no rollouts to read."""
    r = n1_reading(d)
    if r.get("passed") is None and r.get("reason") == "no rollout ran" \
            and isinstance(d.get("N1_divergence"), dict):
        r = d["N1_divergence"]
    v = r.get("passed")
    return "pass" if v is True else ("fail" if v is False else "unmeasured")


def _i2_status(i2: dict) -> str:
    """I2, re-judged from the stored ramp reading with the current rule
    (`readings.i2_verdict`: the onset bracket against the band +- tol), never the
    baked `passed`; a record with no reading keeps its stored answer."""
    if "n/a" in i2:
        return "excused"
    band = i2.get("friction_band_deg")
    if i2.get("passed") is None or not band or i2.get("mode") is None:
        return _gate_status(i2, "passed")
    from simsure.core.readings import i2_verdict
    v = i2_verdict(i2.get("mode"), i2.get("slip_deg"), i2.get("held_deg"),
                   i2.get("tip_deg"), band)
    return "pass" if v == "consistent" else "fail"


def _a5_status(a5: dict) -> str:
    """A5 re-judged with the current bar (`thresholds.A5_RATIO_MAX`): the object's
    ``worst_ratio`` is the largest counted excursion / tolerance over every driven
    joint, so it passes iff that is within the bar. Older records still count carriers
    (bystanders that hold the driven leaf)."""
    if "n/a" in a5:
        return "excused"
    st = _gate_status(a5, "passed")
    r = a5.get("worst_ratio")
    if st == "fail" and isinstance(r, (int, float)):
        from simsure.core import thresholds as T
        return "pass" if r <= T.A5_RATIO_MAX else "fail"
    return st


#: gating check -> its status read off a dynamic arm record
DYN_READERS = {
    "G1": lambda d: _gate_status(_sub(d, "G1_floor_settle"), "rests"),
    "G6": lambda d: _gate_status(_sub(d, "G6_stability"), "passed"),
    "I2": lambda d: _i2_status(_sub(d, "I2_slip")),
    "A3": lambda d: _a3_status(d.get("A3_auto_actuation")),
    "A6b": lambda d: _a6b_status(d.get("A6b_joint_dof")),
    "A8b": lambda d: _gate_status(_sub(d, "A8b_free_dof"), "articulates_free_dof"),
    "N1": _n1_status,
    # A5: read off the per-joint sweep; one joint / rigid = n/a
    "A5": lambda d: _a5_status(_sub(d, "A5_isolation")),
}

_STATIC_STATUS = {"pass": "pass", "fail": "fail", "n/a": "excused"}


def _opens_perjoint(d: dict | None) -> bool | None:
    """A release model's opening (`perjoint.release_gate`): its joints were driven one
    by one on the released model, so `opens_perjoint.passed` stands in for A6b and A8b."""
    pj = (d or {}).get("opens_perjoint") if isinstance(d, dict) else None
    return pj.get("passed") if isinstance(pj, dict) and \
        isinstance(pj.get("passed"), bool) else None


def gate_statuses(static: dict, dynamic: dict, profile: str) -> dict[str, str]:
    """Every gating check of `profile` -> pass / fail / excused / unmeasured /
    undecided. A profile gating both A6b and A8b gets one `OPENS_ID` entry, their
    union, in their place. A release model's `opens_perjoint` decides A6b and A8b."""
    gates = (static or {}).get("gates") or {}
    pj = _opens_perjoint(dynamic)
    out = {}
    for code in P.PROFILES[profile]:
        if code in NO_DECIDER:
            out[code] = "undecided"
        elif code in OPENS and pj is not None:
            out[code] = "pass" if pj else "fail"
        elif code in DYN_READERS:
            out[code] = DYN_READERS[code](dynamic)
        else:
            out[code] = _STATIC_STATUS.get(gates.get(code), "unmeasured")
    if all(c in out for c in OPENS):
        out[OPENS_ID] = union_status(out.pop(c) for c in OPENS)
    if out.get("G7") == "fail" and g7_leaf_wafers_excused(static, out):
        out["G7"] = "pass"
    return out


def g7_leaf_wafers_excused(static: dict | None, statuses: dict[str, str]) -> bool:
    """Thin is fine when it opens: a G7 failure made only of wafer
    hulls on moving leaves, every one at least `thresholds.G7_LEAF_WAFER_FLOOR_MM`
    thick, on a model whose opening check passed, is excused. On the judged model
    every hinge/slide left is movable (the per-asset model welds all but its target;
    a release model keeps only joints that passed), so a wafer on a moving body is a
    wafer on a leaf that opens. A carcass wafer, a duplicate shell or an orphaned
    vertex still fails. Needs the record's `g7` reading; without it, no excuse."""
    from simsure.core import thresholds as T
    g7 = (static or {}).get("g7")
    if not isinstance(g7, dict) or not g7.get("n_wafer_hulls"):
        return False
    if g7.get("n_duplicate_shells") or g7.get("n_orphaned_meshes"):
        return False
    if g7.get("wafer_on_carcass") or not g7.get("wafer_joints"):
        return False
    if (g7.get("wafer_min_mm") or 0.0) < T.G7_LEAF_WAFER_FLOOR_MM:
        return False
    opens = statuses.get(OPENS_ID, statuses.get("A6b"))
    return opens == "pass"


def judged_profile(static: dict | None, dynamic: dict | None, articulated: bool) -> str:
    """The profile an object is judged against: the record's grounding, the caller's
    articulation. No readable profile scores as `standing` (the profile default)."""
    grounding = P.DEFAULT_GROUNDING
    for rec in (dynamic, static):
        name = (rec or {}).get("profile")
        if name:
            try:
                grounding = P.AXES[P.resolve_profile(name)][1]
                break
            except KeyError:
                pass
    return P.profile_name("articulated" if articulated else "rigid", grounding)


def judge(static: dict | None, dynamic: dict | None, *, articulated: bool,
          gate_on_noisy: bool = True) -> Verdict:
    """Score one object on one arm: accepted iff every gating check of its profile
    passes (n/a excused; no answer = `not_measured`).

    `gate_on_noisy=False` drops `NOISY_GATES` from the decision while still recording
    them, which is how a consumer gets a reproducible subset.
    """
    if static_flags(static) is None or not isinstance(dynamic, dict):
        return Verdict(False, "no_record", "no_record", ["no_record"],
                       ship_tier="no_record")
    prof = judged_profile(static, dynamic, articulated)
    st = gate_statuses(static, dynamic, prof)
    g7_fail = st.get("G7") == "fail"
    if not gate_on_noisy:
        for g in NOISY_GATES:
            st.pop(g, None)
    bad: list[str] = []
    if not loaded(static.get("outcome")):
        bad.append("does_not_load")
    failed = [c for c, v in st.items() if v == "fail"]
    unmeasured = [c for c, v in st.items() if v == "unmeasured"]
    for c in failed:
        r = CODE_REASON.get(c, f"gate_{c}")
        if r not in bad:
            bad.append(r)
    if unmeasured:
        bad.append("not_measured")
    excused = [c for c, v in st.items() if v == "excused"]
    undecided = [c for c, v in st.items() if v == "undecided"]
    noisy = ["G7"] if g7_fail else []
    extra = dict(profile=prof, failed_gates=failed, unmeasured=unmeasured,
                 undecided=undecided)
    if not bad:
        return Verdict(True, "verified", None, [], noisy, False, excused, **extra,
                       ship_tier="verified_articulated" if articulated
                       else "verified_rigid")
    bad.sort(key=lambda r: REASONS.index(r) if r in REASONS else len(REASONS))
    tier = "failed" if ("does_not_load" in bad or "no_colliders" in bad) else "partial"
    return Verdict(False, tier, bad[0], bad, noisy, bad == ["mesh_hygiene"], excused,
                   **extra, ship_tier=tier)


def release_block(dynamic: dict | None) -> dict | None:
    """A multi-joint object's release block (`perjoint.release_gate`), stored at
    ``perjoint.release`` of the release arm's dyn record; None when there is none."""
    pj = dynamic.get("perjoint") if isinstance(dynamic, dict) else None
    rel = pj.get("release") if isinstance(pj, dict) else None
    return rel if isinstance(rel, dict) else None


def qualname(fn) -> str:
    """``fn``'s import path (`simsure.core.criteria.judge_object`): the `criteria` field
    of a record, taken from the function itself so a move or rename cannot leave it stale."""
    return f"{fn.__module__}.{fn.__qualname__}"


def judge_object(static: dict | None, dynamic: dict | None, *, articulated: bool,
                 gate_on_noisy: bool = True) -> Verdict:
    """The object verdict: a multi-joint object is judged on the model that is
    released, its release model (`perjoint.release` of the dyn record): passing
    joints movable, failing ones welded; no joint passed = rigid, judged by the rigid
    profile and tagged `joints_failed`. Anything else (single joint, rigid, records
    without a release model) is :func:`judge` on the arm records, unchanged.

    A release block whose gate errored is `partial` / `not_measured` (tag
    `release_gate_error`): the object was not judged on what is released."""
    rel = release_block(dynamic)
    if rel is None:
        return judge(static, dynamic, articulated=articulated,
                     gate_on_noisy=gate_on_noisy)
    tags = list(rel.get("tags") or [])
    if rel.get("error") or not isinstance(rel.get("static"), dict) \
            or not isinstance(rel.get("dynamic"), dict) or rel["dynamic"].get("error"):
        return Verdict(False, "partial", "not_measured", ["not_measured"],
                       model="release", tags=tags + ["release_gate_error"],
                       ship_tier="partial")
    v = judge(rel["static"], rel["dynamic"], articulated=not rel.get("rigid"),
              gate_on_noisy=gate_on_noisy)
    v = dataclasses.replace(v, model="release", tags=tags)
    return dataclasses.replace(v, ship_tier=ship_tier_of(v, not rel.get("rigid")))
