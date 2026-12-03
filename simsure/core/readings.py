"""Pure readings of stored gate records, shared by the dynamic tier and `criteria`.

No MuJoCo import here, so the verdict layer also serves the MuJoCo-free Newton verifier.
"""
from __future__ import annotations

import re

import numpy as np

from simsure.core import mjproto as MP
from simsure.core import thresholds as T
from simsure.core.thresholds import OPEN_FRAC


def auto_open_is_defect(stratum: str | None, auto_opens: bool,
                        domain: str | None = None) -> bool:
    """Does a joint drifting open under gravity count against this object? Always.

    Pure, so it also rescores a stored A3 record with no re-run: pass that record's
    ``auto_opens``. ``stratum`` and ``domain`` are accepted and ignored; the signature
    is kept for stored-record rescoring and existing call sites.

    There is no class exemption. An object class cannot tell which joint moved (a wheel
    and a lid look the same in the stored record), so a class rule exempts the wrong
    objects in both directions. A joint that moves with nothing touching it is a defect
    on every object, including a wheel that turns on its own. This is a policy choice,
    not a measurement: ``auto_opens`` is unchanged, so stored records rescore without a
    re-run. Rotating parts are exempted per part instead
    (`profiles.GATE_EXEMPT_PART_CLASSES`).
    """
    return bool(auto_opens)


#: Sample bucket -> taxonomy stratum, for the A3 record's labels. No verdict reads the
#: stratum or domain (`auto_open_is_defect` ignores them); they are kept so records stay
#: byte-identical. The sample buckets are built from
#: `taxonomy.stratum_for`, so this is a relabelling, not a second classifier. It exists
#: because the strings differ: the bucket is `furniture_like` (underscore), the stratum
#: `furniture-like` (hyphen).
BUCKET_STRATUM = {"furniture_like": "furniture-like", "rigid": "rigid"}
#: the sample's mechanism draws, all of them `mechanism` in the taxonomy.
#: A bucket named by neither map is unknown and scores strictly (`None`), never
#: `mechanism`: a wrong guess in that direction is a silent exemption.
MECHANISM_BUCKETS = frozenset({"vehicle", "figure_robot", "firearm", "small_scale",
                               "mechanism_other"})


def a3_class(category: str | None = None, stratum: str | None = None,
             articulated: bool = True,
             name: str | None = None) -> tuple[str | None, str | None]:
    """``(taxonomy stratum, domain)`` labels for the A3 record. Labels only: no verdict
    reads them.

    The category is the authority: `taxonomy.stratum_for` classifies it exactly as when
    the sample was drawn, and it is the only route to a `domain`. The sample bucket is
    the fallback for a record whose `convert_info.json` is gone, and it can only supply
    the stratum.

    ``domain`` is often empty (`taxonomy._keyword_verdict` sets a stratum and leaves the
    domain `""`), so nothing may depend on having one.

    ``(None, None)`` means "not classified".
    """
    if category:
        try:
            from simsure.core import taxonomy
            v = taxonomy.stratum_for(str(category), articulated, name or "")
            return v.stratum or None, v.domain or None
        except Exception:                                           # noqa: BLE001
            pass                # WordNet missing / unclassifiable -> strict verdict
    if stratum in BUCKET_STRATUM:
        return BUCKET_STRATUM[stratum], None
    if stratum in MECHANISM_BUCKETS:
        return "mechanism", None
    return None, None


def a3_verdict(a3: dict | None, stratum: str | None = None) -> dict:
    """Score one A3 record, and say how the verdict was reached.

    A3 measures the drift on every object; :func:`auto_open_is_defect` is the one place
    that decides whether it counts, and it is pure, so a stored record can be rescored
    with no re-run. The `stratum`/`domain` plumbing is kept so a leaf-role rule could
    replace the current policy later.

    The rescorer wins and the record's baked `auto_opens_is_defect` flag is provenance:
    `auto_opens` and `max_drift_ratio` are measurements, the baked flag is a policy
    answer frozen at write time. The verdict is recomputed every time and the baked flag
    is reported beside it as ``baked`` / ``baked_disagrees``.

    Where the class comes from is on the verdict:

    * a record written by `_settle` always carries `stratum` and `domain` keys (either
      may be ``None``: "not classified", scored strictly). Those are used as-is and
      ``a3_rescored`` is False.
    * an older record has neither key. The stratum is reconstructed from the sample
      bucket (:func:`a3_class`), which cannot supply a `domain`, so ``a3_rescored`` is
      True and the domain used is recorded.

    ``defect=None`` means there is no A3 record to score (a rigid object, or a gate
    error).
    """
    if not isinstance(a3, dict) or "auto_opens" not in a3:
        return {"defect": None, "a3_rescored": False, "stratum": None, "domain": None,
                "baked": None, "baked_disagrees": False}
    # Key presence, not truthiness: `_settle` writes `stratum: None` for an object it
    # could not classify, and that None is a decision (score strictly). Falling through
    # to the bucket there would give a strict record a lenient reclassification.
    if "stratum" in a3:
        st, dom, rescored = a3.get("stratum"), a3.get("domain"), False
    else:
        st, dom = a3_class(stratum=stratum)
        rescored = True
    # creep: under the bar at the window, over it by the creep horizon
    defect = auto_open_is_defect(
        st, bool(a3.get("auto_opens")) or bool(a3.get("auto_opens_creep")), dom)
    baked = a3.get("auto_opens_is_defect")
    return {"defect": bool(defect), "a3_rescored": rescored,
            "stratum": st, "domain": dom, "baked": baked,
            "baked_disagrees": baked is not None and bool(baked) != bool(defect)}


def auto_open_defect(a3: dict | None, stratum: str | None = None) -> bool | None:
    """Does this A3 record's drift count **against** the object? See :func:`a3_verdict`.

    Recomputed from the policy every time; the record's baked flag never decides.
    """
    return a3_verdict(a3, stratum)["defect"]


_GATE_KEY = re.compile(r"^[GAIN]\d")


def n1_reading(rec: dict) -> dict:
    """N1: no fatal from the rollout monitor (`rollouts.Monitor`) in any of
    the object's rollouts. Reads the `fatal` fields every rollout already writes into
    its gate record (settle, ramp, A3, drives, sweeps); a gate that errored or was not
    run adds nothing. `passed` is None when no rollout ran at all."""
    found: list[tuple[str, dict]] = []
    ran = False

    def walk(x, gate):
        if isinstance(x, dict):
            f = x.get("fatal")
            if isinstance(f, dict):
                found.append((gate, f))
            for k, v in x.items():
                if k != "fatal":
                    walk(v, gate)
        elif isinstance(x, list):
            for v in x:
                walk(v, gate)

    for k, v in rec.items():
        if k == "N1_divergence" or not isinstance(v, dict) or not _GATE_KEY.match(k):
            continue
        if "n/a" in v or "not_run" in v or "error" in v:
            continue
        ran = True
        walk(v, k)
    if not ran:
        return {"passed": None, "reason": "no rollout ran"}
    # running out of arena (CNSTRFULL) is not divergence. `run_asset` raises the
    # memory and re-runs; what is still full at the cap is unmeasured
    from simsure.core import thresholds as T
    mem = [(g, f) for g, f in found if f.get("code") in T.MEMORY_FULL_CODES]
    div = [(g, f) for g, f in found if f.get("code") not in T.MEMORY_FULL_CODES]
    out = {"passed": not div, "n_fatal": len(div),
           "gates": sorted({g for g, _ in div}),
           "fatal": div[0][1] if div else None}
    if mem:
        out["n_memory_full"] = len(mem)
        out["memory_full_gates"] = sorted({g for g, _ in mem})
        if not div:
            out["passed"] = None
            out["reason"] = "arena full (CNSTRFULL) at the memory cap: not measured"
    return out


def a6b_opens(a6b: dict | None) -> bool | None:
    """Did A6b's sweep open the joint? `None` when A6b did not run or was `n/a`.

    A6b reports a verdict string (`opens`, `needs_more_than_k_max`, `diverged`, `n/a`,
    ...), several of them "did not open", told apart on purpose. It has no boolean
    `opens` field, so read it through this function.

    `n/a` is not False: it means no measurable reference torque, so the joint was never
    asked. It must not be folded into a failure count.
    """
    if not isinstance(a6b, dict):
        return None
    # A skipped gate is not an n/a. Both return None here (neither a pass nor a
    # failure), but a `not_run` dict has no `verdict` key and must not be counted as
    # "no reference torque". Use `a6b_unmeasurable` for the n/a count.
    if "not_run" in a6b or "n/a" in a6b:
        return None
    v = a6b.get("verdict")
    if v is None or v == T.A6B_NA:
        return None
    return v == T.A6B_OPENS


def a6b_unmeasurable(a6b: dict | None) -> bool:
    """A6b ran and found no measurable reference torque — a massless leaf.

    Distinct from "A6b was skipped" and from "the profile excluded it". Only this one
    belongs in the `— A6b not asked` row; the other two have already left the
    denominator via `gate_absent`.
    """
    return (isinstance(a6b, dict) and "not_run" not in a6b and "n/a" not in a6b
            and a6b.get("verdict") == T.A6B_NA)


# --- A3 readers -------------------------------------------------------------------

# A movable joint drifting more than this from its closed pose under gravity alone
# (no robot) means the asset opens on its own: an imbalanced/unheld leaf, or a
# collision-ejection at the closed pose. Caught at screen time (cheap) instead of only
# in the full grasp run.
#
# Hinges and slides need separate bars: 0.087 is 5 deg on a hinge but 8.7 cm on a
# slide, most of the way out of a shallow carcass. Two joints' drifts are compared by
# their ratio to their own bar, never as raw numbers.
AUTO_OPEN_HINGE_RAD = T.AUTO_OPEN_HINGE_RAD  # rad, ~5 deg


#: A drawer that creeps half a centimetre with nothing touching it is not held shut.
AUTO_OPEN_SLIDE_M = T.AUTO_OPEN_SLIDE_M      # m, 5 mm


#: Retired class exemption. Kept as names because stored records and reports refer to
#: them. Nothing reads them to make a decision; see :func:`auto_open_is_defect`.
AUTO_OPEN_STRATA = frozenset({"furniture-like"})


AUTO_OPEN_DOMAINS = frozenset({"architectural"})


#: PartNet-Mobility `model_cat` is CamelCase with no separators (`StorageFurniture`,
#: `WashingMachine`). taxonomy.tokenize splits on non-alpha, so an unsplit category is
#: one nonsense token that reaches no anchor and falls through to `mechanism`.
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def classify_category(category: str | None) -> tuple[str | None, str | None]:
    """Category string -> ``(stratum, domain)``, or ``(None, None)`` when it cannot be
    classified; an unclassified object keeps the strict verdict, never a free pass.

    :mod:`simsure.core.taxonomy` is imported lazily: it pulls WordNet in.
    """
    if not category:
        return None, None
    try:
        from simsure.core import taxonomy
        v = taxonomy.stratum_for(_CAMEL.sub(" ", str(category)), articulated=True)
        return v.stratum, v.domain
    except Exception:                                               # noqa: BLE001
        return None, None


def _drift_thresh(jnt_type) -> float:
    """The threshold in this joint's own units."""
    return (AUTO_OPEN_HINGE_RAD if int(jnt_type) == MP.JNT_HINGE
            else AUTO_OPEN_SLIDE_M)


def creep_reading(t, q, q0, lims, thresh, exempt, seconds: float,
                  horizon: float = T.A3_CREEP_HORIZON_S) -> dict:
    """A3 creep: fit the slope of each joint's q over the settle's last samples and
    extrapolate it to ``horizon`` s, clipped to the joint range. Pure.

    ``t`` (n,) s, ``q`` (n, J) joint positions, ``q0`` (J,) start, ``lims`` (J, 2) range
    or NaN when unlimited, ``thresh`` (J,) each joint's drift bar, ``exempt`` (J,) bool.
    Returns the worst non-exempt projected drift as a ratio to its bar."""
    t, q = np.asarray(t, float), np.asarray(q, float)
    if len(t) < 3 or q.ndim != 2 or q.shape[1] == 0:
        return {"creep_ratio": None, "creep_joint": None, "creep_rate": None}
    tc = t - t.mean()
    rate = (tc @ (q - q.mean(0))) / max(float(tc @ tc), 1e-12)
    proj = q[-1] + rate * max(horizon - seconds, 0.0)
    lims = np.asarray(lims, float)
    lo, hi = np.where(np.isnan(lims[:, 0]), -np.inf, lims[:, 0]), \
        np.where(np.isnan(lims[:, 1]), np.inf, lims[:, 1])
    ratio = np.abs(np.clip(proj, lo, hi) - np.asarray(q0, float)) / np.asarray(thresh, float)
    ratio = np.where(np.asarray(exempt, bool), 0.0, ratio)
    k = int(np.argmax(ratio))
    return {"creep_ratio": round(float(ratio[k]), 3), "creep_joint": k,
            "creep_rate": round(float(rate[k]), 6)}


#: A3 motion: sample every joint's q at this rate over the whole window. Hz.
A3_SAMPLE_HZ = 20.0


def open_sign(q0: float, lo: float | None, hi: float | None) -> int | None:
    """+1 / -1: which way is OPEN from ``q0`` -- toward the limit farther from it
    (`perjoint._open_end`'s rule). None when the joint is unlimited."""
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None
    return 1 if (hi - q0) >= (q0 - lo) else -1


def a3_motion(t, q, q0: float, lo, hi, bar: float, *, role: str | None = None,
              tau_open: float | None = None, frictionloss: float | None = None,
              d_pe: float | None = None, window_s: float | None = None) -> dict:
    """How one joint moved in the A3 settle, from its sampled trajectory. Pure.

    ``t`` (n,) s and ``q`` (n,) the joint's q; ``q0`` the closed (authored) pose;
    ``lo``/``hi`` its range (None = unlimited); ``bar`` its A3 drift bar. ``role`` the
    leaf role (closure / fitting / unknown), ``tau_open`` gravity's generalized force at
    ``q0`` signed toward OPEN, ``d_pe`` the model's potential-energy change over the
    window (J; < 0 = it fell). Returns the reading :func:`a3_case` classifies."""
    t, q = np.asarray(t, float), np.asarray(q, float)
    sg = open_sign(q0, lo, hi)
    q_end = float(q[-1]) if q.size else float(q0)
    d = q_end - q0
    peak = float(np.abs(q - q0).max()) if q.size else 0.0
    span = (hi - lo) if sg is not None else None
    near = max(0.02 * span, 0.5 * bar) if span else 0.5 * bar
    at = None
    if sg is not None:
        open_end, closed_end = (hi, lo) if sg > 0 else (lo, hi)
        if abs(q_end - open_end) <= near:
            at = "open_end"
        elif abs(q_end - closed_end) <= near:
            at = "closed_end"
    # the last sample-to-sample move above 1 % of the bar: when it stopped
    moving = np.nonzero(np.abs(np.diff(q)) > 0.01 * bar)[0] if q.size > 1 else []
    t_stop = float(t[moving[-1] + 1]) if len(moving) else 0.0
    win = float(window_s if window_s is not None else (t[-1] if t.size else 0.0))
    if abs(d) < 1e-12:
        toward = None
    elif sg is None:
        toward = "unlimited"
    else:
        toward = "open" if d * sg > 0 else "closed"
    return {"q0": round(float(q0), 5), "q_end": round(q_end, 5),
            "drift_signed": round(d, 5),
            "range": None if sg is None else [round(float(lo), 5), round(float(hi), 5)],
            "open_sign": sg, "toward": toward, "at_limit": at,
            "peak_ratio": round(peak / bar, 3), "end_ratio": round(abs(d) / bar, 3),
            # a swing that came back by more than a fifth of the bar (an overshoot, a
            # bounce) is not a monotone fall to rest
            "monotone": bool(peak - abs(d) <= 0.2 * bar),
            "t_stop_s": round(t_stop, 3), "stopped": bool(t_stop <= win - 1.0),
            "role": role,
            "tau_open_g": None if tau_open is None else round(float(tau_open), 6),
            "frictionloss": None if frictionloss is None else round(float(frictionloss), 6),
            "d_pe_J": None if d_pe is None else round(float(d_pe), 6)}


#: :func:`a3_case` labels. `A3_EXCUSED` lists the ones that are not defects.
A3_CASES = ("still", "settles_closed", "gravity_rest", "falls_open", "pushed_open",
            "creeps_open", "swings_open")


A3_EXCUSED = ("still", "settles_closed", "gravity_rest")


def a3_case(m: dict) -> str:
    """One joint's A3 motion (:func:`a3_motion`) -> a case in `A3_CASES`. Pure.

    * ``still`` -- it did not move (recorded only as the creep joint).
    * ``settles_closed`` -- it moved TOWARD its closed end (a lid authored ajar
      dropping shut). Not opening.
    * ``gravity_rest`` -- toward open, but it is a ``fitting`` (a handle), it fell
      (potential energy down), monotonically, and stopped: a briefcase handle dropping
      flat. Not a defect.
    * ``falls_open`` -- that same fall on a closure (door, lid, drawer, flap) or an
      unnamed leaf: a closure should hold shut. Defect.
    * ``pushed_open`` -- toward open while potential energy did not fall: something
      other than gravity (contact push-out) opened it. Defect.
    * ``creeps_open`` -- still moving at the end of the window. Defect.
    * ``swings_open`` -- toward open, not a monotone stop (bounce, overshoot). Defect.
    """
    if m.get("toward") is None:
        return "still"
    if m.get("toward") == "closed":
        return "settles_closed"
    if not m.get("stopped"):
        return "creeps_open"
    dpe = m.get("d_pe_J")
    if dpe is not None and dpe >= 0.0:
        return "pushed_open"
    if not m.get("monotone"):
        return "swings_open"
    if m.get("role") == "fitting":
        return "gravity_rest"
    return "falls_open"


def a3_defect_v2(a3: dict | None) -> bool | None:
    """The per-joint motion A3 rule, on a record that carries ``motion`` (`_settle`).
    None when it has none (judge it by :func:`a3_verdict`). Pure.

    A defect iff a counted (non-exempt) joint ended past its bar, or creeps past it by
    the horizon (``auto_opens_creep``), in a case other than `A3_EXCUSED`."""
    if not isinstance(a3, dict) or not isinstance(a3.get("motion"), dict):
        return None
    if a3.get("exploded"):
        return bool(a3.get("auto_opens") or a3.get("auto_opens_creep"))
    exempt = a3.get("exempt_joints") or {}
    for j, m in a3["motion"].items():
        if j in exempt or not isinstance(m, dict):
            continue
        if (m.get("end_ratio") or 0.0) > 1.0 and a3_case(m) not in A3_EXCUSED:
            return True
    cj = a3.get("creep_joint")
    if a3.get("auto_opens_creep") and cj not in exempt:
        if (a3["motion"].get(cj) or {}).get("toward") != "closed":
            return True
    return False


def i2_verdict(mode, slip, held, tip, band, tol: float | None = None) -> str:
    """I2 on one ramp: ``consistent`` / ``skates`` / ``sticks``. Pure, so a stored
    record is re-judged the same way (`criteria`).

    The ramp steps 1 deg to 30 deg, then 2 deg, so the onset lies in the bracket
    ``(held, slip]`` (``(held, tip]`` when it tipped first). It sticks only if it held
    past ``hi + tol``; it skates only if it was already slipping below ``lo - tol``.
    The tolerance keeps one coarse ramp step from deciding the verdict. ``tol``
    defaults to `thresholds.I2_SLIP_TOL_DEG`.
    """
    tol = T.I2_SLIP_TOL_DEG if tol is None else tol
    lo, hi = band[0] - tol, band[1] + tol
    if mode == "slid":
        if slip is not None and slip < lo:
            return "skates"
        top = held if held is not None else slip
        return "sticks" if top is not None and top > hi else "consistent"
    if mode == "tipped":
        top = held if held is not None else tip
        return "sticks" if top is not None and top > hi else "consistent"
    return "sticks" if (held or 0.0) > hi else "consistent"


# --- dynamic-record readers: pure reads of a stored record, no simulator ----------
def spinner_target(leaf_spinner=None, range_role=None) -> bool | None:
    """Does the target joint move a part with no open state (wheel, caster,
    propeller, roller)? The one definition for `convert_info.json` and corpus records,
    which carry the same two fields.

    * ``leaf_spinner``: `convert.leaf_share`'s answer, the one to trust.
    * ``range_role == "spinner_unbounded"``: stamped by the `joint_range` repair; the
      fallback for records without ``leaf_spinner`` (absent on arms below that rung).

    Returns `None` when neither field is present: that means nobody asked, not "not a
    spinner". A stored `False` would override a truthful `convert_info`, so callers that
    store the answer store the tri-state; arithmetic takes `bool(...)`.
    """
    if leaf_spinner is not None:
        return bool(leaf_spinner)
    if range_role:
        return range_role == "spinner_unbounded"
    return None


def leaf_is_spinner(info: dict | None) -> bool | None:
    """:func:`spinner_target` read off a `convert_info.json` payload. Tri-state."""
    if not isinstance(info, dict):
        return None
    return spinner_target(info.get("leaf_spinner"), info.get("range_role"))


def range_too_small_from_record(a8: dict) -> bool:
    """Did this A8 record's own range count as degenerate?

    Prefer the stored field. Older records are rescored exactly: ``opened = open_frac >=
    OPEN_FRAC and not degenerate`` (`rollouts.protocol.open_and_return`), so
    ``opened is False`` with ``open_fraction >= OPEN_FRAC`` means degenerate. Read it off
    A8, never A6: A8 recomputes the range from the post-settle pose.
    """
    if not isinstance(a8, dict):
        return False
    stored = a8.get("range_too_small")
    if stored is None:
        stored = a8.get("degenerate_range")
    if stored is not None:
        return bool(stored)
    of = a8.get("open_fraction")
    return bool(a8.get("opened") is False and isinstance(of, (int, float))
                and not isinstance(of, bool) and of >= OPEN_FRAC)


def floor_blocked_from_record(a8: dict, info: dict | None = None) -> bool:
    """`floor_blocked` with the degenerate-range and spinner false positives removed.

    Use this instead of ``a8["floor_blocked"]`` on stored records: older ones flag any
    ``leaf_on_floor_frac > 0.5 and not opened``. Rescoring needs no re-run. ``info`` (its
    `convert_info.json` or the corpus record) supplies ``leaf_spinner`` when the record
    lacks it; with neither, the spinner clause is not applied (absent = unmeasured).
    """
    if not isinstance(a8, dict):
        return False
    src = info or {}
    spin = spinner_target(
        a8["leaf_spinner"] if a8.get("leaf_spinner") is not None
        else src.get("leaf_spinner"),
        a8.get("range_role") or src.get("range_role"))
    return bool(a8.get("floor_blocked") and not range_too_small_from_record(a8)
                and not spin)


#: Dynamic gate key -> the gate code(s) it decides.
#:
#: A gate runs when the asset's profile gates at least one of its codes. When the
#: profile excludes them all, the gate is recorded `n/a` with the profile that excluded
#: it, never a pass and never a fail. That keeps a pass rate from absorbing everything
#: we chose not to ask: a `mounted` wall cabinet has no A8 question and no floor to
#: settle on.
#:
#: `n/a` also comes from outside the profile: a spinner target (a wheel or knob) has no
#: open state, so its A6/A8 records are `n/a` too (`SPINNER_NA_REASON`).
#:
#: An `n/a` leaves the denominator, so a rate quoted without its `not_decided_na` count
#: is unreadable.
GATE_ATTRS = {
    "G1_floor_settle": ("G1",),
    "G6_stability": ("G6",),
    "A3_auto_actuation": ("A3",),
    "G2_A4_sweep": ("G2", "A4"),
    "A6_force_probe": ("A6",),
    "A8_free_base": ("A8",),
    # Codes must match `gate_docs.GATES` and `profiles` exactly: a mismatch makes the
    # gate invisible to the profile that requires it, and nothing raises.
    "I2_slip": ("I2",),
    "A6b_joint_dof": ("A6b",),
    "A8b_free_dof": ("A8b",),
    # read off the per-joint sweep (`perjoint.isolation`), not a gate of its own
    "A5_isolation": ("A5",),
}


#: The attributes only an articulated object has. Used to detect a profile that
#: contradicts the caller about whether this object articulates at all.
ARTICULATION_ATTRS = frozenset({"A3", "A4", "A6", "A8"})


#: Gate keys whose denominator is the articulated count rather than the whole sample.
#: One definition, so every report divides by the same population.
ARTIC_GATE_KEYS = frozenset({
    "A3_auto_actuation", "G2_A4_sweep", "A6_force_probe", "A8_free_base",
    "A6b_joint_dof", "A8b_free_dof", "A5_isolation"})


#: Gates whose verdict is an open fraction ("did the leaf reach 66.7 % of its range").
#: A spinner has no open state, so a `fail` here would record a wheel turning
#: correctly as a broken asset.
#:
#: `A6b_joint_dof` is not in this set on purpose: a torque on the joint DOF is the
#: right test for a wheel, and the only articulation evidence a spinner can produce.
#:
#: `A3_auto_actuation` and `G2_A4_sweep` are not here either: they measure, and the
#: verdict is decided separately. A3's drift is scored by `auto_open_is_defect`, and
#: the sweep's verdict is spinner-aware (a wheel that turns without translating reads
#: `spins_in_place`, not `degenerate`).
SPINNER_NA_GATES = frozenset({"A6_force_probe", "A8_free_base"})


SPINNER_NA_REASON = ("target leaf is a spinner (wheel/caster/propeller/knob): it has "
                     "no open state, so an open-fraction verdict measures nothing. "
                     "A6b_joint_dof is the articulation test for it.")


def is_spinner(rec: dict | None) -> bool:
    """Does this asset's target joint move a part with no open state?

    Two sources:

    * ``leaf_spinner`` — written by `convert.leaf_share` on every arm. The answer.
    * ``range_role == "spinner_unbounded"`` — stamped by the `joint_range` repair when
      it exempts a continuous joint, so present only on arms with that repair on. A
      stored record with neither field cannot be rescored for this; it needs a re-run.
    """
    if not isinstance(rec, dict):
        return False
    # One rule (`spinner_target`), so `floor_blocked`'s suppression and this gate's
    # `n/a` cannot disagree about what a spinner is.
    #
    # `spinner_target` is tri-state and this is a gate predicate, so `None` (nobody
    # asked) is coerced to False: an unmeasured asset is still gated, not excused.
    # Marking a gate `n/a` on a guess would remove an object from a denominator on no
    # evidence.
    return bool(spinner_target(rec.get("leaf_spinner"),
                                              rec.get("range_role")))


def gate_na(rec: dict | None, gate: str) -> bool:
    """Was this gate not applicable to this asset? (as opposed to failed, or errored)"""
    return isinstance(rec, dict) and isinstance(rec.get(gate), dict) \
        and "n/a" in rec[gate]


#: Marks a record written under the free-base-first order, where A6/A6b are the fallback
#: asked only when A8/A8b fail. Without it, a record where A6 ran on every articulated
#: asset is indistinguishable from one where A6 is absent because it was not needed,
#: and the two have different denominators.
A6_RUNS_AS_FALLBACK = "a6_is_fallback"


def gate_not_run(rec: dict | None, gate: str) -> bool:
    """Was this gate skipped because a stronger gate already answered?

    Not `n/a`. `n/a` means the asset's profile never asked the question;
    this means the question was asked and answered somewhere better. Both leave the
    numerator and the denominator, but they are different populations and a report that
    merges them cannot say what its A6 rate is over.
    """
    return isinstance(rec, dict) and isinstance(rec.get(gate), dict) \
        and "not_run" in rec[gate]


def gate_absent(rec: dict | None, gate: str) -> bool:
    """`n/a` or skipped — i.e. leaves both halves of any rate over this gate."""
    return gate_na(rec, gate) or gate_not_run(rec, gate)


def free_base_articulates(rec: dict | None) -> bool:
    """Did either free-base probe open this asset's joint?

    The condition that makes the welded probes unnecessary. A8 is the handle pull and
    A8b the DOF torque; either one opening free-standing is stronger evidence than any
    welded pass, because the welded scene removes the carcass's freedom to move.

    `articulates_free_soft` is not accepted on purpose: it is the soft verdict where
    the leaf opened but the carcass tipped or skated, which is exactly a case worth
    asking the welded probes about.
    """
    if not isinstance(rec, dict):
        return False
    a8 = rec.get("A8_free_base")
    if isinstance(a8, dict) and a8.get("articulates_free") is True:
        return True
    a8b = rec.get("A8b_free_dof")
    return isinstance(a8b, dict) and a8b.get("articulates_free_dof") is True


def welded_fallback_needed(rec: dict | None) -> bool:
    """Should A6/A6b run on this asset?

    Two reasons, and the second is not implied by the first:

    1. Neither free-base probe opened it. Welding is then worth one attempt to see
       whether anything is recoverable with the carcass held still.
    2. A8 reported `floor_blocked`. That flag is an inference (A6 welds the carcass
       and has no floor), and the welded rollout turns it into a demonstration. A8b
       opening says the mechanism is sound; it says nothing about what stopped A8's
       handle pull, so rule 1 alone would skip the only confirming evidence.
    """
    if not isinstance(rec, dict):
        return False
    if not free_base_articulates(rec):
        return True
    a8 = rec.get("A8_free_base")
    return isinstance(a8, dict) and bool(a8.get("floor_blocked"))


def a6b_needed(rec: dict | None) -> bool:
    """Should A6b run? Whenever the welded pair runs, and whenever A8b did not open.

    Acceptance is A6b ∪ A8b (`criteria.judge`). Gating A6b on the A8 handle pull alone
    (`welded_fallback_needed`) would skip it on A8-pass/A8b-fail objects, which would
    then be judged `will_not_open`. A8 is not in the union because it is one reference
    force, a coin flip near the threshold; the criterion stays a swept drive.
    """
    if not isinstance(rec, dict):
        return False
    a8b = rec.get("A8b_free_dof")
    return (welded_fallback_needed(rec)
            or not (isinstance(a8b, dict) and a8b.get("articulates_free_dof") is True))


def memory_full(rec: dict) -> bool:
    """Did any rollout of this dynamic record run out of arena (`MEMORY_FULL_CODES`)?"""
    from simsure.core import thresholds as T
    hit = False

    def walk(x):
        nonlocal hit
        if hit:
            return
        if isinstance(x, dict):
            f = x.get("fatal")
            if isinstance(f, dict) and f.get("code") in T.MEMORY_FULL_CODES:
                hit = True
                return
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(rec)
    return hit


#: The key that says "this record's top level is the deciding rollout". Written on
#: every current record (`freebase_probe.PRIMARY_MIRROR` is unconditional), absent on
#: legacy ones, so `floor_blocked_verdict` can read the flag straight off a current
#: record and still refuse to guess on a legacy one.
DECIDING_AT_TOP_LEVEL = "primary_open_fraction"


#: `leaf_on_floor_frac` above which the leaf counts as blocked by the ground. Kept in
#: step with `freebase_probe._freebase_rollout`, which has the same literal inline.
LEAF_ON_FLOOR_FRAC = 0.5


def floor_blocked_verdict(a8: dict | None, arm_rec: dict | None = None) -> bool | None:
    """Was the leaf blocked by the floor on the rollout the verdict came from?

    On a current record this is the stored flag, degenerate-range false positives
    removed: `probe_freebase` spreads the deciding rollout at top level, so
    `floor_blocked` and `range_too_small` already describe the run the verdict came
    from.

    The rest is for legacy records, where the top level was the primary pull and only
    the verdict fields were the deciding run's. There the flag has to be recovered:

    * the primary decided → the stored flag is the deciding run's. Return it.
    * the retest decided and opened → `floor_blocked` ANDs `not opened`, so it is
      False whatever the leaf did. Exact, no re-run.
    * the retest decided and did not open → the answer needs a `leaf_on_floor_frac`
      those records never stored. Return ``None``: unmeasured, counted in its own
      column (`floor_blocked_unmeasured`), never folded into either bucket.
    """
    if not isinstance(a8, dict):
        return None
    # `arm_rec` is the object's arm record. Without it the spinner clause is dead on
    # older records: they lack `leaf_spinner`, and `range_role` lives one level up, on
    # the arm, not inside `A8_free_base`.
    if DECIDING_AT_TOP_LEVEL in a8 or a8.get("verdict_from") != "retest":
        return floor_blocked_from_record(a8, arm_rec)

    # --- legacy records: the top level is the discarded first pull ---
    rt = a8.get("tip_retest")
    if isinstance(rt, dict) and "leaf_on_floor_frac" in rt:
        # recomputed, not merged: the stored `floor_blocked` is the primary's verdict
        # and would survive a `{**a8, **rt}` overlay unchanged. Mirrors
        # `freebase_probe._freebase_rollout`'s rule, whose 0.5 is "the leaf spent most
        # of the pull touching the ground".
        return bool(float(rt.get("leaf_on_floor_frac") or 0.0) > LEAF_ON_FLOOR_FRAC
                    and not rt.get("opened")
                    and not range_too_small_from_record(a8)
                    # the spinner clause applies on this branch too
                    and not bool(spinner_target(
                        a8.get("leaf_spinner"),
                        a8.get("range_role") or (arm_rec or {}).get("range_role"))))
    if isinstance(rt, dict) and rt.get("opened") is True:
        return False
    if range_too_small_from_record(a8):
        return False        # range-degenerate is a property of the settle, not the pull
    return None


#: A8 failure reasons, most-upstream first. The first one that matches wins, so the
#: shares are exclusive and sum to the failure count — unlike the four overlapping
#: counters in the gate table, which cannot be read as a decomposition.
A8_FAILURE_ORDER = (
    ("range_too_small", "declared range too small to open"),
    ("floor_blocked", "leaf pinned by the floor (rest pose)"),
    ("not_simulatable", "solver diverged"),
    ("tipped", "carcass tipped over"),
    ("skated", "carcass slid away"),
    ("did_not_open", "pull did not move the joint"),
    ("gate_error", "gate errored (the model would not compile)"),
    ("no_record", "no A8 record (gate error)"),
    ("other", "other"),
)


#: Not a failure, and not in the table above: A8 was never asked (the profile excludes
#: it, or the target leaf is a spinner), so the object belongs in neither the numerator
#: nor the denominator. Without this reason such objects would fall into `other` and
#: inflate the A8 failure total.
A8_NOT_APPLICABLE = "not_applicable"

