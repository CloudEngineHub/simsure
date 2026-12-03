"""v8 joint-range audit of one model: scan its ranges (`scan_asset`) and classify each
(`classify`).
"""
from __future__ import annotations

import json
import os
import re

#: converter note fragments, per label ("target" or "joint N")
NOTE_KINDS = {
    "rerange": re.compile(r"continuous joint re-ranged to ([^:;]+)"),
    "spinner": re.compile(r"is a wheel/knob/roller on a `continuous` joint"),
    "widened": re.compile(r"declared range too small to open; widened \(([^)]*)\)"),
    "floored": re.compile(r"range raised to the probe's own floor \(([^)]*)\)"),
    "exempt": re.compile(r"declared range is small but NOT judged a defect"),
    "assumed180": re.compile(r"joint is `continuous` and absent from group_info"),
    "group_info": re.compile(r"joint is `continuous` \(no URDF limit\); range"),
}


def _label_notes(notes: list[str], label: str) -> dict:
    out = {}
    for n in notes:
        if not n.startswith(label + " "):
            continue
        for k, rx in NOTE_KINDS.items():
            m = rx.search(n)
            if m:
                out[k] = m.group(1) if m.groups() else True
    return out


def _xml_ranges(xml: str) -> dict:
    out = {}
    for m in re.finditer(r"<joint\b[^>]*>", xml):
        tag = m.group(0)
        nm = re.search(r'\bname="([^"]+)"', tag)
        rg = re.search(r'\brange="([^"]+)"', tag)
        ty = re.search(r'\btype="([^"]+)"', tag)
        if nm:
            out[nm.group(1)] = {"type": ty.group(1) if ty else "hinge",
                                "range": [float(x) for x in rg.group(1).split()] if rg else None}
    return out


def scan_one(d: str) -> list[dict]:
    a = json.load(open(os.path.join(d, "asset.json")))
    return scan_asset(a, os.path.join(d, "sim", "fixed_main"), d)


def scan_asset(a: dict, sim: str, d: str) -> list[dict]:
    """`scan_one` on an asset dict + its model dir ``sim`` (a kept model that has no
    export dir passes a pseudo `asset.json`: `refine.finalize.pseudo_asset`)."""
    joints = a.get("joints") or []
    if not joints:
        return []
    try:
        ci = json.load(open(os.path.join(sim, "convert_info.json")))
    except FileNotFoundError:
        ci = {}
    try:
        xr = _xml_ranges(open(os.path.join(sim, "model.xml")).read())
    except FileNotFoundError:
        xr = {}
    s = ci.get("scale_m_per_unit")
    notes = ci.get("notes") or []
    # an `agentic_mjcf` model lists extra joints by name only
    extras = {e.get("joint"): e for e in (ci.get("extra_joints") or []) if isinstance(e, dict)}
    pick = ci.get("joint_direction_pick") or {}
    rel = (a.get("verdict_extra") or {}).get("release") or {}
    welded = rel.get("welded") or {}
    rows = []
    for j in joints:
        name = j.get("name")
        src = j.get("source") or {}
        if not isinstance(src, dict):          # simready/palatial: a provenance string
            src = {"name": str(src)}
        row = {
            "dir": d, "id": a.get("id"), "dataset": (a.get("source") or {}).get("dataset"),
            "schema": a.get("schema_version"), "split": a.get("split"),
            "name": (a.get("object") or {}).get("name"),
            "category": (a.get("object") or {}).get("category"),
            "tier": (a.get("verdict") or {}).get("ship_tier"),
            "joint": name, "type": j.get("type"), "built": j.get("built"),
            "range": j.get("range"), "rest_value": j.get("rest_value"),
            "to_source": j.get("to_source"), "verified": j.get("verified"),
            "verified_reason": j.get("verified_reason"),
            "xml": xr.get(name), "welded": name in welded,
            "scale": s, "extent_m": (a.get("frame") or {}).get("extent_m"),
            "src_name": src.get("name"), "src_type": src.get("type"),
            "src_range": src.get("range"), "src_units": src.get("range_units"),
            "pick": (pick.get(name) or {}).get("picked"),
            "reverse_travel": (pick.get(name) or {}).get("reverse_travel"),
        }
        # converter notes are the released build's: "target" = j_target, "joint N" = j_N.
        # When j_target is welded in the release, `target_joint` names a j_N whose
        # target_* fields come from its own variant build, but its notes stay "joint N".
        m = re.match(r"j_(\d+)$", name or "")
        lab = "target" if name == "j_target" else (f"joint {m.group(1)}" if m else None)
        if name == "j_target" or (name == ci.get("target_joint")):
            row.update({
                "is_target": True,
                "decl_lo": ci.get("target_joint_declared_lower"),
                "decl_hi": ci.get("target_joint_declared_upper"),
                "decl_dir": ci.get("target_joint_declared_direction"),
                "opp": ci.get("target_joint_opposite_travel"),
                "range_source": ci.get("target_joint_range_source"),
                "range_role": ci.get("range_role"),
                "range_widened": ci.get("range_widened"),
                "range_floored": ci.get("target_joint_range_floored"),
                "range_exempt": ci.get("target_joint_range_exempt"),
                "range_implausible": ci.get("range_implausible"),
                "built_range": ci.get("target_joint_range"),
                "notes_kind": _label_notes(notes, lab) if lab else {},
            })
        else:
            e = extras.get(name) or {}
            row.update({
                "is_target": False,
                "decl_dir": e.get("declared_direction"), "opp": e.get("opposite_travel"),
                "range_source": e.get("source"),
                "range_implausible": e.get("range_implausible"),
                "built_range": e.get("range"),
                "notes_kind": _label_notes(notes, lab) if lab else {},
            })
        rows.append(row)
    return rows



# --- classify

EPS_ANG = 1e-4      # rad


EPS_REL = 0.02      # span ratio tolerance for "unchanged"


def _src(r: dict):
    """(lo, hi, how) of the source-declared range in released units, or (None, None, how)
    for a continuous joint, or None when unknown."""
    k = (r.get("scale") or 1.0) if r.get("type") == "prismatic" else 1.0
    sr = r.get("src_range")
    if sr is not None:
        if sr[0] is None or sr[1] is None:
            return None, None, "src:continuous"
        return sr[0] * k, sr[1] * k, "src"
    if r.get("is_target"):
        lo, hi = r.get("decl_lo"), r.get("decl_hi")
        if lo is None or hi is None:
            return None, None, "ci:continuous"
        return lo * k, hi * k, "ci"
    return None


def _role_of_note(txt: str) -> str:
    t = txt or ""
    if "VLM travel prior" in t:
        return "prior"
    if "90 deg" in t:
        return "closure_90deg"
    if "180 deg" in t:
        return "unknown_180deg"
    return "other"


def classify(r: dict) -> dict:
    kinds = []
    nk = r.get("notes_kind") or {}
    rng = r.get("range") or [0.0, 0.0]
    new_lo, new_hi = float(rng[0]), float(rng[1])
    new_span = new_hi - new_lo
    src = _src(r)
    role = r.get("range_role")
    if role:
        kinds.append("spinner" if role == "spinner_unbounded" else f"rerange_{role}")
    elif nk.get("spinner"):
        kinds.append("spinner")
    elif nk.get("rerange"):
        kinds.append("rerange_" + _role_of_note(str(nk["rerange"])))
    if r.get("range_widened") or nk.get("widened"):
        kinds.append("widened")
    if r.get("range_floored") or nk.get("floored"):
        kinds.append("floored")
    if r.get("pick") == "reverse":
        kinds.append("reversed")
    old_lo = old_hi = old_span = None
    if src is not None and src[0] is not None:
        old_lo, old_hi = float(src[0]), float(src[1])
        old_span = old_hi - old_lo
        # a side counts when it is more than 2 % of the declared span (float noise
        # like lo = 3e-6 on a 2 mm slide is not a declared side)
        tol = max(EPS_ANG if r.get("type") != "prismatic" else 1e-6,
                  0.02 * abs(old_hi - old_lo))
        if old_lo < -tol and old_hi > tol:
            kinds.append("one_sided")
        elif old_lo > tol or old_hi < -tol:
            kinds.append("zero_extend")
    elif src is None and r.get("decl_dir") in ("symmetric", "lopsided"):
        # extra joint with no stored source range: the dropped side is `opposite_travel`
        kinds.append("one_sided")
        opp = float(r.get("opp") or 0.0)
        if not (r.get("range_widened") or nk.get("widened") or nk.get("floored")):
            old_lo, old_hi = -opp, new_hi
            old_span = old_hi - old_lo
    ratio = (new_span / old_span) if old_span and old_span > 0 else None
    if ratio is not None and abs(ratio - 1) <= EPS_REL:
        # a widen/floor flag on a joint whose span equals the source span is stale
        # (multi-joint notes of another build): the range was not changed
        stale = [k for k in kinds if k in ("widened", "floored")]
        if stale:
            kinds = [k for k in kinds if k not in stale]
            kinds.append("stale_flag")
    if ratio is not None and abs(ratio - 1) > EPS_REL and not kinds:
        kinds.append("unrecorded")
    if not kinds:
        kinds = ["unchanged"]
    # old range in released joint coordinates (rest q=0, +q opens): the axis was
    # flipped when the declared travel was mostly negative, and again on a reverse pick
    old_rel = None
    if src is None and old_lo is not None:
        # built above from opposite_travel: already in released coordinates
        old_rel = None if r.get("pick") == "reverse" else [old_lo, old_hi]
    elif old_lo is not None:
        tp, tn = max(old_hi, 0.0), max(-old_lo, 0.0)
        sgn = -1.0 if tn > tp else 1.0
        if r.get("pick") == "reverse":
            sgn = -sgn
        a, b = sgn * old_lo, sgn * old_hi
        old_rel = [min(a, b), max(a, b)]
    return {"kinds": kinds, "old": None if old_lo is None else [old_lo, old_hi],
            "old_rel": old_rel, "old_span": old_span, "new_span": new_span,
            "ratio": ratio, "src_how": None if src is None else src[2]}

