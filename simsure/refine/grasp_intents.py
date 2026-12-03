"""Part name -> geoms on a converted asset, and the geometry filter on the profiler's
interaction intents.

The profiler answers with part names (the source's `parts[].name`, or
``object_prior.WHOLE_OBJECT``). The converter names geoms by part label: ``p{label}``
(visual-as-collider), ``p{label}_vis`` / ``p{label}_c{k}`` (CoACD), ``handle_col_{label}_{k}``
and the single ``handle_bar``. This module joins the two, measures each part
(``object_prior.part_dims_from_model``) and filters the intents
(``object_prior.filter_interactions``). The converter calls :func:`with_part_fields`
from one place (``Converter._prior_fields``); the grasp probe reads the result back
from ``convert_info.json``.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

PART_GEOMS_KEY = "part_geoms"
PART_DIMS_KEY = "part_dims"
INTERACTIONS_KEPT_KEY = "interactions_kept"
INTERACTIONS_DROPPED_KEY = "interactions_dropped"

_PART_RE = re.compile(r"^p(\w+?)(?:_vis|_c\d+)?$")
_HANDLE_COL_RE = re.compile(r"^handle_col_(\w+?)_\d+$")
HANDLE_BAR = "handle_bar"


def _label_of(name: str) -> str | None:
    m = _HANDLE_COL_RE.match(name) or _PART_RE.match(name)
    return m.group(1) if m else None


def part_geoms(model, data, part_names: dict) -> dict[str, list[str]]:
    """``{part name: [geom names]}`` for every named part, plus WHOLE_OBJECT (every
    geom off the world body). ``part_names`` is ``{label: name}``; labels sharing a
    name are pooled (the profiler cannot tell them apart either). ``handle_bar`` joins
    the label whose geoms on the same body sit nearest to it."""
    import mujoco
    from simsure.priors.reader import WHOLE_OBJECT

    names = {str(k): str(v or "").strip() for k, v in (part_names or {}).items()}
    by_label: dict[str, list[int]] = defaultdict(list)
    handle, whole = None, []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) == 0:
            continue
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if n.startswith("robot"):
            continue
        whole.append(n or f"#{g}")
        if n == HANDLE_BAR:
            handle = g
            continue
        lab = _label_of(n)
        if lab is not None and lab in names:
            by_label[lab].append(g)
    if handle is not None:
        body = int(model.geom_bodyid[handle])
        best, dist = None, np.inf
        for lab, gs in by_label.items():
            for g in gs:
                if int(model.geom_bodyid[g]) != body:
                    continue
                dd = float(np.linalg.norm(data.geom_xpos[g] - data.geom_xpos[handle]))
                if dd < dist:
                    best, dist = lab, dd
        if best is not None:
            by_label[best].append(handle)
    out: dict[str, list[str]] = {}
    for lab, gs in by_label.items():
        key = names.get(lab) or f"p{lab}"
        out.setdefault(key, []).extend(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in gs)
    out[WHOLE_OBJECT] = whole
    return out


def align_intents(intents: list[dict], keys) -> list[dict]:
    """Rewrite each intent's part to the exact key spelling (case-insensitive match);
    an unknown part keeps its spelling and the filter drops it as unmeasured."""
    low = {str(k).strip().lower(): k for k in keys}
    return [{**it, "part": low.get(str(it.get("part", "")).strip().lower(), it.get("part"))}
            for it in intents]


def handle_geoms(names: list[str]) -> list[str]:
    """The handle subset of a part's geoms (``handle_bar``, ``handle_col_*``)."""
    return [n for n in names if n == HANDLE_BAR or n.startswith("handle_col_")]


def target_geoms(pg: dict, part: str, action: str) -> list[str]:
    """What the gripper closes on: for ``pull_open_by_handle``, the part's handle
    geoms when it has any (a drawer is pulled by its handle, not across its width);
    otherwise the whole part."""
    names = pg.get(part) or []
    if action == "pull_open_by_handle":
        return handle_geoms(names) or names
    return names


def filter_intents(model, data, pg: dict, intents: list[dict]) -> tuple[list, list, dict]:
    """``object_prior.filter_interactions`` with each part measured as the gripper will
    meet it: whole for pick_up / turn / push_open, on its handle subset for a pull when
    it has one (a drawer is pulled by its handle, not across its width). Two filter
    calls, because the filter is keyed by part name and one part can carry both
    actions. Returns (kept, dropped, dims) in the intents' order."""
    from simsure.priors import reader as op
    whole = op.part_dims_from_model(model, data, pg)
    hdl = {p: {**op.part_dims_from_model(model, data, {p: handle_geoms(g)})[p],
               "measured_on": "handle"}
           for p, g in pg.items() if handle_geoms(g)}
    pull = [it for it in intents if it.get("action") == "pull_open_by_handle"]
    rest = [it for it in intents if it.get("action") != "pull_open_by_handle"]
    k1, d1 = op.filter_interactions(rest, whole)
    k2, d2 = op.filter_interactions(pull, {**whole, **hdl})
    kept = _in_order(intents, k1 + k2)
    dropped = _in_order(intents, d1 + d2)
    return kept, dropped, {**whole, **{f"{p} (handle)": v for p, v in hdl.items()}}


def _in_order(intents, rows):
    pos = {(it.get("part"), it.get("action")): n for n, it in enumerate(intents)}
    return sorted(rows, key=lambda r: pos.get((r.get("part"), r.get("action")), 0))


def fields(model, data, part_names: dict, intents: list[dict]) -> dict:
    """The four convert_info fields: part geoms, part dims, kept and dropped intents."""
    from simsure.priors import reader as op

    pg = part_geoms(model, data, part_names)
    kept, dropped, dims = filter_intents(model, data, pg, align_intents(intents or [], pg))
    return {PART_GEOMS_KEY: {k: v for k, v in pg.items() if k != op.WHOLE_OBJECT},
            PART_DIMS_KEY: dims, INTERACTIONS_KEPT_KEY: kept,
            INTERACTIONS_DROPPED_KEY: dropped}


def with_part_fields(prior_fields: dict, conv) -> dict:
    """The converter hook: ``prior_fields`` plus :func:`fields` measured on the model
    the converter just wrote. Never raises -- a failure costs the asset its grasp
    intents (recorded as ``part_fields_error``), not its build."""
    from simsure.core import profiles as _p
    out = dict(prior_fields)
    try:
        import mujoco
        xml = Path(conv.out) / "model.xml"
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        names = {k: (v or {}).get("name") for k, v in (getattr(conv, "part_meta", None) or {}).items()}
        out.update(fields(model, data, names, prior_fields.get(_p.INTERACTIONS_KEY) or []))
    except Exception as e:                                           # noqa: BLE001
        out["part_fields_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def resolve(info: dict, part: str, action: str = "pick_up") -> list[str] | None:
    """Geom names for ``part`` from a convert_info record (WHOLE_OBJECT = None: the
    caller takes every object geom). Raises KeyError for an unmapped part."""
    from simsure.priors.reader import WHOLE_OBJECT
    if str(part).strip().lower() == WHOLE_OBJECT:
        return None
    pg = info.get(PART_GEOMS_KEY) or {}
    key = align_intents([{"part": part}], pg)[0]["part"]
    if key not in pg:
        raise KeyError(part)
    return target_geoms(pg, key, action)
