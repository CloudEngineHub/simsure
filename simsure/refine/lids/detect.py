"""Lift-off lid detection (a v8 step).

A lid candidate is a verified prismatic joint along world up whose moving subtree caps
the rest of the asset:

* geometry (colliders, closed pose = authored qpos0), by vertical rays on a grid over
  the moving part's footprint:
  - ``cavity_frac``: share of lid-footprint cells where the rest of the asset ("base")
    lies at least ``depth`` below the lid's underside (an opening under the lid);
  - ``over_frac``: share where the base is above the lid's top (a handle over a kettle
    lid is fine in small amounts; a lid buried in the body is not a cap);
  - ``ring_open_frac``: share of cells just outside the lid footprint that reach the
    same interior floor as the cavity (the opening is wider than the lid -> no cap);
    a shoulder falling away (teapot) is not open;
  - the lid's top sits in the upper part of the base.
  ``caps_solid``: a lid resting flat on a base whose collider has no cavity.
* hints: the moving part's name (lid / cap / cover / stopper ...), the object's text
  ("removable lid", "lidded"), or the object being a container (pot, jar, kettle,
  box ...) and not a known lift (table, desk, chair ...); moving parts named liquid /
  plant / knife ... never count.

    candidate = not part_negative and (
        geo_ok and (lid_name or obj_lid or (container and not negative))
        or caps_solid and lid_name)
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

VERSION = "v2"

AXIS_UP_COS = 0.95
GRID = 24
PAD_FRAC = 0.15            # ring = lid bbox grown by this share of its size, per side
DEPTH_FRAC = 0.15          # cavity = base this share of base height below the lid underside
DEPTH_MIN_M = 0.005
MIN_LID_CELLS = 20
CAVITY_MIN = 0.25
OVER_MAX = 0.25
RING_OPEN_MAX = 0.25
RING_OPEN_MIN_CELLS = 8    # and at least this many open ring cells
RING_FLOOR_FRAC = 0.1      # ring cell within this share of base height of the cavity floor
LID_TOP_FRAC = 0.6         # lid top must be above base zmin + this * base height
SEAT_MIN = 0.5             # caps_solid: share of lid cells resting right on the base

LID_RX = re.compile(r"\b(lids?|caps?|covers?|stoppers?|corks?|toppers?|hatch|top)\b", re.I)
CONT_RX = re.compile(
    r"(pot|jar|kettle|teapot|box|bottle|canister|container|tin\b|\bcan\b|bin\b|cooker|"
    r"\bpan\b|saucepan|thermos|flask|urn\b|jug|casserole|tureen|crock|tub\b|bucket|"
    r"\bcase\b|cookware|caddy|carton|basket|vase|cup\b|mug\b|bowl|pitcher|steamer|"
    r"humidor|coffer|trunk|storage|dispenser|grinder|blender|shaker)", re.I)
NEG_RX = re.compile(
    r"(table|desk|chair|stool|lamp|seat|toaster|printer|faucet|tap\b|elevator|lift\b|"
    r"monitor|stand\b|piano|bed\b|sofa|scanner|stapler|press|syringe|pen\b|lever|"
    r"switch|button|key\b|keyboard|window|door|knife|knives|plant|flower|pencil|dispenser)", re.I)
#: the object's own text names a loose lid ("Pen with removable cap", "Lidded jar")
OBJ_LID_RX = re.compile(r"\b(lids?|lidded|removable|lift-off|stoppers?|stoppered|corks?|"
                        r"caps?)\b", re.I)
#: moving parts that are not lids even when they cap an opening (liquid in a bottle,
#: a plant in a pot, knives in a block)
PART_NEG_RX = re.compile(r"(liquid|water\b|plant|flower|soil|knife|knives|straw|candle|pencil|pump|plunger|"
                         r"actuator|nozzle|spray|trigger|"
                         r"bulb|pillow|mattress|seat cushion|button)", re.I)


def hint_flags(part_names: list[str], otext: str) -> dict:
    names = [s.replace("_", " ") for s in part_names]
    return {"lid_name": any(LID_RX.search(s) for s in names),
            "obj_lid": bool(OBJ_LID_RX.search(otext)),
            "container": bool(CONT_RX.search(otext)),
            "negative": bool(NEG_RX.search(otext)),
            "part_negative": any(PART_NEG_RX.search(s) for s in names)}


def decide(rec: dict) -> bool:
    """``geo_ok and not part_negative and (lid_name or obj_lid or (container and not
    negative))``."""
    if rec.get("part_negative"):
        return False
    named = bool(rec["lid_name"] or rec["obj_lid"])
    return bool((rec.get("geo_ok") and (named or (rec["container"] and not rec["negative"])))
                or (rec.get("caps_solid") and rec["lid_name"]))


def rehint(rec: dict) -> dict:
    """Recompute the hint flags + verdict of a stored scan record."""
    otext = f"{rec.get('object') or ''} {rec.get('category') or ''}"
    rec.update(hint_flags(rec.get("lid_part_names") or [], otext))
    rec["candidate"] = decide(rec)
    return rec


def model_xml(d: Path) -> Path:
    return d / "sim" / "fixed_main" / "model.xml"


def lid_joints(asset: dict) -> list[dict]:
    """Verified prismatic joints whose object-frame axis is along up."""
    out = []
    for j in asset.get("joints") or []:
        if j.get("type") != "prismatic" or j.get("verified") is not True:
            continue
        ax = j.get("axis_obj") or j.get("axis_canonical_obj")
        if not ax:
            continue
        ax = np.asarray(ax, float)
        n = float(np.linalg.norm(ax))
        if n > 0 and abs(ax[2]) / n >= AXIS_UP_COS:
            out.append(j)
    return out


def subtree(model, b: int) -> set[int]:
    out = {int(b)}
    for c in range(int(b) + 1, model.nbody):
        if int(model.body_parentid[c]) in out:
            out.add(c)
    return out


def collider(model, g: int) -> bool:
    return bool(model.geom_contype[g] or model.geom_conaffinity[g])


def geom_world_verts(model, data, g: int) -> np.ndarray:
    import mujoco
    gx, gm = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
    if int(model.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] >= 0:
        mid = int(model.geom_dataid[g])
        a, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        p = np.asarray(model.mesh_vert[a:a + n], float)
    else:
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        p = c + np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                          for sz in (-1, 1)]) * h
    return gx + p @ gm.T


def cap_geometry(model, data, lid_body: int) -> dict:
    """Ray-grid reading of whether ``lid_body``'s subtree caps the rest (see module doc).
    Mutates ``model.geom_group`` (pass a throwaway model)."""
    import mujoco
    lid_bodies = subtree(model, lid_body)
    lid_g = [g for g in range(model.ngeom) if collider(model, g)
             and int(model.geom_bodyid[g]) in lid_bodies]
    base_g = [g for g in range(model.ngeom) if collider(model, g)
              and int(model.geom_bodyid[g]) not in lid_bodies
              and int(model.geom_bodyid[g]) != 0]
    if not lid_g or not base_g:
        return {"ok": False, "reason": "no lid or base colliders",
                "n_lid_geoms": len(lid_g), "n_base_geoms": len(base_g)}
    lv = np.concatenate([geom_world_verts(model, data, g) for g in lid_g])
    bv = np.concatenate([geom_world_verts(model, data, g) for g in base_g])
    llo, lhi = lv.min(0), lv.max(0)
    blo, bhi = bv.min(0), bv.max(0)
    Hb = float(bhi[2] - blo[2])
    depth = max(DEPTH_FRAC * Hb, DEPTH_MIN_M)
    ztop = max(lhi[2], bhi[2]) + 1.0
    zbot = min(llo[2], blo[2]) - 1.0

    model.geom_group[:] = 0
    model.geom_group[lid_g] = 5
    model.geom_group[base_g] = 4
    G_LID = np.array([0, 0, 0, 0, 0, 1], np.uint8)
    G_BASE = np.array([0, 0, 0, 0, 1, 0], np.uint8)
    gid = np.zeros(1, np.int32)

    def ray(x, y, z0, dz, grp):
        dist = mujoco.mj_ray(model, data, np.array([x, y, z0]), np.array([0.0, 0.0, dz]),
                             grp, 1, -1, gid)
        return None if dist < 0 else z0 + dz * dist

    size = lhi[:2] - llo[:2]
    lo = llo[:2] - PAD_FRAC * size
    hi = lhi[:2] + PAD_FRAC * size
    xs = np.linspace(lo[0], hi[0], GRID)
    ys = np.linspace(lo[1], hi[1], GRID)
    cnt = Counter()
    ring_hit = ring_low = 0
    cav_z, ring_z = [], []
    for x in xs:
        for y in ys:
            lt = ray(x, y, ztop, -1.0, G_LID)
            bt = ray(x, y, ztop, -1.0, G_BASE)
            if lt is None:
                # ring cell (outside the lid footprint)
                if bt is not None:
                    ring_hit += 1
                    # low = base surface well below the lid's lowest point (an
                    # opening, or just a shoulder falling away: told apart below)
                    if bt < llo[2] - depth:
                        ring_low += 1
                        ring_z.append(bt)
                continue
            lb = ray(x, y, zbot, 1.0, G_LID)
            lb = lt if lb is None else lb
            if bt is None:
                cnt["none"] += 1
            elif bt > lt + 1e-3:
                cnt["over"] += 1
            elif bt < lb - depth:
                cnt["cavity"] += 1
                cav_z.append(bt)
            else:
                cnt["seat"] += 1
    n = sum(cnt.values())
    # a ring cell is open when it reaches the same interior floor as the cavity under
    # the lid (the opening is wider than the lid); a sloping shoulder (teapot) stays
    # well above that floor
    floor = float(np.median(cav_z)) if cav_z else None
    ring_open = (sum(1 for z in ring_z if z <= floor + RING_FLOOR_FRAC * Hb)
                 if floor is not None else 0)
    r = {
        "ok": True, "n_lid_cells": n, "cells": dict(cnt),
        "cavity_frac": round(cnt["cavity"] / n, 3) if n else 0.0,
        "over_frac": round(cnt["over"] / n, 3) if n else 0.0,
        "none_frac": round(cnt["none"] / n, 3) if n else 0.0,
        "ring_hit": ring_hit, "ring_open_frac": round(ring_open / ring_hit, 3) if ring_hit else 0.0,
        "ring_low_frac": round(ring_low / ring_hit, 3) if ring_hit else 0.0,
        "ring_open": ring_open,
        "cavity_floor_z": None if floor is None else round(floor, 4),
        "base_h_m": round(Hb, 4), "depth_m": round(depth, 4),
        "lid_z": [round(float(llo[2]), 4), round(float(lhi[2]), 4)],
        "base_z": [round(float(blo[2]), 4), round(float(bhi[2]), 4)],
        "lid_xy_m": [round(float(s), 4) for s in size],
        "base_xy_m": [round(float(s), 4) for s in (bhi[:2] - blo[:2])],
        "n_lid_geoms": len(lid_g), "n_base_geoms": len(base_g),
    }
    # the lid's top is in the upper part of the base (its underside may reach deep: a
    # cold-brew lid carries its filter)
    r["lid_high"] = bool(lhi[2] >= blo[2] + LID_TOP_FRAC * Hb)
    r["seat_frac"] = round(cnt["seat"] / n, 3) if n else 0.0
    # a named lid resting flat on a base whose collider is solid (no cavity to find)
    r["caps_solid"] = bool(n >= MIN_LID_CELLS and r["seat_frac"] >= SEAT_MIN
                           and r["over_frac"] <= OVER_MAX and r["lid_high"])
    r["geo_ok"] = bool(n >= MIN_LID_CELLS and r["cavity_frac"] >= CAVITY_MIN
                       and r["over_frac"] <= OVER_MAX
                       and not (r["ring_open_frac"] > RING_OPEN_MAX
                                and ring_open >= RING_OPEN_MIN_CELLS)
                       and r["lid_high"])
    return r


def hints(asset: dict, lid_link_names: set[str]) -> dict:
    parts = [p for p in asset.get("parts") or [] if p.get("link") in lid_link_names]
    names = [str(p.get("name") or "") for p in parts]
    links = [ln for ln in asset.get("links") or [] if ln.get("name") in lid_link_names]
    obj = asset.get("object") or {}
    otext = " ".join(str(obj.get(k) or "") for k in ("name", "category", "text"))
    return {"lid_part_names": names[:6], "object": obj.get("name"),
            "category": obj.get("category"), **hint_flags(names, otext),
            "n_links": len(asset.get("links") or []), "n_lid_links": len(links)}


def scan_one(d: Path) -> dict | None:
    """One released dir -> a record for every up-prismatic verified joint (None if the
    asset has none)."""
    return scan_asset(json.loads((d / "asset.json").read_text()), model_xml(d), d)


def scan_asset(a: dict, xml: Path, d: Path) -> dict | None:
    """`scan_one` on an asset dict + its MJCF ``xml`` (a kept model with no export dir
    passes a pseudo `asset.json`: `refine.finalize.pseudo_asset`)."""
    if a.get("split") != "articulated":
        return None
    js = lid_joints(a)
    src = (a.get("source") or {}).get("dataset") or "?"
    if not js:
        return {"dir": str(d), "id": a.get("id"), "source": src, "n_up_prismatic": 0}
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml))
    dat = mujoco.MjData(m)
    mujoco.mj_forward(m, dat)
    out = []
    for j in js:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j["name"])
        if jid < 0:
            out.append({"joint": j["name"], "ok": False, "reason": "joint not in MJCF"})
            continue
        b = int(m.jnt_bodyid[jid])
        ax_w = dat.xmat[b].reshape(3, 3) @ m.jnt_axis[jid]
        bodies = subtree(m, b)
        names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, x) or "" for x in bodies}
        names |= {n[:-2] for n in names if n.endswith("_m")}
        parent = int(m.body_parentid[b])
        mm = mujoco.MjModel.from_xml_path(str(xml)) if len(js) > 1 else m
        dd = mujoco.MjData(mm)
        mujoco.mj_forward(mm, dd)
        geo = cap_geometry(mm, dd, b)
        h = hints(a, names)
        lid_mass = float(sum(m.body_mass[x] for x in bodies))
        rec = {"joint": j["name"], "ok": True, "lid_body": mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, b), "parent_body": mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, parent), "parent_is_root": int(m.body_weldid[parent]) == 0,
            "axis_world_z": round(float(ax_w[2]), 3), "range": [float(x) for x in m.jnt_range[jid]],
            "lid_mass_kg": round(lid_mass, 4),
            "total_mass_kg": round(float(m.body_mass[1:].sum()), 4),
            "n_sub_joints": int(sum(m.body_jntnum[x] for x in bodies)) - 1,
            **geo, **h}
        rec["candidate"] = decide(rec)
        out.append(rec)
    return {"dir": str(d), "id": a.get("id"), "source": src,
            "n_up_prismatic": len(js), "joints": out,
            "candidate": any(r.get("candidate") for r in out)}
