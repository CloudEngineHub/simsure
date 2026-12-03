"""Friction steps on a finished model:

- the release_v7 per-material friction stamp (`stamp_xml`); the release_v7 Converter it
  needs is built by the caller's source registry. `stamp_dir` applies it to one model dir
  (the composite release pipeline, `refine.release`);
- the v8 20 N frictionloss floor cap (`resize`).
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

GEOM = re.compile(r"<geom\b[^>]*?/?>")


PART = re.compile(r'^(?:p(\d+)_|handle_col_(\d+)_)')


def _root_body_geoms(xml: str) -> set[str]:
    """Names of geoms whose body is the first body under <worldbody> (the static base)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    wb = root.find("worldbody")
    base = wb.find("body") if wb is not None else None
    if base is None:
        return set()
    return {g.get("name") for g in base.findall("geom") if g.get("name")}


def handle_part(conv, info: dict) -> int | None:
    """The part `handle_bar` was cut from: the first of convert_info's
    `handle_part_names` matched to the converter's part labels."""
    names = info.get("handle_part_names") or []
    for want in names:
        for label, meta in (getattr(conv, "part_meta", None) or {}).items():
            if meta.get("name") == want:
                return int(label)
    return None


def stamp_xml(xml: str, conv, info: dict | None = None) -> tuple[str, dict]:
    """``xml`` with every friction attribute replaced by the friction rung's; and counts.
    ``info`` = the model's convert_info (names the handle's part)."""
    static_geoms = _root_body_geoms(xml)
    hp = handle_part(conv, info or {})
    stats = {"geoms": 0, "changed": 0, "no_part": 0}

    def sub(m):
        tag = m.group(0)
        if "friction=" not in tag:
            return tag
        name = (re.search(r'\bname="([^"]+)"', tag) or [None, ""])[1]
        # `handle_bar` + the carve's split pieces `handle_bar_s<i>`
        bar = name == "handle_bar" or name.startswith("handle_bar_s")
        is_handle = bar or name.startswith("handle_col_")
        pm = PART.match(name)
        if pm:
            p = int(pm.group(1) or pm.group(2))
        elif bar and hp is not None:
            p = hp
        else:
            stats["no_part"] += 1
            return tag
        stats["geoms"] += 1
        attr = conv._friction_attr(p, name in static_geoms, is_handle)
        new = re.sub(r'\s(friction|priority)="[^"]*"', "", tag)
        new = re.sub(r"(\s*/?>)$", attr + r"\1", new, count=1)
        stats["changed"] += new != tag
        return new
    return GEOM.sub(sub, xml), stats


def stamp_dir(d: Path, conv, rung: str) -> dict:
    """Stamp ``d/model.xml`` in place (`stamp_xml`, temp + rename) and record the counts in
    ``d/convert_info.json`` as `friction_stamp` (+ ``rung``), as the v8 rebuild does.
    ``conv`` = the release_v7 Converter of the asset, constructed only. Returns the counts."""
    import json
    d = Path(d)
    info = json.loads((d / "convert_info.json").read_text())
    xml, st = stamp_xml((d / "model.xml").read_text(), conv, info)
    for name, text in (("model.xml", xml),
                       ("convert_info.json",
                        json.dumps({**info, "friction_stamp": {**st, "rung": rung}},
                                   indent=1, default=str))):
        tmp = d / (name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, d / name)
    return st


def friction_map(xml: str) -> dict:
    out = {}
    for m in GEOM.finditer(xml):
        t = m.group(0)
        n = re.search(r'\bname="([^"]+)"', t)
        if not n:
            continue
        f = re.search(r'\bfriction="([^"]+)"', t)
        p = re.search(r'\bpriority="([^"]+)"', t)
        out[n.group(1)] = (f and f.group(1), p and p.group(1))
    return out


# --- the v8 frictionloss floor cap

G = 9.81


def _new_floor(j) -> tuple[float, bool]:
    from simsure.refine.convert import mjcf_edit
    return mjcf_edit.frictionloss_floor(j["m_leaf"] * G * j["r_cg"], j["rim_arm"])


def affected(j) -> bool:
    from simsure.refine.convert import mjcf_edit
    fl, capped = _new_floor(j)
    return capped and mjcf_edit.FRICTIONLOSS_K_GRAVITY * j["tau_g"] < j["frictionloss"] * 0.999


def _copy(src: Path, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_dir():
            (dst / f.name).symlink_to(f.resolve())       # meshes: read only
        else:
            shutil.copy2(f, dst / f.name)
    return dst


def resize(d: Path, cap: bool) -> list[dict]:
    """Re-size every joint's frictionloss in ``d/model.xml`` with the converter's own
    `_joint_resistance` (the release pipeline: frictionloss rung, k = friction_scale())."""
    from simsure.core import arms
    from simsure.refine.convert import build, mjcf_edit
    c = object.__new__(build.Converter)
    c.out, c.log = d, build.BuildLog()
    c.frictionloss_k = mjcf_edit.friction_scale()
    c.repairs = arms.Repairs(frictionloss=True)
    # the cap lives in `convert.mjcf_edit` (`frictionloss_floor` reads it there)
    from simsure.refine.convert import mjcf_edit as ME
    old = ME.FRICTIONLOSS_FLOOR_MAX_N
    if not cap:
        ME.FRICTIONLOSS_FLOOR_MAX_N = float("inf")
    try:
        xml = (d / "model.xml").read_text()
        out = c._joint_resistance(xml)
    finally:
        ME.FRICTIONLOSS_FLOOR_MAX_N = old
    tmp = d / "model.xml.tmp"
    tmp.write_text(out)
    os.replace(tmp, d / "model.xml")
    return c.log.joint_resistance

