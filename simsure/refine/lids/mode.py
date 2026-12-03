"""Lift-off lid release mode (one of the final steps, `refine.finalize`): ``lid_mode=joint|detached``.

A lift-off lid (pot, jar, kettle, a box with a loose lid) is released two ways:

* ``joint`` (default): the lid on its prismatic joint in ``model.xml``, as built;
* ``detached``: also ``model_detached.xml`` = the lid on a free joint resting on the base
  (`refine.lids.detached.write_detached`: lid subtree -> top-level body, contacts live,
  seated on its collider).

The choice is a converter option (``Converter(lid_mode=...)``, or `[refine] lid_mode`
for drivers that build converters without kwargs) and an interaction-profile entry: each
lid gets ``{"part": <lid body>, "action": "lift_off", "joint", "lid_mode", "source":
"lids"}`` in ``convert_info.interactions`` (`core.profiles.MEASURED_INTERACTION_ACTIONS`:
written by the pipeline, never asked of the VLM), plus ``convert_info.lid_mode`` and
``convert_info.lids`` (the proposed ``asset.json`` ``lids[]`` entries).

Which joints are lids: the caller names them (a `refine.lids.detached` test record), or
:func:`detect` runs the `refine.lids.detect` rule on the finished model (verified-up
prismatic, the lid caps the base, plus a lid/container name hint).
"""
from __future__ import annotations

import json
from pathlib import Path

from simsure.core.profiles import LID_MODES, MEASURED_INTERACTION_ACTIONS
from simsure.core.fileio import atomic_json

DETACHED_XML = "model_detached.xml"
LID_ACTION = MEASURED_INTERACTION_ACTIONS[0]


def resolve(mode: str | None = None) -> str:
    """``mode``, else `[refine] lid_mode` (``SIMSURE_REFINE_LID_MODE``), else ``joint``;
    anything else raises."""
    from simsure import config as _config
    m = (mode or _config.load().refine.lid_mode or "joint").strip()
    if m not in LID_MODES:
        raise ValueError(f"lid_mode {m!r}; known: {LID_MODES}")
    return m


def interaction(lid_link: str, joint: str, mode: str) -> dict:
    """The interaction-profile entry of one lid."""
    return {"part": lid_link, "action": LID_ACTION, "joint": joint, "lid_mode": mode,
            "source": "lids"}


def detect(model_dir: Path, part_names: dict | None = None, otext: str = "") -> list[str]:
    """Lid joints of a finished model by the `refine.lids.detect` rule: a slide whose world
    axis is within 18 deg of up, whose subtree caps the rest (`cap_geometry`), with a
    lid/container hint from the lid's part names (``part_names`` = {label: name}) or the
    object text ``otext``."""
    import mujoco

    from simsure.refine.lids import detect as D
    xml = Path(model_dir) / "model.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    out = []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        b = int(m.jnt_bodyid[j])
        ax = d.xmat[b].reshape(3, 3) @ m.jnt_axis[j]
        if abs(float(ax[2])) < D.AXIS_UP_COS:
            continue
        mm = mujoco.MjModel.from_xml_path(str(xml))
        dd = mujoco.MjData(mm)
        mujoco.mj_forward(mm, dd)
        geo = D.cap_geometry(mm, dd, b)
        bodies = D.subtree(m, b)
        labels = set()
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) in bodies:
                n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if n.startswith("p"):
                    labels.add(n[1:].split("_")[0])
        names = [str((part_names or {}).get(k) or "") for k in sorted(labels)]
        rec = {**geo, **D.hint_flags(names, otext)}
        if D.decide(rec):
            out.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j))
    return out


def apply(model_dir: Path, mode: str, joints: list[str], uncarve: dict | None = None) -> dict:
    """Record ``mode`` on a finished model dir and, for ``detached``, write
    ``model_detached.xml`` for the first lid joint (one file holds one free lid; more
    lids ride as joints in it). ``uncarve`` = {joint: True} uses the lid's uncarved
    hulls (the `refine.lids.detached` test's pick). Updates ``convert_info.json``; returns the
    `lid_mode` record."""
    from simsure.refine.lids import detached as LD
    model_dir = Path(model_dir)
    mode = resolve(mode)
    rec: dict = {"lid_mode": mode, "lids": []}
    lids, inter = [], []
    for k, j in enumerate(joints):
        if mode == "detached" and k == 0:
            note = LD.write_detached(model_dir, j, uncarve=bool((uncarve or {}).get(j)))
            f = LD.export_field(note)
            f["files"] = {"joint": "model.xml", "detached": DETACHED_XML}
            lids.append(f)
            inter.append(interaction(note["lid_body"], j, mode))
        else:
            lids.append({"joint": j, "lid_modes": ["joint"]})
    info_p = model_dir / "convert_info.json"
    info = json.loads(info_p.read_text()) if info_p.is_file() else {}
    info["lid_mode"] = mode
    info["lids"] = lids
    from simsure.core import profiles as P
    info[P.INTERACTIONS_KEY] = [it for it in info.get(P.INTERACTIONS_KEY) or []
                                if it.get("source") != "lids"] + inter
    atomic_json(info_p, info)
    rec["lids"] = lids
    return rec
