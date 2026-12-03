"""Render each object's training views from the SHIPPED asset, in its stable pose.

The staged `views.png` of the VLM prior stage is rendered on the baseline arm, which is
right for "what is this object" but wrong for a training condition: the `rest_pose`
repair stands the object up, so it changes appearance by definition. On PhysXVerse, 46 %
of rigid props never come to rest as authored, so the baseline view often shows the asset
on its side while the released asset stands upright. Conditioning a generator on an image
in one pose and supervising it with geometry in another teaches the mismatch.

So the views ship re-rendered from `fixed/main`:

* **the stable pose** — `rest_pose` is inside the main prefix, and `restpose.py` bakes
  the rotation into the MJCF and re-levels the base so the lowest collider sits at z=0.
  At `qpos0` the model is therefore already standing as it rests;
* **the default articulation** — a fresh `MjData` is `qpos0`, so every joint sits at its
  rest value and no door is rendered half-open. This matters more here than at the prior
  stage: `joint_range`, `degenerate_range` and `joint_direction` all rewrite ranges and
  signs, so the baseline arm's default pose is not necessarily the shipped asset's.

The camera geometry, framing, background and lighting are `simsure.render.views`' (the
prior views' rig), imported rather than re-derived — they carry fixes (real extent from `geom_rbound` rather than
`model.stat.extent` or geom origins, offscreen buffer size, headlight levels) that a
second copy would lose. The one thing not reused is the `V0 az25` label burned into each
tile: it exists so a VLM can name a view, and it has no business in a training image.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from simsure.render import views as pb


#: Where each render goes, and what state it depicts.
#:
#: `images/` is the training condition and is the released asset. `images_as_shipped/` is
#: the same four cameras on the baseline arm (the object as the source authored it, before
#: any repair), kept because the pair is the evidence for the repair.
STATES = {
    "images": ("fixed/main", "the shipped asset: stable pose, default articulation"),
    "images_as_shipped": ("converted", "as PhysXVerse authored it: no repairs, so the "
                                       "pose is theirs and may not be upright"),
}


def open_qpos(model, qpos0) -> list[float]:
    """Every limited hinge/slide joint at the limit FARTHER from its rest value (the
    "open" state renders); free/ball joints and unlimited joints
    stay at rest."""
    import mujoco
    q = list(qpos0)
    for j in range(model.njnt):
        if int(model.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        if not model.jnt_limited[j]:
            continue
        a = int(model.jnt_qposadr[j])
        lo, hi = (float(x) for x in model.jnt_range[j])
        q[a] = hi if abs(hi - q[a]) >= abs(lo - q[a]) else lo
    return q


def render_object(asset_dir: Path, out_dir: Path, *, state: str = "images",
                  articulation: str = "closed") -> dict:
    """Write `view_NN.png` + `views_meta.json` for one asset state. ``articulation``
    "open" poses every limited joint at its far limit (`open_qpos`); the camera is framed
    on the closed pose either way, so closed/open views of one object line up."""
    import imageio.v2 as imageio
    import mujoco

    xml = Path(asset_dir) / "model.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), pb.W)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), pb.H)
    model.vis.headlight.ambient[:] = 0.6
    model.vis.headlight.diffuse[:] = 0.8
    model.vis.headlight.specular[:] = 0.1

    data = mujoco.MjData(model)
    # qpos0, untouched: the baked stable pose and every joint at its rest value.
    mujoco.mj_forward(model, data)
    qpos0 = [float(x) for x in data.qpos]

    r = np.asarray(model.geom_rbound, float)[:, None]
    xp = np.asarray(data.geom_xpos, float)
    lo, hi = (xp - r).min(0), (xp + r).max(0)
    ctr = 0.5 * (lo + hi)
    span = float(np.linalg.norm(hi - lo)) or 1.0
    posed = qpos0
    if articulation == "open":
        posed = open_qpos(model, qpos0)
        data.qpos[:] = posed
        mujoco.mj_forward(model, data)
        # frame both states: the open leaf may reach past the closed bounds
        xp = np.asarray(data.geom_xpos, float)
        lo, hi = np.minimum(lo, (xp - r).min(0)), np.maximum(hi, (xp + r).max(0))
        ctr = 0.5 * (lo + hi)
        span = float(np.linalg.norm(hi - lo)) or 1.0

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    renderer = mujoco.Renderer(model, height=pb.H, width=pb.W)
    try:
        for i, az in enumerate(pb.AZIMUTHS):
            renderer.disable_segmentation_rendering()
            rgb = pb._tile(renderer, model, data, az, ctr, span).copy()
            renderer.enable_segmentation_rendering()
            seg = pb._tile(renderer, model, data, az, ctr, span).copy()
            img = pb._on_background(rgb, seg)          # NO _label: see the docstring
            p = out_dir / f"view_{i:02d}.png"
            tmp = out_dir / f".view_{i:02d}.tmp{os.getpid()}.png"
            imageio.imwrite(tmp, img)
            os.replace(tmp, p)
            written.append(p.name)
    finally:
        renderer.close()

    src, depicts = STATES.get(state, (str(asset_dir), "unknown state"))
    meta = {
        "renderer": "mujoco",
        "rendered_from": src,
        "depicts": depicts,
        "pose": ("stable (rest_pose baked into the MJCF; base re-levelled to z=0)"
                 if state == "images" else
                 "the SOURCE's own pose — no rest_pose repair, so it may not be upright"),
        "articulation": ("open — every limited hinge/slide at its far limit"
                         if articulation == "open" else
                         "qpos0 — every joint at its rest value, nothing part-open"),
        "qpos0": qpos0,
        "qpos": posed,
        "tile_w": pb.W, "tile_h": pb.H,
        "background": pb.BG_LEVEL, "dark_lift_p99": pb.DARK_P99,
        "elevation_deg": pb.ELEVATION, "dist_frac": pb.DIST_FRAC,
        "azimuth_offset_deg": pb.AZIMUTH_OFFSET_DEG,
        "labels_burned_in": False,
        "views": [{"index": i, "azimuth_deg": az,
                   "file": f"view_{i:02d}.png",
                   "eye": pb.eye_for(ctr, span, az).tolist(),
                   "lookat": [float(x) for x in ctr]}
                  for i, az in enumerate(pb.AZIMUTHS)],
    }
    tmp = out_dir / f"views_meta.tmp{os.getpid()}.json"
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, out_dir / "views_meta.json")
    return {"views": len(written), "files": written}
