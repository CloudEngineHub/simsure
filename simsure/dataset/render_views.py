"""Render an asset's training views from the released model, in its rest pose.

The VLM prior's `views.png` shows the object as the source authored it. That is right for
"what is this object" but wrong as a training image. The rest-pose refinement turns a
standing asset that does not settle as authored onto a support face it rests on, so the
released asset can stand differently from the source. A generator conditioned on an image
in one pose and supervised with geometry in another learns the mismatch.

So `simsure export --render` renders the views from `sim/fixed_main`:

* **the rest pose**: the rest-pose step writes its rotation into the MJCF and re-levels
  the base so the lowest collider sits at z=0 (`simsure.sim.restpose`). At `qpos0` the
  model already stands as it rests.
* **the default joint values**: a fresh `MjData` is `qpos0`, so every joint sits at its
  rest value and no door is half-open. The joint range and direction refinements can
  rewrite ranges and signs, so the source's default pose is not always the released one.

Camera, framing, background and dark-object lift come from `simsure.render.views`, so
they are defined once. No view label is drawn on the tiles: the prior views label
their tiles so a VLM can name a view, which a training image does not need.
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
#: `images/` is the released asset (what `simsure export --render` writes).
#: `images_as_shipped/` is the same four cameras on the model before any refinement (the
#: object as the source authored it), to compare the two.
STATES = {
    "images": ("fixed/main", "the shipped asset: stable pose, default articulation"),
    "images_as_shipped": ("converted", "as PhysXVerse authored it: no repairs, so the "
                                       "pose is theirs and may not be upright"),
}


def open_qpos(model, qpos0) -> list[float]:
    """Every limited hinge/slide joint at the limit FARTHER from its rest value (the
    "open" renders). Free, ball and unlimited joints stay at rest."""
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
    # qpos0, untouched: the rest pose written into the MJCF, every joint at rest.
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
