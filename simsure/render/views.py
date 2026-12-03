"""The MuJoCo camera rig of the four-view renders.

The VLM prior views (`views.png`) and the dataset's training views
(`simsure.dataset.render_views`) share this rig, so framing, background and lighting agree.
Rendering needs the `[render]` extra and EGL or OSMesa.
"""
from __future__ import annotations

import numpy as np

#: Tile size, azimuths and elevation of the four views (`V0`..`V3`).
W = H = 560
AZIMUTHS = (25.0, 115.0, 205.0, 295.0)
ELEVATION = -16.0
#: Eye distance as a fraction of the bbox diagonal, tuned so the object fills the tile.
DIST_FRAC = 0.8

#: Sheet background, light grey rather than black, which is why the composite below
#: exists: MuJoCo clears to black, and a black-albedo asset on black is invisible however
#: it is lit (about 2 % of sheets). A near-black sheet does not make the VLM abstain; it
#: answers confidently from what it can see, and that answer picks the object's gates.
#: Light grey turns an unlit black object into a silhouette.
BG_LEVEL = 235

#: Below this 99th-percentile object brightness, lift the object's own pixels too: a
#: silhouette answers "what is this" but not "which way up", and some assets are dark
#: enough that no interior form survives. Lifting only the masked pixels leaves a
#: well-lit asset untouched.
DARK_P99 = 70.0


#: MuJoCo's free-camera `azimuth` is the direction the camera looks, so the eye lands
#: 180 deg opposite. A view's `az_deg` names where the eye sits (`eye_for`), so the
#: camera azimuth is `az_deg + 180`. View names are load-bearing: the prior speaks of
#: e.g. "hinge_edge left/right in view V0's camera frame".
AZIMUTH_OFFSET_DEG = 180.0


def eye_for(ctr, span: float, az_deg: float, el_deg: float = ELEVATION):
    """Where the camera eye sits for tile `az_deg`: the shared definition of a view."""
    th, el = np.radians(az_deg), np.radians(el_deg)
    return np.asarray(ctr, float) + DIST_FRAC * span * np.array(
        [np.cos(el) * np.cos(th), np.cos(el) * np.sin(th), -np.sin(el)])


def _tile(renderer, model, data, az: float, ctr, span: float) -> np.ndarray:
    import mujoco
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = ctr
    cam.distance = DIST_FRAC * span
    cam.azimuth = az + AZIMUTH_OFFSET_DEG
    cam.elevation = ELEVATION
    renderer.update_scene(data, camera=cam)
    return renderer.render()


def _on_background(rgb: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """`rgb` over a light background, using the segmentation mask, plus a dark lift.

    The mask has to come from segmentation, not from the colour: separating object
    from background by "is it black" is exactly the test that fails on the assets
    this exists for. MuJoCo writes the geom id in channel 0 and -1 where nothing was
    drawn, which is colour-independent by construction.
    """
    out = rgb.astype(np.float32)
    obj = seg[..., 0] >= 0
    out[~obj] = float(BG_LEVEL)
    o = out[obj]
    if o.size:
        p99 = float(np.percentile(o, 99))
        if p99 < DARK_P99:
            # Scale the object's own range up rather than adding a constant: adding
            # flattens what little form there is, scaling keeps the ordering. Capped
            # below the background so the silhouette edge survives the lift.
            out[obj] = np.clip(o * (110.0 / max(p99, 1.0)) + 25.0, 0, BG_LEVEL - 35)
    return out.astype(np.uint8)
