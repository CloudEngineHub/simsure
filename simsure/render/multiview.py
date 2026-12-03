"""Three-view (front / side / back) tiled rendering, for videos and `simsure render`.

A video should show the object from several sides at once: a door that opens away
from the camera looks like nothing happened in a single view. One ``mujoco.Renderer``
renders the same frame from three azimuths, and the tiles are stacked side by side
into one wide frame (3 x 640x480 -> 1920x480).
"""
from __future__ import annotations

import numpy as np
import mujoco

W, H = 640, 480


def front_azimuth(model, data, target_body: str | None) -> float:
    """Azimuth looking at the object's front (the side of the moving leaf)."""
    mujoco.mj_forward(model, data)
    # visual geoms only (group<3): the group-3 collider hulls extend deep into the
    # carcass and drag the centroid backwards, flipping the "front" 180 deg.
    vis = [g for g in range(model.ngeom) if model.geom_group[g] < 3] or list(range(model.ngeom))
    allc = np.array([data.geom_xpos[g] for g in vis]).mean(0)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_body or "")
    gp = [data.geom_xpos[g] for g in vis if model.geom_bodyid[g] == bid]
    if not gp:
        gp = [data.geom_xpos[g] for g in range(model.ngeom) if model.geom_bodyid[g] == bid]
    frontc = np.mean(gp, 0) if gp else allc + np.array([-1.0, 0, 0])
    d = (frontc - allc)[:2]
    if np.linalg.norm(d) < 1e-6:
        d = np.array([-1.0, 0.0])
    return float(np.degrees(np.arctan2(-d[1], -d[0])))


class ThreeView:
    """Renders front / side / back tiles of the current MuJoCo state.

    Two camera modes:
      * geometric (default): front derived from the leaf centroid at construction
        time. Offsets (18, 90, 198), 640x480 tiles.
      * baked (``info`` with ``front_azimuth``/``bbox_min``/``bbox_max``, e.g. from
        `convert_info.json`): cameras fully set by the asset file, so every render of
        the asset is framed the same. Offsets (0, 90, 180), 420x480 tiles.
    """

    def __init__(self, model, data=None, target_body=None, lookat=None, distance=None,
                 elevation=-16.0, info=None, w=None, h=None):
        baked = bool(info) and "front_azimuth" in info
        self.w = w or (420 if baked else W)
        self.h = h or H
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), self.w)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), self.h)
        hl = model.vis.headlight
        hl.ambient[:] = [.5, .5, .5]; hl.diffuse[:] = [.8, .8, .8]; hl.specular[:] = [.3, .3, .3]
        self.renderer = mujoco.Renderer(model, height=self.h, width=self.w)
        if baked:
            lo = np.array(info["bbox_min"]); hi = np.array(info["bbox_max"])
            ctr = (lo + hi) / 2.0
            dist = distance or float(np.linalg.norm(hi - lo)) * 1.7
            front = float(info["front_azimuth"])
            offs, elev = (0.0, 90.0, 180.0), (-18.0 if elevation == -16.0 else elevation)
        else:
            if data is None:
                raise ValueError("geometric mode needs `data` (or pass a baked `info`)")
            mujoco.mj_forward(model, data)
            pts = np.array([data.geom_xpos[g] for g in range(model.ngeom)])
            ctr = 0.5 * (pts.min(0) + pts.max(0)) if lookat is None else np.asarray(lookat)
            span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
            dist = distance or 1.7 * span
            front = front_azimuth(model, data, target_body)
            offs, elev = (18.0, 90.0, 198.0), elevation   # front 3/4, side, back 3/4
        self.cams = []
        for off in offs:
            c = mujoco.MjvCamera()
            c.type = mujoco.mjtCamera.mjCAMERA_FREE
            c.lookat[:] = ctr
            c.distance = dist
            c.azimuth = front + off
            c.elevation = elev
            self.cams.append(c)

    def frame(self, data) -> np.ndarray:
        tiles = []
        for c in self.cams:
            self.renderer.update_scene(data, camera=c)
            tiles.append(self.renderer.render().copy())
        return np.hstack(tiles)

    def close(self):
        try:
            self.renderer.close()
        except Exception:
            pass
