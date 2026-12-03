"""`simsure render`: one PNG of a MuJoCo model, closed and open, visual and colliders.

A 2 x 2 sheet: columns = closed (the model's rest pose) and open (every limited hinge and
slide at the end of its range farther from rest); rows = the visual geoms and the
colliders (each body in its own colour). The camera is `multiview.ThreeView`'s front
three-quarter view, the same for all four tiles, fit so the object (both poses) spans
:data:`FILL` of a tile.

Rendering needs OpenGL. Headless, MuJoCo uses EGL (GPU) or OSMesa (CPU) through
`MUJOCO_GL`; :func:`pick_gl` finds one that works before mujoco is imported.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

#: headless backends tried in order when `MUJOCO_GL` is unset (Linux)
HEADLESS = ("egl", "osmesa")
#: tile size (px)
TILE = 480
#: collider colours, one per body (cycled)
PALETTE = np.array([[0.90, 0.45, 0.20], [0.20, 0.55, 0.90], [0.30, 0.75, 0.35],
                    [0.85, 0.30, 0.60], [0.95, 0.80, 0.25], [0.50, 0.40, 0.85]])

_PROBE = ("import mujoco; m = mujoco.MjModel.from_xml_string("
          "'<mujoco><worldbody><geom size=\"1\"/></worldbody></mujoco>'); "
          "r = mujoco.Renderer(m, 8, 8); r.update_scene(mujoco.MjData(m)); r.render()")


class NoGL(RuntimeError):
    """No OpenGL backend can render here."""


def gl_works(backend: str | None) -> bool:
    """Can mujoco render with ``MUJOCO_GL=backend`` (None: unset)? Probed in a child
    process: a failed backend cannot be swapped once mujoco is imported."""
    env = dict(os.environ)
    env.pop("MUJOCO_GL", None)
    if backend:
        env["MUJOCO_GL"] = backend
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True,
                           timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def pick_gl() -> str | None:
    """The `MUJOCO_GL` to render with: the environment's if set and working, else the
    first of :data:`HEADLESS` that works (Linux), else the platform default (""). None when
    nothing works (`MUJOCO_GL=disable` included)."""
    env = os.environ.get("MUJOCO_GL")
    if env is not None:
        return env if env.lower() != "disable" and gl_works(env) else None
    if sys.platform.startswith("linux"):
        tries = (*HEADLESS, "glfw") if os.environ.get("DISPLAY") else HEADLESS
        return next((b for b in tries if gl_works(b)), None)
    return "" if gl_works(None) else None


def no_gl_message() -> str:
    got = os.environ.get("MUJOCO_GL")
    return ("no OpenGL backend can render here"
            + (f" (MUJOCO_GL={got})" if got is not None else " (tried MUJOCO_GL=egl, osmesa)")
            + ". Use MUJOCO_GL=egl with a GPU driver, or MUJOCO_GL=osmesa with OSMesa "
              "installed (e.g. apt install libosmesa6); `simsure doctor` lists what it finds")


def open_qpos(m) -> np.ndarray:
    """qpos with every limited hinge and slide at the end of its range farther from
    rest (`qpos0`); other joints at rest."""
    import mujoco
    q = m.qpos0.copy()
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) \
                or not m.jnt_limited[j]:
            continue
        a = m.jnt_qposadr[j]
        lo, hi = m.jnt_range[j]
        q[a] = hi if abs(hi - q[a]) >= abs(lo - q[a]) else lo
    return q


def _collides(m) -> np.ndarray:
    return (m.geom_contype != 0) | (m.geom_conaffinity != 0)


def _only(m, show: np.ndarray, colour_by_body: bool) -> None:
    """Hide every geom not in ``show`` (group 5, switched off in the scene); colour the
    shown ones by body."""
    m.geom_group[~show] = 5
    if colour_by_body:
        for g in np.flatnonzero(show):
            m.geom_matid[g] = -1
            m.geom_rgba[g] = [*PALETTE[m.geom_bodyid[g] % len(PALETTE)], 1.0]


def _target_body(m) -> int | None:
    """The body of the first hinge or slide (the view faces the side it opens to)."""
    import mujoco
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            return int(m.jnt_bodyid[j])
    return None


def _subtree_geoms(m, bid: int) -> list[int]:
    """Geoms of body ``bid`` and every body below it (a leaf's geoms often sit in a child
    body)."""
    under = {bid}
    for b in range(bid + 1, m.nbody):              # MuJoCo orders parents before children
        if m.body_parentid[b] in under:
            under.add(b)
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in under]


def _poses(m, d) -> list:
    """(closed, open) qpos (:func:`open_qpos`)."""
    return [m.qpos0.copy(), open_qpos(m)]


#: share of the tile the object's projected bounding box spans (larger side)
FILL = 0.8


def _points(m, d, geoms, poses) -> np.ndarray:
    """World points of ``geoms`` over every pose in ``poses``: mesh vertices, else the
    corners of the geom's local box. Only the convex hull's vertices are kept: a
    projection's extremes lie on them."""
    import mujoco
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    local = []
    for g in geoms:
        mid = int(m.geom_dataid[g])
        if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            v = np.asarray(m.mesh_vert[a:a + n], float)
            local.append(v)
        else:
            box = np.asarray(m.geom_aabb[g], float)
            local.append(box[:3] + corners * box[3:])
    out = []
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        for g, v in zip(geoms, local):
            out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    if not out:
        return np.zeros((1, 3))
    pts = np.concatenate(out)
    try:
        from scipy.spatial import ConvexHull
        return pts[ConvexHull(pts).vertices]
    except Exception:                      # noqa: BLE001  flat or tiny sets: keep all
        return pts


def _axes(azimuth: float, elevation: float) -> tuple:
    """(forward, up, right) of a MuJoCo free camera at these angles (degrees)."""
    a, e = np.radians(azimuth), np.radians(elevation)
    f = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    u = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
    return f, u, np.cross(f, u)


def project(pts, lookat, distance, azimuth, elevation, fovy, aspect=1.0) -> np.ndarray:
    """``pts`` in normalized image coordinates ([-1, 1] spans the tile) for a free
    camera with this lookat, distance and angles, and vertical field of view ``fovy``
    (degrees)."""
    f, u, r = _axes(azimuth, elevation)
    rel = np.asarray(pts, float) - np.asarray(lookat, float)
    z = distance + rel @ f
    t = np.tan(np.radians(fovy) / 2)
    return np.stack([rel @ r / (z * t * aspect), rel @ u / (z * t)], 1)


def fit_camera(pts, azimuth, elevation, fovy, aspect=1.0, fill=FILL) -> tuple:
    """(lookat, distance) that centre ``pts`` in the tile and make their projected
    bounding box span ``fill`` of it along its larger side, the view direction kept."""
    pts = np.asarray(pts, float)
    f, u, r = _axes(azimuth, elevation)
    t = np.tan(np.radians(fovy) / 2)
    c = (pts.min(0) + pts.max(0)) / 2
    dist = 1.0
    for _ in range(8):
        near = float(np.max(-(pts - c) @ f))        # every point must stay in front
        span = float(np.max(np.linalg.norm(pts - c, axis=1))) or 1e-3

        def extent(dd):
            p = project(pts, c, dd, azimuth, elevation, fovy, aspect)
            return max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) / 2

        lo, hi = max(near, 0.0) + 1e-3 * span, near + 1e3 * span
        for _ in range(60):                          # extent falls as the camera backs off
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if extent(mid) > fill else (lo, mid)
        dist = hi
        p = project(pts, c, dist, azimuth, elevation, fovy, aspect)
        off = (p.min(0) + p.max(0)) / 2
        if np.abs(off).max() < 1e-4:
            break
        c = c + r * off[0] * t * aspect * dist + u * off[1] * t * dist
    return c, dist


def _opening_azimuth(m, d, bid: int | None, poses) -> float | None:
    """Camera azimuth facing the side body ``bid`` opens toward (its geoms' centre moves
    from the closed to the open pose), with `multiview.front_azimuth`'s convention; None
    when it does not move sideways. A drawer's centre sits inside the body at rest, so
    `front_azimuth`'s rest-pose rule can face its back."""
    import mujoco
    gs = _subtree_geoms(m, bid) if bid is not None else []
    if not gs:
        return None
    pos = []
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        pos.append(np.mean([d.geom_xpos[g] for g in gs], 0))
    v = (pos[1] - pos[0])[:2]
    if np.linalg.norm(v) < 1e-6:
        return None
    return float(np.degrees(np.arctan2(-v[1], -v[0])))


def render(model_xml: str | Path, out_png: str | Path, tile: int = TILE) -> Path:
    """Write the 2 x 2 sheet of ``model_xml`` to ``out_png``. Call with `MUJOCO_GL` set
    before mujoco is imported (:func:`pick_gl`); raises :class:`NoGL` when no context
    can be made."""
    import mujoco
    from PIL import Image, ImageDraw
    from simsure.render.multiview import ThreeView
    from simsure.render.views import _on_background

    rows = []
    for label, colour in (("visual", False), ("colliders", True)):
        m = mujoco.MjModel.from_xml_path(str(model_xml))
        col = _collides(m)
        planes = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        if not colour and not (~col & ~planes).any():
            # no visual-only geom (a model whose colliders are its look, or a released
            # asset before its visual meshes are placed): the colliders, as authored
            label, show = "visual = colliders", np.ones_like(col)
        else:
            show = col if colour else ~col
        show &= ~planes
        _only(m, show, colour)
        d = mujoco.MjData(m)
        poses = _poses(m, d)
        bid = _target_body(m)
        d.qpos[:] = poses[0]
        try:
            view = ThreeView(m, d, target_body=mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_BODY, bid) if bid is not None else None,
                w=tile, h=tile)
        except Exception as e:                                       # noqa: BLE001
            raise NoGL(f"{no_gl_message()}; MuJoCo said: {type(e).__name__}: {e}") from e
        cam = view.cams[0]                             # ThreeView's front three-quarter
        front = _opening_azimuth(m, d, bid, poses)
        if front is not None:
            cam.azimuth = front + 18.0
        # Framed on every geom in both poses, so the open leaf stays in the tile and all
        # four tiles share one scale.
        lookat, dist = fit_camera(_points(m, d, np.flatnonzero(~planes), poses),
                                  cam.azimuth, cam.elevation, float(m.vis.global_.fovy))
        cam.lookat[:] = lookat
        cam.distance = dist
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 1
        opt.geomgroup[5] = 0
        cells = []
        for state, q in zip(("closed", "open"), poses):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            view.renderer.update_scene(d, camera=cam, scene_option=opt)
            rgb = view.renderer.render().copy()
            view.renderer.enable_segmentation_rendering()
            seg = view.renderer.render().copy()
            view.renderer.disable_segmentation_rendering()
            # light background, dark assets lifted: the dataset views' rule
            img = Image.fromarray(_on_background(rgb, seg))
            ImageDraw.Draw(img).text((8, 6), f"{label}, {state}", fill=(30, 30, 30))
            cells.append(np.asarray(img))
        view.close()
        rows.append(np.hstack(cells))
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(out_png)
    return out_png
