"""`simsure render`: one PNG of a MuJoCo model, closed and open, visual and colliders.

A 2 x 2 sheet: columns = closed (the model's rest pose) and open (:func:`open_qpos`);
rows = the visual geoms and the colliders (each body in its own colour). A model with
nothing to open (rigid) gets one row: visual and colliders side by side. The camera is
`multiview.ThreeView`'s front three-quarter view; for a hinged part it turns (within
:data:`HINGE_SEARCH_DEG`) to where the part reads in both poses (:func:`_hinge_view`).
It is the same for all tiles, fit so the object (both poses) spans :data:`FILL` of a
tile.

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
#: tile edge colour
EDGE = (200, 200, 200)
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


#: share of its range a joint opens to, tried in order, when the full range would put its
#: part over a part an earlier joint opened (the folded arms of a pair of glasses)
OPEN_FRACTIONS = (1.0, 0.5)


def _box(m, d, geoms) -> np.ndarray:
    """World AABB (2 x 3) of ``geoms`` at the current `d` (mesh vertices, else the geom's
    local box corners)."""
    pts = _local_points(m, geoms)
    w = np.concatenate([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                        for g, v in zip(geoms, pts)])
    return np.stack([w.min(0), w.max(0)])


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Volume two AABBs share."""
    return float(np.prod(np.clip(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]), 0, None)))


def open_qpos(m) -> np.ndarray:
    """qpos with each limited hinge and slide at the end of its range farther from rest
    (`qpos0`); other joints at rest. Joints open in model order; one whose part (its body
    and the bodies below it) would then overlap a part an earlier joint opened, more than
    the two overlap at rest (bounding boxes), opens to the next of
    :data:`OPEN_FRACTIONS`, else stays at rest. Nested joints (a knob on a door) are
    never compared."""
    import mujoco
    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    opened: list[tuple[set, list]] = []                 # (bodies, geoms) opened so far
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) \
                or not m.jnt_limited[j]:
            continue
        a = m.jnt_qposadr[j]
        lo, hi = m.jnt_range[j]
        end = hi if abs(hi - q[a]) >= abs(lo - q[a]) else lo
        bodies = _subtree(m, int(m.jnt_bodyid[j]))
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]
        others = [(b, g) for b, g in opened if not (b & bodies)]
        if not geoms or not others:
            q[a] = end
            if geoms:
                opened.append((bodies, geoms))
            continue
        d.qpos[:] = m.qpos0
        mujoco.mj_forward(m, d)
        mine0 = _box(m, d, geoms)
        rest = [_overlap(mine0, _box(m, d, g)) for _b, g in others]
        for frac in OPEN_FRACTIONS:
            d.qpos[:] = q
            d.qpos[a] = m.qpos0[a] + frac * (end - m.qpos0[a])
            mujoco.mj_forward(m, d)
            mine = _box(m, d, geoms)
            vol = float(np.prod(mine[1] - mine[0])) or 1e-12
            if all(_overlap(mine, _box(m, d, g)) <= r + 0.01 * vol
                   for (_b, g), r in zip(others, rest)):
                q[a] = d.qpos[a]
                opened.append((bodies, geoms))
                break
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


def _subtree(m, bid: int) -> set[int]:
    """Body ``bid`` and every body below it."""
    under = {bid}
    for b in range(bid + 1, m.nbody):              # MuJoCo orders parents before children
        if m.body_parentid[b] in under:
            under.add(b)
    return under


def _subtree_geoms(m, bid: int) -> list[int]:
    """Geoms of body ``bid`` and every body below it (a leaf's geoms often sit in a child
    body)."""
    under = _subtree(m, bid)
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in under]


def _poses(m, d) -> list:
    """(closed, open) qpos (:func:`open_qpos`)."""
    return [m.qpos0.copy(), open_qpos(m)]


#: share of the tile the object's projected bounding box spans (larger side)
FILL = 0.76
#: how far (degrees, either way) the camera may turn from the opening side to show a
#: hinged part in both poses (:func:`_hinge_view`)
HINGE_SEARCH_DEG = 30
#: camera turn from the opening side for a sliding part: the front and one side show
SLIDE_VIEW_DEG = 18.0
#: camera elevation (degrees) for a part on a vertical hinge: the swing shows from above
HINGE_ELEVATION = -35.0
#: least share of its closed projected area a hinged part shows open (:func:`_hinge_view`)
HINGE_OPEN_SHARE = 0.6
#: opacity of the moving parts' closed pose drawn behind the open tile (:func:`_ghost`)
GHOST_ALPHA = 0.3


def _ghost(open_img: np.ndarray, open_seg: np.ndarray, shut_img: np.ndarray,
           shut_seg: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """The open tile with the moving geoms' closed pose faint where the open pose shows
    background, so the swing reads in one tile (a lone door seen from one side shows
    its travel only by comparing tiles). Same camera in both, so pixels line up."""
    was = np.isin(shut_seg[..., 0], moving) & (shut_seg[..., 0] >= 0)
    where = was & (open_seg[..., 0] < 0)
    out = open_img.astype(np.float32)
    out[where] = (1 - GHOST_ALPHA) * out[where] + GHOST_ALPHA * shut_img[where]
    return out.astype(np.uint8)


def _local_points(m, geoms) -> list[np.ndarray]:
    """Each geom's points in its own frame: mesh vertices, else its local box corners."""
    import mujoco
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    local = []
    for g in geoms:
        mid = int(m.geom_dataid[g])
        if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
            a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            local.append(np.asarray(m.mesh_vert[a:a + n], float))
        else:
            box = np.asarray(m.geom_aabb[g], float)
            local.append(box[:3] + corners * box[3:])
    return local


def _points(m, d, geoms, poses) -> np.ndarray:
    """World points of ``geoms`` over every pose in ``poses``: mesh vertices, else the
    corners of the geom's local box. Only the convex hull's vertices are kept: a
    projection's extremes lie on them."""
    import mujoco
    local = _local_points(m, geoms)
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


def _hinge_view(m, d, bid: int, poses, front: float, elevation: float) -> float:
    """Camera azimuth for a hinged part, within :data:`HINGE_SEARCH_DEG` of ``front``:
    the part closed as face-on as it gets while open it still shows at least
    :data:`HINGE_OPEN_SHARE` of that area (projected areas). The change in apparent width
    then shows the swing; a view at the same angle to both poses shows two mirror images,
    and the slide view's turn shows a door edge-on when closed. Without such a view:
    the largest area of the pose that shows least."""
    import mujoco
    from scipy.spatial import ConvexHull
    gs = _subtree_geoms(m, bid)
    clouds = []
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        clouds.append(np.concatenate([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                                      for g, v in zip(gs, _local_points(m, gs))]))
    rows = []
    for off in range(-HINGE_SEARCH_DEG, HINGE_SEARCH_DEG + 1, 5):
        _f, u, r = _axes(front + off, elevation)
        try:
            shut, open_ = (ConvexHull(c @ np.stack([r, u], 1)).volume for c in clouds)
        except Exception:                      # noqa: BLE001  flat part edge-on
            shut = open_ = 0.0
        rows.append((front + off, shut, open_))
    fit = [x for x in rows if x[2] >= HINGE_OPEN_SHARE * x[1] > 0]
    if fit:
        return float(max(fit, key=lambda x: x[1])[0])
    return float(max(rows, key=lambda x: min(x[1], x[2]))[0])


def render(model_xml: str | Path, out_png: str | Path, tile: int = TILE) -> Path:
    """Write the sheet of ``model_xml`` to ``out_png`` (2 x 2; 1 x 2 when nothing
    opens). Call with `MUJOCO_GL` set before mujoco is imported (:func:`pick_gl`);
    raises :class:`NoGL` when no context can be made."""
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
        rigid = np.allclose(poses[0], poses[1])
        if rigid:
            poses = poses[:1]                          # nothing opens: one pose
        bid = _target_body(m)
        d.qpos[:] = poses[0]
        try:
            view = ThreeView(m, d, target_body=mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_BODY, bid) if bid is not None else None,
                w=tile, h=tile)
        except Exception as e:                                       # noqa: BLE001
            raise NoGL(f"{no_gl_message()}; MuJoCo said: {type(e).__name__}: {e}") from e
        cam = view.cams[0]                             # ThreeView's front three-quarter
        front = None if rigid else _opening_azimuth(m, d, bid, poses)
        if front is not None:
            hinge = [j for j in range(m.njnt) if m.jnt_bodyid[j] == bid
                     and int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_HINGE]
            if hinge:
                d.qpos[:] = poses[0]
                mujoco.mj_forward(m, d)
                if abs(float(d.xaxis[hinge[0]][2])) > 0.7:
                    # a door's swing reads from above
                    cam.elevation = HINGE_ELEVATION
                cam.azimuth = _hinge_view(m, d, bid, poses, front, cam.elevation)
            else:
                cam.azimuth = front + SLIDE_VIEW_DEG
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
        xpos = []
        for q in poses:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            xpos.append(d.geom_xpos.copy())
        # geoms that move between the poses: drawn faint at their closed place when open
        moving = np.flatnonzero(np.abs(xpos[0] - xpos[-1]).max(1) > 1e-6)
        shut = None
        for state, q in zip(("closed", "open"), poses):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            view.renderer.update_scene(d, camera=cam, scene_option=opt)
            rgb = view.renderer.render().copy()
            view.renderer.enable_segmentation_rendering()
            seg = view.renderer.render().copy()
            view.renderer.disable_segmentation_rendering()
            # light background, dark assets lifted: the dataset views' rule
            arr = _on_background(rgb, seg)
            if shut is None:
                shut = (arr, seg)
            else:
                arr = _ghost(arr, seg, shut[0], shut[1], moving)
            img = Image.fromarray(arr)
            draw = ImageDraw.Draw(img)
            draw.text((8, 6), label if rigid else f"{label}, {state}", fill=(30, 30, 30))
            # tile edges: an open part near one is not read as touching the next tile
            draw.rectangle((0, 0, img.width - 1, img.height - 1), outline=EDGE)
            cells.append(np.asarray(img))
        view.close()
        rows.append(np.hstack(cells))
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.hstack(rows) if rigid else np.vstack(rows)).save(out_png)
    return out_png
