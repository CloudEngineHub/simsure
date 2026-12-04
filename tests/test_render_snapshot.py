"""`simsure render` (`render.snapshot`): the open pose, the no-GL error, and one real
render where OpenGL works (skipped elsewhere, e.g. CI's `MUJOCO_GL=disable`)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from simsure import cli
from simsure.render import snapshot as S

ROOT = Path(__file__).resolve().parents[1]
CABINET = ROOT / "examples" / "cabinet_mjcf" / "cabinet.xml"

JOINTS = """<mujoco><compiler angle="radian"/><worldbody><body>
  <joint name="door" type="hinge" range="-1.5 0.2"/><geom size=".1"/>
  <body pos="1 0 0"><joint name="drawer" type="slide" range="0 0.3"/><geom size=".1"/>
  <body pos="1 0 0"><joint name="spin" type="hinge" limited="false"/><geom size=".1"/>
  </body></body></body></worldbody></mujoco>"""


def test_open_pose_takes_each_joint_to_its_far_end():
    m = mujoco.MjModel.from_xml_string(JOINTS)
    assert np.allclose(S.open_qpos(m), [-1.5, 0.3, 0.0])     # unlimited: stays at rest


#: two arms on hinges 0.2 m apart that fold toward each other: at full range each lies
#: across the other's place
GLASSES = """<mujoco><compiler angle="radian"/><worldbody>
  <body name="frame"><geom type="box" size=".02 .15 .02"/>
  <body name="left" pos="0 .1 0"><joint name="l" type="hinge" axis="0 0 1" range="-1.6 0"/>
    <geom type="box" pos=".15 0 0" size=".15 .01 .01"/></body>
  <body name="right" pos="0 -.1 0"><joint name="r" type="hinge" axis="0 0 1" range="0 1.6"/>
    <geom type="box" pos=".15 0 0" size=".15 .01 .01"/></body>
  </body></worldbody></mujoco>"""


def test_open_pose_keeps_parts_from_folding_onto_each_other():
    """The first arm folds fully; the second, which would then lie over it, opens part
    way or stays at rest. Two drawers side by side both open fully."""
    m = mujoco.MjModel.from_xml_string(GLASSES)
    q = S.open_qpos(m)
    assert q[0] == pytest.approx(-1.6)
    assert 0 <= q[1] < 1.6 * S.OPEN_FRACTIONS[0]
    drawers = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><geom type="box" size=".3 .3 .3"/>'
        '<body pos="0 -.15 0"><joint type="slide" axis="1 0 0" range="0 .3"/>'
        '<geom type="box" size=".3 .14 .1"/></body>'
        '<body pos="0 .15 0"><joint type="slide" axis="1 0 0" range="0 .3"/>'
        '<geom type="box" size=".3 .14 .1"/></body></body></worldbody></mujoco>')
    assert np.allclose(S.open_qpos(drawers), [0.3, 0.3])


def test_a_door_is_seen_near_face_on_closed_and_turned_open():
    """The hinge view: the closed leaf as face-on as the window allows while the open
    leaf keeps `HINGE_OPEN_SHARE` of that area, so the two tiles differ in width (a view
    at the same angle to both poses shows two mirror images)."""
    from scipy.spatial import ConvexHull
    m = mujoco.MjModel.from_xml_path(str(CABINET))
    d = mujoco.MjData(m)
    poses = S._poses(m, d)
    bid = S._target_body(m)
    front = S._opening_azimuth(m, d, bid, poses)
    az = S._hinge_view(m, d, bid, poses, front, S.HINGE_ELEVATION)
    assert abs(az - front) <= S.HINGE_SEARCH_DEG
    _f, u, r = S._axes(az, S.HINGE_ELEVATION)
    gs = S._subtree_geoms(m, bid)
    area = []
    for q in poses:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        pts = np.concatenate([v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                              for g, v in zip(gs, S._local_points(m, gs))])
        area.append(ConvexHull(pts @ np.stack([r, u], 1)).volume)
    assert area[1] >= S.HINGE_OPEN_SHARE * area[0] - 1e-9
    assert area[1] < 0.95 * area[0]


def test_no_gl_is_a_one_line_usage_error(monkeypatch, capsys):
    monkeypatch.setenv("MUJOCO_GL", "disable")
    assert S.pick_gl() is None
    assert cli.main(["render", str(CABINET)]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "MUJOCO_GL=osmesa" in err


def _gl_env() -> dict | None:
    """An env that renders here, or None (CI sets `MUJOCO_GL=disable`)."""
    if os.environ.get("MUJOCO_GL", "").lower() == "disable":
        return None
    gl = S.pick_gl()
    if gl is None:
        return None
    return {**os.environ, "MUJOCO_GL": gl, "PYTHONPATH": str(ROOT)} if gl else \
        {**os.environ, "PYTHONPATH": str(ROOT)}


def test_render_writes_closed_and_open_visual_and_collider_tiles(tmp_path):
    env = _gl_env()
    if env is None:
        pytest.skip("no OpenGL here (MUJOCO_GL=disable, or neither EGL nor OSMesa works)")
    from PIL import Image
    out = tmp_path / "cab.png"
    r = subprocess.run([sys.executable, "-m", "simsure", "render", str(CABINET), "--out",
                        str(out), "--size", "96"], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    img = np.asarray(Image.open(out))
    assert img.shape[:2] == (192, 192)
    tiles = [img[y:y + 96, x:x + 96].astype(int) for y in (0, 96) for x in (0, 96)]
    assert all(t.std() > 5 for t in tiles)                      # something was drawn
    assert np.abs(tiles[0] - tiles[1]).mean() > 1               # the door opened


def test_a_rigid_model_renders_one_pose(tmp_path):
    """Nothing opens: one row, visual and colliders, no closed / open pair."""
    env = _gl_env()
    if env is None:
        pytest.skip("no OpenGL here (MUJOCO_GL=disable, or neither EGL nor OSMesa works)")
    from PIL import Image
    box = tmp_path / "box.xml"
    box.write_text('<mujoco><worldbody><body><geom type="box" size=".1 .2 .3"/>'
                   '<geom type="sphere" size=".1" pos="0 0 .4" contype="0" conaffinity="0"/>'
                   '</body></worldbody></mujoco>')
    out = tmp_path / "box.png"
    r = subprocess.run([sys.executable, "-m", "simsure", "render", str(box), "--out",
                        str(out), "--size", "96"], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    assert np.asarray(Image.open(out)).shape[:2] == (96, 192)


def test_fit_camera_centres_the_object_and_spans_the_fill_share():
    """Both poses of the cabinet, framed for the render's view: the projected box spans
    `FILL` of the tile on its larger side, centred."""
    m = mujoco.MjModel.from_xml_path(str(CABINET))
    d = mujoco.MjData(m)
    pts = S._points(m, d, np.arange(m.ngeom), S._poses(m, d))
    fovy = float(m.vis.global_.fovy)
    for az, el in ((30.0, -16.0), (-150.0, -16.0)):
        c, dist = S.fit_camera(pts, az, el, fovy)
        p = S.project(pts, c, dist, az, el, fovy)
        assert max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) / 2 == pytest.approx(S.FILL, abs=1e-3)
        assert np.abs((p.min(0) + p.max(0)) / 2).max() < 1e-3


def test_render_fills_most_of_each_tile(tmp_path):
    """The drawn object (non-background pixels) in both poses spans most of the tile,
    in each row."""
    env = _gl_env()
    if env is None:
        pytest.skip("no OpenGL here (MUJOCO_GL=disable, or neither EGL nor OSMesa works)")
    from PIL import Image
    from simsure.render.views import BG_LEVEL
    out, n = tmp_path / "cab.png", 200
    r = subprocess.run([sys.executable, "-m", "simsure", "render", str(CABINET), "--out",
                        str(out), "--size", str(n)], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    img = np.asarray(Image.open(out).convert("RGB")).astype(int)
    for y in (0, n):
        obj = (np.abs(img[y:y + n] - BG_LEVEL).max(-1) > 3).reshape(n, 2, n).any(1)
        obj[:20, :n // 2] = False                           # the tiles' labels
        obj[[0, -1], :] = obj[:, [0, -1]] = False           # the tile edges
        ys, xs = np.nonzero(obj)
        side = max(np.ptp(ys), np.ptp(xs)) / n
        assert 0.7 < side < 0.9, (y, side)


def test_the_open_tile_shows_the_moving_part_closed_faintly_behind():
    """Ghost only where the part was closed AND the open pose shows background."""
    bg = np.full((2, 3, 3), 230, np.uint8)
    open_seg = np.full((2, 3, 2), -1)
    open_seg[0, 0, 0] = 7                         # the open part covers pixel (0, 0)
    shut_seg = np.full((2, 3, 2), -1)
    shut_seg[0, :2, 0] = 7                        # closed: the moving geom 7 at (0,0),(0,1)
    shut_seg[1, 0, 0] = 3                         # a fixed geom
    shut = np.zeros((2, 3, 3), np.uint8)
    out = S._ghost(bg, open_seg, shut, shut_seg, np.array([7]))
    assert (out[0, 1] < 230).all()                # ghost
    assert (out[0, 0] == 230).all() and (out[1, 0] == 230).all() and (out[0, 2] == 230).all()
