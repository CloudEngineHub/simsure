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
        ys, xs = np.nonzero(obj)
        side = max(np.ptp(ys), np.ptp(xs)) / n
        assert 0.7 < side < 0.9, (y, side)
