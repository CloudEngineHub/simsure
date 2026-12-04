"""Textured multi-view render of a GLB for the VLM prior stage.

    PYOPENGL_PLATFORM=egl python -m simsure.priors.author.views <glb> --out views.png

Alongside the labeled RGB tiles it writes, in the same directory as ``--out``:

  * ``views_depth.npz``: per-tile float depth (keys ``d0, d1, ...``, meters), so a
    2D point in a tile can be unprojected to a 3D point;
  * ``views_meta.json``: the full camera record per tile (pose matrix, yfov,
    azimuth, up handling). A view-relative answer (e.g. "left"/"right" in view V0)
    must be read in that camera's frame from this file, never from a re-derived
    world heuristic, which can flip on a rotated GLB.

Tiles are labeled V0/V1/... so the VLM can refer to a specific view. A point in a
tile is (view_index, x_px, y_px) in tile coordinates.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import trimesh

W = H = 560
YFOV_DEG = 45.0
# 4 views at 90 deg: views spanning only 180 deg leave a whole quadrant unseen, and
# a door on that side cannot be clicked or judged.
AZIMUTHS = (25.0, 115.0, 205.0, 295.0)
ELEVATION = -16.0
#: eye distance = DIST_FRAC * scene span, where `span` is the bounding-box diagonal.
#:
#: 1.2 is the tightest framing that cannot clip. At yfov 45 deg the visible height is
#: 2 * d * tan(22.5 deg) = 0.828 * d, so d = 1.2 * span shows 0.994 * span: the
#: bounding-box diagonal just fits at any orientation, and the diagonal is the largest
#: projected extent a rotation can produce. A looser framing leaves thin objects (a
#: sword, a scythe) too small in the frame.
#:
#: Overridable via `PRIOR_DIST_FRAC` so the framing can be swept against measured
#: object fraction without editing the module the render subprocess imports.
DIST_FRAC = float(os.environ.get("PRIOR_DIST_FRAC", "1.2"))


def _camera_pose(ctr: np.ndarray, span: float, az_deg: float, el_deg: float) -> np.ndarray:
    th, el = np.radians(az_deg), np.radians(el_deg)
    eye = ctr + DIST_FRAC * span * np.array(
        [np.cos(el) * np.cos(th), np.cos(el) * np.sin(th), -np.sin(el)])
    fwd = ctr - eye
    fwd /= np.linalg.norm(fwd)
    upv = np.array([0, 0, 1.0])
    r = np.cross(fwd, upv)
    r /= np.linalg.norm(r)
    u = np.cross(r, fwd)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = r, u, -fwd, eye
    return pose


def _label(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, 12 + 9 * len(text), 26], fill=(0, 0, 0))
    d.text((8, 7), text, fill=(255, 220, 60))
    return np.asarray(im)


def _faceid_mesh(scene_tm):
    """(mesh face-colored by index+1, [(node, start, end)]) in scene-concatenation
    face order, so a pixel maps straight to a face index."""
    meshes, ranges, off = [], [], 0
    for node in scene_tm.graph.nodes_geometry:
        T, gname = scene_tm.graph[node]
        g = scene_tm.geometry[gname]
        if not hasattr(g, "faces"):
            continue
        g = g.copy()
        g.apply_transform(T)
        meshes.append(g)
        ranges.append((str(node or gname), off, off + len(g.faces)))
        off += len(g.faces)
    m = trimesh.util.concatenate(meshes)
    idx = np.arange(len(m.faces), dtype=np.int64) + 1        # 0 = background
    cols = np.zeros((len(m.faces), 4), np.uint8)
    cols[:, 0] = (idx >> 16) & 255
    cols[:, 1] = (idx >> 8) & 255
    cols[:, 2] = idx & 255
    cols[:, 3] = 255
    m.visual = trimesh.visual.ColorVisuals(mesh=m, face_colors=cols)
    return m, ranges


def force_opaque(scene: "trimesh.Scene") -> int:
    """Make every material opaque. Returns how many were changed.

    Measured, not defensive: a stratified corpus sample rendered **4 of 19 sheets as
    background and nothing else**, and on those assets the geometry is drawn (46,189
    pixels carry depth on the door below), but every one of them shades to exactly the
    background colour, because the GLB declares ``baseColorFactor`` alpha **0** with
    ``alphaMode = MASK``. The object is rasterized and invisible.

    That is a fine thing for a game to release (the mesh is a cutout driven by a texture)
    and a useless thing to show a VLM, which is being asked what the object IS. The
    render is for looking at, so the asset's transparency intent does not apply.

        Door   alpha=0   mode=MASK   -> blank sheet
        chest  alpha=255 mode=None   -> renders fine

    Does NOT explain every blank sheet: `fan` declares alpha 255 and still came back
    empty, so it has some other cause and is not fixed here.
    """
    fixed = 0
    for g in scene.geometry.values():
        mat = getattr(getattr(g, "visual", None), "material", None)
        if mat is None:
            continue
        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None:
            bcf = np.asarray(bcf).copy()
            # trimesh keeps this as uint8 0-255 or float 0-1 depending on the source
            full = 255 if bcf.dtype.kind in "ui" else 1.0
            if bcf.ravel()[-1] != full:
                bcf[..., -1] = full
                mat.baseColorFactor = bcf
                fixed += 1
        if getattr(mat, "alphaMode", None) in ("MASK", "BLEND"):
            mat.alphaMode = "OPAQUE"
            fixed += 1
    return fixed


#: PIL modes pyrender can upload directly. Anything else has to be converted first.
_PYRENDER_OK = ("RGB", "RGBA")


def normalize_textures(scene: "trimesh.Scene") -> int:
    """Convert textures pyrender cannot upload. Returns how many were changed.

    Measured, not defensive: re-rendering the corpus objects that produced NO sheet at
    all, 2 of 6 died on ``ValueError: Cannot reformat 2-channel texture into RGBA``.
    pyrender handles RGB and RGBA and nothing else, so a greyscale-plus-alpha (`LA`)
    or palettised (`P`) texture raises and the whole asset renders nothing.

    That is our renderer failing and being charged to the asset -- the same shape as
    the ``force_opaque`` alpha-0 bug, which is why it lives next to it. The object is
    perfectly renderable; we just could not upload its texture.

    Converting to RGBA is lossless for every mode involved: `LA` and `P` both widen
    into it, and the render is for a VLM to look at, so an exact texture round-trip is
    not the requirement.
    """
    fixed = 0
    for g in scene.geometry.values():
        mat = getattr(getattr(g, "visual", None), "material", None)
        if mat is None:
            continue
        for attr in ("baseColorTexture", "emissiveTexture", "image"):
            img = getattr(mat, attr, None)
            mode = getattr(img, "mode", None)
            if mode is None or mode in _PYRENDER_OK:
                continue
            try:
                setattr(mat, attr, img.convert("RGBA"))
                fixed += 1
            except Exception:
                # an unconvertible texture must not take the whole asset down with it:
                # dropping it renders an untextured object, which the model can still
                # identify, where raising renders nothing at all
                try:
                    setattr(mat, attr, None)
                    fixed += 1
                except Exception:
                    pass
    return fixed


def render(glb: str, out: str, up: str = "+Y"):
    try:              # lazy: imageio and pyrender are the [views] extra
        import imageio
        import pyrender
    except ImportError as e:
        raise SystemExit(f"views: needs the [views] extra ({e.name} is missing); "
                         'install with pip install -e ".[views]"') from None
    scene_tm = trimesh.load(glb)
    if isinstance(scene_tm, trimesh.Trimesh):
        scene_tm = trimesh.Scene(scene_tm)
    n_opaque = force_opaque(scene_tm)
    normalize_textures(scene_tm)
    rotated_up = up.upper().endswith("Y")
    if rotated_up:
        # display frame Z-up
        scene_tm.apply_transform(
            trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    lo, hi = scene_tm.bounds
    ctr = 0.5 * (lo + hi)
    span = float(np.linalg.norm(hi - lo))

    sc = pyrender.Scene.from_trimesh_scene(scene_tm, bg_color=[18, 18, 18, 255],
                                           ambient_light=[0.55] * 3)
    cam = pyrender.PerspectiveCamera(yfov=np.radians(YFOV_DEG))
    cam_node = sc.add(cam, pose=np.eye(4))
    light_node = sc.add(pyrender.DirectionalLight(intensity=3.2), pose=np.eye(4))
    rd = pyrender.OffscreenRenderer(W, H)

    # second scene: every face flat-shaded with its own index, so we can tell
    # exactly which faces any view actually shows (and turn a click into a face
    # with no unprojection at all)
    fid_mesh, node_ranges = _faceid_mesh(scene_tm)
    fsc = pyrender.Scene(bg_color=[0, 0, 0, 255], ambient_light=[1.0] * 3)
    fsc.add(pyrender.Mesh.from_trimesh(fid_mesh, smooth=False))
    fcam = fsc.add(pyrender.PerspectiveCamera(yfov=np.radians(YFOV_DEG)), pose=np.eye(4))

    tiles, depths, fids, meta_views = [], [], [], []
    for i, az in enumerate(AZIMUTHS):
        pose = _camera_pose(ctr, span, az, ELEVATION)
        sc.set_pose(cam_node, pose)
        sc.set_pose(light_node, pose)
        rgb, depth = rd.render(sc)
        tiles.append(_label(rgb.copy(), f"V{i} az{az:.0f}"))
        depths.append(depth.astype(np.float32))
        fsc.set_pose(fcam, pose)
        frgb, _ = rd.render(fsc, flags=pyrender.RenderFlags.FLAT)
        f = (frgb[:, :, 0].astype(np.int64) << 16 | frgb[:, :, 1].astype(np.int64) << 8
             | frgb[:, :, 2].astype(np.int64)) - 1            # -1 = background
        # pixels straddling two triangles can blend the two id colors into a
        # decoded value that is not a face at all; drop those
        f = np.where((f >= 0) & (f < len(fid_mesh.faces)), f, -1)
        fids.append(f.astype(np.int32))
        seen = np.unique(f[f >= 0])
        meta_views.append({"index": i, "azimuth_deg": az, "elevation_deg": ELEVATION,
                           "pose": pose.tolist(),
                           "visible_faces": int(seen.size)})
    rd.delete()

    nf = len(fid_mesh.faces)
    all_seen = np.unique(np.concatenate([f[f >= 0].ravel() for f in fids])) if fids else []
    # Per-NODE visibility is the number that matters: total face coverage is
    # dominated by interior shelving no exterior view can ever see, but a LEAF
    # node visible in no view cannot be clicked or judged, and needs another view.
    seen_mask = np.zeros(nf, bool)
    seen_mask[np.asarray(all_seen, int)] = True
    node_vis = []
    for name, a, b in node_ranges:
        frac = float(seen_mask[a:b].mean()) if b > a else 0.0
        node_vis.append({"node": name, "faces": b - a, "visible_frac": round(frac, 3)})
    hidden = [n["node"] for n in node_vis if n["visible_frac"] == 0.0]
    node_vis.sort(key=lambda n: -n["faces"])
    out = Path(out)
    imageio.imwrite(out, np.hstack(tiles))
    np.savez_compressed(out.parent / "views_depth.npz",
                        **{f"d{i}": d for i, d in enumerate(depths)})
    np.savez_compressed(out.parent / "views_faceid.npz",
                        **{f"f{i}": f for i, f in enumerate(fids)})
    (out.parent / "views_meta.json").write_text(json.dumps({
        "width": W, "height": H, "yfov_deg": YFOV_DEG, "znear": 0.05,
        "center": ctr.tolist(), "span": span, "dist_frac": DIST_FRAC,
        "up_arg": up, "rotated_y_up_to_z_up": rotated_up,
        "n_faces": nf, "faces_seen_any_view": int(len(all_seen)),
        "surface_coverage": round(float(len(all_seen)) / max(nf, 1), 4),
        "node_visibility": node_vis[:80], "nodes_never_visible": hidden[:40],
        "n_nodes_never_visible": len(hidden),
        "views": meta_views,
        "note": "poses map CAMERA->WORLD in the DISPLAY frame (Z-up after the "
                "recorded rotation); tile pixel (x right, y down); a click "
                "resolves via views_faceid.npz (exact) or views_depth.npz",
    }, indent=1))
    print(f"{out}  exterior faces {len(all_seen)}/{nf} "
          f"({100.0 * len(all_seen) / max(nf, 1):.0f}%); "
          f"{len(hidden)}/{len(node_ranges)} nodes never visible"
          + (f"; {n_opaque} materials forced opaque" if n_opaque else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--up", default="+Y")
    a = ap.parse_args()
    render(a.glb, a.out, a.up)
