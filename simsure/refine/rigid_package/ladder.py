"""The Objaverse repair-ladder emitter: world-frame pieces + a joint -> MJCF on one arm.

The collider and joint-resistance repairs are PhysXVerse's own (`convert.hulls`,
`convert.joints`), called with this emitter's repairs, so an arm means the same
construction on both converters.

The mass model here is the per-part material bake (`properties.bake_with_parts`), the
second mass model next to the PhysXVerse converter's.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from simsure.core import materials as mat_mod
from simsure.refine import colliders, meshprep
from simsure.refine import properties as props_mod

HANDLE_RE = re.compile(r"handle|knob|pull|grip|griff|button", re.I)
MIN_ANG_DEG = 5.0                  # below both thresholds = not a joint
MIN_TRANS_FRAC = 0.02              # of scene diag
MIN_THICKNESS = meshprep.MIN_THICKNESS   # re-exported; defined in meshprep
MIN_HULL_VOL = meshprep.MIN_HULL_VOL
HINGE_MAX = np.deg2rad(160.0)      # clamp animated travel to plausible mechanism limits
HINGE_MIN = np.deg2rad(10.0)
SLIDE_MAX_FRAC = 0.9               # of the leaf's own depth extent
#: Below this the probe cannot travel far enough to call a slide "open", so an asset is
#: failed for how short its animation was rather than for anything about the mechanism.
#: 0.05 m is the measured boundary: assets that fail A8 with `range_too_small` have
#: authored travel of 1-4 cm, and the smallest slide that opens cleanly is above this.
SLIDE_MIN_USEFUL = 0.05
#: The hinge equivalent. Most hinges failing A8 with `range_too_small` have authored
#: travel under 15 deg (median 12 deg) -- doors animated as a crack, sitting on the
#: converter's own 10 deg floor. `avail_range` tracks the authored range on them, so
#: this is short animation and not a rest-pose problem.
HINGE_MIN_USEFUL = np.deg2rad(25.0)
#: What a widened hinge gets: a door's working swing. Well below HINGE_MAX so a widened
#: range is never longer than one the converter would accept from an animation.
HINGE_WIDEN = np.deg2rad(80.0)
#: What a widened slide gets instead: a fraction of the leaf's own depth, which is what
#: physically bounds a drawer. Below SLIDE_MAX_FRAC so a widened range is never longer
#: than a range the converter would have accepted from the animation.
SLIDE_WIDEN_FRAC = 0.6
R_YUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # glTF Y-up -> Z-up


# ---------------------------------------------------------------- converter
#: One definition, in `meshprep`.
_degenerate = meshprep.degenerate
_thicken = meshprep.thicken


def _coacd(m: trimesh.Trimesh, max_hulls: int, threshold: float = 0.05,
           budget_s: float | None = None) -> list[trimesh.Trimesh]:
    """Raw CoACD hulls. The degenerate filter is not applied here: which slivers survive
    is the `thicken` repair's decision (`convert.hulls.survivors`). Filtering them here
    would drop them on every arm, so the repair would be always half-on."""
    from simsure.refine.meshprep import MCTS_MAX_DEPTH, coacd_parts
    return list(coacd_parts(m, threshold=threshold, max_hulls=max_hulls,
                            decimate_faces=200_000,
                            mcts_max_depth=MCTS_MAX_DEPTH, budget_s=budget_s))


_fmt = meshprep.fmt


# ================================================================ the repairs
#: The Objaverse repairs are PhysXVerse's, not look-alikes: every repair (CoACD, planar
#: thickening, the carcass budget, prior builds and materials, material friction, joint
#: frictionloss) is gated by the same `Repairs` field, so an arm means one pipeline on
#: both corpora. `Repairs()` (S0) is the asset as given: the visual mesh of each
#: scene-graph node is its own collider (MuJoCo collides with its convex hull, as
#: PhysXVerse's `visual_as_collider`), nothing thickened, and the joint carries no
#: friction.
from simsure.core import arms as _arms  # noqa: E402
from simsure.refine.convert import mjcf_edit, roles
from simsure.refine.convert.build import (  # noqa: E402
    BuildLog, rest_penetration, sweep_penetration)
from simsure.refine.convert.hulls import (  # noqa: E402
    coacd_retry, extrude_residual_wafers, survivors)
from simsure.refine.convert.joints import joint_resistance  # noqa: E402

Repairs = _arms.Repairs

#: Repairs that are probe-side: the converter emits nothing different for them, and
#: `core.arms.probe_kwargs` hands them to `dynamic.run_asset`.
PROBE_SIDE = frozenset({"joint_direction"})

#: Repairs with no objaverse equivalent, with the reason. Recorded per asset as
#: `repairs_na` so an arm that "has joint_range on" is never read as having done
#: anything with it. A repair silently "on" with no effect is the analogue of a gate
#: that cannot fail.
NA_ARTICULATED: dict[str, str] = {}
#: ...and for a rigid asset (no joint, no leaf): every joint-side repair, plus `hollow`,
#: which is defined on the carcass<->leaf pair. PhysXVerse's `run_rigid` makes the same
#: cut (`is_carcass=False`, `hollow_verified: None`).
NA_RIGID: dict[str, str] = {
    **NA_ARTICULATED,
    "hollow": "no leaf swings into a cavity; the rigid body takes the default budget",
    "joint_range": "no joint",
    "joint_direction": "no joint",
    "frictionloss": "a freejoint has no mechanism to resist",
}


def repairs_for(arm: str | None = None) -> tuple[Repairs, str]:
    """An arm name -> `(Repairs, arm)`. Default `S0`, the asset as given. Named and
    custom arms (`release_v6-frictionloss`) resolve through `core.arms.arm_repairs`."""
    arm = arm or "S0"
    rp = _arms.arm_repairs(arm)
    if rp is None:
        raise KeyError(f"unknown arm {arm!r}; named: {list(_arms.NAMED_ARMS)}")
    return rp, arm


def repairs_record(rp: Repairs, arm: str | None, rigid: bool = False) -> dict:
    """What every converted asset says about how it was built -- PhysXVerse's
    `Repairs.as_record()` plus the arm and the repairs that did nothing here."""
    rec = rp.as_record()
    on = rec["repairs"]
    na = NA_RIGID if rigid else NA_ARTICULATED
    return {**rec, "arm": arm,
            "repairs_na": sorted(k for k in on if k in na),
            "repairs_probe_side": sorted(k for k in on if k in PROBE_SIDE)}


# ================================================================ up-axis correction
_AXIS_WORDS = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0),
               "+z": (0, 0, 1), "-z": (0, 0, -1),
               "x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


def parse_up_axis(up) -> np.ndarray | None:
    """`"+X".."-Z"` (case-insensitive) or a 3-vector -> unit vector; `None` passes."""
    if up is None or (isinstance(up, str) and not up.strip()):
        return None
    if isinstance(up, str):
        key = up.strip().lower()
        if key not in _AXIS_WORDS:
            raise ValueError(f"up_axis {up!r}: want one of +X,-X,+Y,-Y,+Z,-Z or a 3-vector")
        v = np.asarray(_AXIS_WORDS[key], float)
    else:
        v = np.asarray(up, float).reshape(3)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError(f"up_axis {up!r} has zero length")
    return v / n


def align_to_z(v) -> np.ndarray:
    """The proper rotation taking unit vector ``v`` onto +Z by the shortest arc.

    Shortest arc so the identity case is exact (`v == +Z` -> I) and the two horizontal
    axes are disturbed as little as possible. `v == -Z` has no unique shortest arc; it
    is a half-turn about X, which keeps the X axis where it was.
    """
    v = np.asarray(v, float) / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(v, z))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    k = np.cross(v, z)
    s = float(np.linalg.norm(k))
    k = k / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def up_rotation(up_axis=None) -> np.ndarray:
    """Raw glTF frame -> output (Z-up) frame, honouring an `up_axis` answer.

    `up_axis` is in the raw frame, the one the VLM prior looked at. With none, the glTF
    convention stands (+Y up, `R_YUP`).
    With one, the glTF-standard rotation is applied first and then the shortest arc that
    carries the answered axis onto +Z -- so `up_axis="+Y"` is the default, and a cabinet
    modelled lying on its back (`up_axis="-Z"` in glTF terms) is stood up before its
    height is measured and before a single collider is built.
    """
    u = parse_up_axis(up_axis)
    if u is None:
        return R_YUP.copy()
    return align_to_z(R_YUP @ u) @ R_YUP


# ================================================================ pieces -> MJCF
@dataclass
class VisualPiece:
    """One textured (or flat-coloured) visual submesh, already in the output frame."""
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None = None          # OBJ convention, one per vertex
    image_png: bytes | None = None
    rgba: tuple = (0.75, 0.72, 0.68, 1.0)


@dataclass
class Piece:
    """One source part (a GLB node, a URDF link) in the output frame, world coords.

    ``mesh`` is what colliders are built from; ``visuals`` is what renders. They are
    kept apart on purpose: the render needs UVs and per-material splits, the collider
    needs neither; routing one mesh through both renders the collision mesh -- 0 UVs,
    one texel, black faces.
    """
    name: str
    mesh: trimesh.Trimesh
    visuals: list[VisualPiece] = field(default_factory=list)
    pbr: dict | None = None
    material: str | None = None           # explicit material (authored packages)
    is_handle: bool = False


def _png_of(img) -> bytes | None:
    """PIL image -> PNG bytes (MuJoCo reads PNG only), or None."""
    import io
    if img is None:
        return None
    try:
        im = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:                                               # noqa: BLE001
        return None


def load_visual_file(path: Path, T: np.ndarray | None = None
                     ) -> tuple[trimesh.Trimesh | None, list[VisualPiece]]:
    """A mesh file (GLB/OBJ/...) -> ``(geometry for colliders, textured visual pieces)``.

    Through trimesh, which already converts glTF UVs to the OBJ convention MuJoCo
    expects. ``T`` (4x4) places the file in the output frame. One visual piece per
    geometry in the file, so a multi-material part keeps each material's texture.
    """
    sc = trimesh.load(str(path), force="scene", process=False)
    T = np.eye(4) if T is None else np.asarray(T, float)
    geoms, vis = [], []
    for node in sc.graph.nodes_geometry:
        Tn, gk = sc.graph[node]
        g = sc.geometry.get(gk)
        if g is None or not hasattr(g, "faces") or not len(g.faces):
            continue
        M = T @ Tn
        V = trimesh.transform_points(np.asarray(g.vertices, float), M)
        F = np.asarray(g.faces, np.int64)
        if np.linalg.det(M[:3, :3]) < 0:
            F = F[:, ::-1]
        geoms.append(trimesh.Trimesh(V, F, process=False))
        uv, png, rgba = None, None, (0.75, 0.72, 0.68, 1.0)
        v = g.visual
        if isinstance(v, trimesh.visual.TextureVisuals):
            mat = v.material
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            col = getattr(mat, "baseColorFactor", None)
            if col is None:
                col = getattr(mat, "main_color", None)
            if col is not None:
                c = np.asarray(col, float).reshape(-1)[:4]
                rgba = tuple(float(x) for x in (c / 255.0 if c.max() > 1.0 else c))
                if len(rgba) == 3:
                    rgba = rgba + (1.0,)
            if v.uv is not None and len(v.uv) == len(g.vertices):
                png = _png_of(img)
                uv = np.asarray(v.uv, float)[:, :2] if png is not None else None
        elif hasattr(v, "face_colors") and v.kind is not None:
            c = np.asarray(v.face_colors, float).mean(0) / 255.0
            rgba = tuple(float(x) for x in c[:4])
        vis.append(VisualPiece(vertices=V, faces=F, uv=uv, image_png=png, rgba=rgba))
    mesh = trimesh.util.concatenate(geoms) if geoms else None
    return mesh, vis


def _write_obj(path: Path, V: np.ndarray, F: np.ndarray, UV: np.ndarray | None) -> None:
    """Minimal OBJ writer: v / vt / f. Ours rather than trimesh's because trimesh
    writes a `material*.png` + `.mtl` sidecar per call that MuJoCo never reads and that
    overwrite each other across parts."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64) + 1
    parts = ["\n".join("v %.7g %.7g %.7g" % tuple(v) for v in V)]
    if UV is not None:
        parts.append("\n".join("vt %.7g %.7g" % (u, w) for u, w in np.asarray(UV, float)))
        parts.append("\n".join(f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in F))
    else:
        parts.append("\n".join(f"f {a} {b} {c}" for a, b, c in F))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(parts) + "\n")
    import os
    os.replace(tmp, path)


#: Handle-named nodes decompose on a tighter, smaller budget than the rest of the leaf
#: (a bar needs its gap, not 24 hulls). Held constant on every arm: it is not a
#: repair.
HANDLE_COACD_THRESHOLD = 0.04
HANDLE_COACD_MAX_HULLS = 8
#: The friction PhysXVerse writes on every collider when the `friction` repair is off.
DEFAULT_FRICTION = "1 0.02 0.001"


class LadderEmitter:
    """World-frame pieces + a joint -> a self-contained MJCF built on one ladder arm.

    `rigid_package.convert.convert_authored` (URDF links) feeds this, with the same
    colliders, mass bake and exclude/hollow/friction/resistance logic as the PhysXVerse
    converter, so an arm name means the same asset construction on either.

    Frames: every piece is in the output frame (Z-up, metres) in world coordinates;
    the emitter lifts the base by ``z_off`` and moves the leaf into its pivot frame.
    """

    def __init__(self, name: str, out: Path, repairs: Repairs, arm: str | None,
                 notes: list[str] | None = None, category: str = ""):
        self.name, self.out, self.r, self.arm = name, Path(out), repairs, arm
        self.notes = notes if notes is not None else []
        self.log = BuildLog()
        self.category = category
        self.assets: list[str] = []
        self.log.degenerate_parts = []
        self.log.coacd_timeouts = []
        self._textures: dict[str, str] = {}
        self._materials: dict[tuple, str] = {}
        self.n_textured = 0

    # -- visuals ----------------------------------------------------------------
    def _visual_geoms(self, pieces: list[Piece], prefix: str, shift: np.ndarray) -> list[str]:
        """One visual geom per (body, look): UV-carrying OBJ + its own texture."""
        mesh_dir = self.out / "meshes"
        groups: dict[tuple, list[VisualPiece]] = {}
        for p in pieces:
            for vp in p.visuals:
                textured = vp.image_png is not None and vp.uv is not None
                digest = (hashlib.md5(vp.image_png).hexdigest()[:12]  # noqa: S324
                          if textured else None)
                groups.setdefault((digest, tuple(round(float(x), 4) for x in vp.rgba)),
                                  []).append(vp)
        geoms: list[str] = []
        dropped = 0
        for gi, ((digest, rgba), vps) in enumerate(sorted(
                groups.items(), key=lambda kv: (kv[0][0] or "", kv[0][1]))):
            Vs, Fs, UVs, off = [], [], [], 0
            for vp in vps:
                Vs.append(np.asarray(vp.vertices, float) - shift)
                Fs.append(np.asarray(vp.faces, np.int64) + off)
                if digest is not None:
                    UVs.append(np.asarray(vp.uv, float))
                off += len(vp.vertices)
            V, F = np.vstack(Vs), np.vstack(Fs)
            UV = np.vstack(UVs) if digest is not None else None
            # MuJoCo refuses a zero-area mesh even as a non-colliding density=0 geom, and
            # nothing but MuJoCo ever compiles a visual -- screen it here, per piece, so
            # one degenerate primitive costs that primitive and not the asset.
            why = meshprep.degenerate_visual(trimesh.Trimesh(V, F, process=False))
            if why is not None:
                dropped += 1
                self.notes.append(f"{prefix} visual {gi} dropped: {why}")
                continue
            nm = f"{prefix}_vis{gi}"
            _write_obj(mesh_dir / f"{nm}.obj", V, F, UV)
            # shell inertia: visual meshes are massless but MuJoCo still validates
            # their volume -- a paper-thin lever otherwise kills the compile
            self.assets.append(f'    <mesh name="{nm}" file="{nm}.obj" inertia="shell"/>')
            look = f'rgba="{" ".join(f"{x:g}" for x in rgba)}"'
            if digest is not None:
                if digest not in self._textures:
                    tn = f"tex_{digest}"
                    self._textures[digest] = tn
                    png = next(vp.image_png for vp in vps)
                    (mesh_dir / f"{tn}.png").write_bytes(png)
                    self.assets.append(f'    <texture name="{tn}" type="2d" file="{tn}.png"/>')
                key = (digest, rgba)
                if key not in self._materials:
                    mn = f"mat_{digest}_{len(self._materials)}"
                    self._materials[key] = mn
                    self.assets.append(
                        f'    <material name="{mn}" texture="{self._textures[digest]}" '
                        f'rgba="{" ".join(f"{x:g}" for x in rgba)}" specular="0.2" '
                        f'shininess="0.3"/>')
                look = f'material="{self._materials[key]}"'
                self.n_textured += 1
            geoms.append(f'<geom name="{nm}" type="mesh" mesh="{nm}" {look} '
                         f'contype="0" conaffinity="0" group="2" density="0"/>')
        if not geoms:
            raise RuntimeError(f"{'carcass' if prefix == 'car' else prefix}_vis_degenerate: "
                               f"all {dropped} visual piece(s) have zero area")
        return geoms

    # -- colliders --------------------------------------------------------------
    def _as_shipped(self, m: trimesh.Trimesh, part: str) -> trimesh.Trimesh | None:
        """S0's collider for one piece: its visual mesh, which MuJoCo collides with as
        a convex hull -- so the hull is written explicitly (identical contact, and the
        collision render then shows the real proxy, inflation and all).

        A degenerate piece (a flat quad) cannot be compiled at all. Without `thicken` it
        is lost; with it it becomes the slab it was meant to be. The PhysXVerse
        converter's `_emit_group` rule.
        """
        bad = _degenerate(m)
        if bad:
            rec = {"part": part, "why": bad}
            if self.r.thicken:
                fixed = _thicken(m)
                if fixed is None:
                    rec["repair"] = "unrepairable; dropped"
                    self.log.degenerate_parts.append(rec)
                    return None
                rec["repair"] = "extruded to a 6 mm slab"
                self.log.degenerate_parts.append(rec)
                m = fixed
            else:
                rec["repair"] = "dropped (unloadable as shipped)"
                self.log.degenerate_parts.append(rec)
                return None
        try:
            h = m.convex_hull
        except Exception as e:                                          # noqa: BLE001
            self.log.degenerate_parts.append({"part": part, "why": f"qhull: {e}"[:120],
                                          "repair": "dropped"})
            return None
        return h if _degenerate(h) is None else None

    def _decompose(self, m: trimesh.Trimesh, part: str, carcass: bool = False,
                   threshold: float | None = None,
                   max_hulls: int | None = None) -> list[trimesh.Trimesh]:
        """CoACD one part on the ladder: budget -> GSD on timeout -> retry -> survivors -> wafers."""
        thr = threshold if threshold is not None else roles.COACD_THRESHOLD
        mh = max_hulls if max_hulls is not None else roles.COACD_MAX_HULLS
        try:
            hulls = _coacd(m, mh, thr, budget_s=meshprep.coacd_budget_s())
        except (meshprep.CoacdTimeout, meshprep.CoacdCrash) as e:   # a segfault falls back like a timeout
            # GSD keeps the cavity; a plain convex hull would fill it
            hulls = colliders.gsd_hulls(m)
            crash = getattr(e, "returncode", None)
            self.log.coacd_timeouts.append({"part": part, "budget_s": getattr(e, "budget_s", None),
                                        "crash_exit": crash,
                                        "carcass": bool(carcass), "faces": int(len(m.faces)),
                                        "fallback": "gsd"})
            why = (f"CoACD crashed (exit {crash})" if crash is not None
                   else f"CoACD exceeded {e.budget_s:g}s")
            self.notes.append(f"{part}: {why}; GSD gave {len(hulls)} hulls")
        hulls = coacd_retry(hulls, m, part, carcass, thicken=self.r.thicken,
                            object_diag_m=self.object_diag_m, notes=self.notes,
                            log=self.log.coacd_retried)
        hms, slivers = survivors(hulls, self.r.thicken)
        hms = extrude_residual_wafers(hms, part, thicken=self.r.thicken,
                                      object_diag_m=self.object_diag_m, notes=self.notes,
                                      log=self.log.residual_wafers)
        if slivers:
            self.notes.append(f"{part}: {slivers} degenerate CoACD hull(s) "
                              f"{'thickened' if self.r.thicken else 'dropped'}")
        return hms

    @staticmethod
    def _bbox_box(m: trimesh.Trimesh) -> trimesh.Trimesh:
        lo_b, hi_b = m.vertices.min(0).copy(), m.vertices.max(0).copy()
        for k in range(3):
            if hi_b[k] - lo_b[k] < 6e-3:
                c = (hi_b[k] + lo_b[k]) / 2
                lo_b[k], hi_b[k] = c - 3e-3, c + 3e-3
        return trimesh.creation.box(bounds=np.vstack([lo_b, hi_b]))

    def _collider_geom(self, nm: str, h: trimesh.Trimesh, handle: bool) -> str:
        h.export(self.out / "meshes" / f"{nm}.obj")
        self.assets.append(f'    <mesh name="{nm}" file="{nm}.obj"/>')
        color = "0.9 0.45 0.1 0.6" if handle else "0.2 0.6 0.9 0.35"
        return (f'<geom name="{nm}" type="mesh" mesh="{nm}" group="3" rgba="{color}" '
                f'solref="0.02 1"/>')

    # -- the one entry point ----------------------------------------------------
    def emit(self, carcass: list[Piece], leaf: list[Piece] | None = None,
             joint: dict | None = None, prior: dict | None = None,
             extra_info: dict | None = None, prior_fields: dict | None = None) -> dict:
        """Build the asset. ``leaf=None`` emits a rigid single body on a freejoint.

        ``joint``: ``{"type": "hinge"|"slide", "pivot": (3,), "axis": (3,),
        "range": (lo, hi)}`` in the output frame. ``prior``: the object prior dict (its
        per-part builds and materials).
        """
        rigid = leaf is None
        rp = self.r
        if self.out.exists():
            shutil.rmtree(self.out)
        mesh_dir = self.out / "meshes"
        mesh_dir.mkdir(parents=True)

        allp = carcass + (leaf or [])
        allv = np.vstack([p.mesh.vertices for p in allp])
        wmin, wmax = allv.min(0), allv.max(0)
        z_off = -float(wmin[2])
        # the PhysXVerse repair logic's inputs and logs (`convert.hulls`, `convert.joints`)
        self.object_diag_m = float(np.linalg.norm(wmax - wmin))
        self.log.coacd_retried = []
        self.log.residual_wafers = []
        self.log.joint_resistance = []
        # the same knob `convert.converter_for` hands every ladder arm
        self.frictionloss_k = mjcf_edit.friction_scale()

        pivot = np.zeros(3) if rigid else np.asarray(joint["pivot"], float)
        axis = None if rigid else np.asarray(joint["axis"], float)
        jtype = None if rigid else joint["type"]

        car_vis = self._visual_geoms(carcass, "car" if not rigid else "obj", np.zeros(3))
        leaf_vis = [] if rigid else self._visual_geoms(leaf, "leaf", pivot)

        def local(m):
            mm = m.copy()
            mm.vertices = mm.vertices - pivot
            return mm

        # ---- material annotation (the mass model; constant down the ladder)
        cat = self.category

        def comps(pieces, role):
            return [mat_mod.make_component(p.name, p.mesh, role, category=cat, pbr=p.pbr,
                                           material=p.material) for p in pieces]

        ann_parts: list[mat_mod.Part] = []
        car_key = "base:object" if rigid else "base:carcass"
        car_part = mat_mod.Part(key=car_key, role=mat_mod.ROLE_STATIC, body="base",
                                components=comps(carcass, mat_mod.ROLE_STATIC))
        car_part.material = car_part.dominant_material()
        ann_parts.append(car_part)

        # ---- carcass colliders
        # One known difference from PhysXVerse, kept on purpose: on the CoACD arms the
        # carcass (and the leaf) is decomposed as one concatenated mesh, where PhysXVerse
        # decomposes each URDF part on its own budget. A GLB carcass is often
        # dozens-to-hundreds of nodes (screws, trim), and per-node CoACD at 24 hulls each
        # would multiply the dominant cost of the pipeline. S0 is per part on both (one
        # convex hull per node / link), so S0 pairs exactly. The CoACD arms pair on
        # repair semantics and budgets, not on part granularity.
        car_geoms: list[str] = []
        car_hulls: list[trimesh.Trimesh] = []
        if rp.coacd:
            car_all = trimesh.util.concatenate([p.mesh for p in carcass])
            car_hulls = self._decompose(car_all, "carcass" if not rigid else "object",
                                        carcass=not rigid)
            if not car_hulls and rp.thicken:
                t = _thicken(car_all)
                car_hulls = [t] if t is not None else []
                self.notes.append("carcass CoACD produced nothing usable; thickened fallback")
            tag = "car_c"
        else:
            for k, p in enumerate(carcass):
                h = self._as_shipped(p.mesh, f"base/{p.name}")
                if h is not None:
                    car_hulls.append(h)
            tag = "car_p"
        for k, h in enumerate(car_hulls):
            nm = f"{tag}{k}"
            car_geoms.append(self._collider_geom(nm, h, False))
            car_part.geoms.append(nm)
        if not car_hulls:
            if rigid:
                raise RuntimeError("rigid object has no loadable part mesh")
            self.notes.append("carcass has NO collider on this arm (every piece degenerate)")

        handle_geom_name, handle_source = None, "none"
        leaf_geoms: list[str] = []
        leaf_part = handle_part = None
        handle_geoms: list[str] = []
        if not rigid:
            hpieces = [p for p in leaf if p.is_handle]
            rest = [p for p in leaf if not p.is_handle]
            leaf_part = mat_mod.Part(key="leaf:leaf", role=mat_mod.ROLE_LEAF, body="leaf",
                                     components=comps(rest or leaf, mat_mod.ROLE_LEAF))
            leaf_part.material = leaf_part.dominant_material()
            ann_parts.append(leaf_part)
            if hpieces:
                handle_part = mat_mod.Part(key="leaf:handle", role=mat_mod.ROLE_HANDLE,
                                           body="leaf",
                                           components=comps(hpieces, mat_mod.ROLE_HANDLE))
                handle_part.material = handle_part.dominant_material()
                ann_parts.append(handle_part)

            # outward direction of the leaf face: leaf centroid vs carcass centroid (the
            # scene centroid gets dragged by brackets/signs and can flip a front)
            lc = np.vstack([p.mesh.vertices for p in leaf]).mean(0)
            cc = np.vstack([p.mesh.vertices for p in carcass]).mean(0)
            out_dir = lc - cc
            out_dir[2] = 0.0
            nn = np.linalg.norm(out_dir)
            self.out_dir = out_dir / nn if nn > 1e-6 else np.array([1.0, 0, 0])

            specs: list[tuple[str, trimesh.Trimesh, bool]] = []
            if rp.coacd:
                if hpieces:
                    handle_source = "named_node"
                    hm = trimesh.util.concatenate([local(p.mesh) for p in hpieces])
                    hh = self._decompose(hm, "handle", threshold=HANDLE_COACD_THRESHOLD,
                                         max_hulls=HANDLE_COACD_MAX_HULLS)
                    if not hh and rp.thicken:
                        t = _thicken(hm)
                        hh = [t] if t is not None else []
                    specs += [(f"handle_col_{k}", h, True) for k, h in enumerate(hh)]
                    if rest:
                        lm = trimesh.util.concatenate([local(p.mesh) for p in rest])
                        specs += [(f"leaf_c{k}", h, False)
                                  for k, h in enumerate(self._decompose(lm, "leaf"))]
                else:
                    lm = trimesh.util.concatenate([local(p.mesh) for p in leaf])
                    hulls = self._decompose(lm, "leaf")
                    if not hulls and rp.thicken:
                        t = _thicken(lm)
                        hulls = [t] if t is not None else []
                        self.notes.append("leaf CoACD empty; thickened hull fallback")
                        if not hulls:
                            # last resort: the leaf's bbox as a >=6 mm box -- a
                            # paper-thin panel otherwise leaves the body massless
                            hulls = [self._bbox_box(lm)]
                            self.notes.append("leaf unmeshable; bbox box collider fallback")
                    specs += [(f"leaf_c{k}", h, False) for k, h in enumerate(hulls)]
            else:
                for k, p in enumerate(leaf):
                    h = self._as_shipped(local(p.mesh), f"leaf/{p.name}")
                    if h is not None:
                        specs.append((f"handle_col_{k}" if p.is_handle else f"leaf_p{k}",
                                      h, p.is_handle))
                if any(ish for _, _, ish in specs):
                    handle_source = "named_node"
            if not specs:
                if rp.thicken:
                    specs = [("leaf_c0", self._bbox_box(local(trimesh.util.concatenate(
                        [p.mesh for p in leaf]))), False)]
                    self.notes.append("no leaf collider at all; bbox box fallback (thicken)")
                else:
                    raise RuntimeError("leaf_no_collider: every leaf piece is degenerate "
                                       "and `thicken` is off on this arm")
            hidx = [i for i, (_, _, ish) in enumerate(specs) if ish]
            if hidx:
                prime = max(hidx, key=lambda i: float(np.linalg.norm(specs[i][1].extents)))
                _, h, _ = specs[prime]
                specs[prime] = ("handle_bar", h, True)
                handle_geom_name = "handle_bar"
            for nm, h, ish in specs:
                leaf_geoms.append(self._collider_geom(nm, h, ish))
                (handle_part if (ish and handle_part is not None) else leaf_part).geoms.append(nm)
                if ish:
                    handle_geoms.append(nm)

        # ---- MJCF: the parent-child filter off so the carcass<->leaf contact does not depend on how
        # a harness holds the base (PhysXVerse `FILTERPARENT`, same reasoning)
        head = (f'<mujoco model="{self.name}">\n'
                f'  <compiler angle="radian" meshdir="meshes" texturedir="meshes" '
                f'autolimits="true"/>\n'
                f'  <option><flag filterparent="{mjcf_edit.FILTERPARENT}"/></option>\n'
                f'  <asset>\n' + "\n".join(self.assets) + "\n  </asset>\n  <worldbody>\n")
        if rigid:
            body = (f'    <body name="base" pos="0 0 {z_off:.6g}">\n'
                    f'      <freejoint name="root"/>\n'
                    + "".join(f"      {g}\n" for g in car_vis + car_geoms)
                    + "    </body>\n")
        else:
            lo, hi = joint["range"]
            body = (f'    <body name="base" pos="0 0 {z_off:.6g}">\n'
                    + "".join(f"      {g}\n" for g in car_vis + car_geoms)
                    + f'      <body name="leaf" pos="{_fmt(pivot)}">\n'
                    f'        <joint name="j_target" type="{jtype}" pos="0 0 0" '
                    f'axis="{_fmt(axis)}" range="{lo:.6g} {hi:.6g}" limited="true"/>\n'
                    + "".join(f"        {g}\n" for g in leaf_vis + leaf_geoms)
                    + "      </body>\n    </body>\n")
        (self.out / "model.xml").write_text(head + body + "  </worldbody>\n</mujoco>\n")

        import mujoco
        mujoco.MjModel.from_xml_path(str(self.out / "model.xml"))

        # ---- mass
        # the profiler's solid/shell per part, on every arm (how the part is
        # made, not a repair); a part with no answer keeps its material's flag
        builds, build_notes = props_mod.prior_build_overrides(
            prior, [p.key for p in ann_parts])
        self.notes.extend(build_notes)
        # the profiler's part material (schema 6) replaces a component's
        # name / role / category guess or the default; PBR evidence stays
        self.log.mass_source_parts, mat_notes = props_mod.apply_prior_materials(
            prior, ann_parts)
        self.notes.extend(mat_notes)
        props = props_mod.bake_with_parts(
            self.out, ann_parts, asset_name=self.name, handle_geoms=handle_geoms,
            overrides={}, builds=builds,
            info={"target_body": "base" if rigid else "leaf",
                  "handle_body": "base" if rigid else "leaf"})
        self.notes.extend(props["clamps"])
        self._friction_policy()

        # ---- penetration (contact stays live) -> hollow verification
        pen, hollow_verified = None, None
        if not rigid:
            pen = sweep_penetration(self.out / "model.xml", "leaf", jtype, self.notes)
            if rp.hollow:
                if not (pen or {}).get("ok"):
                    hollow_verified = False
                    self.notes.append("hollow carcass: penetration unmeasurable; "
                                      "contact left live")
                else:
                    worst = float(pen.get("max_penetration_mm") or 0.0)
                    hollow_verified = bool(worst <= roles.HOLLOW_PEN_MM)
                    self.notes.append(
                        f"hollow carcass: closed-pose penetration {worst:.1f} mm ("
                        + ("cavity open, contact left live" if hollow_verified
                           else "still solid-filled, contact left live") + ")")

        # ---- rest pose (before the joint resistance: it is sized from gravity in the
        # pose the asset rests in). No convert_info yet: the support class comes from
        # the prior fields this emit writes into it.
        rest = None
        if rp.rest_pose:
            from simsure.sim import restpose
            rest = restpose.standing_rest_pose(self.out, prior_fields)
            if rest.get("applied"):
                self.notes.append(f"rest pose: turned {rest['rotation_deg']} deg, tilt "
                                  f"{rest['tilt_before_deg']} -> {rest['tilt_after_deg']} deg")
            elif rest.get("error"):
                self.notes.append(f"rest pose not applied: {rest['error']}")

        # ---- joint resistance
        rest_clear = None
        if not rigid and rp.frictionloss:
            # the no-slip pass makes a rest leaf-carcass overlap a lock: cleared first
            rest_clear = mjcf_edit.clear_rest_overlap(self.out, rp)
            xml = (self.out / "model.xml").read_text()
            (self.out / "model.xml").write_text(joint_resistance(
                xml, out=self.out, repairs=rp, frictionloss_k=self.frictionloss_k,
                log=self.log.joint_resistance))

        # G2/A4 sweep the no-exclude twin; last, after every rewrite of model.xml
        props_mod.write_noexclude(self.out)
        mo = mujoco.MjModel.from_xml_path(str(self.out / "model.xml"))
        leaf_m = props["body_masses_kg"].get("leaf", 0.0) if not rigid else None
        info = {
            "name": self.name,
            "carcass_body": "base",
            "collider_kind": "coacd" if rp.coacd else "implicit_convex_hull_per_part",
            # from the finished model: the rest-overlap clear splits or drops leaf
            # hulls after emit
            "collision_hulls": mjcf_edit.collision_hulls(mo),
            "visual_geoms": len(car_vis) + len(leaf_vis),
            "textured_visual_geoms": self.n_textured,
            **repairs_record(rp, self.arm, rigid=rigid),
            "hollow_verified": hollow_verified,
            # TODO(hack): `leaf_carcass_contact` and `coacd_volume_parts` are constants
            # (the exclude and decomposed-mass repairs are not in this repo) — kept so records stay
            # byte-identical with the equivalence reference outputs — drop the keys — at
            # the next record-schema bump.
            "leaf_carcass_contact": None if rigid else "live_as_shipped",
            "penetration": pen,
            "degenerate_parts": self.log.degenerate_parts,
            "coacd_timeouts": self.log.coacd_timeouts,
            "coacd_retried": self.log.coacd_retried,
            "residual_wafers": self.log.residual_wafers,
            "coacd_volume_parts": [],
            "joint_resistance": self.log.joint_resistance,
            # the rest-pose step's record (`restpose.find_rest_pose`); None = step off
            "rest_pose": rest,
            "rest_overlap_cleared": rest_clear,
            "friction_source": "material" if rp.friction else "default",
            "materials": props["materials"],
            # where each part's density came from (`apply_prior_materials`)
            "mass_source_parts": self.log.mass_source_parts,
            "part_masses_kg": props["part_masses_kg"],
            "mass_clamped": bool(props["clamps"]),
            "total_mass_kg": round(float(mo.body_subtreemass[0]), 4),
        }
        if rigid:
            # no target_joint: that omission is what routes this to a Rigid-* profile
            info.update(kinematics="rigid", grounding="freejoint",
                        self_penetration=rest_penetration(mo))
        else:
            lo, hi = joint["range"]
            info.update({
                "target_joint": "j_target", "target_joint_type": jtype,
                "target_joint_range": [float(lo), float(hi)],
                "target_body": "leaf", "handle_body": "leaf",
                "handle_geom": handle_geom_name, "handle_source": handle_source,
                "joint_axis_world": [float(x) for x in axis],
                "joint_pivot_world": [float(x) for x in pivot],
                "leaf_mass_kg": round(leaf_m, 2),
            })
        info.update(extra_info or {})
        info.update(prior_fields or {})
        info["notes"] = self.notes
        tmp = self.out / "convert_info.json.tmp"
        tmp.write_text(json.dumps(info, indent=2, default=_json_default))
        import os
        os.replace(tmp, self.out / "convert_info.json")
        return info

    def _friction_policy(self) -> None:
        """The `friction` repair, applied on top of the material bake.

        The bake always writes the material's mu (and the gripper-pad policy on the
        handle). Off, every collider gets PhysXVerse's flat default instead and no
        contact priority, which is what the asset as given carries. On, body colliders
        also take PhysXVerse's `GEOM_PRIORITY` so the object's mu wins the mix against
        the floor rather than being averaged away.
        """
        p = self.out / "model.xml"
        root = ET.fromstring(p.read_text())
        for g in root.iter("geom"):
            if g.get("contype") == "0":
                continue
            if not self.r.friction:
                g.set("friction", DEFAULT_FRICTION)
                for k in ("priority", "solimp"):
                    g.attrib.pop(k, None)
                g.set("solref", "0.02 1")
            elif g.get("priority") is None:
                g.set("priority", str(mjcf_edit.GEOM_PRIORITY))
        p.write_text(ET.tostring(root, encoding="unicode"))


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

def widen_range(jtype: str, hi: float, leaf_extent_m: float, notes: list) -> float:
    """The `joint_range` repair for authored packages: a hinge under 25 deg -> 80 deg; a
    slide under 5 cm -> 0.6 x the leaf's own extent (never past `SLIDE_MAX_FRAC`).
    Called by `rigid_package.convert.convert_authored`."""
    if jtype == "hinge":
        if hi < HINGE_MIN_USEFUL:
            notes.append(f"hinge travel {np.degrees(hi):.0f} deg below "
                         f"{np.degrees(HINGE_MIN_USEFUL):.0f} deg; widened to "
                         f"{np.degrees(HINGE_WIDEN):.0f} deg (repair: widen_range)")
            return float(HINGE_WIDEN)
        return hi
    if hi < SLIDE_MIN_USEFUL:
        cap = SLIDE_MAX_FRAC * leaf_extent_m
        widened = float(min(cap, SLIDE_WIDEN_FRAC * leaf_extent_m))
        if widened > hi:
            notes.append(f"slide travel {hi:.3f} m below {SLIDE_MIN_USEFUL:.3f} m; "
                         f"widened to {widened:.3f} m from the leaf's own extent "
                         f"(repair: widen_range)")
            return widened
    return hi
