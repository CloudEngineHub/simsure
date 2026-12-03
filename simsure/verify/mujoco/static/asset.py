"""The asset bundle the static gates read: the compiled ``MjModel``, the authored
``model.xml``, ``convert_info.json`` and ``part_materials.json`` (:class:`Asset`)."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import mujoco

from simsure.core.static_pure import _G


assert all(int(getattr(mujoco.mjtGeom, k)) == v for k, v in vars(_G).items()
           if k.startswith("mjGEOM_")), "static_pure._G drifted from mujoco.mjtGeom"


# --- asset bundle ---------------------------------------------------------------
@dataclass
class Asset:
    """A converted asset as the static checks need it: compiled model + the
    authored XML (for attributes the compiler erases) + the side files."""

    model: mujoco.MjModel
    data: mujoco.MjData
    root: ET.Element | None = None            # model.xml tree
    info: dict = field(default_factory=dict)  # convert_info.json
    dir: Path | None = None
    name: str = ""
    # AABBs are recomputed from mesh VERTICES, which is far too expensive to redo per
    # lookup: the checks ask for the same body's box repeatedly (A1b walks every body
    # and its parent). Memoise — the pose is fixed for a static check.
    _gbox: dict = field(default_factory=dict, repr=False)
    _bbox: dict = field(default_factory=dict, repr=False)
    #: `body_aabb_local`, memoised because M2 and M3 both ask for it and it walks the
    #: collider vertices
    _lbbox: dict = field(default_factory=dict, repr=False)
    #: memoised `_mass_without_visuals` (a full recompile), used by M2
    _novis: Any = field(default="__unset__", repr=False)
    #: an `object_prior` record the caller supplies (a prior overlay or a re-ask stored
    #: outside the read-only model dir). Used by M1/M5 when no prior is passed; wins
    #: over `object_prior.json` beside the model.
    prior: dict | None = None
    prior_src: str = "asset"

    @classmethod
    def load(cls, asset_dir: str | Path, model_xml: str = "model.xml") -> "Asset":
        d = Path(asset_dir)
        path = d / model_xml
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        info = {}
        ip = d / "convert_info.json"
        if ip.exists():
            try:
                info = json.loads(ip.read_text())
            except json.JSONDecodeError:
                info = {}
        return cls(model=model, data=data, root=ET.parse(path).getroot(),
                   info=info, dir=d, name=info.get("name") or d.name)

    # -- naming
    def body_name(self, b: int) -> str:
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"

    def geom_name(self, g: int) -> str:
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"

    def body_id(self, name: str | None) -> int:
        if not name:
            return -1
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)

    # -- topology
    def bodies(self) -> list[int]:
        """Every body except the world."""
        return list(range(1, self.model.nbody))

    def roots(self) -> list[int]:
        return [b for b in self.bodies() if int(self.model.body_parentid[b]) == 0]

    def descendants(self, b: int) -> set[int]:
        """``b`` and everything under it (MuJoCo orders parents before children)."""
        sub = {b}
        for c in range(b + 1, self.model.nbody):
            if int(self.model.body_parentid[c]) in sub:
                sub.add(c)
        return sub

    def joints_of(self, b: int) -> list[int]:
        adr = int(self.model.body_jntadr[b])
        n = int(self.model.body_jntnum[b])
        return list(range(adr, adr + n)) if adr >= 0 else []

    def is_movable(self, b: int) -> bool:
        """Attached to its parent by a hinge/slide (a leaf), not welded."""
        return any(int(self.model.jnt_type[j]) in
                   (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                   for j in self.joints_of(b))

    # -- geometry
    def contact_flagged_geoms(self, b: int | None = None) -> list[int]:
        """Geoms the AUTHOR flagged for contact — ``contype|conaffinity`` nonzero.

        This is intent, not effect. It is the right predicate for a budget question
        ("how many colliders did they mean to ship?") and the WRONG one for a question
        about contact actually happening — see :meth:`collision_geoms`.
        """
        m = self.model
        return [g for g in range(m.ngeom)
                if (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))
                and (b is None or int(m.geom_bodyid[g]) == b)]

    #: every scene we build adds a ground plane with MuJoCo's default flags, so a lone
    #: geom still has something to hit. Eligibility is tested against this too.
    WORLD_CONTYPE = WORLD_CONAFFINITY = 1

    def collision_geoms(self, b: int | None = None) -> list[int]:
        """Geoms that can ACTUALLY take part in contact, under MuJoCo's pair rule
        ``(contype_a & conaffinity_b) | (contype_b & conaffinity_a)`` — tested against
        the model's other geoms *and* against a default-flagged world/floor geom, since
        every scene we put an asset in has a ground plane.

        A per-geom ``contype|conaffinity`` predicate counts a geom that is flagged but
        can never meet a partner: visual meshes emitted as ``contype="0"
        conaffinity="2"`` meet nothing in the model, `assets/base_scene.xml` or a
        floor, so they generate zero eligible pairs while looking collidered.

        Deliberately NOT ``group == 3``: that is the converters' convention, and a
        hand-authored or toy MJCF uses the default group.
        """
        m = self.model
        flagged = self.contact_flagged_geoms()
        ct = {g: int(m.geom_contype[g]) for g in flagged}
        ca = {g: int(m.geom_conaffinity[g]) for g in flagged}
        eligible = [
            g for g in flagged
            if (ct[g] & self.WORLD_CONAFFINITY) or (self.WORLD_CONTYPE & ca[g])
            or any(h != g and ((ct[g] & ca[h]) or (ct[h] & ca[g])) for h in flagged)
        ]
        return [g for g in eligible if b is None or int(m.geom_bodyid[g]) == b]

    def visual_geoms(self) -> list[int]:
        m = self.model
        return [g for g in range(m.ngeom)
                if not int(m.geom_contype[g]) and not int(m.geom_conaffinity[g])]

    def geom_points_world(self, g: int) -> np.ndarray:
        """The geom's surface points in WORLD coordinates.

        Mesh geoms use the compiled vertices: combining ``geom_aabb``'s centre with
        ``geom_xpos`` double-counts MuJoCo's mesh reference transform for off-centre
        meshes. Everything else gets the eight corners of its own local AABB.

        NOT memoised, unlike the box it feeds: a mesh point cloud is the whole vertex
        array, and holding one per geom for every asset is the same memory the model
        already carries, twice.
        """
        m, d = self.model, self.data
        R = d.geom_xmat[g].reshape(3, 3)
        p = d.geom_xpos[g]
        if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH and int(m.geom_dataid[g]) >= 0:
            return p + self.mesh_verts(int(m.geom_dataid[g])) @ R.T
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                          for sz in (-1, 1)], float)
        return p + (c + signs * h) @ R.T

    def geom_aabb_world(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        """World AABB of one geom at the current pose."""
        if g in self._gbox:
            return self._gbox[g]
        pts = self.geom_points_world(g)
        self._gbox[g] = (pts.min(axis=0), pts.max(axis=0))
        return self._gbox[g]

    def mesh_verts(self, mid: int) -> np.ndarray:
        adr = int(self.model.mesh_vertadr[mid])
        n = int(self.model.mesh_vertnum[mid])
        return np.asarray(self.model.mesh_vert[adr:adr + n], float)

    def mesh_faces(self, mid: int) -> np.ndarray:
        adr = int(self.model.mesh_faceadr[mid])
        n = int(self.model.mesh_facenum[mid])
        return np.asarray(self.model.mesh_face[adr:adr + n], int)

    def body_aabb(self, b: int) -> tuple[np.ndarray, np.ndarray] | None:
        if b in self._bbox:
            return self._bbox[b]
        gs = self.collision_geoms(b)
        if not gs:
            self._bbox[b] = None
            return None
        los, his = zip(*(self.geom_aabb_world(g) for g in gs))
        self._bbox[b] = (np.min(los, axis=0), np.max(his, axis=0))
        return self._bbox[b]

    def body_aabb_local(self, b: int) -> tuple[np.ndarray, np.ndarray] | None:
        """The body's OWN box, ``(lo, hi)`` in the BODY frame rather than the world.

        The world AABB (:meth:`body_aabb`) is a fact about the body's pose as much as
        its shape: rotate a flat plate 45 deg about two axes and the box around it
        grows without the plate changing. M2 (how heavy could a body this size be) and
        M3 (is the CoM inside the body) ask pose-independent questions, so they use
        this box. For M2 it is also the box the mass repair
        (``refine.convert.mass.MassMixin._part_mass_ceiling``) prices parts on; for M3,
        ``body_ipos`` is already in this frame.

        Exact for mesh colliders — vertices are transformed and then bounded, so there
        is no corner-inflation step. Returns ``None`` when the body has no colliders.
        """
        if b in self._lbbox:
            return self._lbbox[b]
        gs = self.collision_geoms(b)
        if not gs:
            self._lbbox[b] = None
            return None
        R = self.data.xmat[b].reshape(3, 3)
        pts = np.vstack([self.geom_points_world(g) for g in gs])
        loc = (pts - self.data.xpos[b]) @ R      # world -> body frame
        self._lbbox[b] = (loc.min(axis=0), loc.max(axis=0))
        return self._lbbox[b]

    def body_extents_local(self, b: int) -> np.ndarray | None:
        """The body's own box as extents — :meth:`body_aabb_local` less its origin."""
        box = self.body_aabb_local(b)
        return None if box is None else box[1] - box[0]

    def collider_volume(self, b: int) -> float:
        """How much object a body represents: the volume of the single AABB around
        all its colliders.

        NOT the sum of the per-geom AABBs — that is biased by how the decomposition
        happened to split the part. A hollow carcass decomposes into 5 thin panels
        that sum to almost nothing, while a solid lid is 9 chunky hulls, so the sum
        reads a chest lid as twice its own chest and would call
        every correctly-authored asset inverted."""
        box = self.body_aabb(b)
        if box is None:
            return 0.0
        return float(np.prod(np.maximum(box[1] - box[0], 1e-6)))
