"""Synthetic Objaverse inputs for the rigid-package converter tests: an authored URDF
package (carcass + hinged door, textured, with a `part_materials.json`), small enough to
convert in seconds on S0."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import trimesh


def checker_png(n: int = 8) -> bytes:
    from PIL import Image
    a = np.zeros((n, n, 3), np.uint8)
    a[(np.add.outer(np.arange(n), np.arange(n)) % 2) == 0] = (220, 40, 40)
    a[(np.add.outer(np.arange(n), np.arange(n)) % 2) == 1] = (40, 200, 60)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


def _box(lo, hi):
    """Box mesh with per-face UVs (24 verts) so every face samples the whole texture."""
    m = trimesh.creation.box(bounds=np.array([lo, hi], float))
    V, F = [], []
    uv = []
    for f in m.faces:
        base = len(V)
        for k, vi in enumerate(f):
            V.append(m.vertices[vi])
            uv.append([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)][k])
        F.append([base, base + 1, base + 2])
    return np.asarray(V, np.float32), np.asarray(F, np.uint32), np.asarray(uv, np.float32)



def make_authored_package(pkg: Path, *, texture: bool = True) -> Path:
    from PIL import Image
    pkg = Path(pkg)
    (pkg / "meshes").mkdir(parents=True, exist_ok=True)
    img = Image.open(io.BytesIO(checker_png()))

    def textured(lo, hi):
        V, F, UV = _box(lo, hi)
        vis = (trimesh.visual.TextureVisuals(uv=UV.astype(float), image=img)
               if texture else None)
        return trimesh.Trimesh(V.astype(float), F.astype(np.int64), visual=vis, process=False)

    base = textured([-0.3, -0.25, 0.0], [0.3, 0.25, 1.0])
    pivot = np.array([-0.29, 0.262, 0.5])
    leaf = textured([0.0, -0.01, -0.48], [0.58, 0.01, 0.48])      # pivot frame
    base.export(pkg / "meshes" / "part_0.glb")
    leaf.export(pkg / "meshes" / "part_1.glb")
    for nm, m in (("part_0", base), ("part_1", leaf)):
        trimesh.Trimesh(m.vertices, m.faces, process=False).convex_hull.export(
            pkg / "meshes" / f"{nm}_collision.obj")
    urdf = f'''<?xml version="1.0"?>
<robot name="pa">
  <link name="base">
    <visual><origin xyz="0 0 0"/><geometry><mesh filename="./meshes/part_0.glb"/></geometry></visual>
    <collision><origin xyz="0 0 0"/><geometry><mesh filename="./meshes/part_0_collision.obj"/></geometry></collision>
    <inertial><mass value="1.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
  </link>
  <link name="Door_Left">
    <visual><origin xyz="0 0 0"/><geometry><mesh filename="./meshes/part_1.glb"/></geometry></visual>
    <collision><origin xyz="0 0 0"/><geometry><mesh filename="./meshes/part_1_collision.obj"/></geometry></collision>
    <inertial><mass value="1.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
  </link>
  <joint name="joint_base_Door_Left" type="revolute">
    <parent link="base"/><child link="Door_Left"/>
    <origin xyz="{pivot[0]:.6f} {pivot[1]:.6f} {pivot[2]:.6f}" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="0.0" upper="1.4" effort="100" velocity="1"/>
  </joint>
</robot>
'''
    (pkg / "model.urdf").write_text(urdf)
    mats = {"schema": "part_materials/1", "asset": "pa_urdf",
            "default_material": "wood_panel",
            "parts": {"base": {"role": "static", "body": "base", "geoms": [],
                               "material": "wood_panel", "source": "vlm_prior",
                               "node": "base", "components": [], "locked": True},
                      "leaf": {"role": "leaf", "body": "Door_Left", "geoms": [],
                               "material": "wood_panel", "source": "vlm_prior",
                               "node": "Door_Left", "components": [], "locked": True}},
            "handle_geoms": [], "notes": []}
    (pkg / "part_materials.json").write_text(json.dumps(mats))
    (pkg / "pa_info.json").write_text(json.dumps({"jtype": "revolute"}))
    return pkg


def textured_visuals_have_uvs(model_xml: Path) -> list[str]:
    """Every group-2 geom whose material carries a texture must have texcoords.
    Returns the offending geom names (empty = pass). Judged on the COMPILED model --
    what MuJoCo actually renders, not what the XML claims."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(model_xml))
    bad = []
    for g in range(m.ngeom):
        mat = int(m.geom_matid[g])
        if mat < 0 or int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        tex = np.asarray(m.mat_texid[mat]).reshape(-1)
        if not (tex >= 0).any():
            continue
        mid = int(m.geom_dataid[g])
        if int(m.mesh_texcoordnum[mid]) <= 0:
            bad.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}")
    return bad

