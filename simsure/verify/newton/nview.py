"""The Newton model and state in MuJoCo's array layout, built from the Newton API only.

`NModel` / `NData` carry the fields the shared gate readers read off an `MjModel` /
`MjData` (`jnt_qposadr`, `geom_xpos`, `subtree_com`, `contact.dist`, ...), computed from
`newton.Model` / `newton.State` / `newton.Contacts`, never from `SolverMuJoCo.mj_model`,
`mj_data` or MuJoCo-Warp's data. With ``native = True`` the readers route names,
kinematics, Jacobians, the mass-matrix diagonal and the gravity bias here
(`simsure.core.mjproto`), so the same reading code runs on both engines.

The layout is the one Newton's MuJoCo export compiles (`SolverMuJoCo._convert_to_mjc`),
so indices, names and readings line up with that compiled MuJoCo model:

* bodies: world, then standalone world-fixed roots, then the articulation joints in
  Newton's depth-first order (`topological_sort`), then standalone dynamic roots; names
  = body labels with ``/`` -> ``_``, de-duplicated as Newton does;
* joints: one per free / ball joint and per revolute / prismatic / D6 axis (fixed joints
  have none); qpos is MuJoCo's (free: world position + wxyz quaternion; hinge/slide:
  Newton q + ``dof_ref``), qvel too (free: body-origin linear velocity in world, angular
  in the body frame);
* geoms: shapes that collide (visual-only shapes and sites are not exported), world
  shapes first, named ``<shape label>_<shape index>``; a mesh geom sits in MuJoCo's mesh
  frame (shell centroid, principal axes of the surface inertia: `mjMESH_INERTIA_SHELL`),
  so ``geom_aabb`` / ``geom_pos`` / ``mesh_vert`` match the compiled model's.

Kinematics follow a MuJoCo-Warp step: after a step the frames
(``xpos``, ``geom_xpos``, ``subtree_com``, ...) and the contacts are those of the state
the step started from, qpos/qvel/qacc those it ended at; after :meth:`NData.refresh`
with one state (a `Sim.sync`), all are current.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from simsure.core import mjproto as MP

#: MuJoCo-Warp's floor on a mixed friction coefficient (`MJ_MINMU`)
MJ_MINMU = 1e-5
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


# --- small rigid-transform helpers (Newton quaternions are xyzw) ---------------------
def quat_xyzw_to_mat(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n > 0 else 0.0
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def mat_to_quat_wxyz(R) -> np.ndarray:
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def _tf_mat(t) -> tuple[np.ndarray, np.ndarray]:
    """(p, R) of a Newton transform row (px, py, pz, qx, qy, qz, qw)."""
    t = np.asarray(t, float)
    return t[:3].copy(), quat_xyzw_to_mat(t[3:7])


def shell_frame(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo's mesh frame for ``mjMESH_INERTIA_SHELL`` (what Newton's export asks for):
    the area-weighted surface centroid and the principal axes of the surface's second
    moment (columns of R). The box MuJoCo stores (``geom_aabb``) is the vertices' extent
    in this frame; axis order and sign do not change it. Box half-sizes match the
    compiled model's to within 4e-7 m."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tot = float(area.sum())
    if tot <= 0.0:
        return V.mean(0), np.eye(3)
    com = (area[:, None] * (a + b + c) / 3.0).sum(0) / tot
    A, B, C = a - com, b - com, c - com
    M = np.zeros((3, 3))
    for X in (A, B, C, A + B + C):
        M += np.einsum("n,ni,nj->ij", area / 12.0, X, X)
    _, R = np.linalg.eigh(M)
    if np.linalg.det(R) < 0:
        R[:, 0] = -R[:, 0]
    return com, R


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


# --- the model -----------------------------------------------------------------------
class NModel:
    """A Newton model's structure in MuJoCo's layout (see the module docstring)."""

    native = True

    def __init__(self, model, *, timestep: float, cone: int = MP.CONE_PYRAMIDAL,
                 gravity=None):
        import newton
        self.newton = model
        JT = newton.JointType
        jtype = model.joint_type.numpy()
        jpar, jchild = model.joint_parent.numpy(), model.joint_child.numpy()
        jart = model.joint_articulation.numpy() if model.joint_articulation is not None \
            else np.zeros(len(jtype), int)
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        dof_dim = model.joint_dof_dim.numpy()
        X_c = model.joint_X_c.numpy()
        X_p = model.joint_X_p.numpy()
        axis_n = model.joint_axis.numpy()
        lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        mj = getattr(model, "mujoco", None)
        dref = getattr(mj, "dof_ref", None) if mj is not None else None
        self.dof_ref = dref.numpy().astype(float) if dref is not None \
            else np.zeros(model.joint_dof_count)
        stiff = getattr(mj, "dof_passive_stiffness", None) if mj is not None else None
        self.dof_stiffness_n = stiff.numpy().astype(float) if stiff is not None \
            else np.zeros(model.joint_dof_count)
        sref = getattr(mj, "dof_springref", None) if mj is not None else None
        self.dof_springref_n = sref.numpy().astype(float) if sref is not None \
            else np.zeros(model.joint_dof_count)

        # body creation order (`_convert_to_mjc`)
        allj = np.arange(len(jtype))
        unassigned, articulated = allj[jart == -1], allj[jart >= 0]
        art_bodies = {int(b) for b in jchild[articulated]} | \
            {int(b) for b in jpar[articulated] if b >= 0}
        static_roots, dynamic_roots, roots = [], [], set()
        for j in unassigned:
            c = int(jchild[j])
            if jpar[j] == -1 and c not in art_bodies and c not in roots:
                (static_roots if int(jtype[j]) == int(JT.FIXED) else dynamic_roots).append(int(j))
                roots.add(c)
        if len(articulated):
            try:
                from newton._src.utils.topology import topological_sort
                order = [int(j) for j in topological_sort(
                    [(int(jpar[j]), int(jchild[j])) for j in articulated], use_dfs=True,
                    custom_indices=[int(j) for j in articulated])]
            except ImportError:                                       # pragma: no cover
                order = [int(j) for j in articulated]
        else:
            order = []
        creating = static_roots + order + dynamic_roots
        self.nb2mj = np.full(model.body_count, -1, int)
        mj_newton_body = [-1]
        for j in creating:
            c = int(jchild[j])
            self.nb2mj[c] = len(mj_newton_body)
            mj_newton_body.append(c)
        for b in range(model.body_count):                # anything left: off the world
            if self.nb2mj[b] < 0:
                self.nb2mj[b] = len(mj_newton_body)
                mj_newton_body.append(b)
        self.mj2nb = np.asarray(mj_newton_body, int)
        self.nbody = len(self.mj2nb)
        parent_of = {int(jchild[j]): int(jpar[j]) for j in creating}
        self.body_parentid = np.zeros(self.nbody, int)
        for i in range(1, self.nbody):
            p = parent_of.get(int(self.mj2nb[i]), -1)
            self.body_parentid[i] = 0 if p < 0 else int(self.nb2mj[p])
        counts: dict[str, int] = {}
        self.body_names = ["world"]
        for i in range(1, self.nbody):
            name = model.body_label[int(self.mj2nb[i])].replace("/", "_")
            if name not in counts:
                counts[name] = 1
            else:
                while name in counts:
                    counts[name] += 1
                    name = f"{name}_{counts[name]}"
            self.body_names.append(name)

        bmass = model.body_mass.numpy().astype(float)
        self.body_mass = np.zeros(self.nbody)
        self.body_mass[1:] = bmass[self.mj2nb[1:]]
        self.body_com_local = np.zeros((self.nbody, 3))
        self.body_com_local[1:] = model.body_com.numpy()[self.mj2nb[1:]]
        self.body_inertia_local = np.zeros((self.nbody, 3, 3))
        self.body_inertia_local[1:] = model.body_inertia.numpy()[self.mj2nb[1:]].reshape(-1, 3, 3)

        # joints, in creation order, one per DOF axis
        jn: dict[str, int] = {}
        rows = []
        nq = nv = 0
        fric = model.joint_friction.numpy().astype(float)
        damp = model.joint_damping.numpy().astype(float) if model.joint_damping is not None \
            else np.zeros(model.joint_dof_count)
        arm = model.joint_armature.numpy().astype(float)
        for j in order + dynamic_roots:
            t = int(jtype[j])
            if t == int(JT.FIXED):
                continue
            name = model.joint_label[j].replace("/", "_")
            if name not in jn:
                jn[name] = 1
            else:
                while name in jn:
                    jn[name] += 1
                    name = f"{name}_{jn[name]}"
            body = int(self.nb2mj[int(jchild[j])])
            cp, cR = _tf_mat(X_c[j])
            base = dict(newton_joint=int(j), body=body, pos=cp)
            if t == int(JT.FREE):
                rows.append({**base, "type": MP.JNT_FREE, "name": name, "qadr": nq, "dadr": nv,
                             "ndof": int(qd_start[j]), "nq_start": int(q_start[j]),
                             "axis": np.array([0.0, 0.0, 1.0]), "range": (0.0, 0.0),
                             "limited": False, "Xp": _tf_mat(X_p[j]), "Xc": (cp, cR)})
                nq, nv = nq + 7, nv + 6
            elif t == int(JT.BALL):
                rows.append({**base, "type": MP.JNT_BALL, "name": name, "qadr": nq, "dadr": nv,
                             "ndof": int(qd_start[j]), "nq_start": int(q_start[j]),
                             "axis": cR @ np.array([1.0, 0.0, 0.0]), "range": (0.0, 0.0),
                             "limited": False, "Xc": (cp, cR)})
                nq, nv = nq + 4, nv + 3
            else:
                nlin, nang = int(dof_dim[j][0]), int(dof_dim[j][1])
                multi = nlin + nang > 1
                for k in range(nlin + nang):
                    ai = int(qd_start[j]) + k
                    lin = k < nlin
                    nm = name + (("_lin" if lin else "_ang") if multi else "")
                    cnt = nlin if lin else nang
                    if cnt > 1:
                        nm += str(k if lin else k - nlin)
                    lo, hi = float(lower[ai]), float(upper[ai])
                    from newton._src.core.types import MAXVAL
                    rows.append({**base, "type": MP.JNT_SLIDE if lin else MP.JNT_HINGE,
                                 "name": nm, "qadr": nq, "dadr": nv, "ndof": ai,
                                 "nq_start": int(q_start[j]) + k,
                                 "axis": cR @ axis_n[ai].astype(float),
                                 "range": (lo + self.dof_ref[ai], hi + self.dof_ref[ai]),
                                 "limited": not (lo <= -MAXVAL and hi >= MAXVAL)})
                    nq, nv = nq + 1, nv + 1
        self.joint_rows = rows
        self.njnt, self.nq, self.nv = len(rows), nq, nv
        self.jnt_type = np.array([r["type"] for r in rows], np.int32)
        self.jnt_qposadr = np.array([r["qadr"] for r in rows], int)
        self.jnt_dofadr = np.array([r["dadr"] for r in rows], int)
        self.jnt_bodyid = np.array([r["body"] for r in rows], int)
        self.jnt_range = np.array([r["range"] for r in rows], float).reshape(-1, 2)
        self.jnt_limited = np.array([r["limited"] for r in rows], bool)
        self.jnt_pos = np.array([r["pos"] for r in rows], float).reshape(-1, 3)
        self.jnt_axis = np.array([r["axis"] for r in rows], float).reshape(-1, 3)
        self.jnt_names = [r["name"] for r in rows]
        # per-DOF arrays (MuJoCo dof index -> Newton dof index)
        self.dof_newton = np.zeros(nv, int)
        self.dof_jntid = np.zeros(nv, int)
        for k, r in enumerate(rows):
            n = {MP.JNT_FREE: 6, MP.JNT_BALL: 3}.get(r["type"], 1)
            self.dof_newton[r["dadr"]:r["dadr"] + n] = r["ndof"] + np.arange(n)
            self.dof_jntid[r["dadr"]:r["dadr"] + n] = k
        self.dof_frictionloss = fric[self.dof_newton] if nv else np.zeros(0)
        self.dof_damping = damp[self.dof_newton] if nv else np.zeros(0)
        self.dof_armature = arm[self.dof_newton] if nv else np.zeros(0)
        self.body_jntnum = np.bincount(self.jnt_bodyid, minlength=self.nbody) if rows \
            else np.zeros(self.nbody, int)
        self.body_dofnum = np.zeros(self.nbody, int)
        for r in rows:
            self.body_dofnum[r["body"]] += {MP.JNT_FREE: 6, MP.JNT_BALL: 3}.get(r["type"], 1)
        # mocap bodies (articulated world-fixed roots, kinematic standalone roots) are their own
        # weld group in MuJoCo, like a body with joints
        bflags = model.body_flags.numpy() if getattr(model, "body_flags", None) is not None \
            else np.zeros(model.body_count, int)
        kin = int(newton.BodyFlags.KINEMATIC) if hasattr(newton, "BodyFlags") else 0
        self.body_mocap = np.zeros(self.nbody, bool)
        for j in order:
            c = int(jchild[j])
            if jpar[j] == -1 and (int(jtype[j]) == int(JT.FIXED) or (
                    int(jtype[j]) == int(JT.D6) and int(dof_dim[j][0]) + int(dof_dim[j][1]) == 0)):
                self.body_mocap[self.nb2mj[c]] = True
        for j in static_roots:                     # `mocap=None`: kinematic only
            c = int(jchild[j])
            if kin and int(bflags[c]) & kin:
                self.body_mocap[self.nb2mj[c]] = True
        self.body_weldid = np.zeros(self.nbody, int)
        for i in range(1, self.nbody):
            self.body_weldid[i] = i if (self.body_jntnum[i] or self.body_mocap[i]) \
                else self.body_weldid[self.body_parentid[i]]
        self.body_subtreemass = self.body_mass.copy()
        for i in range(self.nbody - 1, 0, -1):
            self.body_subtreemass[self.body_parentid[i]] += self.body_subtreemass[i]
        # ancestor chains for Jacobians: the MuJoCo joints moving each body
        self.body_dofs = []
        for i in range(self.nbody):
            js, b = [], i
            while b > 0:
                js.extend(k for k in range(self.njnt) if self.jnt_bodyid[k] == b)
                b = int(self.body_parentid[b])
            self.body_dofs.append(sorted(js))

        self._geoms(model)
        self.opt = SimpleNamespace(timestep=float(timestep), cone=int(cone),
                                   gravity=np.asarray(gravity if gravity is not None else
                                                      model.gravity.numpy()[0], float).copy(),
                                   enableflags=0, disableflags=0)
        self._ids = {MP.OBJ_BODY: {n: i for i, n in enumerate(self.body_names)},
                     MP.OBJ_JOINT: {n: i for i, n in enumerate(self.jnt_names)},
                     MP.OBJ_GEOM: {n: i for i, n in enumerate(self.geom_names)}}

    # -- geoms ------------------------------------------------------------------------
    def _geoms(self, model):
        import newton
        GT, SF = newton.GeoType, newton.ShapeFlags
        to_mj = {int(GT.PLANE): MP.GEOM_PLANE, int(GT.HFIELD): MP.GEOM_HFIELD,
                 int(GT.SPHERE): MP.GEOM_SPHERE, int(GT.CAPSULE): MP.GEOM_CAPSULE,
                 int(GT.ELLIPSOID): MP.GEOM_ELLIPSOID, int(GT.CYLINDER): MP.GEOM_CYLINDER,
                 int(GT.BOX): MP.GEOM_BOX, int(GT.MESH): MP.GEOM_MESH,
                 int(GT.CONVEX_MESH): MP.GEOM_MESH, int(GT.CONE): MP.GEOM_MESH}
        stype = model.shape_type.numpy()
        flags = model.shape_flags.numpy()
        sbody = model.shape_body.numpy()
        stf = model.shape_transform.numpy()
        sscale = model.shape_scale.numpy().astype(float)
        mu = model.shape_material_mu.numpy().astype(float)
        mut = model.shape_material_mu_torsional.numpy().astype(float)
        mur = model.shape_material_mu_rolling.numpy().astype(float)
        mj = getattr(model, "mujoco", None)
        prio = getattr(mj, "geom_priority", None) if mj is not None else None
        prio = prio.numpy() if prio is not None else np.zeros(len(stype), int)
        smix = getattr(mj, "geom_solmix", None) if mj is not None else None
        smix = smix.numpy().astype(float) if smix is not None else np.ones(len(stype))
        bshapes = model.body_shapes
        order = list(bshapes.get(-1, []))
        for i in range(1, self.nbody):
            order += list(bshapes.get(int(self.mj2nb[i]), []))
        g_shape, g_body, g_type, g_size, g_pos, g_rot, g_aabb, g_data = [], [], [], [], [], [], [], []
        mesh_vert, mesh_adr, mesh_num, mesh_cache = [], [], [], {}
        nvert = 0
        for s in order:
            s = int(s)
            if (flags[s] & int(SF.SITE)) or not (flags[s] & int(SF.COLLIDE_SHAPES)):
                continue
            t = int(stype[s])
            if t not in to_mj:
                continue
            p, R = _tf_mat(stf[s])
            size = sscale[s].copy()
            if np.any(size > 0):
                size[size == 0.0] = size[size > 0][0]
            else:
                size = np.array([5.0, 5.0, 5.0])
            mt = to_mj[t]
            did = -1
            if mt == MP.GEOM_MESH:
                src = model.shape_source[s]
                if t == int(GT.CONE):
                    src = newton.Mesh.create_cone(float(size[0]), float(size[1]),
                                                  up_axis=newton.Axis.Z, compute_normals=False,
                                                  compute_uvs=False, compute_inertia=False)
                    key = ("cone", float(size[0]), float(size[1]))
                    scale = np.ones(3)
                else:
                    key = (id(src), tuple(np.round(sscale[s], 12)))
                    scale = sscale[s]
                if key not in mesh_cache:
                    V = np.asarray(src.vertices, float) * scale
                    F = np.asarray(src.indices, int).reshape(-1, 3)
                    com, Rm = shell_frame(V, F)
                    loc = (V - com) @ Rm
                    mesh_cache[key] = (len(mesh_adr), com, Rm, loc)
                    mesh_adr.append(nvert)
                    mesh_num.append(len(loc))
                    mesh_vert.append(loc)
                    nvert += len(loc)
                did, com, Rm, loc = mesh_cache[key]
                lo, hi = loc.min(0), loc.max(0)
                aabb = np.concatenate([(lo + hi) / 2.0, (hi - lo) / 2.0])
                p, R = p + R @ com, R @ Rm
            elif mt == MP.GEOM_SPHERE:
                aabb = np.r_[np.zeros(3), [size[0]] * 3]
            elif mt == MP.GEOM_CAPSULE:
                aabb = np.r_[np.zeros(3), size[0], size[0], size[1] + size[0]]
            elif mt == MP.GEOM_CYLINDER:
                aabb = np.r_[np.zeros(3), size[0], size[0], size[1]]
            elif mt in (MP.GEOM_BOX, MP.GEOM_ELLIPSOID):
                aabb = np.r_[np.zeros(3), size[:3]]
            else:                                                   # plane / hfield
                aabb = np.array([0.0, 0.0, -5e9, 1e10, 1e10, 5e9])
            g_shape.append(s)
            g_body.append(0 if sbody[s] < 0 else int(self.nb2mj[int(sbody[s])]))
            g_type.append(mt)
            g_size.append(size[:3])
            g_pos.append(p)
            g_rot.append(R)
            g_aabb.append(aabb)
            g_data.append(did)
        self.ngeom = len(g_shape)
        self.geom_shape = np.asarray(g_shape, int)
        self.shape_geom = np.full(len(stype), -1, int)
        self.shape_geom[self.geom_shape] = np.arange(self.ngeom)
        self.geom_bodyid = np.asarray(g_body, int)
        self.geom_type = np.asarray(g_type, np.int32)
        self.geom_size = np.asarray(g_size, float).reshape(-1, 3)
        self.geom_pos = np.asarray(g_pos, float).reshape(-1, 3)
        self.geom_rot = np.asarray(g_rot, float).reshape(-1, 3, 3)
        self.geom_quat = np.array([mat_to_quat_wxyz(R) for R in self.geom_rot]).reshape(-1, 4)
        self.geom_aabb = np.asarray(g_aabb, float).reshape(-1, 6)
        self.geom_dataid = np.asarray(g_data, int)
        self.geom_contype = np.ones(self.ngeom, np.int32)
        self.geom_conaffinity = np.ones(self.ngeom, np.int32)
        # the readers find a leaf's colliders by MuJoCo's group 3 (`_leaf_geoms`)
        self.geom_group = np.where(self.geom_bodyid != 0, 3, 0).astype(np.int32)
        self.geom_names = [f"{model.shape_label[s]}_{s}" for s in g_shape]
        self.geom_friction = np.stack([mu, mut, mur], 1)[self.geom_shape] if self.ngeom \
            else np.zeros((0, 3))
        self.geom_priority = np.asarray(prio)[self.geom_shape] if self.ngeom else np.zeros(0)
        self.geom_solmix = np.asarray(smix)[self.geom_shape] if self.ngeom else np.zeros(0)
        self.mesh_vertadr = np.asarray(mesh_adr, int)
        self.mesh_vertnum = np.asarray(mesh_num, int)
        self.mesh_vert = np.vstack(mesh_vert) if mesh_vert else np.zeros((0, 3))
        self.nmesh = len(mesh_adr)

    # -- names ------------------------------------------------------------------------
    def name2id(self, kind: str, name) -> int:
        return -1 if name is None else int(self._ids[kind].get(name, -1))

    def id2name(self, kind: str, i: int) -> str | None:
        names = {MP.OBJ_BODY: self.body_names, MP.OBJ_JOINT: self.jnt_names,
                 MP.OBJ_GEOM: self.geom_names}[kind]
        return names[i] if 0 <= int(i) < len(names) else None

    def geom_local_points(self, g: int) -> np.ndarray:
        """Mesh vertices in the geom frame, else the geom's AABB corners (what
        `floor_scene.lowest_collider_z` and `support_points` read)."""
        if int(self.geom_type[g]) == MP.GEOM_MESH and int(self.geom_dataid[g]) >= 0:
            m = int(self.geom_dataid[g])
            a, n = int(self.mesh_vertadr[m]), int(self.mesh_vertnum[m])
            if n > 0:
                return self.mesh_vert[a:a + n]
        c, h = self.geom_aabb[g, :3], self.geom_aabb[g, 3:]
        return c + _CORNERS * h

    def immovable(self, b: int) -> bool:
        """A body welded to the world (its weld group has no DOF): Newton's contact
        conversion drops a pair of two such bodies."""
        return b == 0 or int(self.body_dofnum[int(self.body_weldid[b])]) == 0


class _W:
    __slots__ = ("number",)

    def __init__(self):
        self.number = 0


class Contacts:
    """``data.contact``: arrays (``dist``, ``geom``, ``pos``, ``frame``, ``friction``)
    and per-contact records (``.geom1``, ``.geom2``, ``.pos``, ``.dist``, ``.friction``)."""

    class _C:
        __slots__ = ("geom1", "geom2", "pos", "dist", "friction", "frame")

    def __init__(self, dist, geom, pos, friction, frame):
        self.dist, self.geom, self.pos, self.friction, self.frame = dist, geom, pos, friction, frame

    def __getitem__(self, i):
        c = self._C()
        c.geom1, c.geom2 = int(self.geom[i, 0]), int(self.geom[i, 1])
        c.pos, c.dist, c.friction = self.pos[i], float(self.dist[i]), self.friction[i]
        c.frame = self.frame[i]
        return c


def convert_contacts(nm: NModel, cbuf, body_q: np.ndarray) -> tuple[int, Contacts]:
    """Newton's contacts as MuJoCo contacts, the way `SolverMuJoCo` hands them to
    MuJoCo-Warp (`convert_newton_contacts_to_mjwarp_kernel`): surface separation along
    the normal minus both effective thicknesses (``dist <= 0`` touching), the midpoint of
    the two effective surface points, MuJoCo's friction mix (priority, else the max,
    floored at `MJ_MINMU`, scaled by a per-contact friction), pairs of two bodies welded to
    the world dropped. ``body_q`` is the state the pipeline collided."""
    model = nm.newton
    n = int(cbuf.rigid_contact_count.numpy()[0])
    n = min(n, int(cbuf.rigid_contact_max))
    if n == 0:
        z = np.zeros((0, 3))
        return 0, Contacts(np.zeros(0), np.zeros((0, 2), int), z, np.zeros((0, 5)), np.zeros((0, 3, 3)))
    s0 = cbuf.rigid_contact_shape0.numpy()[:n]
    s1 = cbuf.rigid_contact_shape1.numpy()[:n]
    ok = (s0 >= 0) & (s1 >= 0)
    g0 = np.where(ok, nm.shape_geom[np.maximum(s0, 0)], -1)
    g1 = np.where(ok, nm.shape_geom[np.maximum(s1, 0)], -1)
    ok &= (g0 >= 0) & (g1 >= 0)
    b0 = nm.geom_bodyid[np.maximum(g0, 0)]
    b1 = nm.geom_bodyid[np.maximum(g1, 0)]
    imm = np.array([nm.immovable(int(b)) for b in range(nm.nbody)])
    ok &= ~(imm[b0] & imm[b1])
    idx = np.nonzero(ok)[0]
    if not len(idx):
        z = np.zeros((0, 3))
        return 0, Contacts(np.zeros(0), np.zeros((0, 2), int), z, np.zeros((0, 5)), np.zeros((0, 3, 3)))
    sb = model.shape_body.numpy()
    smargin = model.shape_margin.numpy().astype(float)
    p0 = cbuf.rigid_contact_point0.numpy()[idx].astype(float)
    p1 = cbuf.rigid_contact_point1.numpy()[idx].astype(float)
    nrm = cbuf.rigid_contact_normal.numpy()[idx].astype(float)
    o0 = cbuf.rigid_contact_offset0.numpy()[idx].astype(float)
    o1 = cbuf.rigid_contact_offset1.numpy()[idx].astype(float)
    m0 = cbuf.rigid_contact_margin0.numpy()[idx].astype(float)
    m1 = cbuf.rigid_contact_margin1.numpy()[idx].astype(float)
    sh0, sh1 = s0[idx], s1[idx]
    th0, th1 = m0 - smargin[sh0], m1 - smargin[sh1]
    sc0 = np.divide(th0, m0, out=np.zeros_like(th0), where=m0 != 0)
    sc1 = np.divide(th1, m1, out=np.zeros_like(th1), where=m1 != 0)

    def world(bodies, pts):
        out = pts.copy()
        for i, b in enumerate(bodies):
            if b >= 0:
                p, R = _tf_mat(body_q[b])
                out[i] = p + R @ pts[i]
        return out

    bA, bB = sb[sh0], sb[sh1]
    xa, xb = world(bA, p0), world(bB, p1)
    pa, pb = world(bA, p0 + o0 * sc0[:, None]), world(bB, p1 + o1 * sc1[:, None])
    dist = np.einsum("ij,ij->i", nrm, xb - xa) - (th0 + th1)
    pos = 0.5 * (pa + pb)
    ga, gb = g0[idx], g1[idx]
    pa_, pb_ = nm.geom_priority[ga], nm.geom_priority[gb]
    fr = np.where((pa_ > pb_)[:, None], nm.geom_friction[ga],
                  np.where((pb_ > pa_)[:, None], nm.geom_friction[gb],
                           np.maximum(nm.geom_friction[ga], nm.geom_friction[gb])))
    fric = np.maximum(MJ_MINMU, np.stack([fr[:, 0], fr[:, 0], fr[:, 1], fr[:, 2], fr[:, 2]], 1))
    if getattr(cbuf, "rigid_contact_stiffness", None) is not None and \
            getattr(cbuf, "rigid_contact_friction", None) is not None:
        fs = cbuf.rigid_contact_friction.numpy()[idx].astype(float)
        sc = np.where(fs > 0.0, fs, 1.0)
        fric[:, 0] *= sc
        fric[:, 1] *= sc
    frame = np.zeros((len(idx), 3, 3))
    frame[:, 0] = nrm
    return len(idx), Contacts(dist, np.stack([ga, gb], 1), pos, fric, frame)


# --- the data ------------------------------------------------------------------------
class NData:
    """The `MjData` fields the readers touch, from Newton states (see the module
    docstring). :meth:`refresh` after every step / restore; frames and contacts are
    computed lazily."""

    _KIN = ("xpos", "xquat", "xmat", "xipos", "subtree_com", "xanchor", "xaxis",
            "geom_xpos", "geom_xmat", "energy")

    def __init__(self, nm: NModel):
        self.m = nm
        self.model = nm.newton
        self.warning = [_W() for _ in range(8)]
        self.time = 0.0
        self.qpos = np.zeros(nm.nq)
        self.qvel = np.zeros(nm.nv)
        self.qacc = np.zeros(nm.nv)
        self._body_q = np.zeros((self.model.body_count, 7))
        self._body_qd = np.zeros((self.model.body_count, 6))
        self._kin_qpos = self.qpos
        self._cache: dict = {}
        self._contact_src = None
        self._scratch = None

    # -- state in ---------------------------------------------------------------------
    def refresh(self, state_q, state_kin=None, *, contacts=None, contact_body_q=None,
                qvel_prev=None, dt: float | None = None, t: float | None = None) -> None:
        """qpos/qvel from ``state_q``; frames from ``state_kin`` (default the same
        state); contacts from Newton's ``contacts`` as collided at ``contact_body_q``.
        With ``qvel_prev`` and ``dt``, qacc is the step's acceleration (see
        :meth:`_qacc`)."""
        jq = state_q.joint_q.numpy().astype(float)
        jqd = state_q.joint_qd.numpy().astype(float)
        bq = state_q.body_q.numpy().astype(float)
        bqd = state_q.body_qd.numpy().astype(float)
        self.qpos, self.qvel = self._to_mj(jq, jqd, bq, bqd)
        kin = state_q if state_kin is None else state_kin
        if kin is state_q:
            self._body_q, self._body_qd, self._kin_qpos = bq, bqd, self.qpos
        else:
            self._body_q = kin.body_q.numpy().astype(float)
            self._body_qd = kin.body_qd.numpy().astype(float)
            self._kin_qpos = self._to_mj(kin.joint_q.numpy().astype(float),
                                         kin.joint_qd.numpy().astype(float),
                                         self._body_q, self._body_qd)[0]
        if qvel_prev is not None and dt:
            self.qacc = self._qacc(qvel_prev, dt)
        if t is not None:
            self.time = float(t)
        self._cache.clear()
        if contacts is not None:
            self._contact_src = (contacts, contact_body_q)

    def _to_mj(self, jq, jqd, bq, bqd):
        nm = self.m
        qpos, qvel = np.zeros(nm.nq), np.zeros(nm.nv)
        for r in nm.joint_rows:
            a, d = r["qadr"], r["dadr"]
            if r["type"] == MP.JNT_FREE:
                nb = int(nm.mj2nb[r["body"]])
                p, R = _tf_mat(bq[nb])
                qpos[a:a + 3] = p
                x, y, z, w = bq[nb, 3:7]
                qpos[a + 3:a + 7] = (w, x, y, z)
                v_com, w_world = bqd[nb, :3], bqd[nb, 3:6]
                qvel[d:d + 3] = v_com - np.cross(w_world, R @ nm.body_com_local[r["body"]])
                qvel[d + 3:d + 6] = R.T @ w_world
            elif r["type"] == MP.JNT_BALL:
                qs = r["nq_start"]
                x, y, z, w = jq[qs:qs + 4]
                qpos[a:a + 4] = (w, x, y, z)
                qvel[d:d + 3] = jqd[r["ndof"]:r["ndof"] + 3]
            else:
                qpos[a] = jq[r["nq_start"]] + nm.dof_ref[r["ndof"]]
                qvel[d] = jqd[r["ndof"]]
        return qpos, qvel

    def mj_qvel(self, state) -> np.ndarray:
        """MuJoCo-layout qvel of a Newton ``state`` (without touching the readings)."""
        _, qv = self._to_mj(state.joint_q.numpy().astype(float),
                            state.joint_qd.numpy().astype(float),
                            state.body_q.numpy().astype(float),
                            state.body_qd.numpy().astype(float))
        return qv

    def to_newton_q(self, qpos=None) -> np.ndarray:
        """Newton ``joint_q`` for a MuJoCo-layout ``qpos`` (default the current one)."""
        nm = self.m
        qpos = self.qpos if qpos is None else np.asarray(qpos, float)
        jq = self.model.joint_q.numpy().astype(float).copy()
        for r in nm.joint_rows:
            a = r["qadr"]
            if r["type"] == MP.JNT_FREE:
                w, x, y, z = qpos[a + 3:a + 7]
                Rw = quat_xyzw_to_mat((x, y, z, w))
                pp, Rp = r["Xp"]
                cp, Rc = r["Xc"]
                # joint = Xp^-1 * world * Xc
                R = Rp.T @ Rw @ Rc
                p = Rp.T @ (Rw @ cp + qpos[a:a + 3] - pp)
                qn = mat_to_quat_wxyz(R)
                qs = r["nq_start"]
                jq[qs:qs + 3] = p
                jq[qs + 3:qs + 7] = (qn[1], qn[2], qn[3], qn[0])
            elif r["type"] == MP.JNT_BALL:
                w, x, y, z = qpos[a:a + 4]
                jq[r["nq_start"]:r["nq_start"] + 4] = (x, y, z, w)
            else:
                jq[r["nq_start"]] = qpos[a] - nm.dof_ref[r["ndof"]]
        return jq

    def _qacc(self, qvel_prev, dt) -> np.ndarray:
        """The step's acceleration as MuJoCo-Warp leaves it in ``qacc``: the forward
        (constraint-solved) acceleration. Euler / implicitfast integrate damping
        implicitly, ``(M + dt D) a_int = M a``, so ``a = a_int + dt M^-1 D a_int`` with
        ``a_int = (qvel - qvel_prev) / dt``."""
        a_int = (self.qvel - np.asarray(qvel_prev, float)) / dt
        D = self.m.dof_damping
        if self.m.nv and np.any(D > 0) and np.all(np.isfinite(a_int)):
            M = self.mass_matrix(self._body_q)
            try:
                a_int = a_int + dt * np.linalg.solve(M, D * a_int)
            except np.linalg.LinAlgError:
                pass
        return a_int

    # -- frames -----------------------------------------------------------------------
    def __getattr__(self, k):
        if k in NData._KIN:
            if "xpos" not in self._cache:
                self._frames()
            if k in ("geom_xpos", "geom_xmat") and "geom_xpos" not in self._cache:
                self._geom_frames()
            if k == "energy" and "energy" not in self._cache:
                self._cache["energy"] = self._energy()
            return self._cache[k]
        raise AttributeError(k)

    def _frames(self):
        nm, bq = self.m, self._body_q
        nb = nm.nbody
        xpos, xmat, xquat = np.zeros((nb, 3)), np.zeros((nb, 9)), np.zeros((nb, 4))
        xmat[0] = np.eye(3).ravel()
        xquat[0] = (1.0, 0.0, 0.0, 0.0)
        xipos = np.zeros((nb, 3))
        for i in range(1, nb):
            p, R = _tf_mat(bq[int(nm.mj2nb[i])])
            xpos[i], xmat[i] = p, R.ravel()
            x, y, z, w = bq[int(nm.mj2nb[i]), 3:7]
            q = np.array([w, x, y, z])
            xquat[i] = q / (np.linalg.norm(q) or 1.0)
            xipos[i] = p + R @ nm.body_com_local[i]
        st = nm.body_mass[:, None] * xipos
        mass = nm.body_mass.copy()
        acc, accm = st.copy(), mass.copy()
        for i in range(nb - 1, 0, -1):
            acc[nm.body_parentid[i]] += acc[i]
            accm[nm.body_parentid[i]] += accm[i]
        sub = np.where(accm[:, None] > 0, acc / np.where(accm > 0, accm, 1.0)[:, None], xipos)
        xanchor, xaxis = np.zeros((nm.njnt, 3)), np.zeros((nm.njnt, 3))
        for k in range(nm.njnt):
            b = int(nm.jnt_bodyid[k])
            R = xmat[b].reshape(3, 3)
            xanchor[k] = xpos[b] + R @ nm.jnt_pos[k]
            # MuJoCo leaves a free joint's axis unrotated
            xaxis[k] = nm.jnt_axis[k] if int(nm.jnt_type[k]) == MP.JNT_FREE else R @ nm.jnt_axis[k]
        # MuJoCo places a joint's anchor before applying that joint (and the later ones
        # on its body): a slide's anchor stays where the slide starts, at q = qpos0
        for k in range(nm.njnt):
            if int(nm.jnt_type[k]) != MP.JNT_SLIDE:
                continue
            b = int(nm.jnt_bodyid[k])
            for j in range(k, nm.njnt):
                if int(nm.jnt_bodyid[j]) == b and int(nm.jnt_type[j]) == MP.JNT_SLIDE:
                    r = nm.joint_rows[j]
                    xanchor[k] -= xaxis[j] * (self._kin_qpos[r["qadr"]] - nm.dof_ref[r["ndof"]])
        self._cache.update(xpos=xpos, xmat=xmat, xquat=xquat, xipos=xipos, subtree_com=sub,
                           xanchor=xanchor, xaxis=xaxis)

    def _geom_frames(self):
        nm = self.m
        xpos, xmat = self.xpos, self.xmat
        gx, gm = np.zeros((nm.ngeom, 3)), np.zeros((nm.ngeom, 9))
        for g in range(nm.ngeom):
            b = int(nm.geom_bodyid[g])
            R = xmat[b].reshape(3, 3)
            gx[g] = xpos[b] + R @ nm.geom_pos[g]
            gm[g] = (R @ nm.geom_rot[g]).ravel()
        self._cache.update(geom_xpos=gx, geom_xmat=gm)

    def body_inertia_world(self, i: int) -> np.ndarray:
        R = self.xmat[i].reshape(3, 3)
        return R @ self.m.body_inertia_local[i] @ R.T

    def _energy(self) -> np.ndarray:
        """[potential, kinetic] of the frames' state, as MuJoCo's ``energy``: gravity
        (-sum m g.com) + joint springs; 0.5 sum (m v_com^2 + w.I w)."""
        nm = self.m
        g = np.asarray(nm.opt.gravity, float)
        pe = -float(np.sum(nm.body_mass * (self.xipos @ g)))
        for r in nm.joint_rows:
            if r["type"] in MP.HINGE_SLIDE:
                k = nm.dof_stiffness_n[r["ndof"]]
                if k:
                    q = self._kin_qpos[r["qadr"]]
                    pe += 0.5 * k * (q - nm.dof_springref_n[r["ndof"]]) ** 2
        ke = 0.0
        for i in range(1, nm.nbody):
            nb = int(nm.mj2nb[i])
            v, w = self._body_qd[nb, :3], self._body_qd[nb, 3:6]
            ke += 0.5 * (nm.body_mass[i] * float(v @ v) + float(w @ self.body_inertia_world(i) @ w))
        return np.array([pe, ke])

    # -- contacts ---------------------------------------------------------------------
    def _contacts(self):
        if "contact" not in self._cache:
            if self._contact_src is None or self._contact_src[0] is None:
                self._cache["contact"] = (0, Contacts(np.zeros(0), np.zeros((0, 2), int),
                                                      np.zeros((0, 3)), np.zeros((0, 5)),
                                                      np.zeros((0, 3, 3))))
            else:
                cb, bq = self._contact_src
                self._cache["contact"] = convert_contacts(self.m, cb, bq)
        return self._cache["contact"]

    @property
    def ncon(self) -> int:
        return self._contacts()[0]

    @property
    def contact(self) -> Contacts:
        return self._contacts()[1]

    # -- the engine-side operations (`simsure.core.mjproto`) --------------------------------
    def forward(self) -> None:
        """Frames from the current ``qpos`` (a reader may have edited it): Newton's
        `eval_fk` on a scratch state. Velocities are not touched."""
        import newton
        import warp as wp
        if self._scratch is None:
            self._scratch = self.model.state()
        jq = self.to_newton_q()
        with wp.ScopedDevice(self.model.device):
            self._scratch.joint_q.assign(jq.astype(np.float32))
            self._scratch.joint_qd.zero_()
            newton.eval_fk(self.model, self._scratch.joint_q, self._scratch.joint_qd,
                           self._scratch)
        self._body_q = self._scratch.body_q.numpy().astype(float)
        self._kin_qpos = self.qpos.copy()
        self._cache = {k: v for k, v in self._cache.items() if k == "contact"}

    def _dof_columns(self, k: int, point: np.ndarray):
        """(linear, angular) world Jacobian columns of MuJoCo joint ``k``'s DOFs at
        ``point`` (for a body the joint moves)."""
        nm = self.m
        r = nm.joint_rows[k]
        t = r["type"]
        if t == MP.JNT_HINGE:
            a, c = self.xaxis[k], self.xanchor[k]
            return [np.cross(a, point - c)], [a]
        if t == MP.JNT_SLIDE:
            return [self.xaxis[k].copy()], [np.zeros(3)]
        R = self.xmat[r["body"]].reshape(3, 3)
        if t == MP.JNT_FREE:
            x = self.xpos[r["body"]]
            return ([np.eye(3)[i] for i in range(3)] + [np.cross(R[:, i], point - x) for i in range(3)],
                    [np.zeros(3)] * 3 + [R[:, i] for i in range(3)])
        c = self.xanchor[k]                                          # ball
        return [np.cross(R[:, i], point - c) for i in range(3)], [R[:, i] for i in range(3)]

    def jacp(self, point, body: int) -> np.ndarray:
        """`mj_jac`'s translational Jacobian (3, nv) of a world point on ``body``."""
        out = np.zeros((3, self.m.nv))
        for k in self.m.body_dofs[int(body)]:
            lin, _ = self._dof_columns(k, np.asarray(point, float))
            d = int(self.m.jnt_dofadr[k])
            for i, c in enumerate(lin):
                out[:, d + i] = c
        return out

    def _body_jacs(self, i: int):
        """(Jv at the body CoM, Jw), each (3, nv)."""
        nm = self.m
        Jv, Jw = np.zeros((3, nm.nv)), np.zeros((3, nm.nv))
        for k in nm.body_dofs[i]:
            lin, ang = self._dof_columns(k, self.xipos[i])
            d = int(nm.jnt_dofadr[k])
            for c, (l_, a_) in enumerate(zip(lin, ang)):
                Jv[:, d + c], Jw[:, d + c] = l_, a_
        return Jv, Jw

    def mass_matrix(self, body_q=None) -> np.ndarray:
        """Joint-space inertia M (nv, nv) = sum_b Jv^T m Jv + Jw^T I Jw, + armature."""
        nm = self.m
        if body_q is not None and body_q is not self._body_q:
            saved, self._body_q = self._body_q, body_q
            self._cache = {k: v for k, v in self._cache.items() if k == "contact"}
            try:
                return self.mass_matrix()
            finally:
                self._body_q = saved
                self._cache = {k: v for k, v in self._cache.items() if k == "contact"}
        M = np.diag(nm.dof_armature.astype(float)) if nm.nv else np.zeros((0, 0))
        for i in range(1, nm.nbody):
            if nm.body_mass[i] <= 0 and not np.any(nm.body_inertia_local[i]):
                continue
            Jv, Jw = self._body_jacs(i)
            M += nm.body_mass[i] * Jv.T @ Jv + Jw.T @ self.body_inertia_world(i) @ Jw
        return M

    def mass_diag(self, dof: int) -> float:
        """M[dof, dof] (`mj_compat.mass_diag`)."""
        nm = self.m
        k = int(nm.dof_jntid[dof])
        c = dof - int(nm.jnt_dofadr[k])
        tot = float(nm.dof_armature[dof])
        for i in range(1, nm.nbody):
            if k not in nm.body_dofs[i]:
                continue
            lin, ang = self._dof_columns(k, self.xipos[i])
            v, w = lin[c], ang[c]
            tot += nm.body_mass[i] * float(v @ v) + float(w @ self.body_inertia_world(i) @ w)
        return tot

    def gravity_bias(self) -> np.ndarray:
        """``qfrc_bias`` with velocities zeroed: -sum_b Jv_b^T (m_b g)."""
        nm = self.m
        g = np.asarray(nm.opt.gravity, float)
        out = np.zeros(nm.nv)
        for i in range(1, nm.nbody):
            if nm.body_mass[i] <= 0:
                continue
            Jv, _ = self._body_jacs(i)
            out -= Jv.T @ (nm.body_mass[i] * g)
        return out

    @property
    def qfrc_bias(self) -> np.ndarray:
        return self.gravity_bias()
