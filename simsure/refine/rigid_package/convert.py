"""Authored URDF package -> MJCF on one arm of the repair ladder (`convert_authored`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from simsure.core import materials as mat_mod
from simsure.refine.rigid_package.articulation_check import check_model as check_articulation
from simsure.refine.rigid_package.urdf import (  # noqa: F401  (re-exported)
    _origin_T, _parse_package, _pick_authored_target, _resolve_urdf)


def _detect_front_axis(leaf_lo, leaf_hi, carc_lo, carc_hi) -> str:
    """Front = the door/leaf's outward normal: its thinnest bbox axis, signed toward
    the side of the carcass the leaf sits on. A door is a thin panel, so its thin
    axis is the face normal; the opening is on that side of the carcass."""
    leaf_sz = leaf_hi - leaf_lo
    ax = int(np.argmin(leaf_sz))               # door normal = thinnest dimension
    leaf_c = 0.5 * (leaf_lo + leaf_hi)
    carc_c = 0.5 * (carc_lo + carc_hi)
    sgn = 1 if (leaf_c[ax] - carc_c[ax]) >= 0 else -1
    return f"{'+' if sgn > 0 else '-'}{'xyz'[ax]}"


def convert_authored(package_dir, out_dir, *, arm: str | None = None,
                     name: str | None = None, up_axis=None,
                     prior_dir=None, joint_override: str | None = None,
                     rigid: bool = False) -> dict:
    """Authored URDF package -> MJCF on one arm.

    Collision comes from `LadderEmitter` (not a primitive box shell): S0 is each link's
    own visual mesh as a convex-hull collider, and the `coacd` repair decomposes it.

    Args:
      package_dir: the authored package (`model.urdf`, `meshes/part_N.glb`,
        `part_materials.json`), or the URDF file itself.
      out_dir: where the asset is written (created fresh; an existing one is replaced).
      arm: a named or custom arm (`core.arms.arm_repairs`); None = S0, the asset as
        given.
      name: MJCF model name (default: `out_dir`'s name).
      up_axis: raw-GLB-frame up answer (`"+X".."-Z"` or a 3-vector). The package is
        already glTF-Y-up -> Z-up, so `"+Y"` / `None` is a
        no-op; anything else re-stands the whole package -- meshes, pivot and axis --
        before any collider is built. (Its scale came from the max extent, which a
        rotation does not change.)
      prior_dir: directory holding `object_prior.json`; default the package's parent
        (the object's work dir) when one is there. Read for grounding fields on every
        arm.
      joint_override: URDF joint name to articulate (default: `_pick_authored_target`).
      rigid: ignore every joint and emit one body on a freejoint (`Rigid-*`).

    Returns the `convert_info` dict (also written to `out_dir/convert_info.json`).
    """
    from simsure.refine.rigid_package import ladder as ovj
    from simsure.refine.convert import roles
    from simsure.priors import reader as _op

    urdf = _resolve_urdf(str(package_dir))
    src = urdf.parent
    out = Path(out_dir)
    name = name or out.name
    rp, letter = ovj.repairs_for(arm)
    notes: list[str] = []

    links, joints, root_link = _parse_package(urdf)
    target = None if rigid else _pick_authored_target(joints, joint_override)
    if target is not None and target["type"] == "continuous":
        raise RuntimeError("continuous joint: the authored-package route builds bounded "
                           "joints only (the range comes from the URDF limits, which a "
                           "continuous joint does not have)")

    # world transform of every link at q=0 (all joints at their origin)
    Tw = {root_link: np.eye(4)}
    pending = list(joints)
    while pending:
        progressed = False
        for j in list(pending):
            if j["parent"] in Tw:
                Tw[j["child"]] = Tw[j["parent"]] @ j["T"]
                pending.remove(j)
                progressed = True
        if not progressed:
            raise RuntimeError("authored URDF joint tree is disconnected")
    kids: dict[str, list[str]] = {}
    for j in joints:
        kids.setdefault(j["parent"], []).append(j["child"])

    def subtree(n):
        out_, st = [], [n]
        while st:
            x = st.pop()
            out_.append(x)
            st.extend(kids.get(x, []))
        return out_

    leaf_links = set(subtree(target["child"])) if target is not None else set()

    # frame fix: the package frame is Z-up iff the raw +Y was up
    R_fix = np.eye(3)
    if up_axis is not None:
        u = ovj.parse_up_axis(up_axis)
        R_fix = ovj.align_to_z(ovj.R_YUP @ u)
        notes.append(f"up_axis {up_axis!r}: package re-stood before colliders")
    T_fix = np.eye(4)
    T_fix[:3, :3] = R_fix

    authored = mat_mod.load(src)
    mat_by_body = ({p.body: p.material for p in authored.parts.values() if p.body}
                   if authored is not None else {})

    def pieces_of(link_names):
        ps = []
        for ln in link_names:
            for fname, Tv in links.get(ln, []):
                f = (src / fname).resolve()
                if not f.exists():
                    raise FileNotFoundError(f"visual mesh {fname} of link {ln} missing")
                mesh, vis = ovj.load_visual_file(f, T_fix @ Tw[ln] @ Tv)
                if mesh is None:
                    continue
                ps.append(ovj.Piece(name=ln, mesh=mesh, visuals=vis,
                                    material=mat_by_body.get(ln),
                                    is_handle=bool(ln in leaf_links
                                                   and ovj.HANDLE_RE.search(ln))))
        return ps

    carcass = pieces_of([n for n in links if n not in leaf_links])
    leaf = pieces_of(sorted(leaf_links)) if target is not None else None
    if not carcass or (target is not None and not leaf):
        raise RuntimeError("authored package: carcass or leaf has no visual mesh")

    pdir = Path(prior_dir) if prior_dir else (
        src.parent if (src.parent / "object_prior.json").exists() else None)
    prior = _op.load(pdir) if pdir else None

    joint = None
    # No obstruction trim. Such a trim sweeps the leaf against this arm's carcass
    # colliders, so it would make the joint range depend on the arm -- S0's hull fills
    # the cavity and trims to a stub, a hollow carcass does not --
    # and two arms would differ in a joint, not a repair. The authored range is kept on
    # every arm; live contact decides what the leaf hits. `authored_limit_trim: None`
    # records the choice.
    # TODO(hack): `scale_rescale` (always 1) and `vlm_size` (always {}) are constants
    # (the prior-height rescale is not in this repo) — kept so records stay
    # byte-identical with the equivalence reference outputs — drop the keys — at the next
    # record-schema bump.
    extra = {"source": "objaverse_author", "from": str(src), "package_dir": str(src),
             "up_axis": up_axis, "scale_rescale": 1.0, "vlm_size": {},
             "authored_limit_trim": None}
    if target is not None:
        Tj = T_fix @ Tw[target["child"]]
        pivot = Tj[:3, 3].copy()
        axis = Tj[:3, :3] @ (target["axis"] / (np.linalg.norm(target["axis"]) or 1.0))
        jtype = "hinge" if target["type"] == "revolute" else "slide"
        lo, hi = float(target["lower"] or 0.0), float(target["upper"] or 0.0)
        leaf_ext = float(np.max(trimesh.util.concatenate([p.mesh for p in leaf]).extents))
        widened = False
        # On the span, not on `hi` with `lo == 0`: authored candidates are swept both
        # ways from rest, so their ranges almost always have lo < 0 (a door
        # [-0.187, 1.745], a drawer [-1.25, 30]), and a `lo == 0` guard would never fire.
        if rp.joint_range:
            span2 = ovj.widen_range(jtype, hi - lo, leaf_ext, notes)
            widened, hi = span2 != (hi - lo), lo + span2
        joint = {"type": jtype, "pivot": pivot, "axis": axis, "range": (lo, hi)}

        # diagnostics, measured on the same geometry
        lv = np.vstack([p.mesh.vertices for p in leaf])
        cv = np.vstack([p.mesh.vertices for p in carcass])
        llo, lhi, clo, chi = lv.min(0), lv.max(0), cv.min(0), cv.max(0)
        if jtype == "slide":
            k = int(np.argmax(np.abs(axis)))
            sgn = 1.0 if (0.5 * (llo + lhi))[k] >= (0.5 * (clo + chi))[k] else -1.0
            fa = f"{'+' if sgn > 0 else '-'}{'xyz'[k]}"
        else:
            fa = _detect_front_axis(llo, lhi, clo, chi)
        nl, nc = len(lv), len(cv)
        leaf_frac = round(nl / max(nl + nc, 1), 4)
        seg_ok = 0.05 <= leaf_frac <= 0.60
        names = [n for n in sorted(leaf_links)]
        extra.update({
            "authored_joint": target["name"],
            "range_widened": widened,
            "leaf_vertex_fraction": leaf_frac, "segmentation_ok": bool(seg_ok),
            "cousin": {"front_axis": fa},
            "downward_door": bool(jtype == "hinge" and abs(axis[2]) < 0.5),
            "leaf_part_names": names,
            "leaf_spinner": bool(any(roles.SPINNER_RE.search(n) for n in names))
                            and not any(roles.CLOSURE_RE.search(n) for n in names),
        })

    em = ovj.LadderEmitter(name, out, rp, letter, notes=notes,
                           category=_op.class_of(prior) or "")
    info = em.emit(carcass, leaf, joint, prior=prior, extra_info=extra,
                   prior_fields=(_op.info_fields_for(pdir) if pdir
                                 else _op.convert_info_fields(None)))
    if target is not None:
        info["graspable"] = bool(info.get("handle_geom") and info.get("segmentation_ok"))
        try:
            info["articulation"] = check_articulation(
                out / "model.xml", "j_target", carcass_body="base",
                front_axis=info["cousin"]["front_axis"], name=name)
        except Exception as e:                                          # noqa: BLE001
            # a DIAGNOSTIC, not a gate: recorded as unmeasured, the asset stands
            info["articulation"] = {"passed": None, "error": f"{type(e).__name__}: {e}"}
        (out / "convert_info.json").write_text(json.dumps(info, indent=2,
                                                          default=ovj._json_default))
    print(f"wrote {out}/model.xml arm={letter} repairs={info['repairs']} "
          f"colliders={info['collider_kind']}x{info['collision_hulls']} "
          f"handle={info.get('handle_source')}")
    return info
