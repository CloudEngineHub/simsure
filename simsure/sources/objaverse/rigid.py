"""Objaverse rigid objects: the rigid package (`work/<uid>/pkg_rigid/`) and its staging.

A rigid object is built by `refine.rigid_package` (`convert_authored(rigid=True)` on the
ladder emitter, its own mass bake), not by the PhysXVerse converter. Its input is a
run root, `[sources.objaverse] work`:

    work/<uid>/parts.json, part_faces.npz   the part split (the Objaverse joint export)
    work/<uid>/route.json                   `up_raw`
    work/<uid>/screen.json                  optional screening answer: `category`, `height_m`
    work/<uid>/object_prior.json            the VLM prior (height, materials, grounding)
    work/<uid>/pkg_rigid/                   the emitted package (`emit_rigid`)
    intake/routes.json                      `routed[<uid>]`: title, synsets
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from simsure.sources import _roots
from simsure.sources.objaverse import package as P

#: category -> largest extent (m), the scale fallback when neither `screen.json` nor the
#: object prior gives a height.
# Objaverse GLBs come in arbitrary units (mm/cm/inches). Physics needs metres.
# A "900 m" cabinet gets its density scaled to ~0 by the leaf-mass cap and MuJoCo
# rejects the body. Rescale to a per-category max-extent prior unless the model is
# already plausibly metric (within 1.8x of prior).
SIZE_PRIOR = [
    # First match wins, so the specific compound names come first: "table lamp" must
    # hit `lamp` (0.5 m) before `desk|table|dresser` (1.4 m). Any entry added below a
    # more general pattern is dead.
    (r"table lamp|desk lamp|floor lamp|lamp|lantern|sconce", 0.5),
    (r"laptop|notebook computer", 0.35),
    (r"toolbox|tool box|briefcase|suitcase", 0.5),
    (r"nightstand|bedside", 0.6),
    (r"bookc|shelf|shelv", 1.8),
    # --- furniture ---
    (r"fridge|refriger|rafrig|freezer", 1.9), (r"wardrobe|closet|armoire", 2.0),
    (r"cabinet|cupboard|sideboard|hutch", 1.4),
    (r"desk|table|dresser", 1.4), (r"drawer|chest", 1.1),
    (r"stove|oven|washer|washing|dishwash", 0.9), (r"microwave", 0.55),
    (r"toilet", 0.75),
    # --- non-furniture categories. Without these a door, a padlock or a pair of pliers
    # falls through to the 1.2 m default,
    # and that default is not neutral: mass goes as scale^3, so a 2 m door rescaled to
    # 1.2 m weighs 0.22x what it should and every gate downstream measures a different
    # object. Values are the object's largest extent in metres.
    (r"\bdoor\b|doorway|gate\b", 2.0), (r"locker", 1.8),
    (r"piano|organ\b", 1.5), (r"mailbox|letterbox|postbox", 1.1),
    (r"bin\b|trash|waste", 1.0), (r"gun\b|pistol|rifle", 0.6),
    (r"drone|quadcopter", 0.5), (r"radio|console|printer|scanner", 0.45),
    (r"microscope|telescope", 0.4), (r"casket|crate", 0.4),
    (r"clock", 0.3), (r"book\b|binder", 0.3),
    (r"pliers|scissors|shears|clamp|wrench|cutter", 0.25),
    (r"phone|remote|camera|flashlight|torch", 0.2),
    (r"padlock|lock\b|latch|hinge|valve|faucet|tap\b", 0.15),
    (r"box\b", 0.4),
]


def run_root() -> Path:
    """`[sources.objaverse] work`, else `<cache root>/objaverse`."""
    return Path(_roots.get("objaverse", "work", _roots.cache_root() / "objaverse"))


def work(uid: str, root: Path | None = None) -> Path:
    return Path(root or run_root()) / "work" / uid


def _scale_for(parts: dict, up_raw, height_m) -> float | None:
    """Metres per raw unit, measured along the corrected up axis.

    Scaling by `height / extent[+Y]` on every object would take an asset modelled lying
    down's depth for its height. The up answer chooses the axis here, before any mesh is
    written.
    """
    if not height_m or height_m <= 0:
        return None
    lo, hi = [], []
    for p in parts.get("parts") or []:
        lo.append(p["bbox_min"])
        hi.append(p["bbox_max"])
    if not lo:
        return None
    ext = np.max(np.array(hi), 0) - np.min(np.array(lo), 0)
    from simsure.refine.rigid_package import ladder as ovj
    u = np.abs(ovj.parse_up_axis(up_raw or "+Y"))
    along = float(ext @ (u / (np.linalg.norm(u) or 1.0)))
    return float(height_m) / along if along > 1e-9 else None


def scale_and_source(uid: str, parts: dict, up_raw, height_m, category,
                     height_src: str = "screen.height_m", *, root: Path | None = None) -> tuple:
    """(metres per raw unit, where the height came from). Never a silent 1.0.

    A fallback to scale 1.0 would simulate raw units as metres: a centimetre model would
    be 100x too big and 10^6x too heavy. The given height (`screen.json` or the object
    prior) is used first, else the category size prior. Failing both, the object is not
    converted and says why.
    """
    from simsure.refine.rigid_package.build import meta_of
    s = _scale_for(parts, up_raw, height_m)
    if s:
        return s, height_src
    try:
        name = " ".join(filter(None, [category, meta_of(uid, root or run_root())["title"]])).lower()
        # the keys are regex alternations ("table lamp|desk lamp|lamp|..."), ordered
        # specific-first, so the first match is the most specific category
        for key, h in SIZE_PRIOR:
            if re.search(rf"\b(?:{key})\b", name):
                s = _scale_for(parts, up_raw, h)
                if s:
                    return s, f"category prior {key!r} = {h} m"
    except Exception:                                                 # noqa: BLE001
        pass
    return None, "no height from the screen and no category prior"


def emit_rigid(uid: str, root: Path | None = None, glb_path: Path | None = None) -> dict:
    """The rigid package only. Height: `screen.json`'s, else the object prior's.
    Writes `work/<uid>/emit_rigid.json` and `work/<uid>/pkg_rigid/`."""
    from simsure.priors import reader as _op
    from simsure.core.fileio import atomic_json
    from simsure.refine.rigid_package.build import read
    from simsure.sources.objaverse.glbs import glb_cache
    root = Path(root or run_root())
    wd = work(uid, root)
    rt, scr = read(wd / "route.json", {}), read(wd / "screen.json", {}) or {}
    parts = read(wd / "parts.json", {})
    h, hsrc = scr.get("height_m"), "screen.height_m"
    if not h and (wd / "object_prior.json").exists():
        h, hsrc = _op.height_m_of(_op.load(wd)), "object_prior.height_m"
    # the size-prior fallback matches category + title; without a screen the category is
    # the intake's noun, else only the title would be searched
    row = (read(root / "intake" / "routes.json", {}) or {}).get("routed", {}).get(uid, {})
    cat = scr.get("category") or row.get("rigid_category") or row.get("object")
    scale, src = scale_and_source(uid, parts, rt.get("up_raw"), h, cat, height_src=hsrc,
                                  root=root)
    res: dict = {"uid": uid, "rigid": True, "scale": scale, "scale_source": src,
                 "up_raw": rt.get("up_raw")}
    if not scale:
        res.update(ok=False, why=f"no scale: {src}")
    elif not parts.get("parts"):
        res.update(ok=False, why="no parts (part_graph failed)")
    else:
        P.emit_package(uid, wd / "pkg_rigid", moving=[],
                       parent_parts=[p["id"] for p in parts["parts"]], joint=None,
                       scale=scale, work_root=root,
                       glb_path=glb_path or glb_cache() / f"{uid}.glb")
        res["ok"] = (wd / "pkg_rigid" / "model.urdf").exists()
    atomic_json(wd / "emit_rigid.json", res)
    return res


#: what a staged rigid object carries (everything else in a work dir is authoring-loop
#: state)
STAGE_FILES = ("route.json", "screen.json", "parts.json", "part_faces.npz",
               "object_prior.json", "object_grounding.json", "object_travel.json",
               "emit_rigid.json")


def is_staged(uid: str, root: Path | None = None) -> bool:
    return (work(uid, root) / "pkg_rigid" / "model.urdf").is_file()


def stage(uid: str, dst: Path, root: Path | None = None) -> Path:
    """Copy one rigid object (its package, route, prior, intake row) into ``dst`` in the
    run-root layout, emitting the package first when it is missing. Returns ``dst``
    (`refine objaverse_rigid --stage-dir dst`)."""
    root = Path(root or run_root())
    if not is_staged(uid, root):
        r = emit_rigid(uid, root)
        if not r.get("ok"):
            raise RuntimeError(f"objaverse_rigid {uid}: {r.get('why')}")
    src, out = work(uid, root), work(uid, dst)
    out.mkdir(parents=True, exist_ok=True)
    for f in STAGE_FILES:
        if (src / f).is_file():
            shutil.copy2(src / f, out / f)
    shutil.copytree(src / "pkg_rigid", out / "pkg_rigid", dirs_exist_ok=True)
    routes = json.loads((root / "intake" / "routes.json").read_text()) \
        if (root / "intake" / "routes.json").is_file() else {}
    mini_p = Path(dst) / "intake" / "routes.json"
    mini = json.loads(mini_p.read_text()) if mini_p.is_file() else \
        {k: v for k, v in routes.items() if k != "routed"}
    mini.setdefault("routed", {})[uid] = (routes.get("routed") or {}).get(uid, {})
    mini_p.parent.mkdir(parents=True, exist_ok=True)
    mini_p.write_text(json.dumps(mini, indent=1))
    return Path(dst)


def stage_out(uid: str, out: Path | None, copy: bool) -> Path:
    """`simsure stage objaverse_rigid`: `<out>/work/<uid>/` + `<out>/intake/routes.json`;
    without ``copy`` or ``out``, the run root's own `work/<uid>/` (emitted when missing)."""
    if not copy or out is None:
        if not is_staged(uid):
            r = emit_rigid(uid)
            if not r.get("ok"):
                raise RuntimeError(f"objaverse_rigid {uid}: {r.get('why')}")
        return work(uid)
    return work(uid, stage(uid, out))


def fetch(ids: list[str], workers: int = 8) -> dict:
    """Download the GLBs of ``ids`` from the original dataset (`glbs.fetch`)."""
    from simsure.sources.objaverse import glbs
    return glbs.fetch(list(ids), workers=workers)
