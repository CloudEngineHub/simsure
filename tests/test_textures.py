"""Textures: the staged layout ships a baked atlas per part; the MJCF has to bind it or
renders go grey. The mesh loader skips decoding the atlas (~1 GB per part) yet keeps its
UVs and copies the atlas file for the render path."""
from __future__ import annotations

import hashlib

import pytest
import trimesh

from simsure.refine.convert import build
from simsure.refine.convert.build import BuildLog

from payload import ANY, SRC


# --- the loader on a synthetic part ---------------------------------------------------
def _part(src, part=0):
    d = src / "partobj" / str(part)
    d.mkdir(parents=True)
    (d / f"{part}.obj").write_text(
        "mtllib p.mtl\nusemtl m\n"
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\n"
        "f 1/1 2/2 3/3\n")
    (d / "p.mtl").write_text("newmtl m\nmap_Kd atlas.png\n")
    return d


def _stub(src):
    c = object.__new__(build.Converter)
    c.log = BuildLog()
    c.src, c._cache, c._textures, c.assets, c.notes = src, {}, {}, [], []
    return c


def test_the_mesh_loader_skips_materials(tmp_path, monkeypatch):
    _part(tmp_path)
    seen = {}
    real = trimesh.load
    monkeypatch.setattr(trimesh, "load", lambda f, **k: seen.update(k) or real(f, **k))
    assert _stub(tmp_path).mesh(0) is not None
    assert seen == {"force": "mesh", "process": False, "skip_materials": True}


def test_skip_materials_preserves_uvs(tmp_path):
    """`texture_for` reads `visual.uv`; without it every asset renders flat grey."""
    _part(tmp_path)          # no atlas.png on disk: skip_materials must not look for it
    m = _stub(tmp_path).mesh(0)
    uv = getattr(getattr(m, "visual", None), "uv", None)
    assert uv is not None, "skip_materials must not cost the UVs"
    assert len(uv) == len(m.vertices) == 3, "texture_for compares these two lengths"


def test_texture_for_copies_the_atlas_file(tmp_path):
    """The atlas reaches MuJoCo as a file; trimesh's decoded image is never read."""
    d = _part(tmp_path)
    (d / "atlas.png").write_bytes(b"not-a-real-png")
    out = tmp_path / "meshes"
    out.mkdir()
    name = _stub(tmp_path).texture_for(0, out)
    assert name and name.startswith("mat_")
    (png,) = out.glob("tex_*.png")
    assert png.read_bytes() == b"not-a-real-png"


# --- the converter on real assets ------------------------------------------------------
def _assets_with(n_atlases: int) -> list[str]:
    """Object ids whose parts carry exactly ``n_atlases`` distinct atlas images."""
    out = []
    for d in sorted(SRC.iterdir()):
        if not d.is_dir():
            continue
        digs = {hashlib.md5(p.read_bytes()).hexdigest()
                for p in d.glob("partobj/*/atlas.png")}
        if len(digs) == n_atlases:
            out.append(d.name)
    return out


def test_source_ships_an_atlas_and_uvs_for_every_part():
    """The premise. If this fails, the rest of the file is testing the wrong thing."""
    d = SRC / ANY
    parts = sorted(d.glob("partobj/*"))
    assert parts, f"no parts under {d}"
    for p in parts:
        assert (p / "atlas.png").exists(), f"{p} has no atlas"
        obj = next(p.glob("*.obj"))
        m = trimesh.load(obj, force="mesh", process=False)
        uv = getattr(m.visual, "uv", None)
        assert uv is not None and len(uv) == len(m.vertices), f"{obj} has no 1:1 UVs"


def test_converted_model_binds_the_atlas_and_compiles(tmp_path):
    import mujoco
    oid = _assets_with(1)[0]
    conv = build.converter_for(oid, "S0", tmp_path, SRC)
    conv.run()
    xml = (conv.out / "model.xml").read_text()
    md = conv.out / "meshes"
    assert "<texture " in xml and "<material " in xml and 'material="mat_' in xml
    assert 'texturedir="meshes"' in xml, "textures resolve via texturedir, not meshdir"
    assert list(md.glob("tex_*.png")), "no texture file written into meshes/"
    m = mujoco.MjModel.from_xml_path(str(conv.out / "model.xml"))
    assert m.ntex >= 1 and m.nmat >= 1 and (m.geom_matid >= 0).sum() >= 1
    # every part names its material `material_0`: trimesh sidecars would be dead weight
    assert not list(md.glob("material*.png")) and not list(md.glob("*.mtl"))
    # `include_texture=False` would drop the `vt` lines too
    assert any("\nvt " in o.read_text() for o in md.glob("*.obj"))


def test_two_atlases_make_two_textures(tmp_path):
    """Keying per object would give some of these parts the other part's image."""
    ids = _assets_with(2)
    assert ids, "no fixture asset ships two distinct atlases"
    conv = build.converter_for(ids[0], "S0", tmp_path, SRC)
    conv.run()
    assert (conv.out / "model.xml").read_text().count("<texture ") == 2
    assert len(list((conv.out / "meshes").glob("tex_*.png"))) == 2
