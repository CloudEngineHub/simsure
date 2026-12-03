"""The Objaverse source (`sources.objaverse`): authored package -> PhysXVerse staged layout,
the art-wave stager over the joint export, and the GLB fetcher."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest
import trimesh

from simsure.sources import base as sources
from simsure.sources.objaverse import art as F
from simsure.sources.objaverse import glbs
from simsure.sources.objaverse import package as AS


def _pkg(tmp_path):
    """base box; `door` hinged on base (x axis at z=0.5); `knob` hinged on the door."""
    p = tmp_path / "pkg"
    (p / "meshes").mkdir(parents=True)
    trimesh.creation.box((1.0, 0.5, 1.0)).export(p / "meshes" / "base.glb")
    trimesh.creation.box((0.8, 0.05, 0.8)).export(p / "meshes" / "door.glb")
    trimesh.creation.box((0.05, 0.05, 0.05)).export(p / "meshes" / "knob.glb")
    (p / "model.urdf").write_text("""<?xml version="1.0"?>
<robot name="t">
  <link name="base"><visual><origin xyz="0 0 0"/><geometry><mesh filename="./meshes/base.glb"/></geometry></visual></link>
  <link name="door"><visual><origin xyz="0 0 0"/><geometry><mesh filename="./meshes/door.glb"/></geometry></visual></link>
  <link name="knob"><visual><origin xyz="0 0 0"/><geometry><mesh filename="./meshes/knob.glb"/></geometry></visual></link>
  <joint name="joint_base_leaf" type="revolute"><parent link="base"/><child link="door"/>
    <origin xyz="0 -0.3 0.5" rpy="0 0 0"/><axis xyz="1 0 0"/><limit lower="-0.2" upper="1.5"/></joint>
  <joint name="joint_base_leaf_2" type="prismatic"><parent link="door"/><child link="knob"/>
    <origin xyz="0.1 -0.05 0" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="0" upper="0.02"/></joint>
</robot>""")
    return p


# ------------------------------------------------------------------ authored stage
def test_plan_groups_and_nesting():
    links = {"base": [], "door": [], "knob": [], "pin": []}
    joints = [{"name": "a", "type": "revolute", "parent": "base", "child": "door"},
              {"name": "f", "type": "fixed", "parent": "door", "child": "pin"},
              {"name": "b", "type": "prismatic", "parent": "door", "child": "knob"}]
    group_of, movable = AS.plan(links, joints, "base")
    assert group_of == {"base": 0, "door": 1, "pin": 1, "knob": 2}
    assert [(m["name"], m["group"], m["parent_group"]) for m in movable] == [("a", 1, 0), ("b", 2, 1)]


def test_stage_writes_physxverse_layout(tmp_path):
    d = AS.stage(_pkg(tmp_path), tmp_path / "src", "u1", up_raw="+Y")
    fj = json.loads((d / "u1.json").read_text())
    gi = fj["group_info"]
    assert gi["0"] == [0]
    door, knob = gi["1"], gi["2"]
    assert door[1] == "0" and door[3] == "C" and knob[1] == "1" and knob[3] == "B"
    # Z-up package -> Y-up: the door hinge (x axis, z=0.5, y=-0.3) is at (0, 0.5, 0.3)
    assert np.allclose(door[2][:3], [1, 0, 0]) and np.allclose(door[2][3:6], [0, 0.5, 0.3])
    assert np.allclose(door[2][6:], [-0.2 / np.pi, 1.5 / np.pi])        # revolute: units of PI
    # nested: knob pivot = door frame + (0.1, -0.05, 0) in Z-up -> global Y-up
    assert np.allclose(knob[2][3:6], [0.1, 0.5, 0.35]) and np.allclose(knob[2][6:], [0, 0.02])
    assert np.allclose(knob[2][:3], [0, 0, -1])                          # +Y (Z-up) -> -Z (Y-up)
    # metric: dimension is the extents in cm, the +Y (up) extent last
    w, dd, h = (float(x) for x in fj["dimension"].split("*"))
    assert abs(h - 140.0) < 1.0                 # base -0.5..0.5 (z), the door reaches 0.9
    urdf = (d / "u1.urdf").read_text()
    # the knob's movable joint hangs off the DOOR group's mesh link, not the carcass
    m = re.search(r'type="prismatic">\s*<parent link="(l_\d+)"', urdf)
    assert m and m.group(1) == "l_1"
    for lab in (0, 1, 2):
        assert (d / "partobj" / str(lab) / f"{lab}.obj").exists()
    assert [j["authored"] for j in fj["authored"]["joints"]] == ["joint_base_leaf", "joint_base_leaf_2"]


def test_stage_parses_as_physxverse_urdf(tmp_path):
    """The staged URDF is the layout the converter reads: every movable joint found."""
    from simsure.refine.convert import urdf as U
    d = AS.stage(_pkg(tmp_path), tmp_path / "src", "u1")
    _, joints = U.parse_urdf(d / "u1.urdf")
    assert sorted(j.type for j in joints if j.type != "fixed") == ["prismatic", "revolute"]


def test_flat_coloured_part_gets_a_solid_atlas(tmp_path):
    from PIL import Image
    p = _pkg(tmp_path)
    red = trimesh.creation.box((1.0, 0.5, 1.0))
    red.visual = trimesh.visual.ColorVisuals(red, face_colors=[200, 20, 20, 255])
    red.export(p / "meshes" / "base.glb")
    d = AS.stage(p, tmp_path / "src", "u1")
    im = Image.open(d / "partobj" / "0" / "atlas.png").convert("RGBA")
    r, g, b, _ = im.getpixel((1, 1))
    assert r > 150 and g < 60 and b < 60
    assert "vt 0.5 0.5" in (d / "partobj" / "0" / "0.obj").read_text()


def test_zero_travel_joint_is_welded(tmp_path):
    p = _pkg(tmp_path)
    u = (p / "model.urdf").read_text().replace('lower="0" upper="0.02"', 'lower="0" upper="0"')
    (p / "model.urdf").write_text(u)
    fj = json.loads((AS.stage(p, tmp_path / "src", "u1") / "u1.json").read_text())
    assert sorted(fj["group_info"]) == ["0", "1"]
    assert fj["authored"]["zero_travel"] == ["joint_base_leaf_2"]


def test_reversed_limits_are_swapped(tmp_path):
    p = _pkg(tmp_path)
    u = (p / "model.urdf").read_text().replace('lower="-0.2" upper="1.5"', 'lower="0" upper="-1.9"')
    (p / "model.urdf").write_text(u)
    fj = json.loads((AS.stage(p, tmp_path / "src", "u1") / "u1.json").read_text())
    assert np.allclose(fj["group_info"]["1"][2][6:], [-1.9 / np.pi, 0.0])
    assert fj["authored"]["limits_swapped"] == ["joint_base_leaf"]


def test_vetoed_joint_is_welded(tmp_path):
    d = AS.stage(_pkg(tmp_path), tmp_path / "src", "u1", weld={"joint_base_leaf_2"})
    fj = json.loads((d / "u1.json").read_text())
    assert sorted(fj["group_info"]) == ["0", "1"]                 # the knob rides the door
    assert fj["group_info"]["1"][0] == [1, 2] and fj["authored"]["welded"] == ["joint_base_leaf_2"]


# ---------------------------------------------------------------- art-wave stager
REC = {"uid": "acc", "chunk": "c01", "source": "qwen", "author": "qwen3.8-27b",
       "category": "cabinet", "object": "Cabinet", "prior": {"size": {"height_m": 1.0}},
       "glb_bytes": 3, "first_review": {"accept": True, "confidence": 5, "by": "opus"},
       "joints": [
           {"build": "b1", "moving": ["P2"], "parent": "rest", "joint": {"type": "revolute"},
            "scale": 0.1, "verify_joint": {"verdict": "ok"},
            "sol": {"verdict": "keep", "confidence": 5, "model": "gpt-6.1-sol", "problems": []}},
           {"build": "b3", "moving": ["P3"], "parent": "P2", "joint": {"type": "prismatic"},
            "scale": 0.1, "sol": {"verdict": "keep", "confidence": 4, "model": "gpt-6.1-sol"}}],
       "n_joints": 2}


def _export(tmp_path, monkeypatch):
    e = tmp_path / "export"
    (e / "objects/acc").mkdir(parents=True)
    (e / "objects/acc/record.json").write_text(json.dumps(REC))
    (e / "manifest.jsonl").write_text(json.dumps({k: v for k, v in REC.items()}) + "\n")
    monkeypatch.setenv("SIMSURE_SOURCES_OBJAVERSE_ROOT", str(e))
    monkeypatch.setenv("SIMSURE_SOURCES_OBJAVERSE_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("SIMSURE_SOURCES_OBJAVERSE_CACHE", str(tmp_path / "staged"))
    (tmp_path / "work").mkdir()
    F.index.cache_clear()
    return e


def test_registered():
    assert sources.spec("objaverse_art").prefix == "ova"
    assert sources.spec("objaverse_art").stager() is F


def test_index_and_reviews_in_emit_order(tmp_path, monkeypatch):
    _export(tmp_path, monkeypatch)
    assert F.all_ids() == ["acc"]
    rv = F.joint_reviews(REC)
    assert list(rv) == ["joint_base_leaf", "joint_base_leaf_2"]
    a, b = rv["joint_base_leaf"], rv["joint_base_leaf_2"]
    assert (a["author"], a["reviewer"], a["verdict"], a["confidence"]) == ("qwen", "gpt-6.1-sol", "keep", 5)
    assert a["first_review"]["by"] == "opus" and a["static_check"] == "ok"
    assert b["anchor"] == "P2" and b["confidence"] == 4


def test_stage_object_carries_reviews(tmp_path, monkeypatch):
    _export(tmp_path, monkeypatch)
    pkg = _pkg(tmp_path)                       # stands in for emit_package's output
    monkeypatch.setattr(F, "emit", lambda uid, rec, out: pkg)
    root = F.stage_object("acc", tmp_path / "fallback")
    assert F.is_staged("acc") and root == tmp_path / "staged"
    fj = json.loads((root / "acc" / "acc.json").read_text())
    got = {j["authored"]: (j["review"]["author"], j["review"]["confidence"])
           for j in fj["authored"]["joints"]}
    assert got == {"joint_base_leaf": ("qwen", 5), "joint_base_leaf_2": ("qwen", 4)}
    assert json.loads((root / "acc" / "export_record.json").read_text())["source"] == "qwen"
    meta, urdf = F.load_index()
    assert list(meta) == ["acc"] and "acc" in urdf


def test_nest_reparents_a_joint_anchored_on_a_moving_part(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    joint = ('  <joint name="{n}" type="revolute">\n    <parent link="base"/><child link="{l}"/>\n'
             '    <origin xyz="{x}" rpy="0 0 0"/>\n    <axis xyz="0 0 1"/>\n  </joint>\n')
    (pkg / "model.urdf").write_text(
        "<robot>" + joint.format(n="joint_base_leaf", l="leaf", x="1.000000 0.000000 0.000000")
        + joint.format(n="joint_base_leaf_2", l="leaf_2", x="1.500000 0.200000 0.000000")
        + "</robot>")
    rec = {"joints": [{"moving": ["P2"], "parent": "rest"}, {"moving": ["P3"], "parent": "P2"}]}
    assert F.nest(pkg, rec) == ["joint_base_leaf_2"]
    txt = (pkg / "model.urdf").read_text()
    assert '<parent link="leaf"/><child link="leaf_2"/>' in txt
    assert 'xyz="0.500000 0.200000 0.000000"' in txt          # relative to leaf's pivot
    assert '<parent link="base"/><child link="leaf"/>' in txt  # the parent stays on the base
    cyc = {"joints": [{"moving": ["P2"], "parent": "P3"}, {"moving": ["P3"], "parent": "P2"}]}
    assert F.nest(pkg, cyc) == []                              # anchor cycles stay flat


def test_emit_refuses_a_different_glb(tmp_path, monkeypatch):
    _export(tmp_path, monkeypatch)
    g = tmp_path / "acc.glb"
    g.write_bytes(b"12345")                    # 5 bytes, the record says 3
    monkeypatch.setattr(F, "glb", lambda uid: g)
    with pytest.raises(FileNotFoundError, match="not the authored file"):
        F.emit("acc", REC, tmp_path / "pkg")


def test_export_root_has_no_default():
    with pytest.raises(FileNotFoundError, match="sources.objaverse"):
        F.export_dir()


# ----------------------------------------------------------------------- GLB fetch
def test_an_existing_file_is_reported_not_overwritten(tmp_path):
    p = tmp_path / "u1.glb"
    p.write_bytes(glbs.GLTF_MAGIC + b"original")
    rec = glbs.fetch_one("u1", "glbs/000/u1.glb", cache=tmp_path)
    assert rec["status"] == "already_present"
    assert p.read_bytes() == glbs.GLTF_MAGIC + b"original", "the cache is shared; leave it"


class _Resp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _boom(*a, **k):
    raise glbs.urllib.error.URLError("no route to host")


@pytest.mark.parametrize("urlopen,status", [
    # a 404 page or an LFS pointer must not become an asset
    (lambda *a, **k: _Resp(b"<!DOCTYPE html><title>404</title>"), "not_a_glb"),
    (_boom, "http_error"),                     # a record, not an exception
    (lambda *a, **k: _Resp(glbs.GLTF_MAGIC + b"\x02\x00\x00\x00payload"), "fetched"),
], ids=["not_a_glb", "network_failure", "good_body"])
def test_only_a_glb_body_is_installed_and_atomically(urlopen, status, tmp_path,
                                                     monkeypatch):
    monkeypatch.setattr(glbs.urllib.request, "urlopen", urlopen)
    rec = glbs.fetch_one("u2", "glbs/000/u2.glb", cache=tmp_path)
    assert rec["status"] == status
    assert (tmp_path / "u2.glb").exists() is (status == "fetched")
    if status == "fetched":
        assert (tmp_path / "u2.glb").read_bytes().startswith(glbs.GLTF_MAGIC)
    assert not list(tmp_path.glob("*.part")), "no partial left behind"


def test_fetch_uses_the_origin_index_and_reports_unknown_uids(tmp_path, monkeypatch):
    """`fetch` resolves each uid through the dataset's own `object-paths.json.gz` and
    downloads from the dataset repo; a uid the index lacks is reported, not requested."""
    import gzip
    idx = tmp_path / "object-paths.json.gz"
    with gzip.open(idx, "wt") as fh:
        json.dump({"u5": "glbs/000-001/u5.glb"}, fh)
    monkeypatch.setattr(glbs, "object_paths", lambda: idx)
    urls = []

    def _open(req, **k):
        urls.append(req.full_url)
        return _Resp(glbs.GLTF_MAGIC + b"x")

    monkeypatch.setattr(glbs.urllib.request, "urlopen", _open)
    rep = glbs.fetch(["u5", "nope"], cache=tmp_path / "c")
    assert rep["by_status"] == {"not_in_index": 1, "fetched": 1}
    assert urls == [glbs.BASE + "glbs/000-001/u5.glb"]
    assert glbs.BASE.startswith("https://huggingface.co/datasets/allenai/objaverse/")
