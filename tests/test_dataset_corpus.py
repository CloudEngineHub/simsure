"""`simsure export` / `index` / `neardup`: the arm pick, priors/, the index merge, run
layouts, the interaction-profile writer and the open-pose render helper."""
from __future__ import annotations

import json

import pytest

from simsure import cli
from simsure.dataset import corpus as V


# --- corpus._arm_records ---------------------------------------------------------------

def _st(**arms):
    return {"arms": {a: {"outcome": "loaded", "ok": ok} for a, ok in arms.items()}}


def _patch(monkeypatch):
    import simsure.core.verdict as S
    monkeypatch.setattr(S, "verdict", lambda sa, da: {"accepted": bool(sa and sa.get("ok"))})


def test_fallback_only_when_main_fails_and_it_passes(monkeypatch):
    _patch(monkeypatch)
    monkeypatch.setattr(V, "FALLBACK_ARM", ["prim_release"])
    assert V._arm_records(_st(release_v6=False, prim_release=True), {}, False)[0] == "prim_release"
    assert V._arm_records(_st(release_v6=True, prim_release=True), {}, False)[0] == "release_v6"
    assert V._arm_records(_st(release_v6=False, prim_release=False), {}, False)[0] == "release_v6"
    assert V._arm_records(_st(release_v6=False), {}, False)[0] == "release_v6"
    monkeypatch.setattr(V, "FALLBACK_ARM", [])                    # --no-fallback
    assert V._arm_records(_st(release_v6=False, prim_release=True), {}, False)[0] == "release_v6"


# --- interaction_profile ----------------------------------------------------------------

def test_strip_drops_grasp_guesses_and_adds_notes(tmp_path):
    from simsure.dataset import interaction_profile as AP
    d = tmp_path / "obj"
    d.mkdir()
    doc = {"schema": "sftask AssetProfile",
           "profile": {"graspable_width_m": 0.1, "handle_graspable_default": True,
                       "pull_point": "handle", "pull_free_force_N": 3.0, "handle_width_m": 0.02}}
    (d / "interaction_profile.json").write_text(json.dumps(doc))
    assert AP.strip([str(d)], go=False)["stripped"] == 1
    assert json.loads((d / "interaction_profile.json").read_text()) == doc      # dry run writes nothing
    assert AP.strip([str(d)], go=True)["stripped"] == 1
    new = json.loads((d / "interaction_profile.json").read_text())
    assert not set(AP.DROPPED) & set(new["profile"])
    assert new["profile"]["pull_point"] == "handle" and new["profile"]["handle_width_m"] == 0.02
    assert new["notes"] == AP.NOTES
    assert AP.strip([str(d)], go=True)["unchanged"] == 1                         # idempotent
    assert AP.strip([str(tmp_path / "none")], go=True)["missing"] == 1


# --- render_views.open_qpos -------------------------------------------------------------

XML = """<mujoco><compiler angle="radian"/><worldbody>
<body name="base"><freejoint/><geom type="box" size=".1 .1 .1"/>
 <body name="door" pos=".1 0 0"><joint name="h" type="hinge" axis="0 0 1" range="-0.2 1.5"/>
  <geom type="box" size=".01 .1 .1"/></body>
 <body name="drawer"><joint name="s" type="slide" axis="1 0 0" range="0 0.3"/>
  <geom type="box" size=".05 .05 .02"/></body>
 <body name="knob"><joint name="u" type="hinge" axis="0 0 1" limited="false"/>
  <geom type="sphere" size=".01"/></body>
</body></worldbody></mujoco>"""


def test_open_qpos_far_limits():
    import mujoco
    from simsure.dataset.render_views import open_qpos
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    q = open_qpos(m, list(d.qpos))
    adr = {m.joint(i).name: int(m.jnt_qposadr[i]) for i in range(m.njnt)}
    assert q[adr["h"]] == 1.5 and abs(q[adr["s"]] - 0.3) < 1e-9 and q[adr["u"]] == 0.0
    assert q[:7] == list(d.qpos[:7])                       # free joint untouched


def test_views_meta_names_the_dir_the_export_renders_from():
    """`rendered_from` in views_meta.json is the export's own model dir."""
    import inspect
    from simsure.dataset import render_views, v1
    assert render_views.STATES["images"][0] == "sim/fixed_main"
    assert 'render_object(tmp / "sim" / "fixed_main"' in inspect.getsource(v1)


# --- priors/ ---------------------------------------------------------------------------

def _prior_dir(d):
    d.mkdir(parents=True)
    for n, body in (("object_prior.json", b'{"a": 1}'), ("object_grounding.json", b'{"g": 2}'),
                    ("object_travel.json", b'{"t": 3}'), ("views.png", b"\x89PNG..")):
        (d / n).write_bytes(body)
    (d / "object_prior_prompt.txt").write_text("not shipped")
    return d


def test_priors_copies_the_prior_files_and_one_assets_flags_verbatim(tmp_path):
    from simsure.dataset import priors as PR
    src = _prior_dir(tmp_path / "p")
    flags = tmp_path / "flags.json"
    flags.write_bytes(b'{"j_1": {"accept": true}}\n')
    pri = PR.Priors(prior_dir=src, joint_flags=flags)
    assert pri.one_asset and pri.any
    r = pri.write(tmp_path / "obj", "uniphys", "UP_1")
    assert r == {"files": list(PR.FILES), "joint_flags": True}
    out = tmp_path / "obj" / "priors"
    assert sorted(p.name for p in out.iterdir()) == sorted([*PR.FILES, PR.JOINT_FLAGS])
    for n in PR.FILES:
        assert (out / n).read_bytes() == (src / n).read_bytes()
    assert (out / PR.JOINT_FLAGS).read_bytes() == flags.read_bytes()


def test_priors_per_asset_root_and_a_jsonl_flags_index(tmp_path):
    """`--prior-root <root>/<oid>/`; a `.jsonl` index (priors manifest rows) writes
    `json.dumps(flags, indent=1)`; `null` flags = no file."""
    from simsure.dataset import priors as PR
    _prior_dir(tmp_path / "root" / "a")
    idx = tmp_path / "flags.jsonl"
    idx.write_text("\n".join(json.dumps(r) for r in [
        {"id": "physxverse/a", "joint_flags": {"j": {"accept": False, "reasons": ["x"]}}},
        {"id": "physxverse/b", "joint_flags": None}]) + "\n")
    pri = PR.Priors(prior_root=tmp_path / "root", joint_flags=idx)
    assert not pri.one_asset
    assert pri.write(tmp_path / "A", "physxverse", "a")["joint_flags"] is True
    assert (tmp_path / "A" / "priors" / "joint_flags.json").read_text() == json.dumps(
        {"j": {"accept": False, "reasons": ["x"]}}, indent=1)
    r = pri.write(tmp_path / "B", "physxverse", "b")              # no prior dir, null flags
    assert r == {"files": [], "joint_flags": False}
    assert not (tmp_path / "B" / "priors").exists()
    with pytest.raises(ValueError):
        PR.Priors(prior_dir=tmp_path, prior_root=tmp_path)


def test_prior_root_exports_each_assets_own_joint_flags(tmp_path):
    """`--prior-root <root>/<id>/` holds `joint_flags.json` beside the prior files (the
    layout `simsure run --prior-root` reads); the export copies it verbatim. A flags
    index wins for the ids it names; Objaverse rigid takes no joint flags."""
    from simsure.dataset import priors as PR
    root = tmp_path / "root"
    _prior_dir(root / "a")
    (root / "a" / PR.JOINT_FLAGS).write_bytes(b'{"j_1": {"accept": false}}\n')
    (root / "b").mkdir()
    (root / "b" / PR.JOINT_FLAGS).write_bytes(b'{"j_2": {"accept": true}}\n')
    pri = PR.Priors(prior_root=root)
    r = pri.write(tmp_path / "A", "uniphys", "a")
    assert r == {"files": list(PR.FILES), "joint_flags": True}
    assert (tmp_path / "A" / "priors" / PR.JOINT_FLAGS).read_bytes() == \
        (root / "a" / PR.JOINT_FLAGS).read_bytes()
    assert pri.write(tmp_path / "C", "uniphys", "c") == {"files": [], "joint_flags": False}
    assert pri.write(tmp_path / "R", "objaverse_rigid", "b")["joint_flags"] is False
    idx = tmp_path / "flags.jsonl"
    idx.write_text(json.dumps({"id": "uniphys/a", "joint_flags": {"j": {"accept": True}}}) + "\n")
    both = PR.Priors(prior_root=root, joint_flags=idx)
    both.write(tmp_path / "A2", "uniphys", "a")
    assert json.loads((tmp_path / "A2" / "priors" / PR.JOINT_FLAGS).read_text()) == \
        {"j": {"accept": True}}
    both.write(tmp_path / "B2", "uniphys", "b")
    assert (tmp_path / "B2" / "priors" / PR.JOINT_FLAGS).read_bytes() == \
        (root / "b" / PR.JOINT_FLAGS).read_bytes()


def test_export_refuses_one_assets_priors_for_a_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "items", lambda a: (["a", "b"], None))
    args = cli.build_parser().parse_args(["export", "run", "--source", "uniphys", "--out",
                                          str(tmp_path), "--prior-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="ONE asset"):
        V.export(args)


# --- index merge ------------------------------------------------------------------------

def _rows():
    return [
        {"object_id": "a", "id": "uniphys/a", "source": "uniphys", "split": "rigid",
         "tier": "verified", "ship_tier": "verified_rigid", "accepted": True, "n_parts": 2,
         "n_joints_built": 0, "path": "objects/uniphys/a", "code_sha": "aaa", "problems": []},
        {"object_id": "b", "id": "uniphys/b", "source": "uniphys", "split": "articulated",
         "tier": "partial", "accepted": False, "failure": "unstable", "n_joints_built": 2,
         "n_joints_verified": 1, "path": "objects/uniphys/b", "code_sha": "bbb",
         "problems": ["mass 1 != MJCF 2"]},
    ]


def test_index_merges_shards_later_row_wins_and_names_missing_ids(tmp_path):
    from simsure.dataset import index as I
    sh = tmp_path / "exp" / "shards"
    sh.mkdir(parents=True)
    r = _rows()
    (sh / "shard_0000.jsonl").write_text(
        json.dumps({"object_id": "b", "error": "boom"}) + "\n" + json.dumps(r[0]) + "\n")
    (sh / "shard_0001.jsonl").write_text(
        json.dumps({**r[0], "tier": "failed", "accepted": False}) + "\n"
        + json.dumps(r[1]) + "\n" + json.dumps({"object_id": "c", "error": "x"}) + "\n")
    ids = tmp_path / "ids.txt"
    ids.write_text("a\nb\nc\nd\n")
    s = I.merge(tmp_path / "exp", ids=ids)
    rows = [json.loads(l) for l in (tmp_path / "exp" / "index.jsonl").read_text().splitlines()]
    assert [x["object_id"] for x in rows] == ["a", "b"]
    assert rows[0]["tier"] == "failed"                        # shard_0001 is later: it wins
    assert s["source"] == "uniphys" and s["release"] == "exp" and s["objects"] == 2
    assert s["errors"] == 1 and s["errors_sample"][0]["object_id"] == "c"   # b's error dropped
    assert s["missing_ids"] == ["d"]                         # c has an error row, d none
    assert s["joints"] == {"built": 2, "declared_by_source": 0, "verified": 1}
    assert s["objects_with_check_problems"] == 1 and s["code_shas"] == {"aaa": 1, "bbb": 1}
    rel = json.loads((tmp_path / "exp" / "release.json").read_text())
    assert rel["tiers"] == {"failed": 1, "partial": 1} and rel["caveats"]
    readme = (tmp_path / "exp" / "README.md").read_text()
    assert readme.startswith("# uniphys") and "priors/" in readme


def test_index_cli_merges_each_export_and_combines(tmp_path, capsys):
    for e, rows in (("e1", _rows()[:1]), ("e2", _rows()[1:])):
        (tmp_path / e / "shards").mkdir(parents=True)
        (tmp_path / e / "shards" / "shard_0000.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "all.jsonl"
    assert cli.main(["index", str(tmp_path / "e1"), str(tmp_path / "e2"), "--out", str(out)]) == 0
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [(r["object_id"], r["export"]) for r in rows] == [
        ("a", str(tmp_path / "e1")), ("b", str(tmp_path / "e2"))]
    assert (tmp_path / "e1" / "index.jsonl").is_file()


# --- run layouts (records_io) -----------------------------------------------------------

def test_load_run_reads_a_refine_dir_and_a_batch_run(tmp_path):
    from simsure.runner import records_io as R
    one = tmp_path / "one"
    one.mkdir()
    st = {"object_id": "o1", "arms": {"release_v6": {"outcome": "loaded"}}}
    (one / "static.json").write_text(json.dumps(st))
    (one / "dyn.json").write_text(json.dumps({"object_id": "o1", "arms": {}}))
    s, d, nested = R.load_run(one)
    assert s == {"o1": st} and list(d) == ["o1"] and nested is False

    g = tmp_path / "gru"
    g.mkdir()
    (g / "record.json").write_text(json.dumps({"key": "k1", "arms": {}}))
    s, d, nested = R.load_run(g, key_field="key")
    assert list(s) == ["k1"] and d == {} and nested is True

    run = tmp_path / "run"
    for tier, recs in (("static", [st]), ("dynamic", [{"object_id": "o1", "arms": {}}])):
        (run / tier).mkdir(parents=True)
        (run / tier / "shard_0000.json").write_text(json.dumps(recs))
    s, d, nested = R.load_run(run)
    assert list(s) == ["o1"] and list(d) == ["o1"] and nested is False


# --- CLI wiring ---------------------------------------------------------------------------

def test_export_needs_a_run_and_a_source(capsys, tmp_path):
    assert cli.main(["export", "--out", str(tmp_path)]) == 1
    assert cli.main(["export", "run", "--out", str(tmp_path), "--source", "uniphys",
                     "--prior-dir", "a", "--prior-root", "b"]) == 1


def test_export_out_defaults_to_the_configured_export_root(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setenv("SIMSURE_PATHS_EXPORT", str(tmp_path / "exp"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run").mkdir()
    from simsure.dataset import index
    monkeypatch.setattr(V, "export", lambda a: seen.setdefault("out", a.out) and 3)
    monkeypatch.setattr(index, "merge", lambda out, source: {
        "objects": 1, "verified_counted": 0, "objects_with_check_problems": 0, "errors": 1})
    assert cli.main(["export", "run", "--source", "uniphys"]) == 3
    assert seen["out"] == tmp_path / "exp" / "uniphys"
    monkeypatch.delenv("SIMSURE_PATHS_EXPORT")
    (tmp_path / "empty.toml").write_text("")
    monkeypatch.setenv("SIMSURE_CONFIG", str(tmp_path / "empty.toml"))
    assert cli.main(["export", "run", "--source", "uniphys"]) == 1


def test_export_check_reports_an_empty_export(tmp_path, capsys):
    (tmp_path / "objects").mkdir()
    assert cli.main(["export", "--check", "--out", str(tmp_path)]) == 0
    assert "0 objects with problems" in capsys.readouterr().out


def test_neardup_passes_the_mode_and_its_options_through(monkeypatch):
    from simsure.dataset import neardup
    seen = []
    monkeypatch.setattr(neardup, "main", lambda argv: seen.append(argv) or 0)
    assert cli.main(["neardup", "corpus-pairs", "--clouds", "c", "--out", "x",
                     "--shard", "1", "--of", "2"]) == 0
    assert seen == [["corpus-pairs", "--clouds", "c", "--out", "x", "--shard", "1", "--of", "2"]]
