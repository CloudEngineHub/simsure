"""simsure.cli: every subcommand parses; stubs exit 2; doctor runs; pins match constraints."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from simsure import cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _extras_installed(monkeypatch):
    """The handlers here run against stubs, so every extra counts as installed."""
    monkeypatch.setattr(cli, "EXTRA_MODULES", {k: ("json",) for k in cli.EXTRA_MODULES})


def test_a_missing_extra_exits_before_any_asset_runs(monkeypatch, tmp_path, capsys):
    """Without [refine] the asset must not be refined and recorded as `does_not_load`."""
    from simsure.runner import refine_one, static_run
    from simsure.sources import base
    ran = []
    monkeypatch.setattr(refine_one, "refine", lambda *a, **k: ran.append("refine"))
    monkeypatch.setattr(static_run, "main", lambda argv: ran.append("run"))
    monkeypatch.setattr(base, "stage", lambda *a, **k: ran.append("stage"))
    monkeypatch.setitem(cli.EXTRA_MODULES, "refine", ("simsure_no_such_module",))
    monkeypatch.setitem(cli.EXTRA_MODULES, "fetch", ("simsure_no_such_module",))
    assert cli.main(["refine", "uniphys", "a", "--arm", "release_v6", "--out", str(tmp_path)]) == 1
    assert "[refine]" in capsys.readouterr().err
    assert cli.main(["run", "uniphys", "--out", str(tmp_path)]) == 1
    assert cli.main(["stage", "physxverse", "a", "--out", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "[fetch]" in err and 'pip install -e ".[fetch]"' in err
    assert cli.main(["stage", "uniphys", "a", "--out", str(tmp_path)]) == 0   # needs no extra
    assert ran == ["stage"]


def test_every_subcommand_has_help(capsys):
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.dest == "command")
    names = set(sub.choices)
    assert names == {"fetch", "stage", "refine", "refine-urdf", "verify", "judge", "finalize", "run",
                     "export", "index", "neardup", "prior", "doctor", "usd", "render"}
    for name in names:
        with pytest.raises(SystemExit) as e:
            cli.main([name, "--help"])
        assert e.value.code == 0
        assert capsys.readouterr().out.strip()


@pytest.mark.parametrize("argv", [["refine", "physxverse", "1", "--arm", "S9", "--out", "x"],
                                  ["refine", "physxverse", "1", "--arm", "release_v6-frictionlos",
                                   "--out", "x"],
                                  ["refine-urdf", "a.urdf", "--arm", "S0", "--out", "x"],
                                  ["run", "uniphys", "--tier", "static", "--arms", "release"],
                                  ["fetch", "nosuchsource"],
                                  ["stage", "uniphys", "a"],
                                  ["run", "uniphys", "--shard", "3", "--of", "2"],
                                  ["run", "uniphys", "--shard", "2", "--of", "2"],
                                  ["run", "uniphys", "--shard", "-1"],
                                  ["run", "uniphys", "--of", "0"],
                                  ["run", "uniphys", "--workers", "0"],
                                  ["run", "uniphys", "--workers", "-2"],
                                  ["run", "uniphys", "--workers", "two"],
                                  ["export", "r", "--source", "uniphys", "--shard", "4",
                                   "--of", "4"],
                                  ["export", "r", "--source", "uniphys", "--limit", "-1"]])
def test_bad_args_exit_2_from_argparse(argv):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2


def test_shard_out_of_range_names_the_valid_range(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "uniphys", "--shard", "3", "--of", "2"])
    assert "--shard 3 is out of range for --of 2 (0 to 1)" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["run", "uniphys", "--workers", "0"])
    assert "--workers: must be 1 or more, got 0" in capsys.readouterr().err


def test_stage_dir_help_names_the_stage_root(capsys):
    for cmd in (["refine", "--help"], ["finalize", "--help"]):
        with pytest.raises(SystemExit):
            cli.main(cmd)
        assert "stage root that `simsure stage --out` wrote" in \
            " ".join(capsys.readouterr().out.split())


def test_verify_newton_without_its_packages_names_them(monkeypatch, tmp_path, capsys):
    """No traceback: one line naming the missing module and how to install it."""
    (tmp_path / "m.usdc").write_text("")
    (tmp_path / "asset").mkdir()
    real = cli.importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda m, *a: None if m in ("pxr", "newton", "warp") else real(m, *a))
    argv = ["verify", "--engine", "newton", "--usd", str(tmp_path / "m.usdc"),
            "--export-dir", str(tmp_path / "asset"), "--out", str(tmp_path / "o")]
    assert cli.main(argv) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "pxr, newton, warp not installed" in err and '".[usd]"' in err \
        and "docs/NEWTON.md" in err
    assert cli.main(argv + ["--static-only"]) == 1             # USD static tier: pxr only
    err = capsys.readouterr().err
    assert "pxr not installed" in err and "NEWTON.md" not in err
    assert not (tmp_path / "o").exists()


def test_verify_newton_without_convert_info_is_one_line(monkeypatch, tmp_path, capsys):
    """An asset dir with no convert_info.json (neither in it nor in sim/fixed_main/):
    one line, exit 1, before anything runs or is written."""
    real = cli.importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda n, *a: object() if n in cli.NEWTON_MODULES else real(n, *a))
    (tmp_path / "m.usdc").write_bytes(b"")
    (tmp_path / "asset").mkdir()
    argv = ["verify", "--engine", "newton", "--usd", str(tmp_path / "m.usdc"),
            "--export-dir", str(tmp_path / "asset"), "--out", str(tmp_path / "o")]
    for extra in ([], ["--static-only"]):
        assert cli.main(argv + extra) == 1
        err = capsys.readouterr().err
        assert err.count("\n") == 1 and "no convert_info.json in" in err, err
    assert not (tmp_path / "o").exists()


def test_usd_without_a_model_is_one_line(monkeypatch, tmp_path, capsys):
    real = cli.importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda n, *a: object()
                        if n in ("pxr", "mujoco_usd_converter", "newton", "warp")
                        else real(n, *a))
    assert cli.main(["usd", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "no model.xml in" in err and "--mjcf" in err


def test_run_static_or_dynamic_refuses_prior_root(monkeypatch, tmp_path, capsys):
    """The static / dynamic tiers take no per-asset prior dir: refused, not ignored."""
    from simsure.runner import dynamic_run, static_run
    ran = []
    monkeypatch.setattr(static_run, "main", lambda argv: ran.append(argv))
    monkeypatch.setattr(dynamic_run, "main", lambda argv: ran.append(argv))
    (tmp_path / "i.txt").write_text("UP_1\n")
    for tier in ("static", "dynamic"):
        assert cli.main(["run", "uniphys", "--ids", str(tmp_path / "i.txt"), "--tier", tier,
                         "--out", str(tmp_path), "--prior-root", str(tmp_path)]) == 1
        assert "--prior-root applies to --tier release only" in capsys.readouterr().err
    assert ran == []


def test_finalize_an_already_finalized_model_has_nothing_to_do(monkeypatch, tmp_path, capsys):
    """The final steps run once: a model that carries `v8_apply` is left alone before any
    re-test runs, with one line and exit 0, as when no step applies (nothing written)."""
    import json
    from simsure.runner import release_run
    md = tmp_path / "m"
    md.mkdir()
    (md / "model.xml").write_text("<mujoco/>")
    (md / "convert_info.json").write_text(json.dumps({"v8_apply": {"steps": ["hull_merge"]}}))
    monkeypatch.setattr(release_run, "_baseline",
                        lambda *a, **k: pytest.fail("re-tested a finalized model"))
    assert cli.main(["finalize", str(md), "--source", "uniphys", "--id", "UP_1",
                     "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "nothing to do: already finalized" in out and "hull_merge" in out
    assert not (tmp_path / "o").exists()


def test_verify_needs_model_or_newton_args(capsys):
    assert cli.main(["verify"]) == 1
    assert cli.main(["verify", "--engine", "newton", "--usd", "a.usd"]) == 1


def test_verify_a_urdf_points_to_refine_urdf(tmp_path, capsys):
    """A URDF (by suffix, or a `<robot>` root in a .xml) is refused in one line that
    names `refine-urdf`; nothing is written."""
    drawer = ROOT / "examples" / "drawer_urdf" / "drawer.urdf"
    as_xml = tmp_path / "robot.xml"
    as_xml.write_text(drawer.read_text())
    for path in (drawer, as_xml):
        assert cli.main(["verify", str(path), "--out", str(tmp_path / "o")]) == 1
        err = capsys.readouterr().err
        assert err.count("\n") == 1 and "simsure refine-urdf" in err and "MJCF" in err
    assert not (tmp_path / "o").exists()
    assert not cli._is_urdf(ROOT / "examples" / "cabinet_mjcf" / "cabinet.xml")


def test_wired_commands_reject_bad_combos(capsys, tmp_path):
    assert cli.main(["verify", "model.xml", "--static-only"]) == 1
    assert cli.main(["refine", "generic_urdf", "a", "--arm", "release_v6", "--out", "x"]) == 1
    assert cli.main(["refine", "uniphys", "a", "--arm", "release_v6", "--out", "x",
                     "--joint-flags", "f.json"]) == 1
    assert cli.main(["prior", "author", str(tmp_path), "--views", str(tmp_path)]) == 1


def test_refine_calls_refine_one(monkeypatch, tmp_path, capsys):
    from simsure.runner import refine_one
    seen = {}

    def fake(source, oid, arm, out, **kw):
        seen.update(source=source, oid=oid, arm=arm, out=out, **kw)
        return {"arms": {arm: {"verdict": {"accepted": True, "tier": "verified",
                                           "failure": None}}}}
    monkeypatch.setattr(refine_one, "refine", fake)
    assert cli.main(["refine", "uniphys", "UP_1", "--arm", "release_v6", "--out",
                     str(tmp_path), "--static-only"]) == 0
    assert seen["source"] == "uniphys" and seen["static_only"] and seen["arm"] == "release_v6"


def test_refine_release_calls_release_run(monkeypatch, tmp_path, capsys):
    from simsure.runner import release_run
    seen = {}

    def fake(source, oid, out, **kw):
        seen.update(source=source, oid=oid, out=out, **kw)
        return {"steps": ["release_v6", "friction_stamp", "v8"], "model_dir": "m",
                "verdict": {"accepted": False},
                "verdict_v8": {"accepted": True, "ship_tier": "verified_rigid"}}
    monkeypatch.setattr(release_run, "release", fake)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "f.json").write_text("{}")
    assert cli.main(["refine", "uniphys", "UP_1", "--out", str(tmp_path),
                     "--joint-flags", "f.json"]) == 0
    assert seen["source"] == "uniphys" and str(seen["joint_flags"]) == "f.json"
    assert "verified_rigid" in capsys.readouterr().out


def test_refine_prints_progress_on_stderr_unless_quiet(monkeypatch, tmp_path, capsys):
    from simsure.core import progress
    from simsure.runner import release_run

    def fake(source, oid, out, **kw):
        progress.step("release_v6: build the model")
        return {"steps": ["release_v6"], "model_dir": "m",
                "verdict": {"accepted": True, "ship_tier": "verified_rigid"}}
    monkeypatch.setattr(release_run, "release", fake)
    argv = ["refine", "uniphys", "UP_1", "--out", str(tmp_path)]
    assert cli.main(argv) == 0
    loud = capsys.readouterr()
    assert loud.err.startswith("[UP_1 0:00] release_v6: build the model")
    assert cli.main(argv + ["--quiet"]) == 0
    quiet = capsys.readouterr()
    assert quiet.err == "" and quiet.out == loud.out          # stdout unchanged
    progress.step("after the command")                # off again afterwards
    assert capsys.readouterr().err == ""
    for cmd in (["refine-urdf", "a.urdf", "--out", "o"],
                ["finalize", "m", "--source", "uniphys", "--id", "a", "--out", "o"]):
        assert cli.build_parser().parse_args(cmd + ["--quiet"]).quiet


def test_verify_newton_prints_progress_on_stderr_unless_quiet(monkeypatch, tmp_path, capsys):
    """`verify --engine newton` runs minutes on the CPU: one line per test group on
    stderr, labelled with the record id; none under --quiet; stdout unchanged."""
    from simsure.core import progress
    from simsure.verify.newton import verify as NV

    def fake(usd, export_dir, device="cpu"):
        progress.step("A3 settle")
        return {"verdict": {"tier": "verified", "failure": None, "failed_gates": [],
                            "profile": "Rigid-Standing", "accepted": True},
                "native": {"seconds": 1.0}}
    monkeypatch.setattr(NV, "verify", fake)
    real = cli.importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda n, *a: object() if n in cli.NEWTON_MODULES else real(n, *a))
    (tmp_path / "m.usdc").write_bytes(b"")
    (tmp_path / "cab").mkdir()
    (tmp_path / "cab" / "convert_info.json").write_text("{}")      # the examples' layout
    argv =["verify", "--engine", "newton", "--usd", str(tmp_path / "m.usdc"),
            "--export-dir", str(tmp_path / "cab"), "--out", str(tmp_path / "out")]
    assert cli.main(argv) == 0
    loud = capsys.readouterr()
    assert loud.err.startswith("[cab 0:00] A3 settle")
    assert cli.main(argv + ["--quiet"]) == 0
    quiet = capsys.readouterr()
    assert quiet.err == "" and quiet.out == loud.out
    progress.step("after the command")
    assert capsys.readouterr().err == ""


def test_refine_objaverse_rigid_runs_its_own_builder(monkeypatch, tmp_path):
    from simsure.refine import release as R
    from simsure.runner import refine_one
    seen, built = [], [True]

    def fake_g4(uid, arm, out, **kw):
        seen.append((uid, arm, kw))
        if built[0]:
            return {"arm": arm, "release": {"accepted": True, "tier": "verified",
                                            "failure": None}}
        return {"ok": False, "why": "no package"}
    monkeypatch.setattr(refine_one, "refine_objaverse_rigid", fake_g4)
    assert cli.main(["refine", "objaverse_rigid", "u1", "--arm", "release_v6", "--out",
                     str(tmp_path)]) == 0
    assert seen.pop()[:2] == ("u1", "release_v6")
    assert cli.main(["refine", "objaverse_rigid", "u1", "--arm", "release_v6", "--out",
                     str(tmp_path), "--static-only"]) == 1
    seen.clear()
    built[0] = False
    assert cli.main(["refine", "objaverse_rigid", "u1", "--arm", "release",
                     "--out", str(tmp_path)]) == 3
    assert [a for _, a, _ in seen] == list(R.RIGID_ARMS)
    assert cli.main(["refine", "objaverse_rigid", "u1", "--arm", "release", "--out",
                     str(tmp_path), "--joint-flags", "f.json"]) == 1
    assert cli.main(["finalize", "m", "--source", "objaverse_rigid", "--id", "u1",
                     "--out", str(tmp_path)]) == 1


def test_finalize_calls_release_run(monkeypatch, tmp_path):
    from simsure.runner import release_run
    seen = {}

    def fake(model_dir, source, oid, out, **kw):
        seen.update(model_dir=model_dir, source=source, oid=oid, **kw)
        return {"key": "uniphys__UP_1", "outcome": "done", "steps": ["hull_merge"]}, {}
    monkeypatch.setattr(release_run, "v8", fake)
    (tmp_path / "m" / "priors").mkdir(parents=True)
    assert cli.main(["finalize", str(tmp_path / "m"), "--source", "uniphys", "--id", "UP_1",
                     "--out", str(tmp_path / "o")]) == 0
    assert seen["prior_dir"] == tmp_path / "m" / "priors" and seen["joint_flags"] is None
    monkeypatch.setattr(release_run, "v8", lambda *a, **k: ({"key": "k", "outcome": "retest_error",
                                                             "error": "boom"}, None))
    assert cli.main(["finalize", "m", "--source", "uniphys", "--id", "UP_1", "--out", "o"]) == 1


def test_finalize_with_no_step_to_apply_says_nothing_to_do(monkeypatch, tmp_path, capsys):
    from simsure.runner import release_run
    monkeypatch.setattr(release_run, "v8", lambda *a, **k: (
        {"key": "generic_urdf__odd", "outcome": "untouched", "steps": []}, {"id": "odd"}))
    (tmp_path / "m").mkdir()
    assert cli.main(["finalize", str(tmp_path / "m"), "--source", "generic_urdf", "--id",
                     "odd", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "odd: nothing to do: no final step applies; the input model stands" in out
    assert "None" not in out and str(tmp_path / "o" / "records") in out


def test_run_forwards_to_shard_runner(monkeypatch, tmp_path):
    from simsure.runner import dynamic_run, static_run
    got = {}
    monkeypatch.setattr(static_run, "main", lambda argv: got.setdefault("static", argv) and 0)
    monkeypatch.setattr(dynamic_run, "main", lambda argv: got.setdefault("dynamic", argv) and 0)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "i.txt").write_text("UP_1\n")
    cli.main(["run", "uniphys", "--ids", "i.txt", "--tier", "static", "--out", str(tmp_path),
              "--shard", "1", "--of", "4"])
    cli.main(["run", "uniphys", "--tier", "dynamic", "--out", str(tmp_path), "--merge",
              "--no-perjoint"])
    assert got["static"][:1] == ["uniphys"] and "--ids" in got["static"]
    assert "--merge" in got["dynamic"] and "--no-perjoint" in got["dynamic"]


def test_run_grutopia_and_objaverse_rigid_forward(monkeypatch, tmp_path):
    from simsure.runner import grutopia_run, objaverse_rigid_run
    got = {}
    monkeypatch.setattr(grutopia_run, "main", lambda argv: got.setdefault("gru", argv) and 0)
    monkeypatch.setattr(objaverse_rigid_run, "main",
                        lambda argv: got.setdefault("ovr", argv) and 0)
    monkeypatch.setattr(cli, "_source_extras", lambda *a, **k: ())   # no catalog here
    monkeypatch.chdir(tmp_path)
    for f in ("k.txt", "u.txt"):
        (tmp_path / f).write_text("a\n")
    cli.main(["run", "grutopia", "--ids", "k.txt", "--tier", "static", "--out", str(tmp_path),
              "--shard", "2", "--of", "3"])
    assert got["gru"][:4] == ["--shard", "2", "--of", "3"]
    assert "--key" in got["gru"] and "@k.txt" in got["gru"] and "--no-dynamic" in got["gru"]
    assert got["gru"][got["gru"].index("--results") + 1] == str(tmp_path.resolve())
    cli.main(["run", "objaverse_rigid", "--ids", "u.txt", "--tier", "static",
              "--out", str(tmp_path)])
    assert got["ovr"][:3] == ["objaverse_rigid", "--out", str(tmp_path)] and "--ids" in got["ovr"]


def test_fetch_and_stage_call_sources_base(monkeypatch, tmp_path, capsys):
    from simsure.sources import base
    seen = {}
    monkeypatch.setattr(base, "fetch", lambda s, ids, out: seen.setdefault("fetch", (s, ids, out))
                        and {"by_status": {"fetched": 2}})
    (tmp_path / "ids.txt").write_text("a\n# c\nb\n")
    assert cli.main(["fetch", "uniphys", "--ids", str(tmp_path / "ids.txt")]) == 0
    assert seen["fetch"][:2] == ("uniphys", ["a", "b"])
    monkeypatch.setattr(base, "fetch", lambda *a: {"by_status": {"http_error": 1}})
    assert cli.main(["fetch", "objaverse_art"]) == 3
    assert cli.main(["fetch", "generic_urdf"]) == 1

    def fake_stage(source, oid, out):
        if oid == "bad":
            raise FileNotFoundError("nope")
        return Path(out) / oid
    monkeypatch.setattr(base, "stage", fake_stage)
    assert cli.main(["stage", "physxverse", "a", "b", "--out", str(tmp_path)]) == 0
    assert cli.main(["stage", "physxverse", "a", "bad", "--out", str(tmp_path)]) == 3


def test_judge_reads_verify_record_and_refine_dir(tmp_path, capsys):
    import json
    (tmp_path / "r.json").write_text(json.dumps({"static": None, "dynamic": None}))
    assert cli.main(["judge", str(tmp_path / "r.json"), "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["tier"] == "no_record"
    d = tmp_path / "ref"
    d.mkdir()
    (d / "static.json").write_text(json.dumps({"arms": {"S0": None}}))
    assert cli.main(["judge", str(d)]) == 3
    assert "no_record" in capsys.readouterr().out


def test_judge_reads_release_and_refine_urdf_out_dirs(tmp_path, capsys):
    """`judge` on a `refine --arm release` out dir (release.json + <arm>/static.json) and a
    `refine-urdf` out dir (<arm>/<oid>.json) must not look for <out>/static.json."""
    import json
    d = tmp_path / "rel"
    (d / "release_v6").mkdir(parents=True)
    (d / "release_v6" / "static.json").write_text(json.dumps({"arms": {"release_v6": None}}))
    (d / "release.json").write_text(json.dumps({"arm": "release_v6", "verdict": {}}))
    assert cli.main(["judge", str(d)]) == 3
    assert "no_record" in capsys.readouterr().out
    rel = json.loads((d / "release.json").read_text())
    rel["verdict_v8"] = {"ship_tier": "verified_rigid", "accepted": True, "failure": None,
                         "failed_all": []}
    (d / "release.json").write_text(json.dumps(rel))
    assert cli.main(["judge", str(d), "--json"]) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["tier"] == "verified" and v["ship_tier"] == "verified_rigid"
    u = tmp_path / "urdf"
    (u / "release_v6").mkdir(parents=True)
    (u / "release_v6" / "cab.json").write_text(json.dumps({"static": None, "dynamic": None}))
    (u / "src").mkdir()
    assert cli.main(["judge", str(u)]) == 3
    assert "no_record" in capsys.readouterr().out


def test_verify_names_a_released_asset_by_its_dir(tmp_path, monkeypatch):
    """`verify <asset>/sim/fixed_main/model.xml` wrote every record as `fixed_main.json`."""
    from simsure.verify.mujoco import gate_mjcf as G
    seen = {}

    def fake(model, oid, out, **kw):
        seen["oid"] = oid
        return {"verdict": {"tier": "verified", "failure": None, "accepted": True},
                "seconds": 0}
    monkeypatch.setattr(G, "gate_mjcf", fake)
    m = tmp_path / "objects" / "uniphys" / "UP_1" / "sim" / "fixed_main"
    m.mkdir(parents=True)
    (m / "model.xml").write_text("<mujoco/>")
    assert cli.main(["verify", str(m / "model.xml"), "--out", str(tmp_path / "o")]) == 0
    assert seen["oid"] == "UP_1"
    n = tmp_path / "mine"
    n.mkdir()
    (n / "model.xml").write_text("<mujoco/>")
    cli.main(["verify", str(n / "model.xml"), "--out", str(tmp_path / "o")])
    assert seen["oid"] == "mine"
    # `simsure refine` out dir: <out>/model/model.xml
    r = tmp_path / "bedside" / "model"
    r.mkdir(parents=True)
    (r / "model.xml").write_text("<mujoco/>")
    cli.main(["verify", str(r / "model.xml"), "--out", str(tmp_path / "o")])
    assert seen["oid"] == "bedside"


def test_verify_names_two_models_in_one_dir_apart(tmp_path, monkeypatch, capsys):
    """a.xml and b.xml in one dir both wrote `<dir>.json`, the second over the first."""
    import json
    from simsure.verify.mujoco import gate_mjcf as G

    def fake(model, oid, out, **kw):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{oid}.json").write_text(json.dumps({"mjcf": str(model)}))
        return {"verdict": {"tier": "verified", "failure": None, "accepted": True},
                "seconds": 0}
    monkeypatch.setattr(G, "gate_mjcf", fake)
    d = tmp_path / "mine"
    d.mkdir()
    for n in ("a", "b"):
        (d / f"{n}.xml").write_text("<mujoco/>")
        assert cli.main(["verify", str(d / f"{n}.xml"), "--out", str(tmp_path / "o")]) == 0
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["a.json", "b.json"]
    assert cli.main(["verify", str(d / "a.xml"), "--out", str(tmp_path / "o")]) == 0  # re-run
    # a different model with the same id is refused, the record kept
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "a.xml").write_text("<mujoco/>")
    capsys.readouterr()
    assert cli.main(["verify", str(tmp_path / "other" / "a.xml"),
                     "--out", str(tmp_path / "o")]) == 1
    assert "--oid" in capsys.readouterr().err
    assert json.loads((tmp_path / "o" / "a.json").read_text())["mjcf"] == str(d / "a.xml")
    assert cli.main(["verify", str(tmp_path / "other" / "a.xml"), "--oid", "a2",
                     "--out", str(tmp_path / "o")]) == 0


def test_global_config_reaches_every_subcommand(monkeypatch, tmp_path, capsys):
    import json
    import os
    monkeypatch.delenv("SIMSURE_CONFIG", raising=False)
    (tmp_path / "r.json").write_text(json.dumps({"static": None, "dynamic": None}))
    cfg = tmp_path / "simsure.toml"
    cfg.write_text("")
    cli.main(["--config", str(cfg), "judge", str(tmp_path / "r.json")])
    assert os.environ["SIMSURE_CONFIG"] == str(cfg)


def test_arm_type():
    for arm in ("release", "release_v6", "prim_release", "release_v6-thicken+hollow"):
        assert cli.arm_type(arm) == arm
    for arm in ("S0", "S3", "release_v8merge", "release_v7", "release_v6-", "release_v6-a.b_c",
                "release_v6-thicken+thicken"):
        with pytest.raises(Exception):
            cli.arm_type(arm)


def test_doctor_runs(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    rc = cli.main(["doctor", "--show-config"])
    out = capsys.readouterr().out
    assert rc in (0, 1)        # 1 = a base check failed (e.g. wordnet not fetched)
    for word in ("packages", "mujoco", "wordnet", "coacd", "usd (pxr)", "newton", "EGL",
                 "OSMesa", '"v8"'):
        assert word in out


def test_pins_match_constraints_file():
    pins = {}
    for line in (ROOT / "constraints" / "equivalence.txt").read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==(\S+)", line.strip())
        if m:
            pins[m.group(1)] = m.group(2)
    assert pins == cli.EQUIVALENCE_PINS


def test_console_entry_point_runs():
    r = subprocess.run([sys.executable, "-m", "simsure", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "doctor" in r.stdout


@pytest.mark.parametrize("module", ["simsure.runner.static_run", "simsure.runner.dynamic_run",
                                    "simsure.runner.grutopia_run",
                                    "simsure.runner.objaverse_rigid_run"])
def test_runner_child_entry_points_run(module):
    """The shard driver starts one `python -m <runner> --one ...` child per object."""
    r = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True,
                       text=True)
    assert r.returncode == 0 and r.stdout.startswith("usage:"), r.stderr


@pytest.mark.parametrize("argv", [["verify", "no/such/model.xml"],
                                  ["judge", "no/such/out"],
                                  ["refine-urdf", "no/such.urdf", "--out", "x"],
                                  ["finalize", "no/such/export", "--source", "uniphys",
                                   "--id", "a", "--out", "o"],
                                  ["index", "no/such/export"],
                                  ["export", "--check", "--out", "no/such/export"]])
def test_a_missing_input_path_is_a_usage_error_not_a_failed_asset(argv, tmp_path, monkeypatch,
                                                                    capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(argv) == 1
    assert "does not exist" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())                 # no record written


def test_verify_names_a_model_in_the_cwd_by_its_dir_never_empty(tmp_path, monkeypatch):
    import simsure.verify.mujoco.gate_mjcf as G
    seen = {}

    def fake(model, oid, out, **kw):
        seen["oid"] = oid
        return {"verdict": {"tier": "verified", "failure": None, "accepted": True},
                "seconds": 0}
    monkeypatch.setattr(G, "gate_mjcf", fake)
    d = tmp_path / "cab"
    d.mkdir()
    (d / "cabinet.xml").write_text("<mujoco/>")
    (d / "model.xml").write_text("<mujoco/>")
    monkeypatch.chdir(d)
    assert cli.main(["verify", "cabinet.xml"]) == 0
    assert seen["oid"] == "cabinet"
    assert cli.main(["verify", "model.xml"]) == 0
    assert seen["oid"] == "cab"


def test_a_staging_failure_is_retried_not_recorded_as_a_failed_asset(tmp_path, monkeypatch):
    """A missing archive or a download error is not a verdict: no release.json (so `run`
    retries it), and `refine` exits 1 with the reason, without running the fallback."""
    import json
    from simsure.runner import refine_one, release_run
    calls = []

    def fake_refine(source, oid, arm, out, **kw):
        calls.append(arm)
        out.mkdir(parents=True, exist_ok=True)
        (out / "static.json").write_text(json.dumps(
            {"object_id": oid, "staged": False, "error": "stage: FileNotFoundError: no archive"}))
        return {"arms": {}}
    monkeypatch.setattr(refine_one, "refine", fake_refine)
    with pytest.raises(release_run.NotStaged, match="no archive"):
        release_run.release("uniphys", "UP_1", tmp_path / "a")
    assert calls == ["release_v6"] and not (tmp_path / "a" / "release.json").exists()
    (tmp_path / "s" / "UP_1").mkdir(parents=True)
    (tmp_path / "s" / "UP_1" / "UP_1.json").write_text("{}")
    assert cli.main(["refine", "uniphys", "UP_1", "--out", str(tmp_path / "b"),
                     "--stage-dir", str(tmp_path / "s")]) == 1
    assert calls == ["release_v6"] * 2


@pytest.mark.parametrize("source,oid,layout", [
    ("uniphys", "UP_1", "<stage-dir>/<id>/<id>.json"),
    ("artiverse", "a/b/c", "<stage-dir>/data/<id>/"),
    ("grutopia", "k1", "<stage-dir>/<oid>/<oid>.json"),
    ("objaverse_rigid", "u1", "<stage-dir>/work/<id>/pkg_rigid/model.urdf")])
def test_a_stage_dir_without_the_asset_is_a_usage_error(source, oid, layout, tmp_path,
                                                        monkeypatch, capsys):
    """The asset dir itself (not its stage root) as --stage-dir: exit 1 with the layout,
    before any refine or finalize work (it used to come out as `does_not_load`)."""
    from simsure.runner import refine_one, release_run
    ran = []
    for mod, fn in ((refine_one, "refine"), (refine_one, "refine_objaverse_rigid"),
                    (refine_one, "refine_grutopia"), (release_run, "release"),
                    (release_run, "v8")):
        monkeypatch.setattr(mod, fn, lambda *a, _fn=fn, **k: ran.append(_fn))
    asset = tmp_path / "stage" / "x"
    asset.mkdir(parents=True)
    for arm in ("release", "release_v6"):
        assert cli.main(["refine", source, oid, "--arm", arm, "--out", str(tmp_path / "o"),
                         "--stage-dir", str(asset)]) == 1
        err = capsys.readouterr().err
        assert err.count("\n") == 1 and layout in err and str(asset) in err
    if source != "objaverse_rigid":
        assert cli.main(["finalize", str(asset), "--source", source, "--id", oid,
                         "--out", str(tmp_path / "o"), "--stage-dir", str(asset)]) == 1
        assert layout in capsys.readouterr().err
    assert ran == [] and not (tmp_path / "o").exists()


def test_a_grutopia_stage_cache_with_the_configured_catalog_passes_the_stage_check(
        tmp_path, monkeypatch):
    """A GRUtopia --stage-dir may be the stage cache itself (`<oid>/` dirs, no catalog.json),
    with the key's row in the configured catalog: the check reads the oid from there."""
    import json
    from simsure.sources import base
    oid = "000dc23e5406d9cda19035cb918059b6"
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps([{"archive": "commercial", "kind": "object", "artic": "others",
                                "category": "clock", "oid": oid, "usd_bytes": 1,
                                "entries": {}}]))
    monkeypatch.setenv("SIMSURE_SOURCES_GRUTOPIA_CATALOG", str(cat))
    stage = tmp_path / "stage"
    stage.mkdir()
    assert base.stage_dir_problem("grutopia", stage, f"c_{oid}")       # nothing staged yet
    (stage / oid).mkdir()
    (stage / oid / f"{oid}.json").write_text("{}")
    assert base.stage_dir_problem("grutopia", stage, f"c_{oid}") is None
    assert base.stage_dir_problem("grutopia", stage, oid) is None      # the oid works too


@pytest.mark.parametrize("layout", ["model.xml", "sim/fixed_main/model.xml", "model/model.xml"])
def test_render_and_verify_find_the_model_in_a_dir(tmp_path, layout):
    """An example dir, a released asset and a `refine` out dir all name their model.xml."""
    d = tmp_path / "chair"
    (d / layout).parent.mkdir(parents=True, exist_ok=True)
    (d / layout).write_text("<mujoco/>")
    assert cli.model_file("render", d) == d / layout
    assert cli.verify_oid(cli.model_file("render", d)) == "chair"


def test_render_and_verify_say_in_one_line_when_there_is_no_model(tmp_path, capsys):
    (tmp_path / "drawer.urdf").write_text("<robot/>")
    for cmd in ("render", "verify"):
        assert cli.main([cmd, str(tmp_path)]) == 1
        err = capsys.readouterr().err
        assert err.startswith(f"simsure {cmd}: no model in ") and err.count("\n") == 1
        assert cli.main([cmd, str(tmp_path / "nope.xml")]) == 1
        assert capsys.readouterr().err.strip().endswith("does not exist")


def test_render_says_in_one_line_when_the_model_does_not_load(tmp_path, capsys, monkeypatch):
    from simsure.render import snapshot as S
    monkeypatch.setattr(S, "pick_gl", lambda: "")
    monkeypatch.chdir(tmp_path)                 # MuJoCo writes MUJOCO_LOG.TXT on a parse error
    bad = tmp_path / "model.xml"
    bad.write_text("<mujoco><worldbody><geom/></mujoco>")
    assert cli.main(["render", str(bad), "--out", str(tmp_path / "x.png")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("simsure render: ") and "does not load" in err and "Traceback" not in err


def test_export_render_and_prior_author_check_their_extras(tmp_path, monkeypatch, capsys):
    from simsure.dataset import corpus
    from simsure.priors.author import object_prior
    monkeypatch.setattr(corpus, "export", lambda a: pytest.fail("export ran"))
    monkeypatch.setattr(object_prior, "ask", lambda *a, **k: pytest.fail("prior ran"))
    monkeypatch.setitem(cli.EXTRA_MODULES, "render", ("simsure_no_such_module",))
    monkeypatch.setitem(cli.EXTRA_MODULES, "vlm", ("simsure_no_such_module",))
    monkeypatch.setitem(cli.EXTRA_MODULES, "vlm-local", ("simsure_no_such_module",))
    assert cli.main(["export", str(tmp_path), "--source", "uniphys", "--out", str(tmp_path / "e"),
                     "--render"]) == 1
    assert "[render]" in capsys.readouterr().err
    (tmp_path / "views.png").write_bytes(b"")
    for backend, extra in (("anthropic", "[vlm]"), ("local", "[vlm-local]")):
        assert cli.main(["prior", "author", str(tmp_path), "--views", str(tmp_path),
                         "--backend", backend]) == 1
        assert extra in capsys.readouterr().err
