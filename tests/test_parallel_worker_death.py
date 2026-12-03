"""A worker that dies must cost ONE OBJECT, not the shard."""
from __future__ import annotations

import sys
import textwrap

import pytest

from simsure.runner import parallel


@pytest.fixture
def child(tmp_path, monkeypatch):
    """A module whose behaviour per oid is: ok / segfault / hang / non-zero exit."""
    mod = tmp_path / "crashy.py"
    mod.write_text(textwrap.dedent('''
        import ctypes, json, sys, time
        oid = sys.argv[sys.argv.index("--one") + 1]
        dst = sys.argv[sys.argv.index("--result") + 1]
        if oid == "segv":
            ctypes.string_at(0)                      # a real SIGSEGV
        if oid == "hang":
            time.sleep(600)
        if oid == "exit3":
            sys.exit(3)
        json.dump({"object_id": oid, "ok": True}, open(dst, "w"))
    '''))
    monkeypatch.syspath_prepend(str(tmp_path))
    return "crashy"


def _run(child, oids, workers=1, timeout_s=60):
    return list(parallel.run_objects(
        oids, module=child,
        argv_for=lambda o, d: ["--one", o, "--result", d],
        workers=workers, timeout_s=timeout_s,
        fallback=lambda o, why: {"object_id": o, "error": why, "worker_died": True},
        env={"PYTHONPATH": ":".join(sys.path)}))


def test_every_way_a_worker_can_die_costs_one_object_and_one_row(child):
    out = _run(child, ["a", "segv", "b"])
    assert [r["object_id"] for r in out] == ["a", "segv", "b"]
    assert out[0]["ok"] and out[2]["ok"], "the objects either side must still be done"
    assert out[1]["worker_died"] is True
    assert "SIGSEGV" in out[1]["error"], out[1]["error"]

    out = _run(child, ["a", "hang"], timeout_s=3)
    assert out[0]["ok"]
    assert out[1]["worker_died"] is True
    assert "exceeded" in out[1]["error"]

    out = _run(child, ["exit3"])
    assert out[0]["worker_died"] is True
    assert "exit 3" in out[0]["error"]

    oids = ["a", "segv", "b", "exit3", "c"]
    out = _run(child, oids, workers=3)
    assert len(out) == len(oids)
    assert [r["object_id"] for r in out] == oids, "completion order must match input"
    assert sum(1 for r in out if r.get("worker_died")) == 2


def test_static_worker_exception_record_carries_its_code_sha(monkeypatch, tmp_path):
    """`_worker`'s timeout/exception records called `git_commit` without importing it, so
    a failing object raised NameError instead of recording its error."""
    from simsure.runner import static_run

    def boom(*a, **k):
        raise RuntimeError("converter broke")
    monkeypatch.setattr(static_run, "run_one", boom)
    r = static_run._worker(("aaa", str(tmp_path), ("S0",)))
    assert r["error"].startswith("RuntimeError") and r["code_sha"]
