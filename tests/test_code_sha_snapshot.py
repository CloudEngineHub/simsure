"""The code SHA a record carries: a checkout's HEAD, a `git archive` snapshot (no .git), an
installed package, and the short form v8 records keep."""
import subprocess

from simsure._version import __version__
from simsure.sim import records


def _sha():
    records.git_commit.cache_clear()           # memoised per process
    try:
        return records.git_commit()
    finally:
        records.git_commit.cache_clear()


def test_snapshot_reads_env_then_file(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "_REPO", tmp_path)          # not a git checkout
    monkeypatch.delenv("SIMSURE_RUN_CODE_SHA", raising=False)
    assert _sha() == f"simsure-{__version__}"
    (tmp_path / "SNAPSHOT_SHA").write_text("abc123 extra\n")
    assert _sha() == "abc123-snapshot"
    monkeypatch.setenv("SIMSURE_RUN_CODE_SHA", "def456")
    assert _sha() == "def456-snapshot"


def test_a_checkout_still_reports_its_head():
    sha = _sha()
    assert sha and not sha.endswith("-snapshot")


def test_installed_package_inside_another_repo_does_not_stamp_its_head(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=a@b", "-c", "user.name=a",
                    "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    site = tmp_path / "venv" / "site-packages"            # no .git of its own
    site.mkdir(parents=True)
    monkeypatch.setattr(records, "_REPO", site)
    assert _sha() == f"simsure-{__version__}"


def test_v8_code_sha_keeps_the_version(monkeypatch):
    from simsure.refine import finalize
    monkeypatch.setattr(records, "git_commit", lambda: "simsure-0.1.0.dev0")
    assert finalize._code_sha() == "simsure-0.1.0.dev0"
    monkeypatch.setattr(records, "git_commit", lambda: "0123456789abcdef-dirty")
    assert finalize._code_sha() == "01234567"
