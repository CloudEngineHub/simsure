"""Rebuild an Objaverse-art stage from the joint export + the source GLB and compare it with
a reference staged fixture (`SIMSURE_TEST_FIXTURES`)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

EXPORT = os.environ.get("SIMSURE_TEST_OBJAVERSE_EXPORT")
FIX = os.environ.get("SIMSURE_TEST_FIXTURES")
pytestmark = pytest.mark.skipif(not (EXPORT and FIX),
                                reason="SIMSURE_TEST_OBJAVERSE_EXPORT / _FIXTURES unset")

UIDS = ["02147e20a553457ea37f18fdc1c2cf6e", "62bd6067c24c470495c29752a9a14d72",
        "0000c32fde7f45efb8d14e8ba737d50c"]
#: what the stager writes; views/priors are added later by other steps
STAGED = (".urdf", ".json", ".obj", ".png")
LATER = {"views.png", "views_meta.json", "object_prior.json", "object_grounding.json",
         "object_travel.json", ".staged.json"}


def _tree(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*"))
            if p.is_file() and p.name not in LATER and p.suffix in STAGED}


@pytest.mark.parametrize("uid", UIDS)
def test_stage_from_export_matches_the_research_stage(uid, tmp_path, monkeypatch):
    for k, v in {"ROOT": Path(EXPORT) / "export", "GLB_CACHE": Path(EXPORT) / "glbs",
                 "WORK": tmp_path / "work", "CACHE": tmp_path / "raw"}.items():
        monkeypatch.setenv(f"SIMSURE_SOURCES_OBJAVERSE_{k}", str(v))
    from simsure.sources.objaverse import art
    art.index.cache_clear()
    root = art.stage_object(uid, tmp_path / "fallback")
    assert root == tmp_path / "raw" and art.is_staged(uid)
    want = Path(FIX) / f"objaverse_art__{uid}" / "stage" / uid
    got = _tree(root / uid)
    exp = _tree(want)
    assert sorted(got) == sorted(exp)
    diff = [k for k in exp if got[k] != exp[k] and k != f"{uid}.json"]
    assert diff == []                         # URDF, part OBJs, atlases, export_record
    fj, fe = (json.loads(t[f"{uid}.json"]) for t in (got, exp))
    # the only free field: the emit's temp dir (a provenance path)
    assert Path(fj["authored"].pop("package")).name == Path(fe["authored"].pop("package")).name
    assert fj == fe
