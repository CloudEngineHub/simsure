"""The prior overlay is matched to a staged object by its ``<oid>.json``. A re-stage
with newer code rewrites stamp fields (GRUtopia `up_axis_note`); that must not drop the
overlay prior silently and build on the staged one."""
from __future__ import annotations

import json

import pytest

from simsure.refine.convert import build
from simsure.priors import overlay as P
from simsure.refine.convert.build import BuildLog

OID = "h_abc"
REC = {"parts": [1, 2], "up_axis_note": "old wording"}


@pytest.fixture
def overlay(tmp_path, monkeypatch):
    root = tmp_path / "overlay"
    (root / "raw_x" / OID).mkdir(parents=True)
    (root / "raw_x" / OID / f"{OID}.json").write_text(json.dumps(REC))
    monkeypatch.setattr(P, "prior_overlay_root", lambda: root)
    monkeypatch.setattr(P, "prior_overlay_dir", lambda store, o: root / store / o)
    src = tmp_path / "stage" / OID
    src.mkdir(parents=True)
    return root, src


def _conv(src):
    c = build.Converter.__new__(build.Converter)
    c.log = BuildLog()
    c.oid, c.src = OID, src
    return c


def test_a_restage_that_only_rewrites_a_stamp_field_still_finds_the_overlay(overlay):
    root, src = overlay
    (src / f"{OID}.json").write_text(json.dumps({**REC, "up_axis_note": "new wording"}))
    c = _conv(src)
    assert c._overlay_prior_dir() == root / "raw_x" / OID
    assert c.prior_source == "overlay"


def test_a_different_record_is_flagged_not_dropped_silently(overlay):
    _, src = overlay
    (src / f"{OID}.json").write_text(json.dumps({**REC, "parts": [9]}))
    c = _conv(src)
    with pytest.warns(UserWarning, match="prior overlay exists"):
        assert c._overlay_prior_dir() is None
    assert c.prior_source == "overlay_mismatch"
    assert c._overlay_mismatch == ["raw_x"]
