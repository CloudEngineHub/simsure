"""`records_io.load_shards`: the shard merge every reader uses."""
from __future__ import annotations

import json

import pytest

from simsure.runner import records_io as P


def _shard(d, name, recs):
    (d / name).write_text(json.dumps(recs))


#: `repairs` is the arm's IDENTITY, not its result — it is what the ladder-conflict
#: check compares. A top-up re-runs an arm and gets different GATE results from the same
#: repair set, so a fixture that also changes `repairs` is a re-lettering, not a top-up,
#: and is correctly refused.
_S9 = ["coacd", "joint_direction"]


def _rec(oid, arms):
    """`{arm: (repairs, marker)}` — the marker stands in for a gate result."""
    return {"object_id": oid,
            "arms": {a: {"repairs": r, "mark": mk} for a, (r, mk) in arms.items()}}


def test_a_topup_wins_on_the_arm_it_reran_and_drops_none_of_the_others(tmp_path):
    """THE DEFECT. A top-up re-runs `S9` alone: the arms it did not touch must survive,
    and `S9` must be the NEW record, not the one with more arms beside it."""
    d = tmp_path / "run_v5"
    d.mkdir()
    _shard(d, "shard_000.json",
           [_rec("o1", {"S0": ([], "keep"), "S9": (_S9, "old")})])
    _shard(d, "shard_001_topup.json", [_rec("o1", {"S9": (_S9, "new")})])

    got = P.load_shards(d)
    assert set(got["o1"]["arms"]) == {"S0", "S9"}, "the top-up dropped untouched arms"
    assert got["o1"]["arms"]["S9"]["mark"] == "new", "the OLDER record won"
    assert got["o1"]["arms"]["S0"]["mark"] == "keep"


def test_two_ladders_in_one_directory_are_refused(tmp_path):
    """`S3` names a different repair either side of a re-lettering, and the two join on
    the arm NAME without any error — two experiments pooled under one key, which is
    unrecoverable once merged."""
    d = tmp_path / "run_v5"
    d.mkdir()
    _shard(d, "shard_000.json", [_rec("o1", {"S3": (["thicken"], "a")})])
    _shard(d, "shard_001.json", [_rec("o2", {"S3": (["hollow"], "b")})])

    with pytest.raises(ValueError, match="two different ladders"):
        P.load_shards(d)


def test_ids_filter_while_parsing_and_a_merged_run_still_loads(tmp_path):
    """`ids` is what keeps a 742 MB dynamic tier readable when the question is about
    420 objects, and a run whose shards were cleared after merging must still load."""
    d = tmp_path / "run_v5"
    d.mkdir()
    _shard(d, "shard_000.json",
           [_rec("o1", {"S0": ([], "a")}), _rec("o2", {"S0": ([], "b")})])
    assert set(P.load_shards(d, {"o2"})) == {"o2"}

    e = tmp_path / "merged_v5"
    e.mkdir()
    (e / "per_object.json").write_text(json.dumps([_rec("o3", {"S0": ([], "c")})]))
    assert set(P.load_shards(e)) == {"o3"}


def test_a_missing_run_says_so_rather_than_reading_nothing(tmp_path):
    """An empty result and a run that is not there must not look the same: a merge over
    zero records prints every rate as `—` and reads as a finished measurement."""
    with pytest.raises(FileNotFoundError):
        P.load_shards(tmp_path / "not_a_run_v5")

    d = tmp_path / "empty_v5"
    d.mkdir()
    with pytest.raises(FileNotFoundError):
        P.load_shards(d)


def test_merge_shards_is_load_shards(tmp_path):
    """`corpus._merge_shards` is a view of `load_shards`, not a copy: the same records,
    sorted, for a run with a top-up shard."""
    from simsure.runner.static_run import _merge_shards

    d = tmp_path
    assert _merge_shards(d) == [], "an empty dir is empty, not an error"
    (d / "shard_0000.json").write_text(json.dumps([
        {"object_id": "b", "x": 1, "arms": {"S0": {"repairs": []}, "S1": {"repairs": ["coacd"]}}},
        {"object_id": "a", "x": 1, "arms": {"S0": {"repairs": []}}},
        {"object_id": "c", "staged": False}]))
    (d / "shard_s0000.json").write_text(json.dumps([
        {"object_id": "b", "x": 2, "arms": {"S1": {"repairs": ["coacd"], "y": 1}}},
        {"object_id": "c", "arms": {"S0": {"repairs": []}}},
        {"x": 3, "arms": {}}]))                    # no object_id: skipped, not a crash
    got = _merge_shards(d)
    assert got == list(P.load_shards(d).values())
    assert [r["object_id"] for r in got] == ["a", "b", "c"]
    b = got[1]
    assert b["x"] == 2 and set(b["arms"]) == {"S0", "S1"} and b["arms"]["S1"]["y"] == 1
    assert set(got[2]["arms"]) == {"S0"}, "a record with no `arms` still merges"


# --------------------------------------------------------------------------- #
# `key=`: a source whose ids are not unique
# --------------------------------------------------------------------------- #
def _gru(key, category, arms, **top):
    """A GRScenes-shaped record: identity is (key, kind, artic, category), and there
    is no `object_id` field at all."""
    return {"key": key, "kind": "object", "artic": "articulated",
            "category": category, **top,
            "arms": {a: {"mark": mk} for a, mk in arms.items()}}


def _by_key_cat(r):
    return (r["key"], r["category"])


def test_the_default_key_returns_nothing_for_a_source_without_object_id(tmp_path):
    """Not an error -- an EMPTY DICT. That is the dangerous half: a caller that forgets
    `key=` gets a run with no objects in it and a rate over zero."""
    d = tmp_path / "gru_v1"
    d.mkdir()
    _shard(d, "shard_000.json", [_gru("h_a", "desk", {"S1": 1})])
    assert P.load_shards(d) == {}


def test_key_keeps_two_objects_that_share_an_id_apart(tmp_path):
    """GRScenes reuses one `oid` across categories. Keyed on the id alone they FUSED
    into one record carrying both objects' arms."""
    d = tmp_path / "gru_v1"
    d.mkdir()
    _shard(d, "shard_000.json", [_gru("h_a", "desk", {"S1": "desk"}),
                                 _gru("h_a", "lamp", {"S1": "lamp"})])
    got = P.load_shards(d, key=_by_key_cat)
    assert len(got) == 2
    assert got[("h_a", "desk")]["arms"]["S1"]["mark"] == "desk"
    assert got[("h_a", "lamp")]["arms"]["S1"]["mark"] == "lamp"
    assert set(P.load_shards(d, {("h_a", "lamp")}, key=_by_key_cat)) == {("h_a", "lamp")}


def test_key_keeps_the_canonical_semantics(tmp_path):
    """Only the identity changes. The later shard still wins every top-level field,
    and arms are still merged key by key -- the `setdefault().update()` loop this
    replaced in `grutopia.corpus` kept the FIRST shard's top-level fields instead."""
    d = tmp_path / "gru_v1"
    d.mkdir()
    _shard(d, "shard_000.json", [_gru("h_a", "desk", {"S1": "s1"}, note="first")])
    _shard(d, "shard_001.json", [_gru("h_a", "desk", {"S15": "s15"}, note="second")])
    r = P.load_shards(d, key=_by_key_cat)[("h_a", "desk")]
    assert r["note"] == "second", "the later shard must win a top-level field"
    assert set(r["arms"]) == {"S1", "S15"}, "neither shard's arms may be dropped"

