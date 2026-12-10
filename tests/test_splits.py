"""Artist-disjoint split tests (prompt.md §10: artist-disjoint splits, leakage)."""

import json

import pytest

from src.data.metadata import PoolTrack
from src.data.splits import artist_disjoint_split, load, save, summarize


def make_pool():
    """3 artists x 4 tracks; artist 1 is punk-heavy, artist 3 is shoegaze-heavy."""
    rows = []
    tid = 1
    for artist, labels_list in (
        (1, [["punk_rock"]] * 4),
        (2, [["punk_rock", "post_punk"], ["post_punk"], ["indie_rock"], ["indie_rock", "shoegaze"]]),
        (3, [["shoegaze", "indie_rock"], ["shoegaze"], ["shoegaze"], ["indie_rock"]]),
    ):
        for labels in labels_list:
            rows.append(
                PoolTrack(track_id=tid, artist_id=artist, subset="small", genre_top="Rock", labels=labels)
            )
            tid += 1
    return rows


def test_split_is_artist_disjoint():
    pool = make_pool()
    split = artist_disjoint_split(pool, val_fraction=0.33, seed=1, min_val_positives=1)
    assert set(split.train_artists).isdisjoint(split.val_artists)
    assert set(split.train_ids).isdisjoint(split.val_ids)


def test_every_track_assigned_exactly_once():
    pool = make_pool()
    split = artist_disjoint_split(pool, val_fraction=0.33, seed=1, min_val_positives=1)
    assigned = split.train_ids + split.val_ids
    assert sorted(assigned) == sorted(row.track_id for row in pool)
    assert len(assigned) == len(set(assigned))


def test_split_is_deterministic_given_the_seed():
    pool = make_pool()
    a = artist_disjoint_split(pool, val_fraction=0.5, seed=7, min_val_positives=1)
    b = artist_disjoint_split(pool, val_fraction=0.5, seed=7, min_val_positives=1)
    assert a.train_ids == b.train_ids
    assert a.val_ids == b.val_ids


def test_repair_pass_reaches_minimum_validation_positives():
    pool = make_pool()
    split = artist_disjoint_split(pool, val_fraction=0.1, seed=3, min_val_positives=2)
    stats = summarize(pool, split)
    # the repair pass must not leave a label with zero validation positives
    for label, row in stats.items():
        if row["train_tracks"] + row["val_tracks"] > 0:
            assert row["val_tracks"] > 0, label


def test_save_and_load_roundtrip(tmp_path):
    pool = make_pool()
    split = artist_disjoint_split(pool, val_fraction=0.33, seed=1, min_val_positives=1)
    path = tmp_path / "splits.json"
    save(split, path)
    restored = load(path)
    assert restored.train_ids == split.train_ids
    assert restored.val_ids == split.val_ids
    assert json.loads(path.read_text())["seed"] == 1


def test_invalid_val_fraction():
    with pytest.raises(ValueError):
        artist_disjoint_split(make_pool(), val_fraction=0.0)
    with pytest.raises(ValueError):
        artist_disjoint_split(make_pool(), val_fraction=1.0)
