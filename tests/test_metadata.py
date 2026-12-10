"""Pool construction tests (label wiring from FMA genre ids to the label matrix)."""

from src.data.metadata import Track, build_pool, write_pool_csv
from src.data import labels as L


def make_tracks():
    return [
        Track(track_id=1, subset="small", artist_id=10, genre_top="Rock", genres={25}, genres_all={25}),
        Track(track_id=2, subset="medium", artist_id=10, genre_top="Rock", genres={359, 66}, genres_all={359, 66}),
        Track(track_id=3, subset="medium", artist_id=11, genre_top="Rock", genres={12}, genres_all={12}),
        Track(track_id=4, subset="large", artist_id=12, genre_top="Rock", genres={89}, genres_all={89}),
        Track(track_id=5, subset="small", artist_id=13, genre_top="Folk", genres=set(), genres_all=set()),
    ]


def test_pool_requires_audio_subset_and_a_label():
    pool = build_pool(make_tracks())
    ids = [row.track_id for row in pool]
    assert ids == [1, 2]          # 3 has no label, 4 has no downloadable audio, 5 is unlabelled


def test_pool_labels_follow_canonical_order():
    pool = {row.track_id: row for row in build_pool(make_tracks())}
    assert pool[1].labels == ["punk_rock"]
    assert pool[2].labels == ["shoegaze", "indie_rock"]  # canonical order, not tag order


def test_audio_relpath_matches_fma_layout():
    pool = {row.track_id: row for row in build_pool(make_tracks())}
    assert pool[1].audio_relpath == "000/000001.mp3"
    assert pool[2].audio_relpath == "000/000002.mp3"


def test_pool_csv_roundtrip(tmp_path):
    write_pool_csv(build_pool(make_tracks()), tmp_path / "pool.csv")
    lines = (tmp_path / "pool.csv").read_text().strip().splitlines()
    assert lines[0].startswith("track_id,artist_id,subset,genre_top,labels,n_labels,audio_relpath")
    assert len(lines) == 3
    assert "shoegaze|indie_rock" in lines[2]


def test_every_label_has_a_unique_fma_id():
    ids = list(L.FMA_GENRE_IDS.values())
    assert len(ids) == len(set(ids))
