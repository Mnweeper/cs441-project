"""Label encoding / decoding tests (prompt.md §10: genre label encoding, vector dims)."""

import pytest

from src.data import labels as L


def test_eight_canonical_labels():
    assert len(L.LABELS) == 8
    assert len(set(L.LABELS)) == 8
    assert set(L.LABELS) == set(L.FMA_GENRE_IDS)


def test_encode_dimensions_and_values():
    vec = L.encode([25, 359])  # Punk + Shoegaze
    assert len(vec) == len(L.LABELS)
    assert sum(vec) == 2
    assert vec[L.LABELS.index("punk_rock")] == 1
    assert vec[L.LABELS.index("shoegaze")] == 1
    assert vec[L.LABELS.index("indie_rock")] == 0


def test_encode_ignores_genres_outside_the_label_set():
    # 12 = Rock (top level), 17 = Folk, 38 = Experimental: none of them are labels
    assert L.encode([12, 17, 38]) == [0] * len(L.LABELS)


def test_encode_is_idempotent_and_order_insensitive():
    assert L.encode([359, 25]) == L.encode([25, 359])
    assert L.encode([]) == [0] * len(L.LABELS)


def test_decode_roundtrip():
    vec = L.encode([25, 53])
    assert L.decode(vec) == ["punk_rock", "noise_rock"]
    assert L.decode([0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], threshold=0.5) == ["punk_rock"]


def test_decode_rejects_wrong_dimension():
    with pytest.raises(ValueError):
        L.decode([1, 0, 1])


def test_dropped_labels_are_not_in_the_label_space():
    for name in ("grunge", "math_rock", "emo"):
        assert name in L.DROPPED_LABELS
        assert name not in L.LABELS
        assert name not in L.FMA_GENRE_IDS


def test_check_label_config_accepts_canonical_and_rejects_other_order():
    L.check_label_config(list(L.LABELS))
    with pytest.raises(ValueError):
        L.check_label_config(list(reversed(L.LABELS)))
    with pytest.raises(ValueError):
        L.check_label_config(list(L.LABELS) + ["grunge"])
