"""Test-set manifest tests: schema, unknown labels, uncertainty, leakage."""

import csv

import numpy as np
import pytest

from src.data import labels as L
from src.data.testset import (
    MANIFEST_FIELDS,
    leakage_report,
    load_manifest,
    validate,
    write_template,
)


def write_manifest(path, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})


def make_row(track_id="t1", labels="shoegaze|indie_rock", status="confirmed", audio="t1.mp3", artist="band", title="song"):
    return {
        "track_id": track_id,
        "artist": artist,
        "title": title,
        "source": "bandcamp",
        "source_url": "https://example.invalid/1",
        "audio_path": audio,
        "clip_start_seconds": 15,
        "clip_duration_seconds": 30,
        "labels": labels,
        "annotation_notes": "",
        "annotation_status": status,
    }


def test_template_has_the_documented_columns(tmp_path):
    path = tmp_path / "manifest.csv"
    write_template(path)
    header = path.read_text().strip().split(",")
    assert tuple(header) == MANIFEST_FIELDS


def test_labels_and_status_are_parsed(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(path, [make_row(), make_row("t2", labels="punk_rock", status="uncertain")])
    items = load_manifest(path)
    assert items[0].labels == ["shoegaze", "indie_rock"]
    assert items[0].is_confirmed
    assert items[1].labels == ["punk_rock"]
    assert not items[1].is_confirmed


def test_unknown_label_is_rejected(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(path, [make_row(labels="grunge")])
    with pytest.raises(ValueError, match="not in the canonical label set"):
        load_manifest(path)


def test_invalid_status_is_rejected(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(path, [make_row(status="probably")])
    with pytest.raises(ValueError, match="annotation_status"):
        load_manifest(path)


def test_duplicate_track_ids_are_rejected(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(path, [make_row(), make_row()])
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(path)


def test_missing_audio_is_reported_not_hidden(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(path, [make_row(audio="does_not_exist.mp3")])
    items = load_manifest(path, audio_root=tmp_path)
    report = validate(items)
    assert report["missing_audio"] == ["t1"]
    assert report["ok"] is False


def test_unannotated_rows_count_as_unknown_not_negative(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(path, [make_row(labels="")])
    report = validate(load_manifest(path, audio_root=tmp_path))
    assert report["n_unannotated"] == 1
    assert sum(report["per_label"].values()) == 0


def test_leakage_report_flags_shared_artist(tmp_path):
    pool = tmp_path / "pool.csv"
    with pool.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["track_id", "artist_id", "subset", "genre_top", "labels", "n_labels", "audio_relpath"])
        writer.writerow([1, 10, "small", "Rock", "shoegaze", 1, "000/000001.mp3"])

    path = tmp_path / "manifest.csv"
    write_manifest(path, [make_row(artist="The Slowdive Band", title="Alison")])
    items = load_manifest(path, audio_root=tmp_path)
    lookup = {1: ("Slowdive Band", "Alison")}
    report = leakage_report(items, pool_csv=pool, raw_tracks_lookup=lookup)
    assert not report["clean"]
    assert report["artist_overlap"]
    assert report["title_overlap"]


def test_leakage_report_clean_case(tmp_path):
    pool = tmp_path / "pool.csv"
    with pool.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["track_id", "artist_id", "subset", "genre_top", "labels", "n_labels", "audio_relpath"])
        writer.writerow([1, 10, "small", "Rock", "shoegaze", 1, "000/000001.mp3"])

    path = tmp_path / "manifest.csv"
    write_manifest(path, [make_row(artist="Completely Different", title="Other Song")])
    items = load_manifest(path, audio_root=tmp_path)
    report = leakage_report(items, pool_csv=pool, raw_tracks_lookup={1: ("Slowdive Band", "Alison")})
    assert report["clean"]


def test_every_label_name_in_manifest_uses_canonical_spelling():
    assert "shoegaze" in L.LABELS
    assert "psych_rock" not in L.LABELS  # the manifest must use "psychedelic_rock"


@pytest.mark.parametrize("model", ["baseline", "mert_mlp"])
def test_evaluate_reads_pre_cut_audio_from_start(tmp_path, monkeypatch, model):
    from src import evaluate

    manifest = tmp_path / "manifest.csv"
    clip_path = tmp_path / "t1.mp3"
    clip_path.write_bytes(b"mock clip")
    write_manifest(manifest, [make_row(audio=clip_path)])
    args = [
        "--model", model, "--split", "test", "--manifest", str(manifest),
        "--results-dir", str(tmp_path), "--report-dir", str(tmp_path),
    ]
    scores = np.zeros((1, len(L.LABELS)))

    def baseline(inputs, *_args, **_kwargs):
        assert inputs == [(clip_path, 0.0)]
        return scores, [], 1

    def decode(path, config, *, offset=0):
        assert path == clip_path
        assert offset == 0
        return np.zeros(config.n_samples), {}

    class Predictor:
        def predict_proba(self, _features):
            return scores

    monkeypatch.setattr(evaluate, "predict_baseline", baseline)
    monkeypatch.setattr("src.models.mlp.MlpClassifier.load", lambda _path: Predictor())
    monkeypatch.setattr("src.data.preprocessing.extract_clip", decode)
    monkeypatch.setattr("src.features.mert.load_encoder", lambda _cfg: (None, None))
    monkeypatch.setattr("src.features.mert.embed_clip", lambda *_args: np.zeros(768))
    assert evaluate.main(args) == 0
