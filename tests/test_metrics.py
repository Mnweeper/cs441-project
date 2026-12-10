"""Metric / threshold / bootstrap tests (prompt.md §10: metric calculations)."""

import numpy as np
import pytest

from src.metrics import (
    binarize,
    compute_metrics,
    macro_f1_per_sample,
    paired_bootstrap,
    select_global_threshold,
    select_per_class_thresholds,
)

LABELS = ["a", "b", "c"]


def test_perfect_predictions_score_one():
    y = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]], dtype=np.int8)
    result = compute_metrics(y, y.astype(float), 0.5, LABELS)
    assert result.macro_f1 == pytest.approx(1.0)
    assert result.micro_f1 == pytest.approx(1.0)
    assert result.macro_ap == pytest.approx(1.0)
    assert result.n_empty_predictions == 0


def test_all_negative_predictions_give_zero_f1_and_count_empties():
    y = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.int8)
    scores = np.zeros_like(y, dtype=float)
    result = compute_metrics(y, scores, 0.5, LABELS)
    assert result.macro_f1 == pytest.approx(0.0)
    assert result.n_empty_predictions == 2
    assert result.labels_per_track_pred == pytest.approx(0.0)


def test_per_label_support_matches_truth():
    y = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=np.int8)
    result = compute_metrics(y, y.astype(float), 0.5, LABELS)
    assert result.per_label["a"]["support"] == 3
    assert result.per_label["b"]["support"] == 1
    assert result.per_label["c"]["support"] == 1


def test_threshold_is_applied_per_label():
    scores = np.array([[0.9, 0.4, 0.2]])
    preds = binarize(scores, [0.8, 0.5, 0.1])
    assert preds.tolist() == [[1, 0, 1]]
    with pytest.raises(ValueError):
        binarize(scores, [0.5, 0.5])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics(np.zeros((2, 3)), np.zeros((2, 2)), 0.5, LABELS)


def test_select_global_threshold_beats_or_matches_default_on_skewed_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(200, 3)).astype(np.int8)
    scores = np.clip(0.25 * y + 0.5 + rng.normal(0, 0.15, size=y.shape), 0, 1)
    thr, f1 = select_global_threshold(y, scores, grid=(0.05, 0.95, 0.01))
    at_default = compute_metrics(y, scores, 0.5, LABELS).macro_f1
    assert f1 >= at_default - 1e-9
    assert 0.05 <= thr <= 0.95


def test_per_class_thresholds_fall_back_when_support_is_small():
    y = np.array([[1, 0], [1, 0], [1, 0]], dtype=np.int8)
    scores = np.array([[0.9, 0.9], [0.8, 0.9], [0.7, 0.9]])
    thresholds = select_per_class_thresholds(y, scores, min_support=30)
    assert thresholds == [0.5, 0.5]


def test_per_track_f1_handles_both_empty():
    y_true = np.array([[0, 0]], dtype=np.int8)
    y_pred = np.array([[0, 0]], dtype=np.int8)
    assert macro_f1_per_sample(y_true, y_pred).tolist() == [1.0]
    assert macro_f1_per_sample(y_true, np.array([[1, 0]], dtype=np.int8)).tolist() == [0.0]


def test_paired_bootstrap_detects_identical_models():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=(60, 2)).astype(np.int8)
    scores = rng.random((60, 2))
    out = paired_bootstrap(y, scores, scores, 0.5, 0.5, n_resamples=200, seed=3)
    assert out["difference"] == pytest.approx(0.0)
    assert out["ci95_low"] == pytest.approx(0.0)
    assert out["ci95_high"] == pytest.approx(0.0)
    assert out["p_value"] == pytest.approx(1.0)


def test_paired_bootstrap_prefers_the_better_model():
    y = np.array([[1, 0]] * 30 + [[0, 1]] * 30, dtype=np.int8)
    good = y.astype(float) * 0.9 + 0.05
    bad = 1.0 - good
    out = paired_bootstrap(y, bad, good, 0.5, 0.5, n_resamples=200, seed=5)
    assert out["difference"] > 0
    assert out["p_value"] < 0.05
