"""Baseline model tests (prompt.md §10: model output shapes, no train-time leakage)."""

import numpy as np
import pytest

from src.models.baseline import BaselineConfig, ConstantLabel, MfccBaseline

LABELS = ["a", "b", "c"]


def make_data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    Y = (X[:, 0] > 0).astype(np.int8)[:, None] * np.ones((1, 3), dtype=np.int8)
    Y[:, 2] = (X[:, 1] > 0.5).astype(np.int8)
    return X, Y


def test_output_shape_and_probability_range():
    X, Y = make_data()
    model = MfccBaseline(BaselineConfig(), LABELS).fit(X, Y)
    proba = model.predict_proba(X)
    assert proba.shape == (X.shape[0], len(LABELS))
    assert np.all(proba >= 0) and np.all(proba <= 1)


def test_separable_label_is_learned():
    X, Y = make_data()
    model = MfccBaseline(BaselineConfig(), LABELS).fit(X, Y)
    proba = model.predict_proba(X)
    assert ((proba[:, 0] >= 0.5).astype(int) == Y[:, 0]).mean() > 0.95


def test_degenerate_label_is_reported_not_crashed():
    X, Y = make_data()
    Y[:, 1] = 0  # no positive examples at all in training
    model = MfccBaseline(BaselineConfig(), LABELS).fit(X, Y)
    assert model.degenerate == {"b": 0}
    assert isinstance(model.classifiers[1], ConstantLabel)
    assert np.all(model.predict_proba(X)[:, 1] < 0.5)


def test_scaler_is_fitted_on_training_rows_only():
    X_train = np.zeros((10, 2))
    X_test = np.ones((10, 2)) * 100
    model = MfccBaseline(BaselineConfig(), ["a", "b"]).fit(X_train, np.zeros((10, 2), dtype=np.int8))
    assert np.allclose(model.scaler.mean_, 0.0)  # not influenced by X_test


def test_requires_fit_before_predict():
    model = MfccBaseline(BaselineConfig(), LABELS)
    with pytest.raises(RuntimeError):
        model.predict_proba(np.zeros((2, 6)))


def test_save_and_load_roundtrip(tmp_path):
    X, Y = make_data()
    model = MfccBaseline(BaselineConfig(class_weight="balanced"), LABELS).fit(X, Y)
    path = tmp_path / "baseline.pkl"
    model.save(path)
    restored = MfccBaseline.load(path)
    assert restored.labels == LABELS
    assert np.allclose(restored.predict_proba(X), model.predict_proba(X))


def test_mismatched_label_columns_raise():
    X, Y = make_data()
    with pytest.raises(ValueError):
        MfccBaseline(BaselineConfig(), LABELS).fit(X, Y[:, :2])
