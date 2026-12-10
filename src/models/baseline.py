"""Model A: MFCC features + one-vs-rest logistic regression.

One binary classifier per genre, trained on standardised MFCC summary statistics.
The scaler is fitted on the training split only -- fitting it before splitting is
the classic silent leak in this kind of pipeline.

Degenerate labels (a genre with zero or all positives in the training split) are
recorded instead of crashing scikit-learn, and reported by the caller.
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class BaselineConfig:
    C: float = 1.0
    class_weight: str | None = None  # None or "balanced"
    max_iter: int = 2000
    solver: str = "lbfgs"

    def to_dict(self) -> dict:
        return asdict(self)


class ConstantLabel:
    """Stand-in classifier for a label that has a single class in training."""

    def __init__(self, value: int) -> None:
        self.value = int(value)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = float(self.value)
        return np.column_stack([np.full(X.shape[0], 1.0 - p), np.full(X.shape[0], p)])


class MfccBaseline:
    """StandardScaler + independent logistic regression per label."""

    def __init__(self, cfg: BaselineConfig, labels: list[str]) -> None:
        self.cfg = cfg
        self.labels = list(labels)
        self.scaler = None
        self.classifiers: list = []
        self.degenerate: dict[str, int] = {}
        self.n_train_positives: dict[str, int] = {}

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "MfccBaseline":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y).astype(int)
        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but Y has {Y.shape[0]}")
        if Y.shape[1] != len(self.labels):
            raise ValueError(f"expected {len(self.labels)} label columns, got {Y.shape[1]}")

        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)

        self.classifiers = []
        self.degenerate = {}
        self.n_train_positives = {}
        for i, label in enumerate(self.labels):
            y = Y[:, i]
            positives = int(y.sum())
            self.n_train_positives[label] = positives
            if positives == 0 or positives == y.size:
                # Nothing to learn; remember the constant so predictions stay honest.
                self.degenerate[label] = 1 if positives else 0
                self.classifiers.append(ConstantLabel(1 if positives else 0))
                continue
            clf = LogisticRegression(
                C=self.cfg.C,
                class_weight=self.cfg.class_weight,
                max_iter=self.cfg.max_iter,
                solver=self.cfg.solver,
            )
            clf.fit(Xs, y)
            self.classifiers.append(clf)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("call fit() before predict_proba()")
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return np.column_stack([clf.predict_proba(Xs)[:, 1] for clf in self.classifiers])

    def artifacts(self) -> dict:
        return {
            "model": "mfcc_logistic_regression",
            "config": self.cfg.to_dict(),
            "labels": self.labels,
            "degenerate_labels": self.degenerate,
            "n_train_positives": self.n_train_positives,
            "scaler": self.scaler,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(
                {
                    "config": self.cfg.to_dict(),
                    "labels": self.labels,
                    "classifiers": self.classifiers,
                    "degenerate": self.degenerate,
                    "n_train_positives": self.n_train_positives,
                    "scaler": self.scaler,
                },
                fh,
            )

    @classmethod
    def load(cls, path: Path) -> "MfccBaseline":
        with Path(path).open("rb") as fh:
            blob = pickle.load(fh)
        model = cls(BaselineConfig(**blob["config"]), blob["labels"])
        model.classifiers = blob["classifiers"]
        model.degenerate = blob["degenerate"]
        model.n_train_positives = blob["n_train_positives"]
        model.scaler = blob["scaler"]
        return model
