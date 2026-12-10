"""Multi-label metrics, threshold selection, and paired bootstrap comparison.

Shared by `src.train` and `src.evaluate` so that training, validation, and the
final test evaluation always compute numbers the same way.

Conventions
-----------
* ``y_true`` is a binary matrix ``(n_tracks, n_labels)``.
* ``y_score`` holds sigmoid probabilities (or any score in [0, 1]).
* Thresholds are either a scalar or one value per label, and are *stored with the
  model*: the same thresholds are used at validation, test, and inference time.
* Macro F1 (``zero_division=0``) is the primary metric because every subgenre
  counts equally, and rare classes (Shoegaze, Progressive Rock) would otherwise
  be invisible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class EvalResult:
    """Everything we report for one model on one split."""

    labels: list[str]
    threshold: float | list[float]
    macro_f1: float
    micro_f1: float
    macro_ap: float
    micro_ap: float
    per_label: dict[str, dict[str, float]] = field(default_factory=dict)
    n_samples: int = 0
    n_empty_predictions: int = 0
    labels_per_track_true: float = 0.0
    labels_per_track_pred: float = 0.0

    def to_dict(self) -> dict:
        return {
            "labels": self.labels,
            "threshold": self.threshold,
            "macro_f1": self.macro_f1,
            "micro_f1": self.micro_f1,
            "macro_ap": self.macro_ap,
            "micro_ap": self.micro_ap,
            "per_label": self.per_label,
            "n_samples": self.n_samples,
            "n_empty_predictions": self.n_empty_predictions,
            "labels_per_track_true": self.labels_per_track_true,
            "labels_per_track_pred": self.labels_per_track_pred,
        }

    def markdown_table(self) -> str:
        lines = [
            f"macro F1 {self.macro_f1:.3f} | micro F1 {self.micro_f1:.3f} | "
            f"macro AP {self.macro_ap:.3f} | micro AP {self.micro_ap:.3f} | n={self.n_samples}",
            "",
            "| label | precision | recall | f1 | support |",
            "|---|---:|---:|---:|---:|",
        ]
        for label in self.labels:
            row = self.per_label[label]
            lines.append(
                f"| {label} | {row['precision']:.3f} | {row['recall']:.3f} | "
                f"{row['f1']:.3f} | {int(row['support'])} |"
            )
        return "\n".join(lines)


def _as_threshold_vector(thresholds: float | list[float] | np.ndarray, n_labels: int) -> np.ndarray:
    if np.isscalar(thresholds):
        return np.full(n_labels, float(thresholds))
    arr = np.asarray(thresholds, dtype=float).reshape(-1)
    if arr.size != n_labels:
        raise ValueError(f"expected {n_labels} thresholds, got {arr.size}")
    return arr


def binarize(y_score: np.ndarray, thresholds: float | list[float] | np.ndarray) -> np.ndarray:
    thr = _as_threshold_vector(thresholds, y_score.shape[1])
    return (y_score >= thr[None, :]).astype(np.int8)


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: float | list[float] | np.ndarray,
    labels: list[str],
) -> EvalResult:
    """Compute macro/micro F1, per-label P/R/F1/support, and average precision."""
    from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

    y_true = np.asarray(y_true).astype(np.int8)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_score.shape}")
    if y_true.shape[1] != len(labels):
        raise ValueError(f"expected {len(labels)} label columns, got {y_true.shape[1]}")

    y_pred = binarize(y_score, thresholds)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=list(range(len(labels)))
    )

    per_label = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": float(support[i]),
        }
        for i, label in enumerate(labels)
    }

    # Average precision needs both classes for a label; report the mean over the
    # labels that actually have positives, and say how many were skipped.
    ap_values = []
    for i in range(len(labels)):
        if y_true[:, i].sum() == 0:
            ap_values.append(float("nan"))
            continue
        ap_values.append(float(average_precision_score(y_true[:, i], y_score[:, i])))
    valid_ap = [v for v in ap_values if not np.isnan(v)]
    for i, label in enumerate(labels):
        per_label[label]["average_precision"] = ap_values[i]

    empty = int((y_pred.sum(axis=1) == 0).sum())
    return EvalResult(
        labels=list(labels),
        threshold=thresholds if np.isscalar(thresholds) else [float(t) for t in _as_threshold_vector(thresholds, len(labels))],
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        micro_f1=float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        macro_ap=float(np.mean(valid_ap)) if valid_ap else float("nan"),
        micro_ap=float(average_precision_score(y_true.ravel(), y_score.ravel())),
        per_label=per_label,
        n_samples=int(y_true.shape[0]),
        n_empty_predictions=empty,
        labels_per_track_true=float(y_true.sum(axis=1).mean()),
        labels_per_track_pred=float(y_pred.sum(axis=1).mean()),
    )


def select_global_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    grid: tuple[float, float, float] = (0.05, 0.95, 0.01),
) -> tuple[float, float]:
    """Pick the single threshold maximising macro F1 on **validation** data.

    Returns ``(threshold, macro_f1)``.  Never call this on the test set.
    """
    from sklearn.metrics import f1_score

    lo, hi, step = grid
    candidates = np.round(np.arange(lo, hi + 1e-9, step), 4)
    best_thr, best_f1 = 0.5, -1.0
    for thr in candidates:
        f1 = f1_score(y_true, (y_score >= thr).astype(np.int8), average="macro", zero_division=0)
        if f1 > best_f1 + 1e-12:
            best_thr, best_f1 = float(thr), float(f1)
    return best_thr, best_f1


def select_per_class_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    min_support: int = 30,
    grid: tuple[float, float, float] = (0.05, 0.95, 0.01),
) -> list[float]:
    """Per-label thresholds for labels with enough validation positives.

    Labels below ``min_support`` fall back to 0.5: fitting a threshold on a
    handful of positives is how people accidentally overfit validation.
    """
    from sklearn.metrics import f1_score

    lo, hi, step = grid
    candidates = np.round(np.arange(lo, hi + 1e-9, step), 4)
    thresholds: list[float] = []
    for i in range(y_true.shape[1]):
        column = y_true[:, i]
        if column.sum() < min_support:
            thresholds.append(0.5)
            continue
        best_thr, best_f1 = 0.5, -1.0
        for thr in candidates:
            f1 = f1_score(column, (y_score[:, i] >= thr).astype(np.int8), zero_division=0)
            if f1 > best_f1 + 1e-12:
                best_thr, best_f1 = float(thr), float(f1)
        thresholds.append(best_thr)
    return thresholds


def macro_f1_per_sample(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-track macro F1 over the labels that are positive in truth or prediction."""
    scores = np.zeros(y_true.shape[0], dtype=float)
    for i in range(y_true.shape[0]):
        tp = int(((y_true[i] == 1) & (y_pred[i] == 1)).sum())
        fp = int(((y_true[i] == 0) & (y_pred[i] == 1)).sum())
        fn = int(((y_true[i] == 1) & (y_pred[i] == 0)).sum())
        if tp == 0 and fp == 0 and fn == 0:
            scores[i] = 1.0
            continue
        denom = 2 * tp + fp + fn
        scores[i] = (2 * tp / denom) if denom else 1.0
    return scores


def paired_bootstrap_macro_f1(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    thr_a: float | list[float],
    thr_b: float | list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 441,
    groups: list[str] | None = None,
) -> dict:
    """Bootstrap the *corpus-level* macro F1 difference, matching the headline metric.

    ``paired_bootstrap`` averages a per-track F1, which weights a one-label track the
    same as an eight-label one and therefore does not answer "is the reported macro
    F1 different".  Here each resample recomputes the same macro F1 used in the
    results table, then we report the percentile interval and a two-sided p-value.
    When groups are supplied, a draw selects all tracks for that artist together.
    """
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    pred_a = binarize(score_a, thr_a)
    pred_b = binarize(score_b, thr_b)
    observed = float(
        f1_score(y_true, pred_b, average="macro", zero_division=0)
        - f1_score(y_true, pred_a, average="macro", zero_division=0)
    )

    n = y_true.shape[0]
    clusters: list[np.ndarray] = []
    if groups is not None:
        if len(groups) != n:
            raise ValueError("expected one bootstrap group per track")
        grouped: dict[str, list[int]] = {}
        for index, group in enumerate(groups):
            grouped.setdefault(group, []).append(index)
        clusters = [np.asarray(indices) for indices in grouped.values()]
    deltas = np.empty(n_resamples, dtype=float)
    for k in range(n_resamples):
        if clusters:
            draws = rng.integers(0, len(clusters), size=len(clusters))
            idx = np.concatenate([clusters[draw] for draw in draws])
        else:
            idx = rng.integers(0, n, size=n)
        deltas[k] = f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0) - f1_score(
            y_true[idx], pred_a[idx], average="macro", zero_division=0
        )
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_value = 2 * min(float((deltas <= 0).mean()), float((deltas >= 0).mean()))
    return {
        "statistic": "corpus-level macro F1 (B - A)",
        "difference": observed,
        "bootstrap_mean": float(deltas.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_value": min(1.0, p_value),
        "n_resamples": n_resamples,
        "resampling_unit": "artist" if groups is not None else "track",
        "n_resampling_units": len(clusters) if groups is not None else n,
        "macro_f1_a": float(f1_score(y_true, pred_a, average="macro", zero_division=0)),
        "macro_f1_b": float(f1_score(y_true, pred_b, average="macro", zero_division=0)),
    }


def paired_bootstrap(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    thr_a: float | list[float],
    thr_b: float | list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 441,
) -> dict:
    """Paired bootstrap over tracks for the macro-F1 difference B - A.

    The course requires a statement about which model is *significantly* better,
    so we report the bootstrap mean difference, a 95% percentile interval, and a
    two-sided p-value for "difference = 0".
    """
    rng = np.random.default_rng(seed)
    pred_a = binarize(score_a, thr_a)
    pred_b = binarize(score_b, thr_b)
    per_a = macro_f1_per_sample(y_true, pred_a)
    per_b = macro_f1_per_sample(y_true, pred_b)
    observed = float(per_b.mean() - per_a.mean())

    n = y_true.shape[0]
    deltas = np.empty(n_resamples, dtype=float)
    for k in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        deltas[k] = per_b[idx].mean() - per_a[idx].mean()
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_value = 2 * min(float((deltas <= 0).mean()), float((deltas >= 0).mean()))
    return {
        "difference": observed,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_value": min(1.0, p_value),
        "n_resamples": n_resamples,
        "per_track_mean_a": float(per_a.mean()),
        "per_track_mean_b": float(per_b.mean()),
    }
