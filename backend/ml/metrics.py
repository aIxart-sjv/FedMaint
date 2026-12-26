"""Binary classification metrics, AP scoring, and validation threshold selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from backend.ml.datasets import TabularDataset
from backend.ml.model import FedMaintMLP

FIXED_THRESHOLD = 0.5
THRESHOLD_GRID: tuple[float, ...] = tuple(round(step * 0.01, 2) for step in range(1, 100))
ZERO_DIVISION_CONVENTION = (
    "precision=0.0 when TP+FP==0; recall=0.0 when TP+FN==0; "
    "f1=0.0 when precision+recall==0; average_precision=None for single-class labels. "
    "Every undefined metric is explicitly listed in undefined_metrics."
)


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    """Metrics for one binary score vector at a single threshold."""

    sample_count: int
    positive_count: int
    negative_count: int
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    average_precision: float | None
    undefined_metrics: list[str]
    zero_division_convention: str = ZERO_DIVISION_CONVENTION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_metrics_at_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> EvaluationMetrics:
    """Compute confusion counts, precision, recall, F1, accuracy, and AP (score >= threshold)."""
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    y_score = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError(
            f"Label and score lengths differ: {y_true.shape[0]} vs {y_score.shape[0]}."
        )
    if y_true.shape[0] == 0:
        raise ValueError("Cannot evaluate metrics on zero samples.")
    if not np.all(np.isin(y_true, (0, 1))):
        raise ValueError("Labels must be strictly binary (0 or 1).")
    if not np.all(np.isfinite(y_score)):
        raise ValueError("Scores contain non-finite values.")

    y_pred = (y_score >= threshold).astype(np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    sample_count = int(y_true.shape[0])
    positive_count = int(np.sum(y_true == 1))
    negative_count = sample_count - positive_count

    undefined: list[str] = []
    if tp + fp == 0:
        precision = 0.0
        undefined.append("precision")
    else:
        precision = tp / (tp + fp)

    if tp + fn == 0:
        recall = 0.0
        undefined.append("recall")
    else:
        recall = tp / (tp + fn)

    if precision + recall == 0.0:
        f1 = 0.0
        if "precision" in undefined or "recall" in undefined or tp == 0:
            undefined.append("f1")
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    accuracy = (tp + tn) / sample_count

    if positive_count == 0 or negative_count == 0:
        ap: float | None = None
        undefined.append("average_precision")
    else:
        ap_val = float(average_precision_score(y_true, y_score))
        ap = ap_val if np.isfinite(ap_val) else None
        if ap is None:
            undefined.append("average_precision")

    return EvaluationMetrics(
        sample_count=sample_count,
        positive_count=positive_count,
        negative_count=negative_count,
        threshold=float(threshold),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        accuracy=float(accuracy),
        average_precision=ap,
        undefined_metrics=undefined,
    )


def select_best_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    grid: tuple[float, ...] = THRESHOLD_GRID,
) -> float:
    """Choose threshold maximizing positive-class F1; tie-break by higher recall then threshold."""
    if not grid:
        raise ValueError("Threshold grid must be non-empty.")

    best_key = (-1.0, -1.0, -1.0)
    best_threshold = float(grid[0])
    for candidate in grid:
        metrics = compute_metrics_at_threshold(labels, scores, threshold=candidate)
        key = (metrics.f1, metrics.recall, float(candidate))
        if key > best_key:
            best_key = key
            best_threshold = float(candidate)
    return best_threshold


def score_features(model: FedMaintMLP, features: np.ndarray) -> np.ndarray:
    """Compute sigmoid failure scores in eval mode with inference_mode (no gradients)."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"Expected feature array of shape (n, 5), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Features contain non-finite values.")

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            inputs = torch.from_numpy(arr).to(device="cpu", dtype=torch.float32)
            logits = model(inputs)
            probs = torch.sigmoid(logits)
            scores = probs.to(device="cpu", dtype=torch.float32).numpy().copy()
    finally:
        if was_training:
            model.train()

    if not np.all(np.isfinite(scores)):
        raise ValueError("Model produced non-finite failure scores.")
    return scores


def evaluate_model(
    model: FedMaintMLP,
    dataset: TabularDataset,
    *,
    selected_threshold: float | None = None,
) -> tuple[float, EvaluationMetrics, EvaluationMetrics]:
    """Evaluate a model on a dataset, returning (threshold, at_selected, at_fixed_0_5)."""
    scores = score_features(model, dataset.features)
    chosen = (
        select_best_threshold(dataset.labels, scores)
        if selected_threshold is None
        else float(selected_threshold)
    )
    at_selected = compute_metrics_at_threshold(dataset.labels, scores, threshold=chosen)
    at_fixed = compute_metrics_at_threshold(dataset.labels, scores, threshold=FIXED_THRESHOLD)
    return chosen, at_selected, at_fixed


def evaluate_always_normal(dataset: TabularDataset) -> EvaluationMetrics:
    """Evaluate the constant-zero always-normal baseline on a dataset (stays negative)."""
    constant_scores = np.zeros(len(dataset), dtype=np.float32)
    return compute_metrics_at_threshold(
        dataset.labels,
        constant_scores,
        threshold=FIXED_THRESHOLD,
    )
