"""Hyperspectral classification metrics."""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
)


def overall_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def per_class_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    acc = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        mask = y_true == c
        if mask.any():
            acc[c] = (y_pred[mask] == c).mean()
    return acc


def average_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> float:
    pca = per_class_accuracy(y_true, y_pred, num_classes)
    present = np.array(
        [(y_true == c).any() for c in range(num_classes)], dtype=bool
    )
    if not present.any():
        return 0.0
    return float(pca[present].mean())


def kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(cohen_kappa_score(y_true, y_pred))


def all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> Dict[str, float]:
    return {
        "oa": overall_accuracy(y_true, y_pred),
        "aa": average_accuracy(y_true, y_pred, num_classes),
        "kappa": kappa(y_true, y_pred),
    }


def confusion(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def soft_nll(y_soft: np.ndarray, logits: np.ndarray) -> float:
    """Mean NLL of logits against soft (probability distribution) labels."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True) + 1e-8)
    return float(-(y_soft * log_probs).sum(axis=1).mean())


def soft_ece(
    y_soft: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected calibration error against soft targets."""
    confidence = probs.max(axis=1)
    soft_acc = (y_soft * probs).sum(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidence)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidence >= lo) & (confidence < hi)
        if mask.any():
            ece += mask.sum() / n * abs(
                float(confidence[mask].mean()) - float(soft_acc[mask].mean())
            )
    return float(ece)
