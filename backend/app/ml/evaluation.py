"""Classification metrics, computed from real model outputs only."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 3) -> float:
    k = min(k, probs.shape[1])
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean(np.any(topk == y_true[:, None], axis=1)))


def evaluate_predictions(
    y_true: ArrayLike, probs: ArrayLike, snrs: ArrayLike, classes: list[str]
) -> dict:
    """Full evaluation report for a set of predictions."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    snrs = np.asarray(snrs, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] != y_true.shape[0] or probs.shape[1] != len(classes):
        raise ValueError("probs must have shape (n_samples, n_classes)")
    y_pred = probs.argmax(axis=1)
    labels = list(range(len(classes)))

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0
    )

    snr_values = sorted(int(s) for s in np.unique(snrs))
    snr_accuracy = []
    class_snr_accuracy = np.full((len(classes), len(snr_values)), np.nan)
    for j, s in enumerate(snr_values):
        m = snrs == s
        snr_accuracy.append({"snr_db": s, "n": int(m.sum()), "accuracy": float(np.mean(y_pred[m] == y_true[m]))})
        for c in labels:
            mc = m & (y_true == c)
            if mc.any():
                class_snr_accuracy[c, j] = float(np.mean(y_pred[mc] == c))

    return {
        "num_samples": int(y_true.size),
        "classes": classes,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top3_accuracy": top_k_accuracy(y_true, probs, 3),
        "macro": {"precision": float(macro[0]), "recall": float(macro[1]), "f1": float(macro[2])},
        "weighted": {"precision": float(weighted[0]), "recall": float(weighted[1]), "f1": float(weighted[2])},
        "per_class": [
            {
                "class": classes[c],
                "precision": float(prec[c]),
                "recall": float(rec[c]),
                "f1": float(f1[c]),
                "support": int(support[c]),
            }
            for c in labels
        ],
        "confusion_matrix": cm.tolist(),  # rows = true class, cols = predicted class
        "classification_report": report,
        "snr_values_db": snr_values,
        "snr_accuracy": snr_accuracy,
        "class_snr_accuracy": [[None if np.isnan(v) else float(v) for v in row] for row in class_snr_accuracy],
    }
