"""Module 3: shared multi-metric evaluation.

Every model in Lab 3 and Lab 4 is evaluated through this one module, on the
same locked test set, so the comparison tables are fair. Accuracy alone is
never reported: this returns accuracy, precision, recall, macro F1, ROC-AUC
(one-vs-rest, when probabilities are given), parameter count and mean
inference latency, plus the raw confusion matrix.
"""

import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_prob=None, num_classes=None):
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None and num_classes and num_classes > 2:
        try:
            metrics["roc_auc_ovr"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
        except ValueError:
            metrics["roc_auc_ovr"] = None
    return metrics


def measure_latency_ms(predict_fn, sample, repeats=50):
    """Mean single-sample inference latency in milliseconds."""
    predict_fn(sample)  # warm-up, not timed
    start = time.perf_counter()
    for _ in range(repeats):
        predict_fn(sample)
    return (time.perf_counter() - start) * 1000.0 / repeats


def count_params(model) -> int:
    return int(model.count_params())
