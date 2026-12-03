# -*- coding: utf-8 -*-
"""
Evaluation Metrics

Confusion matrix analysis, sensitivity, specificity, and ROC approximation.
Thread-safe Agg rendering & arbitrary class count support.
"""

import os
import sys
import numpy as np
import seaborn as sns
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models'))
from CinsConMat import CinsRocRecPrec


def confusion_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_and_feature: str,
    confusions_dir: str,
    is_dl_model: bool = False,
    labels: list = None,
) -> np.ndarray:
    """Compute and visualize confusion matrix with sensitivity and specificity."""
    print(f"Confusion_Analysis is starting for {model_and_feature}")

    if is_dl_model and np.ndim(y_pred) > 1:
        y_pred = np.argmax(y_pred, axis=1)

    if labels is not None:
        cm = confusion_matrix(y_true, y_pred, labels=labels)
    else:
        cm = confusion_matrix(y_true, y_pred)

    row_sums = np.sum(cm, axis=1)
    sensitivity = np.divide(
        np.diag(cm),
        row_sums,
        out=np.zeros(cm.shape[0], dtype=float),
        where=row_sums > 0,
    )

    specificity = []
    for i in range(cm.shape[0]):
        true_negatives = np.sum(np.delete(np.delete(cm, i, axis=0), i, axis=1))
        false_positives = np.sum(cm[:, i]) - cm[i, i]
        denom = true_negatives + false_positives
        spec = float(true_negatives / denom) if denom > 0 else 0.0
        specificity.append(spec)

    for i in range(len(sensitivity)):
        print(f"Class {i}: Sensitivity = {sensitivity[i]:.4f}, Specificity = {specificity[i]:.4f}")

    os.makedirs(confusions_dir, exist_ok=True)
    np.savetxt(
        os.path.join(confusions_dir, f"{model_and_feature}.csv"),
        cm,
        fmt='%d;',
    )

    fig = Figure(figsize=(8, 6.5), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='d', cbar=False, ax=ax)
    ax.set_title(f'Confusion Matrix of {model_and_feature}')
    ax.set_xlabel('Predicted Labels')
    ax.set_ylabel('True Labels')
    fig.tight_layout()
    fig.savefig(os.path.join(confusions_dir, f"{model_and_feature}.png"))

    roc_fig = CinsRocRecPrec(cm)
    roc_fig.savefig(os.path.join(confusions_dir, f"ROC_{model_and_feature}.png"))
    return cm
