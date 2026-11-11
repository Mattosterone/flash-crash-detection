"""
metrics.py — Prevalence-aware evaluation metrics (Task 3.2).

All metrics are computed from out-of-fold predictions.  None has access to
test-fold information during training.

Public API
----------
compute_metrics(y_true, y_prob, threshold)
    Returns a dict with 12 metrics.
    Raises ValueError if y_true is degenerate (all one class) or if y_prob
    contains NaN/inf.
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute all prevalence-aware classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0/1), shape (n,).
    y_prob : np.ndarray
        Predicted probabilities for class 1, shape (n,).
    threshold : float
        Decision threshold for binary predictions.  Default 0.5.

    Returns
    -------
    dict with keys:
        prevalence        : float — fraction of positive examples
        roc_auc           : float — ROC-AUC
        pr_auc            : float — PR-AUC (average precision)
        pr_auc_lift       : float — PR-AUC / prevalence
        normalized_ap     : float — (PR-AUC − prevalence) / (1 − prevalence)
        brier             : float — Brier score
        brier_skill_score : float — 1 − Brier / (prev·(1−prev))
        mcc               : float — Matthews Correlation Coefficient
        f1                : float — F1 at given threshold
        f1_all_positive   : float — F1 of predict-all-positive classifier
        precision         : float — precision at given threshold
        recall            : float — recall at given threshold

    Raises
    ------
    ValueError
        If y_true has only one class, or if y_prob contains NaN or inf.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if np.any(np.isnan(y_prob)) or np.any(np.isinf(y_prob)):
        raise ValueError("compute_metrics: y_prob contains NaN or inf.")

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    n     = len(y_true)

    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"compute_metrics: y_true must contain both classes. "
            f"Got n_pos={n_pos}, n_neg={n_neg}, n={n}."
        )

    prev  = float(n_pos) / float(n)
    y_pred = (y_prob >= threshold).astype(np.int32)

    # ── Rank-based ─────────────────────────────────────────────────────────
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc  = float(average_precision_score(y_true, y_prob))

    # PR-AUC / prevalence (lift over naive classifier)
    pr_auc_lift = pr_auc / prev

    # Normalised average precision: scales PR-AUC to [0,1] given prevalence
    # = 0 means no better than random; = 1 means perfect
    normalized_ap = (pr_auc - prev) / (1.0 - prev)

    # ── Calibration ────────────────────────────────────────────────────────
    brier     = float(brier_score_loss(y_true, y_prob))
    brier_ref = prev * (1.0 - prev)   # Brier of predict-always-prevalence
    brier_skill_score = 1.0 - brier / brier_ref

    # ── Threshold-based ────────────────────────────────────────────────────
    mcc       = float(matthews_corrcoef(y_true, y_pred))
    f1        = float(f1_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall    = float(recall_score(y_true, y_pred, zero_division=0))

    # F1 of predict-all-positive (reference for how hard the task is)
    f1_all_positive = float(
        f1_score(y_true, np.ones_like(y_pred), zero_division=0)
    )

    return {
        "prevalence":         prev,
        "roc_auc":            roc_auc,
        "pr_auc":             pr_auc,
        "pr_auc_lift":        pr_auc_lift,
        "normalized_ap":      normalized_ap,
        "brier":              brier,
        "brier_skill_score":  brier_skill_score,
        "mcc":                mcc,
        "f1":                 f1,
        "f1_all_positive":    f1_all_positive,
        "precision":          precision,
        "recall":             recall,
    }
