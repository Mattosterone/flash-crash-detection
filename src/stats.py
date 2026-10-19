"""
stats.py — Prevalence-aware evaluation statistics, bootstrap CIs, and alert budget analysis.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Public API
----------
prevalence_metrics(y, p, thr)
    Full prevalence-aware metric suite (E1).

block_bootstrap_diff(df_a, df_b, metric, block, n, seed)
    Paired block-bootstrap difference with 95% CI (E6 / PREREG rule 5).

delong_test(y, p1, p2)
    DeLong–DeLong–Clarke–Pearson AUC comparison test.

alert_budget(oof, alerts_per_day)
    Threshold, precision, recall per daily alert budget (E9).

precision_at_top(oof, frac)
    Precision among top-frac fraction of events by score (E9).

cost_curve(oof, ratios)
    Minimum-cost threshold at each FN/FP cost ratio (E9).
"""

import logging
from typing import Union

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from src.utils import setup_logging

logger = setup_logging(__name__)


# ======================================================================
# PREVALENCE-AWARE METRICS
# ======================================================================

def prevalence_metrics(
    y: np.ndarray,
    p: np.ndarray,
    thr: float,
) -> dict[str, float]:
    """Compute the full prevalence-aware metric suite for a binary classifier.

    All metrics that depend on prevalence are documented so they can be
    interpreted correctly across datasets with different class balances.

    Parameters
    ----------
    y : np.ndarray
        Binary ground-truth labels (0/1).
    p : np.ndarray
        Predicted probabilities for the positive class.
    thr : float
        Classification threshold applied to *p* to produce hard predictions.

    Returns
    -------
    dict[str, float]
        Keys: prevalence, roc_auc, pr_auc, pr_lift, nap, brier, bss,
              mcc, f1, f1_allpos, f2, precision, recall.
        Missing / degenerate cases return np.nan rather than raising.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    n_pos = y.sum()
    n = len(y)
    prev = float(n_pos) / n if n > 0 else 0.0

    y_pred = (p >= thr).astype(int)

    # --- threshold-free metrics ---
    try:
        roc_auc = roc_auc_score(y, p)
    except ValueError:
        roc_auc = float("nan")

    try:
        pr_auc = average_precision_score(y, p)
    except ValueError:
        pr_auc = float("nan")

    pr_lift = pr_auc / prev if prev > 0 else float("nan")

    # Normalised Average Precision: (AP − prevalence) / (1 − prevalence)
    # Range [0, 1]; 0 = random; 1 = perfect
    nap = (pr_auc - prev) / (1.0 - prev) if prev > 0 and prev < 1.0 else float("nan")

    brier = brier_score_loss(y, p)

    # Brier Skill Score: 1 − Brier / Brier_clim where Brier_clim = prev*(1−prev)
    brier_clim = prev * (1.0 - prev)
    bss = 1.0 - brier / brier_clim if brier_clim > 0 else float("nan")

    # --- threshold-dependent metrics ---
    with np.errstate(divide="ignore", invalid="ignore"):
        mcc = matthews_corrcoef(y, y_pred)
        f1 = f1_score(y, y_pred, zero_division=0)
        f2 = fbeta_score(y, y_pred, beta=2.0, zero_division=0)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)

    # F1 for an all-positive classifier: 2p / (1+p)
    f1_allpos = 2.0 * prev / (1.0 + prev) if prev > 0 else 0.0

    return {
        "prevalence": prev,
        "roc_auc":    roc_auc,
        "pr_auc":     pr_auc,
        "pr_lift":    pr_lift,
        "nap":        nap,
        "brier":      brier,
        "bss":        bss,
        "mcc":        mcc,
        "f1":         f1,
        "f1_allpos":  f1_allpos,
        "f2":         f2,
        "precision":  precision,
        "recall":     recall,
    }


# ======================================================================
# BLOCK BOOTSTRAP DIFFERENCE
# ======================================================================

def block_bootstrap_diff(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: str,
    block: str = "1D",
    n: int = config.BOOTSTRAP_N,
    seed: int = config.RANDOM_SEED,
) -> dict[str, float]:
    """Paired block-bootstrap difference: metric(b) − metric(a).

    Aligns df_a and df_b on common *event_time* values so that the
    bootstrap operates on the same set of events for both models.
    Blocks are formed by grouping event_times into calendar periods.

    Parameters
    ----------
    df_a : pd.DataFrame
        OOF frame for model A.  Must contain columns: event_time, y, proba,
        threshold.
    df_b : pd.DataFrame
        OOF frame for model B.  Same schema as df_a.
    metric : str
        Name of a key returned by :func:`prevalence_metrics`.
    block : str
        Pandas frequency string for block boundaries (default ``"1D"``).
    n : int
        Number of bootstrap replications.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict with keys mean_diff, ci_lower, ci_upper (95 %).
    """
    # Align on common events
    common = pd.Index(df_a["event_time"]).intersection(pd.Index(df_b["event_time"]))
    if len(common) == 0:
        logger.warning("block_bootstrap_diff: no common event_times between df_a and df_b")
        return {"mean_diff": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}

    a = df_a.set_index("event_time").loc[common].copy()
    b = df_b.set_index("event_time").loc[common].copy()

    # Build a list of blocks (groups of event_times sharing the same calendar period)
    block_labels = pd.Grouper(freq=block)
    periods = a.groupby(block_labels).apply(lambda g: g.index.tolist())
    blocks: list[list] = [v for v in periods.values if len(v) > 0]

    if len(blocks) == 0:
        return {"mean_diff": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}

    rng = np.random.default_rng(seed)

    def _metric_from_frame(frame_a: pd.DataFrame, frame_b: pd.DataFrame, met: str) -> float:
        # Use the stored threshold (mean across events as a proxy) or 0.5
        thr_a = float(frame_a["threshold"].median()) if "threshold" in frame_a.columns else 0.5
        thr_b = float(frame_b["threshold"].median()) if "threshold" in frame_b.columns else 0.5
        ma = prevalence_metrics(frame_a["y"].values, frame_a["proba"].values, thr_a)
        mb = prevalence_metrics(frame_b["y"].values, frame_b["proba"].values, thr_b)
        return mb[met] - ma[met]

    diffs: list[float] = []
    n_blocks = len(blocks)
    for _ in range(n):
        chosen_idx = rng.integers(0, n_blocks, size=n_blocks)
        sampled_times = [t for i in chosen_idx for t in blocks[i]]
        # Keep only times that exist in the aligned frame (duplicates allowed)
        valid_a = a.reindex(sampled_times).dropna(subset=["y", "proba"])
        valid_b = b.reindex(sampled_times).dropna(subset=["y", "proba"])
        if len(valid_a) == 0 or len(valid_b) == 0:
            continue
        d = _metric_from_frame(valid_a, valid_b, metric)
        if not np.isnan(d):
            diffs.append(d)

    if len(diffs) == 0:
        return {"mean_diff": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}

    arr = np.array(diffs)
    return {
        "mean_diff": float(np.mean(arr)),
        "ci_lower":  float(np.percentile(arr, 2.5)),
        "ci_upper":  float(np.percentile(arr, 97.5)),
    }


# ======================================================================
# DELONG TEST
# ======================================================================

def _auc_var_covar(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[float, float, float, float]:
    """Compute AUC variances and covariance via DeLong's structural components."""
    pos_mask = y == 1
    neg_mask = y == 0
    pos1, pos2 = p1[pos_mask], p2[pos_mask]
    neg1, neg2 = p1[neg_mask], p2[neg_mask]
    n1, n0 = len(pos1), len(neg1)

    def _psi(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # V10[i] = mean(1{pos[i] > neg} + 0.5*1{pos[i]==neg}) over neg
        v10 = np.array([(np.sum(pos[i] > neg) + 0.5 * np.sum(pos[i] == neg)) / n0 for i in range(n1)])
        v01 = np.array([(np.sum(neg[j] < pos) + 0.5 * np.sum(neg[j] == pos)) / n1 for j in range(n0)])
        return v10, v01

    v10_1, v01_1 = _psi(pos1, neg1)
    v10_2, v01_2 = _psi(pos2, neg2)

    theta1 = v10_1.mean()
    theta2 = v10_2.mean()

    s10 = np.cov(v10_1, v10_2, ddof=1)   # 2x2
    s01 = np.cov(v01_1, v01_2, ddof=1)

    var1  = s10[0, 0] / n1 + s01[0, 0] / n0
    var2  = s10[1, 1] / n1 + s01[1, 1] / n0
    cov12 = s10[0, 1] / n1 + s01[0, 1] / n0

    return theta1, theta2, var1, var2, cov12


def delong_test(
    y: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
) -> dict[str, float]:
    """DeLong–DeLong–Clarke–Pearson test comparing two paired AUC estimates.

    Tests H₀: AUC(p1) = AUC(p2) against H₁: AUC(p1) ≠ AUC(p2).

    Parameters
    ----------
    y  : np.ndarray  Binary ground-truth labels.
    p1 : np.ndarray  Predicted probabilities from model 1.
    p2 : np.ndarray  Predicted probabilities from model 2.

    Returns
    -------
    dict with keys: auc1, auc2, diff, z, p_value (two-sided).
    """
    y  = np.asarray(y,  dtype=int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    if y.sum() == 0 or (1 - y).sum() == 0:
        return {"auc1": float("nan"), "auc2": float("nan"),
                "diff": float("nan"), "z": float("nan"), "p_value": float("nan")}

    theta1, theta2, var1, var2, cov12 = _auc_var_covar(y, p1, p2)
    diff = theta1 - theta2
    var_diff = var1 + var2 - 2.0 * cov12

    if var_diff <= 0:
        logger.warning("delong_test: non-positive variance of AUC difference; returning nan")
        return {"auc1": theta1, "auc2": theta2, "diff": diff,
                "z": float("nan"), "p_value": float("nan")}

    z = diff / np.sqrt(var_diff)
    p_value = float(2.0 * sp_stats.norm.sf(abs(z)))

    return {"auc1": theta1, "auc2": theta2, "diff": diff, "z": z, "p_value": p_value}


# ======================================================================
# ALERT BUDGET ANALYSIS
# ======================================================================

def alert_budget(
    oof: pd.DataFrame,
    alerts_per_day: list[int] = None,
) -> pd.DataFrame:
    """Compute threshold, precision, and recall for each daily alert budget.

    Parameters
    ----------
    oof : pd.DataFrame
        OOF predictions with columns: event_time (datetime), y (int), proba (float).
    alerts_per_day : list[int]
        Target number of alerts per trading day.

    Returns
    -------
    pd.DataFrame with columns: alerts_per_day, threshold, precision, recall,
        n_predicted, n_actual, n_days.
    """
    if alerts_per_day is None:
        alerts_per_day = [1, 2, 5, 10]

    df = oof.copy()
    df["event_time"] = pd.to_datetime(df["event_time"])
    n_days = max(1, (df["event_time"].max() - df["event_time"].min()).days)

    rows = []
    sorted_df = df.sort_values("proba", ascending=False).reset_index(drop=True)

    for budget in alerts_per_day:
        max_alerts = int(budget * n_days)
        if max_alerts == 0:
            rows.append({"alerts_per_day": budget, "threshold": 1.0,
                         "precision": float("nan"), "recall": float("nan"),
                         "n_predicted": 0, "n_actual": int(df["y"].sum()), "n_days": n_days})
            continue

        top_k = sorted_df.head(max_alerts)
        thr = float(top_k["proba"].iloc[-1]) if len(top_k) > 0 else 1.0
        y_pred = (df["proba"] >= thr).astype(int)

        rows.append({
            "alerts_per_day": budget,
            "threshold":      thr,
            "precision":      precision_score(df["y"], y_pred, zero_division=0),
            "recall":         recall_score(df["y"], y_pred, zero_division=0),
            "n_predicted":    int(y_pred.sum()),
            "n_actual":       int(df["y"].sum()),
            "n_days":         n_days,
        })

    return pd.DataFrame(rows)


def precision_at_top(
    oof: pd.DataFrame,
    frac: float = 0.1,
) -> float:
    """Precision among the top *frac* fraction of events ranked by score.

    Parameters
    ----------
    oof : pd.DataFrame
        Must contain columns y (int) and proba (float).
    frac : float
        Fraction of events to consider (e.g. 0.1 = top 10%).

    Returns
    -------
    float  Precision in the top-frac bucket.
    """
    k = max(1, int(len(oof) * frac))
    top = oof.nlargest(k, "proba")
    return float(top["y"].mean())


def cost_curve(
    oof: pd.DataFrame,
    ratios: list[Union[int, float]] = None,
) -> pd.DataFrame:
    """Find the threshold that minimises expected cost at each FN/FP ratio.

    Cost = FP_cost * FP + FN_cost * FN, normalised so FP_cost = 1.
    The optimal threshold is found by scanning a grid of 200 candidates.

    Parameters
    ----------
    oof : pd.DataFrame
        Must contain columns y and proba.
    ratios : list
        FN/FP cost ratios to evaluate (default [1, 2, 5, 10]).

    Returns
    -------
    pd.DataFrame with columns: fn_fp_ratio, threshold, cost,
        precision, recall, n_predicted.
    """
    if ratios is None:
        ratios = [1, 2, 5, 10]

    y = oof["y"].values.astype(int)
    p = oof["proba"].values.astype(float)
    thresholds = np.linspace(0.0, 1.0, 200)

    rows = []
    for ratio in ratios:
        best_thr, best_cost = 0.5, np.inf
        for thr in thresholds:
            y_pred = (p >= thr).astype(int)
            fp = int(((y_pred == 1) & (y == 0)).sum())
            fn = int(((y_pred == 0) & (y == 1)).sum())
            cost = fp + ratio * fn
            if cost < best_cost:
                best_cost, best_thr = cost, thr

        y_pred_best = (p >= best_thr).astype(int)
        rows.append({
            "fn_fp_ratio":  ratio,
            "threshold":    best_thr,
            "cost":         best_cost,
            "precision":    precision_score(y, y_pred_best, zero_division=0),
            "recall":       recall_score(y, y_pred_best, zero_division=0),
            "n_predicted":  int(y_pred_best.sum()),
        })

    return pd.DataFrame(rows)
