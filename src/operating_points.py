"""
operating_points.py — Module 11: Operating points for monitoring tool (R3.6, R3.7).

For each main model (LightGBM, XGBoost, RF, LogReg, RNN, LSTM, GRU, Transformer)
the following operating points are computed from the saved OOF prediction parquets:

  alert-rate thresholds (1 / 2 / 5 / 10 alerts per trading day)
      Threshold calibrated on the training folds (all folds except the test fold).
      Applied to the test fold; precision, recall, and actual alerts/day reported.

  F2 threshold
      Threshold that maximises F2 (β=2, recall-weighted) on the training folds.
      Applied to the test fold.

  top-10 pct
      No threshold needed.  Take the top 10 % of test-fold scores; report precision.

  F1 threshold
      Stored in the parquet ``threshold`` column (chosen per fold in models_ml /
      models_dl).  Report expected alerts per day on the test fold at this threshold.

Outputs
-------
outputs/<mode>/tables/operating_points.csv
    Columns: model, operating_point, threshold, precision, recall, alerts_per_day,
             n_events_test, n_folds
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_score, recall_score

import config
from src.utils import setup_logging

logger = setup_logging(__name__)

# ======================================================================
# HELPERS
# ======================================================================

ALERT_TARGETS: list[int] = [1, 2, 5, 10]  # alerts per trading day


def _count_trading_days(timestamps: pd.DatetimeIndex) -> int:
    """Count distinct Mon–Fri dates in a timezone-aware timestamp index.

    Parameters
    ----------
    timestamps : pd.DatetimeIndex
        Event timestamps (tz-aware UTC recommended).

    Returns
    -------
    int
        Number of distinct weekday dates (EUR/USD trades Mon–Fri).
    """
    dates = timestamps.normalize().tz_localize(None)  # strip tz for date logic
    weekday_mask = dates.weekday < 5
    n = int(dates[weekday_mask].nunique())
    if n == 0:
        raise ValueError(
            f"No Mon–Fri trading days found in {len(timestamps)} timestamps "
            f"({timestamps.min()} – {timestamps.max()})"
        )
    return n


def _threshold_for_alert_rate(
    y_prob: np.ndarray,
    timestamps: pd.DatetimeIndex,
    target_per_day: float,
) -> float:
    """Return the threshold that gives ≈ target_per_day alerts per trading day.

    The threshold is chosen as the (target_n)-th highest probability value
    (1-indexed), where target_n = round(target_per_day × n_trading_days).
    Ties in y_prob may cause the actual rate to be slightly above the target.

    Parameters
    ----------
    y_prob : np.ndarray
        Predicted probabilities on the calibration set (training folds).
    timestamps : pd.DatetimeIndex
        Event timestamps for the calibration set (used to count trading days).
    target_per_day : float
        Desired mean number of alerts per trading day.

    Returns
    -------
    float
        Probability threshold.
    """
    n_days = _count_trading_days(timestamps)
    target_n = max(1, min(len(y_prob), round(target_per_day * n_days)))
    sorted_probs = np.sort(y_prob)[::-1]
    idx = min(target_n - 1, len(sorted_probs) - 1)
    return float(sorted_probs[idx])


def _f2_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_grid: int = 200,
) -> float:
    """Find the threshold that maximises F₂ (β=2) on the given data.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground truth.
    y_prob : np.ndarray
        Predicted probabilities.
    n_grid : int
        Number of candidate thresholds on a uniform grid.

    Returns
    -------
    float
        Best threshold (maximises F₂ on this data split).
    """
    lo, hi = float(y_prob.min()), float(y_prob.max())
    if lo >= hi:
        return 0.5  # degenerate: all probabilities equal
    thresholds = np.linspace(lo, hi, n_grid)
    best_t, best_f2 = thresholds[0], -1.0
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f2 = float(fbeta_score(y_true, y_pred, beta=2, zero_division=0))
        if f2 > best_f2:
            best_f2 = f2
            best_t = float(t)
    return best_t


# ======================================================================
# PER-MODEL COMPUTATION
# ======================================================================

def _operating_points_for_model(
    model_name: str,
    preds: pd.DataFrame,
) -> list[dict]:
    """Compute operating points for one model across all OOF folds.

    Parameters
    ----------
    model_name : str
        Display name of the model.
    preds : pd.DataFrame
        OOF predictions with columns: y_true, y_prob, threshold, fold;
        index: event_time (DatetimeIndex, tz-aware).

    Returns
    -------
    list of dict
        One dict per (operating_point, fold) combination.  Caller aggregates.
    """
    folds = sorted(preds["fold"].unique())
    if len(folds) < 2:
        raise ValueError(
            f"Model {model_name}: need at least 2 folds for leave-one-fold-out "
            f"threshold calibration; found {folds}."
        )

    rows: list[dict] = []

    for test_fold in folds:
        test_mask = preds["fold"] == test_fold
        train_mask = ~test_mask

        preds_test  = preds.loc[test_mask]
        preds_train = preds.loc[train_mask]

        y_true_test  = preds_test["y_true"].values.astype(int)
        y_prob_test  = preds_test["y_prob"].values.astype(float)
        y_true_train = preds_train["y_true"].values.astype(int)
        y_prob_train = preds_train["y_prob"].values.astype(float)

        ts_test  = preds_test.index   # DatetimeIndex
        ts_train = preds_train.index

        n_days_test  = _count_trading_days(ts_test)
        n_days_train = _count_trading_days(ts_train)
        n_test = len(preds_test)

        # ── 1. Alert-rate thresholds ──────────────────────────────────────
        for target in ALERT_TARGETS:
            t = _threshold_for_alert_rate(y_prob_train, ts_train, float(target))
            y_pred_test = (y_prob_test >= t).astype(int)
            n_alerts = int(y_pred_test.sum())
            prec = float(precision_score(y_true_test, y_pred_test, zero_division=0))
            rec  = float(recall_score(y_true_test, y_pred_test, zero_division=0))
            rows.append({
                "model":          model_name,
                "operating_point": f"{target}_per_day",
                "fold":           test_fold,
                "threshold":      t,
                "precision":      prec,
                "recall":         rec,
                "alerts_per_day": n_alerts / n_days_test,
                "n_events_test":  n_test,
            })

        # ── 2. F2 threshold ───────────────────────────────────────────────
        t_f2 = _f2_threshold(y_true_train, y_prob_train)
        y_pred_f2 = (y_prob_test >= t_f2).astype(int)
        n_alerts_f2 = int(y_pred_f2.sum())
        rows.append({
            "model":          model_name,
            "operating_point": "f2_max",
            "fold":           test_fold,
            "threshold":      t_f2,
            "precision":      float(precision_score(y_true_test, y_pred_f2, zero_division=0)),
            "recall":         float(recall_score(y_true_test, y_pred_f2, zero_division=0)),
            "alerts_per_day": n_alerts_f2 / n_days_test,
            "n_events_test":  n_test,
        })

        # ── 3. Top-10 % precision (threshold-free) ────────────────────────
        cutoff = float(np.percentile(y_prob_test, 90))
        top10_mask = y_prob_test >= cutoff
        prec_top10 = float(y_true_test[top10_mask].mean()) if top10_mask.any() else float("nan")
        n_top10 = int(top10_mask.sum())
        rows.append({
            "model":          model_name,
            "operating_point": "top_10pct",
            "fold":           test_fold,
            "threshold":      cutoff,
            "precision":      prec_top10,
            "recall":         float("nan"),   # not meaningful for a fixed-score cut
            "alerts_per_day": n_top10 / n_days_test,
            "n_events_test":  n_test,
        })

        # ── 4. F1 threshold → expected alerts/day ────────────────────────
        # The stored threshold was chosen per fold on training predictions
        # (OOF inner CV for ML, validation split for DL) — no leakage.
        t_f1 = float(preds_test["threshold"].iloc[0])  # constant within fold
        y_pred_f1 = (y_prob_test >= t_f1).astype(int)
        n_alerts_f1 = int(y_pred_f1.sum())
        rows.append({
            "model":          model_name,
            "operating_point": "f1_threshold",
            "fold":           test_fold,
            "threshold":      t_f1,
            "precision":      float(precision_score(y_true_test, y_pred_f1, zero_division=0)),
            "recall":         float(recall_score(y_true_test, y_pred_f1, zero_division=0)),
            "alerts_per_day": n_alerts_f1 / n_days_test,
            "n_events_test":  n_test,
        })

    return rows


# ======================================================================
# AGGREGATION
# ======================================================================

def _aggregate_operating_points(rows: list[dict]) -> pd.DataFrame:
    """Average per-fold rows into one row per (model, operating_point).

    Parameters
    ----------
    rows : list of dict
        Output of repeated calls to ``_operating_points_for_model``.

    Returns
    -------
    pd.DataFrame
        Columns: model, operating_point, threshold, precision, recall,
                 alerts_per_day, n_events_test, n_folds.
    """
    df = pd.DataFrame(rows)
    agg = (
        df.groupby(["model", "operating_point"], sort=False)
        .agg(
            threshold=("threshold",      "mean"),
            precision=("precision",      "mean"),
            recall=("recall",            "mean"),
            alerts_per_day=("alerts_per_day", "mean"),
            n_events_test=("n_events_test",   "sum"),
            n_folds=("fold",             "nunique"),
        )
        .reset_index()
    )
    # Round to 4 decimal places for readability
    for col in ("threshold", "precision", "recall", "alerts_per_day"):
        agg[col] = agg[col].round(4)
    return agg


# ======================================================================
# ORCHESTRATOR
# ======================================================================

def run_operating_points() -> None:
    """Load all main-model OOF parquets and compute operating points.

    Saves ``outputs/<mode>/tables/operating_points.csv``.
    Raises FileNotFoundError if no prediction parquets are found.
    Raises ValueError if any metric column contains NaN (excluding the recall
    column of the top_10pct row, which is intentionally NaN).
    """
    logger.info("=== Phase: Operating Points (R3.6, R3.7) ===")

    # Discover available OOF parquets for the 8 main models
    preds_dir = config.PREDICTIONS_DIR
    model_files: dict[str, Path] = {}
    for model_key, display in config.MODEL_DISPLAY_NAMES.items():
        for prefix in ("main_ml_", "main_dl_"):
            path = preds_dir / f"{prefix}{model_key}.parquet"
            if path.exists():
                model_files[display] = path
                break

    if not model_files:
        raise FileNotFoundError(
            f"No main-model OOF parquets found in {preds_dir}.\n"
            "Run models_ml and models_dl phases before operating_points."
        )

    logger.info("Found %d models: %s", len(model_files), list(model_files.keys()))

    all_rows: list[dict] = []
    for display, path in model_files.items():
        logger.info("Processing %s …", display)
        df = pd.read_parquet(path)

        # Ensure DatetimeIndex is tz-aware
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        rows = _operating_points_for_model(display, df)
        all_rows.extend(rows)
        logger.info("  %d fold-level rows generated", len(rows))

    if not all_rows:
        raise RuntimeError("No operating-point rows were generated.")

    result = _aggregate_operating_points(all_rows)

    # Sanity check: no NaN except recall on top_10pct
    nan_check = result.copy()
    top10_rows = nan_check["operating_point"] == "top_10pct"
    nan_check.loc[top10_rows, "recall"] = 0.0  # fill expected NaN temporarily
    nan_cols = nan_check[["threshold", "precision", "recall", "alerts_per_day"]].isnull().any()
    if nan_cols.any():
        raise ValueError(
            f"NaN values detected in operating_points columns: "
            f"{nan_cols[nan_cols].index.tolist()}"
        )

    out_path = config.TABLES_DIR / "operating_points.csv"
    result.to_csv(out_path, index=False, encoding="utf-8")

    n_models = result["model"].nunique()
    n_points = result["operating_point"].nunique()
    logger.info(
        "operating_points.csv saved: %d models × %d operating points = %d rows → %s",
        n_models, n_points, len(result), out_path,
    )

    # Print summary
    print("\nOperating Points Summary")
    print("=" * 70)
    print(result.to_string(index=False))
    print(f"\n  -> {out_path}")


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(config.PROJECT_ROOT))
    from src.utils import set_reproducibility
    set_reproducibility(config.RANDOM_SEED)
    logger.info(
        "Phase operating_points | RUN_MODE=%s | MARKET=%s",
        config.RUN_MODE, config.MARKET,
    )
    run_operating_points()
