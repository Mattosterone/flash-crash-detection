"""
significance.py — Module: Statistical significance of model comparison (R2.1).
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Tests whether the AUC differences between selected model pairs are statistically
significant, using two complementary approaches:

  1. Block bootstrap (1 trading-day blocks, config.BOOTSTRAP_N resamples, fixed
     seed) for both ROC-AUC and PR-AUC differences.
  2. DeLong (1988) paired test for ROC-AUC (closed-form via structural components
     of the Mann-Whitney U-statistic).

Comparison pairs
----------------
  GRU vs XGBoost   — does the best DL model beat the best tree model?
  GRU vs LSTM      — is GRU better than the similar LSTM?
  Transformer vs GRU — does the new Transformer baseline outperform GRU?

Inputs (from PREDICTIONS_DIR)
------------------------------
  main_ml_xgboost.parquet
  main_dl_gru.parquet
  main_dl_lstm.parquet
  main_dl_transformer.parquet

Output
------
  outputs/<mode>/tables/significance_tests.csv
    columns: comparison, metric, obs_diff, ci_low_95, ci_high_95,
             p_boot, z_delong, p_delong

Public API
----------
run_significance(output_csv)
    Load OOF predictions, run all tests, save and return the results table.
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from src.utils import setup_logging

logger = setup_logging(__name__)

# ---------------------------------------------------------------------------
# Comparison pairs:
#   (model_a, model_b, display_label, experiment_a, experiment_b)
# obs_diff = AUC(model_a) − AUC(model_b)
# ---------------------------------------------------------------------------
COMPARISONS: list[tuple[str, str, str, str, str]] = [
    ("gru",         "xgboost",     "GRU vs XGBoost",    "main_dl", "main_ml"),
    ("gru",         "lstm",        "GRU vs LSTM",        "main_dl", "main_dl"),
    ("transformer", "gru",         "Transformer vs GRU", "main_dl", "main_dl"),
]


# ======================================================================
# DATA LOADING
# ======================================================================

def _load_oof(experiment: str, model: str) -> pd.DataFrame:
    """Load OOF prediction parquet; raise FileNotFoundError if missing.

    Parameters
    ----------
    experiment : str
        Experiment prefix, e.g. ``"main_ml"`` or ``"main_dl"``.
    model : str
        Model key, e.g. ``"xgboost"``, ``"gru"``.

    Returns
    -------
    pd.DataFrame
        Columns ``y_true`` (int) and ``y_prob`` (float); DatetimeIndex.
    """
    path = config.PREDICTIONS_DIR / f"{experiment}_{model}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"OOF predictions not found: {path}\n"
            f"Run phases 'models_ml' and 'models_dl' before 'significance'."
        )
    df = pd.read_parquet(path)
    return df[["y_true", "y_prob"]]


# ======================================================================
# DELONG TEST
# ======================================================================

def _placement_values(
    prob_pos: np.ndarray,
    prob_neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute DeLong structural components V₁₀ (per positive) and V₀₁ (per negative).

    Uses binary search for O(n log n) complexity.

    V₁₀[i] = P(prob_pos[i] > random_neg) + 0.5 * P(prob_pos[i] == random_neg)
    V₀₁[j] = P(random_pos > prob_neg[j]) + 0.5 * P(random_pos == prob_neg[j])

    Parameters
    ----------
    prob_pos : np.ndarray
        Predicted probabilities for positive-class events.
    prob_neg : np.ndarray
        Predicted probabilities for negative-class events.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (V10, V01) arrays of lengths n_pos and n_neg respectively.
    """
    neg_sorted = np.sort(prob_neg)
    lt = np.searchsorted(neg_sorted, prob_pos, side="left")
    lte = np.searchsorted(neg_sorted, prob_pos, side="right")
    V10 = (lt + 0.5 * (lte - lt)) / len(prob_neg)

    pos_sorted = np.sort(prob_pos)
    lt_p = np.searchsorted(pos_sorted, prob_neg, side="left")
    lte_p = np.searchsorted(pos_sorted, prob_neg, side="right")
    # positives > neg[j]: those with prob_pos > prob_neg[j] = n_pos - lte_p
    V01 = (len(prob_pos) - lte_p + 0.5 * (lte_p - lt_p)) / len(prob_pos)

    return V10, V01


def _delong_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
) -> tuple[float, float, float]:
    """DeLong (1988) paired ROC-AUC test.

    Tests H₀: AUC(A) = AUC(B) using the structural-components approach
    (Mann-Whitney U-statistic) for the variance of the AUC difference.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0/1).
    prob_a : np.ndarray
        Predicted probabilities for model A.
    prob_b : np.ndarray
        Predicted probabilities for model B.

    Returns
    -------
    tuple[float, float, float]
        (obs_diff, z_statistic, p_value_two_sided)
        z and p_value are NaN when the variance estimate is non-positive.
    """
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())

    if n_pos == 0 or n_neg == 0:
        raise ValueError("_delong_test: y_true must contain both classes.")

    V10_a, V01_a = _placement_values(prob_a[pos], prob_a[neg])
    V10_b, V01_b = _placement_values(prob_b[pos], prob_b[neg])

    auc_a = float(V10_a.mean())
    auc_b = float(V10_b.mean())
    obs_diff = auc_a - auc_b

    # Var(AUC_A − AUC_B) = Var(V10_A − V10_B) / n_pos + Var(V01_A − V01_B) / n_neg
    d10 = V10_a - V10_b
    d01 = V01_a - V01_b
    var_diff = float(np.var(d10, ddof=1)) / n_pos + float(np.var(d01, ddof=1)) / n_neg

    if var_diff <= 0.0:
        logger.warning(
            "_delong_test: non-positive variance (%.2e) — returning NaN z and p.",
            var_diff,
        )
        return obs_diff, float("nan"), float("nan")

    z = obs_diff / np.sqrt(var_diff)
    p_value = float(2.0 * stats.norm.sf(abs(z)))
    return obs_diff, float(z), p_value


# ======================================================================
# BLOCK BOOTSTRAP
# ======================================================================

def _block_bootstrap_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    event_times: pd.DatetimeIndex,
    metric: str,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Block-bootstrap (1 trading-day blocks) AUC-difference test.

    Resamples whole trading days with replacement to preserve intra-day
    autocorrelation in the event sequence.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0/1), aligned with prob_a / prob_b.
    prob_a : np.ndarray
        Predicted probabilities for model A.
    prob_b : np.ndarray
        Predicted probabilities for model B.
    event_times : pd.DatetimeIndex
        Timestamps of the events (used to form day-sized blocks).
    metric : str
        ``"roc_auc"`` or ``"pr_auc"``.
    n_boot : int
        Number of bootstrap resamples.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[float, float, float, float]
        (obs_diff, ci_low_95, ci_high_95, p_value)
        where obs_diff = AUC(A) − AUC(B) on the original data,
        CI is the percentile 95% interval from bootstrap samples, and
        p_value is computed by centering the bootstrap distribution at 0.
    """
    auc_fn = roc_auc_score if metric == "roc_auc" else average_precision_score
    obs_diff = float(auc_fn(y_true, prob_a) - auc_fn(y_true, prob_b))

    dates = np.array([t.date() for t in event_times])
    unique_dates = np.unique(dates)
    n_days = len(unique_dates)
    day_to_idx: dict = {d: np.where(dates == d)[0] for d in unique_dates}

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        sampled_days = rng.choice(unique_dates, size=n_days, replace=True)
        idx = np.concatenate([day_to_idx[d] for d in sampled_days])
        yb = y_true[idx]
        # Skip degenerate blocks (single class); keep obs_diff as placeholder
        if yb.sum() == 0 or yb.sum() == len(yb):
            boot_diffs[i] = obs_diff
            continue
        boot_diffs[i] = float(auc_fn(yb, prob_a[idx]) - auc_fn(yb, prob_b[idx]))

    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))

    # Bootstrap p-value: shift distribution to H₀ (centered at 0),
    # then p = P(|shifted| ≥ |obs_diff|).
    centered = boot_diffs - boot_diffs.mean()
    p_value = float(np.mean(np.abs(centered) >= np.abs(obs_diff)))

    return obs_diff, ci_low, ci_high, p_value


# ======================================================================
# ORCHESTRATOR
# ======================================================================

def run_significance(
    output_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Run block-bootstrap and DeLong tests for all comparison pairs.

    For each pair (model_a, model_b):
      - Loads OOF predictions and merges on common event timestamps.
      - Runs DeLong test for ROC-AUC.
      - Runs block bootstrap for ROC-AUC and PR-AUC.
      - Assembles one row per (comparison, metric) in the output table.

    Parameters
    ----------
    output_csv : Path, optional
        Where to write the CSV.  Defaults to
        ``config.TABLES_DIR / "significance_tests.csv"``.

    Returns
    -------
    pd.DataFrame
        Columns: comparison, metric, obs_diff, ci_low_95, ci_high_95,
                 p_boot, z_delong, p_delong.
        DeLong columns are None for PR-AUC rows (DeLong is ROC-AUC only).

    Raises
    ------
    FileNotFoundError
        If any required OOF prediction file is missing.
    RuntimeError
        If two models share no common events.
    """
    if output_csv is None:
        output_csv = config.TABLES_DIR / "significance_tests.csv"

    rows: list[dict] = []

    for model_a, model_b, label, exp_a, exp_b in COMPARISONS:
        logger.info("Loading predictions | %s", label)
        df_a = _load_oof(exp_a, model_a)
        df_b = _load_oof(exp_b, model_b)

        common_idx = df_a.index.intersection(df_b.index)
        if len(common_idx) == 0:
            raise RuntimeError(
                f"No common events between '{model_a}' ({exp_a}) and "
                f"'{model_b}' ({exp_b}) OOF predictions.  "
                "Ensure both models have been trained on the same dataset."
            )

        df_a = df_a.loc[common_idx]
        df_b = df_b.loc[common_idx]

        y_true = df_a["y_true"].values.astype(np.int32)
        prob_a = df_a["y_prob"].values.astype(np.float64)
        prob_b = df_b["y_prob"].values.astype(np.float64)
        event_times: pd.DatetimeIndex = common_idx  # type: ignore[assignment]

        logger.info(
            "%s | n=%d, pos=%d (%.1f%%), neg=%d",
            label,
            len(y_true),
            int(y_true.sum()),
            100.0 * y_true.mean(),
            int((y_true == 0).sum()),
        )

        # DeLong test (ROC-AUC only)
        delong_diff, z_delong, p_delong = _delong_test(y_true, prob_a, prob_b)

        # Block bootstrap for ROC-AUC and PR-AUC
        for metric in ("roc_auc", "pr_auc"):
            obs, ci_lo, ci_hi, p_boot = _block_bootstrap_diff(
                y_true,
                prob_a,
                prob_b,
                event_times,
                metric=metric,
                n_boot=config.BOOTSTRAP_N,
                seed=config.RANDOM_SEED,
            )

            is_roc = metric == "roc_auc"
            row: dict = {
                "comparison":  label,
                "metric":      metric,
                "obs_diff":    round(obs, 4),
                "ci_low_95":   round(ci_lo, 4),
                "ci_high_95":  round(ci_hi, 4),
                "p_boot":      round(p_boot, 4),
                "z_delong":    round(z_delong, 4) if is_roc else None,
                "p_delong":    round(p_delong, 4) if is_roc else None,
            }
            rows.append(row)

            delong_str = (
                f"  z_DeLong={z_delong:.4f}  p_DeLong={p_delong:.4f}"
                if is_roc else ""
            )
            logger.info(
                "%s | %-8s: diff=%+.4f  95%%CI=[%.4f, %.4f]  p_boot=%.4f%s",
                label,
                metric,
                obs,
                ci_lo,
                ci_hi,
                p_boot,
                delong_str,
            )

    result_df = pd.DataFrame(rows)

    result_df.to_csv(output_csv, index=False, encoding="utf-8")
    logger.info("Significance table saved -> %s", output_csv)

    return result_df


# ======================================================================
# ENTRY POINT — run from project root
# ======================================================================

if __name__ == "__main__":
    sys.path.insert(0, str(config.PROJECT_ROOT))

    from src.utils import set_reproducibility

    set_reproducibility(config.RANDOM_SEED)
    logger.info(
        "Phase: significance testing | RUN_MODE=%s  BOOTSTRAP_N=%d",
        config.RUN_MODE,
        config.BOOTSTRAP_N,
    )

    result = run_significance()

    print("\n" + "=" * 70)
    print("SIGNIFICANCE TESTS — Block Bootstrap + DeLong")
    print("=" * 70)
    print(result.to_string(index=False))
    print("=" * 70)
    print(f"\nSaved: {config.TABLES_DIR / 'significance_tests.csv'}")
