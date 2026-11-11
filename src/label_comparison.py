"""
label_comparison.py — Phase: label_comparison (Tasks 3.1–3.3).

Builds six label variants on the same CUSUM events, trains three tree models
(LightGBM, XGBoost, RF) for each variant under Purged-Embargo CV (no tuning,
fixed params from config), and runs:

  1. Prevalence-aware metric comparison  → label_comparison.csv
  2. Block-bootstrap significance tests  → label_bootstrap.csv
  3. External Y* target analysis         → ystar_rates.csv

Label variants (config.LABEL_VARIANTS):
  L0  Standard TBM 5.0σ
  L1  Adaptive primary λ 0.75/1.00/1.25, window=1440        ← proposed method
  L2  Adaptive as-submitted λ 0.4/1.0/0.2, window=100
  L3  Placebo of L1: regimes permuted by trading day
  L4  Adaptive lower-only: λ applied to SL barrier only
  L5  Prevalence-matched standard: k by bisection to match L1 rate

Inputs (from pipeline + features phases):
  data/processed/<mode>/df_clean.parquet
  data/processed/<mode>/cusum_events.parquet
  data/processed/<mode>/X_y_adaptive.parquet    (base feature matrix)

Outputs (outputs/<mode>/tables/):
  label_comparison.csv  — variant × model metrics
  label_bootstrap.csv   — block-bootstrap diffs (label-based and Y*-based)
  ystar_rates.csv       — Y* rates and model-vs-Y* evaluation

Public API
----------
run_label_comparison()
    Main orchestrator; called by run_all.py.
"""

import gc
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)

# Ensure project root on path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.cusum import compute_ewm_volatility
from src.labeling import _barrier_touch, apply_adaptive_tbm, apply_standard_tbm
from src.metrics import compute_metrics
from src.models_dl import create_dl_models, train_evaluate_dl, detect_device
from src.models_ml import create_ml_models, train_evaluate_ml
from src.purged_cv import PurgedEmbargoKFold
from src.sample_weights import compute_sample_weights
from src.utils import load_result, setup_logging, set_reproducibility

logger = setup_logging(__name__)

# Models trained for each label variant (no DL — fixed params, no tuning)
# NOTE: _MODEL_NAMES is kept for backward compatibility but run_label_comparison()
# uses config.LABEL_COMPARISON_ML_MODELS and config.LABEL_COMPARISON_DL_MODELS.
_MODEL_NAMES: list[str] = ["lgbm", "xgboost", "rf"]


# ======================================================================
# HELPERS — SIGMA60 AND Y* EXTERNAL TARGET
# ======================================================================

def _compute_sigma60(
    log_return: pd.Series,
    h: int,
    lookback_bars: int,
) -> pd.Series:
    """σ60_t = sqrt(H) × rolling std of log returns over past lookback_bars bars.

    Uses only past data (no lookahead).

    Parameters
    ----------
    log_return : pd.Series
        1-minute log returns aligned with the full bar index.
    h : int
        Horizon in bars (config.TBM_HORIZON_BARS = 60).
    lookback_bars : int
        Rolling window (config.YSTAR_LOOKBACK_BARS = 7200 = 5 trading days).

    Returns
    -------
    pd.Series
        σ60 at each bar timestamp; NaN where insufficient history.
    """
    sigma = (
        log_return
        .rolling(lookback_bars, min_periods=lookback_bars)
        .std()
    )
    return (sigma * np.sqrt(float(h))).rename("sigma60")


def _compute_ystar(
    close: pd.Series,
    low: pd.Series,
    sigma60: pd.Series,
    event_times: pd.DatetimeIndex,
    c: float,
    h: int,
) -> pd.Series:
    """Y*(c) = 1 if the minimum LOW over the next H bars ≤ close_t × (1 − c·σ60_t).

    Uses only past data for σ60 (no lookahead).  Events where σ60 is NaN or
    the forward window is unavailable are dropped.

    Parameters
    ----------
    close : pd.Series
        Close price series aligned with the full bar index.
    low : pd.Series
        Low price series aligned with the full bar index.
    sigma60 : pd.Series
        σ60 series from :func:`_compute_sigma60`.
    event_times : pd.DatetimeIndex
        CUSUM event timestamps at which to evaluate Y*.
    c : float
        Threshold multiplier (config.YSTAR_C_VALUES ∈ {2.0, 2.5, 3.0}).
    h : int
        Horizon in bars (config.TBM_HORIZON_BARS = 60).

    Returns
    -------
    pd.Series
        Binary Y*(c) values indexed by valid event timestamps.

    Raises
    ------
    RuntimeError
        If no valid events remain after filtering.
    """
    # Forward minimum low over the next H bars:
    # min_low_fwd[t] = min(low[t+1], ..., low[t+H])
    # Trick: shift(-H) then rolling(H).min() gives exactly this.
    #   low.shift(-H)[t] = low[t+H]
    #   rolling(H).min() at t = min(low.shift(-H)[t-H+1 : t+1])
    #                          = min(low[t+1], ..., low[t+H])  ✓
    min_low_fwd = (
        low.shift(-h)
        .rolling(h, min_periods=h)
        .min()
    )

    # Threshold price: close_t × (1 − c × σ60_t)
    threshold_price = close * (1.0 - c * sigma60)

    # Align to event timestamps
    min_low_at = min_low_fwd.reindex(event_times)
    thresh_at  = threshold_price.reindex(event_times)

    valid = min_low_at.notna() & thresh_at.notna()
    n_valid = int(valid.sum())

    if n_valid == 0:
        raise RuntimeError(
            f"_compute_ystar(c={c}): no valid events found after filtering. "
            "Ensure sigma60 lookback and forward horizon are within the data range."
        )

    ystar = (min_low_at[valid] <= thresh_at[valid]).astype(np.int32)
    ystar.name = f"ystar_c{c}"

    n_pos  = int(ystar.sum())
    logger.info(
        "Y*(c=%.1f): n=%d, positive_rate=%.4f",
        c, n_valid, n_pos / n_valid,
    )
    return ystar


# ======================================================================
# HELPERS — PLACEBO LABEL VARIANT (L3)
# ======================================================================

def _apply_placebo_tbm(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    adaptive_lambda: dict[str, float],
    adaptive_q: tuple[float, float],
    rank_window: int,
    scale: str,
    pt: float,
    sl: float,
    max_horizon: int,
    seed: int,
) -> pd.DataFrame:
    """Apply adaptive TBM with trading-day-permuted regime assignments (L3 placebo).

    Step 1: Compute the vol-rank-based regime for each valid CUSUM event using
            the same logic as apply_adaptive_tbm (L1 params).
    Step 2: Group events by trading day; shuffle the day-level regime pools
            (each original day's events get the regime pool from a randomly
            chosen other day, cycling if event counts differ).
    Step 3: Apply barriers with the permuted λ values using _barrier_touch.

    This breaks the temporal correlation between realized volatility rank and
    barrier width while preserving the overall regime proportions approximately.

    Parameters
    ----------
    close : pd.Series
        Close price series with DatetimeIndex.
    events : pd.DatetimeIndex
        CUSUM event timestamps.
    volatility : pd.Series
        EWM volatility series aligned with ``close``.
    adaptive_lambda : dict[str, float]
        Lambda multipliers per regime; keys "low", "normal", "high".
    adaptive_q : tuple[float, float]
        (q_low, q_high) percentile cuts.
    rank_window : int
        Rolling window (bars) for volatility percentile rank.
    scale : str
        "both" or "lower_only".
    pt : float
        Base profit-taking multiplier.
    sl : float
        Base stop-loss multiplier.
    max_horizon : int
        Maximum holding period in bars.
    seed : int
        Fixed seed for the day permutation.

    Returns
    -------
    pd.DataFrame
        Same schema as apply_adaptive_tbm output.

    Raises
    ------
    RuntimeError
        If no valid events remain after filtering.
    """
    q_low, q_high = adaptive_q
    close_idx  = close.index
    close_vals = close.values
    last_ts    = close_idx[-1]
    horizon_td = pd.Timedelta(minutes=max_horizon)

    vol_aligned = volatility.reindex(close_idx)
    vol_vals    = vol_aligned.values

    logger.info(
        "Placebo TBM: computing rolling percentile rank (window=%d) ...",
        rank_window,
    )
    rolling_rank = (
        vol_aligned
        .rolling(rank_window, min_periods=rank_window)
        .rank(pct=True)
    )
    rank_vals = rolling_rank.values
    del rolling_rank
    gc.collect()

    ts_to_pos: dict[pd.Timestamp, int] = {ts: i for i, ts in enumerate(close_idx)}

    # --- Step 1: Compute L1-style regime for each valid event ---
    event_list:   list[pd.Timestamp] = []
    event_regime: list[str]          = []

    for event_time in events:
        t1_ts = event_time + horizon_td
        if t1_ts > last_ts:
            continue
        pos = ts_to_pos.get(event_time)
        if pos is None:
            continue
        t1_pos = close_idx.searchsorted(t1_ts, side="right") - 1
        if t1_pos <= pos:
            continue
        sigma = vol_vals[pos]
        if np.isnan(sigma) or sigma == 0.0:
            continue
        rank = rank_vals[pos]
        if np.isnan(rank):
            continue

        if rank > q_high:
            regime = "high"
        elif rank < q_low:
            regime = "low"
        else:
            regime = "normal"

        event_list.append(event_time)
        event_regime.append(regime)

    if not event_list:
        raise RuntimeError(
            "_apply_placebo_tbm: no valid events after filtering. "
            "Check data range, rank_window, and horizon."
        )

    n_events = len(event_list)
    logger.info("Placebo TBM: %d valid events before regime permutation", n_events)

    # --- Step 2: Permute regime assignments by trading day ---
    event_dates = [t.date() for t in event_list]

    # Collect unique dates in first-appearance order
    seen: dict = {}
    unique_dates: list = []
    for d in event_dates:
        if d not in seen:
            seen[d] = True
            unique_dates.append(d)

    # Group event indices by date
    date_to_indices: dict[object, list[int]] = defaultdict(list)
    for i, d in enumerate(event_dates):
        date_to_indices[d].append(i)

    # Map each date to its regime pool
    date_to_pool: dict[object, list[str]] = {
        d: [event_regime[i] for i in idxs]
        for d, idxs in date_to_indices.items()
    }

    # Permute the date list
    dates_arr    = np.array(unique_dates)
    rng          = np.random.default_rng(seed)
    perm_indices = rng.permutation(len(dates_arr))
    shuffled     = dates_arr[perm_indices]

    # Assign placebo regimes: original day d gets shuffled day's pool
    placebo_regime: list[str] = ["normal"] * n_events
    for orig_date, shuff_date in zip(dates_arr, shuffled):
        orig_indices = date_to_indices[orig_date]
        perm_pool    = date_to_pool[shuff_date]
        n_pool       = len(perm_pool)
        for local_idx, ev_idx in enumerate(orig_indices):
            placebo_regime[ev_idx] = perm_pool[local_idx % n_pool]

    # Verify regime proportions are approximately preserved (log only)
    from collections import Counter
    orig_counts    = Counter(event_regime)
    placebo_counts = Counter(placebo_regime)
    for r in ("high", "normal", "low"):
        logger.debug(
            "Placebo regime %s: original=%.2f%%, permuted=%.2f%%",
            r,
            100.0 * orig_counts.get(r, 0) / n_events,
            100.0 * placebo_counts.get(r, 0) / n_events,
        )

    # --- Step 3: Apply barriers with permuted λ values ---
    rows: list[dict] = []

    for ev_idx, event_time in enumerate(event_list):
        pos    = ts_to_pos[event_time]
        t1_ts  = event_time + horizon_td
        t1_pos = close_idx.searchsorted(t1_ts, side="right") - 1

        sigma  = vol_vals[pos]
        c0     = close_vals[pos]
        regime = placebo_regime[ev_idx]
        lam    = adaptive_lambda[regime]

        if scale == "both":
            pt_adj = pt * lam
            sl_adj = sl * lam
        else:  # "lower_only"
            pt_adj = pt
            sl_adj = sl * lam

        upper = c0 * (1.0 + pt_adj * sigma)
        lower = c0 * (1.0 - sl_adj * sigma)

        touch_ts, label, barrier_type = _barrier_touch(
            close_vals, close_idx, pos, t1_pos, upper, lower
        )

        rows.append({
            "t1":           touch_ts,
            "trgt":         sigma,
            "bin":          label,
            "barrier_type": barrier_type,
            "regime":       regime,
            "pt_adj":       pt_adj,
            "sl_adj":       sl_adj,
        })

    labels = pd.DataFrame(rows, index=pd.DatetimeIndex(event_list))
    labels.index.name = "datetime"

    pos_rate = float(labels["bin"].mean())
    logger.info(
        "Placebo TBM: %d events -> %d labeled | crash=%.2f%% | "
        "regime shares: high=%.2f%%, normal=%.2f%%, low=%.2f%%",
        len(events),
        len(labels),
        100.0 * pos_rate,
        100.0 * placebo_counts.get("high", 0)   / n_events,
        100.0 * placebo_counts.get("normal", 0) / n_events,
        100.0 * placebo_counts.get("low", 0)    / n_events,
    )

    del rows, event_list, event_regime, placebo_regime
    gc.collect()

    return labels


# ======================================================================
# HELPERS — PREVALENCE-MATCHED STANDARD TBM (L5)
# ======================================================================

def _find_matched_k(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    target_rate: float,
    pt_base: float,
    sl_base: float,
    max_horizon: int,
    tol: float,
) -> float:
    """Find k such that standard TBM(pt=pt_base·k, sl=sl_base·k) ≈ target positive rate.

    Uses bisection.  f(k) = positive_rate(standard_tbm(k)) is monotonically
    decreasing in k (wider barriers → fewer crashes).

    Parameters
    ----------
    close : pd.Series
        Close price series.
    events : pd.DatetimeIndex
        CUSUM event timestamps.
    volatility : pd.Series
        EWM volatility.
    target_rate : float
        Target positive rate (from L1 labels).
    pt_base : float
        Base profit-taking multiplier (config.TBM_PROFIT_TAKING).
    sl_base : float
        Base stop-loss multiplier (config.TBM_STOP_LOSS).
    max_horizon : int
        Barrier horizon (config.TBM_HORIZON_BARS).
    tol : float
        Convergence tolerance in rate units (config.LABEL_MATCH_TOLERANCE = 0.0025).

    Returns
    -------
    float
        The k value that produces positive_rate ≈ target_rate.

    Raises
    ------
    RuntimeError
        If target_rate cannot be bracketed in [k_lo=0.01, k_hi=10.0].
    """
    def _eval(k: float) -> float:
        lbl = apply_standard_tbm(
            close, events, volatility,
            pt=pt_base * k,
            sl=sl_base * k,
            max_horizon=max_horizon,
        )
        return float(lbl["bin"].mean())

    k_lo, k_hi = 0.01, 10.0
    rate_lo = _eval(k_lo)
    rate_hi = _eval(k_hi)

    # f is decreasing: f(k_lo) must be >= target >= f(k_hi)
    if not (rate_lo >= target_rate >= rate_hi):
        raise RuntimeError(
            f"L5 bisection: cannot bracket target_rate={target_rate:.6f}. "
            f"rate(k={k_lo})={rate_lo:.6f}, rate(k={k_hi})={rate_hi:.6f}. "
            "Check that the target is achievable with the current barrier formula."
        )

    logger.info(
        "L5 bisection: target=%.6f, brackets [k=%.3f→rate=%.4f, k=%.3f→rate=%.4f]",
        target_rate, k_lo, rate_lo, k_hi, rate_hi,
    )

    k_mid = 0.5 * (k_lo + k_hi)
    for iteration in range(50):
        k_mid     = 0.5 * (k_lo + k_hi)
        rate_mid  = _eval(k_mid)
        diff      = abs(rate_mid - target_rate)

        logger.info(
            "L5 bisection iter=%d: k=%.6f → rate=%.6f | target=%.6f | |diff|=%.6f",
            iteration, k_mid, rate_mid, target_rate, diff,
        )

        if diff <= tol:
            logger.info("L5 bisection converged: k=%.6f (rate=%.6f)", k_mid, rate_mid)
            return k_mid

        # f is decreasing: if rate_mid > target → k still too small → widen: k_lo = k_mid
        if rate_mid > target_rate:
            k_lo = k_mid
        else:
            k_hi = k_mid

    logger.warning(
        "L5 bisection: max iterations reached. k=%.6f, rate=%.6f, target=%.6f",
        k_mid, rate_mid, target_rate,
    )
    return k_mid


# ======================================================================
# BUILD ALL LABEL VARIANTS
# ======================================================================

def build_label_variants(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    variant_ids: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build the requested label variants defined in config.LABEL_VARIANTS.

    Each variant produces a labeled DataFrame indexed by CUSUM event timestamps
    with columns: t1, trgt, bin, barrier_type, weight (and regime/pt_adj/sl_adj
    for adaptive variants).

    Parameters
    ----------
    close : pd.Series
        Close price series with DatetimeIndex.
    events : pd.DatetimeIndex
        CUSUM event timestamps.
    volatility : pd.Series
        EWM volatility (span=config.TBM_VOLATILITY_SPAN).
    variant_ids : list[str] or None
        Subset of LABEL_VARIANTS keys to build.  If None, all variants are built.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys are variant IDs (e.g. "L0"–"L5"); values are labeled DataFrames
        with a "weight" column appended.

    Raises
    ------
    ValueError
        If any requested variant ID is not in config.LABEL_VARIANTS.
    ValueError / RuntimeError
        On unrecognised variant type or failed bisection.
    """
    if variant_ids is None:
        variant_ids = list(config.LABEL_VARIANTS.keys())

    # Validate requested variants
    unknown = [v for v in variant_ids if v not in config.LABEL_VARIANTS]
    if unknown:
        raise ValueError(f"build_label_variants: unknown variant IDs: {unknown}")

    pt = config.TBM_PROFIT_TAKING
    sl = config.TBM_STOP_LOSS
    h  = config.TBM_HORIZON_BARS

    variants: dict[str, pd.DataFrame] = {}
    l1_labels: Optional[pd.DataFrame] = None   # needed by L5

    for variant_id in variant_ids:
        vcfg = config.LABEL_VARIANTS[variant_id]
        vtype = vcfg["type"]
        logger.info(
            "--- Building variant %s (%s) ---",
            variant_id, vcfg["name"],
        )

        if vtype == "standard":
            labels = apply_standard_tbm(
                close, events, volatility,
                pt=pt, sl=sl, max_horizon=h,
            )

        elif vtype == "adaptive":
            labels = apply_adaptive_tbm(
                close, events, volatility,
                pt=pt, sl=sl, max_horizon=h,
                adaptive_lambda=vcfg["lambda"],
                adaptive_q=config.ADAPTIVE_Q,
                rank_window=vcfg["rank_window"],
                scale=vcfg["scale"],
            )

        elif vtype == "placebo":
            labels = _apply_placebo_tbm(
                close, events, volatility,
                adaptive_lambda=vcfg["lambda"],
                adaptive_q=config.ADAPTIVE_Q,
                rank_window=vcfg["rank_window"],
                scale=vcfg["scale"],
                pt=pt, sl=sl, max_horizon=h,
                seed=vcfg["placebo_seed"],
            )

        elif vtype == "standard_matched":
            if l1_labels is None:
                raise RuntimeError(
                    "Variant L5 requires L1 to be computed first. "
                    "LABEL_VARIANTS dict must list L1 before L5."
                )
            target_rate = float(l1_labels["bin"].mean())
            logger.info("L5 target positive rate (from L1): %.6f", target_rate)
            k = _find_matched_k(
                close, events, volatility,
                target_rate=target_rate,
                pt_base=pt,
                sl_base=sl,
                max_horizon=h,
                tol=config.LABEL_MATCH_TOLERANCE,
            )
            logger.info(
                "L5 matched k=%.6f → pt=%.4f·σ, sl=%.4f·σ",
                k, pt * k, sl * k,
            )
            labels = apply_standard_tbm(
                close, events, volatility,
                pt=pt * k, sl=sl * k, max_horizon=h,
            )

        else:
            raise ValueError(
                f"Unknown variant type {vtype!r} for variant {variant_id}. "
                "Must be one of: standard, adaptive, placebo, standard_matched."
            )

        # Compute sample weights (uniqueness weighting)
        weights = compute_sample_weights(
            event_starts=labels.index,
            event_ends=labels["t1"],
            close_index=close.index,
        )
        labels["weight"] = weights

        pos_rate = float(labels["bin"].mean())
        logger.info(
            "Variant %s: n=%d, positive_rate=%.4f",
            variant_id, len(labels), pos_rate,
        )

        variants[variant_id] = labels

        if variant_id == "L1":
            l1_labels = labels   # save for L5 target

        gc.collect()

    return variants


# ======================================================================
# DATASET ALIGNMENT
# ======================================================================

def _build_variant_dataset(
    X_base: pd.DataFrame,
    labels: pd.DataFrame,
    variant_id: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Align the base feature matrix with this variant's labels.

    Parameters
    ----------
    X_base : pd.DataFrame
        Feature matrix for all CUSUM events (from X_y_adaptive.parquet).
    labels : pd.DataFrame
        Variant labels with columns: bin, t1, weight.
    variant_id : str
        Variant identifier (for log messages).

    Returns
    -------
    tuple (X, y, t1, weights)
        All aligned to the intersection of X_base and labels indices.

    Raises
    ------
    RuntimeError
        If >10 % of labeled events have no features in X_base, or if the
        intersection is empty.
    """
    common = X_base.index.intersection(labels.index)

    n_labels  = len(labels)
    n_missing = n_labels - len(common)
    if n_missing > 0:
        pct = 100.0 * n_missing / n_labels
        if pct > 10.0:
            raise RuntimeError(
                f"Variant {variant_id}: {pct:.1f}% of labeled events are missing "
                f"from X_base ({n_missing}/{n_labels}). "
                "Re-run the pipeline and features phases."
            )
        logger.warning(
            "Variant %s: %d events (%.1f%%) missing from X_base — excluded from training.",
            variant_id, n_missing, pct,
        )

    if len(common) == 0:
        raise RuntimeError(
            f"Variant {variant_id}: no events in common between labels and X_base."
        )

    X       = X_base.loc[common, config.FEATURE_NAMES].copy()
    y       = labels.loc[common, "bin"].copy()
    t1      = labels.loc[common, "t1"].copy()
    weights = labels.loc[common, "weight"].copy()

    logger.info(
        "Variant %s dataset: n=%d, pos_rate=%.4f",
        variant_id, len(X), float(y.mean()),
    )
    return X, y, t1, weights


# ======================================================================
# BOOTSTRAP HELPERS
# ======================================================================

def _metric_value(
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    metric: str,
) -> float:
    """Compute a single metric value.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0/1).
    prob : np.ndarray
        Predicted probabilities.
    threshold : float
        Decision threshold (used only for mcc).
    metric : str
        One of config.LABEL_BOOTSTRAP_METRICS.

    Returns
    -------
    float
        Metric value; NaN if computation fails.
    """
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, prob))

    if metric == "pr_auc":
        return float(average_precision_score(y_true, prob))

    if metric == "normalized_ap":
        prev  = float(y_true.mean())
        pr    = float(average_precision_score(y_true, prob))
        denom = 1.0 - prev
        return (pr - prev) / denom if denom > 0 else float("nan")

    if metric == "brier_skill_score":
        brier     = float(brier_score_loss(y_true, prob))
        prev      = float(y_true.mean())
        brier_ref = prev * (1.0 - prev)
        return 1.0 - brier / brier_ref if brier_ref > 0 else float("nan")

    if metric == "mcc":
        pred = (prob >= threshold).astype(np.int32)
        return float(matthews_corrcoef(y_true, pred))

    raise ValueError(f"_metric_value: unknown metric {metric!r}")


def _bootstrap_diff(
    y_true_a: np.ndarray,
    prob_a: np.ndarray,
    y_true_b: np.ndarray,
    prob_b: np.ndarray,
    threshold_a: float,
    threshold_b: float,
    event_times: pd.DatetimeIndex,
    metric: str,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Block-bootstrap (1 trading-day) metric-difference test.

    Resamples whole trading days with replacement to preserve intra-day
    autocorrelation.  obs_diff = metric(A) − metric(B).

    Parameters
    ----------
    y_true_a : np.ndarray
        True labels for model/variant A.
    prob_a : np.ndarray
        OOF probabilities from model/variant A.
    y_true_b : np.ndarray
        True labels for model/variant B.
    prob_b : np.ndarray
        OOF probabilities from model/variant B.
    threshold_a : float
        Decision threshold for A (from OOF file, median across folds).
    threshold_b : float
        Decision threshold for B.
    event_times : pd.DatetimeIndex
        Common event timestamps used to form day-blocks.
    metric : str
        One of config.LABEL_BOOTSTRAP_METRICS.
    n_boot : int
        Number of bootstrap resamples (config.BOOTSTRAP_N).
    seed : int
        Fixed random seed (config.RANDOM_SEED).

    Returns
    -------
    tuple (obs_diff, ci_low_95, ci_high_95, p_boot)
    """
    obs_a    = _metric_value(y_true_a, prob_a, threshold_a, metric)
    obs_b    = _metric_value(y_true_b, prob_b, threshold_b, metric)
    obs_diff = obs_a - obs_b

    dates        = np.array([t.date() for t in event_times])
    unique_dates = np.unique(dates)
    n_days       = len(unique_dates)
    day_to_idx   = {d: np.where(dates == d)[0] for d in unique_dates}

    rng        = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        sampled = rng.choice(unique_dates, size=n_days, replace=True)
        idx     = np.concatenate([day_to_idx[d] for d in sampled])

        yb_a = y_true_a[idx]
        yb_b = y_true_b[idx]

        # Skip degenerate bootstrap samples (single class in either)
        if (yb_a.sum() == 0 or yb_a.sum() == len(yb_a)
                or yb_b.sum() == 0 or yb_b.sum() == len(yb_b)):
            boot_diffs[i] = obs_diff
            continue

        boot_diffs[i] = (
            _metric_value(yb_a, prob_a[idx], threshold_a, metric)
            - _metric_value(yb_b, prob_b[idx], threshold_b, metric)
        )

    ci_lo    = float(np.percentile(boot_diffs, 2.5))
    ci_hi    = float(np.percentile(boot_diffs, 97.5))
    centered = boot_diffs - boot_diffs.mean()
    p_value  = float(np.mean(np.abs(centered) >= np.abs(obs_diff)))

    return obs_diff, ci_lo, ci_hi, p_value


# ======================================================================
# BOOTSTRAP ANALYSIS — LABEL-BASED AND Y*-BASED
# ======================================================================

def _load_oof_pair(
    var_a: str,
    var_b: str,
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Load OOF prediction files for two variants of the same model.

    Returns (oof_a, oof_b, common_index) where both DataFrames are
    restricted to events that appear in both OOF files.

    Raises
    ------
    FileNotFoundError
        If either prediction file is missing.
    RuntimeError
        If no common events exist.
    """
    path_a = config.PREDICTIONS_DIR / f"label_comparison_{var_a}_{model_name}.parquet"
    path_b = config.PREDICTIONS_DIR / f"label_comparison_{var_b}_{model_name}.parquet"

    for p in (path_a, path_b):
        if not p.exists():
            raise FileNotFoundError(
                f"OOF predictions not found: {p}\n"
                "Ensure label_comparison training completed successfully."
            )

    oof_a = pd.read_parquet(path_a)
    oof_b = pd.read_parquet(path_b)

    common = oof_a.index.intersection(oof_b.index)
    if len(common) == 0:
        raise RuntimeError(
            f"No common events between {var_a} and {var_b} for model {model_name}."
        )

    return oof_a.loc[common], oof_b.loc[common], common


def _run_bootstrap_analysis(model_names: list[str]) -> list[dict]:
    """Run block-bootstrap significance tests for all label-comparison pairs.

    Parameters
    ----------
    model_names : list[str]
        Model identifiers (e.g. ["lgbm", "xgboost", "rf"]).

    Returns
    -------
    list[dict]
        Rows for label_bootstrap.csv.
    """
    rows: list[dict] = []

    for var_a, var_b, pair_label in config.LABEL_BOOTSTRAP_PAIRS:
        for model_name in model_names:
            logger.info(
                "Bootstrap (label-based): %s | model=%s", pair_label, model_name
            )
            oof_a, oof_b, common = _load_oof_pair(var_a, var_b, model_name)

            y_true_a = oof_a["y_true"].values.astype(np.int32)
            y_true_b = oof_b["y_true"].values.astype(np.int32)
            prob_a   = oof_a["y_prob"].values.astype(np.float64)
            prob_b   = oof_b["y_prob"].values.astype(np.float64)
            thresh_a = float(oof_a["threshold"].median())
            thresh_b = float(oof_b["threshold"].median())

            logger.info(
                "%s | %s: n=%d, pos_A=%.3f, pos_B=%.3f",
                pair_label, model_name,
                len(common),
                float(y_true_a.mean()),
                float(y_true_b.mean()),
            )

            for metric in config.LABEL_BOOTSTRAP_METRICS:
                obs, ci_lo, ci_hi, p_boot = _bootstrap_diff(
                    y_true_a=y_true_a,
                    prob_a=prob_a,
                    y_true_b=y_true_b,
                    prob_b=prob_b,
                    threshold_a=thresh_a,
                    threshold_b=thresh_b,
                    event_times=common,
                    metric=metric,
                    n_boot=config.BOOTSTRAP_N,
                    seed=config.RANDOM_SEED,
                )
                rows.append({
                    "comparison":  pair_label,
                    "model":       model_name,
                    "metric":      metric,
                    "ystar_c":     None,
                    "obs_diff":    round(obs,    5),
                    "ci_low_95":   round(ci_lo,  5),
                    "ci_high_95":  round(ci_hi,  5),
                    "p_boot":      round(p_boot, 5),
                })
                logger.info(
                    "%s | %s | %s: diff=%+.5f [%.5f, %.5f] p=%.4f",
                    pair_label, model_name, metric, obs, ci_lo, ci_hi, p_boot,
                )

            del oof_a, oof_b
            gc.collect()

    return rows


# ======================================================================
# Y* ANALYSIS
# ======================================================================

def _run_ystar_analysis(
    close: pd.Series,
    low: pd.Series,
    sigma60: pd.Series,
    l1_events: pd.DatetimeIndex,
    model_names: list[str],
) -> tuple[list[dict], list[dict]]:
    """Compute Y* rates, evaluate variant predictions vs Y*, and run bootstrap diffs.

    Parameters
    ----------
    close : pd.Series
        Close price series.
    low : pd.Series
        Low price series.
    sigma60 : pd.Series
        Pre-computed σ60 series.
    l1_events : pd.DatetimeIndex
        L1 event timestamps (reference set for Y* evaluation).
    model_names : list[str]
        Model identifiers.

    Returns
    -------
    tuple (rate_rows, eval_rows)
        rate_rows : list[dict] — rows for ystar_rates.csv with columns:
            type, c, variant_id, model, n_events/n_common,
            positive_rate/ystar_prev, roc_auc_vs_ystar, mcc_vs_ystar,
            normalized_ap_vs_ystar.
        boot_rows : list[dict] — bootstrap diff rows (appended to label_bootstrap.csv).
    """
    rate_rows: list[dict] = []
    boot_rows: list[dict] = []

    variant_ids = list(config.LABEL_COMPARISON_VARIANTS)

    for c in config.YSTAR_C_VALUES:
        logger.info("--- Y*(c=%.1f) ---", c)

        # Compute Y*(c) at L1 events (reference set)
        ystar = _compute_ystar(close, low, sigma60, l1_events, c, config.TBM_HORIZON_BARS)
        ystar_prev = float(ystar.mean())

        # Row: Y* positive rate for this c
        rate_rows.append({
            "type":         "ystar_rate",
            "c":            c,
            "variant_id":   None,
            "model":        None,
            "n_events":     len(ystar),
            "n_common":     None,
            "positive_rate": ystar_prev,
            "ystar_prev":   ystar_prev,
            "roc_auc_vs_ystar":        None,
            "mcc_vs_ystar":            None,
            "normalized_ap_vs_ystar":  None,
        })

        # Evaluate each variant×model OOF probabilities against Y*(c)
        for variant_id in variant_ids:
            for model_name in model_names:
                oof_path = (
                    config.PREDICTIONS_DIR
                    / f"label_comparison_{variant_id}_{model_name}.parquet"
                )
                if not oof_path.exists():
                    raise FileNotFoundError(
                        f"Y* analysis: OOF not found: {oof_path}. "
                        "Ensure training completed for all variants."
                    )

                oof     = pd.read_parquet(oof_path)
                common  = oof.index.intersection(ystar.index)
                n_comm  = len(common)

                if n_comm < 10:
                    logger.warning(
                        "Y*(c=%.1f) eval: too few common events (%d) for "
                        "variant=%s model=%s — skipped.",
                        c, n_comm, variant_id, model_name,
                    )
                    continue

                oof_c   = oof.loc[common]
                ys_c    = ystar.loc[common].values.astype(np.int32)
                prob    = oof_c["y_prob"].values.astype(np.float64)
                thresh  = float(oof_c["threshold"].median())
                pred    = (prob >= thresh).astype(np.int32)

                n_pos = int(ys_c.sum())
                n_neg = len(ys_c) - n_pos
                if n_pos == 0 or n_neg == 0:
                    logger.warning(
                        "Y*(c=%.1f) degenerate at variant=%s model=%s "
                        "(n_pos=%d, n_neg=%d) — skipped.",
                        c, variant_id, model_name, n_pos, n_neg,
                    )
                    continue

                roc_vs  = float(roc_auc_score(ys_c, prob))
                ap_vs   = float(average_precision_score(ys_c, prob))
                prev_vs = float(ys_c.mean())
                norm_ap = (ap_vs - prev_vs) / (1.0 - prev_vs)
                mcc_vs  = float(matthews_corrcoef(ys_c, pred))

                logger.info(
                    "Y*(c=%.1f) | %s | %s: roc=%.4f norm_ap=%.4f mcc=%.4f",
                    c, variant_id, model_name, roc_vs, norm_ap, mcc_vs,
                )

                rate_rows.append({
                    "type":         "ystar_eval",
                    "c":            c,
                    "variant_id":   variant_id,
                    "model":        model_name,
                    "n_events":     None,
                    "n_common":     n_comm,
                    "positive_rate": None,
                    "ystar_prev":   prev_vs,
                    "roc_auc_vs_ystar":       round(roc_vs,  5),
                    "mcc_vs_ystar":           round(mcc_vs,  5),
                    "normalized_ap_vs_ystar": round(norm_ap, 5),
                })

                del oof, oof_c
                gc.collect()

        # Bootstrap diffs vs Y*(c) for the three comparison pairs
        for var_a, var_b, pair_label in config.LABEL_BOOTSTRAP_PAIRS:
            for model_name in model_names:
                logger.info(
                    "Bootstrap (Y* c=%.1f): %s | model=%s", c, pair_label, model_name
                )

                oof_a_path = (
                    config.PREDICTIONS_DIR
                    / f"label_comparison_{var_a}_{model_name}.parquet"
                )
                oof_b_path = (
                    config.PREDICTIONS_DIR
                    / f"label_comparison_{var_b}_{model_name}.parquet"
                )
                if not oof_a_path.exists() or not oof_b_path.exists():
                    raise FileNotFoundError(
                        f"Y* bootstrap: OOF not found for {var_a} or {var_b} "
                        f"model={model_name}."
                    )

                oof_a_full = pd.read_parquet(oof_a_path)
                oof_b_full = pd.read_parquet(oof_b_path)

                # Restrict to events where both OOF files and Y* are available
                common_ab  = oof_a_full.index.intersection(oof_b_full.index)
                common_aby = common_ab.intersection(ystar.index)

                if len(common_aby) < 10:
                    logger.warning(
                        "Y* bootstrap (c=%.1f) %s %s: too few common events (%d).",
                        c, pair_label, model_name, len(common_aby),
                    )
                    del oof_a_full, oof_b_full
                    gc.collect()
                    continue

                oof_a_c = oof_a_full.loc[common_aby]
                oof_b_c = oof_b_full.loc[common_aby]
                ys_c    = ystar.loc[common_aby].values.astype(np.int32)
                prob_a  = oof_a_c["y_prob"].values.astype(np.float64)
                prob_b  = oof_b_c["y_prob"].values.astype(np.float64)
                thresh_a = float(oof_a_c["threshold"].median())
                thresh_b = float(oof_b_c["threshold"].median())

                n_pos_ys = int(ys_c.sum())
                n_neg_ys = len(ys_c) - n_pos_ys
                if n_pos_ys == 0 or n_neg_ys == 0:
                    logger.warning(
                        "Y*(c=%.1f) bootstrap %s %s: degenerate Y* labels.",
                        c, pair_label, model_name,
                    )
                    del oof_a_full, oof_b_full, oof_a_c, oof_b_c
                    gc.collect()
                    continue

                for metric in config.LABEL_BOOTSTRAP_METRICS:
                    obs, ci_lo, ci_hi, p_boot = _bootstrap_diff(
                        y_true_a=ys_c,
                        prob_a=prob_a,
                        y_true_b=ys_c,       # same Y* target for both models
                        prob_b=prob_b,
                        threshold_a=thresh_a,
                        threshold_b=thresh_b,
                        event_times=common_aby,
                        metric=metric,
                        n_boot=config.BOOTSTRAP_N,
                        seed=config.RANDOM_SEED,
                    )
                    boot_rows.append({
                        "comparison": pair_label,
                        "model":      model_name,
                        "metric":     metric,
                        "ystar_c":    c,
                        "obs_diff":   round(obs,    5),
                        "ci_low_95":  round(ci_lo,  5),
                        "ci_high_95": round(ci_hi,  5),
                        "p_boot":     round(p_boot, 5),
                    })

                del oof_a_full, oof_b_full, oof_a_c, oof_b_c
                gc.collect()

        del ystar
        gc.collect()

    return rate_rows, boot_rows


# ======================================================================
# MAIN ORCHESTRATOR
# ======================================================================

def run_label_comparison() -> None:
    """Main orchestrator for the label_comparison phase.

    Loads data from pipeline + features phases, builds label variants,
    trains three tree models per variant (no tuning), computes metrics,
    runs bootstrap significance tests and Y* external validation, and
    saves three CSV tables.

    Raises
    ------
    FileNotFoundError
        If df_clean, cusum_events, or X_y_adaptive are missing.
    RuntimeError
        On any downstream computation failure (fail-loudly rule).
    """
    set_reproducibility(config.RANDOM_SEED)

    logger.info("=" * 60)
    logger.info(
        "Phase: label_comparison | RUN_MODE=%s | MARKET=%s",
        config.RUN_MODE, config.MARKET,
    )
    logger.info("=" * 60)

    # --- 1. Load bar-level data needed for barriers and Y* ---
    logger.info("Loading df_clean ...")
    df         = load_result("df_clean")
    close      = df["close"].copy()
    low        = df["low"].copy()
    log_return = df["log_return"].copy()
    del df
    gc.collect()

    # --- 2. Load CUSUM events ---
    logger.info("Loading cusum_events ...")
    events_df = load_result("cusum_events")
    events    = events_df.index
    del events_df
    gc.collect()

    # --- 3. Compute EWM volatility (for TBM barrier widths) ---
    logger.info(
        "Computing EWM volatility (span=%d) ...", config.TBM_VOLATILITY_SPAN
    )
    volatility = compute_ewm_volatility(log_return, span=config.TBM_VOLATILITY_SPAN)

    # --- 4. Compute σ60 for Y* external target ---
    logger.info(
        "Computing σ60 (H=%d, lookback=%d bars) ...",
        config.TBM_HORIZON_BARS, config.YSTAR_LOOKBACK_BARS,
    )
    sigma60 = _compute_sigma60(
        log_return,
        h=config.TBM_HORIZON_BARS,
        lookback_bars=config.YSTAR_LOOKBACK_BARS,
    )
    del log_return
    gc.collect()

    # --- 5. Load base feature matrix (from features phase) ---
    logger.info("Loading X_y_adaptive as base feature matrix ...")
    xy_adaptive = load_result("X_y_adaptive")
    X_base      = xy_adaptive[config.FEATURE_NAMES].copy()
    del xy_adaptive
    gc.collect()

    # --- 6. Build requested label variants ---
    active_variants = config.LABEL_COMPARISON_VARIANTS
    logger.info("Building label variants %s ...", active_variants)
    labels_dict = build_label_variants(close, events, volatility, variant_ids=active_variants)

    ml_model_names = config.LABEL_COMPARISON_ML_MODELS
    dl_model_names = config.LABEL_COMPARISON_DL_MODELS
    all_model_names = ml_model_names + dl_model_names

    logger.info(
        "Models: ML=%s  DL=%s", ml_model_names, dl_model_names
    )

    # --- 7. For each variant: build dataset, train models, compute metrics ---
    all_metrics_rows: list[dict] = []
    device = None  # will be set when first DL model is trained

    for variant_id, labels in labels_dict.items():
        vcfg         = config.LABEL_VARIANTS[variant_id]
        labeling_name = vcfg["name"]

        logger.info(
            "=== Variant %s (%s): n=%d, pos_rate=%.4f ===",
            variant_id, labeling_name, len(labels), float(labels["bin"].mean()),
        )

        X_v, y_v, t1_v, w_v = _build_variant_dataset(X_base, labels, variant_id)

        cv = PurgedEmbargoKFold(
            n_splits=config.CV_N_SPLITS,
            t1=t1_v,
            embargo_pct=config.CV_PCT_EMBARGO,
        )

        # Initial class ratio estimate (overridden per fold inside train_evaluate_ml)
        n_pos_v    = int((y_v == 1).sum())
        n_neg_v    = int((y_v == 0).sum())
        class_ratio = float(n_neg_v / max(1, n_pos_v))

        models = create_ml_models(class_ratio)

        for model_name in ml_model_names:
            logger.info(
                "  Training variant=%s model=%s (tune=False) ...",
                variant_id, model_name,
            )
            train_evaluate_ml(
                X=X_v,
                y=y_v,
                t1=t1_v,
                weights=w_v,
                model_name=model_name,
                model=models[model_name],
                cv=cv,
                tune=False,
                experiment=f"label_comparison_{variant_id}",
                labeling=labeling_name,
            )

            # Reload saved OOF and compute full metrics
            oof_path = (
                config.PREDICTIONS_DIR
                / f"label_comparison_{variant_id}_{model_name}.parquet"
            )
            oof         = pd.read_parquet(oof_path)
            median_thr  = float(oof["threshold"].median())

            m = compute_metrics(
                oof["y_true"].values,
                oof["y_prob"].values,
                threshold=median_thr,
            )
            m.update({
                "variant_id":   variant_id,
                "variant_name": labeling_name,
                "model":        model_name,
                "n_events":     len(oof),
            })
            all_metrics_rows.append(m)
            del oof
            gc.collect()

        # --- DL models (if any configured for this market) ---
        if dl_model_names:
            if device is None:
                device = detect_device()
            dl_model_configs = create_dl_models(input_size=config.N_FEATURES)
            for model_name in dl_model_names:
                if model_name not in dl_model_configs:
                    raise ValueError(
                        f"DL model '{model_name}' not in create_dl_models output. "
                        f"Available: {list(dl_model_configs.keys())}"
                    )
                logger.info(
                    "  Training variant=%s DL model=%s (tune=False) ...",
                    variant_id, model_name,
                )
                train_evaluate_dl(
                    X=X_v,
                    y=y_v,
                    t1=t1_v,
                    weights=w_v,
                    model_name=model_name,
                    model_cfg=dl_model_configs[model_name],
                    cv=cv,
                    device=device,
                    experiment=f"label_comparison_{variant_id}",
                    labeling=labeling_name,
                )
                oof_path = (
                    config.PREDICTIONS_DIR
                    / f"label_comparison_{variant_id}_{model_name}.parquet"
                )
                oof = pd.read_parquet(oof_path)
                median_thr = float(oof["threshold"].median())
                m = compute_metrics(
                    oof["y_true"].values,
                    oof["y_prob"].values,
                    threshold=median_thr,
                )
                m.update({
                    "variant_id":   variant_id,
                    "variant_name": labeling_name,
                    "model":        model_name,
                    "n_events":     len(oof),
                })
                all_metrics_rows.append(m)
                del oof
                gc.collect()

        del X_v, y_v, t1_v, w_v
        gc.collect()

    # --- 8. Save label_comparison.csv ---
    comp_df   = pd.DataFrame(all_metrics_rows)
    comp_path = config.TABLES_DIR / "label_comparison.csv"
    comp_df.to_csv(comp_path, index=False, encoding="utf-8")
    logger.info("Saved -> %s", comp_path)
    print(f"\nSaved: {comp_path}")

    # --- 9. Bootstrap significance tests (label-based) ---
    logger.info("Running label-based bootstrap analysis ...")
    boot_rows = _run_bootstrap_analysis(all_model_names)

    # --- 10. Y* external target analysis ---
    logger.info("Running Y* external target analysis ...")
    l1_events = labels_dict["L1"].index
    ystar_rows, ystar_boot_rows = _run_ystar_analysis(
        close, low, sigma60, l1_events, all_model_names
    )
    boot_rows.extend(ystar_boot_rows)

    # --- 11. Save label_bootstrap.csv ---
    boot_df   = pd.DataFrame(boot_rows)
    boot_path = config.TABLES_DIR / "label_bootstrap.csv"
    boot_df.to_csv(boot_path, index=False, encoding="utf-8")
    logger.info("Saved -> %s", boot_path)
    print(f"Saved: {boot_path}")

    # --- 12. Save ystar_rates.csv ---
    ystar_df   = pd.DataFrame(ystar_rows)
    ystar_path = config.TABLES_DIR / "ystar_rates.csv"
    ystar_df.to_csv(ystar_path, index=False, encoding="utf-8")
    logger.info("Saved -> %s", ystar_path)
    print(f"Saved: {ystar_path}")

    logger.info("=" * 60)
    logger.info("label_comparison phase complete.")
    logger.info("=" * 60)

    # Print summary table
    print("\n" + "=" * 72)
    print("LABEL COMPARISON SUMMARY")
    print("=" * 72)
    summary_cols = [
        "variant_id", "variant_name", "model",
        "n_events", "prevalence", "roc_auc", "normalized_ap",
        "brier_skill_score", "mcc",
    ]
    print(comp_df[summary_cols].to_string(index=False))
    print("=" * 72)


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run_label_comparison()
