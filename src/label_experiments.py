"""
label_experiments.py — E1–E4: Label variant ablation experiments.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

E1 : Evaluate prevalence-aware metrics for each label variant (A0–A5).
E2 : Prevalence-matched standard (A5) + Y* validation target.
E3 : Full ablation A0–A5 (placebo, lower-only) with bootstrap vs A0 and A5.
E4 : Sensitivity grid — m × H one-at-a-time + factorial q × λ-set × window.

Each config in E4 is cached by an MD5 hash so a crashed job resumes.
Light mode runs only SMOKE["E4_GRID_CONFIGS"] factorial configs.

Public API
----------
compute_variant_labels(close, events, volatility, variant_id, variant_cfg)
    Generate labels for one LABEL_VARIANT.

run_label_experiments_e1_e3(df_clean, events, volatility, X, weights)
    Trains lgbm/xgboost/rf (fixed, no tuning) on each variant and evaluates.

run_e4_grid(df_clean, events, volatility, X, weights)
    Sensitivity grid with per-config caching.
"""

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import average_precision_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.labeling import apply_standard_tbm, apply_adaptive_tbm
from src.models_ml import _inner_oof_threshold, _compute_metrics, _optimize_threshold
from src.purged_cv import PurgedEmbargoKFold
from src.stats import prevalence_metrics, block_bootstrap_diff
from src.targets import y_star, find_barrier_for_rate
from src.utils import setup_logging

logger = setup_logging(__name__)


# ======================================================================
# HELPERS
# ======================================================================

def _align_ystar(ystar: pd.Series, event_times) -> pd.Series:
    """Reindex y_star to event_times, normalising timezone first.

    Parameters
    ----------
    ystar : pd.Series
        The Y* target series (may be tz-aware UTC).
    event_times : array-like
        Event timestamps to reindex to (may be tz-naive).

    Returns
    -------
    pd.Series
        y_star reindexed to event_times, NaN where no match.
    """
    idx = pd.DatetimeIndex(event_times)
    if ystar.index.tz is not None and idx.tz is None:
        idx = idx.tz_localize(ystar.index.tz)
    elif ystar.index.tz is None and idx.tz is not None:
        idx = idx.tz_localize(None)
    return ystar.reindex(idx)


# ======================================================================
# VARIANT LABEL COMPUTATION
# ======================================================================

def _compute_regime_ranks(
    volatility: pd.Series,
    rank_window: int,
) -> pd.Series:
    """Rolling percentile rank of volatility (past-only, no look-ahead)."""
    return volatility.rolling(rank_window, min_periods=rank_window).rank(pct=True)


def compute_variant_labels(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    variant_id: str,
    variant_cfg: dict,
    df_clean: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Generate labels for one LABEL_VARIANT.

    Parameters
    ----------
    close : pd.Series
        Close price series with DatetimeIndex (1-min bars).
    events : pd.DatetimeIndex
        CUSUM event timestamps.
    volatility : pd.Series
        EWM volatility series aligned with ``close``.
    variant_id : str
        One of ``"A0"``–``"A5"``.
    variant_cfg : dict
        Config dict from ``config.LABEL_VARIANTS[variant_id]``.
    df_clean : pd.DataFrame, optional
        Full OHLCV dataframe (required for A5 to access `low`).

    Returns
    -------
    pd.DataFrame
        Columns: bin (int), t1 (Timestamp), and any extra regime columns.
        Indexed by event_time.
    """
    mode = variant_cfg["mode"]
    base_pt = config.TBM_PROFIT_TAKING
    base_sl = config.TBM_STOP_LOSS
    horizon = config.TBM_HORIZON_BARS

    if mode == "standard":
        pt = variant_cfg.get("pt", base_pt)
        sl = variant_cfg.get("sl", base_sl)
        labels = apply_standard_tbm(close, events, volatility, pt=pt, sl=sl, max_horizon=horizon)
        logger.info(
            "Variant %s (standard): %d events, crash_rate=%.4f",
            variant_id, len(labels), labels["bin"].mean() if len(labels) > 0 else float("nan"),
        )
        return labels[["bin", "t1"]]

    elif mode == "adaptive":
        lam = variant_cfg["lambda"]
        q = variant_cfg["q"]
        rank_window = variant_cfg["rank_window"]
        scale_mode = variant_cfg.get("scale_mode", "both")

        high_factor = lam["high"]   # scale applied to pt/sl in high-vol
        low_factor  = lam["low"]    # scale applied to pt/sl in low-vol

        q_low_pct  = q[0] * 100.0  # e.g. 25.0
        q_high_pct = q[1] * 100.0  # e.g. 75.0

        if scale_mode == "both":
            labels = apply_adaptive_tbm(
                close=close,
                events=events,
                volatility=volatility,
                pt=base_pt,
                sl=base_sl,
                max_horizon=horizon,
                regime_window=rank_window,
                high_vol_pct=q_high_pct,
                low_vol_pct=q_low_pct,
                high_vol_factor=high_factor,
                low_vol_factor=low_factor,
            )
        else:
            # lower_only: only sl scales with regime; pt stays at base
            labels = apply_adaptive_tbm(
                close=close,
                events=events,
                volatility=volatility,
                pt=base_pt,
                sl=base_sl,
                max_horizon=horizon,
                regime_window=rank_window,
                high_vol_pct=q_high_pct,
                low_vol_pct=q_low_pct,
                high_vol_factor=1.0,      # pt unchanged
                low_vol_factor=1.0,       # pt unchanged
            )
            # Re-run with sl only scaled — we overwrite sl_adj
            # Simpler: use the standard apply but compute adjusted SL per event
            labels = _apply_lower_only_adaptive(
                close=close,
                events=events,
                volatility=volatility,
                base_pt=base_pt,
                base_sl=base_sl,
                horizon=horizon,
                rank_window=rank_window,
                q_low_pct=q_low_pct,
                q_high_pct=q_high_pct,
                lam=lam,
            )

        logger.info(
            "Variant %s (adaptive, scale_mode=%s): %d events, crash_rate=%.4f",
            variant_id, scale_mode, len(labels),
            labels["bin"].mean() if len(labels) > 0 else float("nan"),
        )
        return labels[["bin", "t1"]]

    elif mode == "placebo":
        # Same as A1 but regime assignments permuted in whole-day blocks
        lam = variant_cfg["lambda"]
        q = variant_cfg["q"]
        rank_window = variant_cfg["rank_window"]
        labels = _apply_placebo_adaptive(
            close=close,
            events=events,
            volatility=volatility,
            lam=lam,
            q=q,
            rank_window=rank_window,
            horizon=horizon,
            base_pt=base_pt,
            base_sl=base_sl,
        )
        logger.info(
            "Variant %s (placebo): %d events, crash_rate=%.4f",
            variant_id, len(labels),
            labels["bin"].mean() if len(labels) > 0 else float("nan"),
        )
        return labels[["bin", "t1"]]

    elif mode == "standard_prevalence_matched":
        # Find barrier k via bisection so positive rate ≈ A1 positive rate
        # First need A1 labels to get target rate
        a1_cfg = config.LABEL_VARIANTS["A1"]
        a1_labels = compute_variant_labels(close, events, volatility, "A1", a1_cfg)
        target_rate = float(a1_labels["bin"].mean())
        logger.info("A5 target rate (from A1): %.4f", target_rate)

        k = find_barrier_for_rate(
            df_clean=df_clean if df_clean is not None else pd.DataFrame({"close": close}),
            events=events,
            volatility=volatility,
            target_rate=target_rate,
        )
        labels = apply_standard_tbm(
            close=close, events=events, volatility=volatility,
            pt=k, sl=k, max_horizon=horizon,
        )
        actual_rate = float(labels["bin"].mean()) if len(labels) > 0 else float("nan")
        logger.info(
            "Variant A5 (prevalence-matched): k=%.4f, actual_rate=%.4f (target=%.4f)",
            k, actual_rate, target_rate,
        )
        return labels[["bin", "t1"]]

    else:
        raise ValueError(f"Unknown LABEL_VARIANT mode: {mode!r} for variant {variant_id!r}")


def _apply_lower_only_adaptive(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    base_pt: float,
    base_sl: float,
    horizon: int,
    rank_window: int,
    q_low_pct: float,
    q_high_pct: float,
    lam: dict,
) -> pd.DataFrame:
    """Apply adaptive TBM scaling only the lower (stop-loss) barrier."""
    from src.labeling import _barrier_touch

    close_idx = close.index
    close_vals = close.values
    last_ts = close_idx[-1]
    horizon_td = pd.Timedelta(minutes=horizon)
    ts_to_pos = {ts: i for i, ts in enumerate(close_idx)}

    vol_aligned = volatility.reindex(close_idx)
    rolling_rank = vol_aligned.rolling(rank_window, min_periods=rank_window).rank(pct=True)

    high_thr = q_high_pct / 100.0
    low_thr  = q_low_pct / 100.0

    rows = []
    for event_time in events:
        t1_ts = event_time + horizon_td
        if t1_ts > last_ts:
            continue
        ep = ts_to_pos.get(event_time)
        if ep is None:
            continue
        vol_t = float(vol_aligned.iloc[ep])
        if np.isnan(vol_t) or vol_t <= 0:
            continue
        rank_t = float(rolling_rank.iloc[ep])
        if np.isnan(rank_t):
            continue

        if rank_t >= high_thr:
            sl_factor = lam["high"]
        elif rank_t <= low_thr:
            sl_factor = lam["low"]
        else:
            sl_factor = lam["normal"]

        c_t = float(close_vals[ep])
        upper = c_t * (1.0 + base_pt * vol_t)
        lower = c_t * (1.0 - base_sl * sl_factor * vol_t)

        t1_pos = ts_to_pos.get(t1_ts)
        if t1_pos is None:
            end_pos = close_idx.searchsorted(t1_ts, side="right") - 1
            if end_pos <= ep:
                continue
            t1_pos = min(end_pos, len(close_idx) - 1)

        touch_ts, label, barrier_type = _barrier_touch(
            close_vals, close_idx, ep, t1_pos, upper, lower
        )
        rows.append({"t1": touch_ts, "bin": label, "barrier_type": barrier_type})

    return pd.DataFrame(rows, index=pd.DatetimeIndex(
        [e for e in events if ts_to_pos.get(e) is not None and
         (e + horizon_td) <= last_ts and
         not np.isnan(vol_aligned.get(e, float("nan"))) and
         vol_aligned.get(e, 0) > 0 and
         not np.isnan(rolling_rank.get(e, float("nan")))][:len(rows)]
    )) if rows else pd.DataFrame(columns=["t1", "bin", "barrier_type"])


def _apply_placebo_adaptive(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    lam: dict,
    q: tuple,
    rank_window: int,
    horizon: int,
    base_pt: float,
    base_sl: float,
) -> pd.DataFrame:
    """Apply A1 adaptive logic but with day-block permuted regime assignments."""
    from src.labeling import _barrier_touch

    close_idx = close.index
    close_vals = close.values
    last_ts = close_idx[-1]
    horizon_td = pd.Timedelta(minutes=horizon)
    ts_to_pos = {ts: i for i, ts in enumerate(close_idx)}

    vol_aligned = volatility.reindex(close_idx)
    rolling_rank = vol_aligned.rolling(rank_window, min_periods=rank_window).rank(pct=True)
    rank_vals = rolling_rank.values

    high_thr = q[1]
    low_thr  = q[0]

    # Step 1: determine actual regime for each event
    valid_events = []
    regimes = []
    positions = []

    for event_time in events:
        t1_ts = event_time + horizon_td
        if t1_ts > last_ts:
            continue
        ep = ts_to_pos.get(event_time)
        if ep is None:
            continue
        vol_t = float(vol_aligned.iloc[ep])
        if np.isnan(vol_t) or vol_t <= 0:
            continue
        rank_t = float(rank_vals[ep])
        if np.isnan(rank_t):
            continue
        if rank_t >= high_thr:
            regime = "high"
        elif rank_t <= low_thr:
            regime = "low"
        else:
            regime = "normal"
        valid_events.append(event_time)
        regimes.append(regime)
        positions.append(ep)

    if not valid_events:
        return pd.DataFrame(columns=["t1", "bin", "barrier_type"])

    # Step 2: permute regime assignments in whole-day blocks
    events_series = pd.Series(regimes, index=pd.DatetimeIndex(valid_events))
    day_groups = events_series.groupby(events_series.index.date).apply(list)
    day_blocks = list(day_groups.values)

    rng = np.random.default_rng(config.RANDOM_SEED)
    perm_idx = rng.permutation(len(day_blocks))
    permuted_blocks = [day_blocks[i] for i in perm_idx]

    # Flatten back to event order
    permuted_regimes = []
    for block in permuted_blocks:
        permuted_regimes.extend(block)

    # Pad/truncate to match valid_events length
    n = len(valid_events)
    if len(permuted_regimes) > n:
        permuted_regimes = permuted_regimes[:n]
    elif len(permuted_regimes) < n:
        permuted_regimes.extend(regimes[len(permuted_regimes):])

    # Step 3: apply barriers with permuted regimes
    rows = []
    used_events = []

    for event_time, regime, ep in zip(valid_events, permuted_regimes, positions):
        factor = lam[regime]
        vol_t = float(vol_aligned.iloc[ep])
        c_t = float(close_vals[ep])
        upper = c_t * (1.0 + base_pt * factor * vol_t)
        lower = c_t * (1.0 - base_sl * factor * vol_t)

        t1_ts = event_time + horizon_td
        t1_pos = ts_to_pos.get(t1_ts)
        if t1_pos is None:
            end_pos = close_idx.searchsorted(t1_ts, side="right") - 1
            if end_pos <= ep:
                continue
            t1_pos = min(end_pos, len(close_idx) - 1)

        touch_ts, label, barrier_type = _barrier_touch(
            close_vals, close_idx, ep, t1_pos, upper, lower
        )
        rows.append({"t1": touch_ts, "bin": label, "barrier_type": barrier_type})
        used_events.append(event_time)

    if not rows:
        return pd.DataFrame(columns=["t1", "bin", "barrier_type"])

    result = pd.DataFrame(rows, index=pd.DatetimeIndex(used_events))
    result.index.name = "event_time"
    return result


# ======================================================================
# SIMPLE CV TRAINING (fixed params, no tuning)
# ======================================================================

def _train_fixed_cv(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    weights: pd.Series,
    model_name: str,
    model: Any,
    cv: PurgedEmbargoKFold,
    label_variant: str,
) -> dict:
    """Train one model under purged CV with fixed params (no RandomizedSearchCV).

    Returns dict with fold_metrics, mean_metrics, std_metrics,
    oof_df (full OOF), model_name.
    """
    X_arr = X.values.astype(np.float32)
    y_arr = y.values
    w_arr = weights.values

    fold_metrics = []
    oof_records = []

    for fold_num, (train_idx, test_idx) in enumerate(cv.split(X), start=1):
        X_tr, X_te = X_arr[train_idx], X_arr[test_idx]
        y_tr, y_te = y_arr[train_idx], y_arr[test_idx]
        w_tr = w_arr[train_idx]

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        fold_model = clone(model)
        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        fold_ratio = n_neg / n_pos if n_pos > 0 else 1.0
        if model_name == "xgboost":
            fold_model.set_params(scale_pos_weight=fold_ratio)

        fold_model.fit(X_tr_sc, y_tr, sample_weight=w_tr)

        opt_threshold, _oof_p, _oof_y = _inner_oof_threshold(
            model=fold_model,
            model_name=model_name,
            X_tr_sc=X_tr_sc,
            y_tr=y_tr,
            t1_train=t1.iloc[train_idx],
            fold_ratio=fold_ratio,
        )

        proba_test = fold_model.predict_proba(X_te_sc)[:, 1]
        pred_test = (proba_test >= opt_threshold).astype(int)
        metrics = _compute_metrics(y_te, pred_test, proba_test)
        metrics["fold"] = fold_num
        metrics["threshold"] = opt_threshold
        fold_metrics.append(metrics)

        test_index = X.index[test_idx]
        for ts, p, pr, yi in zip(test_index, proba_test, pred_test, y_te):
            oof_records.append({
                "event_time": ts,
                "fold": fold_num,
                "y": int(yi),
                "proba": float(p),
                "threshold": float(opt_threshold),
                "model": model_name,
                "label_variant": label_variant,
                "run_mode": config.RUN_MODE,
            })

        del X_tr, X_te, X_tr_sc, X_te_sc, proba_test
        gc.collect()

    metric_keys = config.EVAL_METRICS
    mean_metrics = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in metric_keys}
    std_metrics  = {k: float(np.std( [fm[k] for fm in fold_metrics], ddof=1)) for k in metric_keys}

    oof_df = pd.DataFrame(oof_records).set_index("event_time")

    return {
        "fold_metrics":  fold_metrics,
        "mean_metrics":  mean_metrics,
        "std_metrics":   std_metrics,
        "oof_df":        oof_df,
        "model_name":    model_name,
    }


def _make_models() -> dict[str, Any]:
    """Return fixed-param (no tuning) ML models."""
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier

    xgb_params = {k: v for k, v in config.XGBOOST_PARAMS.items()
                  if k != "use_label_encoder"}
    return {
        "lgbm":    LGBMClassifier(**config.LGBM_PARAMS),
        "xgboost": XGBClassifier(**xgb_params),
        "rf":      RandomForestClassifier(**config.RF_PARAMS),
    }


# ======================================================================
# Y* PRIMARY C SELECTION (PREREG.md item 2)
# ======================================================================

def _select_primary_c(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
) -> float:
    """Select the primary Y* threshold c per PREREG.md item 2.

    Rule: primary c = smallest c in YSTAR_C_VALUES whose EURUSD positive
    rate <= YSTAR_RATE_THRESHOLD (30%).  For non-EURUSD markets, read the
    primary c from the EURUSD experiments directory; fall back to computing
    locally if that file is missing.

    Saves:
        experiments/ystar_rates.csv — columns: market, c, positive_rate
        experiments/ystar_primary_c.json — {"primary_c": ..., "market": "..."}

    Parameters
    ----------
    df_clean : pd.DataFrame
        Full OHLCV dataframe (DatetimeIndex, columns include log_return, low, close).
    events : pd.DatetimeIndex
        CUSUM-detected event timestamps.

    Returns
    -------
    float  The chosen primary c value.
    """
    c_values = config.YSTAR_C_VALUES
    rates_path = config.EXPERIMENTS_DIR / "ystar_rates.csv"
    primary_c_path = config.EXPERIMENTS_DIR / "ystar_primary_c.json"

    # For non-EURUSD markets: try reading primary_c from EURUSD output first.
    if config.MARKET != "EURUSD":
        eurusd_pc_path = (
            config.PROJECT_ROOT / "results"
            / f"revision_{config.RUN_MODE}" / "EURUSD"
            / "experiments" / "ystar_primary_c.json"
        )
        if eurusd_pc_path.exists():
            try:
                d = json.loads(eurusd_pc_path.read_text())
                primary_c = float(d["primary_c"])
                logger.info(
                    "Primary c read from EURUSD result: c=%.1f", primary_c
                )
                # Still compute and save rates for this market
                rows = []
                for c in c_values:
                    ys = y_star(df_clean, events, c=c)
                    rate = float(ys.mean()) if len(ys) > 0 else float("nan")
                    rows.append({"market": config.MARKET, "c": c, "positive_rate": rate})
                    logger.info("Y* c=%.1f -> positive_rate=%.4f (market=%s)", c, rate, config.MARKET)
                pd.DataFrame(rows).to_csv(rates_path, index=False)
                logger.info("Y* rates saved -> %s", rates_path)
                primary_c_path.write_text(
                    json.dumps({"primary_c": primary_c, "market": config.MARKET}, indent=2)
                )
                return primary_c
            except Exception as _e:
                logger.warning(
                    "Could not read EURUSD primary_c from %s (%s) — computing locally",
                    eurusd_pc_path, _e,
                )

    # Compute Y* positive rate for each c value
    rows = []
    for c in c_values:
        ys = y_star(df_clean, events, c=c)
        rate = float(ys.mean()) if len(ys) > 0 else float("nan")
        rows.append({"market": config.MARKET, "c": c, "positive_rate": rate})
        logger.info("Y* c=%.1f -> positive_rate=%.4f (market=%s)", c, rate, config.MARKET)

    rates_df = pd.DataFrame(rows)
    rates_df.to_csv(rates_path, index=False)
    logger.info("Y* rates saved -> %s", rates_path)

    # Select primary c: smallest c with rate <= threshold
    candidates = rates_df[
        rates_df["positive_rate"].notna()
        & (rates_df["positive_rate"] <= config.YSTAR_RATE_THRESHOLD)
    ]
    if len(candidates) > 0:
        primary_c = float(candidates["c"].min())
    else:
        primary_c = float(rates_df["c"].max())
        logger.warning(
            "No c achieves positive_rate <= %.0f%% — using c=%.1f (largest available)",
            config.YSTAR_RATE_THRESHOLD * 100,
            primary_c,
        )

    achieved_rate = float(
        rates_df.loc[rates_df["c"] == primary_c, "positive_rate"].iloc[0]
    )
    primary_c_path.write_text(
        json.dumps({"primary_c": primary_c, "market": config.MARKET}, indent=2)
    )
    logger.info(
        "Primary c = %.1f (rate=%.4f, threshold<=%.0f%%) -> %s",
        primary_c, achieved_rate, config.YSTAR_RATE_THRESHOLD * 100, primary_c_path,
    )
    return primary_c


# ======================================================================
# E1–E3: LABEL VARIANT ABLATION
# ======================================================================

def run_label_experiments_e1_e3(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    X: pd.DataFrame,
    weights: pd.Series,
) -> pd.DataFrame:
    """E1–E3: Train lgbm/xgboost/rf on each LABEL_VARIANT (A0–A5).

    For each variant:
      - Compute labels (or load from cache)
      - Train 3 ML models (fixed params) under 5-fold purged CV
      - Save OOF parquet
      - Evaluate on own label (prevalence_metrics)
      - Evaluate on Y* (using same model probabilities)
      - Bootstrap diffs vs A0 and vs A5

    Parameters
    ----------
    df_clean : pd.DataFrame
        Full OHLCV dataframe with DatetimeIndex.
    events : pd.DatetimeIndex
        CUSUM-detected event timestamps.
    volatility : pd.Series
        EWM volatility aligned with df_clean.
    X : pd.DataFrame
        Precomputed feature matrix (events × 18 features).
    weights : pd.Series
        Sample uniqueness weights aligned with X.

    Returns
    -------
    pd.DataFrame
        One row per (variant_id, model) with all metrics.
    """
    close = df_clean["close"]
    rows = []
    oof_by_variant: dict[str, dict[str, pd.DataFrame]] = {}

    # Select primary c per PREREG.md item 2 (must happen before any model sees labels)
    primary_c = _select_primary_c(df_clean, events)

    # Compute Y* with the primary c
    logger.info("Computing Y* (c=%.1f) …", primary_c)
    ystar = y_star(df_clean, events, c=primary_c)
    ystar_pos_rate = float(ystar.mean()) if len(ystar) > 0 else float("nan")
    logger.info("Y* positive rate = %.4f (c=%.1f, market=%s)", ystar_pos_rate, primary_c, config.MARKET)
    if ystar_pos_rate > 0.5:
        logger.warning(
            "WARNING: Y* positive rate %.4f > 50%% (c=%.1f). "
            "In tiny/light mode this is expected. Do NOT interpret these numbers.",
            ystar_pos_rate, primary_c,
        )

    # Cache A1 labels to use for A5 target rate
    a1_labels_cache = None

    for variant_id, variant_cfg in config.LABEL_VARIANTS.items():
        logger.info("=" * 60)
        logger.info("E1-E3: variant %s — %s", variant_id, variant_cfg["description"])

        # ── Compute labels ────────────────────────────────────────────
        label_cache_path = config.PROCESSED_DATA_DIR / f"labels_{variant_id}.parquet"
        if label_cache_path.exists():
            labels = pd.read_parquet(label_cache_path)
            logger.info("Loaded cached labels for %s (%d events)", variant_id, len(labels))
        else:
            if variant_id == "A1":
                labels = compute_variant_labels(close, events, volatility, variant_id, variant_cfg)
                a1_labels_cache = labels
            elif variant_id == "A5":
                if a1_labels_cache is None:
                    a1_cfg = config.LABEL_VARIANTS["A1"]
                    a1_labels_cache = compute_variant_labels(
                        close, events, volatility, "A1", a1_cfg
                    )
                labels = compute_variant_labels(
                    close, events, volatility, variant_id, variant_cfg, df_clean=df_clean
                )
            else:
                labels = compute_variant_labels(
                    close, events, volatility, variant_id, variant_cfg, df_clean=df_clean
                )
            labels.to_parquet(label_cache_path)
            logger.info("Labels saved -> %s", label_cache_path)

        # ── Align X, labels, weights ──────────────────────────────────
        common_idx = X.index.intersection(labels.index)
        if len(common_idx) == 0:
            logger.warning("No common events for variant %s — skipping", variant_id)
            continue

        X_v = X.loc[common_idx]
        y_v = labels.loc[common_idx, "bin"].astype(int)
        t1_v = labels.loc[common_idx, "t1"]
        w_v  = weights.reindex(common_idx).fillna(weights.mean())

        if not pd.api.types.is_datetime64_any_dtype(t1_v):
            t1_v = pd.to_datetime(t1_v)

        pos_rate = float(y_v.mean())
        logger.info(
            "Variant %s: %d events, pos_rate=%.4f",
            variant_id, len(y_v), pos_rate,
        )

        outer_cv = PurgedEmbargoKFold(
            n_splits=config.CV_N_SPLITS,
            t1=t1_v,
            embargo_pct=config.CV_PCT_EMBARGO,
        )

        models = _make_models()
        oof_by_variant[variant_id] = {}

        for model_name, model_obj in models.items():
            logger.info("[%s / %s] Training …", variant_id, model_name)
            result = _train_fixed_cv(
                X_v, y_v, t1_v, w_v, model_name, model_obj, outer_cv, variant_id
            )

            # ── Save OOF ─────────────────────────────────────────────
            oof_path = config.OOF_DIR / f"oof_{model_name}_{variant_id}.parquet"
            result["oof_df"].to_parquet(oof_path)
            logger.info("OOF saved -> %s", oof_path)
            oof_by_variant[variant_id][model_name] = result["oof_df"]

            # ── Evaluate on own label ─────────────────────────────────
            oof = result["oof_df"].reset_index()
            thr_median = float(oof["threshold"].median())
            pm = prevalence_metrics(oof["y"].values, oof["proba"].values, thr_median)

            # ── Evaluate on Y* ────────────────────────────────────────
            common_ystar = oof["event_time"].values
            ystar_aligned = _align_ystar(ystar, common_ystar)
            valid_ystar = ystar_aligned.dropna()

            pr_auc_ystar = float("nan")
            mcc_ystar = float("nan")
            roc_auc_ystar = float("nan")
            nap_ystar = float("nan")
            prevalence_ystar = float("nan")
            if len(valid_ystar) >= 10:
                proba_sub = oof.set_index("event_time").loc[valid_ystar.index, "proba"].values
                pr_auc_ystar = float(average_precision_score(
                    valid_ystar.values.astype(int), proba_sub
                ))
                pred_sub = (proba_sub >= thr_median).astype(int)
                mcc_ystar = float(matthews_corrcoef(valid_ystar.values.astype(int), pred_sub))
                pm_ystar = prevalence_metrics(valid_ystar.values.astype(int), proba_sub, thr_median)
                roc_auc_ystar = pm_ystar.get("roc_auc", float("nan"))
                nap_ystar = pm_ystar.get("nap", float("nan"))
                prevalence_ystar = pm_ystar.get("prevalence", float("nan"))

            row = {
                "variant_id": variant_id,
                "model": model_name,
                "n_events": len(y_v),
                "pos_rate": pos_rate,
                **{f"own_{k}": v for k, v in pm.items()},
                "pr_auc_ystar": pr_auc_ystar,
                "mcc_ystar": mcc_ystar,
                "roc_auc_ystar": roc_auc_ystar,
                "nap_ystar": nap_ystar,
                "prevalence_ystar": prevalence_ystar,
                **{f"{k}_mean": result["mean_metrics"][k] for k in config.EVAL_METRICS},
                **{f"{k}_std":  result["std_metrics"][k]  for k in config.EVAL_METRICS},
                "description": variant_cfg["description"],
            }
            rows.append(row)
            logger.info(
                "[%s / %s] pr_auc=%.4f | mcc=%.4f | pr_auc_ystar=%.4f",
                variant_id, model_name,
                result["mean_metrics"]["pr_auc"],
                result["mean_metrics"]["mcc"],
                pr_auc_ystar,
            )

        del labels, X_v, y_v, t1_v, w_v
        gc.collect()

    # ── Bootstrap diffs vs A0 and vs A5 ─────────────────────────────────
    logger.info("Computing bootstrap diffs vs A0 and A5 …")
    diff_rows = []

    ref_variants = ["A0", "A5"]
    for ref_id in ref_variants:
        if ref_id not in oof_by_variant:
            logger.warning("Reference variant %s not found — skipping diffs", ref_id)
            continue
        for variant_id, model_oofs in oof_by_variant.items():
            if variant_id == ref_id:
                continue
            for model_name, oof_df in model_oofs.items():
                ref_oof = oof_by_variant[ref_id].get(model_name)
                if ref_oof is None:
                    continue
                oof_a = ref_oof.reset_index().rename(columns={"index": "event_time"})
                if "event_time" not in oof_a.columns:
                    oof_a["event_time"] = ref_oof.index
                oof_b = oof_df.reset_index().rename(columns={"index": "event_time"})
                if "event_time" not in oof_b.columns:
                    oof_b["event_time"] = oof_df.index

                for metric in ["pr_auc", "mcc"]:
                    try:
                        diff = block_bootstrap_diff(oof_a, oof_b, metric=metric)
                    except Exception as e:
                        logger.warning("Bootstrap diff failed: %s", e)
                        diff = {"mean_diff": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
                    diff_rows.append({
                        "ref_variant": ref_id,
                        "variant_id": variant_id,
                        "model": model_name,
                        "metric": metric,
                        **diff,
                    })

    summary_df = pd.DataFrame(rows)
    summary_path = config.EXPERIMENTS_DIR / "e1_e3_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("E1-E3 summary saved -> %s", summary_path)

    if diff_rows:
        diff_df = pd.DataFrame(diff_rows)
        diff_path = config.EXPERIMENTS_DIR / "e1_e3_bootstrap_diffs.csv"
        diff_df.to_csv(diff_path, index=False)
        logger.info("Bootstrap diffs saved -> %s", diff_path)

    # ── Y* metrics for every preregistered c → ystar_all_c.csv ──────────────
    logger.info("Computing Y* metrics for all c values (ystar_all_c.csv) …")
    all_c_rows: list[dict] = []
    for c_val in config.YSTAR_C_VALUES:
        ystar_c = y_star(df_clean, events, c=c_val)
        for variant_id, model_oofs in oof_by_variant.items():
            for model_name, oof_df in model_oofs.items():
                oof_reset = oof_df.reset_index()
                if "event_time" not in oof_reset.columns:
                    oof_reset["event_time"] = oof_df.index
                thr_c = float(oof_reset["threshold"].median())
                ystar_c_aligned = _align_ystar(ystar_c, oof_reset["event_time"].values)
                valid_c = ystar_c_aligned.dropna()
                roc_auc_c = float("nan")
                mcc_c = float("nan")
                if len(valid_c) >= 10:
                    try:
                        proba_c = oof_reset.set_index("event_time").loc[
                            valid_c.index, "proba"
                        ].values
                        pm_c = prevalence_metrics(
                            valid_c.values.astype(int), proba_c, thr_c
                        )
                        roc_auc_c = pm_c.get("roc_auc", float("nan"))
                        pred_c = (proba_c >= thr_c).astype(int)
                        mcc_c = float(matthews_corrcoef(valid_c.values.astype(int), pred_c))
                    except Exception as _e_c:
                        logger.debug("ystar_all_c: c=%.1f %s/%s error: %s", c_val, variant_id, model_name, _e_c)
                all_c_rows.append({
                    "c":             c_val,
                    "variant_id":    variant_id,
                    "model":         model_name,
                    "roc_auc_ystar": roc_auc_c,
                    "mcc_ystar":     mcc_c,
                    "n_valid":       len(valid_c),
                })
    all_c_df = pd.DataFrame(all_c_rows)
    all_c_path = config.EXPERIMENTS_DIR / "ystar_all_c.csv"
    all_c_df.to_csv(all_c_path, index=False)
    logger.info("Y* all-c metrics saved -> %s", all_c_path)

    return summary_df


# ======================================================================
# E4: SENSITIVITY GRID
# ======================================================================

def _e4_config_hash(cfg: dict) -> str:
    """Compute MD5 hash of a grid config dict for caching."""
    return hashlib.md5(
        json.dumps(cfg, sort_keys=True, default=str).encode()
    ).hexdigest()[:8]


def _build_e4_configs(light_mode: bool) -> list[dict]:
    """Build the full list of E4 grid configs."""
    configs = []

    # One-at-a-time: vary m (baseline H=60, q=(0.25,0.75), λ=as_run, window=100)
    baseline_q = (0.25, 0.75)
    baseline_lam = config.E4_LAMBDA_SETS["as_run"]
    baseline_window = 100
    for m_val in config.E4_CUSUM_M_VALUES:
        configs.append({
            "type": "one_at_a_time",
            "vary": "m",
            "m": m_val,
            "H": 60,
            "q": baseline_q,
            "lambda_name": "as_run",
            "lambda": baseline_lam,
            "window": baseline_window,
        })

    # One-at-a-time: vary H (baseline m=3.0)
    for h_val in config.E4_HORIZON_VALUES:
        if h_val == 60:
            continue  # already covered by m variation above
        configs.append({
            "type": "one_at_a_time",
            "vary": "H",
            "m": 3.0,
            "H": h_val,
            "q": baseline_q,
            "lambda_name": "as_run",
            "lambda": baseline_lam,
            "window": baseline_window,
        })

    # Factorial: q × λ-set × window (baseline m=3.0, H=60)
    factorial_configs = []
    for q_val in config.E4_Q_VALUES:
        for lam_name, lam_val in config.E4_LAMBDA_SETS.items():
            for window_val in config.E4_WINDOW_VALUES:
                factorial_configs.append({
                    "type": "factorial",
                    "vary": "q_lambda_window",
                    "m": 3.0,
                    "H": 60,
                    "q": q_val,
                    "lambda_name": lam_name,
                    "lambda": lam_val,
                    "window": window_val,
                })

    if light_mode:
        n_max = config.SMOKE.get("E4_GRID_CONFIGS", 2)
        # Sort by hash for determinism and take first n_max
        factorial_configs.sort(key=lambda c: _e4_config_hash(c))
        factorial_configs = factorial_configs[:n_max]
        logger.info("Light mode: using %d factorial E4 configs", len(factorial_configs))

    configs.extend(factorial_configs)
    return configs


def run_e4_grid(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    X: pd.DataFrame,
    weights: pd.Series,
) -> pd.DataFrame:
    """E4: Sensitivity grid — m × H one-at-a-time + factorial q × λ-set × window.

    Each config is cached by an MD5 hash so a crashed job resumes from
    where it stopped (parquet cache in config.EXPERIMENTS_DIR).

    LightGBM for all configs; XGBoost on the 5 best and 5 worst configs
    (by LightGBM pr_auc_ystar) — full mode only.

    Parameters
    ----------
    df_clean : pd.DataFrame
        Full OHLCV dataframe.
    events : pd.DatetimeIndex
        CUSUM event timestamps (baseline m=3.0).
    volatility : pd.Series
        EWM volatility aligned with df_clean.
    X : pd.DataFrame
        Precomputed feature matrix.
    weights : pd.Series
        Sample uniqueness weights.

    Returns
    -------
    pd.DataFrame
        One row per (config_hash, model) with metrics.
    """
    from src.cusum import cusum_filter as _cusum_detect, compute_ewm_volatility as _compute_ewm_vol  # for m-variation

    close = df_clean["close"]
    ystar_series = y_star(df_clean, events)
    ystar_pos_rate = float(ystar_series.mean()) if len(ystar_series) > 0 else float("nan")
    logger.info("Y* positive rate = %.4f (market=%s)", ystar_pos_rate, config.MARKET)
    if ystar_pos_rate > 0.5:
        logger.warning(
            "WARNING: Y* positive rate %.4f > 50%% — Y* is meant to be a stress target; "
            "consider increasing c (currently c=%.1f). Do NOT interpret tiny/light results.",
            ystar_pos_rate, 2.0,
        )

    grid_configs = _build_e4_configs(light_mode=config.LIGHTWEIGHT_MODE)
    logger.info("E4 grid: %d configs", len(grid_configs))

    rows = []
    lgbm_results: dict[str, float] = {}  # hash -> pr_auc_ystar for XGBoost selection

    for cfg in grid_configs:
        cfg_hash = _e4_config_hash(cfg)
        cache_path = config.EXPERIMENTS_DIR / f"e4_{cfg_hash}_lgbm.parquet"

        if cache_path.exists():
            logger.info("E4 config %s: cache hit — loading", cfg_hash)
            cached = pd.read_parquet(cache_path)
            pr_ystar = float(cached.get("pr_auc_ystar", [float("nan")])[0])
            lgbm_results[cfg_hash] = pr_ystar
            for _, crow in cached.iterrows():
                rows.append(crow.to_dict())
            continue

        logger.info(
            "E4 config %s: vary=%s m=%.1f H=%d q=%s lambda=%s window=%d",
            cfg_hash, cfg["vary"], cfg["m"], cfg["H"],
            cfg["q"], cfg["lambda_name"], cfg["window"],
        )

        # ── Determine events for this m value ──────────────────────────
        if cfg["m"] != config.CUSUM_THRESHOLD_MULTIPLIER:
            try:
                _log_ret = df_clean["log_return"].dropna()
                _ewm_vol = _compute_ewm_vol(_log_ret, span=config.CUSUM_LOOKBACK)
                events_m = _cusum_detect(
                    _log_ret,
                    threshold=_ewm_vol * cfg["m"],
                )
                logger.info("E4: m=%.1f → %d events", cfg["m"], len(events_m))
            except Exception as e:
                logger.warning("E4: CUSUM with m=%.1f failed: %s", cfg["m"], e)
                from src.utils import append_failure
                append_failure("label_experiments_e4", f"cusum_m={cfg['m']}", str(e))
                continue
        else:
            events_m = events

        # ── Compute labels for this config ─────────────────────────────
        adaptive_variant_cfg = {
            "mode": "adaptive",
            "lambda": cfg["lambda"],
            "q": cfg["q"],
            "rank_window": cfg["window"],
            "scale_mode": "both",
        }
        try:
            labels = compute_variant_labels(
                close=close,
                events=events_m,
                volatility=volatility,
                variant_id="e4_grid",
                variant_cfg=adaptive_variant_cfg,
                df_clean=df_clean,
            )
        except Exception as e:
            logger.warning("E4 config %s labeling failed: %s", cfg_hash, e)
            from src.utils import append_failure
            append_failure("label_experiments_e4", f"labeling_{cfg_hash}", str(e))
            continue

        if len(labels) < 50:
            logger.warning("E4 config %s: too few events (%d) — skipping", cfg_hash, len(labels))
            continue

        # ── Align features to these events ────────────────────────────
        common_idx = X.index.intersection(labels.index)
        if len(common_idx) < 50:
            logger.warning("E4 config %s: too few aligned events — skipping", cfg_hash)
            continue

        X_e = X.loc[common_idx]
        y_e = labels.loc[common_idx, "bin"].astype(int)
        t1_e = labels.loc[common_idx, "t1"]
        w_e  = weights.reindex(common_idx).fillna(weights.mean())

        if not pd.api.types.is_datetime64_any_dtype(t1_e):
            t1_e = pd.to_datetime(t1_e)

        outer_cv = PurgedEmbargoKFold(
            n_splits=config.CV_N_SPLITS,
            t1=t1_e,
            embargo_pct=config.CV_PCT_EMBARGO,
        )

        lgbm_model = LGBMClassifier(**config.LGBM_PARAMS)
        result = _train_fixed_cv(
            X_e, y_e, t1_e, w_e, "lgbm", lgbm_model, outer_cv,
            label_variant=f"e4_{cfg_hash}",
        )

        # Evaluate on Y* (reindex to events_m)
        ystar_e = _align_ystar(ystar_series, y_e.index)
        valid_mask = ystar_e.notna()
        pr_auc_ystar = float("nan")
        mcc_ystar = float("nan")
        if valid_mask.sum() >= 10:
            oof_df = result["oof_df"].reset_index()
            ystar_sub = ystar_e[valid_mask]
            proba_sub = result["oof_df"].reindex(ystar_sub.index)["proba"].values
            if len(proba_sub) >= 10:
                thr_med = float(result["oof_df"]["threshold"].median())
                pr_auc_ystar = float(average_precision_score(
                    ystar_sub.values.astype(int), proba_sub
                ))
                mcc_ystar = float(matthews_corrcoef(
                    ystar_sub.values.astype(int), (proba_sub >= thr_med).astype(int)
                ))

        row = {
            "config_hash": cfg_hash,
            "config_type": cfg["type"],
            "vary": cfg["vary"],
            "m": cfg["m"],
            "H": cfg["H"],
            "q_low": cfg["q"][0],
            "q_high": cfg["q"][1],
            "lambda_name": cfg["lambda_name"],
            "window": cfg["window"],
            "model": "lgbm",
            "n_events": len(y_e),
            "pos_rate": float(y_e.mean()),
            **{f"{k}_mean": result["mean_metrics"][k] for k in config.EVAL_METRICS},
            **{f"{k}_std":  result["std_metrics"][k]  for k in config.EVAL_METRICS},
            "pr_auc_ystar": pr_auc_ystar,
            "mcc_ystar": mcc_ystar,
        }
        rows.append(row)
        lgbm_results[cfg_hash] = pr_auc_ystar

        # Cache
        cached_df = pd.DataFrame([row])
        cached_df.to_parquet(cache_path, index=False)
        logger.info(
            "E4 config %s: pr_auc=%.4f | pr_auc_ystar=%.4f",
            cfg_hash, result["mean_metrics"]["pr_auc"], pr_auc_ystar,
        )

        # Save OOF for this config
        oof_path = config.OOF_DIR / f"oof_lgbm_e4_{cfg_hash}.parquet"
        result["oof_df"].to_parquet(oof_path)

        del labels, X_e, y_e, t1_e, w_e, result
        gc.collect()

    # ── XGBoost on top-5 best + 5 worst (full mode only) ──────────────
    if not config.LIGHTWEIGHT_MODE and lgbm_results:
        sorted_hashes = sorted(
            [(h, v) for h, v in lgbm_results.items() if not np.isnan(v)],
            key=lambda x: x[1],
        )
        xgb_hashes = set(
            [h for h, _ in sorted_hashes[:5]] + [h for h, _ in sorted_hashes[-5:]]
        )
        logger.info("E4: running XGBoost on %d configs", len(xgb_hashes))

        for cfg in grid_configs:
            cfg_hash = _e4_config_hash(cfg)
            if cfg_hash not in xgb_hashes:
                continue
            xgb_cache = config.EXPERIMENTS_DIR / f"e4_{cfg_hash}_xgboost.parquet"
            if xgb_cache.exists():
                cached = pd.read_parquet(xgb_cache)
                for _, crow in cached.iterrows():
                    rows.append(crow.to_dict())
                continue

            # Re-compute labels (or load from cache)
            label_cache = config.PROCESSED_DATA_DIR / f"e4_labels_{cfg_hash}.parquet"
            if label_cache.exists():
                labels = pd.read_parquet(label_cache)
            else:
                events_m = events
                if cfg["m"] != config.CUSUM_THRESHOLD_MULTIPLIER:
                    try:
                        from src.cusum import cusum_filter as _cusum_detect_xgb
                        from src.cusum import compute_ewm_volatility as _compute_ewm_vol_xgb
                        _log_ret_xgb = df_clean["log_return"].dropna()
                        _ewm_vol_xgb = _compute_ewm_vol_xgb(_log_ret_xgb, span=config.CUSUM_LOOKBACK)
                        events_m = _cusum_detect_xgb(
                            _log_ret_xgb,
                            threshold=_ewm_vol_xgb * cfg["m"],
                        )
                    except Exception as _e_cusum_xgb:
                        from src.utils import append_failure
                        append_failure("label_experiments_e4", f"cusum_m={cfg['m']}_xgb", str(_e_cusum_xgb))
                        continue
                adaptive_variant_cfg = {
                    "mode": "adaptive",
                    "lambda": cfg["lambda"],
                    "q": cfg["q"],
                    "rank_window": cfg["window"],
                    "scale_mode": "both",
                }
                labels = compute_variant_labels(
                    close, events_m, volatility, "e4_grid", adaptive_variant_cfg
                )
                labels.to_parquet(label_cache)

            common_idx = X.index.intersection(labels.index)
            if len(common_idx) < 50:
                continue
            X_e = X.loc[common_idx]
            y_e = labels.loc[common_idx, "bin"].astype(int)
            t1_e = pd.to_datetime(labels.loc[common_idx, "t1"])
            w_e  = weights.reindex(common_idx).fillna(weights.mean())

            xgb_params = {k: v for k, v in config.XGBOOST_PARAMS.items()
                          if k != "use_label_encoder"}
            xgb_model = XGBClassifier(**xgb_params)
            outer_cv = PurgedEmbargoKFold(
                n_splits=config.CV_N_SPLITS, t1=t1_e, embargo_pct=config.CV_PCT_EMBARGO
            )
            result = _train_fixed_cv(
                X_e, y_e, t1_e, w_e, "xgboost", xgb_model, outer_cv,
                label_variant=f"e4_{cfg_hash}",
            )

            ystar_e = _align_ystar(ystar_series, y_e.index)
            valid_mask = ystar_e.notna()
            pr_auc_ystar = float("nan")
            if valid_mask.sum() >= 10:
                proba_sub = result["oof_df"].reindex(ystar_e[valid_mask].index)["proba"].values
                if len(proba_sub) >= 10:
                    pr_auc_ystar = float(average_precision_score(
                        ystar_e[valid_mask].values.astype(int), proba_sub
                    ))

            xgb_row = {
                "config_hash": cfg_hash,
                "config_type": cfg["type"],
                "vary": cfg["vary"],
                "m": cfg["m"],
                "H": cfg["H"],
                "q_low": cfg["q"][0],
                "q_high": cfg["q"][1],
                "lambda_name": cfg["lambda_name"],
                "window": cfg["window"],
                "model": "xgboost",
                "n_events": len(y_e),
                "pos_rate": float(y_e.mean()),
                **{f"{k}_mean": result["mean_metrics"][k] for k in config.EVAL_METRICS},
                **{f"{k}_std":  result["std_metrics"][k]  for k in config.EVAL_METRICS},
                "pr_auc_ystar": pr_auc_ystar,
                "mcc_ystar": float("nan"),
            }
            rows.append(xgb_row)
            pd.DataFrame([xgb_row]).to_parquet(xgb_cache, index=False)
            del labels, X_e, y_e, t1_e, w_e, result
            gc.collect()

    e4_df = pd.DataFrame(rows)
    out_path = config.EXPERIMENTS_DIR / "e4_summary.csv"
    e4_df.to_csv(out_path, index=False)
    logger.info("E4 summary saved -> %s (%d rows)", out_path, len(e4_df))
    return e4_df


# ======================================================================
# Y* SANITY CHECK (P7)
# ======================================================================

def run_ystar_sanity(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
    X: pd.DataFrame,
    primary_c: float = 2.0,
) -> pd.DataFrame:
    """Sanity-check OOF predictions against the Y* target.

    For every OOF parquet in config.OOF_DIR (produced by E1–E3):

    1. Join OOF event_time → Y* and log the match rate.
       Logs a WARNING if match rate < 100% (tz or index mismatch).

    2. Compute ROC-AUC of four scores against Y*:
       (a) model_proba   — the raw model probability
       (b) one_minus_p   — 1 − model_proba (flip test)
       (c) y_tbm         — the TBM label y as a numeric score (0/1)
       (d) vol_score     — the 'volatility' feature at the event time

    3. If (a) < 0.5 while (c) or (d) > 0.5 for a row, this indicates
       that the model found real signal but the probabilities are
       inverted w.r.t. Y* — the function logs a detailed investigation
       (event_time range, tz difference, row-order check) BEFORE
       suggesting any fix.

    Results are saved to ``config.EXPERIMENTS_DIR / "ystar_sanity.csv"``
    and returned as a DataFrame.

    Parameters
    ----------
    df_clean : pd.DataFrame
        Full OHLCV bar data (DatetimeIndex, columns include log_return, low, close).
    events : pd.DatetimeIndex
        CUSUM-detected event timestamps.
    X : pd.DataFrame
        Feature matrix indexed by event_time (must contain 'volatility').
    primary_c : float
        Y* drawdown threshold in σ units (from PREREG.md).

    Returns
    -------
    pd.DataFrame  One row per (oof_file, model, variant_id) with ROC-AUC columns.
    """
    from pathlib import Path
    from sklearn.metrics import roc_auc_score

    logger.info("=" * 60)
    logger.info("Y* SANITY CHECK | market=%s  c=%.1f", config.MARKET, primary_c)

    # ── Compute Y* ───────────────────────────────────────────────────────────
    ystar = y_star(df_clean, events, c=primary_c)
    ystar_pos_rate = float(ystar.mean()) if len(ystar) > 0 else float("nan")
    logger.info("Y* positive rate = %.4f  (n=%d)", ystar_pos_rate, len(ystar))
    if ystar_pos_rate > 0.5:
        logger.warning(
            "Y* positive rate %.4f > 50%% — Y* is intended as a stress target; "
            "c=%.1f may be too small for this market/mode.",
            ystar_pos_rate, primary_c,
        )

    # ── Discover OOF files (E1–E3 variants; skip E4 grid OOFs) ─────────────
    oof_dir: Path = config.OOF_DIR
    oof_files = sorted(oof_dir.glob("oof_*_A*.parquet"))  # e.g. oof_lgbm_A0.parquet
    if not oof_files:
        logger.warning("No OOF files found in %s — run E1-E3 first.", oof_dir)
        return pd.DataFrame()

    logger.info("Found %d OOF files in %s", len(oof_files), oof_dir)

    rows = []
    for oof_path in oof_files:
        stem = oof_path.stem  # e.g. "oof_lgbm_A0"
        parts = stem.split("_")
        if len(parts) < 3:
            continue
        model_name   = parts[1]
        variant_id   = "_".join(parts[2:])  # handles "A0", "A1", etc.

        try:
            oof_df = pd.read_parquet(oof_path)
        except Exception as exc:
            logger.warning("Could not load %s: %s", oof_path, exc)
            continue

        # ── Normalise event_time index ────────────────────────────────────────
        oof_df = oof_df.reset_index()
        # The index column may be named 'event_time' or 'index'
        if "event_time" not in oof_df.columns:
            if "index" in oof_df.columns:
                oof_df = oof_df.rename(columns={"index": "event_time"})
            else:
                logger.warning("OOF file %s has no event_time column — skipping", oof_path.name)
                continue

        oof_df["event_time"] = pd.to_datetime(oof_df["event_time"])
        n_oof = len(oof_df)

        # ── Join Y* by event_time ─────────────────────────────────────────────
        ystar_aligned = _align_ystar(ystar, oof_df["event_time"].values)
        n_matched = int(ystar_aligned.notna().sum())
        match_rate = n_matched / n_oof if n_oof > 0 else 0.0

        if match_rate < 1.0:
            logger.warning(
                "[%s/%s] Y* match rate = %.1f%% (%d/%d) — "
                "possible tz or index mismatch",
                model_name, variant_id, match_rate * 100, n_matched, n_oof,
            )
            # ── Alignment investigation ───────────────────────────────────────
            oof_tz   = getattr(oof_df["event_time"].dt, "tz", None)
            ystar_tz = ystar.index.tz
            logger.info(
                "  OOF event_time tz: %s | Y* index tz: %s", oof_tz, ystar_tz
            )
            logger.info(
                "  OOF time range:   %s  →  %s",
                oof_df["event_time"].min(), oof_df["event_time"].max(),
            )
            logger.info(
                "  Y*  time range:   %s  →  %s",
                ystar.index.min(), ystar.index.max(),
            )
            # Check if events are off by one row (shift test)
            ystar_shift1 = _align_ystar(ystar.shift(1, freq="1min"), oof_df["event_time"].values)
            match_shift1 = int(ystar_shift1.notna().sum())
            ystar_shift_n1 = _align_ystar(ystar.shift(-1, freq="1min"), oof_df["event_time"].values)
            match_shift_n1 = int(ystar_shift_n1.notna().sum())
            logger.info(
                "  Shift test: shift(+1min)=%d matched, shift(-1min)=%d matched",
                match_shift1, match_shift_n1,
            )
        else:
            logger.info(
                "[%s/%s] Y* match rate = 100%% (%d events)", model_name, variant_id, n_matched,
            )

        if n_matched < 10:
            logger.warning("[%s/%s] Too few matched Y* events (%d) — skipping ROC-AUC", model_name, variant_id, n_matched)
            rows.append({
                "market": config.MARKET,
                "model": model_name,
                "variant_id": variant_id,
                "n_oof": n_oof,
                "n_matched_ystar": n_matched,
                "match_rate": match_rate,
                "ystar_pos_rate": ystar_pos_rate,
                "roc_auc_a_proba": float("nan"),
                "roc_auc_b_1minus_proba": float("nan"),
                "roc_auc_c_y_tbm": float("nan"),
                "roc_auc_d_volatility": float("nan"),
                "flag_inversion": False,
            })
            continue

        # ── Merge OOF with Y* for matched events ─────────────────────────────
        oof_df["ystar"] = ystar_aligned.values
        matched = oof_df.dropna(subset=["ystar"]).copy()
        matched["ystar"] = matched["ystar"].astype(int)

        y_true = matched["ystar"].values

        # (a) Model probability
        proba_a = matched["proba"].values
        # (b) 1 - probability
        proba_b = 1.0 - proba_a
        # (c) True TBM label y as score
        proba_c = matched["y"].astype(float).values
        # (d) Volatility feature at event time
        vol_aligned = X["volatility"].reindex(
            pd.DatetimeIndex(matched["event_time"].values)
        ) if "volatility" in X.columns else None

        def _safe_roc(y_true_arr, scores):
            """ROC-AUC, handling degenerate cases (all-one class)."""
            if len(np.unique(y_true_arr)) < 2:
                return float("nan")
            try:
                return float(roc_auc_score(y_true_arr, scores))
            except Exception:
                return float("nan")

        roc_a = _safe_roc(y_true, proba_a)
        roc_b = _safe_roc(y_true, proba_b)
        roc_c = _safe_roc(y_true, proba_c)
        roc_d = float("nan")
        if vol_aligned is not None:
            vol_vals = vol_aligned.fillna(0.0).values
            roc_d = _safe_roc(y_true, vol_vals)

        flag_inversion = (
            not np.isnan(roc_a) and roc_a < 0.5
            and (
                (not np.isnan(roc_c) and roc_c > 0.5)
                or (not np.isnan(roc_d) and roc_d > 0.5)
            )
        )

        if flag_inversion:
            logger.warning(
                "[%s/%s] INVERSION FLAG: proba ROC-AUC=%.3f < 0.5 "
                "but y_tbm ROC-AUC=%.3f or vol ROC-AUC=%.3f > 0.5. "
                "Investigating alignment — do not change code until root cause confirmed.",
                model_name, variant_id, roc_a, roc_c, roc_d,
            )
            # First-5 rows comparison
            logger.info("  First 5 matched rows (event_time, proba, y_tbm, ystar):")
            for _, r in matched.head(5).iterrows():
                logger.info(
                    "    %s  proba=%.4f  y_tbm=%d  ystar=%d",
                    r["event_time"], r["proba"], int(r["y"]), int(r["ystar"]),
                )
        else:
            logger.info(
                "[%s/%s] ROC-AUC — proba=%.3f | 1-proba=%.3f | y_tbm=%.3f | vol=%.3f",
                model_name, variant_id, roc_a, roc_b, roc_c, roc_d,
            )

        rows.append({
            "market": config.MARKET,
            "model": model_name,
            "variant_id": variant_id,
            "n_oof": n_oof,
            "n_matched_ystar": n_matched,
            "match_rate": match_rate,
            "ystar_pos_rate": ystar_pos_rate,
            "roc_auc_a_proba": roc_a,
            "roc_auc_b_1minus_proba": roc_b,
            "roc_auc_c_y_tbm": roc_c,
            "roc_auc_d_volatility": roc_d,
            "flag_inversion": flag_inversion,
        })

    sanity_df = pd.DataFrame(rows)
    out_path = config.EXPERIMENTS_DIR / "ystar_sanity.csv"
    sanity_df.to_csv(out_path, index=False)
    logger.info("Y* sanity results saved -> %s (%d rows)", out_path, len(sanity_df))

    # ── Summary table to stdout ───────────────────────────────────────────────
    if len(sanity_df) > 0:
        print(f"\nY* Sanity Check — market={config.MARKET}  c={primary_c}")
        print(sanity_df[[
            "model", "variant_id", "match_rate",
            "roc_auc_a_proba", "roc_auc_b_1minus_proba",
            "roc_auc_c_y_tbm", "roc_auc_d_volatility", "flag_inversion",
        ]].to_string(index=False))

    n_inverted = int(sanity_df["flag_inversion"].sum()) if len(sanity_df) > 0 else 0
    if n_inverted > 0:
        logger.warning(
            "Y* sanity: %d row(s) flagged as INVERSION — inspect logs above "
            "before modifying code.", n_inverted,
        )
    else:
        logger.info("Y* sanity: no inversion flags.")

    return sanity_df


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    from src.utils import set_reproducibility

    set_reproducibility(config.RANDOM_SEED)
    logger.info(
        "Label experiments E1–E4 | RUN_MODE=%s  MARKET=%s  LIGHTWEIGHT=%s",
        config.RUN_MODE, config.MARKET, config.LIGHTWEIGHT_MODE,
    )

    # Load pre-computed data
    data_path = config.PROCESSED_DATA_DIR / "X_y_adaptive.parquet"
    clean_path = config.PROCESSED_DATA_DIR / "df_clean.parquet"
    events_path = config.PROCESSED_DATA_DIR / "cusum_events.parquet"

    for p in [data_path, clean_path, events_path]:
        if not p.exists():
            logger.error("Missing %s — run earlier phases first.", p)
            sys.exit(1)

    df_clean  = pd.read_parquet(clean_path)
    events_df = pd.read_parquet(events_path)
    events_idx = events_df.index if isinstance(events_df.index, pd.DatetimeIndex) \
        else pd.DatetimeIndex(events_df.index)

    data_xy = pd.read_parquet(data_path)
    X = data_xy[config.FEATURE_NAMES]
    weights = data_xy["weight"]

    # Volatility: use pre-computed feature or re-compute
    if "volatility" in df_clean.columns:
        volatility = df_clean["volatility"]
    else:
        volatility = df_clean["close"].transform(
            lambda s: np.log(s / s.shift(1))
        ).ewm(span=config.VOLATILITY_EWM_SPAN, min_periods=1).std()
        volatility.name = "volatility"

    # E1–E3
    logger.info("=" * 60)
    logger.info("Running E1–E3")
    e1_e3 = run_label_experiments_e1_e3(
        df_clean, events_idx, volatility, X, weights
    )
    print("\nE1–E3 Summary:")
    print(e1_e3[["variant_id", "model", "pr_auc_mean", "mcc_mean",
                 "pr_auc_ystar"]].to_string(index=False))

    # E4
    logger.info("=" * 60)
    logger.info("Running E4 grid")
    e4 = run_e4_grid(df_clean, events_idx, volatility, X, weights)
    print(f"\nE4 grid: {len(e4)} rows saved to {config.EXPERIMENTS_DIR / 'e4_summary.csv'}")

    # Y* Sanity Check (P7) — runs after OOF files are written by E1-E3
    logger.info("=" * 60)
    logger.info("Running Y* sanity check")
    primary_c_path = config.EXPERIMENTS_DIR / "ystar_primary_c.json"
    _pc = 2.0
    if primary_c_path.exists():
        try:
            _pc = float(json.loads(primary_c_path.read_text()).get("primary_c", 2.0))
        except Exception:
            pass
    sanity = run_ystar_sanity(df_clean, events_idx, X, primary_c=_pc)
    print(f"\nY* sanity saved -> {config.EXPERIMENTS_DIR / 'ystar_sanity.csv'}")
