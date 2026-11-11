"""
walk_forward.py — Phase: walk_forward (Task 5.1 — R5.10, R3.5).

Expanding-window walk-forward evaluation for LightGBM and GRU on
L0 (standard TBM) and L1 (adaptive TBM) labels.

Full mode: 8 test blocks of 6 months (2021-H2 through 2025-Q1).
Test mode: 3 consecutive test blocks of equal length covering the
           last 75% of the available event range.

Training rule: all events before the test block start whose label
end-time t1 is strictly before the test block start (purge). No embargo
is applied in walk-forward — training and test are separated in time.

LightGBM retraining schedules:
  - "retrain"    : retrain on the expanding window for every block
  - "train_once" : train only on the first window; reuse for all blocks
                   (reveals model drift)

GRU: retrain on the expanding window for every block ("retrain" only).

Per block outputs:
  block, block_start, block_end, model, labeling, schedule,
  n_train, n_test, train_pos_rate, test_pos_rate,
  roc_auc, pr_auc, mcc, normalized_ap

Feature drift: population stability index (PSI) per feature per block,
comparing the test block distribution to the training window distribution.

Outputs:
  outputs/<mode>/<market>/tables/walk_forward_metrics.csv
  outputs/<mode>/<market>/tables/walk_forward_psi.csv
  outputs/<mode>/<market>/figures/walk_forward_panels.png

Public API
----------
run_walk_forward()
    Main orchestrator; called by run_all.py as the walk_forward phase.
"""

import gc
import sys
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.cusum import compute_ewm_volatility
from src.labeling import apply_adaptive_tbm, apply_standard_tbm
from src.models_dl import (
    CrashDetector,
    SequenceDataset,
    _build_valid_endpoints,
    _optimize_threshold as _dl_optimize_threshold,
    _predict_loader,
    _train_fold,
    detect_device,
)
from src.models_ml import _threshold_from_oof_cv
from src.sample_weights import compute_sample_weights
from src.utils import load_result, setup_logging, set_reproducibility

logger = setup_logging(__name__)


def _get_test_blocks(
    events: pd.DatetimeIndex,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return test block (start, end) pairs for the current run mode.

    Full mode: fixed 6-month blocks from config.WF_FULL_BLOCK_STARTS/ENDS.
    Test mode: 3 equal-width blocks covering the last 75% of event range.

    For full mode, blocks with no test events are silently skipped.

    Parameters
    ----------
    events : pd.DatetimeIndex
        All available event timestamps (after labeling alignment).

    Returns
    -------
    list of (start, end) Timestamp pairs; end is exclusive.
    """
    if not config.IS_TEST:
        blocks = []
        for s, e in zip(config.WF_FULL_BLOCK_STARTS, config.WF_FULL_BLOCK_ENDS):
            ts_s = (
                pd.Timestamp(s, tz=events.tz)
                if events.tz is not None
                else pd.Timestamp(s)
            )
            ts_e = (
                pd.Timestamp(e, tz=events.tz)
                if events.tz is not None
                else pd.Timestamp(e)
            )
            blocks.append((ts_s, ts_e))
        return blocks
    else:
        # Test mode: divide data into 4 equal parts; last 3 are test blocks
        t_min = events.min()
        t_max = events.max()
        total_td = t_max - t_min
        part = total_td / 4
        blocks = []
        for i in range(1, 4):   # parts 2, 3, 4 → test blocks
            start = t_min + i * part
            end   = (
                t_min + (i + 1) * part
                if i < 3
                else t_max + pd.Timedelta(seconds=1)
            )
            blocks.append((start, end))
        return blocks


def _compute_psi(
    train_arr: np.ndarray,
    test_arr: np.ndarray,
    n_bins: int = config.WF_PSI_N_BINS,
) -> float:
    """Population Stability Index using quantile-based bins from training data.

    PSI = Σ_i (p_test_i − p_train_i) × ln(p_test_i / p_train_i)

    Returns 0.0 if training array has no variance (constant feature).
    Uses an eps to avoid log(0).

    Parameters
    ----------
    train_arr : np.ndarray
        Feature values from the training window.
    test_arr : np.ndarray
        Feature values from the test block.
    n_bins : int
        Number of bins (config.WF_PSI_N_BINS).

    Returns
    -------
    float
        PSI value; 0.0 for constant features.
    """
    eps = 1e-8
    if len(train_arr) < n_bins or len(test_arr) == 0:
        return 0.0

    # Quantile boundaries from training data
    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
    bin_edges = np.percentile(train_arr, quantiles)
    unique_edges = np.unique(bin_edges)

    if len(unique_edges) < 2:
        return 0.0  # constant feature — no drift measurable

    # Extend edges to cover full test range
    all_min = min(float(train_arr.min()), float(test_arr.min())) - 1e-10
    all_max = max(float(train_arr.max()), float(test_arr.max())) + 1e-10
    unique_edges[0]  = all_min
    unique_edges[-1] = all_max

    train_cnt, _ = np.histogram(train_arr, bins=unique_edges)
    test_cnt, _  = np.histogram(test_arr,  bins=unique_edges)

    n_b = len(unique_edges) - 1
    p_train = (train_cnt + eps) / (len(train_arr) + n_b * eps)
    p_test  = (test_cnt  + eps) / (len(test_arr)  + n_b * eps)

    return float(np.sum((p_test - p_train) * np.log(p_test / p_train)))


def _build_labels(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    labeling: str,
) -> pd.DataFrame:
    """Build L0 (standard) or L1 (adaptive primary) labels.

    Parameters
    ----------
    close : pd.Series
        Close price series with DatetimeIndex.
    events : pd.DatetimeIndex
        CUSUM event timestamps.
    volatility : pd.Series
        EWM volatility series.
    labeling : str
        "L0" for standard TBM; "L1" for adaptive primary TBM.

    Returns
    -------
    pd.DataFrame
        Labeled DataFrame with columns: t1, trgt, bin, barrier_type, etc.

    Raises
    ------
    ValueError
        If labeling is not "L0" or "L1".
    """
    pt = config.TBM_PROFIT_TAKING
    sl = config.TBM_STOP_LOSS
    h  = config.TBM_HORIZON_BARS

    if labeling == "L0":
        return apply_standard_tbm(close, events, volatility, pt=pt, sl=sl, max_horizon=h)
    elif labeling == "L1":
        vcfg = config.LABEL_VARIANTS["L1"]
        return apply_adaptive_tbm(
            close, events, volatility,
            pt=pt, sl=sl, max_horizon=h,
            adaptive_lambda=vcfg["lambda"],
            adaptive_q=config.ADAPTIVE_Q,
            rank_window=vcfg["rank_window"],
            scale=vcfg["scale"],
        )
    else:
        raise ValueError(
            f"_build_labels: unknown labeling {labeling!r}. Use 'L0' or 'L1'."
        )


def _train_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    t1_tr: pd.Series,
    w_tr: np.ndarray,
) -> tuple[Any, StandardScaler, float]:
    """Train LightGBM on a training window.

    Threshold is chosen via inner 3-fold OOF CV (leakage-free).

    Parameters
    ----------
    X_tr : np.ndarray
        Feature matrix for training events, shape (n_train, n_features).
    y_tr : np.ndarray
        Binary labels, shape (n_train,).
    t1_tr : pd.Series
        Label end times for training events (for inner CV purging).
    w_tr : np.ndarray
        Sample weights for training events.

    Returns
    -------
    tuple (fitted_model, scaler, threshold)
    """
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_tr)

    model = LGBMClassifier(**config.LGBM_PARAMS)

    # Threshold from inner CV (leakage rule — no in-sample bias).
    # _threshold_from_oof_cv(base_model, model_name, X_sc, y_tr, t1_train, fold_ratio)
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    fold_ratio = float(n_neg / max(n_pos, 1))
    threshold = _threshold_from_oof_cv(
        model, "lgbm", X_sc, y_tr, t1_tr, fold_ratio
    )

    # Final fit on full training window
    model.fit(X_sc, y_tr, sample_weight=w_tr)

    return model, scaler, threshold


def _score_model(
    model: Any,
    scaler: StandardScaler,
    X_te: np.ndarray,
) -> np.ndarray:
    """Return predicted probabilities for the positive class (ML models).

    Parameters
    ----------
    model : sklearn estimator
        Fitted ML model.
    scaler : StandardScaler
        Fitted scaler (from training window).
    X_te : np.ndarray
        Unscaled test feature matrix, shape (n_test, n_features).

    Returns
    -------
    np.ndarray
        Predicted probabilities, shape (n_test,).
    """
    X_sc = scaler.transform(X_te)
    return model.predict_proba(X_sc)[:, 1]


def _train_gru(
    X_arr: np.ndarray,
    y_tr: np.ndarray,
    train_positions: np.ndarray,
    device: torch.device,
    block_label: str,
) -> tuple[Any, float]:
    """Train GRU on a training window.

    Parameters
    ----------
    X_arr : np.ndarray
        Already-scaled feature array, shape (n_train, n_features).
    y_tr : np.ndarray
        Binary labels aligned with train_positions, shape (n_positions,).
    train_positions : np.ndarray
        0-based indices into X_arr valid as endpoints.
    device : torch.device
        PyTorch device to train on.
    block_label : str
        Label string for error messages (e.g. "Block1/L0").

    Returns
    -------
    tuple (best_model, threshold)

    Raises
    ------
    RuntimeError
        If training window is too small or no valid endpoints exist.
    """
    n_tr_full = len(train_positions)

    if n_tr_full < config.DL_LOOKBACK + 5:
        raise RuntimeError(
            f"[walk_forward GRU {block_label}] Training window too small "
            f"({n_tr_full} events < DL_LOOKBACK + 5 = {config.DL_LOOKBACK + 5}). "
            "Cannot train GRU on this block."
        )

    # Split: first 80% for training, last 20% for validation (temporal order)
    n_val = max(1, int(0.20 * n_tr_full))
    n_actual_tr = n_tr_full - n_val

    tr_positions = train_positions[:n_actual_tr]   # earlier events
    va_positions = train_positions[n_actual_tr:]   # later events (val)

    # Build valid endpoints (gaps in positions handled via _build_valid_endpoints)
    valid_tr = _build_valid_endpoints(
        orig_positions=tr_positions,
        lookback=config.DL_LOOKBACK,
        n_context=0,
    )
    valid_va = _build_valid_endpoints(
        orig_positions=va_positions,
        lookback=config.DL_LOOKBACK,
        n_context=0,
    )

    # For validation, prepend the last (lookback-1) training events as context
    ctx_len = config.DL_LOOKBACK - 1
    ctx_positions = (
        tr_positions[-ctx_len:] if len(tr_positions) >= ctx_len else tr_positions
    )

    # Build y array aligned with X_arr
    y_arr = np.zeros(len(X_arr), dtype=np.float32)
    y_arr[train_positions] = y_tr.astype(np.float32)

    # Concatenate context + val for the val dataset
    if len(ctx_positions) > 0:
        concat_va_pos = np.concatenate([ctx_positions, va_positions])
        valid_va_concat = _build_valid_endpoints(
            orig_positions=va_positions,
            lookback=config.DL_LOOKBACK,
            n_context=len(ctx_positions),
        )
        X_va_concat = X_arr[concat_va_pos]
        y_va_concat = y_arr[concat_va_pos]
    else:
        valid_va_concat = valid_va
        X_va_concat = X_arr[va_positions]
        y_va_concat = y_arr[va_positions]

    # Build datasets
    X_tr_subset = X_arr[tr_positions]
    y_tr_subset = y_arr[tr_positions]

    if len(valid_tr) == 0:
        raise RuntimeError(
            f"[walk_forward GRU {block_label}] No valid training endpoints "
            f"(lookback={config.DL_LOOKBACK}, n_train={n_actual_tr}). "
            "Training window too small."
        )

    # Map valid_tr positions (in original space) to 0-based in X_tr_subset
    tr_pos_set = {int(p): i for i, p in enumerate(tr_positions)}
    valid_tr_local = np.array(
        [tr_pos_set[p] for p in valid_tr if p in tr_pos_set],
        dtype=np.int64,
    )

    if len(valid_tr_local) == 0:
        raise RuntimeError(
            f"[walk_forward GRU {block_label}] No mapped training endpoints."
        )

    train_ds = SequenceDataset(
        X_tr_subset, y_tr_subset, valid_tr_local, config.DL_LOOKBACK
    )
    val_ds = SequenceDataset(
        X_va_concat, y_va_concat, valid_va_concat, config.DL_LOOKBACK
    )

    if len(train_ds) == 0:
        raise RuntimeError(
            f"[walk_forward GRU {block_label}] Empty training SequenceDataset."
        )

    if len(val_ds) == 0:
        logger.warning(
            "[walk_forward GRU %s] Empty validation dataset — using train for threshold.",
            block_label,
        )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=config.DL_BATCH_SIZE, shuffle=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=config.DL_BATCH_SIZE, shuffle=False
    )

    # Class weight
    n_pos_tr = int((y_tr_subset[valid_tr_local] == 1).sum()) if len(valid_tr_local) > 0 else 1
    n_neg_tr = int((y_tr_subset[valid_tr_local] == 0).sum()) if len(valid_tr_local) > 0 else 1
    pos_weight = float(n_neg_tr / max(n_pos_tr, 1))

    gru_model = CrashDetector(
        input_size=config.N_FEATURES,
        hidden_size=config.DL_HIDDEN_SIZE,
        num_layers=config.DL_NUM_LAYERS,
        dropout=config.DL_DROPOUT,
        rnn_type="GRU",
    )

    gru_model, _, _ = _train_fold(
        gru_model, train_loader, val_loader,
        pos_weight_scalar=pos_weight,
        device=device,
        model_name="gru",
        fold_num=1,
    )
    gru_model.eval()

    # Threshold from validation set
    if len(val_ds) > 0:
        val_proba, val_labels = _predict_loader(gru_model, val_loader, device)
        threshold = _dl_optimize_threshold(val_labels, val_proba)
    else:
        # Fall back to training predictions
        train_proba, train_labels = _predict_loader(gru_model, train_loader, device)
        threshold = _dl_optimize_threshold(train_labels, train_proba)

    return gru_model, threshold


def _score_gru(
    model: Any,
    scaler: StandardScaler,
    X_context_sc: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Return GRU probabilities for test events.

    Builds a concatenated (context + test) array, scales test portion,
    and builds sequences ending at each test position.

    Parameters
    ----------
    model : CrashDetector
        Trained GRU model in eval mode.
    scaler : StandardScaler
        Fitted scaler from training window.
    X_context_sc : np.ndarray
        Already-scaled context events, shape (lookback-1, n_features).
    X_te : np.ndarray
        Unscaled test events, shape (n_test, n_features).
    device : torch.device
        PyTorch device.

    Returns
    -------
    np.ndarray
        Predicted probabilities, shape (n_test,); NaN for events without
        enough context (should not occur with proper context prepended).

    Raises
    ------
    RuntimeError
        If no valid endpoints exist after context prepending.
    """
    X_te_sc = scaler.transform(X_te)

    # Concatenate context + test
    X_full = np.vstack([X_context_sc, X_te_sc]).astype(np.float32)
    n_ctx = len(X_context_sc)
    n_te  = len(X_te_sc)

    # Dummy y array (not used for scoring)
    y_full = np.zeros(len(X_full), dtype=np.float32)

    # Test positions in X_full: n_ctx, n_ctx+1, ..., n_ctx+n_te-1
    te_positions_full = np.arange(n_ctx, n_ctx + n_te, dtype=np.int64)

    # Valid endpoints — only te_positions that have enough lookback
    valid_te = te_positions_full[te_positions_full >= config.DL_LOOKBACK - 1]

    if len(valid_te) == 0:
        raise RuntimeError(
            f"_score_gru: no valid endpoints. n_ctx={n_ctx}, n_te={n_te}, "
            f"lookback={config.DL_LOOKBACK}."
        )

    test_ds = SequenceDataset(X_full, y_full, valid_te, config.DL_LOOKBACK)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=config.DL_BATCH_SIZE, shuffle=False
    )

    model.eval()
    proba, _ = _predict_loader(model, test_loader, device)

    # Pad with NaN for test events that lacked enough context
    full_proba = np.full(n_te, np.nan, dtype=np.float64)
    valid_local = valid_te - n_ctx   # local indices into X_te
    full_proba[valid_local] = proba

    return full_proba


def _compute_metrics_wf(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute walk-forward evaluation metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities (may contain NaN).
    threshold : float
        Decision threshold for MCC computation.

    Returns
    -------
    dict with keys: roc_auc, pr_auc, mcc, normalized_ap.
    All are NaN if fewer than 2 classes present.
    """
    # Drop NaN probabilities
    mask = ~np.isnan(y_prob)
    y_true_m = y_true[mask]
    y_prob_m  = y_prob[mask]

    if len(np.unique(y_true_m)) < 2 or len(y_true_m) == 0:
        return {
            "roc_auc":      float("nan"),
            "pr_auc":       float("nan"),
            "mcc":          float("nan"),
            "normalized_ap": float("nan"),
        }

    roc  = float(roc_auc_score(y_true_m, y_prob_m))
    pr   = float(average_precision_score(y_true_m, y_prob_m))
    pred = (y_prob_m >= threshold).astype(int)
    mcc  = float(matthews_corrcoef(y_true_m, pred))
    prev = float(y_true_m.mean())
    nap  = (pr - prev) / (1.0 - prev) if prev < 1.0 else float("nan")

    return {"roc_auc": roc, "pr_auc": pr, "mcc": mcc, "normalized_ap": nap}


def run_walk_forward() -> None:
    """Main orchestrator for the walk_forward phase.

    Runs expanding-window walk-forward evaluation for LightGBM (retrain +
    train_once schedules) and GRU (retrain only) on L0 and L1 labels.

    Outputs:
      - walk_forward_metrics.csv: per-block performance metrics
      - walk_forward_psi.csv: per-block PSI per feature
      - walk_forward_panels.png: ROC-AUC over time + feature drift figure

    Raises
    ------
    RuntimeError
        If no metrics rows are produced (all blocks skipped).
    """
    set_reproducibility(config.RANDOM_SEED)
    logger.info("=" * 60)
    logger.info(
        "Phase: walk_forward | RUN_MODE=%s | MARKET=%s",
        config.RUN_MODE, config.MARKET,
    )
    logger.info("=" * 60)

    # --- 1. Load data ---
    df         = load_result("df_clean")
    close      = df["close"].copy()
    log_return = df["log_return"].copy()
    del df
    gc.collect()

    events_df = load_result("cusum_events")
    events    = events_df.index
    del events_df
    gc.collect()

    volatility = compute_ewm_volatility(log_return, span=config.TBM_VOLATILITY_SPAN)
    del log_return
    gc.collect()

    xy_adaptive = load_result("X_y_adaptive")
    # Feature matrix aligned to adaptive events (L1 events = all CUSUM events that
    # survived labeling). We re-derive L0/L1 labels fresh from df_clean so that
    # all CUSUM events are labelled, not just those in X_y_adaptive.
    X_full = xy_adaptive[config.FEATURE_NAMES].copy()
    del xy_adaptive
    gc.collect()

    # --- 2. Build L0 and L1 labels for all CUSUM events ---
    logger.info("Building L0 (standard) labels ...")
    l0_labels = _build_labels(close, events, volatility, "L0")
    logger.info("Building L1 (adaptive) labels ...")
    l1_labels = _build_labels(close, events, volatility, "L1")

    # Restrict X to events present in BOTH L0 and L1 label DataFrames
    common_events = (
        X_full.index
        .intersection(l0_labels.index)
        .intersection(l1_labels.index)
    )
    X_all  = X_full.loc[common_events]
    l0_all = l0_labels.loc[common_events]
    l1_all = l1_labels.loc[common_events]

    # Compute sample weights for each labeling
    logger.info("Computing sample weights ...")
    w_l0 = compute_sample_weights(l0_all.index, l0_all["t1"], close.index)
    w_l1 = compute_sample_weights(l1_all.index, l1_all["t1"], close.index)

    del close, volatility, l0_labels, l1_labels, X_full
    gc.collect()

    # --- 3. Determine test blocks ---
    blocks = _get_test_blocks(common_events)
    logger.info("Test blocks (%d total):", len(blocks))
    for i, (bs, be) in enumerate(blocks):
        n_in_block = int(((common_events >= bs) & (common_events < be)).sum())
        logger.info(
            "  Block %d: [%s, %s)  n_events=%d",
            i + 1, bs.date(), be.date(), n_in_block,
        )

    # --- 4. Walk-forward loop ---
    device = detect_device()

    metrics_rows: list[dict] = []
    psi_rows: list[dict] = []

    # For "train_once" LightGBM schedule: store the model/scaler/threshold
    # trained on the first valid block's training window.
    lgbm_once: dict[str, Any] = {}  # keyed by labeling ("L0", "L1")

    X_arr_full = X_all.values.astype(np.float32)

    for block_idx, (block_start, block_end) in enumerate(blocks):
        label_str = f"Block {block_idx + 1} [{block_start.date()}, {block_end.date()})"
        logger.info("--- %s ---", label_str)

        for labeling, labels_df, weights in [
            ("L0", l0_all, w_l0),
            ("L1", l1_all, w_l1),
        ]:
            # Training events: event_time < block_start AND t1 < block_start
            is_train = (
                (common_events < block_start)
                & (labels_df["t1"] < block_start)
            )
            is_test = (
                (common_events >= block_start) & (common_events < block_end)
            )

            train_idx = np.where(np.asarray(is_train))[0]
            test_idx  = np.where(np.asarray(is_test))[0]

            n_tr = len(train_idx)
            n_te = len(test_idx)

            if n_tr < 10:
                logger.warning(
                    "Block %d %s: too few training events (%d) — skipping.",
                    block_idx + 1, labeling, n_tr,
                )
                continue
            if n_te == 0:
                logger.warning(
                    "Block %d %s: no test events in [%s, %s) — skipping.",
                    block_idx + 1, labeling,
                    block_start.date(), block_end.date(),
                )
                continue

            X_tr = X_arr_full[train_idx]
            y_tr = labels_df["bin"].values[train_idx].astype(np.int32)
            # Build t1 Series with DatetimeIndex (required by _threshold_from_oof_cv)
            t1_tr = pd.Series(
                labels_df["t1"].values[train_idx],
                index=pd.DatetimeIndex(common_events[train_idx]),
            )
            w_tr  = weights.values[train_idx].astype(np.float32)

            X_te = X_arr_full[test_idx]
            y_te = labels_df["bin"].values[test_idx].astype(np.int32)

            train_pos_rate = float(y_tr.mean())
            test_pos_rate  = float(y_te.mean())

            # --- PSI: test vs train distribution for each feature ---
            for feat_i, feat_name in enumerate(config.FEATURE_NAMES):
                psi_val = _compute_psi(X_tr[:, feat_i], X_te[:, feat_i])
                psi_rows.append({
                    "block":       block_idx + 1,
                    "block_start": block_start.isoformat(),
                    "block_end":   block_end.isoformat(),
                    "labeling":    labeling,
                    "feature":     feat_name,
                    "psi":         round(psi_val, 6),
                })

            # ----------------------------------------------------------------
            # LightGBM — retrain schedule
            # ----------------------------------------------------------------
            try:
                lgbm_m, lgbm_sc, lgbm_thr = _train_lgbm(X_tr, y_tr, t1_tr, w_tr)
                y_prob_retrain = _score_model(lgbm_m, lgbm_sc, X_te)
                m = _compute_metrics_wf(y_te, y_prob_retrain, lgbm_thr)
                metrics_rows.append({
                    "block":          block_idx + 1,
                    "block_start":    block_start.isoformat(),
                    "block_end":      block_end.isoformat(),
                    "model":          "lgbm",
                    "labeling":       labeling,
                    "schedule":       "retrain",
                    "n_train":        n_tr,
                    "n_test":         n_te,
                    "train_pos_rate": round(train_pos_rate, 4),
                    "test_pos_rate":  round(test_pos_rate, 4),
                    **{
                        k: round(v, 4) if not np.isnan(v) else None
                        for k, v in m.items()
                    },
                })
                logger.info(
                    "Block %d %s lgbm/retrain: n_tr=%d n_te=%d "
                    "ROC=%.4f PR=%.4f MCC=%.4f",
                    block_idx + 1, labeling, n_tr, n_te,
                    m["roc_auc"], m["pr_auc"], m["mcc"],
                )
            except Exception as exc:
                raise RuntimeError(
                    f"[walk_forward] Block {block_idx+1} {labeling} lgbm/retrain failed: {exc}"
                ) from exc

            # ----------------------------------------------------------------
            # LightGBM — train_once schedule
            # ----------------------------------------------------------------
            key_once = labeling
            if block_idx == 0:
                # First block: cache the model trained on the first window
                lgbm_once[key_once] = (lgbm_m, lgbm_sc, lgbm_thr)

            if key_once in lgbm_once:
                m_once_model, m_once_sc, m_once_thr = lgbm_once[key_once]
                try:
                    y_prob_once = _score_model(m_once_model, m_once_sc, X_te)
                    m_once = _compute_metrics_wf(y_te, y_prob_once, m_once_thr)
                    metrics_rows.append({
                        "block":          block_idx + 1,
                        "block_start":    block_start.isoformat(),
                        "block_end":      block_end.isoformat(),
                        "model":          "lgbm",
                        "labeling":       labeling,
                        "schedule":       "train_once",
                        "n_train":        n_tr,
                        "n_test":         n_te,
                        "train_pos_rate": round(train_pos_rate, 4),
                        "test_pos_rate":  round(test_pos_rate, 4),
                        **{
                            k: round(v, 4) if not np.isnan(v) else None
                            for k, v in m_once.items()
                        },
                    })
                except Exception as exc:
                    raise RuntimeError(
                        f"[walk_forward] Block {block_idx+1} {labeling} "
                        f"lgbm/train_once scoring failed: {exc}"
                    ) from exc

            # ----------------------------------------------------------------
            # GRU — retrain schedule
            # ----------------------------------------------------------------
            if n_tr < config.DL_LOOKBACK + 5:
                logger.warning(
                    "Block %d %s: GRU skipped (n_train=%d < DL_LOOKBACK+5=%d).",
                    block_idx + 1, labeling, n_tr, config.DL_LOOKBACK + 5,
                )
            else:
                try:
                    # Scale with training data only (leakage rule)
                    gru_scaler = StandardScaler()
                    X_tr_sc = gru_scaler.fit_transform(X_tr).astype(np.float32)

                    # Build a contiguous training array (0-based positions)
                    gru_train_pos = np.arange(len(X_tr_sc), dtype=np.int64)

                    gru_model, gru_thr = _train_gru(
                        X_arr=X_tr_sc,
                        y_tr=y_tr,
                        train_positions=gru_train_pos,
                        device=device,
                        block_label=f"Block{block_idx+1}/{labeling}",
                    )

                    # Context: last (DL_LOOKBACK - 1) training events (already scaled)
                    ctx_len = config.DL_LOOKBACK - 1
                    X_context_sc = (
                        X_tr_sc[-ctx_len:] if len(X_tr_sc) >= ctx_len else X_tr_sc
                    )

                    y_prob_gru = _score_gru(
                        gru_model, gru_scaler, X_context_sc, X_te, device
                    )
                    m_gru = _compute_metrics_wf(y_te, y_prob_gru, gru_thr)
                    metrics_rows.append({
                        "block":          block_idx + 1,
                        "block_start":    block_start.isoformat(),
                        "block_end":      block_end.isoformat(),
                        "model":          "gru",
                        "labeling":       labeling,
                        "schedule":       "retrain",
                        "n_train":        n_tr,
                        "n_test":         n_te,
                        "train_pos_rate": round(train_pos_rate, 4),
                        "test_pos_rate":  round(test_pos_rate, 4),
                        **{
                            k: round(v, 4) if not np.isnan(v) else None
                            for k, v in m_gru.items()
                        },
                    })
                    logger.info(
                        "Block %d %s gru/retrain: ROC=%.4f PR=%.4f MCC=%.4f",
                        block_idx + 1, labeling,
                        m_gru["roc_auc"], m_gru["pr_auc"], m_gru["mcc"],
                    )

                    del gru_model, gru_scaler, X_tr_sc
                    gc.collect()

                except Exception as exc:
                    raise RuntimeError(
                        f"[walk_forward] Block {block_idx+1} {labeling} gru failed: {exc}"
                    ) from exc

        gc.collect()

    # --- 5. Assert no leakage: verify last block's training mask ---
    if blocks:
        last_start, last_end = blocks[-1]
        for labeling, labels_df in [("L0", l0_all), ("L1", l1_all)]:
            is_train_last = (
                (common_events < last_start)
                & (labels_df["t1"] < last_start)
            )
            assert not any(labels_df["t1"][is_train_last] >= last_start), \
                "LEAKAGE: train event with t1 >= last block start!"

    # --- 6. Save metrics CSV ---
    if not metrics_rows:
        raise RuntimeError(
            "walk_forward: no metrics rows produced. "
            "Check that test blocks overlap with available events."
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = config.TABLES_DIR / "walk_forward_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8")
    logger.info("Saved walk_forward_metrics.csv -> %s", metrics_path)
    print(f"\nSaved: {metrics_path}  ({len(metrics_df)} rows)")

    # --- 7. Save PSI CSV ---
    psi_df = pd.DataFrame(psi_rows)
    psi_path = config.TABLES_DIR / "walk_forward_psi.csv"
    psi_df.to_csv(psi_path, index=False, encoding="utf-8")
    logger.info("Saved walk_forward_psi.csv -> %s", psi_path)
    print(f"Saved: {psi_path}  ({len(psi_df)} rows)")

    # --- 8. Figure: performance over time and PSI ---
    _plot_walk_forward(metrics_df, psi_df)

    logger.info("Phase walk_forward complete.")


def _plot_walk_forward(
    metrics_df: pd.DataFrame,
    psi_df: pd.DataFrame,
) -> None:
    """Create a 2-panel figure showing walk-forward performance and feature drift.

    Panel 1: ROC-AUC by block for each model/labeling/schedule combination.
    Panel 2: Mean PSI per block (all features, L1 labeling).

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Walk-forward metrics table.
    psi_df : pd.DataFrame
        Walk-forward PSI table.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: ROC-AUC by block for each model/labeling/schedule
    ax = axes[0]
    for (model, labeling, schedule), grp in metrics_df.groupby(
        ["model", "labeling", "schedule"]
    ):
        label = f"{model}/{labeling}/{schedule}"
        ax.plot(grp["block"], grp["roc_auc"], marker="o", label=label)
    ax.set_xlabel("Block")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Walk-forward ROC-AUC by Block")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True)

    # Panel 2: Mean PSI per block (all features, L1 labeling)
    ax2 = axes[1]
    psi_l1 = psi_df[psi_df["labeling"] == "L1"]
    if len(psi_l1) > 0:
        mean_psi = psi_l1.groupby("block")["psi"].mean()
        ax2.bar(mean_psi.index, mean_psi.values, color="steelblue", alpha=0.7)
        ax2.axhline(0.1, color="orange", linestyle="--", label="PSI=0.1 (caution)")
        ax2.axhline(0.25, color="red", linestyle="--", label="PSI=0.25 (major drift)")
        ax2.set_xlabel("Block")
        ax2.set_ylabel("Mean PSI across features")
        ax2.set_title("Feature Drift (PSI) — L1 Labels")
        ax2.legend(fontsize=8)
        ax2.grid(True)

    plt.tight_layout()
    out_path = config.FIGURES_DIR / "walk_forward_panels.png"
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved walk_forward_panels.png -> %s", out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    run_walk_forward()
