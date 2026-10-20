"""
walk_forward.py — E7: Walk-forward validation with deployment metrics.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Runs monthly out-of-sample evaluation with four retrain schedules:
  - never  : fit once on all pre-2021 data, never retrain
  - 12m    : retrain every 12 months
  - 3m     : retrain every 3 months
  - 1m     : retrain every month (full expanding window)

LightGBM is evaluated for all schedules.
GRU is evaluated for {never, 3m} only.

Deployment metrics (serialized size, peak RSS, p50/p99 latency) are
computed for LightGBM, XGBoost, and GRU using the final trained model.

Public API
----------
run_walk_forward(df_clean, events, X, t1, weights)
    Main entry point: monthly walk-forward loop + deployment metrics.
"""

import gc
import io
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.stats import prevalence_metrics
from src.utils import setup_logging

logger = setup_logging(__name__)

_PSI_BINS: int = config.WF_PSI_BINS
_LATENCY_REPS: int = config.WF_DEPLOY_LATENCY_REPS

# Retrain schedules that DL models run for
_DL_SCHEDULES: set[str] = {"never", "3m"}


# ======================================================================
# MONTHLY BLOCK HELPERS
# ======================================================================

def _build_test_months(
    events_index: pd.DatetimeIndex,
    light_mode: bool,
) -> pd.PeriodIndex:
    """Build PeriodIndex of monthly test blocks.

    Full mode: 2021-01 through 2025-03.
    Light mode: last SMOKE["WALK_FORWARD_TEST_MONTHS"] months of available data.
    """
    if light_mode:
        n = config.SMOKE["WALK_FORWARD_TEST_MONTHS"]
        last_month = events_index.max().to_period("M")
        first_month = last_month - (n - 1)
        return pd.period_range(first_month, last_month, freq="M")
    else:
        start = pd.Period("2021-01", freq="M")
        end = pd.Period("2025-03", freq="M")
        return pd.period_range(start, end, freq="M")


def _should_retrain(schedule: str, month_idx: int) -> bool:
    """Return True if the model should be retrained before this test month."""
    if schedule == "never":
        return False
    if schedule == "1m":
        return True
    if schedule == "12m":
        return month_idx % 12 == 0
    if schedule == "3m":
        return month_idx % 3 == 0
    raise ValueError(f"Unknown retrain schedule: {schedule!r}")


# ======================================================================
# PSI
# ======================================================================

def _compute_psi_feature(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = _PSI_BINS,
) -> float:
    """Population Stability Index for one feature.

    PSI = sum_j (actual_j% - expected_j%) * ln(actual_j% / expected_j%)

    Returns np.nan if computation fails (e.g., all-zero actual bucket).
    """
    eps = 1e-8
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    if max_val <= min_val:
        return 0.0

    bins = np.linspace(min_val, max_val, n_bins + 1)
    expected_hist, _ = np.histogram(expected, bins=bins)
    actual_hist, _   = np.histogram(actual,   bins=bins)

    expected_pct = (expected_hist + eps) / (expected_hist.sum() + eps * n_bins)
    actual_pct   = (actual_hist   + eps) / (actual_hist.sum()   + eps * n_bins)

    psi = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
    return psi


def compute_psi(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    n_bins: int = _PSI_BINS,
) -> dict[str, float]:
    """Compute PSI per feature between training window and test window."""
    result: dict[str, float] = {}
    for i, fname in enumerate(feature_names):
        result[fname] = _compute_psi_feature(X_train[:, i], X_test[:, i], n_bins)
    result["mean_psi"] = float(np.nanmean(list(result.values())))
    return result


# ======================================================================
# ML MODEL FACTORIES
# ======================================================================

def _make_lgbm(n_neg: int, n_pos: int) -> LGBMClassifier:
    """Create LightGBM with balanced class weight (dynamic scale)."""
    params = dict(config.LGBM_PARAMS)
    # class_weight='balanced' handles imbalance; n_neg/n_pos not needed
    return LGBMClassifier(**params)


def _make_xgb(n_neg: int, n_pos: int) -> XGBClassifier:
    """Create XGBoost with dynamically computed scale_pos_weight."""
    params = dict(config.XGBOOST_PARAMS)
    params["scale_pos_weight"] = max(1.0, n_neg / max(1, n_pos))
    return XGBClassifier(**params)


def _fit_ml_model(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: Optional[np.ndarray] = None,
) -> object:
    """Fit a ML model (lgbm or xgboost) on training data."""
    n_pos = int(y_tr.sum())
    n_neg = int(len(y_tr) - n_pos)

    if model_name == "lgbm":
        clf = _make_lgbm(n_neg, n_pos)
    elif model_name == "xgboost":
        clf = _make_xgb(n_neg, n_pos)
    else:
        raise ValueError(f"Unknown ML model: {model_name!r}")

    fit_kwargs: dict = {}
    if w_tr is not None:
        fit_kwargs["sample_weight"] = w_tr

    clf.fit(X_tr, y_tr, **fit_kwargs)
    return clf


# ======================================================================
# DL (GRU) HELPERS
# ======================================================================

def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _fit_gru_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    lookback: int,
    input_size: int,
) -> object:
    """Fit GRU on training data.  Returns the trained model in eval mode."""
    from src.models_dl import CrashDetector, SequenceDataset

    device = _get_device()
    model = CrashDetector(
        input_size=input_size,
        hidden_size=config.DL_HIDDEN_SIZE,
        num_layers=config.DL_NUM_LAYERS,
        dropout=config.DL_DROPOUT,
        rnn_type="GRU",
    ).to(device)

    # Build sequence dataset
    ds = SequenceDataset(X_tr, y_tr, np.arange(len(X_tr)), lookback)
    if len(ds) < 2:
        logger.warning("_fit_gru_model: dataset too small (%d samples), skipping GRU fit", len(ds))
        return model

    val_split = max(lookback * 2, int(0.2 * len(ds)))
    X_val_arr = X_tr[len(X_tr) - val_split:]
    y_val_arr = y_tr[len(y_tr) - val_split:]
    train_ds = SequenceDataset(X_tr[:-val_split], y_tr[:-val_split], np.arange(len(X_tr) - val_split), lookback)
    val_ds   = SequenceDataset(X_val_arr, y_val_arr, np.arange(len(X_val_arr)), lookback)

    if len(train_ds) == 0:
        logger.warning("_fit_gru_model: train_ds empty after val split, using full ds")
        train_ds = ds

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=config.DL_BATCH_SIZE, shuffle=False, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=config.DL_BATCH_SIZE, shuffle=False, drop_last=False
    ) if len(val_ds) > 0 else None

    n_neg = int((y_tr == 0).sum())
    n_pos = int((y_tr == 1).sum())
    pw_val = n_neg / max(n_pos, 1)
    pos_weight = torch.tensor([pw_val], dtype=torch.float32, device=device)
    criterion  = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(
        model.parameters(), lr=config.DL_LEARNING_RATE, weight_decay=config.DL_WEIGHT_DECAY
    )
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss = float("inf")
    best_state    = None
    patience_ctr  = 0

    for epoch in range(config.DL_MAX_EPOCHS):
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.squeeze(-1).to(device)
            optimizer.zero_grad()
            # CrashDetector returns sigmoid output; use BCELoss instead
            out = model(Xb).squeeze(-1)
            # Convert sigmoid output back to logit for BCEWithLogitsLoss
            out_logit = torch.log(out / (1 - out + 1e-8) + 1e-8)
            loss = criterion(out_logit, yb.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.DL_GRAD_CLIP)
            optimizer.step()

        # Validation
        if val_loader is not None:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for Xb, yb in val_loader:
                    Xb, yb = Xb.to(device), yb.squeeze(-1).to(device)
                    out = model(Xb).squeeze(-1)
                    out_logit = torch.log(out / (1 - out + 1e-8) + 1e-8)
                    val_losses.append(criterion(out_logit, yb.float()).item())
            val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
            scheduler.step(val_loss)

            if val_loss < best_val_loss - config.DL_MIN_DELTA:
                best_val_loss = val_loss
                best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_ctr  = 0
            else:
                patience_ctr += 1

            if patience_ctr >= config.DL_PATIENCE:
                logger.debug("_fit_gru_model: early stopping at epoch %d", epoch + 1)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _predict_gru(
    model: object,
    X: np.ndarray,
    lookback: int,
    context: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return predicted probabilities for GRU over X.

    Prepends *context* rows (the last `lookback-1` training rows) so the
    first test events have full sequence context.
    """
    from src.models_dl import SequenceDataset

    device = _get_device()
    if context is not None and len(context) > 0:
        X_full = np.concatenate([context[-(lookback - 1):], X], axis=0)
        # labels are irrelevant; use zeros
        y_full = np.zeros(len(X_full), dtype=np.int32)
        ds = SequenceDataset(X_full, y_full, np.arange(len(X_full)), lookback)
    else:
        ds = SequenceDataset(X, np.zeros(len(X), dtype=np.int32), np.arange(len(X)), lookback)

    if len(ds) == 0:
        return np.full(len(X), float("nan"))

    loader = torch.utils.data.DataLoader(
        ds, batch_size=config.DL_BATCH_SIZE, shuffle=False
    )
    probs: list[np.ndarray] = []
    model_obj = model
    model_obj.to(device)
    model_obj.eval()
    with torch.no_grad():
        for Xb, _ in loader:
            probs.append(model_obj(Xb.to(device)).squeeze(-1).cpu().numpy())

    pred = np.concatenate(probs)
    # SequenceDataset drops first (lookback-1) entries; align with X
    n_pad = len(X) - len(pred)
    if n_pad > 0:
        pred = np.concatenate([np.full(n_pad, float("nan")), pred])
    return pred


# ======================================================================
# THRESHOLD OPTIMISATION (per walk-forward training window)
# ======================================================================

def _optimize_threshold_wf(
    model: object,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    model_name: str,
    lookback: int,
) -> float:
    """Find the F1-optimal threshold on the training set."""
    if model_name in ("lgbm", "xgboost"):
        proba = model.predict_proba(X_tr)[:, 1]
    else:
        proba = _predict_gru(model, X_tr, lookback)
        proba = proba[~np.isnan(proba)]
        if len(proba) == 0:
            return 0.5

    from sklearn.metrics import f1_score
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.01, 0.99, 100):
        f1 = f1_score(y_tr[:len(proba)], (proba >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr


# ======================================================================
# DEPLOYMENT METRICS
# ======================================================================

def _deployment_metrics(
    model: object,
    model_name: str,
    X_example: np.ndarray,
    scaler: StandardScaler,
    lookback: int = 20,
) -> dict[str, float]:
    """Measure serialized size, peak RSS, and p50/p99 single-event latency.

    Parameters
    ----------
    model : fitted model object (LGBMClassifier, XGBClassifier, or GRU nn.Module)
    model_name : str  'lgbm', 'xgboost', or 'gru'
    X_example : np.ndarray  A batch of lookback rows (1 event worth of context)
    scaler : StandardScaler  Scaler fit on training data
    lookback : int  GRU lookback length

    Returns
    -------
    dict with keys: serialized_bytes, rss_delta_mb, latency_p50_ms, latency_p99_ms
    """
    try:
        import psutil
        import os
    except ImportError:
        logger.warning("psutil not installed; deployment metrics skipped")
        return {
            "serialized_bytes": 0,
            "rss_delta_mb": float("nan"),
            "latency_p50_ms": float("nan"),
            "latency_p99_ms": float("nan"),
        }

    process = psutil.Process(os.getpid())

    # ---- Serialized size ----
    buf = io.BytesIO()
    if model_name in ("lgbm", "xgboost"):
        joblib.dump(model, buf)
        serialized_bytes = buf.tell()
    else:  # GRU
        torch.save(model.state_dict(), buf)
        serialized_bytes = buf.tell()

    # ---- Latency (single event) ----
    # Prepare a single-event feature vector
    x_single = scaler.transform(X_example[-lookback:])  # (lookback, n_feat)

    reps = _LATENCY_REPS
    latencies_ms: list[float] = []

    if model_name in ("lgbm", "xgboost"):
        x_row = x_single[-1:, :]  # single row for ML
        rss_before = process.memory_info().rss
        for _ in range(reps):
            t0 = time.perf_counter()
            model.predict_proba(x_row)
            latencies_ms.append((time.perf_counter() - t0) * 1e3)
        rss_after = process.memory_info().rss
    else:
        device = _get_device()
        x_seq = torch.tensor(x_single[np.newaxis, :, :], dtype=torch.float32).to(device)
        model.to(device)
        model.eval()
        rss_before = process.memory_info().rss
        with torch.no_grad():
            for _ in range(reps):
                t0 = time.perf_counter()
                model(x_seq)
                latencies_ms.append((time.perf_counter() - t0) * 1e3)
        rss_after = process.memory_info().rss

    rss_delta_mb = (rss_after - rss_before) / (1024 ** 2)
    arr = np.array(latencies_ms)
    return {
        "serialized_bytes": serialized_bytes,
        "rss_delta_mb":     float(rss_delta_mb),
        "latency_p50_ms":   float(np.percentile(arr, 50)),
        "latency_p99_ms":   float(np.percentile(arr, 99)),
    }


# ======================================================================
# MAIN WALK-FORWARD LOOP
# ======================================================================

def run_walk_forward(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
    X: pd.DataFrame,
    t1: pd.Series,
    weights: pd.Series,
) -> None:
    """Walk-forward experiment (E7).

    Parameters
    ----------
    df_clean : pd.DataFrame
        Cleaned OHLCV bars (DatetimeIndex, 1-min).
    events : pd.DatetimeIndex
        CUSUM-triggered event timestamps (index of X).
    X : pd.DataFrame
        Feature matrix indexed by event_time (aligned with *events*).
    t1 : pd.Series
        Label end-times, indexed by event_time.
    weights : pd.Series
        Sample weights (concurrency-based), indexed by event_time.
    """
    logger.info("=" * 60)
    logger.info("E7: Walk-forward experiment starting")
    logger.info("=" * 60)

    light_mode = config.LIGHTWEIGHT_MODE
    test_months = _build_test_months(X.index, light_mode)
    logger.info("Test months: %s → %s (%d months)", test_months[0], test_months[-1], len(test_months))

    feature_names = list(X.columns)
    X_arr = X.values.astype(np.float32)
    event_times = X.index

    # Load adaptive labels (baseline A1)
    labels_path = config.PROCESSED_DATA_DIR / "labels_adaptive.parquet"
    if not labels_path.exists():
        logger.error("labels_adaptive.parquet not found at %s — aborting E7", labels_path)
        return
    labels_df = pd.read_parquet(labels_path)
    y_full = labels_df["bin"].reindex(event_times).values.astype(np.int32)

    # Determine which schedules to run per model
    schedule_model_pairs: list[tuple[str, str]] = []
    for schedule in config.WF_RETRAIN_SCHEDULES:
        for model_name in config.WF_MODELS_ML:
            schedule_model_pairs.append((schedule, model_name))
        for model_name in config.WF_MODELS_DL:
            if schedule in _DL_SCHEDULES:
                schedule_model_pairs.append((schedule, model_name))

    logger.info(
        "Running %d (schedule, model) pairs: %s",
        len(schedule_model_pairs),
        [(s, m) for s, m in schedule_model_pairs],
    )

    # Effective DL lookback
    lookback = 10 if light_mode else config.DL_LOOKBACK

    # Storage for all monthly results
    monthly_rows: list[dict] = []
    psi_rows:     list[dict] = []
    oof_rows:     list[dict] = []

    # Deployment metrics — computed once after walk-forward for last trained model
    deploy_rows: list[dict] = []

    for schedule, model_name in schedule_model_pairs:
        logger.info("--- schedule=%s model=%s ---", schedule, model_name)
        is_dl = model_name in ("gru", "lstm", "rnn", "transformer", "tcn")

        # We keep a reference to the last trained model + scaler for deployment metrics
        last_model = None
        last_scaler: Optional[StandardScaler] = None
        last_X_tr: Optional[np.ndarray] = None

        # t1 is stored tz-naive in parquet regardless of index timezone;
        # use tz-naive timestamps for all t1 comparisons to avoid
        # "Cannot compare tz-naive and tz-aware" errors.
        first_ts = test_months[0].to_timestamp()  # tz-naive

        # Mask: events whose labels ended before the first test month
        t1_aligned = t1.reindex(event_times)
        # Strip tz if t1 somehow acquired one (defensive)
        if hasattr(t1_aligned, "dt") and t1_aligned.dt.tz is not None:
            t1_aligned = t1_aligned.dt.tz_localize(None)
        train_mask_init = t1_aligned < first_ts

        current_model = None
        current_scaler: Optional[StandardScaler] = None
        current_train_end: Optional[pd.Timestamp] = None  # for PSI

        for month_idx, month in enumerate(test_months):
            test_start_ts = month.to_timestamp()
            test_end_ts   = (month + 1).to_timestamp()

            # Build train mask: events with t1 < test_start (expanding)
            train_mask = t1_aligned < test_start_ts
            X_tr_full = X_arr[train_mask]
            y_tr_full = y_full[train_mask]
            w_tr_full = weights.reindex(event_times).values[train_mask]

            # Test mask: events starting in this month.
            # Strip tz from UTC-aware index so np.datetime64(tz_naive_ts) comparison works.
            ev_arr = (event_times.tz_localize(None) if event_times.tz is not None
                      else event_times).to_numpy()
            test_mask = (ev_arr >= np.datetime64(test_start_ts)) & \
                        (ev_arr < np.datetime64(test_end_ts))
            X_te = X_arr[test_mask]
            y_te = y_full[test_mask]
            ev_te = event_times[test_mask]

            if len(X_te) == 0 or len(X_tr_full) < 10:
                logger.debug("Skipping %s (no test events or insufficient train)", month)
                continue

            # Decide whether to (re)train
            needs_fit = (current_model is None) or _should_retrain(schedule, month_idx)

            if needs_fit:
                if len(X_tr_full) == 0:
                    logger.warning("No training data before %s, skipping", test_start_ts)
                    continue

                # Fit scaler on training data
                scaler = StandardScaler()
                X_tr_sc = scaler.fit_transform(X_tr_full)

                if is_dl:
                    current_model = _fit_gru_model(
                        X_tr_sc, y_tr_full, lookback, X_arr.shape[1]
                    )
                else:
                    current_model = _fit_ml_model(
                        model_name, X_tr_sc, y_tr_full, w_tr_full
                    )

                current_scaler = scaler
                current_train_end = test_start_ts
                last_model  = current_model
                last_scaler = current_scaler
                last_X_tr   = X_tr_sc

            # Transform test data with training scaler
            X_te_sc = current_scaler.transform(X_te)

            # Predict
            if is_dl:
                context = current_scaler.transform(X_tr_full) if len(X_tr_full) > 0 else None
                proba = _predict_gru(current_model, X_te_sc, lookback, context)
            else:
                proba = current_model.predict_proba(X_te_sc)[:, 1]

            valid = ~np.isnan(proba)
            if valid.sum() == 0:
                continue

            # Optimise threshold on training window
            thr = _optimize_threshold_wf(
                current_model,
                current_scaler.transform(X_tr_full),
                y_tr_full,
                model_name,
                lookback,
            )

            # Monthly metrics
            m_proba = proba[valid]
            m_y     = y_te[valid]
            m_ev    = ev_te[valid]
            metrics = prevalence_metrics(m_y, m_proba, thr)

            row = {
                "month":          str(month),
                "model":          model_name,
                "schedule":       schedule,
                "n_test":         int(valid.sum()),
                "n_train":        int(train_mask.sum()),
                "threshold":      thr,
            }
            row.update(metrics)
            monthly_rows.append(row)

            # PSI vs training window
            if current_scaler is not None and last_X_tr is not None and len(last_X_tr) > 0:
                psi_vals = compute_psi(last_X_tr, X_te_sc, feature_names)
                psi_row = {
                    "month": str(month),
                    "model": model_name,
                    "schedule": schedule,
                }
                psi_row.update(psi_vals)
                psi_rows.append(psi_row)

            # OOF storage
            for i, evt in enumerate(m_ev):
                oof_rows.append({
                    "event_time":    evt,
                    "month":         str(month),
                    "y":             int(m_y[i]),
                    "proba":         float(m_proba[i]),
                    "threshold":     float(thr),
                    "model":         model_name,
                    "schedule":      schedule,
                    "label_variant": "A1",
                    "run_mode":      config.RUN_MODE,
                })

        # Deployment metrics for the last trained model
        if last_model is not None and last_scaler is not None:
            try:
                # Grab the last test month's data as a sample input
                last_month = test_months[-1]
                last_start = last_month.to_timestamp()
                last_end   = (last_month + 1).to_timestamp()
                ev_arr2 = (event_times.tz_localize(None) if event_times.tz is not None
                           else event_times).to_numpy()
                last_test_mask = (ev_arr2 >= np.datetime64(last_start)) & \
                                 (ev_arr2 < np.datetime64(last_end))
                X_sample = X_arr[last_test_mask]
                if len(X_sample) < lookback:
                    # Fall back to last `lookback` rows of full array
                    X_sample = X_arr[-lookback:]
                deploy = _deployment_metrics(
                    last_model, model_name, X_sample, last_scaler, lookback
                )
                deploy["model"]    = model_name
                deploy["schedule"] = schedule
                deploy_rows.append(deploy)
            except Exception as exc:
                logger.warning("Deployment metrics failed for %s/%s: %s", model_name, schedule, exc)

        gc.collect()

    # ---- Save outputs ----
    exp_dir = config.EXPERIMENTS_DIR
    suffix = "_TINY" if config.TINY_MODE else ("_LIGHT" if config.LIGHTWEIGHT_MODE else "")

    # Monthly metrics table
    if monthly_rows:
        df_monthly = pd.DataFrame(monthly_rows)
        out = config.table_path("e7_monthly_metrics")
        df_monthly.to_csv(out, index=False)
        logger.info("E7 monthly metrics → %s (%d rows)", out, len(df_monthly))

    # PSI table
    if psi_rows:
        df_psi = pd.DataFrame(psi_rows)
        out = config.table_path("e7_psi")
        df_psi.to_csv(out, index=False)
        logger.info("E7 PSI table → %s (%d rows)", out, len(df_psi))

    # Deployment metrics
    if deploy_rows:
        df_deploy = pd.DataFrame(deploy_rows)
        out = config.table_path("e7_deployment")
        df_deploy.to_csv(out, index=False)
        logger.info("E7 deployment metrics → %s", out)
        logger.info("\n%s", df_deploy.to_string(index=False))

    # OOF predictions
    if oof_rows:
        df_oof = pd.DataFrame(oof_rows)
        oof_path = config.OOF_DIR / f"oof_walk_forward{suffix}.parquet"
        df_oof.to_parquet(oof_path, index=False)
        logger.info("E7 OOF predictions → %s (%d rows)", oof_path, len(df_oof))

    logger.info("E7 walk-forward complete.")


# ======================================================================
# ENTRY POINT
# ======================================================================

def main() -> None:
    """Run E7 walk-forward experiment as a standalone module."""
    from src.utils import set_reproducibility

    set_reproducibility(config.RANDOM_SEED)

    proc_dir = config.PROCESSED_DATA_DIR
    required = ["X_y_adaptive.parquet", "df_clean.parquet", "cusum_events.parquet"]
    for fname in required:
        if not (proc_dir / fname).exists():
            logger.error("Required file missing: %s/%s — run pipeline first", proc_dir, fname)
            sys.exit(1)

    logger.info("Loading data for E7 walk-forward...")
    X_y    = pd.read_parquet(proc_dir / "X_y_adaptive.parquet")
    df_cln = pd.read_parquet(proc_dir / "df_clean.parquet")
    events = pd.read_parquet(proc_dir / "cusum_events.parquet").index

    feature_cols = config.FEATURE_NAMES
    X = X_y[feature_cols].astype(np.float32)
    t1 = X_y["t1"] if "t1" in X_y.columns else X_y.index.to_series() + pd.Timedelta(hours=1)

    # Sample weights
    weights_path = proc_dir / "sample_weights.parquet"
    if weights_path.exists():
        weights = pd.read_parquet(weights_path)["weight"]
    else:
        weights = pd.Series(
            np.ones(len(X), dtype=np.float32),
            index=X.index, name="weight"
        )

    run_walk_forward(df_cln, events, X, t1, weights)


if __name__ == "__main__":
    main()
