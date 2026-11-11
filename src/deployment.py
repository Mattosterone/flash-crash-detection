"""
deployment.py — Phase: deployment (Task 5.2 — R3.5).

Measures deployment characteristics for the four main models:
LightGBM, XGBoost, GRU, Transformer.

Measurements:
  1. Serialized model size on disk (bytes) — from the saved pickle.
  2. Peak memory during scoring of a test block (tracemalloc, stdlib).
  3. Single-event scoring latency: median and 99th percentile over
     1,000 calls (time.perf_counter).
  4. Mean training time per fold — from the saved table3 CSV files.

Scoring procedure:
  - Load X_y_adaptive.parquet; use the last N_SCORE events as the
    "test block" (N_SCORE = min(1000, n_events // 5)).
  - Fit a StandardScaler on all REMAINING events (all events before the
    test block).  This approximates a "best single-fold scaler" without
    re-running CV splits.
  - For ML models: score with model.predict_proba(X_test_scaled).
  - For DL models: build a (test_block, lookback, features) sequence
    tensor and run model.forward().

The models are loaded from PROCESSED_DATA_DIR/models/<model_name>_best.pkl.
Both ML (sklearn estimator) and DL (state_dict dict) pickles are supported.

Outputs:
  outputs/<mode>/<market>/tables/deployment.csv
  Columns: model, size_bytes, peak_memory_bytes, latency_median_ms,
           latency_p99_ms, mean_train_time_s, n_scored

Public API
----------
run_deployment()
    Main orchestrator; called by run_all.py as the deployment phase.
"""

import gc
import pickle
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.models_dl import (
    CrashDetector,
    SequenceDataset,
    TransformerDetector,
    create_dl_models,
    detect_device,
)
from src.utils import load_result, setup_logging

logger = setup_logging(__name__)

_N_LATENCY_CALLS = 1_000  # number of single-event scoring calls for latency


def _load_model_pickle(model_name: str) -> tuple[Any, int]:
    """Load model pickle from PROCESSED_DATA_DIR/models/.

    For ML models: returns a fitted sklearn estimator.
    For DL models: returns a state_dict (dict of tensors).

    Parameters
    ----------
    model_name : str
        One of "lgbm", "xgboost", "gru", "transformer".

    Returns
    -------
    tuple (model_object, size_bytes)

    Raises
    ------
    FileNotFoundError
        If the pickle does not exist.
    """
    pkl_path = config.PROCESSED_DATA_DIR / "models" / f"{model_name}_best.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Model pickle not found: {pkl_path}\n"
            f"Run models_ml and models_dl phases first."
        )
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    return obj, pkl_path.stat().st_size


def _get_training_time(model_name: str) -> float:
    """Return mean training time per fold from saved table3 CSV.

    Looks in table3_ml_part.csv for ML models and table3_dl_part.csv for DL.

    Parameters
    ----------
    model_name : str
        Model identifier (e.g. "lgbm", "gru").

    Returns
    -------
    float
        Mean training time in seconds; NaN if unavailable.
    """
    if model_name in ("lgbm", "xgboost", "rf", "logreg"):
        csv_path = config.TABLES_DIR / "table3_ml_part.csv"
    else:
        csv_path = config.TABLES_DIR / "table3_dl_part.csv"

    if not csv_path.exists():
        logger.warning(
            "table3 CSV not found: %s — training time unavailable", csv_path
        )
        return float("nan")

    tbl = pd.read_csv(csv_path, index_col=0, encoding="utf-8")
    display_name = config.MODEL_DISPLAY_NAMES.get(model_name, model_name)

    if display_name not in tbl.index:
        logger.warning(
            "Model '%s' not found in %s — training time unavailable",
            display_name, csv_path.name,
        )
        return float("nan")

    row = tbl.loc[display_name]
    if "mean_train_time_s" in row.index:
        return float(row["mean_train_time_s"])
    return float("nan")


def _measure_ml_model(
    model_name: str,
    model: Any,
    X_te_sc: np.ndarray,
    size_bytes: int,
    train_time: float,
) -> dict:
    """Measure deployment metrics for one ML model (sklearn estimator).

    Parameters
    ----------
    model_name : str
        Model identifier.
    model : sklearn estimator
        Fitted ML model.
    X_te_sc : np.ndarray
        Already-scaled test feature matrix, shape (n_test, n_features).
    size_bytes : int
        Serialized size on disk.
    train_time : float
        Mean training time per fold (NaN if unavailable).

    Returns
    -------
    dict
        Deployment metrics row.
    """
    n_scored = len(X_te_sc)

    # --- Peak memory during batch scoring ---
    tracemalloc.start()
    _ = model.predict_proba(X_te_sc)
    mem_current, mem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # --- Single-event latency (1 feature vector) ---
    single_x = X_te_sc[:1]   # shape (1, n_features)
    latencies = []
    for _ in range(_N_LATENCY_CALLS):
        t0 = time.perf_counter()
        _ = model.predict_proba(single_x)
        latencies.append(time.perf_counter() - t0)

    lat_ms = np.array(latencies) * 1_000.0  # convert to ms

    return {
        "model":             model_name,
        "size_bytes":        size_bytes,
        "peak_memory_bytes": mem_peak,
        "latency_median_ms": round(float(np.median(lat_ms)), 4),
        "latency_p99_ms":    round(float(np.percentile(lat_ms, 99)), 4),
        "mean_train_time_s": (
            round(train_time, 2) if not np.isnan(train_time) else None
        ),
        "n_scored":          n_scored,
    }


def _measure_dl_model(
    model_name: str,
    state_dict: dict,
    X_te_sc: np.ndarray,
    size_bytes: int,
    train_time: float,
    device: torch.device,
) -> dict:
    """Measure deployment metrics for one DL model (CrashDetector/TransformerDetector).

    Parameters
    ----------
    model_name : str
        Model identifier (e.g. "gru", "transformer").
    state_dict : dict
        PyTorch state dict loaded from pickle.
    X_te_sc : np.ndarray
        Already-scaled test feature matrix, shape (n_test, n_features).
    size_bytes : int
        Serialized size on disk.
    train_time : float
        Mean training time per fold (NaN if unavailable).
    device : torch.device
        PyTorch device.

    Returns
    -------
    dict
        Deployment metrics row.

    Raises
    ------
    RuntimeError
        If not enough test events to build one sequence.
    ValueError
        If model_name is not in create_dl_models output.
    """
    n_scored = len(X_te_sc)
    lookback = config.DL_LOOKBACK

    if n_scored < lookback:
        raise RuntimeError(
            f"deployment: not enough test events ({n_scored}) to build "
            f"one sequence (lookback={lookback}) for model {model_name}."
        )

    # Reconstruct model from state_dict
    dl_configs = create_dl_models(input_size=config.N_FEATURES)
    if model_name not in dl_configs:
        raise ValueError(
            f"deployment: model '{model_name}' not in create_dl_models. "
            f"Available: {list(dl_configs.keys())}"
        )
    cfg = dl_configs[model_name]
    model = cfg["model_class"](**cfg["init_kwargs"])
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    # Build a full-sequence dataset for the test block
    # Use all test events as endpoints (each requires lookback events before it)
    # Prepend (lookback - 1) context from the SAME test array for simplicity
    # (deployment measures inference only, not context assembly)
    X_ctx = X_te_sc[:lookback - 1]  # context
    X_full = np.vstack([X_ctx, X_te_sc]).astype(np.float32)
    y_dummy = np.zeros(len(X_full), dtype=np.float32)
    te_positions = np.arange(lookback - 1, len(X_full), dtype=np.int64)

    test_ds = SequenceDataset(X_full, y_dummy, te_positions, lookback)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=config.DL_BATCH_SIZE, shuffle=False
    )

    # --- Peak memory during batch scoring ---
    tracemalloc.start()
    model.eval()
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            _ = model(X_batch)
    mem_current, mem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # --- Single-event latency (one sequence at a time) ---
    # Use the last full sequence from X_full
    end = len(X_full) - 1
    start = end - lookback + 1
    single_seq = torch.tensor(
        X_full[start: end + 1], dtype=torch.float32
    ).unsqueeze(0).to(device)   # (1, lookback, features)

    latencies = []
    model.eval()
    with torch.no_grad():
        for _ in range(_N_LATENCY_CALLS):
            t0 = time.perf_counter()
            _ = model(single_seq)
            latencies.append(time.perf_counter() - t0)

    lat_ms = np.array(latencies) * 1_000.0

    del model
    gc.collect()
    if str(device) == "mps":
        torch.mps.empty_cache()
    elif str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "model":             model_name,
        "size_bytes":        size_bytes,
        "peak_memory_bytes": mem_peak,
        "latency_median_ms": round(float(np.median(lat_ms)), 4),
        "latency_p99_ms":    round(float(np.percentile(lat_ms, 99)), 4),
        "mean_train_time_s": (
            round(train_time, 2) if not np.isnan(train_time) else None
        ),
        "n_scored":          n_scored,
    }


def run_deployment() -> None:
    """Main orchestrator for the deployment phase.

    Loads the feature matrix, prepares a test block, loads saved model
    pickles, and measures size, memory, and latency for each model.

    Outputs:
      - deployment.csv: one row per model with deployment metrics

    Raises
    ------
    RuntimeError
        If model pickles are missing or test block is too small.
    """
    logger.info("=" * 60)
    logger.info(
        "Phase: deployment | RUN_MODE=%s | MARKET=%s",
        config.RUN_MODE, config.MARKET,
    )
    logger.info("=" * 60)

    # --- 1. Load feature matrix ---
    xy = load_result("X_y_adaptive")
    X_all = xy[config.FEATURE_NAMES].values.astype(np.float32)
    del xy
    gc.collect()

    n_total = len(X_all)
    n_test  = max(1, min(1000, n_total // 5))
    n_train = n_total - n_test

    logger.info(
        "Deployment data: n_total=%d, n_train=%d, n_test=%d",
        n_total, n_train, n_test,
    )

    if n_train < 10:
        raise RuntimeError(
            f"deployment: too few training events ({n_train}) to fit scaler. "
            "Ensure the pipeline and features phases have been run."
        )

    X_tr_raw = X_all[:n_train]
    X_te_raw = X_all[n_train:]

    # Fit scaler on training portion (leakage rule — test not seen during fit)
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_te_sc = scaler.transform(X_te_raw).astype(np.float32)
    del X_tr_raw, X_all
    gc.collect()

    device = detect_device()

    ML_MODELS = ["lgbm", "xgboost"]
    DL_MODELS = ["gru", "transformer"]

    rows: list[dict] = []

    # --- 2. Measure ML models ---
    for model_name in ML_MODELS:
        logger.info("Measuring %s ...", model_name)
        try:
            model_obj, size_bytes = _load_model_pickle(model_name)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"deployment: cannot measure {model_name}. "
                f"Original error: {exc}"
            ) from exc

        train_time = _get_training_time(model_name)
        row = _measure_ml_model(model_name, model_obj, X_te_sc, size_bytes, train_time)
        rows.append(row)
        logger.info(
            "%s: size=%d B  mem=%d B  lat_med=%.3f ms  lat_p99=%.3f ms  train=%s s",
            model_name,
            row["size_bytes"],
            row["peak_memory_bytes"],
            row["latency_median_ms"],
            row["latency_p99_ms"],
            row["mean_train_time_s"] if row["mean_train_time_s"] is not None else "nan",
        )
        del model_obj
        gc.collect()

    # --- 3. Measure DL models ---
    for model_name in DL_MODELS:
        logger.info("Measuring %s ...", model_name)
        try:
            state_dict, size_bytes = _load_model_pickle(model_name)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"deployment: cannot measure {model_name}. "
                f"Original error: {exc}"
            ) from exc

        train_time = _get_training_time(model_name)
        row = _measure_dl_model(
            model_name, state_dict, X_te_sc,
            size_bytes, train_time, device,
        )
        rows.append(row)
        logger.info(
            "%s: size=%d B  mem=%d B  lat_med=%.3f ms  lat_p99=%.3f ms  train=%s s",
            model_name,
            row["size_bytes"],
            row["peak_memory_bytes"],
            row["latency_median_ms"],
            row["latency_p99_ms"],
            row["mean_train_time_s"] if row["mean_train_time_s"] is not None else "nan",
        )
        del state_dict
        gc.collect()

    # --- 4. Save deployment.csv ---
    dep_df = pd.DataFrame(rows)
    out_path = config.TABLES_DIR / "deployment.csv"
    dep_df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved deployment.csv -> %s", out_path)
    print(f"\nSaved: {out_path}")
    print(dep_df.to_string(index=False))

    logger.info("Phase deployment complete.")


if __name__ == "__main__":
    run_deployment()
