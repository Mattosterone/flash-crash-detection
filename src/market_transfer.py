"""
market_transfer.py — E10: Cross-market transfer validation (ETH/USD).
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Trains the full label-variant ablation (A0, A1, A5, A3) × models
(LightGBM, XGBoost, GRU) on ETH/USD data using EURUSD parameters
unchanged.  This tests whether the flash-crash-detection framework
generalises to a more volatile crypto market.

To run:
    FCD_MARKET=ETHUSD python -m src.market_transfer

Results are written to results/revision_<mode>/ETHUSD/

The module also loads the best EURUSD results for comparison and saves
a side-by-side table (requires EURUSD results to already exist).

Public API
----------
run_market_transfer(df_clean, events, X, t1, weights)
    Main entry point; runs E10 and saves all outputs.
"""

import gc
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.label_experiments import compute_variant_labels, _train_fixed_cv, _make_models
from src.purged_cv import PurgedEmbargoKFold
from src.stats import prevalence_metrics, block_bootstrap_diff
from src.targets import y_star
from src.utils import setup_logging

logger = setup_logging(__name__)

# Variants to evaluate in E10
_E10_VARIANTS: list[str] = ["A0", "A1", "A5", "A3"]

# Models to evaluate in E10
_E10_ML_MODELS: list[str] = ["lgbm", "xgboost"]
_E10_DL_MODELS: list[str] = ["gru"]

# Generalisation criterion: ETHUSD PR-AUC within this fraction of EURUSD
_GENERALIZATION_THRESHOLD: float = 0.10   # ±10%


# ======================================================================
# GENERALIZATION CRITERION CHECK
# ======================================================================

def _check_generalization(
    eurusd_metrics: Optional[pd.DataFrame],
    ethusd_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Check whether ETHUSD results are within ±THRESHOLD of EURUSD.

    Parameters
    ----------
    eurusd_metrics : pd.DataFrame or None
        EURUSD metric summary (may be None if not available).
    ethusd_metrics : pd.DataFrame
        ETHUSD metric summary from this run.

    Returns
    -------
    pd.DataFrame  Comparison table with a 'generalizes' column.
    """
    rows: list[dict] = []

    eth_agg = (
        ethusd_metrics.groupby(["variant", "model"])["pr_auc"]
        .mean()
        .reset_index()
        .rename(columns={"pr_auc": "ethusd_pr_auc"})
    )

    if eurusd_metrics is not None and not eurusd_metrics.empty:
        eur_agg = (
            eurusd_metrics.groupby(["variant", "model"])["pr_auc"]
            .mean()
            .reset_index()
            .rename(columns={"pr_auc": "eurusd_pr_auc"})
        )
        merged = eth_agg.merge(eur_agg, on=["variant", "model"], how="left")
        merged["rel_diff"] = (merged["ethusd_pr_auc"] - merged["eurusd_pr_auc"]) / (
            merged["eurusd_pr_auc"].replace(0, float("nan"))
        )
        merged["generalizes"] = merged["rel_diff"].abs() <= _GENERALIZATION_THRESHOLD
    else:
        merged = eth_agg.copy()
        merged["eurusd_pr_auc"] = float("nan")
        merged["rel_diff"]      = float("nan")
        merged["generalizes"]   = float("nan")

    return merged


# ======================================================================
# MAIN E10 FUNCTION
# ======================================================================

def run_market_transfer(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
    X: pd.DataFrame,
    t1: pd.Series,
    weights: pd.Series,
) -> None:
    """Run E10 cross-market transfer experiment.

    Parameters
    ----------
    df_clean : pd.DataFrame
        Cleaned OHLCV bars for ETHUSD (or current market).
    events : pd.DatetimeIndex
        CUSUM-triggered event timestamps.
    X : pd.DataFrame
        Feature matrix indexed by event_time.
    t1 : pd.Series
        Label end-times indexed by event_time.
    weights : pd.Series
        Sample weights indexed by event_time.
    """
    if config.MARKET != "ETHUSD":
        logger.warning(
            "run_market_transfer called with MARKET=%s (expected ETHUSD). "
            "Proceeding anyway — results saved to %s.",
            config.MARKET, config.RESULTS_DIR,
        )

    logger.info("=" * 60)
    logger.info("E10: Market transfer experiment — %s", config.MARKET)
    logger.info("=" * 60)

    # Precompute volatility for label computation
    if "log_return" not in df_clean.columns:
        df_clean = df_clean.copy()
        df_clean["log_return"] = np.log(df_clean["close"] / df_clean["close"].shift(1))

    volatility = (
        df_clean["log_return"]
        .ewm(span=config.VOLATILITY_EWM_SPAN, min_periods=10)
        .std()
    )

    feature_names = list(X.columns)
    X_arr = X.values.astype(np.float32)

    cv = PurgedEmbargoKFold(
        n_splits=config.CV_N_SPLITS,
        t1=t1,
        embargo_pct=config.CV_PCT_EMBARGO,
    )

    all_rows:  list[dict] = []
    oof_rows:  list[dict] = []
    ystar_rows: list[dict] = []

    # ------------------------------------------------------------------
    # Compute Y* once (market-specific but same formula as EURUSD)
    # ------------------------------------------------------------------
    try:
        ystar_series = y_star(df_clean, events, horizon=config.TBM_HORIZON_BARS)
    except Exception as exc:
        logger.warning("Y* computation failed: %s — skipping Y* validation", exc)
        ystar_series = None

    # ------------------------------------------------------------------
    # Loop over label variants × models
    # ------------------------------------------------------------------
    for variant_id in _E10_VARIANTS:
        variant_cfg = config.LABEL_VARIANTS.get(variant_id)
        if variant_cfg is None:
            logger.warning("Variant %s not found in config.LABEL_VARIANTS — skipping", variant_id)
            continue

        logger.info("--- Variant %s: %s ---", variant_id, variant_cfg.get("description", ""))

        # Compute labels for this variant
        try:
            labels_df = compute_variant_labels(
                close=df_clean["close"],
                events=events,
                volatility=volatility,
                variant_id=variant_id,
                variant_cfg=variant_cfg,
                df_clean=df_clean,
            )
        except Exception as exc:
            logger.error("Label computation failed for variant %s: %s", variant_id, exc)
            continue

        if labels_df is None or len(labels_df) == 0:
            logger.warning("Empty labels for variant %s — skipping", variant_id)
            continue

        # Align with feature matrix
        common_idx = X.index.intersection(labels_df.index)
        if len(common_idx) == 0:
            logger.warning("No common events between X and labels for %s", variant_id)
            continue

        X_v = X.loc[common_idx].values.astype(np.float32)
        y_v = labels_df.loc[common_idx, "bin"].values.astype(np.int32)
        t1_v = t1.reindex(common_idx)
        w_v  = weights.reindex(common_idx).values

        # Y* correlation for this variant
        if ystar_series is not None:
            ystar_common = ystar_series.reindex(common_idx).dropna()
            if len(ystar_common) > 0:
                y_tbm_aligned = labels_df.loc[ystar_common.index, "bin"]
                agreement = float((y_tbm_aligned.values == ystar_common.values).mean())
                ystar_rows.append({
                    "market":     config.MARKET,
                    "variant":    variant_id,
                    "n_events":   len(ystar_common),
                    "ystar_rate": float(ystar_common.mean()),
                    "tbm_rate":   float(y_tbm_aligned.mean()),
                    "agreement":  agreement,
                })

        cv_v = PurgedEmbargoKFold(
            n_splits=config.CV_N_SPLITS,
            t1=t1_v,
            embargo_pct=config.CV_PCT_EMBARGO,
        )

        # Build label Series and DataFrame for _train_fixed_cv
        X_v_df = pd.DataFrame(X_v, index=common_idx, columns=feature_names)
        y_v_s  = pd.Series(y_v,  index=common_idx, name="label")
        t1_v_s = t1_v.copy()
        t1_v_s.index = common_idx
        w_v_s  = pd.Series(w_v,  index=common_idx, name="weight")

        # ML models
        models_dict = _make_models()
        for model_name in _E10_ML_MODELS:
            if model_name not in models_dict:
                logger.warning("Model %s not in _make_models() — skipping", model_name)
                continue
            logger.info("  Model: %s", model_name)
            result = _train_fixed_cv(
                X_v_df, y_v_s, t1_v_s, w_v_s,
                model_name=model_name,
                model=models_dict[model_name],
                cv=cv_v,
                label_variant=variant_id,
            )
            for fm in result.get("fold_metrics", []):
                row = dict(fm)
                row["variant"]      = variant_id
                row["market"]       = config.MARKET
                row["model_family"] = "ml"
                all_rows.append(row)

            # Append OOF records
            oof_df = result.get("oof_df")
            if oof_df is not None and not oof_df.empty:
                oof_sub = oof_df.reset_index()
                oof_sub["market"] = config.MARKET
                oof_rows.extend(oof_sub.to_dict("records"))

        # GRU model — use simplified fixed CV (no retrain per fold for speed)
        for model_name in _E10_DL_MODELS:
            logger.info("  Model: %s", model_name)
            try:
                gru_metrics = _run_gru_cv_e10(X_v_df, y_v_s, t1_v_s, w_v_s, cv_v, variant_id)
                for gm in gru_metrics:
                    gm["variant"] = variant_id
                    gm["market"]  = config.MARKET
                    gm["model_family"] = "dl"
                    all_rows.append(gm)
            except Exception as exc:
                logger.warning("GRU E10 failed for variant %s: %s", variant_id, exc)

        gc.collect()

    # ------------------------------------------------------------------
    # Save per-variant / per-model summary
    # ------------------------------------------------------------------
    if all_rows:
        df_all = pd.DataFrame(all_rows)
        out = config.table_path("e10_market_transfer")
        df_all.to_csv(out, index=False)
        logger.info("E10 results → %s (%d rows)", out, len(df_all))

    if ystar_rows:
        df_ystar = pd.DataFrame(ystar_rows)
        out_ys = config.table_path("e10_ystar_agreement")
        df_ystar.to_csv(out_ys, index=False)
        logger.info("E10 Y* agreement → %s", out_ys)

    # ------------------------------------------------------------------
    # Comparison with EURUSD (if available)
    # ------------------------------------------------------------------
    _compare_with_eurusd(df_all if all_rows else pd.DataFrame())

    logger.info("E10 market transfer complete.")


# ======================================================================
# GRU CV FOR E10
# ======================================================================

def _run_gru_cv_e10(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    weights: pd.Series,
    cv: PurgedEmbargoKFold,
    variant_id: str,
) -> list[dict]:
    """Run GRU with purged CV for E10 market transfer.

    Uses the same logic as models_dl.py but lightweight for E10.
    """
    from src.models_dl import CrashDetector, SequenceDataset, _get_class_weights_tensor
    import torch

    def _get_device() -> "torch.device":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    device   = _get_device()
    lookback = 10 if config.LIGHTWEIGHT_MODE else config.DL_LOOKBACK
    rows: list[dict] = []

    X_arr = X.values.astype(np.float32)
    y_arr = y.values.astype(np.int32)

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y, t1)):
        X_tr = X_arr[train_idx]
        y_tr = y_arr[train_idx]
        X_te = X_arr[test_idx]
        y_te = y_arr[test_idx]

        if len(y_tr) < 20 or len(y_te) < 5:
            continue

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        model = CrashDetector(
            input_size=X.shape[1],
            hidden_size=config.DL_HIDDEN_SIZE,
            num_layers=config.DL_NUM_LAYERS,
            dropout=config.DL_DROPOUT,
            rnn_type="GRU",
        ).to(device)

        vi_tr = np.arange(len(y_tr))
        ds_tr = SequenceDataset(X_tr_sc, y_tr, vi_tr, lookback)
        if len(ds_tr) < 2:
            continue

        loader = torch.utils.data.DataLoader(
            ds_tr, batch_size=config.DL_BATCH_SIZE, shuffle=False
        )
        pos_wt    = _get_class_weights_tensor(y_tr, device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_wt)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.DL_LEARNING_RATE,
            weight_decay=config.DL_WEIGHT_DECAY,
        )

        for _ in range(config.DL_MAX_EPOCHS):
            model.train()
            for Xb, yb in loader:
                Xb, yb = Xb.to(device), yb.to(device)
                optimizer.zero_grad()
                out = model(Xb).squeeze(-1)
                out_logit = torch.log(out / (1 - out + 1e-8) + 1e-8)
                loss = criterion(out_logit, yb.squeeze(-1).float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.DL_GRAD_CLIP)
                optimizer.step()

        # Predict
        model.eval()
        context = X_tr_sc[-(lookback - 1):]
        X_full = np.concatenate([context, X_te_sc], axis=0) if len(context) > 0 else X_te_sc
        y_full_fake = np.zeros(len(X_full), dtype=np.int32)
        vi_te = np.arange(len(y_full_fake))
        ds_te = SequenceDataset(X_full, y_full_fake, vi_te, lookback)
        if len(ds_te) == 0:
            continue

        te_loader = torch.utils.data.DataLoader(
            ds_te, batch_size=config.DL_BATCH_SIZE, shuffle=False
        )
        probs: list[np.ndarray] = []
        with torch.no_grad():
            for Xb, _ in te_loader:
                probs.append(model(Xb.to(device)).squeeze(-1).cpu().numpy())

        proba = np.concatenate(probs)
        n_pad = len(y_te) - len(proba)
        if n_pad > 0:
            proba = np.concatenate([np.full(n_pad, float("nan")), proba])

        valid = ~np.isnan(proba)
        if valid.sum() < 5:
            continue

        # Threshold from training window
        from sklearn.metrics import f1_score
        train_proba = []
        ds_tr_pred = SequenceDataset(X_tr_sc, y_tr, vi_tr, lookback)
        tr_loader = torch.utils.data.DataLoader(
            ds_tr_pred, batch_size=config.DL_BATCH_SIZE, shuffle=False
        )
        with torch.no_grad():
            model.eval()
            for Xb, _ in tr_loader:
                train_proba.append(model(Xb.to(device)).squeeze(-1).cpu().numpy())
        if train_proba:
            tp_arr = np.concatenate(train_proba)
            y_tr_aligned = y_tr[len(y_tr) - len(tp_arr):]
            best_thr, best_f1 = 0.5, -1.0
            for thr in np.linspace(0.01, 0.99, 100):
                f1 = f1_score(
                    y_tr_aligned, (tp_arr >= thr).astype(int), zero_division=0
                )
                if f1 > best_f1:
                    best_f1, best_thr = f1, thr
        else:
            best_thr = 0.5

        metrics = prevalence_metrics(y_te[valid], proba[valid], best_thr)
        rows.append({
            "model":      "gru",
            "fold":       fold_idx,
            "n_train":    int(train_idx.shape[0]),
            "n_test":     int(valid.sum()),
            "n_pos_test": int(y_te[valid].sum()),
            "threshold":  float(best_thr),
            **{k: v for k, v in metrics.items()},
        })
        gc.collect()

    return rows


# ======================================================================
# EURUSD COMPARISON
# ======================================================================

def _compare_with_eurusd(ethusd_df: pd.DataFrame) -> None:
    """Load EURUSD E10 or E1 results and produce a side-by-side comparison.

    Saves results/revision_<mode>/<MARKET>/tables/e10_cross_market_comparison.csv
    """
    # Build path to EURUSD results (same mode, different market)
    eur_table_candidates = [
        config.PROJECT_ROOT / "results" / f"revision_{config.RUN_MODE}" / "EURUSD" /
        "tables" / "e10_market_transfer.csv",
        config.PROJECT_ROOT / "results" / f"revision_{config.RUN_MODE}" / "EURUSD" /
        "tables" / "e1_e3_summary.csv",
        config.PROJECT_ROOT / "results" / f"revision_{config.RUN_MODE}" / "EURUSD" /
        "tables" / f"e1_e3_summary{'_LIGHT' if config.LIGHTWEIGHT_MODE else ''}.csv",
    ]

    eurusd_df: Optional[pd.DataFrame] = None
    for path in eur_table_candidates:
        if path.exists():
            try:
                eurusd_df = pd.read_csv(path)
                eurusd_df["market"] = "EURUSD"
                logger.info("Loaded EURUSD comparison data from %s", path)
                break
            except Exception as exc:
                logger.debug("Could not load %s: %s", path, exc)

    if eurusd_df is None:
        logger.info(
            "EURUSD results not found — skipping cross-market comparison table. "
            "Run with FCD_MARKET=EURUSD first."
        )
        return

    # Build aggregate for both markets
    def _agg(df: pd.DataFrame, market: str) -> pd.DataFrame:
        if df.empty or "model" not in df.columns:
            return pd.DataFrame()
        grp_cols = [c for c in ["variant", "model", "market"] if c in df.columns]
        metric_cols = [c for c in ["pr_auc", "roc_auc", "mcc"] if c in df.columns]
        if not metric_cols:
            return pd.DataFrame()
        agg = df.groupby(grp_cols)[metric_cols].mean().reset_index()
        agg["market"] = market
        return agg

    eth_agg = _agg(ethusd_df, config.MARKET)
    eur_agg = _agg(eurusd_df, "EURUSD")

    if eth_agg.empty:
        logger.warning("ETH/USD aggregate is empty; skipping comparison")
        return

    combined = pd.concat([eur_agg, eth_agg], ignore_index=True)

    # Compute generalization criterion
    comparison = _check_generalization(eur_agg, eth_agg)

    out = config.table_path("e10_cross_market_comparison")
    combined.to_csv(out, index=False)
    logger.info("Cross-market comparison → %s", out)

    out_gen = config.table_path("e10_generalization_check")
    comparison.to_csv(out_gen, index=False)
    logger.info("Generalization check → %s", out_gen)
    logger.info("\n%s", comparison.to_string(index=False))


# ======================================================================
# ENTRY POINT
# ======================================================================

def main() -> None:
    """Run E10 market transfer experiment as a standalone module."""
    from src.utils import set_reproducibility

    set_reproducibility(config.RANDOM_SEED)

    if config.MARKET == "EURUSD":
        logger.warning(
            "MARKET=EURUSD detected. For E10, set FCD_MARKET=ETHUSD.\n"
            "  Example: FCD_MARKET=ETHUSD python -m src.market_transfer\n"
            "Proceeding with EURUSD (useful for self-comparison test)."
        )

    proc_dir = config.PROCESSED_DATA_DIR
    required = ["X_y_adaptive.parquet", "df_clean.parquet", "cusum_events.parquet"]
    for fname in required:
        if not (proc_dir / fname).exists():
            logger.error(
                "Required file missing: %s/%s — run pipeline first "
                "(FCD_MARKET=%s FCD_MODE=%s python -m src.pipeline_runner)",
                proc_dir, fname, config.MARKET, config.RUN_MODE,
            )
            sys.exit(1)

    logger.info("Loading data for E10 market transfer (%s, %s mode)...",
                config.MARKET, config.RUN_MODE)
    X_y    = pd.read_parquet(proc_dir / "X_y_adaptive.parquet")
    df_cln = pd.read_parquet(proc_dir / "df_clean.parquet")
    events = pd.read_parquet(proc_dir / "cusum_events.parquet").index

    feature_cols = config.FEATURE_NAMES
    X = X_y[feature_cols].astype(np.float32)
    t1 = X_y["t1"] if "t1" in X_y.columns else (
        X_y.index.to_series() + pd.Timedelta(hours=1)
    )
    t1.name = "t1"

    weights_path = proc_dir / "sample_weights.parquet"
    if weights_path.exists():
        weights = pd.read_parquet(weights_path)["weight"]
    else:
        weights = pd.Series(
            np.ones(len(X), dtype=np.float32),
            index=X.index, name="weight"
        )

    run_market_transfer(df_cln, events, X, t1, weights)


if __name__ == "__main__":
    main()
