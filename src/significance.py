"""
significance.py — E6: Statistical significance tests + GRU lookback ablation + lag-feature trees.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

E6a : Block bootstrap CI + DeLong test for three model pairs:
        (gru, xgboost), (gru, lstm), (transformer, gru)
      Loads pooled OOF predictions from OOF_DIR.

E6b : GRU lookback ablation L ∈ {5, 10, 20, 40}.
      Full mode only (too expensive for light mode).

E6c : Lag-feature trees — for the top-6 features (by LightGBM Gini importance),
      create lag 1..5 and rolling mean/std over 20 events, then train
      XGBoost and LightGBM with purged CV and compare to baseline.

Public API
----------
run_significance(X, y, t1, weights)
    Main entry point; runs E6a, E6b, E6c and saves all outputs.
"""

import gc
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.purged_cv import PurgedEmbargoKFold
from src.stats import block_bootstrap_diff, delong_test, prevalence_metrics
from src.utils import setup_logging

logger = setup_logging(__name__)

_BOOTSTRAP_N: int = config.BOOTSTRAP_N   # patched to 50 in light mode
_METRICS_TO_TEST: list[str] = ["pr_auc", "roc_auc", "mcc"]

# Pairs to compare: (model_a, model_b) — bootstrap tests metric(b) - metric(a)
_COMPARISON_PAIRS: list[tuple[str, str]] = [
    ("xgboost", "gru"),
    ("lstm",    "gru"),
    ("gru",     "transformer"),
]


# ======================================================================
# E6a: BOOTSTRAP CI + DELONG TEST
# ======================================================================

def _load_oof(model_name: str) -> Optional[pd.DataFrame]:
    """Load pooled OOF predictions for a model from OOF_DIR.

    Looks for files matching: oof_<model_name>*.parquet
    Falls back to label_variant A1 (adaptive baseline).
    """
    oof_dir = config.OOF_DIR
    # Try exact name first
    candidates = list(oof_dir.glob(f"oof_{model_name}*.parquet"))
    if not candidates:
        candidates = list(oof_dir.glob(f"*{model_name}*.parquet"))
    if not candidates:
        logger.warning("No OOF file found for model '%s' in %s", model_name, oof_dir)
        return None

    # Use most-recently-modified file
    candidate = max(candidates, key=lambda p: p.stat().st_mtime)
    df = pd.read_parquet(candidate)
    logger.info("Loaded OOF for %s: %s (%d rows)", model_name, candidate.name, len(df))

    # Standardise column name
    if "event_time" not in df.columns and df.index.name == "event_time":
        df = df.reset_index()

    required = {"event_time", "y", "proba", "threshold"}
    missing = required - set(df.columns)
    if missing:
        logger.error("OOF file for %s missing columns: %s", model_name, missing)
        return None

    return df


def run_e6a_significance_tests(
    comparison_pairs: Optional[list[tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Bootstrap CI + DeLong test for each model pair.

    Loads OOF from config.OOF_DIR.  Skips pairs where OOF is unavailable.

    Returns
    -------
    pd.DataFrame  Columns: model_a, model_b, metric, mean_diff, ci_lower,
                           ci_upper, delong_z, delong_p, auc_a, auc_b.
    """
    if comparison_pairs is None:
        comparison_pairs = _COMPARISON_PAIRS

    rows: list[dict] = []

    for model_a, model_b in comparison_pairs:
        oof_a = _load_oof(model_a)
        oof_b = _load_oof(model_b)

        if oof_a is None or oof_b is None:
            logger.warning(
                "Skipping pair (%s, %s): OOF missing", model_a, model_b
            )
            continue

        logger.info("Testing pair (%s, %s)...", model_a, model_b)

        # --- DeLong test (uses pr_auc via roc, so actually on ROC-AUC) ---
        # Align on common events
        common_times = pd.Index(oof_a["event_time"]).intersection(
            pd.Index(oof_b["event_time"])
        )
        if len(common_times) == 0:
            logger.warning("No common events for (%s, %s)", model_a, model_b)
            continue

        a_aligned = oof_a.set_index("event_time").loc[common_times]
        b_aligned = oof_b.set_index("event_time").loc[common_times]

        y_common  = a_aligned["y"].values
        p1_common = a_aligned["proba"].values
        p2_common = b_aligned["proba"].values

        delong_result = delong_test(y_common, p1_common, p2_common)

        # --- Block bootstrap for each metric ---
        for metric in _METRICS_TO_TEST:
            bs_result = block_bootstrap_diff(
                oof_a, oof_b,
                metric=metric,
                block="1D",
                n=_BOOTSTRAP_N,
                seed=config.RANDOM_SEED,
            )
            row = {
                "model_a":    model_a,
                "model_b":    model_b,
                "metric":     metric,
                "mean_diff":  bs_result["mean_diff"],
                "ci_lower":   bs_result["ci_lower"],
                "ci_upper":   bs_result["ci_upper"],
                "delong_z":   delong_result.get("z",       float("nan")),
                "delong_p":   delong_result.get("p_value", float("nan")),
                "auc_a":      delong_result.get("auc1",    float("nan")),
                "auc_b":      delong_result.get("auc2",    float("nan")),
                "n_common":   len(common_times),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    out = config.table_path("e6_significance")
    df.to_csv(out, index=False)
    logger.info("E6a results → %s (%d rows)", out, len(df))
    return df


# ======================================================================
# E6b: GRU LOOKBACK ABLATION
# ======================================================================

def run_e6b_lookback_ablation(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    weights: pd.Series,
) -> pd.DataFrame:
    """GRU lookback ablation L ∈ {5, 10, 20, 40}.

    Full mode only — skipped in light mode (returns empty DataFrame).

    For each L, trains GRU with purged CV (5 folds) and records PR-AUC.

    Returns
    -------
    pd.DataFrame  Columns: lookback, fold, pr_auc, roc_auc, mcc, n_test, n_pos.
    """
    if config.LIGHTWEIGHT_MODE:
        logger.info("E6b lookback ablation: skipped in light mode")
        return pd.DataFrame()

    from src.models_dl import CrashDetector, SequenceDataset, _get_class_weights_tensor

    rows: list[dict] = []
    lookback_values: list[int] = config.SIG_GRU_LOOKBACK_VALUES

    X_arr = X.values.astype(np.float32)
    y_arr = y.values.astype(np.int32)

    cv = PurgedEmbargoKFold(
        n_splits=config.CV_N_SPLITS,
        t1=t1,
        embargo_pct=config.CV_PCT_EMBARGO,
    )

    for lb in lookback_values:
        logger.info("E6b: GRU lookback=%d", lb)

        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y, t1)):
            X_tr = X_arr[train_idx]
            y_tr = y_arr[train_idx]
            X_te = X_arr[test_idx]
            y_te = y_arr[test_idx]

            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_tr)
            X_te_sc = scaler.transform(X_te)

            # Fit GRU with this lookback
            try:
                import torch

                def _get_device() -> torch.device:
                    if torch.backends.mps.is_available():
                        return torch.device("mps")
                    if torch.cuda.is_available():
                        return torch.device("cuda")
                    return torch.device("cpu")

                device = _get_device()
                model = CrashDetector(
                    input_size=X_arr.shape[1],
                    hidden_size=config.DL_HIDDEN_SIZE,
                    num_layers=config.DL_NUM_LAYERS,
                    dropout=config.DL_DROPOUT,
                    rnn_type="GRU",
                ).to(device)

                ds_tr = SequenceDataset(X_tr_sc, y_tr, lb)
                if len(ds_tr) < 2:
                    continue

                loader = torch.utils.data.DataLoader(
                    ds_tr, batch_size=config.DL_BATCH_SIZE, shuffle=False
                )
                pos_wt = _get_class_weights_tensor(y_tr, device)
                criterion  = torch.nn.BCEWithLogitsLoss(pos_weight=pos_wt)
                optimizer  = torch.optim.Adam(
                    model.parameters(),
                    lr=config.DL_LEARNING_RATE,
                    weight_decay=config.DL_WEIGHT_DECAY,
                )

                for epoch in range(config.DL_MAX_EPOCHS):
                    model.train()
                    for Xb, yb in loader:
                        Xb, yb = Xb.to(device), yb.to(device)
                        optimizer.zero_grad()
                        out = model(Xb).squeeze(-1)
                        out_logit = torch.log(out / (1 - out + 1e-8) + 1e-8)
                        loss = criterion(out_logit, yb.float())
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), config.DL_GRAD_CLIP
                        )
                        optimizer.step()

                # Predict on test
                model.eval()
                context_X = X_tr_sc[-(lb - 1):]
                X_full = np.concatenate([context_X, X_te_sc], axis=0) if len(context_X) > 0 else X_te_sc
                y_full_fake = np.zeros(len(X_full), dtype=np.int32)
                ds_te = SequenceDataset(X_full, y_full_fake, lb)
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

                # Align with y_te
                n_pad = len(y_te) - len(proba)
                if n_pad > 0:
                    proba = np.concatenate([np.full(n_pad, float("nan")), proba])
                valid = ~np.isnan(proba)

                if valid.sum() < 5:
                    continue

                metrics = prevalence_metrics(y_te[valid], proba[valid], 0.5)
                rows.append({
                    "lookback": lb,
                    "fold":     fold_idx,
                    "pr_auc":   metrics["pr_auc"],
                    "roc_auc":  metrics["roc_auc"],
                    "mcc":      metrics["mcc"],
                    "n_test":   int(valid.sum()),
                    "n_pos":    int(y_te[valid].sum()),
                })

            except Exception as exc:
                logger.warning("E6b fold=%d lb=%d failed: %s", fold_idx, lb, exc)

            gc.collect()

    df = pd.DataFrame(rows)
    if not df.empty:
        out = config.table_path("e6_lookback_ablation")
        df.to_csv(out, index=False)
        logger.info("E6b lookback ablation → %s (%d rows)", out, len(df))
    return df


# ======================================================================
# E6c: LAG-FEATURE TREES
# ======================================================================

def _augment_with_lags(
    X: pd.DataFrame,
    top_features: list[str],
    lag_max: int,
    rolling_window: int,
) -> pd.DataFrame:
    """Add lags 1..lag_max and rolling mean/std over *rolling_window* events
    for each feature in *top_features*.

    Parameters
    ----------
    X : pd.DataFrame
        Original feature matrix (indexed by event_time).
    top_features : list[str]
        Features to augment with lags / rolling stats.
    lag_max : int
        Maximum lag order.
    rolling_window : int
        Rolling mean/std window (in events, not bars).

    Returns
    -------
    pd.DataFrame  X with additional lag and rolling columns.
    """
    df = X.copy()
    for feat in top_features:
        if feat not in df.columns:
            continue
        series = df[feat]
        for lag in range(1, lag_max + 1):
            df[f"{feat}_lag{lag}"] = series.shift(lag)
        df[f"{feat}_rollmean{rolling_window}"] = (
            series.rolling(rolling_window, min_periods=1).mean()
        )
        df[f"{feat}_rollstd{rolling_window}"] = (
            series.rolling(rolling_window, min_periods=1).std().fillna(0.0)
        )
    return df


def _get_top_features(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    k: int,
) -> list[str]:
    """Return names of top-k features by LightGBM Gini importance."""
    clf = LGBMClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=config.RANDOM_SEED,
        n_jobs=config.N_JOBS,
        verbose=-1,
    )
    # Quick fit on full data to get importances (not used for evaluation)
    sample_limit = min(len(X), 10_000)
    idx = np.random.default_rng(config.RANDOM_SEED).choice(len(X), sample_limit, replace=False)
    clf.fit(X[idx], y[idx])
    importances = clf.feature_importances_
    top_idx = np.argsort(importances)[::-1][:k]
    return [feature_names[i] for i in top_idx]


def run_e6c_lag_feature_trees(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    weights: pd.Series,
) -> pd.DataFrame:
    """Lag-feature tree experiment.

    Augments features with lags 1..5 and rolling mean/std over 20 events
    for the top-6 features (by LightGBM Gini importance).
    Trains XGBoost and LightGBM with purged CV on original and augmented
    feature sets.

    Returns
    -------
    pd.DataFrame  Columns: model, feature_set, fold, pr_auc, roc_auc, mcc.
    """
    k       = config.SIG_LAG_FEATURES_K
    lag_max = config.SIG_LAG_MAX
    roll_w  = config.SIG_ROLLING_WINDOW

    feature_names = list(X.columns)
    X_arr = X.values.astype(np.float32)
    y_arr = y.values.astype(np.int32)

    logger.info("E6c: finding top-%d features for lag augmentation", k)
    top_feats = _get_top_features(X_arr, y_arr, feature_names, k)
    logger.info("Top features: %s", top_feats)

    # Build augmented feature matrix
    X_aug = _augment_with_lags(X, top_feats, lag_max, roll_w).fillna(0.0)
    aug_feature_names = list(X_aug.columns)
    X_aug_arr = X_aug.values.astype(np.float32)

    rows: list[dict] = []

    cv = PurgedEmbargoKFold(
        n_splits=config.CV_N_SPLITS,
        t1=t1,
        embargo_pct=config.CV_PCT_EMBARGO,
    )

    for feat_set_name, X_data, feat_names in [
        ("baseline", X_arr,     feature_names),
        ("lag_aug",  X_aug_arr, aug_feature_names),
    ]:
        for model_name in ("lgbm", "xgboost"):
            logger.info("E6c: model=%s feature_set=%s", model_name, feat_set_name)

            for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y, t1)):
                X_tr = X_data[train_idx]
                y_tr = y_arr[train_idx]
                X_te = X_data[test_idx]
                y_te = y_arr[test_idx]

                if len(y_tr) < 10 or len(y_te) < 5:
                    continue

                scaler = StandardScaler()
                X_tr_sc = scaler.fit_transform(X_tr)
                X_te_sc = scaler.transform(X_te)

                n_pos = int(y_tr.sum())
                n_neg = int(len(y_tr) - n_pos)

                if model_name == "lgbm":
                    clf = LGBMClassifier(
                        class_weight="balanced",
                        random_state=config.RANDOM_SEED,
                        n_jobs=config.N_JOBS,
                        verbose=-1,
                        n_estimators=200,
                        learning_rate=0.05,
                    )
                else:
                    clf = XGBClassifier(
                        scale_pos_weight=max(1.0, n_neg / max(1, n_pos)),
                        random_state=config.RANDOM_SEED,
                        n_jobs=config.N_JOBS,
                        verbosity=0,
                        n_estimators=200,
                        learning_rate=0.05,
                        eval_metric="aucpr",
                        use_label_encoder=False,
                    )

                clf.fit(X_tr_sc, y_tr)
                proba = clf.predict_proba(X_te_sc)[:, 1]

                # Threshold from training OOF
                from sklearn.metrics import f1_score
                best_thr, best_f1 = 0.5, -1.0
                train_proba = clf.predict_proba(X_tr_sc)[:, 1]
                for thr in np.linspace(0.01, 0.99, 100):
                    f1 = f1_score(y_tr, (train_proba >= thr).astype(int), zero_division=0)
                    if f1 > best_f1:
                        best_f1, best_thr = f1, thr

                metrics = prevalence_metrics(y_te, proba, best_thr)
                rows.append({
                    "model":       model_name,
                    "feature_set": feat_set_name,
                    "fold":        fold_idx,
                    "n_train":     len(y_tr),
                    "n_test":      len(y_te),
                    "pr_auc":      metrics["pr_auc"],
                    "roc_auc":     metrics["roc_auc"],
                    "mcc":         metrics["mcc"],
                    "top_features": "|".join(top_feats),
                })
                gc.collect()

    df = pd.DataFrame(rows)
    if not df.empty:
        out = config.table_path("e6_lag_feature_trees")
        df.to_csv(out, index=False)
        logger.info("E6c lag-feature trees → %s (%d rows)", out, len(df))

        # Summary: mean across folds
        summary = (
            df.groupby(["model", "feature_set"])[["pr_auc", "roc_auc", "mcc"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        logger.info("E6c summary:\n%s", summary.to_string(index=False))

    return df


# ======================================================================
# MAIN ENTRY POINT
# ======================================================================

def run_significance(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    weights: pd.Series,
) -> None:
    """Run all E6 significance experiments.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix indexed by event_time.
    y : pd.Series
        Labels indexed by event_time.
    t1 : pd.Series
        Label end-times indexed by event_time.
    weights : pd.Series
        Sample weights indexed by event_time.
    """
    logger.info("=" * 60)
    logger.info("E6: Significance tests starting")
    logger.info("=" * 60)

    # E6a: bootstrap CI + DeLong
    logger.info("--- E6a: significance tests for model pairs ---")
    run_e6a_significance_tests()

    # E6b: GRU lookback ablation (full mode only)
    logger.info("--- E6b: GRU lookback ablation ---")
    run_e6b_lookback_ablation(X, y, t1, weights)

    # E6c: lag-feature trees
    logger.info("--- E6c: lag-feature trees ---")
    run_e6c_lag_feature_trees(X, y, t1, weights)

    logger.info("E6 significance tests complete.")


def main() -> None:
    """Run significance experiments as a standalone module."""
    from src.utils import set_reproducibility

    set_reproducibility(config.RANDOM_SEED)

    proc_dir = config.PROCESSED_DATA_DIR
    required = ["X_y_adaptive.parquet"]
    for fname in required:
        if not (proc_dir / fname).exists():
            logger.error("Required file missing: %s/%s — run pipeline first", proc_dir, fname)
            sys.exit(1)

    logger.info("Loading data for E6 significance tests...")
    X_y = pd.read_parquet(proc_dir / "X_y_adaptive.parquet")

    feature_cols = config.FEATURE_NAMES
    X = X_y[feature_cols].astype(np.float32)
    y = X_y["label"].astype(int)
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

    run_significance(X, y, t1, weights)


if __name__ == "__main__":
    main()
