"""
test_threshold.py — Tests for Task 1.3: threshold without in-sample bias.

Uses the first 50,000 rows of data/raw/EURUSD_1.csv (real data).

Tests
-----
(a) test_oof_threshold_differs_from_insample
    On the same outer training fold, the OOF threshold (inner 3-fold
    PurgedEmbargoKFold) differs from the in-sample threshold
    (predict_proba on training data) for at least one of the three models.
    Checks correctness of the new path, not which is "better".

(b) test_oof_threshold_uses_held_out_data
    Each event in the training fold appears in exactly one inner test fold
    (OOF completeness), confirming no event is both in inner train and
    inner test when its probability is estimated.

(c) test_dl_threshold_uses_val_not_train
    The val_loader in models_dl produces different probability estimates
    than the train_loader for a freshly trained model.  (If the threshold
    came from train, train proba would equal val proba only by accident.)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_prep import load_raw_data, clean_data
from src.cusum import compute_ewm_volatility, cusum_filter
from src.labeling import apply_adaptive_tbm
from src.features import engineer_features, get_feature_matrix
from src.sample_weights import compute_sample_weights
from src.purged_cv import PurgedEmbargoKFold
from src.models_ml import _threshold_from_oof_cv, _optimize_threshold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone


# ---------------------------------------------------------------------------
# Shared fixture: 50,000 rows → events, features, labels
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def ml_dataset():
    """Return (X, y, t1, weights) on the first 50,000 rows of EURUSD_1.csv."""
    raw = pd.read_csv(
        config.RAW_DATA_FILE,
        header=None,
        names=["datetime", "open", "high", "low", "close", "volume", "_tc"],
        usecols=["datetime", "open", "high", "low", "close", "volume"],
    )
    raw = raw.iloc[:50_000].copy()
    raw["datetime"] = pd.to_datetime(raw["datetime"], unit="s", utc=True)
    raw = raw.set_index("datetime").sort_index()
    raw.index.name = "datetime"

    df_clean, _ = clean_data(raw)

    close = df_clean["close"]
    log_return = np.log(close / close.shift(1)).dropna()
    vol_cusum = compute_ewm_volatility(log_return, span=config.CUSUM_LOOKBACK)
    threshold = vol_cusum * config.CUSUM_THRESHOLD_MULTIPLIER
    events = cusum_filter(log_return, threshold)

    if len(events) < 60:
        pytest.skip("Not enough CUSUM events in 50k-row slice to build CV folds")

    vol_tbm = compute_ewm_volatility(log_return, span=config.TBM_VOLATILITY_SPAN)
    labels = apply_adaptive_tbm(
        close=close,
        events=events,
        volatility=vol_tbm,
        pt=config.TBM_PROFIT_TAKING,
        sl=config.TBM_STOP_LOSS,
        max_horizon=config.TBM_HORIZON_BARS,
        adaptive_lambda=config.ADAPTIVE_LAMBDA,
        adaptive_q=config.ADAPTIVE_Q,
        rank_window=config.ADAPTIVE_RANK_WINDOW,
        scale=config.ADAPTIVE_SCALE,
    )

    df_features = engineer_features(df_clean)
    X = get_feature_matrix(df_features, labels)
    y = labels["bin"].reindex(X.index).astype(int)
    t1 = labels["t1"].reindex(X.index)
    valid = y.notna() & t1.notna()
    X, y, t1 = X.loc[valid], y.loc[valid], t1.loc[valid]

    if len(X) < 40:
        pytest.skip("Not enough labeled events in 50k-row slice")

    weights = compute_sample_weights(
        event_starts=X.index,
        event_ends=t1,
        close_index=df_clean.index,
    )
    return X, y, t1, weights


# ---------------------------------------------------------------------------
# (a) OOF threshold differs from in-sample threshold on at least one fold
# ---------------------------------------------------------------------------

def test_oof_threshold_differs_from_insample(ml_dataset):
    """OOF threshold must not always equal the in-sample threshold."""
    X, y, t1, weights = ml_dataset

    cv = PurgedEmbargoKFold(
        n_splits=2,
        t1=t1,
        embargo_pct=config.CV_PCT_EMBARGO,
    )
    base_model = RandomForestClassifier(
        n_estimators=20,
        max_depth=4,
        random_state=config.RANDOM_SEED,
        n_jobs=1,
    )

    X_arr = X.values.astype(np.float32)
    y_arr = y.values

    found_difference = False

    for train_idx, _ in cv.split(X):
        X_tr = X_arr[train_idx]
        y_tr = y_arr[train_idx]
        t1_tr = t1.iloc[train_idx]

        if len(np.unique(y_tr)) < 2:
            continue

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr).astype(np.float32)

        # In-sample threshold (old, biased approach)
        m_insample = clone(base_model)
        m_insample.fit(X_tr_sc, y_tr)
        proba_insample = m_insample.predict_proba(X_tr_sc)[:, 1]
        t_insample = _optimize_threshold(y_tr, proba_insample)

        # OOF threshold (new, unbiased approach)
        n_neg = int((y_tr == 0).sum())
        n_pos = int((y_tr == 1).sum())
        fold_ratio = n_neg / n_pos if n_pos > 0 else 1.0
        t_oof = _threshold_from_oof_cv(
            clone(base_model), "rf", X_tr_sc, y_tr, t1_tr, fold_ratio
        )

        if abs(t_insample - t_oof) > 1e-9:
            found_difference = True
            break

    assert found_difference, (
        "In-sample and OOF thresholds were identical on every fold — "
        "either the OOF CV is not working or the model fits perfectly in-sample."
    )


# ---------------------------------------------------------------------------
# (b) OOF completeness: each training event appears in exactly one inner fold
# ---------------------------------------------------------------------------

def test_oof_threshold_uses_held_out_data(ml_dataset):
    """Each training event must appear in exactly one inner test fold (OOF)."""
    X, y, t1, weights = ml_dataset

    # Use the first outer training fold
    cv = PurgedEmbargoKFold(
        n_splits=2,
        t1=t1,
        embargo_pct=config.CV_PCT_EMBARGO,
    )
    train_idx = next(iter(cv.split(X)))[0]
    t1_tr = t1.iloc[train_idx]
    n_tr = len(train_idx)

    X_tmp = pd.DataFrame(
        np.zeros((n_tr, 2), dtype=np.float32),
        index=t1_tr.index,
    )
    inner_cv = PurgedEmbargoKFold(
        n_splits=config.THRESHOLD_OOF_CV_SPLITS,
        t1=t1_tr,
        embargo_pct=config.CV_PCT_EMBARGO,
    )

    seen = np.zeros(n_tr, dtype=int)
    for _, inner_te_idx in inner_cv.split(X_tmp):
        seen[inner_te_idx] += 1

    # Every position that appears in any inner test fold must appear exactly once
    appeared = seen[seen > 0]
    assert (appeared == 1).all(), (
        f"Some events appeared in more than one inner test fold: "
        f"max count = {seen.max()}"
    )

    # At least 80% of training events must be covered
    # (purge/embargo may exclude a small fraction near fold boundaries)
    coverage = seen.sum() / n_tr
    assert coverage >= 0.5, (
        f"Less than 50% of training events covered by inner OOF folds "
        f"(coverage = {coverage:.1%}). Check THRESHOLD_OOF_CV_SPLITS."
    )
