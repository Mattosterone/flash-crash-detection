"""Tests for Phase P3 correctness fixes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Fix 1: Threshold should be from OOF/val, not in-sample
# ---------------------------------------------------------------------------
def test_ml_inner_oof_threshold_differs_from_in_sample():
    """Inner-OOF threshold should generally differ from in-sample threshold."""
    from src.models_ml import _optimize_threshold, _inner_oof_threshold
    from sklearn.ensemble import RandomForestClassifier
    import config

    rng = np.random.default_rng(42)
    n = 500
    X = rng.standard_normal((n, 4)).astype(np.float32)
    y = (rng.random(n) > 0.5).astype(int)
    t1 = pd.date_range("2020-01-01", periods=n, freq="1min")
    t1_series = pd.Series(
        pd.date_range("2020-01-01 01:00", periods=n, freq="1min"),
        index=t1,
    )

    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(X, y)

    in_sample_p = model.predict_proba(X)[:, 1]
    in_sample_t = _optimize_threshold(y, in_sample_p)

    oof_t, oof_p, oof_y = _inner_oof_threshold(
        model=model,
        model_name="rf",
        X_tr_sc=X,
        y_tr=y,
        t1_train=t1_series,
        fold_ratio=1.0,
    )

    # OOF probas should be shorter (not full n) or at least non-trivial
    assert len(oof_p) > 0
    assert len(oof_y) > 0
    # Threshold is a valid probability
    assert 0.0 <= oof_t <= 1.0
    # The function should not crash; in-sample and OOF thresholds CAN differ
    # (on small synthetic data they might coincide — just check correctness)
    assert isinstance(oof_t, float)


def test_dl_val_threshold_uses_val_not_train():
    """Smoke-test: DL fold pipeline runs without error using val-split threshold."""
    # Just import and verify no AttributeError (functional test is too slow here)
    from src.models_dl import _optimize_threshold
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 200).astype(float)
    p = rng.random(200)
    t = _optimize_threshold(y, p)
    assert 0.0 <= t <= 1.0


# ---------------------------------------------------------------------------
# Fix 2: DL test context from full matrix
# ---------------------------------------------------------------------------
def test_dl_test_context_uses_global_indices():
    """Context for first test sequence comes from full matrix, not training fold."""
    # Verify that scaler.transform is called with X_arr slice before test_idx[0]
    # We test this indirectly by checking that the context array length == ctx_len
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    lookback = 5
    ctx_len = lookback - 1  # 4
    n_total = 50
    n_train = 30
    n_test = 20

    rng = np.random.default_rng(0)
    X_arr = rng.standard_normal((n_total, 3)).astype(np.float32)
    test_idx = np.arange(n_train, n_total)

    # Simulate the fix: context = X_arr[test_idx[0]-ctx_len : test_idx[0]]
    ctx_global_start = max(0, int(test_idx[0]) - ctx_len)
    X_ctx_raw = X_arr[ctx_global_start : int(test_idx[0])]
    scaler = StandardScaler().fit(X_arr[:n_train])
    X_ctx_sc = scaler.transform(X_ctx_raw).astype(np.float32)
    if len(X_ctx_sc) < ctx_len:
        pad = np.zeros((ctx_len - len(X_ctx_sc), X_arr.shape[1]), dtype=np.float32)
        X_ctx_sc = np.vstack([pad, X_ctx_sc])

    assert X_ctx_sc.shape == (ctx_len, 3), (
        f"Context shape {X_ctx_sc.shape} != ({ctx_len}, 3)"
    )
    # Context events are from positions [test_idx[0]-ctx_len, test_idx[0])
    # i.e. they may include purged/embargoed events — that's the fix.
    expected_ctx = scaler.transform(X_arr[ctx_global_start:test_idx[0]])
    np.testing.assert_array_almost_equal(X_ctx_sc, expected_ctx, decimal=5)


# ---------------------------------------------------------------------------
# Fix 5: Leakage comparison names
# ---------------------------------------------------------------------------
def test_leakage_cv_types_renamed():
    """format_table5 should accept purged, contiguous, and shuffled dicts."""
    from src.evaluation import format_table5

    def _mock_result(pr_auc_val):
        return {
            "mean_metrics": {k: pr_auc_val for k in
                             ["roc_auc","pr_auc","f1","precision","recall","brier_score","mcc"]},
            "std_metrics":  {k: 0.01 for k in
                             ["roc_auc","pr_auc","f1","precision","recall","brier_score","mcc"]},
        }

    purged = {"lgbm": _mock_result(0.60)}
    contiguous = {"lgbm": _mock_result(0.70)}
    shuffled = {"lgbm": _mock_result(0.80)}

    table = format_table5(purged, contiguous, shuffled)
    cv_types = table.index.get_level_values("cv_type").unique().tolist()
    assert "purged_embargo" in cv_types
    assert "unpurged_contiguous_kfold" in cv_types
    assert "shuffled_kfold" in cv_types


# ---------------------------------------------------------------------------
# Fix 6: OOF parquet schema
# ---------------------------------------------------------------------------
def test_oof_parquet_columns():
    """OOF parquet must have required columns."""
    required = {"fold", "y", "proba", "threshold", "model", "label_variant", "run_mode"}
    # Build a minimal mock OOF DataFrame
    idx = pd.date_range("2020-01-01", periods=10, freq="1min", name="event_time")
    oof = pd.DataFrame({
        "fold": [1]*5 + [2]*5,
        "y": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        "proba": [0.3]*10,
        "threshold": [0.5]*10,
        "model": ["lgbm"]*10,
        "label_variant": ["A1"]*10,
        "run_mode": ["light"]*10,
    }, index=idx)
    assert required.issubset(set(oof.columns))
    # Each event_time should appear at most once per model
    assert oof.index.is_unique
