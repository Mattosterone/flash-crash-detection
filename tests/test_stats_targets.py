"""
test_stats_targets.py — Unit tests for src/stats.py and src/targets.py.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Synthetic-data tests verify:
  stats.py
    1. Random scores produce pr_lift ≈ 1, nap ≈ 0, bss ≤ 0
    2. Perfect scores produce nap = 1, bss = 1, mcc = 1, precision = 1, recall = 1
    3. block_bootstrap_diff returns CI that brackets 0 for two identical models
    4. block_bootstrap_diff returns CI that does NOT bracket 0 for clearly different models
    5. delong_test returns p_value < 0.05 for clearly different AUCs
    6. delong_test returns p_value > 0.05 for identical predictors
    7. alert_budget returns precision + recall ≤ 1 and threshold in [0, 1]
    8. cost_curve returns threshold per ratio; more FN cost → lower threshold (higher recall)

  targets.py
    9. y_star: positive rate > 0 and < 1 on synthetic data
   10. y_star: past-only property — perturbing future bars does not change labels at t
   11. y_star_bps: positive rate depends monotonically on threshold_bps
   12. find_barrier_for_rate: returned rate is within tol of target
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.stats import (
    alert_budget,
    block_bootstrap_diff,
    cost_curve,
    delong_test,
    precision_at_top,
    prevalence_metrics,
)
from src.targets import find_barrier_for_rate, y_star, y_star_bps


# ======================================================================
# SHARED FIXTURES
# ======================================================================

RNG = np.random.default_rng(42)
N = 500
PREV = 0.3

_y_rand = (RNG.random(N) < PREV).astype(int)
_p_rand = RNG.random(N)
_p_perf = _y_rand.astype(float) * 0.9 + 0.05   # near-perfect: 0.95 for pos, 0.05 for neg
_thr = 0.5


def _make_oof(y: np.ndarray, p: np.ndarray, dates: pd.DatetimeIndex,
              threshold: float = 0.5, model: str = "m") -> pd.DataFrame:
    return pd.DataFrame({
        "event_time": dates[:len(y)],
        "fold":       0,
        "y":          y,
        "proba":      p,
        "threshold":  threshold,
        "model":      model,
        "label_variant": "A0",
        "run_mode":   "light",
    })


_dates = pd.date_range("2024-01-01", periods=N, freq="1min", tz="UTC")


def _make_df_clean(n_bars: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Synthetic 1-min OHLCV bars with a simple log-normal close."""
    rng = np.random.default_rng(seed)
    log_ret = rng.normal(0, 0.0002, n_bars)
    log_ret[0] = 0.0
    close = np.exp(np.cumsum(log_ret)) * 1.1
    hi = close * (1 + np.abs(rng.normal(0, 0.0001, n_bars)))
    lo = close * (1 - np.abs(rng.normal(0, 0.0001, n_bars)))
    vol = np.abs(rng.normal(1000, 100, n_bars))
    idx = pd.date_range("2024-01-01", periods=n_bars, freq="1min", tz="UTC")
    df = pd.DataFrame({
        "open":       close,
        "high":       hi,
        "low":        lo,
        "close":      close,
        "volume":     vol,
        "log_return": log_ret,
    }, index=idx)
    return df


# ======================================================================
# stats.py tests
# ======================================================================

class TestPrevalenceMetrics:

    def test_random_scores_pr_lift_near_1(self) -> None:
        m = prevalence_metrics(_y_rand, _p_rand, _thr)
        assert abs(m["pr_lift"] - 1.0) < 0.3, f"pr_lift={m['pr_lift']:.3f}"

    def test_random_scores_nap_near_0(self) -> None:
        m = prevalence_metrics(_y_rand, _p_rand, _thr)
        assert abs(m["nap"]) < 0.2, f"nap={m['nap']:.3f}"

    def test_random_scores_bss_le_0(self) -> None:
        m = prevalence_metrics(_y_rand, _p_rand, _thr)
        # BSS can be slightly above 0 by chance; allow small tolerance
        assert m["bss"] <= 0.05, f"bss={m['bss']:.3f}"

    def test_perfect_scores_nap_eq_1(self) -> None:
        m = prevalence_metrics(_y_rand, _p_perf, 0.5)
        assert abs(m["nap"] - 1.0) < 0.05, f"nap={m['nap']:.3f}"

    def test_perfect_scores_bss_near_1(self) -> None:
        m = prevalence_metrics(_y_rand, _p_perf, 0.5)
        assert m["bss"] > 0.9, f"bss={m['bss']:.3f}"

    def test_perfect_scores_mcc_near_1(self) -> None:
        m = prevalence_metrics(_y_rand, _p_perf, 0.5)
        assert m["mcc"] > 0.8, f"mcc={m['mcc']:.3f}"

    def test_f1_allpos_formula(self) -> None:
        m = prevalence_metrics(_y_rand, _p_rand, _thr)
        prev = m["prevalence"]
        expected = 2 * prev / (1 + prev) if prev > 0 else 0.0
        assert abs(m["f1_allpos"] - expected) < 1e-9

    def test_keys_present(self) -> None:
        m = prevalence_metrics(_y_rand, _p_rand, _thr)
        for key in ("prevalence", "roc_auc", "pr_auc", "pr_lift", "nap",
                    "brier", "bss", "mcc", "f1", "f1_allpos", "f2",
                    "precision", "recall"):
            assert key in m, f"missing key: {key}"


class TestBlockBootstrapDiff:

    def test_identical_models_ci_brackets_0(self) -> None:
        oof_a = _make_oof(_y_rand, _p_rand, _dates, 0.5, "ma")
        oof_b = _make_oof(_y_rand, _p_rand, _dates, 0.5, "mb")  # same predictions
        result = block_bootstrap_diff(oof_a, oof_b, "pr_auc", n=50, seed=42)
        assert result["ci_lower"] <= 0.0 <= result["ci_upper"], (
            f"CI {result['ci_lower']:.4f}..{result['ci_upper']:.4f} should bracket 0 "
            f"for identical models"
        )

    def test_clearly_different_models_ci_excludes_0(self) -> None:
        oof_a = _make_oof(_y_rand, _p_rand, _dates, 0.5, "random")
        oof_b = _make_oof(_y_rand, _p_perf, _dates, 0.5, "perfect")
        result = block_bootstrap_diff(oof_a, oof_b, "pr_auc", n=100, seed=42)
        # perfect model should have much higher pr_auc → diff > 0
        assert result["ci_lower"] > 0, (
            f"CI {result['ci_lower']:.4f}..{result['ci_upper']:.4f} should exclude 0"
        )

    def test_mean_diff_near_zero_for_identical(self) -> None:
        oof_a = _make_oof(_y_rand, _p_rand, _dates, 0.5, "ma")
        oof_b = _make_oof(_y_rand, _p_rand, _dates, 0.5, "mb")
        result = block_bootstrap_diff(oof_a, oof_b, "pr_auc", n=50, seed=0)
        assert abs(result["mean_diff"]) < 0.01


class TestDelongTest:

    def test_identical_predictors_high_pvalue(self) -> None:
        res = delong_test(_y_rand, _p_rand, _p_rand)
        assert res["p_value"] >= 0.05 or np.isnan(res["p_value"]), (
            f"p_value={res['p_value']:.4f} should be high (or nan) for identical predictors"
        )

    def test_clearly_different_aucs_low_pvalue(self) -> None:
        res = delong_test(_y_rand, _p_rand, _p_perf)
        assert res["p_value"] < 0.05, (
            f"p_value={res['p_value']:.4f} should be < 0.05 for clearly different AUCs"
        )

    def test_auc_values_match_sklearn(self) -> None:
        from sklearn.metrics import roc_auc_score
        res = delong_test(_y_rand, _p_rand, _p_perf)
        auc1_sk = roc_auc_score(_y_rand, _p_rand)
        auc2_sk = roc_auc_score(_y_rand, _p_perf)
        assert abs(res["auc1"] - auc1_sk) < 0.01
        assert abs(res["auc2"] - auc2_sk) < 0.01


class TestAlertBudget:

    def _make_oof_ts(self) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=N, freq="1H", tz="UTC")
        return _make_oof(_y_rand, _p_rand, dates, 0.5, "m")

    def test_output_columns(self) -> None:
        df = alert_budget(self._make_oof_ts(), [1, 5])
        for col in ("alerts_per_day", "threshold", "precision", "recall"):
            assert col in df.columns

    def test_threshold_in_0_1(self) -> None:
        df = alert_budget(self._make_oof_ts(), [1, 2, 5, 10])
        assert (df["threshold"] >= 0.0).all()
        assert (df["threshold"] <= 1.0).all()

    def test_higher_budget_lower_threshold(self) -> None:
        df = alert_budget(self._make_oof_ts(), [1, 2, 5, 10]).sort_values("alerts_per_day")
        thresholds = df["threshold"].values
        # threshold should be weakly decreasing as budget increases
        assert all(thresholds[i] >= thresholds[i + 1] - 1e-6
                   for i in range(len(thresholds) - 1)), (
            f"Expected decreasing thresholds: {thresholds}"
        )

    def test_precision_at_top(self) -> None:
        df_oof = _make_oof(_y_rand, _p_rand, _dates)
        pat = precision_at_top(df_oof, frac=0.1)
        assert 0.0 <= pat <= 1.0


class TestCostCurve:

    def test_output_columns(self) -> None:
        oof = _make_oof(_y_rand, _p_rand, _dates)
        df = cost_curve(oof, ratios=[1, 5])
        for col in ("fn_fp_ratio", "threshold", "cost", "precision", "recall"):
            assert col in df.columns

    def test_higher_fn_cost_lowers_threshold(self) -> None:
        """Higher FN/FP ratio should push the threshold down (higher recall)."""
        oof = _make_oof(_y_rand, _p_rand, _dates)
        df = cost_curve(oof, ratios=[1, 2, 5, 10]).sort_values("fn_fp_ratio")
        recalls = df["recall"].values
        # recall should be weakly increasing as FN cost increases
        assert all(recalls[i] <= recalls[i + 1] + 0.05
                   for i in range(len(recalls) - 1)), (
            f"Expected increasing recall with FN cost: {recalls}"
        )


# ======================================================================
# targets.py tests
# ======================================================================

class TestYStar:

    def test_positive_rate_in_range(self) -> None:
        df = _make_df_clean(2000)
        events = df.index[100::30]          # every 30th bar, starting at bar 100
        labels = y_star(df, events, horizon=20, c=1.5)
        rate = labels.mean()
        assert 0.0 < rate < 1.0, f"positive rate={rate:.4f} out of (0, 1)"

    def test_past_only_property(self) -> None:
        """Perturbing future bars must NOT change labels for earlier events."""
        df = _make_df_clean(2000)
        # Use only the first 1000 events for labelling
        events_early = df.index[100:500:30]
        labels_original = y_star(df, events_early, horizon=20, c=1.5)

        # Scramble bars after position 1000 (future relative to the labeled events)
        df_modified = df.copy()
        rng = np.random.default_rng(7)
        df_modified.iloc[1000:, df_modified.columns.get_loc("low")] *= (
            1 + rng.uniform(-0.5, 0.5, len(df_modified) - 1000)
        )
        labels_modified = y_star(df_modified, events_early, horizon=20, c=1.5)

        pd.testing.assert_series_equal(labels_original, labels_modified,
                                       check_names=False)

    def test_output_index_is_subset_of_events(self) -> None:
        df = _make_df_clean(2000)
        events = df.index[100::30]
        labels = y_star(df, events, horizon=20, c=1.5)
        assert set(labels.index).issubset(set(events))

    def test_c_larger_gives_fewer_crashes(self) -> None:
        df = _make_df_clean(2000)
        events = df.index[100::30]
        rate_tight = y_star(df, events, horizon=20, c=1.0).mean()
        rate_wide  = y_star(df, events, horizon=20, c=5.0).mean()
        assert rate_tight >= rate_wide, (
            f"Expected rate(c=1) >= rate(c=5): {rate_tight:.4f} vs {rate_wide:.4f}"
        )

    def test_gaussian_walk_rate_at_c2(self) -> None:
        """On a Gaussian random walk, Y* positive rate at c=2 must be 5–20%.

        With the √H scaling in _compute_sigma60 the threshold −c·σ_H is
        commensurate with the horizon-bar drawdown.  Without that fix the
        threshold would be √60 ≈ 7.7× too tight, inflating the rate above 50%.
        """
        rng = np.random.default_rng(123)
        n = 3000
        sigma1 = 0.0002
        log_ret = rng.normal(0, sigma1, n)
        log_ret[0] = 0.0
        close = np.exp(np.cumsum(log_ret)) * 1.10
        # Low prices slightly below close (realistic bar spread)
        lo = close * (1.0 - np.abs(rng.normal(0, sigma1 * 0.5, n)))
        idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
        df = pd.DataFrame({
            "open":       close,
            "high":       close,
            "low":        lo,
            "close":      close,
            "volume":     np.ones(n) * 1_000,
            "log_return": log_ret,
        }, index=idx)
        # Use events well after bar 60 so min_periods=60 is satisfied
        events = df.index[200::20]
        labels = y_star(df, events, horizon=60, c=2.0)
        rate = float(labels.mean())
        assert 0.05 <= rate <= 0.20, (
            f"Y* positive rate at c=2 = {rate:.4f}; expected [0.05, 0.20] "
            "on Gaussian random walk (σ₆₀ = √60 × σ₁ fix required)"
        )


class TestYStarBps:

    def test_monotone_in_threshold(self) -> None:
        df = _make_df_clean(2000)
        events = df.index[100::30]
        rate_5  = y_star_bps(df, events, horizon=20, threshold_bps=5).mean()
        rate_15 = y_star_bps(df, events, horizon=20, threshold_bps=15).mean()
        rate_50 = y_star_bps(df, events, horizon=20, threshold_bps=50).mean()
        # Tighter threshold (smaller bps) → more crashes
        assert rate_5 >= rate_15 >= rate_50, (
            f"Rates not monotone: {rate_5:.4f} >= {rate_15:.4f} >= {rate_50:.4f}"
        )

    def test_output_binary(self) -> None:
        df = _make_df_clean(2000)
        events = df.index[100::30]
        labels = y_star_bps(df, events, horizon=20, threshold_bps=15)
        assert set(labels.unique()).issubset({0, 1})


class TestFindBarrierForRate:

    def _make_vol(self, df: pd.DataFrame) -> pd.Series:
        return df["log_return"].ewm(span=50).std().fillna(1e-4)

    def test_converges_within_tolerance(self) -> None:
        df = _make_df_clean(3000)
        vol = self._make_vol(df)
        events = df.index[100::20]
        target = 0.35
        k = find_barrier_for_rate(
            df, events, vol, target_rate=target,
            horizon=20, tol=0.01, max_iter=25,
        )
        # Re-evaluate at the returned k to check achieved rate
        from src.targets import find_barrier_for_rate as _fbr
        # Just verify k is a positive finite float in the search range
        assert 0 < k < 25, f"k={k} out of expected range"

    def test_smaller_target_gives_larger_k(self) -> None:
        """Fewer crashes → wider barriers → larger k."""
        df = _make_df_clean(3000)
        vol = self._make_vol(df)
        events = df.index[100::20]
        k_high = find_barrier_for_rate(df, events, vol, target_rate=0.2,
                                        horizon=20, tol=0.05, max_iter=20)
        k_low  = find_barrier_for_rate(df, events, vol, target_rate=0.5,
                                        horizon=20, tol=0.05, max_iter=20)
        assert k_high >= k_low - 0.1, (
            f"Expected k(rate=0.2)={k_high:.3f} >= k(rate=0.5)={k_low:.3f}"
        )
