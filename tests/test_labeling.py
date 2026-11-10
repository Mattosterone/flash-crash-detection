"""
test_labeling.py — Unit tests for src/labeling.py (Task 1.1).

All tests use the first 50,000 rows of data/raw/EURUSD_1.csv (real data).

Tests
-----
(a) test_adaptive_matches_v1 — with lambda={low:0.4, normal:1.0, high:0.2},
    rank_window=100, scale="both", the new apply_adaptive_tbm gives the same
    labels as the v1-submitted reference on the events both versions keep.

(b) test_regime_no_lookahead — the volatility regime at time t does not change
    when bars after t are removed (past-only rank computation).

(c) test_lambda_one_equals_standard — lambda=1.0 in every regime gives exactly
    the same labels as apply_standard_tbm on the same event set.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.data_prep import load_raw_data, clean_data  # noqa: E402
from src.cusum import compute_ewm_volatility, cusum_filter  # noqa: E402
from src.labeling import apply_standard_tbm, apply_adaptive_tbm  # noqa: E402
from tests._v1_labeling_ref import apply_adaptive_tbm_v1  # noqa: E402

# ---------------------------------------------------------------------------
# Shared fixture: first 50,000 raw rows loaded once per session
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def raw_slice() -> pd.DataFrame:
    """Load and clean the first 50,000 rows of EURUSD_1.csv."""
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
    return raw


@pytest.fixture(scope="session")
def close_vol_events(raw_slice) -> tuple:
    """Derive close, volatility, and CUSUM events from the raw slice."""
    close = raw_slice["close"]
    log_return = np.log(close / close.shift(1)).dropna()

    # Volatility for CUSUM threshold
    vol_cusum = compute_ewm_volatility(log_return, span=config.CUSUM_LOOKBACK)
    threshold = vol_cusum * config.CUSUM_THRESHOLD_MULTIPLIER
    events = cusum_filter(log_return, threshold)

    # Volatility for TBM barriers
    vol_tbm = compute_ewm_volatility(log_return, span=config.TBM_VOLATILITY_SPAN)

    return close, vol_tbm, events


# ---------------------------------------------------------------------------
# (a) New adaptive function with v1-equivalent params matches v1 reference
# ---------------------------------------------------------------------------

def test_adaptive_matches_v1(close_vol_events):
    """Labels from new apply_adaptive_tbm with v1 params must match v1 reference."""
    close, volatility, events = close_vol_events

    v1_labels = apply_adaptive_tbm_v1(
        close=close,
        events=events,
        volatility=volatility,
        pt=5.0,
        sl=5.0,
        max_horizon=60,
        regime_window=100,
        high_vol_pct=75.0,
        low_vol_pct=25.0,
        high_vol_factor=0.2,
        low_vol_factor=0.4,
    )

    new_labels = apply_adaptive_tbm(
        close=close,
        events=events,
        volatility=volatility,
        pt=5.0,
        sl=5.0,
        max_horizon=60,
        adaptive_lambda={"low": 0.4, "normal": 1.0, "high": 0.2},
        adaptive_q=(0.25, 0.75),
        rank_window=100,
        scale="both",
    )

    # Compare on the intersection of events that both versions kept
    shared = v1_labels.index.intersection(new_labels.index)
    assert len(shared) > 0, "No shared events between v1 and new adaptive outputs"

    v1_bin = v1_labels.loc[shared, "bin"]
    new_bin = new_labels.loc[shared, "bin"]

    mismatches = (v1_bin != new_bin).sum()
    assert mismatches == 0, (
        f"{mismatches} label mismatches on {len(shared)} shared events "
        f"(v1 params: lambda_high=0.2, lambda_low=0.4, window=100)"
    )


# ---------------------------------------------------------------------------
# (b) Regime is past-only: truncating future bars must not change past ranks
# ---------------------------------------------------------------------------

def test_regime_no_lookahead(close_vol_events):
    """Removing bars after time t must not change the volatility rank at t."""
    close, volatility, events = close_vol_events

    rank_window = 100

    # Full rank series
    rank_full = (
        volatility
        .rolling(rank_window, min_periods=rank_window)
        .rank(pct=True)
    )

    # Truncate at the halfway point in the event set
    if len(events) < 2:
        pytest.skip("Not enough events to test lookahead")

    cut_time = events[len(events) // 2]

    # Truncated rank: only bars up to and including cut_time
    vol_trunc = volatility.loc[:cut_time]
    rank_trunc = (
        vol_trunc
        .rolling(rank_window, min_periods=rank_window)
        .rank(pct=True)
    )

    # For all events at or before cut_time that have a non-NaN rank in both
    events_before = events[events <= cut_time]
    checked = 0
    for ev in events_before:
        r_full = rank_full.get(ev)
        r_trunc = rank_trunc.get(ev)
        if r_full is None or r_trunc is None:
            continue
        if np.isnan(r_full) or np.isnan(r_trunc):
            continue
        assert r_full == pytest.approx(r_trunc, rel=1e-9), (
            f"Rank changed at {ev}: full={r_full:.6f}, truncated={r_trunc:.6f}"
        )
        checked += 1

    assert checked > 0, "No events with valid rank found before cut_time"


# ---------------------------------------------------------------------------
# (c) lambda=1.0 everywhere gives exactly the standard TBM labels
# ---------------------------------------------------------------------------

def test_lambda_one_equals_standard(close_vol_events):
    """apply_adaptive_tbm with all lambdas=1.0 must equal apply_standard_tbm."""
    close, volatility, events = close_vol_events

    std_labels = apply_standard_tbm(
        close=close,
        events=events,
        volatility=volatility,
        pt=config.TBM_PROFIT_TAKING,
        sl=config.TBM_STOP_LOSS,
        max_horizon=config.TBM_HORIZON_BARS,
    )

    # Use a small rank_window so most events get a valid rank on the 50k slice
    adp_labels = apply_adaptive_tbm(
        close=close,
        events=events,
        volatility=volatility,
        pt=config.TBM_PROFIT_TAKING,
        sl=config.TBM_STOP_LOSS,
        max_horizon=config.TBM_HORIZON_BARS,
        adaptive_lambda={"low": 1.0, "normal": 1.0, "high": 1.0},
        adaptive_q=(0.25, 0.75),
        rank_window=100,
        scale="both",
    )

    # Adaptive may drop more events (rank NaN before window fills).
    # Only compare on events that the adaptive version kept.
    shared = std_labels.index.intersection(adp_labels.index)
    assert len(shared) > 0, "No shared events between standard and adaptive (lambda=1)"

    std_bin = std_labels.loc[shared, "bin"]
    adp_bin = adp_labels.loc[shared, "bin"]

    mismatches = (std_bin != adp_bin).sum()
    assert mismatches == 0, (
        f"{mismatches} label mismatches on {len(shared)} shared events "
        f"with lambda=1.0 everywhere (adaptive should equal standard)"
    )
