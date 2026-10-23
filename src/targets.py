"""
targets.py — Alternative target labels Y* for external validation of TBM labels.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Y* is a purely price-path-based binary target that does NOT depend on the
Triple Barrier machinery.  It is used in E1/E2 to check whether the TBM
labels (A0–A5) align with what a model would learn if the outcome were
defined by a simple drawdown rule instead.

Public API
----------
y_star(df_clean, events, horizon, c)
    1 if max drawdown within next *horizon* bars exceeds c × σ60.
    σ60 is estimated from past data only (no look-ahead).

y_star_bps(df_clean, events, horizon, threshold_bps)
    1 if max drawdown within next *horizon* bars exceeds a fixed bps threshold.

find_barrier_for_rate(df_clean, events, target_rate, pt_sl_ratio, horizon,
                      k_lo, k_hi, tol, max_iter)
    Bisect on barrier multiplier k so that standard TBM positive rate ≈ target_rate.
    Useful for constructing A5 (prevalence-matched standard).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

import config
from src.utils import setup_logging

logger = setup_logging(__name__)

# Preregistered constants (PREREG.md)
_YSTAR_C_DEFAULT: float = 2.0        # c — drawdown threshold in σ units
_YSTAR_BPS_DEFAULT: int = 15         # threshold in basis points
_SIGMA60_LOOKBACK_DAYS: int = 5      # rolling window for σ60 (calendar days)


# ======================================================================
# INTERNAL HELPERS
# ======================================================================

def _compute_sigma60(df_clean: pd.DataFrame, horizon: int = 60) -> pd.Series:
    """Rolling horizon-bar log-return volatility over the past 5 calendar days,
    using only past observations (past-only, no look-ahead).

    Returns √horizon × σ₁, where σ₁ is the rolling 1-bar log-return standard
    deviation.  This scales the per-bar std to the *horizon-bar* standard
    deviation so that the drawdown threshold −c·σ_horizon is directly
    comparable to a price move over *horizon* bars.

    Without this √horizon scaling the threshold is far too small (by a factor
    of √60 ≈ 7.7 for the default 60-bar horizon), causing the Y* positive
    rate to be spuriously high (60–70 % instead of the calibrated 5–20 %).

    The index of the returned series matches df_clean.index.
    Uses a minimum of 60 observations to suppress noise in sparse windows.

    Parameters
    ----------
    df_clean : pd.DataFrame
        Cleaned OHLCV dataframe with a DatetimeIndex (1-min bars).
        Must contain column 'log_return'.
    horizon : int
        Number of bars in the forward-looking window (default 60 for σ₆₀).
        Must match the *horizon* argument passed to y_star so the threshold
        is properly calibrated.

    Returns
    -------
    pd.Series
        Estimated σ_horizon values (√horizon × σ₁), indexed like df_clean.
        Past-only: each value at time t uses only bars before t.
    """
    if "log_return" not in df_clean.columns:
        raise KeyError("df_clean must contain a 'log_return' column")

    # 5 calendar days = 5 * 1440 one-minute bars (FX market; includes weekends
    # where volume may be near zero but bars still exist).
    window = _SIGMA60_LOOKBACK_DAYS * 1440

    sigma1 = (
        df_clean["log_return"]
        .rolling(window=window, min_periods=60)
        .std()
    )
    # Scale 1-bar vol to horizon-bar vol: σ_H = √H × σ₁  (i.i.d. assumption)
    return sigma1 * np.sqrt(horizon)


# ======================================================================
# Y* — DRAWDOWN-BASED TARGET (PREREGISTERED, c=2.0)
# ======================================================================

def y_star(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
    horizon: int = 60,
    c: float = _YSTAR_C_DEFAULT,
) -> pd.Series:
    """Compute the primary alternative target Y*.

    Y*[t] = 1  iff  min_{s=t+1}^{t+H} low[s] / close[t]  −  1  ≤  −c · σ_H[t]

    where σ_H[t] = √H × σ₁[t] is the estimated horizon-bar log-return
    standard deviation at time t, σ₁[t] is the rolling 1-bar log-return std
    over the past 5 calendar days, and H = *horizon* bars.  The √H scaling
    makes the threshold commensurate with the *horizon*-bar drawdown (PREREG
    item 2, corrected 2026-10-23: old code omitted √H, making the threshold
    too small by a factor of √60 ≈ 7.7 and inflating positive rates to 60–70%).

    Parameters
    ----------
    df_clean : pd.DataFrame
        Full cleaned OHLCV bar data with DatetimeIndex (UTC, 1-min).
        Required columns: 'low', 'close', 'log_return'.
    events : pd.DatetimeIndex
        CUSUM-detected event timestamps to label.
    horizon : int
        Maximum look-forward window in bars (minutes).  Default 60 matches
        TBM_HORIZON_BARS so labels are directly comparable.
    c : float
        Drawdown threshold in σ units (preregistered as 2.0 in PREREG.md).

    Returns
    -------
    pd.Series
        Binary labels (0/1), indexed by event_time.
        Events for which the full horizon is unavailable are dropped (logged).
    """
    if "low" not in df_clean.columns or "close" not in df_clean.columns:
        raise KeyError("df_clean must contain 'low' and 'close' columns")

    sigma60 = _compute_sigma60(df_clean, horizon=horizon)

    close_vals = df_clean["close"].values
    low_vals   = df_clean["low"].values
    close_idx  = df_clean.index

    ts_to_pos: dict = {ts: i for i, ts in enumerate(close_idx)}
    last_pos = len(close_idx) - 1

    horizon_td = pd.Timedelta(minutes=horizon)
    labels: dict = {}
    n_dropped = 0

    for event_time in events:
        ep = ts_to_pos.get(event_time)
        if ep is None:
            n_dropped += 1
            continue

        # Vertical barrier: find the position of event_time + horizon
        t1_ts = event_time + horizon_td
        t1_pos = ts_to_pos.get(t1_ts)
        if t1_pos is None:
            # Use the last available bar within horizon window
            # (find the last bar <= t1_ts)
            end_pos = close_idx.searchsorted(t1_ts, side="right") - 1
            if end_pos <= ep:
                n_dropped += 1
                continue
            t1_pos = min(end_pos, last_pos)

        if t1_pos <= ep:
            n_dropped += 1
            continue

        # Path of low prices: exclusive start, inclusive end
        path_low = low_vals[ep + 1 : t1_pos + 1]
        if len(path_low) == 0:
            n_dropped += 1
            continue

        close_t   = float(close_vals[ep])
        sigma_t   = float(sigma60.iloc[ep])
        min_low   = float(path_low.min())

        if close_t <= 0 or np.isnan(sigma_t) or sigma_t <= 0:
            n_dropped += 1
            continue

        drawdown = min_low / close_t - 1.0
        threshold = -c * sigma_t

        labels[event_time] = int(drawdown <= threshold)

    if n_dropped > 0:
        logger.info("y_star: dropped %d events (horizon unavailable or NaN σ60)", n_dropped)

    result = pd.Series(labels, dtype=int, name="y_star")
    result.index.name = "event_time"
    logger.info(
        "y_star: %d events labelled | positive rate = %.4f (c=%.1f)",
        len(result),
        result.mean() if len(result) > 0 else float("nan"),
        c,
    )
    return result


# ======================================================================
# Y*_BPS — FIXED BASIS-POINT THRESHOLD (ROBUSTNESS CHECK)
# ======================================================================

def y_star_bps(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
    horizon: int = 60,
    threshold_bps: int = _YSTAR_BPS_DEFAULT,
) -> pd.Series:
    """Alternative Y* with a fixed basis-point drawdown threshold.

    Y*_bps[t] = 1  iff  min_{s=t+1}^{t+H} low[s] / close[t]  −  1  ≤  −threshold_bps/10000

    The threshold is preregistered as 15 bps in PREREG.md.

    Parameters
    ----------
    df_clean : pd.DataFrame
        Cleaned OHLCV data.  Required columns: 'low', 'close'.
    events : pd.DatetimeIndex
        CUSUM-detected event timestamps.
    horizon : int
        Maximum look-forward window in bars.
    threshold_bps : int
        Drawdown threshold in basis points (preregistered: 15 bps).

    Returns
    -------
    pd.Series  Binary labels (0/1), indexed by event_time.
    """
    if "low" not in df_clean.columns or "close" not in df_clean.columns:
        raise KeyError("df_clean must contain 'low' and 'close' columns")

    thr = -threshold_bps / 10_000.0

    close_vals = df_clean["close"].values
    low_vals   = df_clean["low"].values
    close_idx  = df_clean.index
    ts_to_pos: dict = {ts: i for i, ts in enumerate(close_idx)}
    horizon_td = pd.Timedelta(minutes=horizon)
    last_pos = len(close_idx) - 1

    labels: dict = {}
    n_dropped = 0

    for event_time in events:
        ep = ts_to_pos.get(event_time)
        if ep is None:
            n_dropped += 1
            continue

        t1_ts = event_time + horizon_td
        t1_pos = ts_to_pos.get(t1_ts)
        if t1_pos is None:
            end_pos = close_idx.searchsorted(t1_ts, side="right") - 1
            if end_pos <= ep:
                n_dropped += 1
                continue
            t1_pos = min(end_pos, last_pos)

        if t1_pos <= ep:
            n_dropped += 1
            continue

        path_low = low_vals[ep + 1 : t1_pos + 1]
        if len(path_low) == 0:
            n_dropped += 1
            continue

        close_t = float(close_vals[ep])
        if close_t <= 0:
            n_dropped += 1
            continue

        drawdown = float(path_low.min()) / close_t - 1.0
        labels[event_time] = int(drawdown <= thr)

    if n_dropped > 0:
        logger.info("y_star_bps: dropped %d events (horizon unavailable)", n_dropped)

    result = pd.Series(labels, dtype=int, name="y_star_bps")
    result.index.name = "event_time"
    logger.info(
        "y_star_bps: %d events labelled | positive rate = %.4f (threshold=%d bps)",
        len(result),
        result.mean() if len(result) > 0 else float("nan"),
        threshold_bps,
    )
    return result


# ======================================================================
# FIND BARRIER MULTIPLIER FOR A TARGET POSITIVE RATE
# ======================================================================

def find_barrier_for_rate(
    df_clean: pd.DataFrame,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    target_rate: float,
    pt_sl_ratio: float = 1.0,
    horizon: int = config.TBM_HORIZON_BARS,
    k_lo: float = 0.1,
    k_hi: float = 20.0,
    tol: float = 0.002,
    max_iter: int = 30,
) -> float:
    """Find the barrier multiplier k such that standard TBM positive rate ≈ target_rate.

    Uses bisection on k where barriers are:
        upper = close[t] * (1 + k * vol[t])
        lower = close[t] * (1 − k / pt_sl_ratio * vol[t])

    The positive rate (crash rate) is monotone decreasing in k: wider barriers
    mean fewer events hit the lower barrier within the horizon.

    Parameters
    ----------
    df_clean : pd.DataFrame
        Cleaned OHLCV data with 'close' column and DatetimeIndex.
    events : pd.DatetimeIndex
        CUSUM-detected event timestamps (same as used in labeling).
    volatility : pd.Series
        EWM volatility series aligned with df_clean index.
    target_rate : float
        Desired positive rate (fraction in [0, 1]).
    pt_sl_ratio : float
        Ratio of PT to SL multiplier (1.0 = symmetric barriers).
        SL multiplier = k; PT multiplier = k * pt_sl_ratio.
    horizon : int
        Barrier horizon in bars.
    k_lo, k_hi : float
        Search range for the bisection.
    tol : float
        Stop when |achieved_rate − target_rate| < tol.
    max_iter : int
        Maximum bisection iterations.

    Returns
    -------
    float  Barrier multiplier k that achieves the target positive rate.
    """
    # Inline TBM evaluation to avoid importing circular dependencies
    close_idx  = df_clean.index
    close_vals = df_clean["close"].values
    horizon_td = pd.Timedelta(minutes=horizon)
    last_ts    = close_idx[-1]

    vol_aligned = volatility.reindex(close_idx)
    vol_vals    = vol_aligned.values
    ts_to_pos: dict = {ts: i for i, ts in enumerate(close_idx)}

    def _rate_at_k(k: float) -> float:
        sl = k
        pt = k * pt_sl_ratio
        n_crash = 0
        n_total = 0
        for event_time in events:
            t1_ts = event_time + horizon_td
            if t1_ts > last_ts:
                continue
            ep = ts_to_pos.get(event_time)
            if ep is None:
                continue
            vol_t = float(vol_vals[ep])
            if np.isnan(vol_t) or vol_t <= 0:
                continue
            c_t = float(close_vals[ep])
            upper = c_t * (1.0 + pt * vol_t)
            lower = c_t * (1.0 - sl * vol_t)
            t1_pos = ts_to_pos.get(t1_ts)
            if t1_pos is None:
                end_pos = close_idx.searchsorted(t1_ts, side="right") - 1
                if end_pos <= ep:
                    continue
                t1_pos = min(end_pos, len(close_idx) - 1)
            path = close_vals[ep + 1 : t1_pos + 1]
            if len(path) == 0:
                continue
            lower_hit = np.argmax(path <= lower) if np.any(path <= lower) else -1
            upper_hit = np.argmax(path >= upper) if np.any(path >= upper) else -1
            if lower_hit == -1 and upper_hit == -1:
                n_total += 1  # timeout → no crash
            elif lower_hit == -1:
                n_total += 1  # upper hit → no crash
            elif upper_hit == -1:
                n_crash += 1
                n_total += 1
            elif lower_hit <= upper_hit:
                n_crash += 1
                n_total += 1
            else:
                n_total += 1
        return float(n_crash) / max(1, n_total)

    # Bisect: positive rate is decreasing in k
    lo, hi = k_lo, k_hi
    for iteration in range(max_iter):
        mid = (lo + hi) / 2.0
        rate = _rate_at_k(mid)
        logger.debug("find_barrier_for_rate: iter=%d k=%.4f rate=%.4f target=%.4f",
                     iteration, mid, rate, target_rate)
        if abs(rate - target_rate) < tol:
            logger.info(
                "find_barrier_for_rate: converged k=%.4f (rate=%.4f, target=%.4f) after %d iters",
                mid, rate, target_rate, iteration + 1,
            )
            return mid
        if rate > target_rate:
            lo = mid  # rate too high → need wider barriers (larger k)
        else:
            hi = mid  # rate too low → need narrower barriers (smaller k)

    final_k = (lo + hi) / 2.0
    final_rate = _rate_at_k(final_k)
    logger.warning(
        "find_barrier_for_rate: did not converge after %d iterations; "
        "returning k=%.4f (achieved rate=%.4f vs target=%.4f)",
        max_iter, final_k, final_rate, target_rate,
    )
    return final_k
