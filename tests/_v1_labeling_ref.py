"""
_v1_labeling_ref.py — Reference implementation of apply_adaptive_tbm from v1-submitted.

Extracted verbatim from git tag v1-submitted (commit 91e2119), with config references
replaced by their v1 literal values so this module has no config dependency.

v1 config values used:
    TBM_PROFIT_TAKING      = 5.0
    TBM_STOP_LOSS          = 5.0
    TBM_HORIZON_BARS       = 60
    TBM_ADAPTIVE_PT_LOW_VOL  = 2.0  -> low_vol_factor  = 2.0 / 5.0 = 0.4
    TBM_ADAPTIVE_PT_HIGH_VOL = 1.0  -> high_vol_factor = 1.0 / 5.0 = 0.2
    TBM_ADAPTIVE_VOL_LOOKBACK = 100
    high_vol_pct = 75.0, low_vol_pct = 25.0
    CRASH_LABEL = 1, NO_CRASH_LABEL = 0

Used only in tests/test_labeling.py for regression checks.  Do NOT import
in src/ or notebooks.
"""

import gc

import numpy as np
import pandas as pd

_CRASH_LABEL = 1
_NO_CRASH_LABEL = 0


def _barrier_touch_v1(
    close_vals: np.ndarray,
    close_idx: pd.DatetimeIndex,
    event_pos: int,
    t1_pos: int,
    upper: float,
    lower: float,
) -> tuple:
    path = close_vals[event_pos + 1 : t1_pos + 1]

    lower_hits = np.where(path <= lower)[0]
    upper_hits = np.where(path >= upper)[0]

    first_lower = lower_hits[0] if len(lower_hits) > 0 else None
    first_upper = upper_hits[0] if len(upper_hits) > 0 else None

    if first_lower is None and first_upper is None:
        return close_idx[t1_pos], _NO_CRASH_LABEL, "timeout"

    if first_lower is None:
        pos = event_pos + 1 + first_upper
        return close_idx[pos], _NO_CRASH_LABEL, "pt"

    if first_upper is None:
        pos = event_pos + 1 + first_lower
        return close_idx[pos], _CRASH_LABEL, "sl"

    if first_lower <= first_upper:
        pos = event_pos + 1 + first_lower
        return close_idx[pos], _CRASH_LABEL, "sl"
    else:
        pos = event_pos + 1 + first_upper
        return close_idx[pos], _NO_CRASH_LABEL, "pt"


def apply_adaptive_tbm_v1(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    pt: float = 5.0,
    sl: float = 5.0,
    max_horizon: int = 60,
    regime_window: int = 100,
    high_vol_pct: float = 75.0,
    low_vol_pct: float = 25.0,
    high_vol_factor: float = 0.2,   # 1.0 / 5.0
    low_vol_factor: float = 0.4,    # 2.0 / 5.0
) -> pd.DataFrame:
    """Exact v1-submitted adaptive TBM logic (no empty-path fix, factor-based API)."""
    close_idx = close.index
    close_vals = close.values
    last_ts = close_idx[-1]
    horizon_td = pd.Timedelta(minutes=max_horizon)

    vol_aligned = volatility.reindex(close_idx)
    vol_vals = vol_aligned.values

    rolling_rank = vol_aligned.rolling(regime_window, min_periods=regime_window).rank(pct=True)
    rank_vals = rolling_rank.values

    high_threshold = high_vol_pct / 100.0
    low_threshold = low_vol_pct / 100.0

    ts_to_pos: dict = {ts: i for i, ts in enumerate(close_idx)}

    rows: list = []

    for event_time in events:
        t1_ts = event_time + horizon_td
        if t1_ts > last_ts:
            continue

        event_pos = ts_to_pos.get(event_time)
        if event_pos is None:
            continue

        sigma = vol_vals[event_pos]
        if np.isnan(sigma) or sigma == 0.0:
            continue

        rank = rank_vals[event_pos]
        if np.isnan(rank):
            continue

        if rank > high_threshold:
            regime = "high"
            pt_adj = pt * high_vol_factor
            sl_adj = sl * high_vol_factor
        elif rank < low_threshold:
            regime = "low"
            pt_adj = pt * low_vol_factor
            sl_adj = sl * low_vol_factor
        else:
            regime = "normal"
            pt_adj = pt
            sl_adj = sl

        c0 = close_vals[event_pos]
        upper = c0 * (1.0 + pt_adj * sigma)
        lower = c0 * (1.0 - sl_adj * sigma)

        t1_pos = close_idx.searchsorted(t1_ts, side="right") - 1

        touch_ts, label, barrier_type = _barrier_touch_v1(
            close_vals, close_idx, event_pos, t1_pos, upper, lower
        )

        rows.append(
            {
                "t1": touch_ts,
                "trgt": sigma,
                "bin": label,
                "barrier_type": barrier_type,
                "regime": regime,
                "pt_adj": pt_adj,
                "sl_adj": sl_adj,
            }
        )

    valid_events = [
        e
        for e in events
        if ts_to_pos.get(e) is not None
        and not np.isnan(vol_vals[ts_to_pos[e]])
        and vol_vals[ts_to_pos[e]] != 0.0
        and not np.isnan(rank_vals[ts_to_pos[e]])
        and (e + horizon_td) <= last_ts
    ]
    labels = pd.DataFrame(rows)
    labels.index = pd.DatetimeIndex(valid_events)
    labels.index.name = "datetime"

    del rows, valid_events, rolling_rank, rank_vals
    gc.collect()
    return labels
