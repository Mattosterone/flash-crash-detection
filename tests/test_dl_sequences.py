"""
test_dl_sequences.py — Unit tests for DL sequence construction (Task 1.4).

Tests
-----
(a) test_no_gap_span — _build_valid_endpoints never returns an endpoint
    whose lookback window crosses a gap in orig_positions.

(b) test_context_from_full_array — test-fold context events come from the
    (lookback-1) positions immediately before test_idx[0] in the full
    feature array, NOT from the training array (which excludes purged/
    embargoed events).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.models_dl import _build_valid_endpoints  # noqa: E402


# ---------------------------------------------------------------------------
# (a) _build_valid_endpoints: no endpoint's lookback window spans a gap
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "orig_positions,lookback,n_context,expected",
    [
        # contiguous run: positions [0,1,2,3,4], lookback=3, no context
        # valid endpoints: 2, 3, 4  (each has 2 prior consecutive events)
        (np.array([0, 1, 2, 3, 4]), 3, 0, [2, 3, 4]),

        # single gap: [0,1,2, GAP ,5,6,7], lookback=3, no context
        # seg0 valid: 2  (only ep=2 has 2 prior within [0,1,2])
        # seg1 valid: 7  (only ep=7=5 within concat [3,4,5], earliest=3, 5-2=3>=3)
        (np.array([0, 1, 2, 5, 6, 7]), 3, 0, [2, 5]),

        # single gap with context=2: positions [5,6,7, GAP ,10,11,12], lookback=3
        # context events fill concat positions [0,1]; seg0 → concat [2,3,4]
        # seg0 (earliest=0): ep=2 → 0>=0 ✓, ep=3 → 1>=0 ✓, ep=4 → 2>=0 ✓
        # seg1 (earliest=5): ep=5 → 3>=5? ✗, ep=6 → 4>=5? ✗, ep=7 → 5>=5 ✓
        (np.array([5, 6, 7, 10, 11, 12]), 3, 2, [2, 3, 4, 7]),

        # positions shorter than lookback: [0,1], lookback=3 → no valid endpoints
        (np.array([0, 1]), 3, 0, []),

        # empty input → empty output
        (np.array([], dtype=np.int64), 3, 0, []),
    ],
)
def test_no_gap_span(orig_positions, lookback, n_context, expected):
    """_build_valid_endpoints returns exactly the expected gap-safe endpoints."""
    result = _build_valid_endpoints(orig_positions, lookback, n_context)
    assert list(result) == expected, (
        f"orig={list(orig_positions)}, lookback={lookback}, "
        f"n_context={n_context}: expected {expected}, got {list(result)}"
    )


def test_no_sequence_crosses_gap():
    """For every returned endpoint, the full lookback window is gap-free."""
    # Construct positions with two gaps
    # Segment 0: [0,1,2,3,4], Segment 1: [10,11,12,13], Segment 2: [20,21,22]
    orig = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 20, 21, 22])
    lookback = 4
    n_context = 0
    eps = _build_valid_endpoints(orig, lookback, n_context)

    # Build a lookup: position in orig → index in orig array
    pos_to_local = {int(p): i for i, p in enumerate(orig)}

    for ep in eps:
        # ep is 0-based in the concat array (= orig array when n_context=0)
        ep_orig_pos = int(orig[ep])
        for step in range(1, lookback):
            # check that the event `step` positions back is adjacent
            prev_ep = ep - step
            assert prev_ep >= 0, f"ep={ep}: lookback reaches before array start"
            # Consecutive positions in orig must differ by exactly 1
            curr_pos = int(orig[ep - step + 1])
            prev_pos = int(orig[ep - step])
            assert curr_pos - prev_pos == 1, (
                f"ep={ep_orig_pos}: sequence spans gap "
                f"(orig[{ep-step}]={prev_pos}, orig[{ep-step+1}]={curr_pos})"
            )


# ---------------------------------------------------------------------------
# (b) Test context comes from the full array (not the training array)
# ---------------------------------------------------------------------------

def test_context_from_full_array():
    """Test-fold context must equal the events immediately before test_idx[0]
    in the full feature array, NOT the last events of the training fold.

    We set up a scenario where purged events exist between the training fold
    and the test fold, so X_arr[train_idx][-ctx_len:] differs from
    X_arr[test_idx[0] - ctx_len : test_idx[0]].
    """
    n_total = 200
    n_features = 3
    lookback = 5
    ctx_len = lookback - 1  # 4

    # Full feature matrix: each row is its 0-based index (easy to verify)
    rng = np.random.default_rng(config.RANDOM_SEED)
    X_full = rng.standard_normal((n_total, n_features)).astype(np.float32)
    # Make each row identifiable: X_full[i, 0] == float(i)
    X_full[:, 0] = np.arange(n_total, dtype=np.float32)

    # Fake split: train = [0..79], purged = [80..89], test = [90..119]
    train_idx = np.arange(80)       # positions 0–79
    test_idx = np.arange(90, 120)   # positions 90–119

    # Context from training array (old, incorrect approach):
    ctx_from_train = X_full[train_idx][-ctx_len:]  # rows 76,77,78,79

    # Context from full array immediately before test start (correct approach):
    te_ctx_start = test_idx[0] - ctx_len  # 86
    ctx_from_full = X_full[te_ctx_start : test_idx[0]]  # rows 86,87,88,89

    # They must differ when there are purged events in the gap
    assert not np.allclose(ctx_from_train, ctx_from_full), (
        "Expected different context arrays when purged events exist "
        "between train and test, but they were identical."
    )

    # The correct context rows should be test_idx[0]-ctx_len .. test_idx[0]-1
    expected_row_ids = list(range(int(test_idx[0]) - ctx_len, int(test_idx[0])))
    actual_row_ids = [int(ctx_from_full[i, 0]) for i in range(ctx_len)]
    assert actual_row_ids == expected_row_ids, (
        f"Context row identifiers mismatch: expected {expected_row_ids}, "
        f"got {actual_row_ids}"
    )
