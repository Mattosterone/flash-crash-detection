"""
sensitivity.py — Phase: sensitivity (Task 4 — R3.4, R5.4, R5.5, R5.9).

Sweeps six parameter groups using LightGBM (fixed params, no tuning) under
Purged-Embargo CV.  For each configuration, three label variants are built:
  L0 — standard TBM (baseline)
  L1 — adaptive TBM with this config's λ / q / window / scale / H
  L5 — prevalence-matched standard (bisection to match L1 positive rate)

Groups swept:
  A — CUSUM threshold multiplier m ∈ SENSITIVITY_CUSUM_M
  B — Volatility-regime percentile cuts q ∈ SENSITIVITY_Q_PAIRS
  C — Adaptive λ triplets ∈ SENSITIVITY_LAMBDA_TRIPLETS
  D — Rolling rank window ∈ SENSITIVITY_RANK_WINDOWS
  E — Barrier scaling asymmetry ∈ SENSITIVITY_ASYM_MODES
  F — Barrier horizon H ∈ SENSITIVITY_HORIZONS

Test-mode rule: only the first and last value of each list is run.

Caching: each configuration is identified by a 12-char MD5 hash of its
parameter values.  OOF parquet files are named
  sensitivity_{hash}_{L0|L1|L5}_lgbm.parquet
so a crashed run auto-resumes without retraining completed configs.

Outputs (outputs/<mode>/tables/):
  sensitivity_metrics.csv    — per-config × per-label prevalence-aware metrics
  sensitivity_bootstrap.csv  — L1−L5 block-bootstrap diffs (95% CI + p-value)
  sensitivity_configs.csv    — full parameter grid with hashes

Outputs (outputs/<mode>/figures/):
  sensitivity_panels.png     — 6-panel figure (one panel per group)

Public API
----------
run_sensitivity()
    Main orchestrator; called by run_all.py.
"""

import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.cusum import compute_ewm_volatility, cusum_filter
from src.features import engineer_features, get_feature_matrix
from src.label_comparison import _bootstrap_diff, _find_matched_k
from src.labeling import _barrier_touch, apply_adaptive_tbm, apply_standard_tbm
from src.metrics import compute_metrics
from src.models_ml import train_evaluate_ml
from src.purged_cv import PurgedEmbargoKFold
from src.sample_weights import compute_sample_weights
from src.utils import load_result, setup_logging, set_reproducibility

logger = setup_logging(__name__)


# ======================================================================
# TEST-MODE TRUNCATION
# ======================================================================

def _test_truncate(lst: list) -> list:
    """In test mode return only first and last element; full mode returns all.

    Parameters
    ----------
    lst : list
        Full parameter list.

    Returns
    -------
    list
        Truncated (test) or full list.
    """
    if config.IS_TEST and len(lst) > 2:
        return [lst[0], lst[-1]]
    return lst


# ======================================================================
# CONFIGURATION GRID
# ======================================================================

def _build_all_configs() -> list[dict]:
    """Build the complete list of sensitivity configurations.

    Each dict contains all parameters needed to reproduce one experiment.
    The ``group`` and ``name`` keys are for display only and are excluded
    from the hash.

    Returns
    -------
    list[dict]
        One dict per configuration.  Keys:
        group, name, cusum_m, pt, sl, h,
        lam_low, lam_norm, lam_high, q_low, q_high, rank_window, scale.
    """
    # Primary (paper) parameter values used as defaults for each group
    base: dict = {
        "cusum_m":   config.CUSUM_THRESHOLD_MULTIPLIER,     # 3.0
        "pt":        config.TBM_PROFIT_TAKING,               # 5.0
        "sl":        config.TBM_STOP_LOSS,                   # 5.0
        "h":         config.TBM_HORIZON_BARS,                # 60
        "lam_low":   config.ADAPTIVE_LAMBDA["low"],          # 0.75
        "lam_norm":  config.ADAPTIVE_LAMBDA["normal"],       # 1.00
        "lam_high":  config.ADAPTIVE_LAMBDA["high"],         # 1.25
        "q_low":     config.ADAPTIVE_Q[0],                   # 0.25
        "q_high":    config.ADAPTIVE_Q[1],                   # 0.75
        "rank_window": config.ADAPTIVE_RANK_WINDOW,          # 1440
        "scale":     "both",
    }

    configs: list[dict] = []

    # ── Group A: CUSUM threshold multiplier ──────────────────────────────
    for m in _test_truncate(config.SENSITIVITY_CUSUM_M):
        cfg = {**base, "group": "A", "cusum_m": m,
               "name": f"A_m{m:.1f}"}
        configs.append(cfg)

    # ── Group B: Percentile-cut pairs (q_low, q_high) ────────────────────
    for ql, qh in _test_truncate(config.SENSITIVITY_Q_PAIRS):
        cfg = {**base, "group": "B", "q_low": ql, "q_high": qh,
               "name": f"B_q{ql}_{qh}"}
        configs.append(cfg)

    # ── Group C: λ triplets (lam_low, lam_norm, lam_high) ────────────────
    for ll, ln, lh in _test_truncate(config.SENSITIVITY_LAMBDA_TRIPLETS):
        cfg = {**base, "group": "C", "lam_low": ll, "lam_norm": ln, "lam_high": lh,
               "name": f"C_lam{ll}_{ln}_{lh}"}
        configs.append(cfg)

    # ── Group D: Rolling rank window ──────────────────────────────────────
    for rw in _test_truncate(config.SENSITIVITY_RANK_WINDOWS):
        cfg = {**base, "group": "D", "rank_window": rw,
               "name": f"D_rw{rw}"}
        configs.append(cfg)

    # ── Group E: Barrier scaling asymmetry ───────────────────────────────
    for mode in _test_truncate(config.SENSITIVITY_ASYM_MODES):
        cfg = {**base, "group": "E", "scale": mode,
               "name": f"E_{mode}"}
        configs.append(cfg)

    # ── Group F: Barrier horizon ──────────────────────────────────────────
    for h in _test_truncate(config.SENSITIVITY_HORIZONS):
        cfg = {**base, "group": "F", "h": h,
               "name": f"F_h{h}"}
        configs.append(cfg)

    return configs


def _config_hash(cfg: dict) -> str:
    """Return a 12-char MD5 hash of the config's parameter values.

    ``group`` and ``name`` are excluded so renaming never breaks caching.

    Parameters
    ----------
    cfg : dict
        Sensitivity configuration dict.

    Returns
    -------
    str
        12-character hex digest.
    """
    param_keys = (
        "cusum_m", "pt", "sl", "h",
        "lam_low", "lam_norm", "lam_high",
        "q_low", "q_high", "rank_window", "scale",
    )
    key_dict = {k: cfg[k] for k in param_keys}
    serialised = json.dumps(key_dict, sort_keys=True)
    return hashlib.md5(serialised.encode()).hexdigest()[:12]


def _oof_path(cfg_hash: str, label_id: str) -> Path:
    """Return the cache path for one (config, label) OOF parquet.

    Parameters
    ----------
    cfg_hash : str
        12-char hash from :func:`_config_hash`.
    label_id : str
        "L0", "L1", or "L5".

    Returns
    -------
    Path
        Absolute path in PREDICTIONS_DIR.
    """
    return config.PREDICTIONS_DIR / f"sensitivity_{cfg_hash}_{label_id}_lgbm.parquet"


def _stats_path(cfg_hash: str) -> Path:
    """Return the path for the per-config descriptive-stats JSON file."""
    return config.PREDICTIONS_DIR / f"sensitivity_{cfg_hash}_stats.json"


# ======================================================================
# CUSTOM ADAPTIVE TBM (supports all 4 scale modes)
# ======================================================================

def _apply_adaptive_sensitivity(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    cfg: dict,
) -> pd.DataFrame:
    """Apply adaptive TBM supporting all four scale modes.

    Modes "both" and "lower_only" delegate to :func:`apply_adaptive_tbm`.
    Modes "upper_only" and "lower_1.5x" are implemented inline here.

    Parameters
    ----------
    close : pd.Series
        Close price series with DatetimeIndex.
    events : pd.DatetimeIndex
        CUSUM event timestamps.
    volatility : pd.Series
        EWM volatility series aligned with ``close``.
    cfg : dict
        Sensitivity configuration dict.

    Returns
    -------
    pd.DataFrame
        Labeled DataFrame with columns: t1, trgt, bin, barrier_type, regime.

    Raises
    ------
    RuntimeError
        If no valid events remain after filtering.
    ValueError
        If cfg["scale"] is not one of the four recognised modes.
    """
    scale = cfg["scale"]
    lam = {
        "low":    cfg["lam_low"],
        "normal": cfg["lam_norm"],
        "high":   cfg["lam_high"],
    }

    if scale in ("both", "lower_only"):
        return apply_adaptive_tbm(
            close, events, volatility,
            pt=cfg["pt"],
            sl=cfg["sl"],
            max_horizon=cfg["h"],
            adaptive_lambda=lam,
            adaptive_q=(cfg["q_low"], cfg["q_high"]),
            rank_window=cfg["rank_window"],
            scale=scale,
        )

    if scale not in ("upper_only", "lower_1.5x"):
        raise ValueError(
            f"_apply_adaptive_sensitivity: unknown scale mode {scale!r}. "
            "Must be one of: both, lower_only, upper_only, lower_1.5x."
        )

    # ── Custom implementation for upper_only and lower_1.5x ──────────────
    pt          = cfg["pt"]
    sl          = cfg["sl"]
    h           = cfg["h"]
    q_low       = cfg["q_low"]
    q_high      = cfg["q_high"]
    rank_window = cfg["rank_window"]

    close_idx  = close.index
    close_vals = close.values
    last_ts    = close_idx[-1]
    horizon_td = pd.Timedelta(minutes=h)

    vol_aligned = volatility.reindex(close_idx)
    vol_vals    = vol_aligned.values

    logger.info(
        "_apply_adaptive_sensitivity (%s): computing rolling rank (window=%d) …",
        scale, rank_window,
    )
    rolling_rank = (
        vol_aligned
        .rolling(rank_window, min_periods=rank_window)
        .rank(pct=True)
    )
    rank_vals = rolling_rank.values
    del rolling_rank
    gc.collect()

    ts_to_pos: dict = {ts: i for i, ts in enumerate(close_idx)}

    rows: list[dict] = []
    valid_times: list[pd.Timestamp] = []

    for event_time in events:
        t1_ts = event_time + horizon_td
        if t1_ts > last_ts:
            continue
        pos = ts_to_pos.get(event_time)
        if pos is None:
            continue
        t1_pos = close_idx.searchsorted(t1_ts, side="right") - 1
        if t1_pos <= pos:
            continue

        sigma = vol_vals[pos]
        if np.isnan(sigma) or sigma == 0.0:
            continue

        rank = rank_vals[pos]
        if np.isnan(rank):
            continue

        if rank > q_high:
            regime = "high"
        elif rank < q_low:
            regime = "low"
        else:
            regime = "normal"

        l = lam[regime]
        c0 = close_vals[pos]

        if scale == "upper_only":
            # Only PT is widened/narrowed by λ; SL is fixed at base level
            pt_adj = pt * l
            sl_adj = sl
        else:
            # lower_1.5x: SL is scaled by λ × 1.5; PT is fixed
            pt_adj = pt
            sl_adj = sl * l * 1.5

        upper = c0 * (1.0 + pt_adj * sigma)
        lower = c0 * (1.0 - sl_adj * sigma)

        touch_ts, label, barrier_type = _barrier_touch(
            close_vals, close_idx, pos, t1_pos, upper, lower
        )

        rows.append({
            "t1":           touch_ts,
            "trgt":         sigma,
            "bin":          label,
            "barrier_type": barrier_type,
            "regime":       regime,
            "pt_adj":       pt_adj,
            "sl_adj":       sl_adj,
        })
        valid_times.append(event_time)

    if not rows:
        raise RuntimeError(
            f"_apply_adaptive_sensitivity (scale={scale!r}): "
            "no valid events after filtering. "
            "Check data range, rank_window, and horizon."
        )

    labels = pd.DataFrame(rows, index=pd.DatetimeIndex(valid_times))
    labels.index.name = "datetime"

    pos_rate = float(labels["bin"].mean())
    logger.info(
        "Adaptive TBM (%s): %d events -> %d labeled | crash=%.2f%%",
        scale, len(events), len(labels), 100.0 * pos_rate,
    )

    del rows, valid_times
    gc.collect()
    return labels


# ======================================================================
# LABEL BUILDING FOR ONE CONFIG
# ======================================================================

def _build_labels_for_config(
    close: pd.Series,
    events: pd.DatetimeIndex,
    volatility: pd.Series,
    cfg: dict,
) -> dict[str, pd.DataFrame]:
    """Build L0, L1, and L5 labels for one sensitivity configuration.

    Parameters
    ----------
    close : pd.Series
        Close price series.
    events : pd.DatetimeIndex
        CUSUM event timestamps.
    volatility : pd.Series
        EWM volatility series.
    cfg : dict
        Sensitivity configuration dict.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys "L0", "L1", "L5"; values are labeled DataFrames.

    Raises
    ------
    RuntimeError
        From labeling functions or bisection if computation fails.
    """
    pt = cfg["pt"]
    sl = cfg["sl"]
    h  = cfg["h"]

    logger.info("Building L0 (standard) for config %s …", cfg["name"])
    l0 = apply_standard_tbm(close, events, volatility, pt=pt, sl=sl, max_horizon=h)

    logger.info("Building L1 (adaptive, scale=%s) for config %s …", cfg["scale"], cfg["name"])
    l1 = _apply_adaptive_sensitivity(close, events, volatility, cfg)

    target_rate = float(l1["bin"].mean())
    logger.info(
        "Building L5 (prevalence-matched std) for config %s — target=%.6f …",
        cfg["name"], target_rate,
    )
    k = _find_matched_k(
        close, events, volatility,
        target_rate=target_rate,
        pt_base=pt,
        sl_base=sl,
        max_horizon=h,
        tol=config.LABEL_MATCH_TOLERANCE,
    )
    l5 = apply_standard_tbm(close, events, volatility, pt=pt * k, sl=sl * k, max_horizon=h)

    logger.info(
        "Config %s labels: "
        "L0 n=%d pos=%.3f | L1 n=%d pos=%.3f | L5 n=%d pos=%.3f | k_L5=%.4f",
        cfg["name"],
        len(l0), float(l0["bin"].mean()),
        len(l1), float(l1["bin"].mean()),
        len(l5), float(l5["bin"].mean()),
        k,
    )

    return {"L0": l0, "L1": l1, "L5": l5}


# ======================================================================
# BOOTSTRAP FOR ONE CONFIG (L1 − L5)
# ======================================================================

def _run_bootstrap_sens(
    path_L1: Path,
    path_L5: Path,
    cfg: dict,
    cfg_hash: str,
) -> list[dict]:
    """Run block-bootstrap significance test for L1 − L5 for one config.

    Parameters
    ----------
    path_L1 : Path
        OOF parquet for L1.
    path_L5 : Path
        OOF parquet for L5.
    cfg : dict
        Sensitivity configuration dict.
    cfg_hash : str
        12-char hash for this config.

    Returns
    -------
    list[dict]
        Rows for sensitivity_bootstrap.csv; one row per metric.
    """
    oof_1 = pd.read_parquet(path_L1)
    oof_5 = pd.read_parquet(path_L5)

    common = oof_1.index.intersection(oof_5.index)
    if len(common) == 0:
        raise RuntimeError(
            f"Config {cfg['name']}: no common events between L1 and L5 OOF files."
        )

    oof_1 = oof_1.loc[common]
    oof_5 = oof_5.loc[common]

    y_true_1 = oof_1["y_true"].values.astype(np.int32)
    y_true_5 = oof_5["y_true"].values.astype(np.int32)
    prob_1   = oof_1["y_prob"].values.astype(np.float64)
    prob_5   = oof_5["y_prob"].values.astype(np.float64)
    thr_1    = float(oof_1["threshold"].median())
    thr_5    = float(oof_5["threshold"].median())

    del oof_1, oof_5
    gc.collect()

    rows: list[dict] = []
    for metric in config.SENSITIVITY_BOOTSTRAP_METRICS:
        obs, ci_lo, ci_hi, p_boot = _bootstrap_diff(
            y_true_a=y_true_1,
            prob_a=prob_1,
            y_true_b=y_true_5,
            prob_b=prob_5,
            threshold_a=thr_1,
            threshold_b=thr_5,
            event_times=common,
            metric=metric,
            n_boot=config.BOOTSTRAP_N,
            seed=config.RANDOM_SEED,
        )
        rows.append({
            "group":      cfg["group"],
            "name":       cfg["name"],
            "hash":       cfg_hash,
            "metric":     metric,
            "obs_diff":   round(obs,    6),
            "ci_low_95":  round(ci_lo,  6),
            "ci_high_95": round(ci_hi,  6),
            "p_boot":     round(p_boot, 6),
        })
        logger.info(
            "Bootstrap L1−L5 | %s | %s: diff=%+.5f [%.5f, %.5f] p=%.4f",
            cfg["name"], metric, obs, ci_lo, ci_hi, p_boot,
        )

    return rows


# ======================================================================
# PER-CONFIG RUNNER
# ======================================================================

def _run_one_config(
    cfg: dict,
    close: pd.Series,
    volatility: pd.Series,
    log_return: pd.Series,
    cusum_vol: pd.Series,
    events_raw: pd.DatetimeIndex,
    X_base_primary: pd.DataFrame,
    df_features: Optional[pd.DataFrame],
    n_bars: int,
) -> tuple[list[dict], list[dict]]:
    """Run training and evaluation for one sensitivity configuration.

    Checks the per-config cache (OOF parquets + stats JSON) first; if all
    files are present the training step is skipped.

    Parameters
    ----------
    cfg : dict
        Sensitivity configuration dict from :func:`_build_all_configs`.
    close : pd.Series
        Bar-level close prices (full data, not event-level).
    volatility : pd.Series
        EWM volatility for TBM barrier widths (span=TBM_VOLATILITY_SPAN).
    log_return : pd.Series
        Bar-level log returns (used only for group A CUSUM re-run).
    cusum_vol : pd.Series
        EWM volatility with span=CUSUM_LOOKBACK, used to build CUSUM thresholds.
    events_raw : pd.DatetimeIndex
        Primary CUSUM event timestamps (m=config.CUSUM_THRESHOLD_MULTIPLIER).
    X_base_primary : pd.DataFrame
        Feature matrix aligned to primary CUSUM events.
    df_features : pd.DataFrame or None
        Bar-level feature DataFrame (required only for group A configs).
    n_bars : int
        Total number of bars in the full dataset (for event_rate computation).

    Returns
    -------
    tuple (metrics_rows, bootstrap_rows)
        metrics_rows  : list[dict] — 3 rows (L0, L1, L5) per config
        bootstrap_rows : list[dict] — bootstrap L1−L5 diffs (one per metric)

    Raises
    ------
    RuntimeError
        If any computation step fails (fail-loudly rule).
    """
    cfg_hash = _config_hash(cfg)
    paths = {lid: _oof_path(cfg_hash, lid) for lid in ("L0", "L1", "L5")}
    stats_p = _stats_path(cfg_hash)

    all_cached = all(p.exists() for p in paths.values()) and stats_p.exists()

    if not all_cached:
        logger.info(
            "Config %s (%s): cache miss — training …", cfg["name"], cfg_hash
        )

        # ── Determine events and feature base ────────────────────────────
        if cfg["group"] == "A":
            if df_features is None:
                raise RuntimeError(
                    "Group A requires df_features (bar-level feature matrix). "
                    "Ensure it was computed before processing group A configs."
                )
            threshold = cusum_vol * cfg["cusum_m"]
            events = cusum_filter(log_return, threshold)
            logger.info(
                "Group A: m=%.1f -> %d CUSUM events", cfg["cusum_m"], len(events)
            )
            events_df = pd.DataFrame({"event": 1}, index=events)
            X_base = get_feature_matrix(df_features, events_df)
        else:
            events = events_raw
            X_base = X_base_primary

        # ── Build L0, L1, L5 labels ──────────────────────────────────────
        labels_dict = _build_labels_for_config(close, events, volatility, cfg)

        # Descriptive stats (computed from labels before filtering)
        l1_lbl = labels_dict["L1"]
        l0_lbl = labels_dict["L0"]

        n_cusum_events = len(events)
        event_rate     = 100.0 * n_cusum_events / n_bars
        pos_rate_L0    = float(l0_lbl["bin"].mean())
        pos_rate_L1    = float(l1_lbl["bin"].mean())
        mean_horizon_L1 = float(
            (l1_lbl["t1"] - l1_lbl.index).dt.total_seconds().mean() / 60.0
        )

        # Save stats
        stats = {
            "n_cusum_events": n_cusum_events,
            "event_rate":     event_rate,
            "pos_rate_L0":    pos_rate_L0,
            "pos_rate_L1":    pos_rate_L1,
            "mean_horizon_L1": mean_horizon_L1,
        }
        with open(stats_p, "w", encoding="utf-8") as fh:
            json.dump(stats, fh)

        # ── Train LightGBM for each label ─────────────────────────────────
        for label_id, labels in labels_dict.items():
            common = X_base.index.intersection(labels.index)
            if len(common) == 0:
                raise RuntimeError(
                    f"Config {cfg['name']} {label_id}: "
                    "no common events between feature matrix and labels."
                )

            n_miss_pct = 100.0 * (len(labels) - len(common)) / max(1, len(labels))
            if n_miss_pct > 10.0:
                raise RuntimeError(
                    f"Config {cfg['name']} {label_id}: "
                    f"{n_miss_pct:.1f}% of labeled events have no features. "
                    "Re-run the pipeline and features phases."
                )

            X = X_base.loc[common, config.FEATURE_NAMES].copy()
            y = labels.loc[common, "bin"].copy()
            t1 = labels.loc[common, "t1"].copy()

            weights = compute_sample_weights(
                event_starts=labels.loc[common].index,
                event_ends=t1,
                close_index=close.index,
            )

            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            if n_pos == 0 or n_neg == 0:
                raise RuntimeError(
                    f"Config {cfg['name']} {label_id}: "
                    f"degenerate labels (n_pos={n_pos}, n_neg={n_neg})."
                )

            class_ratio = float(n_neg / n_pos)
            xgb_params  = {k: v for k, v in config.XGBOOST_PARAMS.items()
                           if k != "use_label_encoder"}
            xgb_params["scale_pos_weight"] = class_ratio
            # LightGBM only — ignore XGBoost params here
            model = LGBMClassifier(**config.LGBM_PARAMS)

            cv = PurgedEmbargoKFold(
                n_splits=config.CV_N_SPLITS,
                t1=t1,
                embargo_pct=config.CV_PCT_EMBARGO,
            )

            # experiment name maps to: PREDICTIONS_DIR / f"{experiment}_lgbm.parquet"
            experiment = f"sensitivity_{cfg_hash}_{label_id}"

            logger.info(
                "Config %s | %s | %s: n=%d pos_rate=%.3f",
                cfg["name"], label_id, "lgbm", len(X), float(y.mean()),
            )

            train_evaluate_ml(
                X=X, y=y, t1=t1, weights=weights,
                model_name="lgbm",
                model=model,
                cv=cv,
                tune=False,
                experiment=experiment,
                labeling=label_id.lower(),
            )

            # Verify that the OOF file was saved to the expected cache path
            saved = config.PREDICTIONS_DIR / f"{experiment}_lgbm.parquet"
            if saved != paths[label_id]:
                raise RuntimeError(
                    f"OOF file saved to unexpected path: {saved}. "
                    f"Expected: {paths[label_id]}"
                )

            del X, y, t1, weights, model, cv
            gc.collect()

        del labels_dict, X_base
        gc.collect()

    else:
        logger.info(
            "Config %s (%s): all OOF files and stats cached — skipping training.",
            cfg["name"], cfg_hash,
        )

    # ── Load stats ────────────────────────────────────────────────────────
    with open(stats_p, "r", encoding="utf-8") as fh:
        stats = json.load(fh)

    # ── Compute metrics from OOF files ────────────────────────────────────
    metrics_rows: list[dict] = []
    for label_id in ("L0", "L1", "L5"):
        oof = pd.read_parquet(paths[label_id])
        thr = float(oof["threshold"].median())
        m   = compute_metrics(oof["y_true"].values, oof["y_prob"].values, threshold=thr)

        row: dict = {
            "group":       cfg["group"],
            "name":        cfg["name"],
            "hash":        cfg_hash,
            "label":       label_id,
            # Config parameters
            "cusum_m":     cfg["cusum_m"],
            "h":           cfg["h"],
            "pt":          cfg["pt"],
            "sl":          cfg["sl"],
            "lam_low":     cfg["lam_low"],
            "lam_norm":    cfg["lam_norm"],
            "lam_high":    cfg["lam_high"],
            "q_low":       cfg["q_low"],
            "q_high":      cfg["q_high"],
            "rank_window": cfg["rank_window"],
            "scale":       cfg["scale"],
            # Descriptive stats (from labels, same for all 3 label variants)
            "n_cusum_events":  stats["n_cusum_events"],
            "event_rate":      round(stats["event_rate"], 4),
            "pos_rate_L0":     round(stats["pos_rate_L0"], 4),
            "pos_rate_L1":     round(stats["pos_rate_L1"], 4),
            "mean_horizon_L1": round(stats["mean_horizon_L1"], 2),
            # Training-set size (after feature alignment)
            "n_events_trained": len(oof),
            # Prevalence-aware metrics
            **{k: round(v, 6) for k, v in m.items()},
        }
        metrics_rows.append(row)

        del oof
        gc.collect()

    # ── Bootstrap L1 − L5 ─────────────────────────────────────────────────
    boot_rows = _run_bootstrap_sens(paths["L1"], paths["L5"], cfg, cfg_hash)

    return metrics_rows, boot_rows


# ======================================================================
# MULTI-PANEL FIGURE
# ======================================================================

def _make_sensitivity_figure(metrics_df: pd.DataFrame) -> None:
    """Plot 6-panel sensitivity figure (one panel per parameter group).

    Each panel shows normalised average precision (normalized_ap) vs the
    varied parameter value for L0 (dashed), L1 (solid), and L5 (dotted),
    for the LightGBM model.

    The figure is saved to config.FIGURES_DIR / "sensitivity_panels.png".

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Output of run_sensitivity consolidated into a DataFrame
        (sensitivity_metrics.csv with columns label, group, name, normalised_ap,
        roc_auc, and the parameter columns).

    Raises
    ------
    RuntimeError
        If metrics_df is empty or missing required columns.
    """
    required = {"group", "name", "label", "normalized_ap", "roc_auc"}
    missing = required - set(metrics_df.columns)
    if missing:
        raise RuntimeError(
            f"_make_sensitivity_figure: missing columns in metrics_df: {missing}"
        )

    metric_col = "normalized_ap"
    metric_label = "Normalised AP"

    group_meta: dict[str, dict] = {
        "A": {"x_col": "cusum_m",    "x_label": "CUSUM m",          "log": False},
        "B": {"x_col": "q_low",      "x_label": "q_low (regime cut)", "log": False},
        "C": {"x_col": "lam_high",   "x_label": "λ_high",           "log": False},
        "D": {"x_col": "rank_window","x_label": "Rank window (bars)", "log": True},
        "E": {"x_col": "scale",      "x_label": "Scale mode",        "log": False},
        "F": {"x_col": "h",          "x_label": "Horizon H (bars)",  "log": False},
    }

    label_styles: dict[str, dict] = {
        "L0": {"linestyle": "--", "marker": "o", "label": "L0 Standard"},
        "L1": {"linestyle": "-",  "marker": "s", "label": "L1 Adaptive"},
        "L5": {"linestyle": ":",  "marker": "^", "label": "L5 Matched std"},
    }
    label_colors = {
        "L0": config.MODEL_COLORS.get("rf",   "#009E73"),
        "L1": config.MODEL_COLORS.get("lgbm", "#0072B2"),
        "L5": config.MODEL_COLORS.get("xgboost", "#E69F00"),
    }

    try:
        plt.style.use(config.FIGURE_STYLE)
    except OSError:
        pass  # style not found on this matplotlib version — use default

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()

    for ax_idx, (group_id, gmeta) in enumerate(group_meta.items()):
        ax = axes_flat[ax_idx]
        gdf = metrics_df[metrics_df["group"] == group_id]

        if gdf.empty:
            ax.set_visible(False)
            continue

        x_col = gmeta["x_col"]
        all_x_vals = sorted(gdf[x_col].unique(), key=lambda v: str(v))

        for label_id, lstyle in label_styles.items():
            ldf = gdf[gdf["label"] == label_id]
            if ldf.empty:
                continue

            if group_id == "E":
                # Categorical x-axis
                y_vals = [
                    float(ldf.loc[ldf[x_col] == xv, metric_col].iloc[0])
                    if not ldf.loc[ldf[x_col] == xv, metric_col].empty else float("nan")
                    for xv in all_x_vals
                ]
                ax.plot(
                    range(len(all_x_vals)), y_vals,
                    color=label_colors[label_id],
                    **lstyle,
                )
                ax.set_xticks(range(len(all_x_vals)))
                ax.set_xticklabels(
                    [str(v) for v in all_x_vals],
                    rotation=20, ha="right",
                    fontsize=config.FIGURE_TICK_SIZE,
                )
            else:
                ldf_sorted = ldf.sort_values(x_col)
                x_vals = ldf_sorted[x_col].tolist()
                y_vals = ldf_sorted[metric_col].tolist()
                ax.plot(
                    x_vals, y_vals,
                    color=label_colors[label_id],
                    **lstyle,
                )

        if gmeta["log"] and group_id != "E":
            ax.set_xscale("log")

        ax.set_xlabel(gmeta["x_label"], fontsize=config.FIGURE_LABEL_SIZE)
        ax.set_ylabel(metric_label,     fontsize=config.FIGURE_LABEL_SIZE)
        ax.set_title(f"Group {group_id}",  fontsize=config.FIGURE_TITLE_SIZE)
        ax.tick_params(labelsize=config.FIGURE_TICK_SIZE)

    # Shared legend
    handles = [
        plt.Line2D([0], [0],
                   color=label_colors[lid],
                   linestyle=lstyle["linestyle"],
                   marker=lstyle["marker"],
                   label=lstyle["label"])
        for lid, lstyle in label_styles.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=config.FIGURE_LEGEND_SIZE,
        frameon=True,
    )

    fig.suptitle(
        "Sensitivity Analysis — LightGBM (fixed params, Purged-Embargo CV)",
        fontsize=config.FIGURE_TITLE_SIZE,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.97])

    out_path = config.FIGURES_DIR / "sensitivity_panels.png"
    fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved sensitivity figure -> %s", out_path)
    print(f"Saved: {out_path}")


# ======================================================================
# MAIN ORCHESTRATOR
# ======================================================================

def run_sensitivity() -> None:
    """Main orchestrator for the sensitivity phase.

    Loads pipeline outputs, iterates over all sensitivity configurations,
    trains LightGBM under purged-embargo CV (with caching), and writes
    three CSV tables and one multi-panel figure.

    Raises
    ------
    FileNotFoundError
        If df_clean, cusum_events, or X_y_adaptive are missing.
    RuntimeError
        On any downstream computation failure (fail-loudly rule).
    """
    set_reproducibility(config.RANDOM_SEED)

    logger.info("=" * 60)
    logger.info("Phase: sensitivity | RUN_MODE=%s", config.RUN_MODE)
    logger.info("=" * 60)

    # ── 1. Build configuration grid ───────────────────────────────────────
    all_configs = _build_all_configs()
    logger.info("Sensitivity grid: %d configurations total.", len(all_configs))
    print(f"\nSensitivity: {len(all_configs)} configurations across groups A–F.")

    # ── 2. Load bar-level data ────────────────────────────────────────────
    logger.info("Loading df_clean …")
    df          = load_result("df_clean")
    close       = df["close"].copy()
    log_return  = df["log_return"].copy()
    n_bars: int = len(df)
    del df
    gc.collect()

    # ── 3. Compute EWM volatilities ───────────────────────────────────────
    logger.info("Computing TBM volatility (span=%d) …", config.TBM_VOLATILITY_SPAN)
    volatility = compute_ewm_volatility(log_return, span=config.TBM_VOLATILITY_SPAN)

    logger.info("Computing CUSUM threshold volatility (span=%d) …", config.CUSUM_LOOKBACK)
    cusum_vol = compute_ewm_volatility(log_return, span=config.CUSUM_LOOKBACK)

    # ── 4. Load primary CUSUM events and feature matrix ───────────────────
    logger.info("Loading cusum_events …")
    events_df  = load_result("cusum_events")
    events_raw = events_df.index
    del events_df
    gc.collect()

    logger.info("Loading X_y_adaptive as primary feature base …")
    xy         = load_result("X_y_adaptive")
    X_base_primary = xy[config.FEATURE_NAMES].copy()
    del xy
    gc.collect()

    # ── 5. Compute bar-level features if group A is in the grid ──────────
    group_a_exists = any(c["group"] == "A" for c in all_configs)
    df_features: Optional[pd.DataFrame] = None

    if group_a_exists:
        logger.info(
            "Group A detected — computing bar-level features "
            "(engineer_features on %d bars) …", n_bars,
        )
        df_full = load_result("df_clean")
        df_features = engineer_features(df_full)
        del df_full
        gc.collect()
        logger.info("Bar-level features computed: shape=%s", df_features.shape)

    # ── 6. Build configs CSV (parameter grid with hashes) ─────────────────
    cfg_rows = []
    for cfg in all_configs:
        h = _config_hash(cfg)
        cfg_rows.append({**cfg, "hash": h})
    configs_df = pd.DataFrame(cfg_rows)
    configs_path = config.TABLES_DIR / "sensitivity_configs.csv"
    configs_df.to_csv(configs_path, index=False, encoding="utf-8")
    logger.info("Saved -> %s", configs_path)
    print(f"Saved: {configs_path}")

    # ── 7. Run all configurations ─────────────────────────────────────────
    all_metrics_rows: list[dict] = []
    all_boot_rows: list[dict]    = []

    for i, cfg in enumerate(all_configs):
        logger.info(
            "── Config %d/%d: %s (group %s) ──",
            i + 1, len(all_configs), cfg["name"], cfg["group"],
        )
        print(
            f"  [{i+1}/{len(all_configs)}] {cfg['name']} (group {cfg['group']})",
            flush=True,
        )

        metrics_rows, boot_rows = _run_one_config(
            cfg=cfg,
            close=close,
            volatility=volatility,
            log_return=log_return,
            cusum_vol=cusum_vol,
            events_raw=events_raw,
            X_base_primary=X_base_primary,
            df_features=df_features,
            n_bars=n_bars,
        )

        all_metrics_rows.extend(metrics_rows)
        all_boot_rows.extend(boot_rows)
        gc.collect()

    # ── 8. Release bar-level features (no longer needed) ──────────────────
    if df_features is not None:
        del df_features
        gc.collect()

    # ── 9. Save sensitivity_metrics.csv ───────────────────────────────────
    metrics_df   = pd.DataFrame(all_metrics_rows)
    metrics_path = config.TABLES_DIR / "sensitivity_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8")
    logger.info("Saved -> %s", metrics_path)
    print(f"\nSaved: {metrics_path}")

    # ── 10. Save sensitivity_bootstrap.csv ────────────────────────────────
    boot_df   = pd.DataFrame(all_boot_rows)
    boot_path = config.TABLES_DIR / "sensitivity_bootstrap.csv"
    boot_df.to_csv(boot_path, index=False, encoding="utf-8")
    logger.info("Saved -> %s", boot_path)
    print(f"Saved: {boot_path}")

    # ── 11. Build figure ───────────────────────────────────────────────────
    logger.info("Building sensitivity_panels figure …")
    _make_sensitivity_figure(metrics_df)

    # ── 12. Summary ───────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("sensitivity phase complete.")
    logger.info("=" * 60)

    print("\n" + "=" * 72)
    print("SENSITIVITY SUMMARY (L1 metrics by group, model=lgbm)")
    print("=" * 72)
    summary_cols = [
        "group", "name", "label",
        "n_cusum_events", "pos_rate_L1",
        "roc_auc", "normalized_ap", "mcc",
    ]
    available = [c for c in summary_cols if c in metrics_df.columns]
    l1_df = metrics_df[metrics_df["label"] == "L1"]
    print(l1_df[available].to_string(index=False))
    print("=" * 72)


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    run_sensitivity()
