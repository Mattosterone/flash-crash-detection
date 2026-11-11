"""
interpretability.py — Module 10: SHAP + Integrated Gradients interpretability.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Implements two complementary explanation frameworks:
  - TreeSHAP (TreeExplainer) for LightGBM and XGBoost on test-fold events:
      beeswarm summary, top-5 dependence plots, mean |SHAP| per volatility regime.
  - Signed Integrated Gradients (captum) for GRU and Transformer:
      baseline = training-fold feature means, mean signed attribution per feature,
      heatmap over sequence × feature.
  - Spearman ρ between SHAP ranking and IG ranking across all 18 features.
  - feature_effects.csv: feature, mean|SHAP|, rank, direction (computed sign),
    regime breakdown.

Public API
----------
shap_analysis(model, X, n_samples, n_bootstrap) -> dict
    SHAP values + bootstrapped feature importance with 95% CI.

integrated_gradients_analysis(model, X_sequences, baseline, n_steps) -> dict
    IG attributions aggregated to per-feature (absolute + signed) and
    per-timestep importance.

compare_feature_rankings(ml_importance, dl_importance, top_k) -> pd.DataFrame
    Merge ML and DL importance rankings into Table 6.

compute_spearman_shap_ig(shap_importance, ig_importance) -> dict
    Spearman ρ between the SHAP and IG feature-importance rankings.

build_feature_effects_table(...) -> pd.DataFrame
    Builds feature_effects.csv with computed direction and regime breakdown.

run_interpretability_analysis(X, y, t1)
    Orchestrator: loads saved models, runs SHAP + IG for all relevant models,
    saves all figures, tables, and feature_effects.csv.  Called from Phase 8.
"""

import gc
import logging
import pickle
import warnings
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must precede pyplot import
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score as _average_precision_score
from sklearn.preprocessing import StandardScaler

import config
from src.models_dl import (
    CrashDetector,
    SequenceDataset,
    TransformerDetector,
    create_dl_models,
)
from src.utils import setup_logging

logger = setup_logging(__name__)

# Suppress SHAP and captum verbose warnings
warnings.filterwarnings("ignore", category=UserWarning, module="shap")
warnings.filterwarnings("ignore", category=UserWarning, module="captum")


# ======================================================================
# SHAP — TreeExplainer (tree-based ML models)
# ======================================================================

def shap_analysis(
    model: Any,
    X: pd.DataFrame,
    n_samples: int = 2000,
    n_bootstrap: int = 100,
) -> dict:
    """Compute SHAP values for a tree-based model with bootstrapped CIs.

    Uses ``shap.TreeExplainer`` which is exact (not approximate) for
    tree ensembles.  A random subsample of ``n_samples`` events is drawn
    without replacement (or all events if fewer available) to keep
    computation tractable.

    Bootstrap procedure:
        For each of ``n_bootstrap`` iterations resample the subsample with
        replacement, compute mean |SHAP| per feature, then report the mean
        and 2.5th/97.5th percentiles across bootstrap runs as the 95% CI.

    Parameters
    ----------
    model : sklearn-compatible fitted tree classifier
        LightGBM or XGBoost model from models_ml.py.
    X : pd.DataFrame
        Feature matrix (n_events × 18 features), unscaled or pre-scaled —
        must match the representation the model was trained on.
    n_samples : int
        Number of events to subsample before computing SHAP.
    n_bootstrap : int
        Number of bootstrap resamples for 95% CI computation.

    Returns
    -------
    dict with keys:
        ``shap_values``       : np.ndarray (n_samples, n_features) — raw SHAP
        ``feature_importance``: pd.DataFrame — columns: feature, mean_abs_shap,
                                ci_low, ci_high, rank
        ``X_sample``          : pd.DataFrame — the subsampled feature matrix
        ``explainer``         : shap.TreeExplainer (for downstream plot calls)
    """
    import shap

    feature_names = list(X.columns)
    n_events = len(X)

    if n_samples >= n_events:
        logger.info(
            "SHAP: n_samples=%d >= n_events=%d — using all events",
            n_samples, n_events,
        )
        X_sample = X.copy()
    else:
        rng = np.random.default_rng(config.RANDOM_SEED)
        idx = rng.choice(n_events, size=n_samples, replace=False)
        idx = np.sort(idx)   # preserve temporal order
        X_sample = X.iloc[idx].copy()

    logger.info(
        "SHAP: fitting TreeExplainer on %d events (%d features)",
        len(X_sample), len(feature_names),
    )

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Normalise output shape to (n_samples, n_features):
    #   - list of two arrays [neg, pos]  -> take index 1 (crash class)
    #   - 3D ndarray (n, f, 2)           -> take [:, :, 1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    logger.info("SHAP values computed: shape=%s", shap_values.shape)

    # ── Global feature importance: mean |SHAP| with bootstrap CI ──────────
    abs_shap = np.abs(shap_values)   # (n_samples, n_features)
    mean_abs = abs_shap.mean(axis=0)  # (n_features,)

    rng = np.random.default_rng(config.RANDOM_SEED + 1)
    boot_means = np.empty((n_bootstrap, len(feature_names)))
    for b in range(n_bootstrap):
        boot_idx = rng.integers(0, len(X_sample), size=len(X_sample))
        boot_means[b] = abs_shap[boot_idx].mean(axis=0)

    ci_low  = np.percentile(boot_means, 2.5,  axis=0)
    ci_high = np.percentile(boot_means, 97.5, axis=0)

    feature_importance = pd.DataFrame({
        "feature":       feature_names,
        "mean_abs_shap": mean_abs,
        "ci_low":        ci_low,
        "ci_high":       ci_high,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    feature_importance["rank"] = np.arange(1, len(feature_names) + 1)

    logger.info(
        "Top-5 SHAP features: %s",
        feature_importance["feature"].head(5).tolist(),
    )

    return {
        "shap_values":        shap_values,
        "feature_importance": feature_importance,
        "X_sample":           X_sample,
        "explainer":          explainer,
    }


# ======================================================================
# INTEGRATED GRADIENTS — captum (DL models: GRU, Transformer)
# ======================================================================

def integrated_gradients_analysis(
    model: "torch.nn.Module",
    X_sequences: np.ndarray,
    baseline: Optional[np.ndarray] = None,
    n_steps: int = config.IG_N_STEPS,
) -> dict:
    """Compute Integrated Gradients attributions for a DL model.

    Attributions are computed for each sequence in ``X_sequences`` using
    the Riemann approximation with ``n_steps`` interpolation points.  The
    baseline defaults to the per-sequence mean of ``X_sequences`` if
    ``baseline`` is None (a sensible neutral reference for scaled inputs).
    Pass a pre-built array of shape broadcastable to
    ``(n_sequences, lookback, n_features)`` to use training-fold feature means.

    Aggregation:
        - ``feature_importance``   : mean |attribution| averaged over sequences
                                     AND time → one score per feature.
        - ``mean_signed_ig``       : mean (signed) attribution averaged over
                                     sequences AND time → one value per feature
                                     (preserves direction).
        - ``temporal_importance``  : mean |attribution| averaged over sequences
                                     AND features → one score per timestep.

    Parameters
    ----------
    model : nn.Module
        Trained DL model (CrashDetector or TransformerDetector) in eval mode.
    X_sequences : np.ndarray
        Shape (n_sequences, lookback, n_features) — already scaled.
    baseline : np.ndarray, optional
        Reference input, broadcastable to (n_sequences, lookback, n_features).
        If None uses the per-dataset mean (mean of X_sequences across the
        sequence axis, broadcast to full shape).
    n_steps : int
        Number of Riemann approximation steps (default: config.IG_N_STEPS).

    Returns
    -------
    dict with keys:
        ``attributions``      : np.ndarray (n_sequences, lookback, n_features)
        ``feature_importance``: pd.DataFrame — columns: feature, mean_abs_ig, rank
        ``mean_signed_ig``    : pd.DataFrame — columns: feature, mean_signed_ig
        ``temporal_importance``: pd.DataFrame — columns: timestep, mean_abs_ig
    """
    from captum.attr import IntegratedGradients

    feature_names = config.FEATURE_NAMES
    n_seq, lookback, n_feat = X_sequences.shape

    logger.info(
        "IG: computing attributions for %d sequences (lookback=%d, n_feat=%d, steps=%d)",
        n_seq, lookback, n_feat, n_steps,
    )

    # Determine device from model parameters
    device = next(model.parameters()).device

    model.eval()

    # ── Baseline ──────────────────────────────────────────────────────────
    if baseline is None:
        # Per-dataset mean: average over the sequence and batch dimensions,
        # then tile to (n_seq, lookback, n_feat) — neutral reference.
        baseline_mean = X_sequences.mean(axis=(0, 1), keepdims=True)  # (1, 1, F)
        baseline_arr = np.broadcast_to(
            baseline_mean, (n_seq, lookback, n_feat)
        ).copy()
    else:
        baseline_arr = np.broadcast_to(baseline, (n_seq, lookback, n_feat)).copy()

    baseline_tensor = torch.tensor(baseline_arr, dtype=torch.float32).to(device)
    input_tensor    = torch.tensor(X_sequences,  dtype=torch.float32).to(device)

    # captum wrapper: model must output a scalar per sample
    # Both CrashDetector and TransformerDetector output (batch, 1) — squeeze to (batch,)
    def _model_wrapper(x: torch.Tensor) -> torch.Tensor:
        return model(x).squeeze(1)   # (batch,)

    ig = IntegratedGradients(_model_wrapper)

    # Process in mini-batches to avoid OOM on long sequence arrays
    batch_size = 64
    all_attrs = []

    for start in range(0, n_seq, batch_size):
        end = min(start + batch_size, n_seq)
        inp_b  = input_tensor[start:end].requires_grad_(True)
        base_b = baseline_tensor[start:end]

        attrs, _ = ig.attribute(
            inputs=inp_b,
            baselines=base_b,
            n_steps=n_steps,
            return_convergence_delta=True,
            internal_batch_size=batch_size,
        )
        all_attrs.append(attrs.detach().cpu().numpy())

        del inp_b, base_b, attrs
        gc.collect()

    attributions = np.concatenate(all_attrs, axis=0)   # (n_seq, lookback, n_feat)
    logger.info("IG attributions computed: shape=%s", attributions.shape)

    # ── Feature importance: mean |attribution| over sequences and time ─────
    abs_attr  = np.abs(attributions)                  # (n_seq, lookback, n_feat)
    feat_mean_abs    = abs_attr.mean(axis=(0, 1))     # (n_feat,)
    feat_mean_signed = attributions.mean(axis=(0, 1)) # (n_feat,) — keeps sign

    feature_importance = pd.DataFrame({
        "feature":     feature_names,
        "mean_abs_ig": feat_mean_abs,
    }).sort_values("mean_abs_ig", ascending=False).reset_index(drop=True)
    feature_importance["rank"] = np.arange(1, len(feature_names) + 1)

    mean_signed_ig_df = pd.DataFrame({
        "feature":        feature_names,
        "mean_signed_ig": feat_mean_signed,
    })

    # ── Temporal importance: mean |attribution| over sequences and features ─
    temporal_mean_abs = abs_attr.mean(axis=(0, 2))   # (lookback,)
    temporal_importance = pd.DataFrame({
        "timestep":    np.arange(-lookback + 1, 1),   # -L+1, ..., 0 (0 = most recent)
        "mean_abs_ig": temporal_mean_abs,
    })

    logger.info(
        "Top-5 IG features: %s",
        feature_importance["feature"].head(5).tolist(),
    )

    return {
        "attributions":        attributions,
        "feature_importance":  feature_importance,
        "mean_signed_ig":      mean_signed_ig_df,
        "temporal_importance": temporal_importance,
    }


# ======================================================================
# TABLE 6 — feature ranking comparison
# ======================================================================

def compare_feature_rankings(
    ml_importance: pd.DataFrame,
    dl_importance: pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Build Table 6: top-k feature rankings from ML (SHAP) and DL (IG).

    Parameters
    ----------
    ml_importance : pd.DataFrame
        Output of shap_analysis()["feature_importance"].
        Must have columns: ``feature``, ``mean_abs_shap``, ``rank``.
    dl_importance : pd.DataFrame
        Output of integrated_gradients_analysis()["feature_importance"].
        Must have columns: ``feature``, ``mean_abs_ig``, ``rank``.
    top_k : int
        Number of top features to include from each model family.

    Returns
    -------
    pd.DataFrame
        Columns: feature, ml_rank, ml_mean_abs_shap, dl_rank, dl_mean_abs_ig.
        Union of top-k features from both methods, sorted by ML rank.
    """
    ml_top = ml_importance.head(top_k)[["feature", "mean_abs_shap", "rank"]].copy()
    ml_top = ml_top.rename(columns={"rank": "ml_rank", "mean_abs_shap": "ml_mean_abs_shap"})

    dl_top = dl_importance.head(top_k)[["feature", "mean_abs_ig", "rank"]].copy()
    dl_top = dl_top.rename(columns={"rank": "dl_rank", "mean_abs_ig": "dl_mean_abs_ig"})

    # Outer merge: union of top-k from both
    merged = ml_top.merge(dl_top, on="feature", how="outer")

    # Fill ranks for features only in one set
    ml_all_ranks = ml_importance.set_index("feature")["rank"]
    dl_all_ranks = dl_importance.set_index("feature")["rank"]

    for i, row in merged.iterrows():
        feat = row["feature"]
        if pd.isna(row.get("ml_rank")):
            merged.at[i, "ml_rank"] = int(ml_all_ranks.get(feat, len(ml_importance) + 1))
            merged.at[i, "ml_mean_abs_shap"] = float(
                ml_importance.loc[ml_importance["feature"] == feat, "mean_abs_shap"].iloc[0]
                if feat in ml_importance["feature"].values else np.nan
            )
        if pd.isna(row.get("dl_rank")):
            merged.at[i, "dl_rank"] = int(dl_all_ranks.get(feat, len(dl_importance) + 1))
            merged.at[i, "dl_mean_abs_ig"] = float(
                dl_importance.loc[dl_importance["feature"] == feat, "mean_abs_ig"].iloc[0]
                if feat in dl_importance["feature"].values else np.nan
            )

    merged["ml_rank"] = merged["ml_rank"].astype(int)
    merged["dl_rank"] = merged["dl_rank"].astype(int)
    merged = merged.sort_values("ml_rank").reset_index(drop=True)

    # Round importance values for readability
    merged["ml_mean_abs_shap"] = merged["ml_mean_abs_shap"].round(6)
    merged["dl_mean_abs_ig"]   = merged["dl_mean_abs_ig"].round(6)

    logger.info("Table 6 built: %d features in union of top-%d", len(merged), top_k)
    return merged


# ======================================================================
# SPEARMAN SHAP vs IG
# ======================================================================

def compute_spearman_shap_ig(
    shap_importance: pd.DataFrame,
    ig_importance: pd.DataFrame,
) -> dict:
    """Compute Spearman rank correlation between SHAP and IG feature rankings.

    Correlates the SHAP importance rank vector with the IG importance rank
    vector across all 18 features, as a measure of agreement between
    tree-based and sequence-based explanations.

    Parameters
    ----------
    shap_importance : pd.DataFrame
        Columns must include ``feature`` and ``rank`` (from shap_analysis output).
    ig_importance : pd.DataFrame
        Columns must include ``feature`` and ``rank`` (from integrated_gradients_analysis).

    Returns
    -------
    dict
        ``rho``        : float — Spearman ρ
        ``p_value``    : float — two-tailed p-value
        ``n_features`` : int   — number of features matched
    """
    from scipy.stats import spearmanr

    merged = shap_importance[["feature", "rank"]].merge(
        ig_importance[["feature", "rank"]].rename(columns={"rank": "ig_rank"}),
        on="feature",
        how="inner",
    )

    if len(merged) < 3:
        raise RuntimeError(
            f"compute_spearman_shap_ig: only {len(merged)} features matched "
            "between SHAP and IG importance tables — cannot compute Spearman correlation."
        )

    rho, p = spearmanr(merged["rank"], merged["ig_rank"])
    logger.info(
        "Spearman SHAP vs IG: rho=%.4f, p=%.4f (n_features=%d)",
        rho, p, len(merged),
    )
    return {"rho": float(rho), "p_value": float(p), "n_features": int(len(merged))}


# ======================================================================
# FEATURE-EFFECTS TABLE
# ======================================================================

def build_feature_effects_table(
    shap_importance_lgbm: pd.DataFrame,
    shap_importance_xgb: pd.DataFrame,
    shap_values_lgbm: np.ndarray,
    X_sample_lgbm: pd.DataFrame,
    regime_breakdown: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Build feature_effects.csv.

    Columns:
        feature            — feature name
        mean_abs_shap_lgbm — mean |SHAP| from LightGBM test-fold events
        mean_abs_shap_xgb  — mean |SHAP| from XGBoost test-fold events
        mean_abs_shap      — average of the two ML models
        rank               — rank by mean_abs_shap (1 = most important)
        direction          — sign of Spearman(feature_value, shap_value);
                             +1 = higher value → higher crash probability,
                             −1 = higher value → lower crash probability,
                              0 = no monotone relationship detected
        shap_regime_high   — mean |SHAP| for events in high-vol regime
        shap_regime_normal — mean |SHAP| for events in normal-vol regime
        shap_regime_low    — mean |SHAP| for events in low-vol regime

    The ``direction`` column is computed from Spearman(feature_values, shap_values)
    on the LightGBM SHAP sample — it is NEVER hardcoded.

    Parameters
    ----------
    shap_importance_lgbm : pd.DataFrame
        From shap_analysis() for LightGBM.
    shap_importance_xgb : pd.DataFrame
        From shap_analysis() for XGBoost.
    shap_values_lgbm : np.ndarray
        Shape (n_sample, n_features) — raw SHAP values from LightGBM.
    X_sample_lgbm : pd.DataFrame
        Feature matrix aligned with shap_values_lgbm.
    regime_breakdown : pd.DataFrame or None
        From _compute_shap_regime_breakdown(); columns: feature,
        shap_regime_high, shap_regime_normal, shap_regime_low.
        If None, regime columns are filled with NaN.

    Returns
    -------
    pd.DataFrame  (18 rows, one per feature)
    """
    # ── 1. Merge per-model importances ─────────────────────────────────────
    left = shap_importance_lgbm[["feature", "mean_abs_shap"]].rename(
        columns={"mean_abs_shap": "mean_abs_shap_lgbm"}
    )
    right = shap_importance_xgb[["feature", "mean_abs_shap"]].rename(
        columns={"mean_abs_shap": "mean_abs_shap_xgb"}
    )
    merged = left.merge(right, on="feature", how="outer")

    # Averaged importance and rank
    merged["mean_abs_shap"] = merged[["mean_abs_shap_lgbm", "mean_abs_shap_xgb"]].mean(axis=1)
    merged = merged.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    merged["rank"] = np.arange(1, len(merged) + 1)

    # ── 2. Direction: sign of Spearman(feature_value, shap_value) ──────────
    direction_map = _compute_shap_direction(shap_values_lgbm, X_sample_lgbm)
    merged["direction"] = merged["feature"].map(direction_map)

    # ── 3. Regime breakdown ─────────────────────────────────────────────────
    if regime_breakdown is not None:
        reg_df = regime_breakdown.set_index("feature")
        for col in ["shap_regime_high", "shap_regime_normal", "shap_regime_low"]:
            if col in reg_df.columns:
                merged[col] = merged["feature"].map(reg_df[col])
            else:
                merged[col] = np.nan
    else:
        for col in ["shap_regime_high", "shap_regime_normal", "shap_regime_low"]:
            merged[col] = np.nan

    logger.info(
        "feature_effects.csv built: %d features; "
        "top-3 by mean|SHAP|: %s",
        len(merged),
        merged["feature"].head(3).tolist(),
    )
    return merged


# ======================================================================
# FIGURE: SHAP beeswarm summary
# ======================================================================

def plot_shap_summary(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
    model_name: str,
    save_path: Optional[Path] = None,
) -> None:
    """SHAP beeswarm summary plot.

    Parameters
    ----------
    shap_values : np.ndarray
        Shape (n_samples, n_features) — positive-class SHAP values.
    X_sample : pd.DataFrame
        Subsampled feature matrix aligned with shap_values.
    model_name : str
        Used in the figure title (e.g. "LightGBM").
    save_path : Path, optional
        Output path.  Defaults to
        config.FIGURES_DIR / f"shap_summary_{model_name_slug}.png".
    """
    import shap

    slug = model_name.lower().replace(" ", "_")
    if save_path is None:
        save_path = config.FIGURES_DIR / f"shap_summary_{slug}.png"

    _apply_figure_style()

    fig, ax = plt.subplots(figsize=(8, 7))
    shap.summary_plot(
        shap_values,
        X_sample,
        max_display=config.SHAP_MAX_DISPLAY,
        show=False,
        plot_type="dot",
    )
    plt.title(
        f"SHAP Feature Importance — {model_name}\n"
        f"(n={len(X_sample)} test-fold events, positive class = Flash Crash)",
        fontsize=config.FIGURE_TITLE_SIZE,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close("all")
    logger.info("SHAP beeswarm saved -> %s", save_path)


# ======================================================================
# FIGURE: SHAP dependence plots (top-5 features)
# ======================================================================

def plot_shap_dependence(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
    top_features: list[str],
    model_name: str,
    save_path: Optional[Path] = None,
) -> None:
    """Scatter dependence plots for the top-N features by mean |SHAP|.

    One subplot per feature showing feature value (x-axis) versus SHAP
    value (y-axis), coloured by SHAP magnitude.  Features are those with
    the largest mean |SHAP| as determined from the data, not hardcoded.

    Parameters
    ----------
    shap_values : np.ndarray
        Shape (n_samples, n_features).
    X_sample : pd.DataFrame
        Feature matrix aligned with shap_values.
    top_features : list[str]
        Feature names to plot (typically top-5 by mean |SHAP|).
    model_name : str
        Used in the suptitle.
    save_path : Path, optional
        Defaults to config.FIGURES_DIR / f"shap_dependence_{slug}.png".
    """
    slug = model_name.lower().replace(" ", "_")
    if save_path is None:
        save_path = config.FIGURES_DIR / f"shap_dependence_{slug}.png"

    n = len(top_features)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols

    _apply_figure_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

    feat_names = list(X_sample.columns)

    for idx, feat in enumerate(top_features):
        row_i = idx // ncols
        col_i = idx % ncols
        ax = axes[row_i][col_i]

        feat_col_idx = feat_names.index(feat)
        feat_vals  = X_sample[feat].values
        shap_vals  = shap_values[:, feat_col_idx]

        # Colour by SHAP magnitude
        sc = ax.scatter(
            feat_vals, shap_vals,
            c=shap_vals, cmap="RdBu_r",
            alpha=0.4, s=6, linewidths=0,
            vmin=-np.abs(shap_vals).max(),
            vmax=np.abs(shap_vals).max(),
        )
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel(feat, fontsize=config.FIGURE_LABEL_SIZE)
        ax.set_ylabel("SHAP value", fontsize=config.FIGURE_LABEL_SIZE)
        ax.set_title(feat, fontsize=config.FIGURE_TITLE_SIZE)
        plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)

    # Hide unused axes
    for idx in range(len(top_features), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(
        f"SHAP Dependence Plots — {model_name}\n"
        f"(top {n} features by mean |SHAP|, test-fold events)",
        fontsize=config.FIGURE_TITLE_SIZE + 1,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close("all")
    logger.info("SHAP dependence plots saved -> %s", save_path)


# ======================================================================
# FIGURE: IG attribution summary
# ======================================================================

def plot_ig_summary(
    ig_result: dict,
    model_name: str,
    save_path: Optional[Path] = None,
) -> None:
    """Integrated Gradients attribution summary (bar chart + temporal).

    Two-panel figure:
        Left  — horizontal bar chart of mean |IG| per feature (all 18).
        Right — temporal importance: mean |IG| vs lookback timestep.

    Parameters
    ----------
    ig_result : dict
        Output of integrated_gradients_analysis().
    model_name : str
        Used in the figure title.
    save_path : Path, optional
        Defaults to config.FIGURES_DIR / f"ig_summary_{slug}.png".
    """
    slug = model_name.lower().replace(" ", "_")
    if save_path is None:
        save_path = config.FIGURES_DIR / f"ig_summary_{slug}.png"

    feat_imp  = ig_result["feature_importance"]
    temp_imp  = ig_result["temporal_importance"]

    _apply_figure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    # ── Left: per-feature bar chart ─────────────────────────────────────
    feat_sorted = feat_imp.sort_values("mean_abs_ig", ascending=True)
    ax1.barh(
        feat_sorted["feature"],
        feat_sorted["mean_abs_ig"],
        color="#56B4E9",
        edgecolor="none",
    )
    ax1.set_xlabel("Mean |Attribution|")
    ax1.set_title(f"Feature Importance\n({model_name}, IG)")
    ax1.xaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
    ax1.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    # ── Right: temporal importance ───────────────────────────────────────
    ax2.plot(
        temp_imp["timestep"],
        temp_imp["mean_abs_ig"],
        color="#0072B2",
        linewidth=1.8,
        marker="o",
        markersize=4,
    )
    ax2.axvline(0, color="gray", linestyle="--", linewidth=0.8, label="Event time")
    ax2.set_xlabel("Timestep relative to event (CUSUM events)")
    ax2.set_ylabel("Mean |Attribution|")
    ax2.set_title(f"Temporal Attribution Pattern\n({model_name})")
    ax2.legend()
    ax2.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
    ax2.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    fig.suptitle(
        f"Integrated Gradients — {model_name}",
        fontsize=config.FIGURE_TITLE_SIZE + 1,
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close("all")
    logger.info("IG summary saved -> %s", save_path)


# ======================================================================
# FIGURE: IG heatmap (timestep × feature, mean signed attribution)
# ======================================================================

def plot_ig_heatmap(
    attributions: np.ndarray,
    feature_names: list[str],
    model_name: str,
    save_path: Optional[Path] = None,
) -> None:
    """Heatmap of mean signed IG attribution over sequence positions × features.

    Rows = timestep (most-distant at top, event at bottom),
    columns = feature.  Colour encodes mean signed attribution across all
    test-fold sequences: red = positive contribution to crash score,
    blue = negative.

    Parameters
    ----------
    attributions : np.ndarray
        Shape (n_sequences, lookback, n_features) — raw (signed) IG attributions.
    feature_names : list[str]
        Feature names (length must equal n_features).
    model_name : str
        Used in the title.
    save_path : Path, optional
        Defaults to config.FIGURES_DIR / f"ig_heatmap_{slug}.png".
    """
    slug = model_name.lower().replace(" ", "_")
    if save_path is None:
        save_path = config.FIGURES_DIR / f"ig_heatmap_{slug}.png"

    # Mean signed attribution: (lookback, n_features)
    mean_signed = attributions.mean(axis=0)
    n_lookback, n_feat = mean_signed.shape
    timesteps = np.arange(-n_lookback + 1, 1)  # -L+1 ... 0 (0 = most recent)

    _apply_figure_style()

    fig_w = max(10, n_feat * 0.6)
    fig_h = max(5,  n_lookback * 0.35)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    vmax = float(np.abs(mean_signed).max())
    if vmax == 0.0:
        vmax = 1e-8

    im = ax.imshow(
        mean_signed,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
        origin="upper",
    )

    ax.set_xticks(np.arange(n_feat))
    ax.set_xticklabels(feature_names, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(n_lookback))
    ax.set_yticklabels([str(t) for t in timesteps], fontsize=7)
    ax.set_xlabel("Feature", fontsize=config.FIGURE_LABEL_SIZE)
    ax.set_ylabel("Timestep (relative to event)", fontsize=config.FIGURE_LABEL_SIZE)
    ax.set_title(
        f"Mean Signed IG Attribution — {model_name}\n"
        f"(timestep × feature, test-fold sequences)",
        fontsize=config.FIGURE_TITLE_SIZE,
    )

    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Mean signed attribution")
    plt.tight_layout()
    plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close("all")
    logger.info("IG heatmap saved -> %s", save_path)


# ======================================================================
# FIGURE: Local SHAP explanation
# ======================================================================

def plot_local_explanation(
    shap_result: dict,
    event_idx: Optional[int] = None,
    model_name: str = "LightGBM",
    save_path: Optional[Path] = None,
) -> None:
    """Local SHAP waterfall plot for a single crash event.

    Selects the event where the sum of positive SHAP values is largest
    (most prototypical crash) unless ``event_idx`` is supplied.

    Parameters
    ----------
    shap_result : dict
        Output of shap_analysis().
    event_idx : int, optional
        Row index into X_sample.
    model_name : str
        Used in the figure title.
    save_path : Path, optional
        Defaults to config.FIGURES_DIR / f"local_explanation_{slug}.png".
    """
    import shap

    slug = model_name.lower().replace(" ", "_")
    if save_path is None:
        save_path = config.FIGURES_DIR / f"local_explanation_{slug}.png"

    shap_values = shap_result["shap_values"]
    X_sample    = shap_result["X_sample"]
    explainer   = shap_result["explainer"]

    if event_idx is None:
        pos_contrib = np.maximum(shap_values, 0).sum(axis=1)
        event_idx = int(np.argmax(pos_contrib))
        logger.info(
            "Local explanation: selected event_idx=%d "
            "(largest positive SHAP contribution sum)",
            event_idx,
        )

    _apply_figure_style()

    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        base_value = float(ev[1])
    else:
        base_value = float(ev)

    explanation = shap.Explanation(
        values=shap_values[event_idx],
        base_values=base_value,
        data=X_sample.iloc[event_idx].values,
        feature_names=list(X_sample.columns),
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.plots.waterfall(explanation, max_display=15, show=False)

    ts_label = ""
    if hasattr(X_sample.index, "strftime"):
        ts_label = f" — {X_sample.index[event_idx].strftime('%Y-%m-%d %H:%M')}"
    plt.title(
        f"Local SHAP Explanation — {model_name}{ts_label}\n"
        f"(Representative crash event, event index={event_idx})",
        fontsize=config.FIGURE_TITLE_SIZE,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close("all")
    logger.info("Local explanation saved -> %s", save_path)


# ======================================================================
# MODEL LOADING HELPERS
# ======================================================================

def _load_best_ml_model(model_name: str) -> Any:
    """Load the best ML model from the saved pickle.

    Parameters
    ----------
    model_name : str
        One of ``"lgbm"``, ``"xgboost"``, ``"rf"``.

    Returns
    -------
    Fitted sklearn-compatible classifier.

    Raises
    ------
    FileNotFoundError
        If the pickle file does not exist (Phase 5 not yet run).
    """
    pkl_path = config.PROCESSED_DATA_DIR / "models" / f"{model_name}_best.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Saved ML model not found: {pkl_path}\n"
            f"Run Phase 5 (models_ml.py) to generate it."
        )
    with open(pkl_path, "rb") as f:
        model = pickle.load(f)
    logger.info("Loaded best %s model ← %s", model_name, pkl_path)
    return model


def _load_best_dl_model(model_name: str) -> torch.nn.Module:
    """Reconstruct the best DL model from its saved state_dict.

    Supports all four architectures: rnn, lstm, gru, transformer.
    Uses ``create_dl_models()`` for canonical construction so that the
    architecture kwargs are always consistent with what was trained.

    Parameters
    ----------
    model_name : str
        One of ``"rnn"``, ``"lstm"``, ``"gru"``, ``"transformer"``.

    Returns
    -------
    torch.nn.Module
        Model in eval mode, on CPU.

    Raises
    ------
    FileNotFoundError
        If the pickle file does not exist (Phase 6 not yet run).
    ValueError
        If model_name is not a recognised DL architecture.
    """
    pkl_path = config.PROCESSED_DATA_DIR / "models" / f"{model_name}_best.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Saved DL model not found: {pkl_path}\n"
            f"Run Phase 6 (models_dl.py) to generate it."
        )
    with open(pkl_path, "rb") as f:
        state_dict = pickle.load(f)

    model_configs = create_dl_models(input_size=config.N_FEATURES)
    if model_name not in model_configs:
        raise ValueError(
            f"_load_best_dl_model: unknown DL model name {model_name!r}. "
            f"Valid names: {list(model_configs.keys())}"
        )

    cfg = model_configs[model_name]
    model = cfg["model_class"](**cfg["init_kwargs"])
    model.load_state_dict(state_dict)
    model.eval()
    logger.info("Loaded best %s model ← %s", model_name, pkl_path)
    return model


# ======================================================================
# SEQUENCE CONSTRUCTION FOR IG
# ======================================================================

def _build_sequences_for_ig(
    X_scaled: np.ndarray,
    n_samples: int,
    lookback: int,
    valid_endpoints: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample n_samples fixed-length sequences from a scaled feature array.

    Sequences are sampled from valid endpoints (index >= lookback - 1).
    Temporal order is respected; endpoints are sampled uniformly at random
    from all valid positions (or the supplied ``valid_endpoints`` subset).

    Parameters
    ----------
    X_scaled : np.ndarray
        Shape (n_events, n_features) — already StandardScaler-transformed.
    n_samples : int
        Number of sequences to extract.
    lookback : int
        Sequence length in bars.
    valid_endpoints : np.ndarray, optional
        Integer positions (into X_scaled) to restrict endpoint sampling to.
        Positions < lookback-1 are dropped.  If None, samples from all valid
        positions ``[lookback-1, n_events)``.

    Returns
    -------
    np.ndarray
        Shape (n_samples, lookback, n_features).
    """
    n_events = len(X_scaled)
    if valid_endpoints is None:
        candidates = np.arange(lookback - 1, n_events)
    else:
        candidates = valid_endpoints[valid_endpoints >= lookback - 1]
        if len(candidates) == 0:
            raise RuntimeError(
                f"_build_sequences_for_ig: no valid endpoints with lookback={lookback}. "
                f"Minimum index needed is {lookback - 1}; provided endpoints are all smaller."
            )

    if n_samples >= len(candidates):
        sampled = candidates
    else:
        rng = np.random.default_rng(config.RANDOM_SEED + 2)
        sampled = rng.choice(candidates, size=n_samples, replace=False)
        sampled = np.sort(sampled)

    seqs = np.stack(
        [X_scaled[e - lookback + 1 : e + 1] for e in sampled],
        axis=0,
    )   # (n_samples, lookback, n_features)
    logger.info(
        "Built %d sequences (lookback=%d, n_feat=%d) for IG",
        len(seqs), lookback, X_scaled.shape[1],
    )
    return seqs


# ======================================================================
# TEST-FOLD INDEX HELPERS
# ======================================================================

def _get_test_fold_indices(
    model_name: str,
    X_index: pd.DatetimeIndex,
) -> np.ndarray:
    """Return integer positions in X for the best fold's test events (DL model).

    Reads ``config.PREDICTIONS_DIR / "main_dl_{model_name}.parquet"`` to
    identify the fold with the highest PR-AUC, then maps those event
    timestamps to integer positions in ``X_index``.

    Falls back to all positions (with a warning) if the parquet is absent
    or malformed — IG still runs on real data, just without the test-fold
    restriction.

    Parameters
    ----------
    model_name : str
        DL model key, e.g. ``"gru"``.
    X_index : pd.DatetimeIndex
        Index of the full feature DataFrame.

    Returns
    -------
    np.ndarray
        Integer positions into X_index (dtype int64).
    """
    pred_path = config.PREDICTIONS_DIR / f"main_dl_{model_name}.parquet"
    if not pred_path.exists():
        logger.warning(
            "OOF parquet not found for DL %s (%s) — using all events for IG",
            model_name, pred_path,
        )
        return np.arange(len(X_index), dtype=np.int64)

    df_oof = pd.read_parquet(pred_path)
    if "fold" not in df_oof.columns or "y_true" not in df_oof.columns:
        logger.warning(
            "OOF parquet for %s is missing 'fold' or 'y_true' — using all events",
            model_name,
        )
        return np.arange(len(X_index), dtype=np.int64)

    fold_scores: dict[int, float] = {}
    for fold_id, grp in df_oof.groupby("fold"):
        if grp["y_true"].nunique() < 2:
            fold_scores[int(fold_id)] = 0.0
        else:
            fold_scores[int(fold_id)] = float(
                _average_precision_score(grp["y_true"], grp["y_prob"])
            )

    best_fold = max(fold_scores, key=fold_scores.__getitem__)
    logger.info(
        "Best fold for DL %s: fold %d (PR-AUC=%.4f)",
        model_name, best_fold, fold_scores[best_fold],
    )

    test_times = df_oof[df_oof["fold"] == best_fold].index
    positions = X_index.get_indexer(test_times)
    valid = positions[positions >= 0].astype(np.int64)

    if len(valid) == 0:
        logger.warning(
            "No test-fold events mapped to X_index for DL %s — using all events",
            model_name,
        )
        return np.arange(len(X_index), dtype=np.int64)

    logger.info(
        "Using %d test-fold events (fold %d) for IG analysis of %s",
        len(valid), best_fold, model_name,
    )
    return valid


def _get_test_fold_indices_ml(
    model_name: str,
    X_index: pd.DatetimeIndex,
) -> np.ndarray:
    """Return integer positions in X for the best fold's test events (ML model).

    Reads ``config.PREDICTIONS_DIR / "main_ml_{model_name}.parquet"`` to
    identify the fold with the highest PR-AUC, then maps those event
    timestamps to integer positions in ``X_index``.

    Falls back to all positions (with a warning) if the parquet is absent.

    Parameters
    ----------
    model_name : str
        ML model key, e.g. ``"lgbm"``.
    X_index : pd.DatetimeIndex
        Index of the full feature DataFrame.

    Returns
    -------
    np.ndarray
        Integer positions into X_index (dtype int64).
    """
    pred_path = config.PREDICTIONS_DIR / f"main_ml_{model_name}.parquet"
    if not pred_path.exists():
        logger.warning(
            "OOF parquet not found for ML %s (%s) — using all events for SHAP",
            model_name, pred_path,
        )
        return np.arange(len(X_index), dtype=np.int64)

    df_oof = pd.read_parquet(pred_path)
    if "fold" not in df_oof.columns or "y_prob" not in df_oof.columns:
        logger.warning(
            "OOF parquet for ML %s is missing 'fold' or 'y_prob' — using all events",
            model_name,
        )
        return np.arange(len(X_index), dtype=np.int64)

    fold_scores: dict[int, float] = {}
    for fold_id, grp in df_oof.groupby("fold"):
        if grp["y_true"].nunique() < 2:
            fold_scores[int(fold_id)] = 0.0
        else:
            fold_scores[int(fold_id)] = float(
                _average_precision_score(grp["y_true"], grp["y_prob"])
            )

    best_fold = max(fold_scores, key=fold_scores.__getitem__)
    logger.info(
        "Best fold for ML %s: fold %d (PR-AUC=%.4f)",
        model_name, best_fold, fold_scores[best_fold],
    )

    test_times = df_oof[df_oof["fold"] == best_fold].index
    positions = X_index.get_indexer(test_times)
    valid = positions[positions >= 0].astype(np.int64)

    if len(valid) == 0:
        logger.warning(
            "No test-fold events mapped to X_index for ML %s — using all events",
            model_name,
        )
        return np.arange(len(X_index), dtype=np.int64)

    logger.info(
        "Using %d test-fold events (fold %d) for SHAP analysis of %s",
        len(valid), best_fold, model_name,
    )
    return valid


# ======================================================================
# INTERNAL HELPERS
# ======================================================================

def _apply_figure_style() -> None:
    """Apply project-wide matplotlib style and rcParams."""
    plt.style.use(config.FIGURE_STYLE)
    plt.rcParams.update({
        "font.size":       config.FIGURE_FONT_SIZE,
        "axes.titlesize":  config.FIGURE_TITLE_SIZE,
        "axes.labelsize":  config.FIGURE_LABEL_SIZE,
        "xtick.labelsize": config.FIGURE_TICK_SIZE,
        "ytick.labelsize": config.FIGURE_TICK_SIZE,
        "legend.fontsize": config.FIGURE_LEGEND_SIZE,
    })


def _load_regime(X_index: pd.DatetimeIndex) -> Optional[pd.Series]:
    """Load volatility regime labels aligned to X_index from labels_adaptive.parquet.

    Parameters
    ----------
    X_index : pd.DatetimeIndex
        Index of the full feature DataFrame (adaptive events).

    Returns
    -------
    pd.Series or None
        Series with DatetimeIndex (subset of X_index) and string values
        ``"high"``, ``"normal"``, ``"low"``.  Returns None with a warning
        if the parquet is missing or the 'regime' column is absent.
    """
    labels_path = config.PROCESSED_DATA_DIR / "labels_adaptive.parquet"
    if not labels_path.exists():
        logger.warning(
            "labels_adaptive.parquet not found at %s — skipping regime breakdown",
            labels_path,
        )
        return None

    labels = pd.read_parquet(labels_path)
    if "regime" not in labels.columns:
        logger.warning(
            "labels_adaptive.parquet has no 'regime' column — skipping regime breakdown"
        )
        return None

    regime = labels["regime"].reindex(X_index).dropna()
    logger.info(
        "Regime loaded: %d events; counts: %s",
        len(regime),
        regime.value_counts().to_dict(),
    )
    return regime


def _compute_shap_direction(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
) -> pd.Series:
    """Compute sign of Spearman(feature_value, SHAP_value) for each feature.

    A positive sign means higher feature values are associated with larger
    (more crash-favourable) SHAP contributions; negative means the opposite.

    Parameters
    ----------
    shap_values : np.ndarray
        Shape (n_samples, n_features).
    X_sample : pd.DataFrame
        Feature matrix aligned with shap_values (same row order).

    Returns
    -------
    pd.Series
        Index = feature name; values in {-1, 0, 1}.
    """
    from scipy.stats import spearmanr

    feature_names = list(X_sample.columns)
    directions: dict[str, int] = {}

    for i, feat in enumerate(feature_names):
        feat_vals = X_sample.iloc[:, i].values.astype(float)
        shap_vals = shap_values[:, i].astype(float)
        if np.std(feat_vals) < 1e-12 or np.std(shap_vals) < 1e-12:
            directions[feat] = 0
        else:
            rho, _ = spearmanr(feat_vals, shap_vals)
            directions[feat] = int(np.sign(rho)) if not np.isnan(rho) else 0

    return pd.Series(directions, name="direction")


def _compute_shap_regime_breakdown(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
    regime: pd.Series,
) -> pd.DataFrame:
    """Compute mean |SHAP| per volatility regime per feature.

    Parameters
    ----------
    shap_values : np.ndarray
        Shape (n_samples, n_features) — raw SHAP values aligned with X_sample.
    X_sample : pd.DataFrame
        Feature matrix (DatetimeIndex must be a subset of regime.index).
    regime : pd.Series
        Volatility regime per event; values "high", "normal", "low".

    Returns
    -------
    pd.DataFrame
        Columns: feature, shap_regime_high, shap_regime_normal, shap_regime_low.
        NaN where a regime has no events in the sample.
    """
    feature_names = list(X_sample.columns)

    # Align regime to the X_sample index (which is a temporal subsample)
    regime_aligned = regime.reindex(X_sample.index)
    has_regime = regime_aligned.notna()

    abs_shap = np.abs(shap_values)  # (n_samples, n_features)

    rows = []
    for i, feat in enumerate(feature_names):
        feat_shap_abs = abs_shap[:, i]
        row: dict[str, Any] = {"feature": feat}
        for reg_label in ("high", "normal", "low"):
            mask = (regime_aligned == reg_label).values & has_regime.values
            if mask.sum() > 0:
                row[f"shap_regime_{reg_label}"] = float(feat_shap_abs[mask].mean())
            else:
                row[f"shap_regime_{reg_label}"] = float("nan")
        rows.append(row)

    return pd.DataFrame(rows)


def _average_shap_importances(
    imp_a: pd.DataFrame,
    imp_b: pd.DataFrame,
) -> pd.DataFrame:
    """Return a merged feature importance DataFrame averaged over two ML models.

    The result keeps columns ``feature``, ``mean_abs_shap``, ``rank``.

    Parameters
    ----------
    imp_a, imp_b : pd.DataFrame
        Each must have columns ``feature``, ``mean_abs_shap``.

    Returns
    -------
    pd.DataFrame  sorted descending by mean_abs_shap, with ``rank`` column.
    """
    merged = imp_a[["feature", "mean_abs_shap"]].merge(
        imp_b[["feature", "mean_abs_shap"]].rename(
            columns={"mean_abs_shap": "mean_abs_shap_b"}
        ),
        on="feature",
        how="outer",
    )
    merged["mean_abs_shap"] = merged[["mean_abs_shap", "mean_abs_shap_b"]].mean(axis=1)
    merged = merged.drop(columns=["mean_abs_shap_b"])
    merged = merged.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    merged["rank"] = np.arange(1, len(merged) + 1)
    return merged


def _average_ig_importances(
    imp_a: pd.DataFrame,
    imp_b: pd.DataFrame,
) -> pd.DataFrame:
    """Return a merged IG importance DataFrame averaged over two DL models.

    The result keeps columns ``feature``, ``mean_abs_ig``, ``rank``.
    """
    merged = imp_a[["feature", "mean_abs_ig"]].merge(
        imp_b[["feature", "mean_abs_ig"]].rename(
            columns={"mean_abs_ig": "mean_abs_ig_b"}
        ),
        on="feature",
        how="outer",
    )
    merged["mean_abs_ig"] = merged[["mean_abs_ig", "mean_abs_ig_b"]].mean(axis=1)
    merged = merged.drop(columns=["mean_abs_ig_b"])
    merged = merged.sort_values("mean_abs_ig", ascending=False).reset_index(drop=True)
    merged["rank"] = np.arange(1, len(merged) + 1)
    return merged


def _pick_best_model(model_names: list[str], table_stem: str) -> str:
    """Select the model with the highest mean PR-AUC from a saved table.

    Falls back to the first model name if the table is missing.

    Parameters
    ----------
    model_names : list[str]
        Candidate model names (e.g. ``["lgbm", "xgboost", "rf"]``).
    table_stem : str
        CSV file stem in config.TABLES_DIR (without ``.csv``).

    Returns
    -------
    str
        Model name key (lowercase, e.g. ``"lgbm"``).
    """
    table_path = config.TABLES_DIR / f"{table_stem}.csv"
    if not table_path.exists():
        logger.warning(
            "Table not found: %s — defaulting to %s",
            table_path, model_names[0],
        )
        return model_names[0]

    df = pd.read_csv(table_path, index_col=0)
    reverse_names = {v: k for k, v in config.MODEL_DISPLAY_NAMES.items()}

    best_name = model_names[0]
    best_pr_auc = -1.0
    pr_col = "pr_auc_mean"
    if pr_col not in df.columns:
        logger.warning(
            "Column '%s' not found in %s — defaulting to %s",
            pr_col, table_path, model_names[0],
        )
        return model_names[0]

    for display_name, pr_auc in df[pr_col].items():
        key = reverse_names.get(str(display_name), str(display_name).lower())
        if key in model_names and pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_name = key

    logger.info(
        "Best model from %s: %s (pr_auc_mean=%.4f)",
        table_path.name, best_name, best_pr_auc,
    )
    return best_name


# ======================================================================
# ORCHESTRATOR — run full Phase 8 interpretability pipeline
# ======================================================================

def run_interpretability_analysis(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
) -> None:
    """Full Phase 8 orchestrator: SHAP (LightGBM + XGBoost) + IG (GRU + Transformer).

    Steps
    -----
    1. Fail loudly if shap or captum are missing.
    2. Fit a global StandardScaler on the first 80% of events (by time).
    3. Load volatility regime labels for SHAP regime breakdown.
    4. For each of LightGBM and XGBoost:
         a. Get test-fold events from main_ml_<name>.parquet (best-PR-AUC fold).
         b. Run TreeSHAP on those events (up to config.IG_SAMPLE_SIZE).
         c. Save beeswarm summary + dependence plots for the data-driven top-5.
    5. Average the two ML SHAP importances; compute regime breakdown and direction.
    6. For each of GRU and Transformer:
         a. Get test-fold events from main_dl_<name>.parquet.
         b. Build sequences; baseline = training-fold feature means (broadcast).
         c. Run IG (n_steps=config.IG_N_STEPS); save summary + heatmap.
    7. Average the two DL IG importances.
    8. Spearman ρ between averaged SHAP and averaged IG rankings.
    9. Build and save feature_effects.csv.
    10. Build and save Table 6 (compare_feature_rankings, top-5 union).
    11. Save per-model importance CSVs.

    Parameters
    ----------
    X : pd.DataFrame
        Full feature matrix (all adaptive-labelled events, 18 features).
    y : pd.Series
        Binary labels aligned with X.
    t1 : pd.Series
        Label end-times (logged only, not used computationally here).
    """
    # ── 0. Package guard ──────────────────────────────────────────────────
    try:
        import captum  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "captum is required for Integrated Gradients. "
            "Install it with: pip install captum"
        ) from exc
    try:
        import shap as _shap  # noqa: F401
        del _shap
    except ImportError as exc:
        raise ImportError(
            "shap is required for TreeSHAP. "
            "Install it with: pip install shap"
        ) from exc

    logger.info(
        "Phase 8: interpretability | RUN_MODE=%s | events=%d | pos_rate=%.3f",
        config.RUN_MODE, len(X), float(y.mean()),
    )

    # ── 1. Global scaler (first 80% by time) ──────────────────────────────
    n_train = int(len(X) * 0.8)
    scaler = StandardScaler()
    X_arr = X.values.astype(np.float32)
    scaler.fit(X_arr[:n_train])
    X_scaled_arr = scaler.transform(X_arr).astype(np.float32)
    X_scaled_df  = pd.DataFrame(X_scaled_arr, index=X.index, columns=X.columns)

    # Training-fold feature means — used as IG baseline (shape n_features)
    train_feature_means: np.ndarray = X_scaled_arr[:n_train].mean(axis=0)

    shap_n = min(config.IG_SAMPLE_SIZE, len(X_scaled_df))

    # ── 2. Load volatility regime ─────────────────────────────────────────
    regime = _load_regime(X.index)

    # ── 3. SHAP for LightGBM and XGBoost ──────────────────────────────────
    ml_model_names = ["lgbm", "xgboost"]
    shap_results: dict[str, dict] = {}

    for ml_name in ml_model_names:
        logger.info("=== SHAP Analysis (%s) ===", ml_name)

        ml_model     = _load_best_ml_model(ml_name)
        test_indices = _get_test_fold_indices_ml(ml_name, X.index)
        X_test_sc    = X_scaled_df.iloc[test_indices]

        shap_result = shap_analysis(
            model=ml_model,
            X=X_test_sc,
            n_samples=shap_n,
            n_bootstrap=100,
        )
        shap_results[ml_name] = shap_result

        display = config.MODEL_DISPLAY_NAMES.get(ml_name, ml_name)

        # Beeswarm summary
        plot_shap_summary(
            shap_values=shap_result["shap_values"],
            X_sample=shap_result["X_sample"],
            model_name=display,
        )

        # Local explanation (most prototypical crash)
        plot_local_explanation(
            shap_result=shap_result,
            model_name=display,
        )

        # Dependence plots — top-5 features chosen from the data
        top5 = shap_result["feature_importance"]["feature"].head(5).tolist()
        logger.info(
            "Top-5 features for %s dependence plots: %s", display, top5
        )
        plot_shap_dependence(
            shap_values=shap_result["shap_values"],
            X_sample=shap_result["X_sample"],
            top_features=top5,
            model_name=display,
        )

        del ml_model
        gc.collect()

    # ── 4. Averaged SHAP importance (lgbm + xgboost) ──────────────────────
    shap_avg_importance = _average_shap_importances(
        shap_results["lgbm"]["feature_importance"],
        shap_results["xgboost"]["feature_importance"],
    )

    # Regime breakdown on lgbm SHAP sample
    if regime is not None:
        regime_breakdown = _compute_shap_regime_breakdown(
            shap_values=shap_results["lgbm"]["shap_values"],
            X_sample=shap_results["lgbm"]["X_sample"],
            regime=regime,
        )
    else:
        regime_breakdown = None

    # ── 5. IG for GRU and Transformer ─────────────────────────────────────
    dl_model_names = ["gru", "transformer"]
    ig_results: dict[str, dict] = {}

    # Baseline: broadcast training-fold means to (1, lookback, n_features)
    lookback = config.DL_LOOKBACK
    ig_baseline = np.tile(
        train_feature_means, (lookback, 1)
    )[np.newaxis, :, :]   # (1, lookback, n_features)

    for dl_name in dl_model_names:
        logger.info("=== IG Analysis (%s) ===", dl_name)

        dl_model     = _load_best_dl_model(dl_name)
        test_indices = _get_test_fold_indices(dl_name, X.index)
        ig_n         = min(shap_n, len(test_indices))

        if ig_n <= 0:
            raise RuntimeError(
                f"No test-fold events available for IG analysis of {dl_name}. "
                "Run the models_dl phase before interpretability."
            )

        X_seqs = _build_sequences_for_ig(
            X_scaled_arr, n_samples=ig_n, lookback=lookback,
            valid_endpoints=test_indices,
        )

        ig_result = integrated_gradients_analysis(
            model=dl_model,
            X_sequences=X_seqs,
            baseline=ig_baseline,   # training-fold feature means
            n_steps=config.IG_N_STEPS,
        )
        ig_results[dl_name] = ig_result

        display = config.MODEL_DISPLAY_NAMES.get(dl_name, dl_name)

        # IG summary (bar chart + temporal)
        plot_ig_summary(ig_result=ig_result, model_name=display)

        # IG heatmap (mean signed attribution over sequence × feature)
        plot_ig_heatmap(
            attributions=ig_result["attributions"],
            feature_names=config.FEATURE_NAMES,
            model_name=display,
        )

        del dl_model, X_seqs
        gc.collect()

    # ── 6. Averaged IG importance (gru + transformer) ─────────────────────
    ig_avg_importance = _average_ig_importances(
        ig_results["gru"]["feature_importance"],
        ig_results["transformer"]["feature_importance"],
    )

    # ── 7. Spearman SHAP vs IG ────────────────────────────────────────────
    logger.info("=== Spearman SHAP vs IG ===")
    spearman = compute_spearman_shap_ig(shap_avg_importance, ig_avg_importance)
    spearman_path = config.TABLES_DIR / "spearman_shap_ig.csv"
    pd.DataFrame([spearman]).to_csv(spearman_path, index=False, encoding="utf-8")
    logger.info(
        "Spearman SHAP vs IG: rho=%.4f, p=%.4f | saved -> %s",
        spearman["rho"], spearman["p_value"], spearman_path,
    )

    # ── 8. feature_effects.csv ────────────────────────────────────────────
    logger.info("=== Building feature_effects.csv ===")
    feature_effects = build_feature_effects_table(
        shap_importance_lgbm=shap_results["lgbm"]["feature_importance"],
        shap_importance_xgb=shap_results["xgboost"]["feature_importance"],
        shap_values_lgbm=shap_results["lgbm"]["shap_values"],
        X_sample_lgbm=shap_results["lgbm"]["X_sample"],
        regime_breakdown=regime_breakdown,
    )
    fe_path = config.TABLES_DIR / "feature_effects.csv"
    feature_effects.to_csv(fe_path, index=False, encoding="utf-8")
    logger.info("feature_effects.csv saved -> %s", fe_path)
    logger.info("\n%s", feature_effects.to_string())

    # ── 9. Table 6 — feature ranking comparison ───────────────────────────
    logger.info("=== Building Table 6 ===")
    table6 = compare_feature_rankings(
        ml_importance=shap_avg_importance,
        dl_importance=ig_avg_importance,
        top_k=5,
    )
    table6_path = config.TABLES_DIR / "table6_feature_rankings.csv"
    table6.to_csv(table6_path, index=False, encoding="utf-8")
    logger.info("Table 6 saved -> %s", table6_path)
    logger.info("\n%s", table6.to_string())

    # ── 10. Per-model importance CSVs ─────────────────────────────────────
    for ml_name in ml_model_names:
        path = config.TABLES_DIR / f"shap_feature_importance_{ml_name}.csv"
        shap_results[ml_name]["feature_importance"].to_csv(
            path, index=False, encoding="utf-8"
        )
        logger.info("SHAP importance (%s) saved -> %s", ml_name, path)

        # Also save mean signed IG is per-DL-model — save analogous signed SHAP
        # (Spearman sign is in feature_effects, but keep raw for reproducibility)
        signed_shap_df = pd.DataFrame({
            "feature":        list(shap_results[ml_name]["X_sample"].columns),
            "mean_signed_shap": shap_results[ml_name]["shap_values"].mean(axis=0),
        })
        signed_path = config.TABLES_DIR / f"shap_signed_{ml_name}.csv"
        signed_shap_df.to_csv(signed_path, index=False, encoding="utf-8")

    for dl_name in dl_model_names:
        path = config.TABLES_DIR / f"ig_feature_importance_{dl_name}.csv"
        ig_results[dl_name]["feature_importance"].to_csv(
            path, index=False, encoding="utf-8"
        )
        logger.info("IG importance (%s) saved -> %s", dl_name, path)

        signed_path = config.TABLES_DIR / f"ig_signed_{dl_name}.csv"
        ig_results[dl_name]["mean_signed_ig"].to_csv(
            signed_path, index=False, encoding="utf-8"
        )

    logger.info("=== Phase 8 interpretability analysis complete ===")


# ======================================================================
# ENTRY POINT — run from project root
# ======================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(config.PROJECT_ROOT))

    from src.utils import set_reproducibility, load_result

    set_reproducibility(config.RANDOM_SEED)
    logger.info(
        "Phase 8: Interpretability | RUN_MODE=%s",
        config.RUN_MODE,
    )

    # Load feature-label dataset (adaptive labels, same as Phase 5/6)
    data_path = config.PROCESSED_DATA_DIR / "X_y_adaptive.parquet"
    if not data_path.exists():
        logger.error(
            "Missing %s — run Phase 3 (features.py) first.", data_path
        )
        sys.exit(1)

    logger.info("Loading X_y_adaptive.parquet …")
    data = load_result("X_y_adaptive")
    feature_cols = config.FEATURE_NAMES
    X_full = data[feature_cols]
    y_full = data["bin"]
    t1_full = data["t1"]

    del data
    gc.collect()

    run_interpretability_analysis(X_full, y_full, t1_full)
