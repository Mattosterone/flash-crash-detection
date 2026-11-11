"""
make_tables.py — Build remaining tables and figures from computed pipeline outputs.

Reads (never computes models or labels):
  data/processed/<mode>/df_clean.parquet
  data/processed/<mode>/cusum_events.parquet
  data/processed/<mode>/X_y_adaptive.parquet
  data/processed/<mode>/X_y_standard.parquet
  outputs/<mode>/predictions/*.parquet      (OOF predictions from all models)
  outputs/<mode>/tables/shap_feature_importance.csv   (from interpretability phase)
  outputs/<mode>/tables/ig_feature_importance.csv     (from interpretability phase)
  outputs/<mode>/tables/table3_main_performance.csv   (from evaluation phase)
  outputs/<mode>/tables/table8_robustness.csv         (from robustness phase)

Produces:
  outputs/<mode>/tables/table1_dataset_summary.csv
  outputs/<mode>/tables/table2_class_distribution.csv
  outputs/<mode>/figures/figure2_pr_curves.pdf/.png
  outputs/<mode>/figures/figure3_model_ranking.pdf/.png
  notebooks/10_final.ipynb

Figures produced by other phases (verified in completeness check but not regenerated):
  figure4_class_distribution.pdf     (evaluation)
  figure5_metric_difference.pdf      (evaluation)
  figure6_leakage_inflation.pdf      (evaluation)
  figure7_shap_summary.pdf           (interpretability)
  figure8_ig_summary.pdf             (interpretability)
  figure9_local_explanation.pdf      (interpretability)
  figure10_sensitivity.pdf           (robustness)

No hardcoded numbers.  Every value in a table or figure comes from a
computation on real data in the current run.
"""

import gc
import json
import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from src.purged_cv import PurgedEmbargoKFold
from src.utils import setup_logging

warnings.filterwarnings("ignore")
logger = setup_logging(__name__)

FIGS = config.FIGURES_DIR
TABS = config.TABLES_DIR
PREDS = config.PREDICTIONS_DIR

# ──────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────────────────────────────────────

print("Loading data …")
df_clean   = pd.read_parquet(config.PROCESSED_DATA_DIR / "df_clean.parquet")
cusum      = pd.read_parquet(config.PROCESSED_DATA_DIR / "cusum_events.parquet")
xy_adp     = pd.read_parquet(config.PROCESSED_DATA_DIR / "X_y_adaptive.parquet")
xy_std     = pd.read_parquet(config.PROCESSED_DATA_DIR / "X_y_standard.parquet")

X = xy_adp[config.FEATURE_NAMES].astype(np.float32)
y = xy_adp["bin"].astype(int)
t1 = xy_adp["t1"]
if t1.dt.tz is None:
    t1 = t1.dt.tz_localize("UTC")
weights = xy_adp["weight"].astype(np.float32)

# ──────────────────────────────────────────────────────────────────────────────
# TABLE 1 — DATASET SUMMARY
# ──────────────────────────────────────────────────────────────────────────────

print("Generating Table 1 …")

n_bars        = len(df_clean)
date_start    = df_clean.index.min().strftime("%Y-%m-%d")
date_end      = df_clean.index.max().strftime("%Y-%m-%d")
n_cusum       = len(cusum)
event_rate    = n_cusum / n_bars * 100

n_labeled_adp = len(xy_adp)
n_labeled_std = len(xy_std)

t1_adp = xy_adp["t1"]
if hasattr(t1_adp, "dt") and t1_adp.dt.tz is None:
    t1_adp = t1_adp.dt.tz_localize("UTC")
horizons_adp = (t1_adp - xy_adp.index).dt.total_seconds() / 60
mean_horizon  = horizons_adp.mean()
max_horizon   = horizons_adp.max()

total_span    = df_clean.index[-1] - df_clean.index[0]
embargo_td    = total_span * config.CV_PCT_EMBARGO

table1 = pd.DataFrame([
    {"Item": "Data source",               "Value": "EURUSD 1-minute OHLCV"},
    {"Item": "Date range",                "Value": f"{date_start} – {date_end}"},
    {"Item": "Total bars (cleaned)",      "Value": f"{n_bars:,}"},
    {"Item": f"CUSUM events (m={config.CUSUM_THRESHOLD_MULTIPLIER})",
                                          "Value": f"{n_cusum:,}"},
    {"Item": "Event rate",                "Value": f"{event_rate:.2f}%"},
    {"Item": "Labeled events (adaptive)", "Value": f"{n_labeled_adp:,}"},
    {"Item": "Labeled events (standard)", "Value": f"{n_labeled_std:,}"},
    {"Item": "Label horizon: mean (min)", "Value": f"{mean_horizon:.1f}"},
    {"Item": "Label horizon: max (min)",  "Value": f"{max_horizon:.0f}"},
    {"Item": "CV folds (purged-embargo)", "Value": str(config.CV_N_SPLITS)},
    {"Item": "Embargo fraction",          "Value": f"{config.CV_PCT_EMBARGO*100:.1f}%"},
    {"Item": "Embargo duration (approx)", "Value": str(embargo_td).split(".")[0]},
    {"Item": "RUN_MODE",                  "Value": config.RUN_MODE},
])
table1.to_csv(TABS / "table1_dataset_summary.csv", index=False, encoding="utf-8")
print("  -> table1_dataset_summary.csv")

# ──────────────────────────────────────────────────────────────────────────────
# TABLE 2 — CLASS DISTRIBUTION PER CV FOLD
# ──────────────────────────────────────────────────────────────────────────────

print("Generating Table 2 …")

cv = PurgedEmbargoKFold(n_splits=config.CV_N_SPLITS,
                        t1=t1,
                        embargo_pct=config.CV_PCT_EMBARGO)
rows = []
for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
    y_tr = y.iloc[train_idx]
    y_te = y.iloc[test_idx]
    rows.append({
        "fold":             fold_idx + 1,
        "train_total":      len(y_tr),
        "train_crash":      int((y_tr == 1).sum()),
        "train_no_crash":   int((y_tr == 0).sum()),
        "train_crash_pct":  round((y_tr == 1).mean() * 100, 2),
        "test_total":       len(y_te),
        "test_crash":       int((y_te == 1).sum()),
        "test_no_crash":    int((y_te == 0).sum()),
        "test_crash_pct":   round((y_te == 1).mean() * 100, 2),
    })

table2 = pd.DataFrame(rows)
table2.to_csv(TABS / "table2_class_distribution.csv", index=False, encoding="utf-8")
print("  -> table2_class_distribution.csv")
print(table2.to_string(index=False))

# ──────────────────────────────────────────────────────────────────────────────
# TABLE 6 — FEATURE RANKING COMPARISON (from interpretability outputs)
# ──────────────────────────────────────────────────────────────────────────────

print("\nTable 6 (feature rankings from interpretability phase) …")

# interpretability.py already computes and saves table6_feature_rankings.csv.
# Here we just verify it exists and display it; no recomputation.
_t6_path = TABS / "table6_feature_rankings.csv"
if not _t6_path.exists():
    raise FileNotFoundError(
        f"Table 6 not found: {_t6_path}\n"
        "Run the interpretability phase before make_tables."
    )
table6 = pd.read_csv(_t6_path)
print("  -> table6_feature_rankings.csv (already produced by interpretability phase)")
print(table6.to_string(index=False))
gc.collect()

# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — PR CURVES (from OOF predictions)
# ──────────────────────────────────────────────────────────────────────────────

print("\nGenerating Figure 2 (PR curves from OOF predictions) …")

_pred_files = {
    "LightGBM":      PREDS / "main_ml_lgbm.parquet",
    "XGBoost":       PREDS / "main_ml_xgboost.parquet",
    "Random Forest": PREDS / "main_ml_rf.parquet",
    "RNN":           PREDS / "main_dl_rnn.parquet",
    "LSTM":          PREDS / "main_dl_lstm.parquet",
    "GRU":           PREDS / "main_dl_gru.parquet",
}

COLORS = {
    "LightGBM":      config.MODEL_COLORS["lgbm"],
    "XGBoost":       config.MODEL_COLORS["xgboost"],
    "Random Forest": config.MODEL_COLORS["rf"],
    "RNN":           config.MODEL_COLORS["rnn"],
    "LSTM":          config.MODEL_COLORS["lstm"],
    "GRU":           config.MODEL_COLORS["gru"],
}

try:
    plt.style.use(config.FIGURE_STYLE)
except Exception:
    plt.style.use("seaborn-v0_8-whitegrid")

fig, ax = plt.subplots(figsize=(7, 5.5))
no_skill = y.mean()

_found_any = False
for name, pred_path in _pred_files.items():
    if not pred_path.exists():
        logger.warning("OOF predictions not found, skipping %s: %s", name, pred_path)
        continue
    df_oof = pd.read_parquet(pred_path)
    if "y_true" not in df_oof.columns or "y_prob" not in df_oof.columns:
        raise ValueError(
            f"OOF parquet {pred_path} is missing 'y_true' or 'y_prob' columns"
        )
    prec, rec, _ = precision_recall_curve(df_oof["y_true"], df_oof["y_prob"])
    auc_val = average_precision_score(df_oof["y_true"], df_oof["y_prob"])
    linestyle = "--" if name in ("RNN", "LSTM", "GRU") else "-"
    ax.plot(rec, prec, lw=1.8, linestyle=linestyle,
            label=f"{name} (AP={auc_val:.3f})", color=COLORS[name])
    print(f"  {name}: AP={auc_val:.3f}")
    _found_any = True

if not _found_any:
    raise FileNotFoundError(
        f"No OOF prediction parquets found in {PREDS}.\n"
        "Run models_ml and models_dl phases before make_tables."
    )

ax.axhline(y=no_skill, color="grey", linestyle=":", lw=1.2,
           label=f"No skill (AP={no_skill:.3f})")
ax.set_xlabel("Recall", fontsize=config.FIGURE_LABEL_SIZE)
ax.set_ylabel("Precision", fontsize=config.FIGURE_LABEL_SIZE)
ax.set_title("Figure 2: Precision–Recall Curves (Purged-Embargo CV, all folds)",
             fontsize=config.FIGURE_TITLE_SIZE)
ax.tick_params(labelsize=config.FIGURE_TICK_SIZE)
ax.legend(fontsize=config.FIGURE_LEGEND_SIZE, loc="upper right")
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
fig.tight_layout()
fig.savefig(FIGS / "figure2_pr_curves.pdf", dpi=config.FIGURE_DPI)
fig.savefig(FIGS / "figure2_pr_curves.png", dpi=150)
plt.close(fig)
print("  -> figure2_pr_curves.pdf")

gc.collect()

# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — MODEL RANKING (GROUPED BAR CHART)
# ──────────────────────────────────────────────────────────────────────────────

print("\nGenerating Figure 3 (model ranking) …")

_t3_path = TABS / "table3_main_performance.csv"
if not _t3_path.exists():
    raise FileNotFoundError(
        f"Table 3 not found: {_t3_path}\n"
        "Run the evaluation phase before make_tables."
    )

t3 = pd.read_csv(_t3_path)
metrics_show = ["roc_auc_mean", "pr_auc_mean", "f1_mean", "recall_mean",
                "precision_mean", "mcc_mean"]
metric_labels = ["ROC-AUC", "PR-AUC", "F1", "Recall", "Precision", "MCC"]

models = t3["model"].tolist()
n_models = len(models)

color_lookup = {
    "LightGBM":      config.MODEL_COLORS["lgbm"],
    "XGBoost":       config.MODEL_COLORS["xgboost"],
    "Random Forest": config.MODEL_COLORS["rf"],
    "RNN":           config.MODEL_COLORS["rnn"],
    "LSTM":          config.MODEL_COLORS["lstm"],
    "GRU":           config.MODEL_COLORS["gru"],
}
model_colors = [color_lookup.get(m, "#888888") for m in models]

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
axes = axes.ravel()

for ax_i, (met, label) in enumerate(zip(metrics_show, metric_labels)):
    ax = axes[ax_i]
    vals = t3[met].values
    std_col = met.replace("_mean", "_std")
    errs = t3[std_col].values if std_col in t3.columns else np.zeros(n_models)

    bars = ax.bar(range(n_models), vals, yerr=errs, capsize=4,
                  color=model_colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(n_models))
    ax.set_xticklabels(models, rotation=30, ha="right",
                       fontsize=config.FIGURE_TICK_SIZE)
    ax.set_ylabel(label, fontsize=config.FIGURE_LABEL_SIZE)
    ax.tick_params(labelsize=config.FIGURE_TICK_SIZE)

    best_i = int(np.argmax(vals))
    bars[best_i].set_edgecolor("black")
    bars[best_i].set_linewidth(2.0)

    for v, bar in zip(vals, bars):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(errs) * 0.05,
                f"{v:.3f}", ha="center", va="bottom",
                fontsize=7, color="black")

legend_patches = [mpatches.Patch(color=c, label=m)
                  for m, c in color_lookup.items()]
fig.legend(handles=legend_patches, loc="lower center",
           ncol=n_models, fontsize=config.FIGURE_LEGEND_SIZE,
           bbox_to_anchor=(0.5, -0.02), frameon=True)
fig.suptitle(
    f"Figure 3: Model Performance Comparison "
    f"(mean ± std, {config.CV_N_SPLITS}-fold Purged-Embargo CV)",
    fontsize=config.FIGURE_TITLE_SIZE, y=1.01,
)
fig.tight_layout()
fig.savefig(FIGS / "figure3_model_ranking.pdf", dpi=config.FIGURE_DPI,
            bbox_inches="tight")
fig.savefig(FIGS / "figure3_model_ranking.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("  -> figure3_model_ranking.pdf")

# ──────────────────────────────────────────────────────────────────────────────
# COMPLETENESS CHECK
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("COMPLETENESS CHECK")
print("=" * 70)

expected_tables = {
    "table1_dataset_summary.csv":     "Table 1: Dataset summary",
    "table2_class_distribution.csv":  "Table 2: Class distribution per fold",
    "table3_main_performance.csv":    "Table 3: Main model performance",
    "table4_labeling_comparison.csv": "Table 4: Standard vs adaptive labeling",
    "table5_leakage_comparison.csv":  "Table 5: Purged vs standard CV (leakage)",
    "table6_feature_rankings.csv":    "Table 6: Feature rankings (SHAP vs IG)",
    "table7_computational.csv":       "Table 7: Computational feasibility",
    "table8_robustness.csv":          "Table 8: Robustness checks",
    "label_comparison.csv":           "Label comparison metrics (L0–L5)",
    "label_bootstrap.csv":            "Label bootstrap CIs (L1−L0/L5/L3)",
    "significance_tests.csv":         "Significance tests (DeLong + bootstrap)",
    "sensitivity_metrics.csv":        "Sensitivity analysis metrics",
    "walk_forward_metrics.csv":       "Walk-forward block metrics",
    "deployment.csv":                 "Deployment: size / latency / memory",
    "operating_points.csv":           "Operating points (R3.6, R3.7)",
    "feature_effects.csv":            "Feature effects (SHAP direction + regime)",
}

expected_figures = {
    "figure2_pr_curves.png":          "Figure 2: PR curves (all models)",
    "figure3_model_ranking.png":      "Figure 3: Model ranking bar chart",
    "figure4_class_distribution.png": "Figure 4: Class distribution",
    "figure5_metric_difference.png":  "Figure 5: Metric differences",
    "figure6_leakage_inflation.png":  "Figure 6: Leakage inflation",
    "figure10_sensitivity.png":       "Figure 10: Sensitivity analysis",
    "sensitivity_panels.png":         "Sensitivity panels (6-group sweep)",
    "walk_forward_panels.png":        "Walk-forward block metrics",
    "shap_summary_lightgbm.png":      "SHAP summary — LightGBM",
    "shap_summary_xgboost.png":       "SHAP summary — XGBoost",
    "ig_summary_gru.png":             "IG summary — GRU",
    "ig_summary_transformer.png":     "IG summary — Transformer",
    "ig_heatmap_gru.png":             "IG heatmap — GRU",
    "ig_heatmap_transformer.png":     "IG heatmap — Transformer",
}

all_ok = True

print("\nTables:")
for fname, desc in expected_tables.items():
    path = TABS / fname
    if path.exists():
        df_chk = pd.read_csv(path)
        nan_cnt = df_chk.isnull().sum().sum()
        status = f"✓  ({len(df_chk)} rows, {nan_cnt} NaN)"
    else:
        status = "✗  MISSING"
        all_ok = False
    print(f"  {status:<30} {desc}")

print("\nFigures:")
for fname, desc in expected_figures.items():
    path = FIGS / fname
    if path.exists():
        size_kb = path.stat().st_size // 1024
        status = f"✓  ({size_kb} KB)"
    else:
        status = "✗  MISSING"
        all_ok = False
    print(f"  {status:<30} {desc}")

print()
if all_ok:
    print("ALL artifacts present. ✓")
else:
    print("Some artifacts are missing. ✗")

# ──────────────────────────────────────────────────────────────────────────────
# ABSTRACT STATISTICS (copy into paper)
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("ABSTRACT STATISTICS (copy into paper)")
print("=" * 70)

t3 = pd.read_csv(TABS / "table3_main_performance.csv")
best_row = t3.loc[t3["pr_auc_mean"].idxmax()]

# Top features from feature_effects.csv (produced by interpretability phase)
_fe_path = TABS / "feature_effects.csv"
if not _fe_path.exists():
    raise FileNotFoundError(
        f"feature_effects.csv not found: {_fe_path}\n"
        "Run the interpretability phase before make_tables."
    )
_fe_df = pd.read_csv(_fe_path)
# feature_effects.csv has column "rank"; sort by it and take first 5
if "rank" in _fe_df.columns:
    _fe_df = _fe_df.sort_values("rank")
top5_features = _fe_df["feature"].head(5).tolist()

# Robustness stats from table8
_t8_path = TABS / "table8_robustness.csv"
if not _t8_path.exists():
    raise FileNotFoundError(
        f"Table 8 not found: {_t8_path}\n"
        "Run the robustness phase before make_tables."
    )
t8 = pd.read_csv(_t8_path)

baseline_row = t8[t8["setting"].str.lower() == "baseline"]
if baseline_row.empty:
    raise ValueError("Table 8 has no 'baseline' setting row.")
# table8 stores direct metric values (not fold-aggregated); column is "pr_auc" not "pr_auc_mean"
_t8_pr_col = "pr_auc_mean" if "pr_auc_mean" in t8.columns else "pr_auc"
_t8_mcc_col = "mcc_mean"   if "mcc_mean"   in t8.columns else "mcc"

baseline_pr = float(baseline_row.iloc[0][_t8_pr_col])

# Best non-baseline setting
non_baseline = t8[t8["setting"].str.lower() != "baseline"]
if non_baseline.empty:
    raise ValueError("Table 8 has only the baseline row — no comparison settings found.")
best_rob_row = non_baseline.loc[non_baseline[_t8_pr_col].idxmax()]

# Embargo stability: compare alt embargo settings vs baseline
_embargo_names = [s for s in t8["setting"] if "embargo" in s.lower() and s.lower() != "baseline"]
embargo_rows = t8[t8["setting"].isin(_embargo_names)]
if embargo_rows.empty:
    embargo_stability_str = "(embargo variants not in table8)"
else:
    max_delta = (embargo_rows[_t8_pr_col] - baseline_pr).abs().max()
    embargo_stability_str = f"PR-AUC change <= {max_delta:.3f}"

print(f"""
Dataset:
  Instrument     : EUR/USD, 1-minute OHLCV bars
  Period         : {date_start} – {date_end} (~{round((pd.Timestamp(date_end) - pd.Timestamp(date_start)).days / 365.25, 1)} years)
  Clean bars     : {n_bars:,}
  CUSUM events   : {n_cusum:,}  (event rate {event_rate:.1f}%, m={config.CUSUM_THRESHOLD_MULTIPLIER})
  Labeled events : {n_labeled_adp:,} (adaptive barriers)
  Crash rate     : {100 * (y == 1).mean():.1f}%  [{config.RUN_MODE} mode]

Best model      : {best_row['model']}
  PR-AUC        : {best_row['pr_auc_mean']:.3f} +/- {best_row['pr_auc_std']:.3f}
  ROC-AUC       : {best_row['roc_auc_mean']:.3f} +/- {best_row['roc_auc_std']:.3f}
  F1            : {best_row['f1_mean']:.3f} +/- {best_row['f1_std']:.3f}
  Recall        : {best_row['recall_mean']:.3f} +/- {best_row['recall_std']:.3f}
  Precision     : {best_row['precision_mean']:.3f} +/- {best_row['precision_std']:.3f}
  MCC           : {best_row['mcc_mean']:.3f} +/- {best_row['mcc_std']:.3f}
  Brier Score   : {best_row['brier_score_mean']:.3f} +/- {best_row['brier_score_std']:.3f}

CV setup:
  Method        : Purged-Embargo K-Fold, k={config.CV_N_SPLITS}
  Embargo       : {config.CV_PCT_EMBARGO*100:.1f}% of time span ~ {str(embargo_td).split(".")[0]}
  Threshold     : Optimized per fold on OOF probabilities (no global threshold)

Robustness:
  Best setting  : {best_rob_row['setting']} -> PR-AUC={best_rob_row[_t8_pr_col]:.3f}, MCC={best_rob_row[_t8_mcc_col]:.3f}
  Embargo stab. : {embargo_stability_str}
  Top-5 features: {', '.join(top5_features)}
""")

# ──────────────────────────────────────────────────────────────────────────────
# CREATE FINAL NOTEBOOK (notebooks/10_final.ipynb)
# ──────────────────────────────────────────────────────────────────────────────

print("\nGenerating notebooks/10_final.ipynb …")

notebooks_dir = config.PROJECT_ROOT / "notebooks"
notebooks_dir.mkdir(exist_ok=True)


def code_cell(source: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


def md_cell(source: list[str]) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source,
    }


table_desc = {
    "table1_dataset_summary.csv":     "Table 1: Dataset Summary",
    "table2_class_distribution.csv":  "Table 2: Class Distribution per CV Fold",
    "table3_main_performance.csv":    "Table 3: Main Model Performance (6 models x 7 metrics)",
    "table4_labeling_comparison.csv": "Table 4: Standard vs Adaptive Labeling",
    "table5_leakage_comparison.csv":  "Table 5: Purged-Embargo vs Standard CV (Leakage Inflation)",
    "table6_feature_rankings.csv":    "Table 6: Feature Rankings (SHAP vs IG, top-5 union)",
    "table7_computational.csv":       "Table 7: Computational Feasibility",
    "table8_robustness.csv":          "Table 8: Robustness Checks",
}

fig_desc = {
    "figure2_pr_curves.png":             "Figure 2: Precision-Recall Curves (all models, OOF)",
    "figure3_model_ranking.png":         f"Figure 3: Model Ranking (mean +/- std, {config.CV_N_SPLITS}-fold Purged-Embargo CV)",
    "figure4_class_distribution.pdf":    "Figure 4: Class Distribution — Standard vs Adaptive",
    "figure5_metric_difference.pdf":     "Figure 5: Metric Difference (Adaptive - Standard)",
    "figure6_leakage_inflation.pdf":     "Figure 6: Leakage Inflation (Purged vs Standard KFold)",
    "figure7_shap_summary.pdf":          "Figure 7: SHAP Feature Importance (best tree-based model)",
    "figure8_ig_summary.pdf":            "Figure 8: Integrated Gradients — Feature & Temporal Attribution",
    "figure9_local_explanation.pdf":     "Figure 9: Local SHAP Explanation (representative crash event)",
    "figure10_sensitivity.pdf":          "Figure 10: Sensitivity Analysis Across Robustness Settings",
}

cells = [
    md_cell(["# 10 — Final Summary Notebook\n",
             "Master's Thesis: *Adaptive Event Labeling for Downside Stress Detection*\n\n",
             "Loads every result table and figure, prints formatted outputs, and produces\n",
             "the abstract statistics block for the paper."]),

    code_cell([
        "import sys, warnings\n",
        "sys.path.insert(0, '..')\n",
        "warnings.filterwarnings('ignore')\n",
        "import pandas as pd\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "from IPython.display import display, Image\n",
        "import config\n",
        "\n",
        "pd.set_option('display.max_columns', None)\n",
        "pd.set_option('display.float_format', '{:.4f}'.format)\n",
        "print('Project root:', config.PROJECT_ROOT)\n",
        "print('Run mode:    ', config.RUN_MODE)\n",
    ]),

    md_cell(["## Tables"]),
]

for fname, desc in table_desc.items():
    cells.append(md_cell([f"### {desc}"]))
    cells.append(code_cell([
        f"df = pd.read_csv(config.TABLES_DIR / '{fname}')\n",
        f"print('Shape:', df.shape, '  NaN:', df.isnull().sum().sum())\n",
        "display(df)\n",
    ]))

cells.append(md_cell(["## Figures"]))

for fname, desc in fig_desc.items():
    cells.append(md_cell([f"### {desc}"]))
    ext = fname.split(".")[-1]
    if ext == "png":
        cells.append(code_cell([
            f"img_path = config.FIGURES_DIR / '{fname}'\n",
            f"if img_path.exists():\n",
            f"    display(Image(str(img_path), width=800))\n",
            f"else:\n",
            f"    print('Not found:', img_path)\n",
        ]))
    else:
        cells.append(code_cell([
            f"img_path = config.FIGURES_DIR / '{fname}'\n",
            f"if img_path.exists():\n",
            f"    print('Exists:', img_path, f'({{img_path.stat().st_size // 1024}} KB)')\n",
            f"else:\n",
            f"    print('Not found:', img_path)\n",
        ]))

cells.append(md_cell(["## Abstract Statistics"]))
cells.append(code_cell([
    "t3 = pd.read_csv(config.TABLES_DIR / 'table3_main_performance.csv')\n",
    "t1 = pd.read_csv(config.TABLES_DIR / 'table1_dataset_summary.csv')\n",
    "t8 = pd.read_csv(config.TABLES_DIR / 'table8_robustness.csv')\n",
    "fe_df = pd.read_csv(config.TABLES_DIR / 'feature_effects.csv')\n",
    "\n",
    "best = t3.loc[t3['pr_auc_mean'].idxmax()]\n",
    "pr_col = 'pr_auc_mean' if 'pr_auc_mean' in t8.columns else 'pr_auc'\n",
    "best_rob = t8.loc[t8[pr_col].idxmax()]\n",
    "\n",
    "print('=' * 60)\n",
    "print('ABSTRACT STATISTICS')\n",
    "print('=' * 60)\n",
    "print(t1.set_index('Item')['Value'].to_string())\n",
    "print()\n",
    "print(f'Best model      : {best[\"model\"]}')\n",
    "print(f'  PR-AUC        : {best[\"pr_auc_mean\"]:.3f} +/- {best[\"pr_auc_std\"]:.3f}')\n",
    "print(f'  ROC-AUC       : {best[\"roc_auc_mean\"]:.3f} +/- {best[\"roc_auc_std\"]:.3f}')\n",
    "print(f'  Recall        : {best[\"recall_mean\"]:.3f} +/- {best[\"recall_std\"]:.3f}')\n",
    "print(f'  MCC           : {best[\"mcc_mean\"]:.3f} +/- {best[\"mcc_std\"]:.3f}')\n",
    "print()\n",
    "print(f'Robustness best : {best_rob[\"setting\"]} -> PR-AUC={best_rob[pr_col]:.3f}')\n",
    "top5 = fe_df.sort_values('rank')['feature'].head(5).tolist() if 'rank' in fe_df.columns else fe_df['feature'].head(5).tolist()\n",
    "print(f'Top-5 features  : {top5}')\n",
    "print('=' * 60)\n",
]))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "cells": cells,
}

nb_path = notebooks_dir / "10_final.ipynb"
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"  -> {nb_path}")

# ──────────────────────────────────────────────────────────────────────────────
# OPERATING POINTS TABLE (display only — file produced by operating_points phase)
# ──────────────────────────────────────────────────────────────────────────────

_op_path = TABS / "operating_points.csv"
if _op_path.exists():
    print("\nOperating Points (alerts/day thresholds):")
    op_df = pd.read_csv(_op_path)
    print(op_df.to_string(index=False))
else:
    print("\noperating_points.csv not found — run the operating_points phase.")

# ──────────────────────────────────────────────────────────────────────────────
# RESULTS_INDEX.md
# ──────────────────────────────────────────────────────────────────────────────

print("\nWriting RESULTS_INDEX.md …")

_all_artifacts: list[tuple[str, str, str]] = []

# Tables produced by each phase (file, description, phase)
_table_sources: list[tuple[str, str]] = [
    ("table1_dataset_summary.csv",     "make_tables (final phase)"),
    ("table2_class_distribution.csv",  "make_tables (final phase)"),
    ("table3_ml_part.csv",             "models_ml"),
    ("table3_dl_part.csv",             "models_dl"),
    ("table3_main_performance.csv",    "evaluation"),
    ("table4_labeling_comparison.csv", "evaluation"),
    ("table5_leakage_comparison.csv",  "evaluation"),
    ("table6_feature_rankings.csv",    "interpretability"),
    ("table7_computational.csv",       "robustness"),
    ("table8_robustness.csv",          "robustness"),
    ("label_comparison.csv",           "label_comparison"),
    ("label_bootstrap.csv",            "label_comparison"),
    ("ystar_rates.csv",                "label_comparison"),
    ("significance_tests.csv",         "significance"),
    ("sensitivity_metrics.csv",        "sensitivity"),
    ("sensitivity_configs.csv",        "sensitivity"),
    ("sensitivity_bootstrap.csv",      "sensitivity"),
    ("walk_forward_metrics.csv",       "walk_forward"),
    ("walk_forward_psi.csv",           "walk_forward"),
    ("deployment.csv",                 "deployment"),
    ("operating_points.csv",           "operating_points"),
    ("feature_effects.csv",            "interpretability"),
    ("spearman_shap_ig.csv",           "interpretability"),
    ("shap_feature_importance_lgbm.csv",    "interpretability"),
    ("shap_feature_importance_xgboost.csv", "interpretability"),
    ("ig_feature_importance_gru.csv",       "interpretability"),
    ("ig_feature_importance_transformer.csv", "interpretability"),
]

_fig_sources: list[tuple[str, str]] = [
    ("figure2_pr_curves.pdf",          "make_tables (final phase)"),
    ("figure2_pr_curves.png",          "make_tables (final phase)"),
    ("figure3_model_ranking.pdf",      "make_tables (final phase)"),
    ("figure3_model_ranking.png",      "make_tables (final phase)"),
    ("figure4_class_distribution.png", "evaluation"),
    ("figure5_metric_difference.png",  "evaluation"),
    ("figure6_leakage_inflation.png",  "evaluation"),
    ("figure10_sensitivity.pdf",       "robustness"),
    ("figure10_sensitivity.png",       "robustness"),
    ("sensitivity_panels.png",         "sensitivity"),
    ("walk_forward_panels.png",        "walk_forward"),
    ("shap_summary_lightgbm.png",      "interpretability"),
    ("shap_summary_xgboost.png",       "interpretability"),
    ("ig_summary_gru.png",             "interpretability"),
    ("ig_summary_transformer.png",     "interpretability"),
    ("ig_heatmap_gru.png",             "interpretability"),
    ("ig_heatmap_transformer.png",     "interpretability"),
]

# Build the markdown index
_now = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
_index_lines: list[str] = [
    f"# RESULTS_INDEX.md\n",
    f"\n",
    f"Generated by `make_tables.py` (final phase) on {_now}\n",
    f"Mode: `{config.RUN_MODE}` | Market: `{config.MARKET}`\n",
    f"All paths are relative to `outputs/{config.RUN_MODE}/{config.MARKET}/`\n",
    f"\n",
    f"## Tables\n",
    f"\n",
    f"| File | Phase that produces it | Exists |\n",
    f"|---|---|---|\n",
]

for fname, phase in _table_sources:
    path = TABS / fname
    exists_str = "yes" if path.exists() else "**MISSING**"
    _index_lines.append(f"| `tables/{fname}` | {phase} | {exists_str} |\n")

_index_lines += [
    f"\n",
    f"## Figures\n",
    f"\n",
    f"| File | Phase that produces it | Exists |\n",
    f"|---|---|---|\n",
]

for fname, phase in _fig_sources:
    path = FIGS / fname
    exists_str = "yes" if path.exists() else "**MISSING**"
    _index_lines.append(f"| `figures/{fname}` | {phase} | {exists_str} |\n")

_index_lines += [
    f"\n",
    f"## Prediction Parquets\n",
    f"\n",
    f"| File | Description |\n",
    f"|---|---|\n",
]

for _pq in sorted(config.PREDICTIONS_DIR.glob("*.parquet")):
    _index_lines.append(f"| `predictions/{_pq.name}` | OOF predictions |\n")

_index_path = config.OUTPUTS_DIR / "RESULTS_INDEX.md"
with open(_index_path, "w", encoding="utf-8") as _f:
    _f.writelines(_index_lines)
print(f"  -> {_index_path}")

print("\nDone.")
