"""
config.py — Single source of truth for ALL project parameters.

RUN_MODE is set by the env var FCD_MODE (values: "test" | "full").
run_all.py sets this env var before launching subprocesses; never set it
inside any src/ module.

  python run_all.py --test   ->  FCD_MODE=test  -> data/processed/test/,  outputs/test/
  python run_all.py          ->  FCD_MODE=full  -> data/processed/full/,  outputs/full/
"""

import os
from pathlib import Path

# ======================================================================
# RUNTIME MODE — read from environment, set by run_all.py only
# ======================================================================
RUN_MODE: str = os.environ.get("FCD_MODE", "full")  # "test" | "full"
if RUN_MODE not in ("test", "full"):
    raise ValueError(
        f"Invalid FCD_MODE={RUN_MODE!r}. Must be 'test' or 'full'."
    )

IS_TEST: bool = RUN_MODE == "test"

# ======================================================================
# MARKET — read from environment, set by run_all.py only
# ======================================================================
MARKET: str = os.environ.get("FCD_MARKET", "EURUSD")  # "EURUSD" | "ETHUSD"
if MARKET not in ("EURUSD", "ETHUSD"):
    raise ValueError(
        f"Invalid FCD_MARKET={MARKET!r}. Must be 'EURUSD' or 'ETHUSD'."
    )

# Fraction of rows to use in test mode (last TEST_DATA_FRACTION of raw CSV,
# contiguous and time-ordered).
TEST_DATA_FRACTION: float = 0.20

USE_FLOAT32: bool = True  # always convert float64 -> float32 to halve memory

# ======================================================================
# PARALLELISM
# ======================================================================
# Models use N_JOBS directly.
# RandomizedSearchCV and all CV wrappers always use n_jobs=1 to prevent
# nested parallelism (which crashed the 8 GB Mac).
N_JOBS: int = 2 if IS_TEST else -1

# ======================================================================
# TEST-MODE BUDGETS (all reduced to stay within seconds on M1 Air 8 GB)
# ======================================================================
TEST_BUDGET: dict = {
    "tuning_n_iter": 3,
    "dl_max_epochs": 3,
    "shap_ig_samples": 1_000,
    "bootstrap_n": 200,
    "cv_n_splits": 2,       # 2-fold so test runs fast
}

# ======================================================================
# PATHS
# ======================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

# Mode-specific intermediate data
PROCESSED_DATA_DIR = DATA_DIR / "processed" / RUN_MODE / MARKET

# Mode-specific outputs (tables, figures, predictions, logs all live here)
OUTPUTS_DIR = PROJECT_ROOT / "outputs" / RUN_MODE / MARKET
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
LOGS_DIR = OUTPUTS_DIR / "logs"

# Read-only reference paths (never write here)
RAW_DATA_FILE = RAW_DATA_DIR / f"{MARKET}_1.csv"
SUBMITTED_DATA_DIR = DATA_DIR / "processed_submitted_v1"

# Create writable output directories at import time
for _dir in [PROCESSED_DATA_DIR, TABLES_DIR, FIGURES_DIR, PREDICTIONS_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ======================================================================
# REPRODUCIBILITY
# ======================================================================
RANDOM_SEED: int = 42

# ======================================================================
# DATA PREPARATION
# ======================================================================
RAW_COLUMNS: list[str] = ["datetime", "open", "high", "low", "close", "volume"]
DATETIME_COL: str = "datetime"
FREQ: str = "1min"  # 1-minute bars

# ======================================================================
# CUSUM FILTER
# ======================================================================
CUSUM_THRESHOLD_MULTIPLIER: float = 3.0   # threshold = multiplier * rolling_std
CUSUM_LOOKBACK: int = 50                  # bars for rolling volatility estimate
CUSUM_MIN_RETURN: float = 0.0             # minimum |return| to trigger event

# ======================================================================
# TRIPLE BARRIER METHOD — STANDARD
# ======================================================================
TBM_PROFIT_TAKING: float = 5.0           # PT multiplier × daily volatility
TBM_STOP_LOSS: float = 5.0               # SL multiplier × daily volatility
TBM_HORIZON_BARS: int = 60               # max holding period in bars (= 60 min)
TBM_VOLATILITY_SPAN: int = 50            # EWM span for daily vol estimate
CRASH_LABEL: int = 1
NO_CRASH_LABEL: int = 0

# ======================================================================
# TRIPLE BARRIER METHOD — ADAPTIVE
# ======================================================================
# λ multipliers for each volatility regime.  Applied to both barriers by
# default (ADAPTIVE_SCALE="both"); set to "lower_only" to scale only the
# stop-loss barrier (ablation experiment).
#
# Primary rule (as described in the paper text — revision-2 default):
#   low-vol  → narrow barriers (λ=0.75)
#   normal   → unchanged  (λ=1.00)
#   high-vol → wide barriers (λ=1.25)
#
# As-submitted variant (λ 0.4 / 1.0 / 0.2 with window=100) is a named
# experiment in the sensitivity analysis — do NOT set it here as default.
ADAPTIVE_LAMBDA: dict[str, float] = {"low": 0.75, "normal": 1.00, "high": 1.25}
ADAPTIVE_Q: tuple[float, float] = (0.25, 0.75)   # (q_low, q_high) percentile cuts
ADAPTIVE_RANK_WINDOW: int = 1_440                 # rolling window (bars) for vol rank
ADAPTIVE_SCALE: str = "both"                      # "both" | "lower_only"

# ======================================================================
# FEATURE ENGINEERING
# ======================================================================
VOLATILITY_EWM_SPAN: int = 50
GK_VOL_WINDOW: int = 20
HIGH_LOW_WINDOW: int = 20
BB_WINDOW: int = 20
BB_STD_MULTIPLIER: float = 2.0
ROLL_SKEW_WINDOW: int = 60
ROLL_KURT_WINDOW: int = 60
AMIHUD_EPSILON: float = 1e-9
CS_SPREAD_WINDOW: int = 20
VOLUME_MA_WINDOW: int = 20
RSI_PERIOD: int = 14
EFFICIENCY_RATIO_WINDOW: int = 20
EMA_WINDOW: int = 20
VWAP_WINDOW: int = 20
MINUTES_IN_DAY: int = 1440

FEATURE_NAMES: list[str] = [
    # Group 1 — Volatility & Range
    "volatility",
    "garman_klass_vol",
    "high_low_range",
    "bb_width",
    "roll_skew",
    "roll_kurt",
    # Group 2 — Microstructure Proxies
    "amihud",
    "cs_spread",
    "volume_change_ratio",
    "interact_vol_amihud",
    # Group 3 — Momentum & Return
    "log_return",
    "return_lag_1",
    "rsi_14",
    "efficiency_ratio",
    # Group 4 — Trend & Seasonality
    "ema_deviation",
    "vwap_deviation",
    "time_sin",
    "time_cos",
]
N_FEATURES: int = len(FEATURE_NAMES)  # must equal 18

# ======================================================================
# SAMPLE WEIGHTS
# ======================================================================
SAMPLE_WEIGHT_DECAY: float = 0.0
SAMPLE_WEIGHT_MIN: float = 0.0

# ======================================================================
# PURGED-EMBARGO CROSS-VALIDATION
# ======================================================================
CV_N_SPLITS: int = TEST_BUDGET["cv_n_splits"] if IS_TEST else 5
CV_PCT_EMBARGO: float = 0.01  # embargo as fraction of total time span (time-based)

# ======================================================================
# ML MODEL PARAMETERS — LightGBM
# ======================================================================
LGBM_PARAMS: dict = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "n_jobs": N_JOBS,
    "verbose": -1,
}

# ======================================================================
# ML MODEL PARAMETERS — XGBoost
# ======================================================================
XGBOOST_PARAMS: dict = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    # scale_pos_weight computed dynamically per fold (n_neg / n_pos)
    "eval_metric": "aucpr",
    "use_label_encoder": False,
    "random_state": RANDOM_SEED,
    # macOS M1: n_jobs=1 in test mode prevents the OpenMP deadlock that occurs
    # when XGBoost is trained after LightGBM in the same process (both libs
    # share OMP but initialize conflicting thread pools).  "approx" alone is
    # insufficient on this machine; forcing single-thread eliminates OMP use.
    # Full mode keeps N_JOBS for performance.
    "n_jobs": 1 if IS_TEST else N_JOBS,
    "verbosity": 0,
    "tree_method": "approx",
}

# ======================================================================
# ML MODEL PARAMETERS — Random Forest
# ======================================================================
RF_PARAMS: dict = {
    "n_estimators": 500,
    "max_depth": 10,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
    "random_state": RANDOM_SEED,
    "n_jobs": N_JOBS,
}

# ======================================================================
# DL MODEL PARAMETERS — RNN / LSTM / GRU (PyTorch)
# ======================================================================
DL_LOOKBACK: int = 20                    # sequence length (CUSUM events)
DL_HIDDEN_SIZE: int = 64
DL_NUM_LAYERS: int = 2
DL_DROPOUT: float = 0.3
DL_BATCH_SIZE: int = 64
DL_LEARNING_RATE: float = 1e-3
DL_WEIGHT_DECAY: float = 1e-4
DL_MAX_EPOCHS: int = TEST_BUDGET["dl_max_epochs"] if IS_TEST else 100
DL_PATIENCE: int = 10
DL_MIN_DELTA: float = 1e-4
DL_GRAD_CLIP: float = 1.0
# "cpu" in test mode (MPS shares RAM on 8 GB Mac);
# "auto" in full mode -> models_dl.detect_device() selects CUDA > MPS > CPU.
DL_DEVICE: str = "cpu" if IS_TEST else "auto"

# ======================================================================
# EVALUATION
# ======================================================================
EVAL_METRICS: list[str] = [
    "roc_auc",
    "pr_auc",
    "f1",
    "precision",
    "recall",
    "brier_score",
    "mcc",
]
THRESHOLD_OPT_METRIC: str = "f1"
THRESHOLD_SEARCH_GRID: int = 100
# Inner CV folds used to generate OOF probabilities for threshold selection
# (trees only; DL uses the validation split instead).
THRESHOLD_OOF_CV_SPLITS: int = 3

# ======================================================================
# HYPERPARAMETER TUNING (RandomizedSearchCV)
# ======================================================================
TUNING_N_ITER: int = TEST_BUDGET["tuning_n_iter"] if IS_TEST else 20
TUNING_SCORING: str = "average_precision"

ML_TUNING_SPACE: dict = {
    "lgbm": {
        "n_estimators": [200, 300, 500],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [4, 6, 8],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [10, 20, 50],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
    },
    "xgboost": {
        "n_estimators": [200, 300, 500],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [4, 6, 8],
        "min_child_weight": [1, 3, 5],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
    },
    "rf": {
        "n_estimators": [200, 300, 500],
        "max_depth": [6, 10, 15, None],
        "min_samples_leaf": [1, 5, 10],
        "max_features": ["sqrt", "log2", 0.5],
    },
    "logreg": {
        "C": [0.01, 0.1, 1, 10],
    },
}

# ======================================================================
# LEAKAGE EXPERIMENT SETTINGS
# ======================================================================
LEAKAGE_EXPERIMENT_SETTINGS: dict = {
    "baseline": {
        "pt": 5.0, "sl": 5.0, "horizon": 60,
        "description": "Wide symmetric barriers (paper baseline)"
    },
    "moderate": {
        "pt": 3.0, "sl": 3.0, "horizon": 60,
        "description": "Moderate symmetric barriers"
    },
    "narrow": {
        "pt": 1.0, "sl": 1.0, "horizon": 60,
        "description": "Narrow symmetric (short horizon)"
    },
    "original": {
        "pt": 1.5, "sl": 1.0, "horizon": 60,
        "description": "Original asymmetric (old paper setting)"
    },
    "max_overlap": {
        "pt": 5.0, "sl": 5.0, "horizon": 240,
        "description": "Wide barriers + 4-hour horizon (max overlap)"
    },
}

# ======================================================================
# ROBUSTNESS CHECKS (Table 8)
# ======================================================================
ROBUSTNESS_SETTINGS: dict = {
    "baseline":           {"horizon": 60,  "pt": 5.0, "sl": 5.0, "embargo": 0.01, "features": "all"},
    "alt_horizon_30":     {"horizon": 30,  "pt": 5.0, "sl": 5.0, "embargo": 0.01, "features": "all"},
    "alt_horizon_120":    {"horizon": 120, "pt": 5.0, "sl": 5.0, "embargo": 0.01, "features": "all"},
    "alt_barrier_narrow": {"horizon": 60,  "pt": 3.0, "sl": 3.0, "embargo": 0.01, "features": "all"},
    "alt_barrier_wide":   {"horizon": 60,  "pt": 7.0, "sl": 7.0, "embargo": 0.01, "features": "all"},
    "reduced_features":   {"horizon": 60,  "pt": 5.0, "sl": 5.0, "embargo": 0.01, "features": "top5"},
    "alt_embargo_half":   {"horizon": 60,  "pt": 5.0, "sl": 5.0, "embargo": 0.005,"features": "all"},
    "alt_embargo_double": {"horizon": 60,  "pt": 5.0, "sl": 5.0, "embargo": 0.02, "features": "all"},
}

ROBUSTNESS_HORIZONS: list[int] = [30, 60, 90]
ROBUSTNESS_PT_MULTIPLIERS: list[float] = [1.0, 1.5, 2.0]
ROBUSTNESS_SL_MULTIPLIERS: list[float] = [0.75, 1.0, 1.5]
ROBUSTNESS_EMBARGO_PCTS: list[float] = [0.005, 0.01, 0.02]
ROBUSTNESS_FEATURE_SUBSETS: list[str] = ["all", "no_micro", "vol_only", "momentum_only"]

# ======================================================================
# SHAP / INTERPRETABILITY
# ======================================================================
SHAP_BACKGROUND_SAMPLES: int = TEST_BUDGET["shap_ig_samples"] if IS_TEST else 500
SHAP_MAX_DISPLAY: int = 18
IG_N_STEPS: int = 50
IG_BASELINE: str = "zero"
IG_SAMPLE_SIZE: int = TEST_BUDGET["shap_ig_samples"] if IS_TEST else 500

# ======================================================================
# PLOTTING
# ======================================================================
FIGURE_DPI: int = 300
FIGURE_FORMAT: str = "png"
FIGURE_STYLE: str = "seaborn-v0_8-whitegrid"
FIGURE_PALETTE: str = "colorblind"
FIGURE_FONT_SIZE: int = 11
FIGURE_TITLE_SIZE: int = 13
FIGURE_LABEL_SIZE: int = 11
FIGURE_TICK_SIZE: int = 9
FIGURE_LEGEND_SIZE: int = 9

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "lgbm": "LightGBM",
    "xgboost": "XGBoost",
    "rf": "Random Forest",
    "rnn": "RNN",
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
    "logreg": "Logistic Regression",
}

# ======================================================================
# STATISTICAL SIGNIFICANCE TESTING
# ======================================================================
# Number of bootstrap resamples for block-bootstrap AUC comparison.
BOOTSTRAP_N: int = TEST_BUDGET["bootstrap_n"] if IS_TEST else 1_000
MODEL_COLORS: dict[str, str] = {
    "lgbm": "#0072B2",
    "xgboost": "#E69F00",
    "rf": "#009E73",
    "rnn": "#CC79A7",
    "lstm": "#56B4E9",
    "gru": "#D55E00",
    "transformer": "#F0E442",
    "logreg": "#999999",
}

# ======================================================================
# LABEL VARIANTS (Tasks 3.1–3.3)
# ======================================================================
# All variants share the same CUSUM events (m, H, PT, SL from this config).
#
# "type" values:
#   "standard"         — apply_standard_tbm with TBM_PROFIT_TAKING / TBM_STOP_LOSS
#   "adaptive"         — apply_adaptive_tbm with the specified lambda/rank_window/scale
#   "placebo"          — adaptive with trading-day-permuted regime assignments (L3)
#   "standard_matched" — standard TBM with k found by bisection to match L1 prevalence
LABEL_VARIANTS: dict = {
    "L0": {
        "name": "standard",
        "type": "standard",
        "description": "Standard TBM — fixed 5.0σ barriers",
    },
    "L1": {
        "name": "adaptive_primary",
        "type": "adaptive",
        "lambda": {"low": 0.75, "normal": 1.00, "high": 1.25},
        "rank_window": ADAPTIVE_RANK_WINDOW,   # 1440
        "scale": "both",
        "description": "Adaptive primary — λ 0.75/1.00/1.25, window=1440",
    },
    "L2": {
        "name": "adaptive_submitted",
        "type": "adaptive",
        "lambda": {"low": 0.4, "normal": 1.0, "high": 0.2},
        "rank_window": 100,
        "scale": "both",
        "description": "Adaptive as-submitted — λ 0.4/1.0/0.2, window=100",
    },
    "L3": {
        "name": "adaptive_placebo",
        "type": "placebo",
        "lambda": {"low": 0.75, "normal": 1.00, "high": 1.25},
        "rank_window": ADAPTIVE_RANK_WINDOW,   # 1440
        "scale": "both",
        "placebo_seed": RANDOM_SEED,
        "description": "Placebo of L1 — regimes permuted by trading day",
    },
    "L4": {
        "name": "adaptive_lower_only",
        "type": "adaptive",
        "lambda": {"low": 0.75, "normal": 1.00, "high": 1.25},
        "rank_window": ADAPTIVE_RANK_WINDOW,   # 1440
        "scale": "lower_only",
        "description": "L1 lower-only — λ applied to SL barrier only",
    },
    "L5": {
        "name": "standard_matched",
        "type": "standard_matched",
        "match_target": "L1",
        "description": "Prevalence-matched standard — k by bisection to match L1 rate",
    },
}

# Tolerance for L5 bisection (0.25 percentage points)
LABEL_MATCH_TOLERANCE: float = 0.0025

# Bootstrap pairs for label comparison: (variant_A, variant_B, display_label)
# obs_diff = metric(A) − metric(B)
LABEL_BOOTSTRAP_PAIRS: list = [
    ("L1", "L0", "L1−L0"),
    ("L1", "L5", "L1−L5"),
    ("L1", "L3", "L1−L3"),
]

# Metrics for label bootstrap differences
LABEL_BOOTSTRAP_METRICS: list = [
    "mcc",
    "roc_auc",
    "normalized_ap",
    "brier_skill_score",
]

# External target Y* parameters (Task 3.3)
YSTAR_C_VALUES: list = [2.0, 2.5, 3.0]
# Past-5-day rolling window for σ60 (5 × 1440 bars/day)
YSTAR_LOOKBACK_BARS: int = 7_200

# ======================================================================
# SENSITIVITY ANALYSIS (Task 4 — R3.4, R5.4, R5.5, R5.9)
# ======================================================================
# Group A — CUSUM threshold multiplier m
SENSITIVITY_CUSUM_M: list = [2.0, 2.5, 3.0, 3.5, 4.0]

# Group B — Volatility-regime percentile cuts (q_low, q_high)
SENSITIVITY_Q_PAIRS: list = [
    (0.10, 0.90), (0.20, 0.80), (0.25, 0.75), (0.33, 0.67), (0.40, 0.60)
]

# Group C — Adaptive λ triplets (λ_low, λ_normal, λ_high)
# λ_normal is always 1.0; λ_low and λ_high are symmetric around it.
SENSITIVITY_LAMBDA_TRIPLETS: list = [
    (0.90, 1.0, 1.10), (0.80, 1.0, 1.20), (0.75, 1.0, 1.25),
    (0.60, 1.0, 1.40), (0.50, 1.0, 1.50),
]

# Group D — Rolling percentile-rank window (bars)
SENSITIVITY_RANK_WINDOWS: list = [100, 480, 1440]

# Group E — Barrier scaling asymmetry modes (R5.3)
#   "both"        : both PT and SL scaled by λ (primary)
#   "lower_only"  : only SL scaled by λ, PT fixed
#   "upper_only"  : only PT scaled by λ, SL fixed
#   "lower_1.5x"  : SL scaled by λ × 1.5, PT fixed
SENSITIVITY_ASYM_MODES: list = ["both", "lower_only", "upper_only", "lower_1.5x"]

# Group F — Barrier horizon H (bars)
SENSITIVITY_HORIZONS: list = [30, 60, 120]

# Bootstrap metrics reported in sensitivity_bootstrap.csv
SENSITIVITY_BOOTSTRAP_METRICS: list = ["roc_auc", "pr_auc", "mcc", "normalized_ap"]

# ======================================================================
# LABEL COMPARISON — MARKET-SPECIFIC MODEL/VARIANT SELECTION (Task 5.3)
# ======================================================================
# ETHUSD runs only L0, L1, L3, L5 with LightGBM, XGBoost, GRU.
# EURUSD runs all 6 variants with LightGBM, XGBoost, RF (no DL).
LABEL_COMPARISON_VARIANTS: list[str] = (
    ["L0", "L1", "L3", "L5"] if MARKET == "ETHUSD"
    else list(LABEL_VARIANTS.keys())          # L0–L5
)
LABEL_COMPARISON_ML_MODELS: list[str] = (
    ["lgbm", "xgboost"] if MARKET == "ETHUSD" else ["lgbm", "xgboost", "rf"]
)
LABEL_COMPARISON_DL_MODELS: list[str] = (
    ["gru"] if MARKET == "ETHUSD" else []
)

# ======================================================================
# WALK-FORWARD (Task 5.1)
# ======================================================================
# Full mode: 8 test blocks of 6 months each (fixed calendar boundaries).
# Test mode: 3 test blocks computed dynamically from the data range.
WF_N_BLOCKS_TEST: int = 3           # number of test blocks in test mode
WF_PSI_N_BINS: int = 10             # bins for population stability index
WF_RETRAIN_SCHEDULES: list[str] = ["retrain", "train_once"]  # LightGBM only

# Full-mode test block [start, end) boundaries (UTC-aware strings)
WF_FULL_BLOCK_STARTS: list[str] = [
    "2021-07-01", "2022-01-01", "2022-07-01", "2023-01-01",
    "2023-07-01", "2024-01-01", "2024-07-01", "2025-01-01",
]
WF_FULL_BLOCK_ENDS: list[str] = [
    "2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01",
    "2024-01-01", "2024-07-01", "2025-01-01", "2025-04-01",
]
