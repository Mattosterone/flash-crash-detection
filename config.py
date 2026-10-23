"""
config.py — Single source of truth for ALL project parameters.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection
"""

import os
from pathlib import Path

# ======================================================================
# RUNTIME MODE — read from environment BEFORE anything else
# ======================================================================
# Set FCD_MODE=full (or pass --full to run_all.py) for paper results.
# Default is "light" for development / smoke-test runs.
RUN_MODE: str = os.environ.get("FCD_MODE", "light")
if RUN_MODE not in {"light", "full", "tiny"}:
    raise ValueError(f"FCD_MODE must be 'light', 'full', or 'tiny', got {RUN_MODE!r}")

# Market selector — both raw files share the same column layout
MARKET: str = os.environ.get("FCD_MARKET", "EURUSD")
if MARKET not in {"EURUSD", "ETHUSD"}:
    raise ValueError(f"FCD_MARKET must be 'EURUSD' or 'ETHUSD', got {MARKET!r}")

LIGHTWEIGHT_MODE: bool = RUN_MODE in {"light", "tiny"}  # tiny inherits light behaviour
TINY_MODE: bool = RUN_MODE == "tiny"
# tiny uses half the rows of light — fast code-path test, numbers meaningless
SAMPLE_ROWS: int = 100_000 if TINY_MODE else (200_000 if LIGHTWEIGHT_MODE else 0)
USE_FLOAT32: bool = True         # Convert float64 -> float32 to halve memory

# ======================================================================
# PARALLELISM — single level: models get N_JOBS, search wrappers use 1
# ======================================================================
# tiny → 1 thread (no parallelism overhead); light → 2; full → all cores.
# Override with FCD_N_JOBS=<n> env var for any run.
N_JOBS: int = int(os.environ.get("FCD_N_JOBS", 1 if TINY_MODE else (2 if LIGHTWEIGHT_MODE else -1)))

# ======================================================================
# PATHS
# ======================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

# Separated per market and run mode — never mix light and full outputs
PROCESSED_DATA_DIR = DATA_DIR / "processed" / MARKET / RUN_MODE
RESULTS_DIR = PROJECT_ROOT / "results" / f"revision_{RUN_MODE}" / MARKET
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
OOF_DIR = RESULTS_DIR / "oof"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
LOGS_DIR = RESULTS_DIR / "logs"
FAILURES_CSV = RESULTS_DIR / "FAILURES.csv"

RAW_DATA_FILE = RAW_DATA_DIR / f"{MARKET}_1.csv"

# Ensure output directories exist at import time
for _dir in [PROCESSED_DATA_DIR, TABLES_DIR, FIGURES_DIR, OOF_DIR, EXPERIMENTS_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ======================================================================
# REPRODUCIBILITY
# ======================================================================
RANDOM_SEED: int = 42

# ======================================================================
# DATA PREPARATION
# ======================================================================
# Expected columns in raw CSV (OHLCV)
RAW_COLUMNS: list[str] = ["datetime", "open", "high", "low", "close", "volume"]
DATETIME_COL: str = "datetime"
FREQ: str = "1min"  # 1-minute bars

# ======================================================================
# CUSUM FILTER
# ======================================================================
CUSUM_THRESHOLD_MULTIPLIER: float = 3.0   # threshold = multiplier * rolling_std
CUSUM_LOOKBACK: int = 50                  # bars for rolling volatility estimate
# Target ~7% event rate (from sensitivity analysis)
CUSUM_MIN_RETURN: float = 0.0             # minimum |return| to trigger event

# ======================================================================
# TRIPLE BARRIER METHOD — STANDARD
# ======================================================================
TBM_PROFIT_TAKING: float = 5.0           # PT multiplier × daily volatility
TBM_STOP_LOSS: float = 5.0               # SL multiplier × daily volatility
TBM_HORIZON_BARS: int = 60               # max holding period in bars (= 60 min)
TBM_VOLATILITY_SPAN: int = 50            # EWM span for daily vol estimate
# Label encoding: 1=crash(PT hit), 0=no-crash (SL or timeout)
CRASH_LABEL: int = 1
NO_CRASH_LABEL: int = 0

# ======================================================================
# TRIPLE BARRIER METHOD — ADAPTIVE
# ======================================================================
# Adaptive barriers scale with local volatility regime
TBM_ADAPTIVE_PT_LOW_VOL: float = 2.0     # PT multiplier in low-vol regime
TBM_ADAPTIVE_PT_HIGH_VOL: float = 1.0    # PT multiplier in high-vol regime
TBM_ADAPTIVE_SL_LOW_VOL: float = 1.5     # SL multiplier in low-vol regime
TBM_ADAPTIVE_SL_HIGH_VOL: float = 0.75   # SL multiplier in high-vol regime
TBM_ADAPTIVE_VOL_LOOKBACK: int = 100     # bars for regime vol estimate
TBM_ADAPTIVE_VOL_PERCENTILE: float = 0.75  # percentile to define high-vol regime

# ======================================================================
# FEATURE ENGINEERING
# ======================================================================
# Group 1 — Volatility & Range
VOLATILITY_EWM_SPAN: int = 50            # EWM span for log-return std
GK_VOL_WINDOW: int = 20                  # Garman-Klass rolling mean window
HIGH_LOW_WINDOW: int = 20                # high-low range rolling mean window
BB_WINDOW: int = 20                      # Bollinger Band MA window
BB_STD_MULTIPLIER: float = 2.0           # Bollinger Band std multiplier
ROLL_SKEW_WINDOW: int = 60               # rolling skewness window (bars)
ROLL_KURT_WINDOW: int = 60               # rolling kurtosis window (bars)

# Group 2 — Microstructure Proxies
AMIHUD_EPSILON: float = 1e-9             # small constant to avoid division by zero
CS_SPREAD_WINDOW: int = 20               # Corwin-Schultz rolling window
VOLUME_MA_WINDOW: int = 20               # volume rolling mean window

# Group 3 — Momentum & Return
RSI_PERIOD: int = 14                     # RSI period (bars)
EFFICIENCY_RATIO_WINDOW: int = 20        # fractal efficiency ratio window

# Group 4 — Trend & Seasonality
EMA_WINDOW: int = 20                     # EMA window for deviation feature
VWAP_WINDOW: int = 20                    # VWAP rolling window
MINUTES_IN_DAY: int = 1440               # for time encoding (sin/cos)

# Full ordered feature list (18 features)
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
# Concurrency-based uniqueness weights (López de Prado, Chapter 4)
SAMPLE_WEIGHT_DECAY: float = 0.0         # 0 = no time decay, >0 = exponential decay
SAMPLE_WEIGHT_MIN: float = 0.0           # floor for normalized weights

# ======================================================================
# PURGED-EMBARGO CROSS-VALIDATION
# ======================================================================
CV_N_SPLITS: int = 5                     # number of CV folds
CV_PCT_EMBARGO: float = 0.01             # embargo as fraction of total time span
# Note: embargo is TIME-BASED (see Bug #1 fix in CLAUDE.md)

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
    "n_jobs": N_JOBS,
    "verbosity": 0,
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
DL_LOOKBACK: int = 20                    # sequence length (bars); stays within fold
DL_HIDDEN_SIZE: int = 64                 # hidden units per recurrent layer
DL_NUM_LAYERS: int = 2                   # stacked recurrent layers
DL_DROPOUT: float = 0.3                  # dropout between recurrent layers
DL_BATCH_SIZE: int = 64
DL_LEARNING_RATE: float = 1e-3
DL_WEIGHT_DECAY: float = 1e-4           # L2 regularization
DL_MAX_EPOCHS: int = 100
DL_PATIENCE: int = 10                    # early stopping patience
DL_MIN_DELTA: float = 1e-4              # min improvement for early stopping
DL_GRAD_CLIP: float = 1.0               # gradient clipping max norm
DL_DEVICE: str = "cpu"                   # "cuda" if GPU available; set at runtime

# ======================================================================
# EVALUATION
# ======================================================================
# Metrics to compute (all reported in Table 3)
EVAL_METRICS: list[str] = [
    "roc_auc",
    "pr_auc",
    "f1",
    "precision",
    "recall",
    "brier_score",
    "mcc",
]
# Threshold optimization target metric (inside each CV fold)
THRESHOLD_OPT_METRIC: str = "f1"        # optimize F1 on training fold
THRESHOLD_SEARCH_GRID: int = 100        # number of threshold candidates [0,1]
# Note: NEVER use hardcoded threshold 0.4658 (Bug #4 in CLAUDE.md)

# Bootstrap iterations for confidence intervals
BOOTSTRAP_N: int = 1000

# ======================================================================
# HYPERPARAMETER TUNING (RandomizedSearchCV)
# ======================================================================
TUNING_N_ITER: int = 20               # number of random parameter settings sampled
TUNING_SCORING: str = "average_precision"  # optimize PR-AUC during tuning
# Inner CV splits for RandomizedSearchCV; reduced in light mode for speed
TUNING_INNER_CV_SPLITS: int = CV_N_SPLITS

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
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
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

ROBUSTNESS_HORIZONS: list[int] = [30, 60, 90]          # alternative TBM horizons (bars)
ROBUSTNESS_PT_MULTIPLIERS: list[float] = [1.0, 1.5, 2.0]  # alternative PT barriers
ROBUSTNESS_SL_MULTIPLIERS: list[float] = [0.75, 1.0, 1.5]  # alternative SL barriers
ROBUSTNESS_EMBARGO_PCTS: list[float] = [0.005, 0.01, 0.02]  # alternative embargo %
ROBUSTNESS_FEATURE_SUBSETS: list[str] = [
    "all",           # baseline: all 18 features
    "no_micro",      # drop Group 2 microstructure features
    "vol_only",      # Group 1 only
    "momentum_only", # Group 3 only
]

# ======================================================================
# LABEL VARIANTS (E1–E4: ablation A0–A5)
# ======================================================================
# A0 = standard TBM (baseline); A1 = adaptive as-run (submitted v1);
# A2 = adaptive as described in paper; A3 = placebo of A1;
# A4 = lower-barrier-only of A1; A5 = prevalence-matched standard.
LABEL_VARIANTS: dict = {
    "A0": {
        "mode": "standard",
        "pt": TBM_PROFIT_TAKING,
        "sl": TBM_STOP_LOSS,
        "description": "Standard TBM, PT=SL=5σ",
    },
    "A1": {
        "mode": "adaptive",
        "lambda": {"low": 0.4, "normal": 1.0, "high": 0.2},
        "q": (0.25, 0.75),
        "rank_window": 100,
        "scale_mode": "both",
        "description": "Adaptive as-run (submitted v1)",
    },
    "A2": {
        "mode": "adaptive",
        "lambda": {"low": 0.75, "normal": 1.0, "high": 1.25},
        "q": (0.25, 0.75),
        "rank_window": 1440,
        "scale_mode": "both",
        "description": "Adaptive as described in paper (λ 0.75/1.0/1.25, window 1440)",
    },
    "A3": {
        "mode": "placebo",
        "lambda": {"low": 0.4, "normal": 1.0, "high": 0.2},
        "q": (0.25, 0.75),
        "rank_window": 100,
        "scale_mode": "both",
        "description": "Placebo: A1 with day-block permuted regimes",
    },
    "A4": {
        "mode": "adaptive",
        "lambda": {"low": 0.4, "normal": 1.0, "high": 0.2},
        "q": (0.25, 0.75),
        "rank_window": 100,
        "scale_mode": "lower_only",
        "description": "Lower-only adaptive (A1, lower barrier scaled only)",
    },
    "A5": {
        "mode": "standard_prevalence_matched",
        "description": "Standard TBM with PT/SL tuned to match A1 positive rate",
    },
}

# ======================================================================
# E4 SENSITIVITY GRID
# ======================================================================
E4_CUSUM_M_VALUES: list = [2.0, 2.5, 3.0, 3.5, 4.0]
E4_HORIZON_VALUES: list = [30, 60, 120]
E4_Q_VALUES: list = [(0.2, 0.8), (0.25, 0.75), (0.33, 0.67)]
E4_LAMBDA_SETS: dict = {
    "as_run":  {"low": 0.4,  "normal": 1.0, "high": 0.2},
    "paper":   {"low": 0.75, "normal": 1.0, "high": 1.25},
    "mild":    {"low": 0.9,  "normal": 1.0, "high": 1.1},
    "inverse": {"low": 0.2,  "normal": 1.0, "high": 0.4},
}
E4_WINDOW_VALUES: list = [100, 480, 1440]

# ======================================================================
# Y* TARGET CONFIGURATION (PREREG.md item 2)
# ======================================================================
# c values to sweep when selecting the primary Y* threshold
YSTAR_C_VALUES: list = [2.0, 2.5, 3.0, 3.5, 4.0]
# Primary c = smallest c whose EURUSD positive rate <= this threshold
YSTAR_RATE_THRESHOLD: float = 0.30

# ======================================================================
# LOGISTIC REGRESSION PARAMETERS
# ======================================================================
LOGREG_PARAMS: dict = {
    "penalty": "l2",
    "class_weight": "balanced",
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": RANDOM_SEED,
    "n_jobs": N_JOBS,
}
LOGREG_C_VALUES: list = [0.01, 0.1, 1.0, 10.0, 100.0]

# ======================================================================
# TRANSFORMER DL MODEL
# ======================================================================
TRANSFORMER_D_MODEL: int = 64
TRANSFORMER_NHEAD: int = 4
TRANSFORMER_FF_DIM: int = 128
TRANSFORMER_N_LAYERS: int = 2
TRANSFORMER_DROPOUT: float = 0.1

# ======================================================================
# TCN (TEMPORAL CONVOLUTIONAL NETWORK) MODEL
# ======================================================================
TCN_CHANNELS: int = 64
TCN_KERNEL_SIZE: int = 3
TCN_DILATIONS: tuple = (1, 2, 4)
TCN_DROPOUT: float = 0.1

# ======================================================================
# WALK-FORWARD PARAMETERS (E7)
# ======================================================================
WF_RETRAIN_SCHEDULES: list = ["never", "12m", "3m", "1m"]  # retrain frequencies
WF_MODELS_ML: list = ["lgbm"]           # ML models for all retrain schedules
WF_MODELS_DL: list = ["gru"]            # DL models for never + 3m
WF_DEPLOY_LATENCY_REPS: int = 1000      # repetitions for p50/p99 latency
WF_PSI_BINS: int = 10                   # PSI histogram bins

# ======================================================================
# SIGNIFICANCE TEST PARAMETERS (E6)
# ======================================================================
SIG_GRU_LOOKBACK_VALUES: list = [5, 10, 20, 40]  # lookback ablation for GRU
SIG_LAG_FEATURES_K: int = 6            # top-k features for lag augmentation
SIG_LAG_MAX: int = 5                   # max lag order
SIG_ROLLING_WINDOW: int = 20           # rolling mean/std window for lag trees

# ======================================================================
# SHAP / INTERPRETABILITY
# ======================================================================
SHAP_BACKGROUND_SAMPLES: int = 100      # TreeExplainer background sample size
SHAP_MAX_DISPLAY: int = 18              # features to show in summary plot
IG_N_STEPS: int = 50                    # Integrated Gradients approximation steps
IG_BASELINE: str = "zero"               # baseline type: "zero" or "mean"
SHAP_CAP_FULL: int = 20_000             # max events for SHAP in full mode
SHAP_CAP_LIGHT: int = 500               # max events for SHAP in light mode

# ======================================================================
# PLOTTING
# ======================================================================
FIGURE_DPI: int = 300
FIGURE_FORMAT: str = "png"              # publication format
FIGURE_STYLE: str = "seaborn-v0_8-whitegrid"
FIGURE_PALETTE: str = "colorblind"      # accessible color palette
FIGURE_FONT_SIZE: int = 11
FIGURE_TITLE_SIZE: int = 13
FIGURE_LABEL_SIZE: int = 11
FIGURE_TICK_SIZE: int = 9
FIGURE_LEGEND_SIZE: int = 9
# Model display names (consistent across all figures/tables)
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "lgbm": "LightGBM",
    "xgboost": "XGBoost",
    "rf": "Random Forest",
    "logreg": "Logistic Regression",
    "rnn": "RNN",
    "lstm": "LSTM",
    "gru": "GRU",
    "transformer": "Transformer",
    "tcn": "TCN",
}
MODEL_COLORS: dict[str, str] = {
    "lgbm": "#0072B2",
    "xgboost": "#E69F00",
    "rf": "#009E73",
    "logreg": "#F0E442",
    "rnn": "#CC79A7",
    "lstm": "#56B4E9",
    "gru": "#D55E00",
    "transformer": "#009E73",
    "tcn": "#56B4E9",
}

# ======================================================================
# SMOKE BUDGET — light-mode caps for fast iteration
# Applied automatically below when LIGHTWEIGHT_MODE is True.
# Do NOT use SMOKE values directly in src/ modules; use the top-level
# constants (DL_MAX_EPOCHS, TUNING_N_ITER, …) which are already patched.
# ======================================================================
SMOKE: dict = {
    "DL_MAX_EPOCHS": 3,
    "TUNING_N_ITER": 2,
    "BOOTSTRAP_N": 50,
    "IG_SAMPLES": 500,       # max events fed to IG explainer
    "SHAP_SAMPLES": 500,     # max events fed to SHAP explainer
    "WALK_FORWARD_TEST_MONTHS": 3,  # last N months used in walk-forward
    "E4_GRID_CONFIGS": 2,    # number of barrier configs in E4 sensitivity grid
}

# ======================================================================
# TINY SMOKE BUDGET — < 20 min, < 500 MB RSS, numbers are meaningless
# Do NOT use TINY_SMOKE values directly in src/ modules.
# ======================================================================
TINY_SMOKE: dict = {
    "DL_MAX_EPOCHS": 1,
    "TUNING_N_ITER": 0,             # no hyperparameter tuning
    "BOOTSTRAP_N": 10,
    "IG_SAMPLES": 50,
    "SHAP_SAMPLES": 50,
    "WALK_FORWARD_TEST_MONTHS": 1,  # single test month
    "E4_GRID_CONFIGS": 2,           # 1 one-at-a-time + 1 factorial
    "E4_OAT_CONFIGS": 1,
    "E4_FACTORIAL_CONFIGS": 1,
}

# Flag consumed by models_ml __main__ to skip RandomizedSearchCV entirely.
# Set to False in tiny mode; True elsewhere.
ML_TUNE: bool = not TINY_MODE

if TINY_MODE:
    # ── Tiny caps (tighter than light, for < 20 min full chain) ──────────
    DL_MAX_EPOCHS = TINY_SMOKE["DL_MAX_EPOCHS"]
    TUNING_N_ITER = TINY_SMOKE["TUNING_N_ITER"]
    BOOTSTRAP_N = TINY_SMOKE["BOOTSTRAP_N"]
    TUNING_INNER_CV_SPLITS = 2             # 2-fold inner threshold CV
    # ML tree counts — tiny only needs to reach the end, not converge
    LGBM_PARAMS["n_estimators"] = 20
    XGBOOST_PARAMS["n_estimators"] = 20
    RF_PARAMS["n_estimators"] = 20
    RF_PARAMS["max_depth"] = 4
    LOGREG_PARAMS["max_iter"] = 200
    # DL architecture — smallest viable model
    DL_HIDDEN_SIZE = 16
    DL_BATCH_SIZE = 32
    TRANSFORMER_D_MODEL = 16
    TRANSFORMER_FF_DIM = 64              # 4 × d_model=16
    # Walk-forward: 1 test month, two retrain schedules
    WF_RETRAIN_SCHEDULES = ["never", "1m"]
    # GRU lookback ablation: only two values
    SIG_GRU_LOOKBACK_VALUES = [5, 10]
    # SHAP / IG caps
    SHAP_CAP_LIGHT = 50
    # XGBoost OMP fix (N_JOBS=1 already, but make it explicit)
    XGBOOST_PARAMS["n_jobs"] = 1

elif LIGHTWEIGHT_MODE:
    # ── Light caps (existing behaviour — do not change) ───────────────────
    DL_MAX_EPOCHS = SMOKE["DL_MAX_EPOCHS"]
    TUNING_N_ITER = SMOKE["TUNING_N_ITER"]
    BOOTSTRAP_N = SMOKE["BOOTSTRAP_N"]
    RF_PARAMS["n_estimators"] = 100        # reduce tree count for speed
    TUNING_INNER_CV_SPLITS = 3             # fewer inner folds to cut search cost
    # XGBoost v3 on macOS hangs when the global thread-pool size changes between
    # the outer model (n_jobs=N_JOBS) and inner clones (n_jobs=1 for threshold
    # computation).  Locking everything to 1 thread avoids the resize entirely.
    XGBOOST_PARAMS["n_jobs"] = 1

# ======================================================================
# PATH HELPERS
# ======================================================================

def table_path(name: str) -> Path:
    """Return TABLES_DIR / <name>[_TINY|_LIGHT].csv, auto-suffixed by mode."""
    suffix = "_TINY" if TINY_MODE else ("_LIGHT" if LIGHTWEIGHT_MODE else "")
    return TABLES_DIR / f"{name}{suffix}.csv"


def figure_path(name: str, ext: str = "png") -> Path:
    """Return FIGURES_DIR / <name>[_TINY|_LIGHT].<ext>, auto-suffixed by mode."""
    suffix = "_TINY" if TINY_MODE else ("_LIGHT" if LIGHTWEIGHT_MODE else "")
    return FIGURES_DIR / f"{name}{suffix}.{ext}"
