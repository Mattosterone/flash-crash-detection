"""
run_all.py — End-to-end pipeline runner.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Executes all phases sequentially with explicit memory cleanup between steps.
Designed for both lightweight (M1 Air 8 GB) and full HPC runs.

Usage
-----
# Lightweight mode (fast, development; last 200K rows):
    python run_all.py

# Full dataset (paper results):
    python run_all.py --full
    # or equivalently:
    FCD_MODE=full python run_all.py

# Different market:
    FCD_MARKET=ETHUSD python run_all.py

# Skip already-completed phases (resume after crash):
    python run_all.py --skip-to features
    python run_all.py --skip-to models_ml
    python run_all.py --skip-to models_dl
    python run_all.py --skip-to evaluation
    python run_all.py --skip-to robustness
    python run_all.py --skip-to final

Phase order and expected runtimes (lightweight / full HPC):
  A-C  pipeline_runner  Data + CUSUM + Labeling    ~30s  / ~10 min
  D    features         Feature engineering         ~15s  / ~5 min
  E    models_ml        LightGBM / XGBoost / RF     ~1 min / ~2 hrs
  F    models_dl        RNN / LSTM / GRU            ~30 min / ~10 hrs
  G    evaluation       Table 4/5 + Figures 4-6     ~5 min / ~1 hr
  H    robustness       Table 8 + Figure 10         ~5 min / ~30 min
  I    generate_remaining  Tables 1/2/6 + Figs 2/3/8 + Notebook  ~1 min
"""

import os
import sys

# ── Must set FCD_MODE env var BEFORE importing config ────────────────────────
# config.py reads os.environ at import time; mutation afterwards has no effect
# on already-resolved path constants.
if "--full" in sys.argv:
    os.environ["FCD_MODE"] = "full"
elif "FCD_MODE" not in os.environ:
    os.environ["FCD_MODE"] = "light"

import argparse
import datetime
import gc
import json
import runpy
import subprocess
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src.utils import setup_logging, set_reproducibility

logger = setup_logging(__name__)

PHASE_ORDER = [
    "pipeline", "features", "models_ml", "models_dl",
    "evaluation", "robustness",
    "label_experiments",   # E1–E4
    "walk_forward",        # E7
    "interpretability",    # E8
    "significance",        # E6
    "market_transfer",     # E10
    "final",
]


def _elapsed(t0: float) -> str:
    s = int(time.time() - t0)
    return f"{s // 60}m {s % 60}s"


def write_manifest(t_start: float) -> None:
    """Write manifest.json with run provenance and data row counts."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(config.PROJECT_ROOT), text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        sha = "unknown"

    counts: dict = {}
    import pandas as pd
    for name in ["df_clean", "cusum_events", "labels_adaptive", "labels_standard",
                 "X_y_adaptive"]:
        fp = config.PROCESSED_DATA_DIR / f"{name}.parquet"
        try:
            counts[name] = len(pd.read_parquet(fp, columns=[]))
        except Exception:
            counts[name] = None

    manifest = {
        "run_mode": config.RUN_MODE,
        "market": config.MARKET,
        "lightweight_mode": config.LIGHTWEIGHT_MODE,
        "git_sha": sha,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "wall_seconds": round(time.time() - t_start, 1),
        "data_counts": counts,
        "config": {
            "SAMPLE_ROWS": config.SAMPLE_ROWS,
            "CUSUM_THRESHOLD_MULTIPLIER": config.CUSUM_THRESHOLD_MULTIPLIER,
            "TBM_PROFIT_TAKING": config.TBM_PROFIT_TAKING,
            "TBM_STOP_LOSS": config.TBM_STOP_LOSS,
            "TBM_HORIZON_BARS": config.TBM_HORIZON_BARS,
            "CV_N_SPLITS": config.CV_N_SPLITS,
            "CV_PCT_EMBARGO": config.CV_PCT_EMBARGO,
            "DL_LOOKBACK": config.DL_LOOKBACK,
            "DL_MAX_EPOCHS": config.DL_MAX_EPOCHS,
            "TUNING_N_ITER": config.TUNING_N_ITER,
            "RANDOM_SEED": config.RANDOM_SEED,
            "SMOKE": config.SMOKE if config.LIGHTWEIGHT_MODE else None,
        },
    }
    out = config.RESULTS_DIR / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("Manifest written: %s", out)


def run_phase(name: str) -> None:
    """Run a single phase and log timing."""
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("STARTING PHASE: %s", name.upper())
    logger.info("=" * 60)

    if name == "pipeline":
        from src.pipeline_runner import run_phase_a, run_phase_b, run_phase_c
        run_phase_a(); run_phase_b(); run_phase_c()

    elif name == "features":
        runpy.run_module("src.features", run_name="__main__", alter_sys=True)

    elif name == "models_ml":
        runpy.run_module("src.models_ml", run_name="__main__", alter_sys=True)

    elif name == "models_dl":
        runpy.run_module("src.models_dl", run_name="__main__", alter_sys=True)

    elif name == "evaluation":
        runpy.run_module("src.evaluation", run_name="__main__", alter_sys=True)

    elif name == "robustness":
        runpy.run_module("src.robustness", run_name="__main__", alter_sys=True)

    elif name == "label_experiments":
        runpy.run_module("src.label_experiments", run_name="__main__", alter_sys=True)

    elif name == "walk_forward":
        runpy.run_module("src.walk_forward", run_name="__main__", alter_sys=True)

    elif name == "interpretability":
        runpy.run_module("src.interpretability", run_name="__main__", alter_sys=True)

    elif name == "significance":
        runpy.run_module("src.significance", run_name="__main__", alter_sys=True)

    elif name == "market_transfer":
        runpy.run_module("src.market_transfer", run_name="__main__", alter_sys=True)

    elif name == "final":
        runpy.run_path(
            str(config.PROJECT_ROOT / "generate_remaining.py"),
            run_name="__main__",
        )

    gc.collect()
    logger.info("Phase %s finished in %s", name.upper(), _elapsed(t0))


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end pipeline runner")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run in full mode (FCD_MODE=full); must be set before any imports",
    )
    parser.add_argument(
        "--skip-to",
        metavar="PHASE",
        choices=PHASE_ORDER,
        default=None,
        help=(
            "Skip all phases before PHASE (resume from checkpoint). "
            "Choices: " + ", ".join(PHASE_ORDER)
        ),
    )
    args = parser.parse_args()

    logger.info(
        "RUN_MODE=%s  MARKET=%s  LIGHTWEIGHT_MODE=%s  (last %d rows)",
        config.RUN_MODE,
        config.MARKET,
        config.LIGHTWEIGHT_MODE,
        config.SAMPLE_ROWS,
    )
    logger.info("PROCESSED_DATA_DIR: %s", config.PROCESSED_DATA_DIR)
    logger.info("RESULTS_DIR:        %s", config.RESULTS_DIR)
    if config.LIGHTWEIGHT_MODE:
        logger.warning("LIGHTWEIGHT MODE — outputs tagged _LIGHT, not for paper")

    set_reproducibility(config.RANDOM_SEED)

    start_idx = 0
    if args.skip_to:
        start_idx = PHASE_ORDER.index(args.skip_to)
        logger.info("Resuming from phase: %s (skipping %d phase(s))",
                    args.skip_to, start_idx)

    t_total = time.time()
    for phase in PHASE_ORDER[start_idx:]:
        run_phase(phase)

    write_manifest(t_total)

    logger.info("=" * 60)
    logger.info("ALL PHASES COMPLETE in %s", _elapsed(t_total))
    logger.info("Results: %s", config.RESULTS_DIR)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
