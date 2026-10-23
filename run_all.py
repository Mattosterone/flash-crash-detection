"""
run_all.py — End-to-end pipeline runner.
Master's Thesis: Leakage-Aware ML Framework for Flash Crash Detection

Each phase runs as an isolated subprocess so memory is fully reclaimed
between steps.  A failed phase is logged and skipped; subsequent phases
continue (same as the old done-marker logic).

Usage
-----
# Lightweight mode (default, development):
    python run_all.py

# Full dataset (paper results):
    python run_all.py --full
    # or equivalently:
    FCD_MODE=full python run_all.py

# Different market:
    FCD_MARKET=ETHUSD python run_all.py

# Run only one phase (for testing):
    FCD_MODE=light python run_all.py --only models_ml

# Resume from a checkpoint:
    python run_all.py --skip-to models_ml

Phase order and expected runtimes (lightweight / full HPC):
  pipeline         Data + CUSUM + Labeling    ~30s  / ~10 min
  features         Feature engineering        ~15s  / ~5 min
  models_ml        LightGBM / XGBoost / RF    ~1 min / ~2 hrs
  models_dl        RNN / LSTM / GRU           ~30 min / ~10 hrs
  evaluation       Table 4/5 + Figures 4-6    ~5 min / ~1 hr
  robustness       Table 8 + Figure 10        ~5 min / ~30 min
  label_experiments  E1–E4 ablations          varies
  walk_forward     E7 walk-forward            varies
  interpretability SHAP + IG                  varies
  significance     E6 significance tests      varies
  market_transfer  E10 cross-market           varies
  final            Tables 1/2/6 + Figs 2/3/8  ~1 min
"""

import os
import sys

# ── FCD_MODE must be set before any config import ────────────────────────────
if "--full" in sys.argv:
    os.environ["FCD_MODE"] = "full"
elif "FCD_MODE" not in os.environ:
    os.environ["FCD_MODE"] = "light"

# ── Thread limiting — MUST precede numpy/sklearn/lightgbm/torch imports ──────
# Compute N_JOBS from the same defaults as config.py so children inherit it.
_fcd_mode = os.environ.get("FCD_MODE", "light")
_is_light = _fcd_mode in {"light", "tiny"}
_n_jobs_default = 1 if _fcd_mode == "tiny" else (2 if _is_light else -1)
_n_jobs = int(os.environ.get("FCD_N_JOBS", _n_jobs_default))
os.environ.setdefault("FCD_N_JOBS", str(_n_jobs))
# Cap BLAS / OpenMP threads when N_JOBS is a finite positive integer.
# -1 means "all cores" (full mode); leave those env vars unset in that case.
if _n_jobs > 0:
    _t = str(_n_jobs)
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = _t
# Allow LightGBM and XGBoost to coexist in the same subprocess on macOS.
# Without this, the second library to initialise finds the first's OMP runtime
# already loaded and hangs (libomp vs libiomp5 conflict).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ── Standard library ─────────────────────────────────────────────────────────
import argparse
import datetime
import json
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

# Map phase name → Python module (None = top-level script)
_MODULE_MAP: dict = {
    "pipeline":          "src.pipeline_runner",
    "features":          "src.features",
    "models_ml":         None,   # handled specially — one subprocess per model
    "models_dl":         "src.models_dl",
    "evaluation":        "src.evaluation",
    "robustness":        "src.robustness",
    "label_experiments": "src.label_experiments",
    "walk_forward":      "src.walk_forward",
    "interpretability":  "src.interpretability",
    "significance":      "src.significance",
    "market_transfer":   "src.market_transfer",
    "final":             None,   # generate_remaining.py top-level script
}

# ML models run one-per-subprocess to avoid macOS OMP library conflicts
# when LightGBM and XGBoost share the same process address space.
_ML_MODELS = ["lgbm", "xgboost", "rf", "logreg"]


def _elapsed(t0: float) -> str:
    s = int(time.time() - t0)
    return f"{s // 60}m {s % 60}s"


def _log_rss(tag: str) -> None:
    """Append RSS + available memory to memory.log (parent-process view)."""
    try:
        import psutil
        rss_mb = psutil.Process().memory_info().rss / 1024 ** 2
        avail_mb = psutil.virtual_memory().available / 1024 ** 2
        msg = f"[{tag}] RSS={rss_mb:.0f}MB  avail={avail_mb:.0f}MB"
    except ImportError:
        msg = f"[{tag}] psutil not available"
    log_path = config.LOGS_DIR / "memory.log"
    with open(log_path, "a") as fh:
        fh.write(msg + "\n")
    logger.info("Memory: %s", msg)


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

    # Read primary Y* c if selected by label_experiments
    ystar_primary_c = None
    try:
        _pc_path = config.EXPERIMENTS_DIR / "ystar_primary_c.json"
        if _pc_path.exists():
            ystar_primary_c = json.loads(_pc_path.read_text()).get("primary_c")
    except Exception:
        pass

    manifest = {
        "run_mode": config.RUN_MODE,
        "market": config.MARKET,
        "lightweight_mode": config.LIGHTWEIGHT_MODE,
        "n_jobs": config.N_JOBS,
        "git_sha": sha,
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "wall_seconds": round(time.time() - t_start, 1),
        "data_counts": counts,
        "ystar_primary_c": ystar_primary_c,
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


def _run_subprocess(cmd: list, tag: str, env: dict | None = None) -> bool:
    """Run a command in a subprocess; tee stdout+stderr to a log file.

    On failure the last 30 lines of the phase log are echoed into
    __main__.log so the root cause is visible without opening a separate
    file.  Returns True on success.
    """
    phase_log = config.LOGS_DIR / f"phase_{tag}.log"
    with open(phase_log, "w") as lf:
        proc = subprocess.run(
            cmd,
            env=env if env is not None else os.environ,
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=False,
        )
    _log_rss(f"after_{tag}")
    if proc.returncode != 0:
        logger.error("Subprocess %s FAILED (rc=%d) — log: %s", tag, proc.returncode, phase_log)
        try:
            lines = phase_log.read_text(errors="replace").splitlines()
            tail = lines[-30:]
            logger.error("  ┌── last %d lines of %s ──", len(tail), phase_log.name)
            for ln in tail:
                logger.error("  │  %s", ln)
            logger.error("  └──────────────────────────────────────────────")
        except Exception:
            pass
        return False
    return True


def run_phase(name: str) -> bool:
    """Run a single phase as an isolated subprocess (or subprocesses).

    Returns True if all sub-runs succeeded, False if any failed.
    Logs failures and continues to the next phase.
    """
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("STARTING PHASE: %s", name.upper())
    logger.info("=" * 60)

    if name == "models_ml":
        # Each ML model runs in its own subprocess so LightGBM and XGBoost
        # never share an address space (avoids macOS OMP library conflict).
        all_ok = True
        for model_name in _ML_MODELS:
            logger.info("--- models_ml: %s ---", model_name)
            # XGBoost config sets n_jobs=1 in light mode to prevent its
            # thread-pool resize hang.  OMP_NUM_THREADS must match n_jobs
            # exactly (mismatch causes SIGSEGV on macOS with XGBoost v3).
            model_env = dict(os.environ)
            if model_name == "xgboost" and config.XGBOOST_PARAMS.get("n_jobs") == 1:
                for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                           "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                    model_env[_v] = "1"
            ok = _run_subprocess(
                [sys.executable, "-m", "src.models_ml", "--model", model_name],
                f"models_ml_{model_name}",
                env=model_env,
            )
            if not ok:
                all_ok = False
        # Merge per-model CSV parts into one table3_ml_part.csv
        if all_ok:
            _merge_ml_table3()
        rc_ok = all_ok
    else:
        module = _MODULE_MAP.get(name)
        if module is not None:
            cmd = [sys.executable, "-m", module]
        else:
            cmd = [sys.executable, str(config.PROJECT_ROOT / "generate_remaining.py")]
        rc_ok = _run_subprocess(cmd, name)

    elapsed = _elapsed(t0)
    if not rc_ok:
        logger.error(
            "Phase %s FAILED in %s — continuing to next phase",
            name.upper(), elapsed,
        )
        return False

    # Check for silent failures logged to FAILURES.csv
    failures_csv = config.FAILURES_CSV
    if failures_csv.exists():
        import csv as _csv
        try:
            with open(failures_csv) as _f:
                rows = list(_csv.DictReader(_f))
            phase_failures = [r for r in rows if r.get("phase", "").startswith(name)]
            if phase_failures:
                logger.error(
                    "Phase %s: %d silent failure(s) logged to FAILURES.csv",
                    name, len(phase_failures),
                )
                for fr in phase_failures[:5]:
                    logger.error(
                        "  FAILURE: item=%s error=%s",
                        fr.get("item"), fr.get("error", "")[:100],
                    )
                if config.LIGHTWEIGHT_MODE:
                    logger.error(
                        "Phase %s: returning False due to FAILURES.csv entries in light/tiny mode",
                        name,
                    )
                    return False
        except Exception:
            pass

    logger.info("Phase %s finished in %s", name.upper(), elapsed)
    return True


def _merge_ml_table3() -> None:
    """Concatenate per-model CSV parts into table3_ml_part.csv."""
    import pandas as pd
    parts = []
    for model_name in _ML_MODELS:
        p = config.TABLES_DIR / f"table3_{model_name}_part.csv"
        if p.exists():
            parts.append(pd.read_csv(p, index_col=0))
        else:
            logger.warning("Missing table3 part for %s — skipping merge entry", model_name)
    if parts:
        merged = pd.concat(parts)
        out = config.TABLES_DIR / "table3_ml_part.csv"
        merged.to_csv(out)
        logger.info("Merged table3_ml_part.csv (%d models) -> %s", len(parts), out)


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
        help="Skip all phases before PHASE (resume from checkpoint)",
    )
    parser.add_argument(
        "--only",
        metavar="PHASE",
        choices=PHASE_ORDER,
        default=None,
        help="Run only this single phase (useful for targeted testing)",
    )
    args = parser.parse_args()

    logger.info(
        "RUN_MODE=%s  MARKET=%s  LIGHTWEIGHT_MODE=%s  N_JOBS=%d  (last %d rows)",
        config.RUN_MODE, config.MARKET, config.LIGHTWEIGHT_MODE,
        config.N_JOBS, config.SAMPLE_ROWS,
    )
    logger.info("PROCESSED_DATA_DIR: %s", config.PROCESSED_DATA_DIR)
    logger.info("RESULTS_DIR:        %s", config.RESULTS_DIR)
    if config.TINY_MODE:
        logger.warning(
            "TINY MODE — outputs tagged _TINY; numbers meaningless; code-path test only"
        )
    elif config.LIGHTWEIGHT_MODE:
        logger.warning("LIGHTWEIGHT MODE — outputs tagged _LIGHT, not for paper")

    set_reproducibility(config.RANDOM_SEED)

    # Reset FAILURES.csv at the start of every run so stale entries from
    # a previous invocation don't pollute the current phase check.
    if config.FAILURES_CSV.exists():
        config.FAILURES_CSV.unlink()
        logger.info("Cleared stale FAILURES.csv from previous run.")

    # Determine which phases to run
    if args.only:
        phases = [args.only]
        logger.info("--only %s: running single phase", args.only)
    else:
        start_idx = 0
        if args.skip_to:
            start_idx = PHASE_ORDER.index(args.skip_to)
            logger.info(
                "Resuming from phase: %s (skipping %d phase(s))",
                args.skip_to, start_idx,
            )
        phases = PHASE_ORDER[start_idx:]

    t_total = time.time()
    n_failed = 0
    for phase in phases:
        ok = run_phase(phase)
        if not ok:
            n_failed += 1

    if not args.only:
        write_manifest(t_total)

    logger.info("=" * 60)
    if n_failed:
        logger.warning("%d phase(s) failed — check logs above.", n_failed)
    logger.info("ALL PHASES COMPLETE in %s", _elapsed(t_total))
    logger.info("Results: %s", config.RESULTS_DIR)
    logger.info("=" * 60)

    sys.exit(1 if n_failed else 0)


if __name__ == "__main__":
    main()
