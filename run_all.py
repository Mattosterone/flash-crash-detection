"""
run_all.py — End-to-end pipeline runner for revision-2.

Each phase runs in its own subprocess so memory is fully released between
phases.  A failed phase stops the entire run immediately and prints the
error; there is no silent continue.

Usage
-----
# Test mode (real data, last 20% of rows, small budgets — for finding bugs):
    python run_all.py --test

# Full mode (real data, 100% — for paper results):
    python run_all.py

# Single phase:
    python run_all.py --test --only pipeline
    python run_all.py --test --only features

# Start from a specific phase (resume after failure):
    python run_all.py --test --from features

Phase order:
  pipeline          data_prep + CUSUM + labeling      (src.pipeline_runner)
  features          feature engineering               (src.features)
  models_ml         LightGBM / XGBoost / RF / LogReg (src.models_ml)
  models_dl         RNN / LSTM / GRU / Transformer    (src.models_dl)
  significance      block-bootstrap + DeLong tests   (src.significance)
  interpretability  SHAP + Integrated Gradients       (src.interpretability)
  evaluation        leakage + labeling comparison     (src.evaluation)
  robustness        robustness / sensitivity checks   (src.robustness)
  sensitivity       param sensitivity (Task 4)        (src.sensitivity)
  final             remaining tables + figures        (make_tables.py)

Output directories (never mix modes):
  data/processed/test/   outputs/test/
  data/processed/full/   outputs/full/
"""

# ======================================================================
# THREAD LIMITS — must be set before ANY numpy / sklearn / torch import
# ======================================================================
import os
import sys

def _n_jobs_for_threads(test_mode: bool) -> str:
    """Return thread-count string for BLAS/OpenMP env vars."""
    if test_mode:
        return "2"
    # Full mode: allow all cores
    import multiprocessing
    return str(max(1, multiprocessing.cpu_count()))

# Parse --test early so we can set thread env vars before any heavy import.
_test_mode = "--test" in sys.argv
_threads = _n_jobs_for_threads(_test_mode)
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, _threads)

# Set FCD_MODE so config.py and all subprocesses see the right mode.
os.environ["FCD_MODE"] = "test" if _test_mode else "full"

# Parse --market early (same reason as --test: needed before env-var block)
_market = "EURUSD"
for _i, _arg in enumerate(sys.argv):
    if _arg == "--market" and _i + 1 < len(sys.argv):
        _market = sys.argv[_i + 1]
        break
os.environ["FCD_MARKET"] = _market

# ======================================================================
# Normal imports (after env vars are set)
# ======================================================================
import argparse
import subprocess
import time
from pathlib import Path

# Import config AFTER env vars are in place.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402  (must be after env-var block)

PHASE_ORDER = [
    "pipeline",
    "features",
    "label_comparison",
    "models_ml",
    "models_dl",
    "significance",
    "interpretability",
    "evaluation",
    "robustness",
    "sensitivity",
    "walk_forward",
    "deployment",
    "operating_points",
    "final",
]

# Map phase name -> importable module (or script path for 'final')
PHASE_MODULE = {
    "pipeline":          "src.pipeline_runner",
    "features":          "src.features",
    "label_comparison":  "src.label_comparison",
    "models_ml":         "src.models_ml",
    "models_dl":         "src.models_dl",
    "significance":      "src.significance",
    "interpretability":  "src.interpretability",
    "evaluation":        "src.evaluation",
    "robustness":        "src.robustness",
    "sensitivity":       "src.sensitivity",
    "walk_forward":      "src.walk_forward",
    "deployment":        "src.deployment",
    "operating_points":  "src.operating_points",
    "final":             None,  # run as script, see _run_phase
}


def _elapsed(t0: float) -> str:
    s = int(time.time() - t0)
    return f"{s // 60}m {s % 60}s"


def _run_phase(name: str) -> None:
    """Run one phase in a fresh subprocess.

    The subprocess inherits FCD_MODE and all thread-limit env vars set
    above.  On non-zero exit the error output is already on stderr; we
    re-raise so the caller can stop the run.

    Parameters
    ----------
    name : str
        Phase name from PHASE_ORDER.
    """
    t0 = time.time()
    sep = "=" * 60
    print(f"\n{sep}\nSTARTING PHASE: {name.upper()}\n{sep}", flush=True)

    env = os.environ.copy()  # inherited by subprocess

    if name == "final":
        script = str(config.PROJECT_ROOT / "make_tables.py")
        cmd = [sys.executable, script]
    else:
        cmd = [sys.executable, "-m", PHASE_MODULE[name]]

    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        raise RuntimeError(
            f"Phase '{name}' failed with exit code {result.returncode}. "
            "Fix the error above and re-run."
        )

    print(f"Phase {name.upper()} finished in {_elapsed(t0)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Flash-crash detection pipeline — revision-2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python run_all.py --test\n"
            "  python run_all.py --test --only pipeline\n"
            "  python run_all.py --test --from features\n"
            "  python run_all.py\n"
        ),
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help=(
            "Test mode: use last 20%% of real data, small budgets. "
            "Outputs go to data/processed/test/ and outputs/test/. "
            "NEVER use these numbers in the paper."
        ),
    )
    parser.add_argument(
        "--only",
        metavar="PHASE",
        choices=PHASE_ORDER,
        default=None,
        help="Run only this one phase and exit.",
    )
    parser.add_argument(
        "--from",
        dest="from_phase",
        metavar="PHASE",
        choices=PHASE_ORDER,
        default=None,
        help="Start from PHASE and run all subsequent phases.",
    )
    parser.add_argument(
        "--market",
        choices=["EURUSD", "ETHUSD"],
        default="EURUSD",
        help="Market to process (EURUSD or ETHUSD). ETHUSD only runs pipeline, features, label_comparison.",
    )
    args = parser.parse_args()

    if args.only and args.from_phase:
        parser.error("--only and --from are mutually exclusive.")

    mode_label = "TEST" if args.test else "FULL"
    print(
        f"\nrun_all.py  |  mode={mode_label}  |  market={_market}  |  "
        f"FCD_MODE={os.environ['FCD_MODE']}  |  "
        f"threads={_threads}  |  N_JOBS={config.N_JOBS}",
        flush=True,
    )
    print(f"  PROCESSED_DATA_DIR : {config.PROCESSED_DATA_DIR}", flush=True)
    print(f"  OUTPUTS_DIR        : {config.OUTPUTS_DIR}", flush=True)

    # Determine phases to run
    if args.only:
        phases = [args.only]
    elif args.from_phase:
        start = PHASE_ORDER.index(args.from_phase)
        phases = PHASE_ORDER[start:]
    else:
        phases = list(PHASE_ORDER)

    # ETHUSD: only pipeline, features, label_comparison are supported
    _ethusd_phases = {"pipeline", "features", "label_comparison"}
    if _market == "ETHUSD":
        disallowed = [p for p in phases if p not in _ethusd_phases]
        if disallowed:
            import warnings
            warnings.warn(
                f"ETHUSD mode: skipping phases not supported for a second market: "
                f"{disallowed}",
                stacklevel=2,
            )
        phases = [p for p in phases if p in _ethusd_phases]
        if not phases:
            print("ETHUSD: no supported phases to run.", flush=True)
            return

    t_total = time.time()
    for phase in phases:
        _run_phase(phase)

    sep = "=" * 60
    print(f"\n{sep}\nALL PHASES COMPLETE in {_elapsed(t_total)}", flush=True)
    print(f"Outputs: {config.OUTPUTS_DIR}\n{sep}", flush=True)


if __name__ == "__main__":
    main()
