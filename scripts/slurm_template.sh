#!/usr/bin/env bash
# scripts/slurm_template.sh — SLURM job script template for HPC cluster
#
# ADVISOR: fill in the placeholders marked <...> before submitting.
# All other settings have been pre-filled based on expected runtimes.
#
# Submit:     sbatch scripts/slurm_template.sh
# Check:      squeue -u $USER
# Logs:       slurm_fcd_<JOBID>.out  and  slurm_fcd_<JOBID>.err
#
# For a plain GPU server (no SLURM), use the "plain GPU server" section
# at the bottom of this file instead.

# ── SLURM directives ─────────────────────────────────────────────────────────
#SBATCH --job-name=flash_crash_detection
#SBATCH --partition=<PARTITION>          # e.g. gpu, gpu-long, a100, v100
#SBATCH --gres=gpu:<GPU_TYPE>:1          # e.g. gpu:a100:1  or  gpu:v100:1
#SBATCH --cpus-per-task=<N_CPUS>        # e.g. 8  (used by LightGBM/XGBoost/RF)
#SBATCH --mem=<MEMORY>                  # e.g. 64G  (full dataset needs ~32 GB)
#SBATCH --time=<TIME_LIMIT>             # e.g. 20:00:00 for 20 hours
#SBATCH --output=slurm_fcd_%j.out
#SBATCH --error=slurm_fcd_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=<YOUR_EMAIL>

# ── Environment setup ─────────────────────────────────────────────────────────
# Activate your conda / venv environment:
# conda activate <YOUR_ENV>
# or:
# source <VENV_DIR>/bin/activate

# Move to the project root (assumes the repo was cloned here):
cd "$SLURM_SUBMIT_DIR"
# or:
# cd /path/to/flash-crash-detection

PYTHON="${PYTHON:-python}"

# Verify environment before starting
echo "== Environment check =="
"$PYTHON" check_env.py || { echo "check_env FAILED — aborting"; exit 1; }

# ── Optional: smoke test first (fast, < 10 min) ───────────────────────────────
# Uncomment to run the smoke test before the full run.
# bash scripts/hpc_smoke.sh || { echo "Smoke test FAILED — aborting full run"; exit 1; }

# ── Full run ──────────────────────────────────────────────────────────────────
echo "== Starting full run =="
bash scripts/run_full.sh
EXIT_CODE=$?

echo "== run_full.sh exit code: $EXIT_CODE =="

# ── Pack results (no data, no raw CSVs) ──────────────────────────────────────
if [ $EXIT_CODE -eq 0 ] || [ -d "results/revision_full" ]; then
    ZIPNAME="results_revision_full_$(date +%Y%m%d_%H%M%S).zip"
    zip -r "$ZIPNAME" results/revision_full/ \
        --exclude "*.pyc" --exclude "__pycache__/*"
    echo "Results packed -> $ZIPNAME"
    echo "Send back ONLY this zip file (no data/ folder)."
fi

exit $EXIT_CODE


# ======================================================================
# PLAIN GPU SERVER (no SLURM)
# ======================================================================
# If your HPC uses a plain GPU server without SLURM job scheduling,
# run these commands directly in your terminal:
#
# cd /path/to/flash-crash-detection
# conda activate <YOUR_ENV>         # or: source <VENV>/bin/activate
# python check_env.py               # verify environment
# bash scripts/hpc_smoke.sh         # smoke test (~10 min)
# bash scripts/run_full.sh          # full run (~12–16 h)
#
# To run in the background and keep running after logout:
# nohup bash scripts/run_full.sh > run_full_nohup.log 2>&1 &
# echo "PID: $!"
#
# Monitor progress:
# tail -f results/revision_full/EURUSD/logs/step_a_pipeline.log
# tail -f run_full_nohup.log
