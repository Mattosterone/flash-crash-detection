#!/usr/bin/env bash
# scripts/hpc_smoke.sh — Smoke-test the HPC environment before a full run
#
# Runs every phase via run_all.py --only <phase> in SMOKE_MODE (default: tiny).
# "tiny" uses minimal budgets (2 folds, 5 trees, 2 epochs) for a fast code-path
# check.  Use SMOKE_MODE=light on HPC nodes where tiny budgets are too small.
#
# Usage:
#   bash scripts/hpc_smoke.sh                    # FCD_MODE=tiny  (local / CI)
#   SMOKE_MODE=light bash scripts/hpc_smoke.sh   # FCD_MODE=light (HPC)
#   PYTHON=python3.11 bash scripts/hpc_smoke.sh
#
# All outputs land under results/revision_${SMOKE_MODE}/.
# DONE markers use a separate done_smoke directory so they never clash
# with a real full run.
#
# If any step fails the script exits non-zero so CI / SLURM job-dependency
# chains can catch it.
#
# After a successful smoke test, run the full job:
#   bash scripts/run_full.sh

set -uo pipefail

PYTHON="${PYTHON:-python}"
SMOKE_MODE="${SMOKE_MODE:-tiny}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EURUSD_DONE_DIR="$ROOT/results/revision_${SMOKE_MODE}/EURUSD/logs/done_smoke"
mkdir -p "$EURUSD_DONE_DIR"
EURUSD_LOG_DIR="$ROOT/results/revision_${SMOKE_MODE}/EURUSD/logs"
mkdir -p "$EURUSD_LOG_DIR"
ETHUSD_DONE_DIR="$ROOT/results/revision_${SMOKE_MODE}/ETHUSD/logs/done_smoke"
mkdir -p "$ETHUSD_DONE_DIR"
ETHUSD_LOG_DIR="$ROOT/results/revision_${SMOKE_MODE}/ETHUSD/logs"
mkdir -p "$ETHUSD_LOG_DIR"

if [ -t 1 ]; then
    RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'
    YELLOW='\033[0;33m'; RESET='\033[0m'
else
    RED=''; GREEN=''; CYAN=''; YELLOW=''; RESET=''
fi

START_TOTAL=$(date +%s)
N_FAIL=0

run_step() {
    local name="$1"
    local done_dir="$2"
    local logfile="$3"
    shift 3
    local marker="$done_dir/${name}.done"

    if [ -f "$marker" ]; then
        echo -e "${CYAN}[SKIP]${RESET}  $name"
        return 0
    fi

    local t0
    t0=$(date +%s)
    echo -e "${CYAN}[RUN]${RESET}   $name …"
    echo "=== $name started $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >> "$logfile"

    if "$@" >> "$logfile" 2>&1; then
        local elapsed=$(( $(date +%s) - t0 ))
        touch "$marker"
        echo -e "${GREEN}[DONE]${RESET}  $name  (${elapsed}s)"
        echo "=== $name DONE in ${elapsed}s ===" >> "$logfile"
        return 0
    else
        local rc=$?
        local elapsed=$(( $(date +%s) - t0 ))
        echo -e "${RED}[FAIL]${RESET}  $name  (rc=$rc, ${elapsed}s)"
        echo "=== $name FAILED rc=$rc in ${elapsed}s ===" >> "$logfile"
        tail -30 "$logfile"
        return 1
    fi
}

echo ""
echo "======================================================================"
echo "  Flash Crash Detection — HPC Smoke Test (FCD_MODE=${SMOKE_MODE})"
echo "  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "======================================================================"
echo "  Python:     $($PYTHON --version 2>&1)"
echo "  ROOT:       $ROOT"
echo "  SMOKE_MODE: ${SMOKE_MODE}   (override: SMOKE_MODE=light bash $0)"
echo "  Outputs:    results/revision_${SMOKE_MODE}/"
echo "======================================================================"
echo ""

# ── Step 0: Environment check ─────────────────────────────────────────────────
run_step "check_env" "$EURUSD_DONE_DIR" "$EURUSD_LOG_DIR/smoke_check_env.log" \
    "$PYTHON" check_env.py \
    || N_FAIL=$((N_FAIL + 1))

# ── EURUSD — one step per phase ───────────────────────────────────────────────
EURUSD_PHASES=(
    pipeline
    features
    models_ml
    models_dl
    evaluation
    robustness
    label_experiments
    walk_forward
    interpretability
    significance
    final
)

for phase in "${EURUSD_PHASES[@]}"; do
    run_step "eurusd_${phase}" "$EURUSD_DONE_DIR" "$EURUSD_LOG_DIR/smoke_${phase}.log" \
        env FCD_MARKET=EURUSD FCD_MODE="${SMOKE_MODE}" \
        "$PYTHON" run_all.py --only "$phase" \
        || N_FAIL=$((N_FAIL + 1))
done

# ── ETHUSD — pipeline + features + market_transfer (E10 only) ─────────────────
ETHUSD_PHASES=(pipeline features)

for phase in "${ETHUSD_PHASES[@]}"; do
    run_step "ethusd_${phase}" "$ETHUSD_DONE_DIR" "$ETHUSD_LOG_DIR/smoke_${phase}.log" \
        env FCD_MARKET=ETHUSD FCD_MODE="${SMOKE_MODE}" \
        "$PYTHON" run_all.py --only "$phase" \
        || N_FAIL=$((N_FAIL + 1))
done

run_step "ethusd_market_transfer" "$ETHUSD_DONE_DIR" "$ETHUSD_LOG_DIR/smoke_market_transfer.log" \
    env FCD_MARKET=ETHUSD FCD_MODE="${SMOKE_MODE}" \
    "$PYTHON" run_all.py --only market_transfer \
    || N_FAIL=$((N_FAIL + 1))

# ── make_tables ───────────────────────────────────────────────────────────────
# make_tables exits rc=1 when some expected outputs are missing.
# In tiny/light smoke that is expected — only count rc≥2 as a real crash.
_mt_marker="$EURUSD_DONE_DIR/make_tables.done"
if [ -f "$_mt_marker" ]; then
    echo -e "${CYAN}[SKIP]${RESET}  make_tables"
else
    _mt_log="$EURUSD_LOG_DIR/smoke_make_tables.log"
    echo -e "${CYAN}[RUN]${RESET}   make_tables …"
    echo "=== make_tables started $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >> "$_mt_log"
    env FCD_MARKET=EURUSD FCD_MODE="${SMOKE_MODE}" \
        "$PYTHON" -m src.make_tables >> "$_mt_log" 2>&1
    _mt_rc=$?
    if [ $_mt_rc -eq 0 ]; then
        touch "$_mt_marker"
        echo -e "${GREEN}[DONE]${RESET}  make_tables"
    elif [ $_mt_rc -eq 1 ]; then
        # rc=1 = completeness check found missing files; acceptable in non-full smoke
        touch "$_mt_marker"
        echo -e "${YELLOW}[WARN]${RESET}  make_tables rc=1 — some outputs missing (expected in ${SMOKE_MODE} mode)"
    else
        echo -e "${RED}[FAIL]${RESET}  make_tables rc=${_mt_rc} — real crash, see $_mt_log"
        N_FAIL=$((N_FAIL + 1))
    fi
fi

# ── Summary ───────────────────────────────────────────────────────────────────
ELAPSED_TOTAL=$(( $(date +%s) - START_TOTAL ))
echo ""
echo "======================================================================"
echo "  Smoke test complete — elapsed: ${ELAPSED_TOTAL}s"
if [ $N_FAIL -eq 0 ]; then
    echo -e "  ${GREEN}ALL STEPS PASSED — environment OK for full run.${RESET}"
    echo "  Next: bash scripts/run_full.sh"
else
    echo -e "  ${RED}${N_FAIL} step(s) FAILED — fix before running run_full.sh${RESET}"
    echo "  Logs: $EURUSD_LOG_DIR  and  $ETHUSD_LOG_DIR"
fi

# Print FAILURES.csv for both markets
for market in EURUSD ETHUSD; do
    FAIL_CSV="$ROOT/results/revision_${SMOKE_MODE}/${market}/FAILURES.csv"
    echo ""
    if [ -f "$FAIL_CSV" ] && [ -s "$FAIL_CSV" ]; then
        echo "  FAILURES.csv (${market}):"
        cat "$FAIL_CSV"
    else
        echo "  FAILURES.csv (${market}): not found or empty"
    fi
done
echo "======================================================================"

exit $N_FAIL
