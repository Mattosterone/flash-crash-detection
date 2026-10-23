#!/usr/bin/env bash
# scripts/run_full.sh — Full HPC run for flash-crash-detection revision
#
# Every phase of run_all.py runs as its own step via --only <phase>, so each
# phase gets its own DONE marker and can be re-run independently if it fails.
#
# EURUSD phases (in order):
#   pipeline  features  models_ml  models_dl  evaluation  robustness
#   label_experiments  walk_forward  interpretability  significance  final
#
# ETHUSD phases (E10 only — do NOT run E4/walk_forward/robustness on ETHUSD):
#   pipeline  features  market_transfer
#
# make_tables runs once after both markets are done.
# No phase may run twice (DONE markers prevent it).
#
# Usage:
#   bash scripts/run_full.sh
#   PYTHON=python3.11 bash scripts/run_full.sh
#
# Resume after crash:
#   Just re-run the same command — completed steps are skipped automatically.
#
# Expected total HPC runtime: ~10–16 hours (see README_HPC.md for per-phase breakdown).

set -uo pipefail
# Note: NOT using set -e so that one failure continues to the next step.

PYTHON="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# ── Output directories ────────────────────────────────────────────────────────
EURUSD_DONE_DIR="$ROOT/results/revision_full/EURUSD/logs/done"
mkdir -p "$EURUSD_DONE_DIR"
EURUSD_LOG_DIR="$ROOT/results/revision_full/EURUSD/logs"
mkdir -p "$EURUSD_LOG_DIR"
ETHUSD_DONE_DIR="$ROOT/results/revision_full/ETHUSD/logs/done"
mkdir -p "$ETHUSD_DONE_DIR"
ETHUSD_LOG_DIR="$ROOT/results/revision_full/ETHUSD/logs"
mkdir -p "$ETHUSD_LOG_DIR"

# ── Colour helpers ────────────────────────────────────────────────────────────
if [ -t 1 ]; then
    RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'
    YELLOW='\033[0;33m'; RESET='\033[0m'
else
    RED=''; GREEN=''; CYAN=''; YELLOW=''; RESET=''
fi

# ── Timing ────────────────────────────────────────────────────────────────────
START_TOTAL=$(date +%s)

run_step() {
    # run_step STEP_NAME DONE_MARKER_DIR LOGFILE CMD...
    local name="$1"
    local done_dir="$2"
    local logfile="$3"
    shift 3
    local marker="$done_dir/${name}.done"

    if [ -f "$marker" ]; then
        echo -e "${CYAN}[SKIP]${RESET}  $name — already done (marker: $marker)"
        return 0
    fi

    local t0
    t0=$(date +%s)
    echo -e "${CYAN}[RUN]${RESET}   $name …  (log: $logfile)"
    echo "=== $name started at $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >> "$logfile"

    if "$@" >> "$logfile" 2>&1; then
        local elapsed=$(( $(date +%s) - t0 ))
        touch "$marker"
        echo -e "${GREEN}[DONE]${RESET}  $name  (${elapsed}s)"
        echo "=== $name DONE in ${elapsed}s ===" >> "$logfile"
        return 0
    else
        local rc=$?
        local elapsed=$(( $(date +%s) - t0 ))
        echo -e "${RED}[FAIL]${RESET}  $name  (rc=$rc, ${elapsed}s) — continuing"
        echo "=== $name FAILED rc=$rc in ${elapsed}s ===" >> "$logfile"
        # Echo last 30 lines of step log to terminal for quick triage
        echo "--- last 30 lines of $logfile ---"
        tail -30 "$logfile"
        echo "---"
        return 1
    fi
}

echo ""
echo "======================================================================"
echo "  Flash Crash Detection — Full HPC Run"
echo "  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "======================================================================"
echo "  Python: $($PYTHON --version 2>&1)"
echo "  ROOT:   $ROOT"
echo "======================================================================"
echo ""

N_FAIL=0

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
    run_step "eurusd_${phase}" "$EURUSD_DONE_DIR" "$EURUSD_LOG_DIR/${phase}.log" \
        env FCD_MARKET=EURUSD FCD_MODE=full \
        "$PYTHON" run_all.py --full --only "$phase" \
        || N_FAIL=$((N_FAIL + 1))
done

# ── ETHUSD — pipeline + features + market_transfer (E10 only) ─────────────────
# Do NOT run label_experiments (E4), walk_forward (E7), or robustness on ETHUSD.
ETHUSD_PHASES=(pipeline features)

for phase in "${ETHUSD_PHASES[@]}"; do
    run_step "ethusd_${phase}" "$ETHUSD_DONE_DIR" "$ETHUSD_LOG_DIR/${phase}.log" \
        env FCD_MARKET=ETHUSD FCD_MODE=full \
        "$PYTHON" run_all.py --full --only "$phase" \
        || N_FAIL=$((N_FAIL + 1))
done

run_step "ethusd_market_transfer" "$ETHUSD_DONE_DIR" "$ETHUSD_LOG_DIR/market_transfer.log" \
    env FCD_MARKET=ETHUSD FCD_MODE=full \
    "$PYTHON" run_all.py --full --only market_transfer \
    || N_FAIL=$((N_FAIL + 1))

# ── make_tables — once, after both markets ────────────────────────────────────
run_step "make_tables" "$EURUSD_DONE_DIR" "$EURUSD_LOG_DIR/make_tables.log" \
    env FCD_MARKET=EURUSD FCD_MODE=full \
    "$PYTHON" -m src.make_tables \
    || N_FAIL=$((N_FAIL + 1))

# ── Summary ───────────────────────────────────────────────────────────────────
ELAPSED_TOTAL=$(( $(date +%s) - START_TOTAL ))
echo ""
echo "======================================================================"
echo "  Run complete — elapsed: ${ELAPSED_TOTAL}s"
if [ $N_FAIL -eq 0 ]; then
    echo -e "  ${GREEN}All steps passed.${RESET}"
else
    echo -e "  ${RED}${N_FAIL} step(s) FAILED — check logs in $EURUSD_LOG_DIR and $ETHUSD_LOG_DIR${RESET}"
fi

# Print FAILURES.csv for both markets
for market in EURUSD ETHUSD; do
    FAIL_CSV="$ROOT/results/revision_full/${market}/FAILURES.csv"
    echo ""
    if [ -f "$FAIL_CSV" ] && [ -s "$FAIL_CSV" ]; then
        echo "  FAILURES.csv (${market}):"
        cat "$FAIL_CSV"
    else
        echo "  FAILURES.csv (${market}): not found or empty"
    fi
done

echo ""
echo "  Results to send back: results/revision_full/"
echo "  (zip that folder — do NOT include data/ folder)"
echo "======================================================================"

exit $N_FAIL
