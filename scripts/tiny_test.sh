#!/usr/bin/env bash
# scripts/tiny_test.sh — end-to-end code-path test for FCD_MODE=tiny
#
# A phase is PASS only if:
#   1. run_all.py --only <phase> exits 0, AND
#   2. all expected output files for that phase exist.
#
# On failure the run_all.py log (which embeds the last 30 lines of the
# subprocess log) is printed and kept at results/revision_tiny/<MARKET>/logs/.
#
# Continues after failures; prints a summary table; exits 1 if any FAIL.
# Target: full chain < 20 min, peak RSS < 500 MB.
#
# Usage:
#   bash scripts/tiny_test.sh
#   PYTHON=python3.11 bash scripts/tiny_test.sh

PYTHON="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

PHASES=(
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
    market_transfer
    final
)

MARKETS=(EURUSD ETHUSD)

# ── ANSI colours ──────────────────────────────────────────────────────────────
if [ -t 1 ]; then
    RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'
    YELLOW='\033[0;33m'; RESET='\033[0m'
else
    RED=''; GREEN=''; CYAN=''; YELLOW=''; RESET=''
fi

# ── Expected output check ─────────────────────────────────────────────────────
# Returns 0 (ok) or 1 (missing); prints missing paths.
# Suffix: _TINY in tiny mode.
check_outputs() {
    local market="$1" phase="$2"
    local res_dir="$ROOT/results/revision_tiny/$market"
    local oof_dir="$res_dir/oof"
    local exp_dir="$res_dir/experiments"
    local tab_dir="$res_dir/tables"
    local ok=0

    check_file() {
        if [ ! -f "$1" ]; then
            printf '  %sMISSING%s %s\n' "$YELLOW" "$RESET" "$1"
            ok=1
        fi
    }

    case "$phase" in
        models_dl)
            check_file "$oof_dir/oof_rnn_A1.parquet"
            check_file "$oof_dir/oof_lstm_A1.parquet"
            check_file "$oof_dir/oof_gru_A1.parquet"
            check_file "$oof_dir/oof_transformer_A1.parquet"
            check_file "$oof_dir/oof_tcn_A1.parquet"
            ;;
        label_experiments)
            check_file "$exp_dir/e1_e3_summary.csv"
            check_file "$exp_dir/e4_summary.csv"
            # Check e1_e3_summary has non-NaN pr_auc_ystar
            if [ -f "$exp_dir/e1_e3_summary.csv" ]; then
                nan_count=$("$PYTHON" -c "
import pandas as pd, sys
df = pd.read_csv('$exp_dir/e1_e3_summary.csv')
if 'pr_auc_ystar' in df.columns:
    print(df['pr_auc_ystar'].isna().all())
else:
    print('MISSING')
" 2>/dev/null)
                if [ "$nan_count" = "True" ] || [ "$nan_count" = "MISSING" ]; then
                    printf '  %sBAD%s pr_auc_ystar all-NaN or missing in %s\n' "$YELLOW" "$RESET" "$exp_dir/e1_e3_summary.csv"
                    ok=1
                fi
            fi
            # Check FAILURES.csv is empty
            failures_csv="$res_dir/FAILURES.csv"
            if [ -f "$failures_csv" ]; then
                fail_count=$(tail -n +2 "$failures_csv" | wc -l | tr -d ' ')
                if [ "$fail_count" -gt 0 ]; then
                    printf '  %sBAD%s FAILURES.csv has %s entries\n' "$YELLOW" "$RESET" "$fail_count"
                    ok=1
                fi
            fi
            ;;
        walk_forward)
            check_file "$tab_dir/e7_monthly_metrics_TINY.csv"
            ;;
        market_transfer)
            check_file "$tab_dir/e10_market_transfer_TINY.csv"
            # Check DL rows exist
            if [ -f "$tab_dir/e10_market_transfer_TINY.csv" ]; then
                dl_rows=$("$PYTHON" -c "
import pandas as pd
df = pd.read_csv('$tab_dir/e10_market_transfer_TINY.csv')
dl = df[df['model'].isin(['gru'])] if 'model' in df.columns else pd.DataFrame()
print(len(dl))
" 2>/dev/null)
                if [ "$dl_rows" = "0" ] || [ -z "$dl_rows" ]; then
                    printf '  %sBAD%s no GRU rows in e10_market_transfer_TINY.csv\n' "$YELLOW" "$RESET"
                    ok=1
                fi
            fi
            ;;
        final)
            check_file "$tab_dir/table1_dataset_summary_TINY.csv"
            ;;
        # No extra output checks for phases below — rc==0 is sufficient
        pipeline|features|models_ml|evaluation|robustness|interpretability|significance)
            ;;
    esac
    return $ok
}

# ── Result accumulation ───────────────────────────────────────────────────────
SUMMARY_FILE="$(mktemp)"

run_phase() {
    local market="$1" phase="$2"
    local res_dir="$ROOT/results/revision_tiny/$market"
    local logs_dir="$res_dir/logs"
    mkdir -p "$logs_dir"

    printf '\n%s──────────────────────────────────────────────────────────%s\n' \
        "$CYAN" "$RESET"
    printf '%s  FCD_MODE=tiny  MARKET=%-7s  PHASE=%s%s\n' \
        "$CYAN" "$market" "$phase" "$RESET"
    printf '%s──────────────────────────────────────────────────────────%s\n' \
        "$CYAN" "$RESET"

    # run_all.py's own logging (phase start/end + embedded subprocess tail)
    local runlog="$logs_dir/run_all_${phase}.log"
    local start_ts rc elapsed

    start_ts=$(date +%s)

    FCD_MODE=tiny FCD_MARKET="$market" \
        "$PYTHON" "$ROOT/run_all.py" --only "$phase" \
        >"$runlog" 2>&1
    rc=$?

    elapsed=$(( $(date +%s) - start_ts ))

    # Check expected outputs even on rc==0
    local outputs_ok=0
    check_outputs "$market" "$phase" || outputs_ok=1

    if [ "$rc" -eq 0 ] && [ "$outputs_ok" -eq 0 ]; then
        printf '%sPASS%s  %s / %s  (%ds)\n' "$GREEN" "$RESET" "$phase" "$market" "$elapsed"
        printf 'PASS|%s|%s|%d\n' "$market" "$phase" "$elapsed" >> "$SUMMARY_FILE"
    else
        local reason=""
        [ "$rc" -ne 0 ]       && reason="rc=$rc"
        [ "$outputs_ok" -ne 0 ] && reason="${reason:+$reason, }missing outputs"
        printf '%sFAIL%s  %s / %s  (%ds, %s)\n' \
            "$RED" "$RESET" "$phase" "$market" "$elapsed" "$reason"
        printf 'FAIL|%s|%s|%d\n' "$market" "$phase" "$elapsed" >> "$SUMMARY_FILE"
        printf '  %s--- run_all.py log: %s ---%s\n' "$RED" "$runlog" "$RESET"
        tail -30 "$runlog" | sed 's/^/  | /'
        # Also show the subprocess phase log if it exists
        local phase_log="$logs_dir/phase_${phase}.log"
        if [ -f "$phase_log" ]; then
            printf '  %s--- subprocess log: %s ---%s\n' "$RED" "$phase_log" "$RESET"
            tail -20 "$phase_log" | sed 's/^/  | /'
        fi
    fi
    # Logs are kept (not deleted) for post-mortem inspection
}

# ── Main loop ─────────────────────────────────────────────────────────────────
TOTAL_START=$(date +%s)

for market in "${MARKETS[@]}"; do
    printf '\n%s════════════════════════════════════════════════════════════%s\n' \
        "$CYAN" "$RESET"
    printf '%s  MARKET: %s%s\n' "$CYAN" "$market" "$RESET"
    printf '%s════════════════════════════════════════════════════════════%s\n' \
        "$CYAN" "$RESET"

    for phase in "${PHASES[@]}"; do
        (run_phase "$market" "$phase") || true
    done
done

TOTAL_ELAPSED=$(( $(date +%s) - TOTAL_START ))

# ── Summary table ─────────────────────────────────────────────────────────────
printf '\n%s════════════════════════════════════════════════════════════%s\n' \
    "$CYAN" "$RESET"
printf '%s  SUMMARY — FCD_MODE=tiny   total elapsed: %ds%s\n' \
    "$CYAN" "$TOTAL_ELAPSED" "$RESET"
printf '%s════════════════════════════════════════════════════════════%s\n' \
    "$CYAN" "$RESET"
printf '%-24s  %-12s  %-12s\n' "PHASE" "EURUSD" "ETHUSD"
printf '%-24s  %-12s  %-12s\n' "-----" "------" "------"

for phase in "${PHASES[@]}"; do
    eu_line=$(grep  "^[A-Z]*|EURUSD|${phase}|" "$SUMMARY_FILE" 2>/dev/null | tail -1)
    eth_line=$(grep "^[A-Z]*|ETHUSD|${phase}|" "$SUMMARY_FILE" 2>/dev/null | tail -1)

    eu_result="${eu_line%%|*}";  eu_result="${eu_result:-SKIP}"
    eth_result="${eth_line%%|*}"; eth_result="${eth_result:-SKIP}"
    eu_elapsed=$(echo  "$eu_line"  | cut -d'|' -f4)
    eth_elapsed=$(echo "$eth_line" | cut -d'|' -f4)

    case "$eu_result" in
        PASS) eu_disp="${GREEN}PASS${RESET}" ;;
        FAIL) eu_disp="${RED}FAIL${RESET}"   ;;
        *)    eu_disp="SKIP" ;;
    esac
    case "$eth_result" in
        PASS) eth_disp="${GREEN}PASS${RESET}" ;;
        FAIL) eth_disp="${RED}FAIL${RESET}"   ;;
        *)    eth_disp="SKIP" ;;
    esac

    eu_tag="${eu_elapsed:+(${eu_elapsed}s)}"
    eth_tag="${eth_elapsed:+(${eth_elapsed}s)}"

    printf '%-24s  ' "$phase"
    printf "${eu_disp} %-8s  " "$eu_tag"
    printf "${eth_disp} %-8s\n"  "$eth_tag"
done

# Count manually (grep -c exits 1 on no matches, breaking arithmetic)
n_pass=0; n_fail=0
while IFS='|' read -r result _rest; do
    case "$result" in
        PASS) n_pass=$(( n_pass + 1 ));;
        FAIL) n_fail=$(( n_fail + 1 ));;
    esac
done < "$SUMMARY_FILE"
n_total=$(( n_pass + n_fail ))
rm -f "$SUMMARY_FILE"

printf '\n'
printf 'Passed: %d / %d   Failed: %d   Total: %ds\n' \
    "$n_pass" "$n_total" "$n_fail" "$TOTAL_ELAPSED"
printf '\n'
if [ "$n_fail" -eq 0 ]; then
    printf '%sAll phases PASSED.%s\n' "$GREEN" "$RESET"
    exit 0
else
    printf '%s%d phase(s) FAILED.%s\n' "$RED" "$n_fail" "$RESET"
    exit 1
fi
