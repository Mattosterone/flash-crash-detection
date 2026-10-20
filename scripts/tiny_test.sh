#!/usr/bin/env bash
# scripts/tiny_test.sh — end-to-end code-path test for FCD_MODE=tiny
#
# Runs every pipeline phase one-at-a-time for EURUSD, then ETHUSD.
# Prints PASS/FAIL per phase plus the error tail on failures.
# Continues after failures and prints a summary table at the end.
#
# Target: full chain < 20 min, peak RSS < 500 MB.
#
# Usage:
#   bash scripts/tiny_test.sh
#   PYTHON=python3.11 bash scripts/tiny_test.sh

PYTHON="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# All phases in pipeline order — same as PHASE_ORDER in run_all.py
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

# ── ANSI colours (suppress when not a terminal) ───────────────────────────────
if [ -t 1 ]; then
    RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'; RESET='\033[0m'
else
    RED=''; GREEN=''; CYAN=''; RESET=''
fi

# ── Result accumulation (portable: no associative arrays) ────────────────────
# One line per run written to a temp file: RESULT|MARKET|PHASE|ELAPSED
SUMMARY_FILE="$(mktemp)"

run_phase() {
    local market="$1" phase="$2"
    printf '\n%s──────────────────────────────────────────────────────────%s\n' \
        "$CYAN" "$RESET"
    printf '%s  FCD_MODE=tiny  MARKET=%-7s  PHASE=%s%s\n' \
        "$CYAN" "$market" "$phase" "$RESET"
    printf '%s──────────────────────────────────────────────────────────%s\n' \
        "$CYAN" "$RESET"

    local logfile start_ts rc elapsed
    logfile="$(mktemp)"
    start_ts=$(date +%s)

    FCD_MODE=tiny FCD_MARKET="$market" \
        "$PYTHON" "$ROOT/run_all.py" --only "$phase" \
        >"$logfile" 2>&1
    rc=$?

    elapsed=$(( $(date +%s) - start_ts ))

    if [ "$rc" -eq 0 ]; then
        printf '%sPASS%s  %s / %s  (%ds)\n' "$GREEN" "$RESET" "$phase" "$market" "$elapsed"
        printf 'PASS|%s|%s|%d\n' "$market" "$phase" "$elapsed" >> "$SUMMARY_FILE"
    else
        printf '%sFAIL%s  %s / %s  (%ds, rc=%d)\n' \
            "$RED" "$RESET" "$phase" "$market" "$elapsed" "$rc"
        printf 'FAIL|%s|%s|%d\n' "$market" "$phase" "$elapsed" >> "$SUMMARY_FILE"
        printf '  %s--- last 20 lines of output ---%s\n' "$RED" "$RESET"
        tail -20 "$logfile" | sed 's/^/  | /'
    fi

    rm -f "$logfile"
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
        # subshell so a crash inside run_phase never kills the outer loop
        (run_phase "$market" "$phase") || true
        # re-read last line written to SUMMARY_FILE — subshell writes to it
        # via file path which is shared with the parent (same filesystem)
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
printf '%-24s  %-10s  %-10s\n' "PHASE" "EURUSD" "ETHUSD"
printf '%-24s  %-10s  %-10s\n' "-----" "------" "------"

for phase in "${PHASES[@]}"; do
    eu_line=$(grep "^[A-Z]*|EURUSD|${phase}|" "$SUMMARY_FILE" 2>/dev/null | tail -1)
    eth_line=$(grep "^[A-Z]*|ETHUSD|${phase}|" "$SUMMARY_FILE" 2>/dev/null | tail -1)

    eu_result="${eu_line%%|*}"    # first field
    eth_result="${eth_line%%|*}"

    eu_elapsed=$(echo "$eu_line"  | cut -d'|' -f4)
    eth_elapsed=$(echo "$eth_line" | cut -d'|' -f4)

    eu_result="${eu_result:-SKIP}"
    eth_result="${eth_result:-SKIP}"

    if   [ "$eu_result"  = "PASS" ]; then eu_disp="${GREEN}PASS${RESET}"
    elif [ "$eu_result"  = "FAIL" ]; then eu_disp="${RED}FAIL${RESET}"
    else                                   eu_disp="SKIP"; fi

    if   [ "$eth_result" = "PASS" ]; then eth_disp="${GREEN}PASS${RESET}"
    elif [ "$eth_result" = "FAIL" ]; then eth_disp="${RED}FAIL${RESET}"
    else                                   eth_disp="SKIP"; fi

    eu_tag="${eu_elapsed:+${eu_elapsed}s}"
    eth_tag="${eth_elapsed:+${eth_elapsed}s}"

    printf '%-24s  ' "$phase"
    printf "${eu_disp}%-6s  " "$( [ -n "$eu_tag"  ] && echo " (${eu_tag})"  || echo "" )"
    printf "${eth_disp}%-6s\n" "$( [ -n "$eth_tag" ] && echo " (${eth_tag})" || echo "" )"
done

# grep -c always prints the count (even 0) then exits 1 on no matches,
# so "|| echo 0" would double-print and break arithmetic.  Count manually.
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
