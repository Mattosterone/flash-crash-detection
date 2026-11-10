# REVISION PLAN V2 — Restart from the Submitted Code

Paper: "Adaptive Event Labeling for Downside Stress Detection in High-Frequency EUR/USD Data" (ESWA-S-26-24318, rejected)
Date: 2026-11-10
Starting point: git tag `v1-submitted` (commit `91e2119`), new branch `revision-2`
The old branch `revision-1` is archived and is NOT reused. Every change in this plan is made again, step by step, so you can follow and check each one.

This file has four parts:
- **Part A** — What was actually submitted (verified against the code and the PDF)
- **Part B** — Ground rules for Claude Code (real data only, no invented numbers)
- **Part C** — Sessions with copy-paste prompts and pass/fail checks
- **Part D** — Writing plan

---

## How to use this file

1. Put this file in the project root as `REVISION_PLAN_V2.md` (Session 0 commits it).
2. One session at a time. Start each session with `/clear`, then paste the prompt.
3. Large sessions are split into numbered tasks. Paste one task, review the diff, run the check, commit. Then the next task.
4. Only move on when every check in the session's "Checks" list passes.
5. Two run modes, one command each:
   - `python run_all.py --test` — real data, last 20% of the time range, smaller training budgets. For finding bugs. Numbers are NOT for the paper.
   - `python run_all.py` — real data, 100%. For the paper. This is what your advisor runs.

---

# PART A — What was actually submitted

These facts come from `v1-submitted:config.py`, `data/processed` files of that run, and the PDF. The old plan's Part A described an earlier run (`results_1`: m=2.0, PT=1.5, SL=1.0, GRU ROC 0.706). That run is NOT the paper.

## A.1 Configuration that produced the paper

| Parameter | Value in code (used) | Value written in the paper |
|---|---|---|
| CUSUM multiplier m | **3.0** → 170,846 events (7.74% of bars) | 2.0 ❌ |
| Standard TBM PT / SL | 5.0σ / 5.0σ | 5.0 / 5.0 ✅ |
| Horizon H | 60 bars | 60 ✅ |
| Adaptive λ (low / normal / high) | **0.4 / 1.0 / 0.2** (barriers 2.0σ / 5.0σ / 1.0σ) | 0.75 / 1.00 / 1.25 ❌ |
| Volatility-rank window | **100 bars** | 1,440 bars ❌ |
| q_low / q_high | 0.25 / 0.75 | 0.25 / 0.75 ✅ |
| RNN input | last 20 CUSUM **events** | "20 bars" ❌ |

Note: with λ = 0.4/1.0/0.2 the high-volatility regime gets the NARROWEST barrier, the opposite of the reasoning written in Section 4.5.

## A.2 Results reported in the paper

| Item | Value |
|---|---|
| Best model | GRU: ROC-AUC 0.6184, PR-AUC 0.5256, MCC 0.174 (XGBoost PR-AUC only 0.0033 lower) |
| Positive rate | adaptive 42.3% vs standard 30.3% |
| Adaptive vs standard (mean of 3 tree models) | PR-AUC 0.518 vs 0.386; ROC-AUC 0.613 vs 0.618 |
| Leakage (KFold − purged) | ≤ 0.002 on every metric |

The adaptive "gain" is mostly a base-rate effect: F1 of the adaptive models (0.596) ≈ F1 of predicting every event positive (0.595); PR-AUC ÷ prevalence is 1.22 (adaptive) vs 1.27 (standard).

## A.3 Code problems in `v1-submitted` (must be fixed in Session 1)

| # | Problem | Where |
|---|---|---|
| 1 | Adaptive λ is hidden as `TBM_ADAPTIVE_PT_*_VOL / TBM_PROFIT_TAKING`; SL settings unused | `config.py`, `labeling.py`, `pipeline_runner.py` |
| 2 | Table 6 DL rows are hardcoded (`np.linspace(1.0, 0.1)` and a fixed feature list) — not real IG | `generate_remaining.py` ~lines 188–200 |
| 3 | Figure 8 IG computed from LSTM on the last 500 events only; `interpretability.py` is never run by `run_all.py` | `generate_remaining.py` ~436–520 |
| 4 | Text "m=2.0" hardcoded in Table 1 | `generate_remaining.py` lines 87, 621 |
| 5 | Classification threshold chosen on in-sample training predictions | `models_ml.py`, `models_dl.py`, `robustness.py` |
| 6 | DL test context taken from the end of the dataset; sequences can cross the purged gap | `models_dl.py` ~600–665 |
| 7 | Robustness relabels with standard TBM while the baseline row is adaptive; 3 folds | `robustness.py` |
| 8 | "Standard KFold" in the leakage test is time-ordered, not shuffled | `evaluation.py` ~331 |
| 9 | Nested parallelism (`RandomizedSearchCV n_jobs=-1` × model `n_jobs=-1`) — this crashed the 8 GB Mac | `models_ml.py`, `config.py` |
| 10 | Events before a data gap > 60 min get an empty path → horizon 0 | `labeling.py` |
| 11 | No out-of-fold predictions saved, so no later analysis is possible without retraining | all model modules |

## A.4 Reviewer comments (24) → where they are handled

| Reviewer item | Session |
|---|---|
| R5.7, R5.8 class-distribution confound / controlled comparison | S3 |
| R5.6 ablation, R5.3 same λ for both barriers | S3, S4 |
| R5.4, R5.5, R5.9, R3.4 sensitivity of m, q, λ, window, configs | S4 |
| R3.3 Transformer baseline | S2 |
| R2.1 why GRU is best | S2 (significance test) |
| R5.10 walk-forward + additional market | S5 |
| R3.5 deployment, drift, retraining | S5 |
| R3.2 how features contribute | S6 |
| R3.6, R3.7 metric priority, false alarms, monitoring tool | S7 |
| R1.1, R2.2–2.4, R3.1, R3.8, R3.9, R5.1, R5.2 | Part D (writing only) |

---

# PART B — Ground rules for Claude Code (already included in CLAUDE.md, section 2)

```text
## REVISION-2 RULES (non-negotiable)
1. REAL DATA ONLY. Never create synthetic, random, simulated or placeholder data — not in src/, not in tests/, not in notebooks. Tests use small slices of the real files in data/raw/.
2. NO INVENTED NUMBERS. Every value in a table, figure or log comes from a computation on real data in this run. Never hardcode a result, a feature ranking, a metric or a descriptive string such as "m=2.0"; read it from config or from the computed output.
3. FAIL LOUDLY. If something cannot be computed (missing file, missing package, empty group, NaN metric), raise an error with a clear message. No silent try/except, no fallback values, no placeholder figures.
4. NO OUTCOME TARGETS. Never tune, re-run or change settings to make a result look better (e.g. "adaptive must beat standard"). Checks only test that the code is correct, never what the result should be.
5. ONE SOURCE OF TRUTH. All parameters live in config.py. Every run writes outputs/<mode>/manifest.json with the git commit, the full config and data row counts.
6. TWO MODES ONLY: `python run_all.py --test` (last 20% of real data, small budgets, outputs/test/) and `python run_all.py` (100%, outputs/full/). The modes never write into each other's folders.
7. LOCAL, PLAIN PYTHON. No bash scripts, no HPC/SLURM files, no new dependencies beyond requirements.txt. Must run on macOS and Windows (pathlib everywhere; open files with encoding="utf-8").
8. ONE LEVEL OF PARALLELISM. Models use n_jobs=config.N_JOBS; search/CV wrappers use n_jobs=1. Test mode N_JOBS=2.
9. LEAKAGE RULES from the original CLAUDE.md still apply (scaler, threshold, tuning inside each fold; purge + embargo; past-only features).
10. Show me the diff and the check results before every commit. One task = one commit.
```

---

# PART C — Sessions

## Decision to confirm with your advisor before Session 1

**Primary adaptive rule = the rule the paper describes**: λ = 0.75 / 1.00 / 1.25, q = 0.25 / 0.75, rank window = 1,440 bars, PT = SL = 5.0σ, H = 60, CUSUM m = 3.0.
- This makes Section 4.5 true as written; only the m value in the text needs correcting (2.0 → 3.0).
- The as-submitted rule (λ = 0.4 / 1.0 / 0.2, window 100) is kept as a named variant so the response letter can show both honestly.
- All headline numbers will change. That is expected and must be stated in the cover letter.

If the advisor prefers the as-submitted rule as primary, swap the two in `config.py` — nothing else changes.

---

## SESSION 0 — Restart from the submitted code (≈ 1 hour)

```text
We are restarting the revision from the submitted version. Do exactly these steps and show me the result of each.

1. The files shown as deleted on branch revision-1 (README_HPC.md, check_env.py, requirements_lock.txt, run_paper.py, revision/*, scripts/*) were removed on purpose and do not exist in v1-submitted. Do NOT restore or commit them. Run:
   git switch -c revision-2 v1-submitted
   Confirm `git status` then shows only untracked files (REVISION_PLAN.md, .vscode/). Do not delete or modify branch revision-1.
2. Move old generated folders out of the way (they are git-ignored): rename data/processed -> data/_archive_processed_revision1 and results -> _archive_results_revision1. Do not delete them. Keep data/raw/ and data/processed_submitted_v1/ (the intermediates of the submitted run) untouched; the submitted tables are in _archive_results_revision1/submitted_v1/.
3. Commit REVISION_PLAN_V2.md (already in the project root).
4. CLAUDE.md (git-ignored) has already been rewritten for revision-2 (old version in doc/CLAUDE_revision1_backup.md). Read it; do not change it except to add a row to its progress log at the end of each task.
5. Test mode (replaces LIGHTWEIGHT_MODE):
   - config.py: RUN_MODE is set from the command line (run_all.py --test -> "test", otherwise "full") through an environment variable read in config.py before anything else imports config. TEST_DATA_FRACTION = 0.20: in test mode data_prep loads only the LAST 20% of rows of data/raw/EURUSD_1.csv (contiguous, time-ordered; log the first and last timestamp and the row count).
   - Output folders: data/processed/<mode>/ and outputs/<mode>/{tables,figures,predictions,logs}/. Remove every other use of LIGHTWEIGHT_MODE and SAMPLE_ROWS; replace with RUN_MODE.
   - Test-mode budgets in one dict TEST_BUDGET: tuning n_iter=3, DL max_epochs=3, SHAP/IG sample=1000, bootstrap=200. Full mode uses the normal values.
   - DL device: always "cpu" in test mode (on an 8 GB Mac the MPS GPU shares RAM); full mode auto-selects CUDA > MPS > CPU.
6. Fix the nested parallelism (Part A.3 #9): N_JOBS = 2 in test mode, -1 in full mode; models use N_JOBS; RandomizedSearchCV and any CV wrapper use n_jobs=1. At the very top of run_all.py set OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS / VECLIB_MAXIMUM_THREADS to N_JOBS before importing numpy, sklearn, lightgbm, xgboost or torch.
7. run_all.py runs each phase in its own subprocess (sys.executable -m <module>) so memory is released between phases; a failed phase stops the run with its error shown (no silent continue). Add --only <phase> and --from <phase>.
8. All file writes use encoding="utf-8".
Do not change any modelling, labeling or evaluation logic in this session.
Then run: python run_all.py --test --only pipeline and python run_all.py --test --only features. Report row counts, date range, number of CUSUM events and positive rates.
```

**Checks**
- [ ] `git branch` shows `revision-2` checked out; `revision-1` still exists.
- [ ] Test mode loads ≈ 441,519 rows (20% of 2,207,595 raw rows), dates ≈ 2024-02 → 2025-03.
- [ ] Nothing written outside `data/processed/test/` and `outputs/test/`.
- [ ] `grep -rn "LIGHTWEIGHT_MODE\|SAMPLE_ROWS" src run_all.py config.py` returns nothing.
- [ ] Activity Monitor: memory stays well below the limit; no freeze.

---

## SESSION 1 — Correctness fixes (≈ 3–4 hours, 6 tasks)

Paste one task at a time.

```text
Task 1.1 — Explicit adaptive parameters.
Replace TBM_ADAPTIVE_PT_LOW_VOL / PT_HIGH_VOL / SL_LOW_VOL / SL_HIGH_VOL / VOL_LOOKBACK / VOL_PERCENTILE with:
  ADAPTIVE_LAMBDA = {"low": 0.75, "normal": 1.00, "high": 1.25}   # primary rule (as described in the paper)
  ADAPTIVE_Q = (0.25, 0.75)
  ADAPTIVE_RANK_WINDOW = 1440
  ADAPTIVE_SCALE = "both"            # "both" | "lower_only"
apply_adaptive_tbm takes these as explicit arguments (no derived factors). Log regime shares, positive rate and barrier-type shares.
Also fix Part A.3 #10: skip events whose forward path is empty and log how many.
Test (real data): tests/test_labeling.py using the first 50,000 rows of data/raw/EURUSD_1.csv:
  (a) with lambda = {low: 0.4, normal: 1.0, high: 0.2}, window 100, the labels equal those of the v1-submitted function on the same slice, compared on the events both versions keep (save the old logic from `git show v1-submitted:src/labeling.py` as tests/_v1_labeling_ref.py);
  (b) the volatility regime at time t does not change when bars after t are removed (the rank uses past data only);
  (c) lambda = 1.0 in every regime gives exactly the standard TBM labels.
```

```text
Task 1.2 — Save out-of-fold predictions everywhere.
Every model evaluation (ML, DL, robustness, leakage) saves outputs/<mode>/predictions/<experiment>_<model>.parquet with columns:
event_time, fold, y_true, y_prob, threshold, model, experiment, labeling.
Each event appears once per model per experiment. Tables are then computed from these files (Task 1.6).
```

```text
Task 1.3 — Threshold without in-sample bias (Part A.3 #5).
Trees: choose the F1-optimal threshold on out-of-fold predictions of an inner 3-fold PurgedEmbargoKFold inside the training fold.
DL: choose it on the existing validation split predictions, never on training predictions.
Keep threshold-free metrics (ROC-AUC, PR-AUC, Brier) unchanged.
```

```text
Task 1.4 — DL sequence fixes (Part A.3 #6).
Test-fold context = the (lookback-1) events immediately BEFORE the test start, taken from the full feature matrix (features only, no labels).
Training and validation sequences must not span the removed test/purge/embargo gap (build sequences per contiguous segment).
Document in the docstring that one sequence = the last L CUSUM events, not L bars.
```

```text
Task 1.5 — Robustness and leakage test (Part A.3 #7, #8).
robustness.py: relabel every setting with the SAME labeling rule as the baseline (adaptive primary), 5 folds like the main experiments.
evaluation.py leakage test: rename the existing comparison "unpurged contiguous KFold" and add "shuffled KFold" (sklearn KFold shuffle=True, random_state=config.RANDOM_SEED). Report both against purged-embargo CV.
```

```text
Task 1.6 — Remove every hardcoded result (Part A.3 #2, #3, #4).
Delete the DL proxy rows in generate_remaining.py (np.linspace / fixed feature list), the "m=2.0" strings and the IG block there.
Add "interpretability" as a phase in run_all.py (after models_dl). It must compute real Integrated Gradients with captum for GRU (and later Transformer) from the saved fold models on test-fold events (sample size from config), and TreeSHAP for LightGBM and XGBoost. If captum or shap is missing, raise an error.
Rename generate_remaining.py to make_tables.py: it only reads outputs/<mode>/predictions and the interpretability outputs and writes tables/figures. No numbers typed by hand.
Then run: python run_all.py --test (all phases). Show me the per-phase status and runtime.
```

**Checks**
- [ ] `tests/test_labeling.py` passes on real data (all three tests).
- [ ] `grep -rn "linspace(1.0, 0.1\|m=2.0\|placeholder" src make_tables.py` returns nothing.
- [ ] Every predictions parquet: no NaN in `y_prob`; each event once per model; no event in both train and test of the same fold.
- [ ] Table 6 DL rows differ between RNN, LSTM and GRU (they come from real IG).
- [ ] Full test run finishes without a freeze. Write down the runtime of each phase.

---

## SESSION 2 — New models (≈ 2 hours)

```text
Task 2.1 — Transformer baseline (R3.3).
In src/models_dl.py add model type "transformer": Linear(n_features, 64) -> learned positional embedding (max_len = DL_LOOKBACK) -> nn.TransformerEncoder(2 layers, d_model 64, nhead 4, dim_feedforward 128, dropout 0.3, batch_first=True) -> last token -> Linear(64, 1).
Same training loop, early stopping, threshold rule and CV as RNN/LSTM/GRU. Print parameter counts of all DL models.

Task 2.2 — Logistic Regression baseline (simple reference for "does complexity help").
In src/models_ml.py add "logreg": StandardScaler is already applied in-fold; LogisticRegression(class_weight="balanced", max_iter=1000), C chosen from [0.01, 0.1, 1, 10] on the inner CV.

Task 2.3 — Is GRU really better? (R2.1)
New src/significance.py: from the saved predictions, block-bootstrap (blocks of 1 trading day, config.BOOTSTRAP_N resamples, seed fixed) the difference in ROC-AUC and PR-AUC for GRU vs XGBoost, GRU vs LSTM, Transformer vs GRU; also DeLong test for ROC-AUC. Output a table with mean difference, 95% CI and p-value. Add as phase "significance".
Run python run_all.py --test --from models_ml.
```

**Checks**
- [ ] Transformer and LogReg appear in Table 3 with real values.
- [ ] Significance table has no NaN; CIs are not all identical.

---

## SESSION 3 — The core answer to Reviewer 5: controlled comparison and ablation (≈ 3 hours)

```text
Task 3.1 — Label variants (R5.3, R5.6).
config.py LABEL_VARIANTS (all use m, H, PT=SL from config):
  L0 standard TBM 5.0σ
  L1 adaptive primary (λ 0.75/1.00/1.25, window 1440)               <- the proposed method
  L2 adaptive as submitted (λ 0.4/1.0/0.2, window 100)
  L3 placebo of L1: same λ and the same regime proportions, but regimes reassigned by permuting whole trading days (seed fixed)
  L4 lower-only: λ applied to the stop-loss (lower) barrier only
  L5 prevalence-matched standard: fixed multiplier k found by bisection so the positive rate equals L1's (tolerance 0.25 percentage points; log k)
All variants are applied to the SAME CUSUM events.

Task 3.2 — Prevalence-aware metrics.
New src/metrics.py: prevalence, ROC-AUC, PR-AUC, PR-AUC lift (PR-AUC / prevalence), normalized AP ((PR-AUC − prevalence)/(1 − prevalence)), Brier, Brier skill score (1 − Brier / (prev·(1−prev))), MCC, F1, F1 of the predict-all-positive classifier, precision, recall.

Task 3.3 — Experiment "label_comparison" (new phase).
For every variant: LightGBM, XGBoost, RF (fixed params, no tuning, same seed) under the same purged-embargo CV; save predictions; compute Task 3.2 metrics per variant.
Paired block-bootstrap differences (1-day blocks) for L1−L0, L1−L5, L1−L3 on: MCC, ROC-AUC, normalized AP, Brier skill score.
Also an "external target" check that does not depend on any barrier: Y*(c) = 1 if the minimum LOW over the next H bars is at or below close_t × (1 − c·σ60_t), where σ60_t = sqrt(H) × std of 1-bar log returns over the past 5 days (past-only). Compute Y* for c in {2.0, 2.5, 3.0}; log each positive rate; evaluate every variant's predictions against Y* (ROC-AUC, MCC, normalized AP) with the same bootstrap differences.
Outputs: outputs/<mode>/tables/label_comparison.csv, label_bootstrap.csv, ystar_rates.csv.
Run python run_all.py --test --only label_comparison.
```

**Checks**
- [ ] L5 positive rate within 0.25 pp of L1; L3 regime shares equal L1's.
- [ ] Every variant has the same number of events.
- [ ] Y* positive rate at c = 2.0 is a stress-like rate (expected roughly 5–15%). If it is above 30%, stop and report — do not change c to get a "better" result.
- [ ] No NaN in any metric column.

How the result will be read (decide BEFORE seeing full results, copy to `PREREGISTRATION.md` and commit):
- The adaptive rule adds value **only if** L1 beats L5 (same prevalence) AND L1 beats L3 (placebo) with 95% CIs excluding zero on MCC and ROC-AUC (own labels) and on ROC-AUC against Y*.
- Beats L5 but not L3 → the gain comes from changing barrier width, not from volatility-regime information.
- Beats neither → the earlier gain was a prevalence effect; the paper is reframed (Part D).

---

## SESSION 4 — Sensitivity (≈ 2–3 hours)

```text
Task 4 — New phase "sensitivity" (R3.4, R5.4, R5.5, R5.9). LightGBM only (fixed params), purged-embargo CV, real data; each configuration cached by a hash so a crashed run resumes.
A) CUSUM m in {2.0, 2.5, 3.0, 3.5, 4.0}: n_events, event rate, positive rate L0 and L1, mean horizon, metrics for L0, L1, L5.
B) q in {(0.10,0.90), (0.20,0.80), (0.25,0.75), (0.33,0.67), (0.40,0.60)} with primary λ.
C) λ in {(0.90,1,1.10), (0.80,1,1.20), (0.75,1,1.25), (0.60,1,1.40), (0.50,1,1.50)} with primary q.
D) rank window in {100, 480, 1440}.
E) Asymmetric (R5.3): both barriers scaled (primary); lower only; upper only; lower ×1.5 stronger.
F) Horizon H in {30, 60, 120}.
For every configuration also compute its own prevalence-matched standard (L5) and report L1−L5 differences with bootstrap CIs.
Outputs: outputs/<mode>/tables/sensitivity_*.csv and one multi-panel figure.
In test mode run only the first and last value of each list (to keep it short). Run python run_all.py --test --only sensitivity.
```

**Checks**
- [ ] Number of rows equals the number of configurations; no NaN.
- [ ] m = 4.0 has fewer events than m = 2.0 (sanity of the CUSUM call).
- [ ] Re-running skips cached configurations.

---

## SESSION 5 — Walk-forward, deployment and a second market (≈ 3 hours)

```text
Task 5.1 — Walk-forward (R5.10, R3.5). New phase "walk_forward".
Full mode: expanding window, test blocks of 6 months: 2021-H2, 2022-H1, 2022-H2, 2023-H1, 2023-H2, 2024-H1, 2024-H2, 2025-Q1. Train = all events before the test start whose label end-time t1 is before the test start (purge). Fit scaler, model and threshold on train only.
Test mode: same logic on the 20% slice with 3 consecutive test blocks of 2 months.
Models: LightGBM and GRU; labels L0 and L1. Retraining schedules for LightGBM: retrain every block vs train once on the first window only (shows drift).
Per block: n_train, n_test, positive rates, ROC-AUC, PR-AUC, MCC, normalized AP.
Feature drift: population stability index of each feature, test block vs training window.

Task 5.2 — Deployment numbers (R3.5). For LightGBM, XGBoost, GRU, Transformer: serialized model size (bytes on disk), peak memory during scoring of one test block (tracemalloc, standard library), latency per single event (median and 99th percentile over 1,000 calls), training time per fold. Output table deployment.csv.

Task 5.3 — Second market (R5.10), real data only: data/raw/ETHUSD_1.csv (1-minute ETH/USD, 2026-01-01 to 2026-03-31, 128,875 bars, same column format).
Add config MARKET ("EURUSD" | "ETHUSD") selected by run_all.py --market; outputs go to outputs/<mode>/<market>/. For ETHUSD run: pipeline, features, label_comparison (L0, L1, L3, L5 with LightGBM, XGBoost, GRU). Same parameters as EURUSD — no re-tuning. In test mode use the last 20% of ETHUSD rows.
EURJPY_1.csv has been removed from data/raw on purpose (too sparse: 36,275 rows over 5 years). Do not look for or download other data.
```

**Checks**
- [ ] Walk-forward: no training event has t1 ≥ test start (assert).
- [ ] Deployment table has real measured values for all four models.
- [ ] ETHUSD run finishes; its outputs are separate from EURUSD.

---

## SESSION 6 — Interpretability (≈ 2 hours)

```text
Task 6 — Extend phase "interpretability" (R3.2).
- TreeSHAP for LightGBM and XGBoost on all test-fold events (or config sample): summary (beeswarm), dependence plots for the 5 features with the largest mean |SHAP| (chosen from the data, not from a list), mean |SHAP| per volatility regime.
- Signed Integrated Gradients for GRU and Transformer (baseline = training-fold feature means, captum, n_steps = 50) per fold model: mean signed attribution per feature and a heatmap over the sequence positions.
- Spearman correlation between the SHAP ranking and the IG ranking.
- Table feature_effects.csv: feature, mean |SHAP|, rank, sign of the relation between feature value and SHAP (correlation), regime breakdown. The direction column is computed, not written by hand.
```

**Checks**
- [ ] Top features and directions are read from the CSV, not typed into code.
- [ ] IG values are not constant and differ between GRU and Transformer.

---

## SESSION 7 — Operating points, final tables, hand-off (≈ 2 hours)

```text
Task 7.1 — Operating points (R3.6, R3.7). From the saved predictions of the main models: precision and recall when the threshold is set to give 1, 2, 5 and 10 alerts per trading day (threshold chosen on the training folds' predictions, applied to the test fold); threshold maximising F2; precision among the top 10% scores; expected alerts per day at the F1 threshold.

Task 7.2 — make_tables.py builds every table and figure of the paper ONLY from outputs/<mode>/. Write outputs/<mode>/RESULTS_INDEX.md listing each table/figure and the file it came from.

Task 7.3 — Final test run: delete outputs/test and data/processed/test, run python run_all.py --test from scratch, and print a checklist: phase, status, runtime, number of output files, any NaN columns.

Task 7.4 — RUN_FOR_ADVISOR.md (short, English): requirements (pip install -r requirements.txt in the Python environment that ran the original code), the single command `python run_all.py`, expected runtime per phase taken from the test run ×5, where the outputs are, what to zip and send back (outputs/full/ and outputs/full/logs/). Add `python run_all.py --market ETHUSD` as the second command.
Commit and push branch revision-2.
```

**Checks before sending to the advisor**
- [ ] Clean test run from scratch: every phase passes, no NaN columns.
- [ ] `grep` for "random", "synthetic", "np.random.normal", "make_classification", "placeholder" in src/ and tests/ finds no generated data (random seeds for CV shuffling and bootstrap resampling are fine).
- [ ] `git status` clean; `revision-2` pushed.
- [ ] Zip contains code + data/raw/ only (no outputs/, no data/processed/).

---

# PART D — Writing plan

Write the RQ answers only after the full results arrive, using the decision rule in Session 3.

| Section | Change | Reviewer |
|---|---|---|
| Abstract / Highlights | Rewrite with controlled-comparison results | R2.2 |
| 1 Introduction | 4 paragraphs; contribution list separating what is new (adaptive multiplier rule, controlled evaluation of label design) from standard tools (CUSUM, purged CV, IG) | R5.1, R3.1, R2.2 |
| 2 Related Work | Merge into 3 subsections + comparison table (study, data, method, labeling, validation, limitation, this work); add 10–15 papers from 2023–2026 found by a literature search (verify each one exists) | R1.1, R3.9, R5.2 |
| 3.1 Problem definition | One term: "downside-stress event"; "flash-crash-like" only when citing flash-crash literature; state the system is a monitoring support tool | R3.8, R3.7 |
| 4.5 Adaptive labeling | Correct m to 3.0; justify symmetric scaling; refer to the asymmetric and placebo variants | R5.3, R5.4 |
| 4.7 Models | "20 most recent CUSUM events"; add Transformer and Logistic Regression | — |
| 5 Design | Purged CV + walk-forward; prevalence-aware metrics; bootstrap CIs; pre-specified decision rule | R5.8, R5.10 |
| 6 Results | 6.1 RQ1 (label comparison + sensitivity), 6.2 RQ2 (models + significance + cost), 6.3 RQ3 (SHAP/IG), 6.4 deployment, walk-forward, second market; per-fold details to appendix | R2.4 |
| 7 Discussion | Deployment & drift; alert budget and human review; limitations (OHLCV only, ETH/USD is crypto and a different period, 3 months) | R3.5–3.7 |
| 8 Conclusion | Answer RQ1–RQ3 one by one with numbers | R2.3 |

**If the paper is resubmitted to ESWA as a new submission**, add a short cover note listing the main changes and stating plainly that the earlier version mis-reported m and the adaptive multipliers, and that all results were regenerated. If it goes to another journal, check whether a response to previous reviews is expected.

**Timeline (rough)**: Week 1 Sessions 0–2 · Week 2 Sessions 3–4 · Week 3 Sessions 5–7 + advisor full run · Weeks 4–5 writing · Week 6 advisor review and submission.