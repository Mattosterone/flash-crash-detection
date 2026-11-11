# CLAUDE.md — Project Context and Rules (branch `revision-2`)

Master's thesis paper: "Adaptive Event Labeling for Downside Stress Detection in
High-Frequency EUR/USD Data" (ESWA-S-26-24318, rejected; being revised).
The step-by-step revision plan is `REVISION_PLAN.md` in this folder. Read it
before every session and do only the task you are given.

## 1. Project identity

Detect downside-stress events in 1-minute EUR/USD OHLCV data.
Pipeline: data_prep → CUSUM event sampling → Triple Barrier labeling
(standard and adaptive) → 18 features → models under Purged-Embargo CV →
interpretability → tables and figures.

Models: LightGBM, XGBoost, Random Forest, Logistic Regression (added in
revision), RNN, LSTM, GRU, Transformer (added in revision).

Research questions (3):
- RQ1 Does adaptive event labeling improve downside-stress detection compared
  with standard Triple Barrier labeling, after controlling for class prevalence?
- RQ2 How does model class affect detection under leakage-aware evaluation,
  and at what computational cost?
- RQ3 Which features drive the predictions, and in which direction?

## 2. REVISION-2 RULES (non-negotiable)

1. REAL DATA ONLY. Never create synthetic, random, simulated or placeholder
   data — not in src/, tests/ or notebooks/. Tests use small slices of the real
   files in data/raw/. (Random seeds for CV shuffling, bootstrap resampling and
   the placebo permutation of real regimes are allowed.)
2. NO INVENTED NUMBERS. Every value in a table, figure or log comes from a
   computation on real data in the current run. Never hardcode a result, a
   feature ranking, a metric or a descriptive string such as "m=2.0"; read it
   from config.py or from computed output.
3. FAIL LOUDLY. If something cannot be computed (missing file or package,
   empty group, NaN metric), raise an error with a clear message. No silent
   try/except, no fallback values, no placeholder figures.
4. NO OUTCOME TARGETS. Never tune, re-run or change settings to make a result
   look better (e.g. "adaptive must beat standard"). Checks test that the code
   is correct, never what the result should be.
5. ONE SOURCE OF TRUTH. All parameters live in config.py. Every run writes
   outputs/<mode>/manifest.json with the git commit, the full config and data
   row counts.
6. TWO MODES ONLY (see section 4). The modes never write into each other's
   folders.
7. LOCAL, PLAIN PYTHON. No bash scripts, no HPC/SLURM files, no new
   dependencies beyond requirements.txt. Must run on macOS and Windows:
   pathlib everywhere, open files with encoding="utf-8".
8. ONE LEVEL OF PARALLELISM. Models use n_jobs=config.N_JOBS; search/CV
   wrappers (RandomizedSearchCV, joblib loops) use n_jobs=1. Nested n_jobs=-1
   crashed the 8 GB development Mac — never reintroduce it.
9. The leakage rules in section 6 always apply.
10. Show the diff and the check results before every commit. One task = one
    commit. Do not start the next task without being asked.

## 3. Development machine

MacBook Air M1, 8 GB RAM. Load → process → save parquet → del → gc.collect().
Each run_all.py phase runs in its own subprocess. Feature columns are float32.
The advisor runs the full version locally (Windows or macOS) with
`python run_all.py` in VS Code — no extra setup beyond requirements.txt.

## 4. Run modes and folders

| Command | Data | Budgets | Writes to |
|---|---|---|---|
| `python run_all.py --test` | real data, LAST 20% of rows (contiguous) | small (TEST_BUDGET in config.py); N_JOBS=2; DL on CPU | data/processed/test/, outputs/test/ |
| `python run_all.py` | real data, 100% | normal | data/processed/full/, outputs/full/ |

Options: `--only <phase>`, `--from <phase>`, `--market EURUSD|ETHUSD`
(market outputs go to outputs/<mode>/<market>/ once Session 5 adds it).
Test-mode numbers are for finding bugs only — never use them in the paper.

Read-only reference folders (never write into them):
- data/raw/ — EURUSD_1.csv, ETHUSD_1.csv (NEVER modify)
- data/processed_submitted_v1/ — intermediates of the submitted run
- archived outputs of revision-1 (renamed in Session 0)

Raw CSV format: unix timestamp, open, high, low, close, volume, trade count
(no header; the 7th column is dropped).

## 5. Facts about the data and the submitted version

| Item | Value |
|---|---|
| EURUSD raw rows | 2,207,595 (2020-03-12 to 2025-03-31) |
| Cleaned bars | 2,207,594 |
| CUSUM events at m = 3.0 | 170,846 (7.74% of bars) |
| ETHUSD raw rows | 128,875 (2026-01-01 to 2026-03-31) |

Parameters that produced the submitted paper (tag `v1-submitted`):

| Parameter | Used in code | Written in paper |
|---|---|---|
| CUSUM m | 3.0 | 2.0 (wrong) |
| Standard TBM PT / SL | 5.0σ / 5.0σ, H = 60 bars | correct |
| Adaptive λ (low / normal / high) | 0.4 / 1.0 / 0.2 | 0.75 / 1.00 / 1.25 (wrong) |
| Volatility-rank window | 100 bars | 1,440 (wrong) |
| q_low / q_high | 0.25 / 0.75 | correct |
| DL input | last 20 CUSUM events | "20 bars" (wrong) |

Submitted results: positive rate adaptive 42.3% vs standard 30.3%; GRU ROC-AUC
0.618, PR-AUC 0.526. The classes are NOT extremely imbalanced (30–42%
positive), so always report prevalence-aware metrics next to raw ones.

Primary adaptive rule for revision-2: to be confirmed with the advisor (see
REVISION_PLAN.md Part C). Default in the plan: the rule the paper describes
(λ 0.75 / 1.00 / 1.25, window 1,440); the as-submitted rule is kept as a
named variant.

## 6. Leakage prevention rules

1. Feature scaling inside each CV fold — fit on train only.
2. Classification threshold chosen inside each fold on out-of-fold predictions
   (inner CV for trees, validation split for DL) — never on in-sample training
   predictions, never a global constant.
3. Purged-Embargo CV for every model evaluation: drop training events whose
   label interval [event_time, t1] overlaps the test period; embargo is
   time-based (fraction of the total time span) and applies after the test fold.
4. Hyperparameter tuning only inside the training fold (nested CV).
5. DL sequences = the last L CUSUM events. Test-fold context comes from events
   immediately before the test start (features only). No sequence may span a
   removed test/purge/embargo gap.
6. No future information in features: rolling windows look backward only;
   the volatility rank for adaptive labeling uses past data only.

## 7. Coding standards

1. Type hints on all function signatures.
2. Docstrings on all public functions (purpose, params, returns).
3. `logging`, not print (print only for the final run summary).
4. All parameters from config.py.
5. Intermediates as parquet (keeps DatetimeIndex and dtypes).
6. Relative paths via config.PROJECT_ROOT.
7. Random seed from config.RANDOM_SEED.
8. Notebooks only import from src/ (no experiment logic in notebooks).
9. Every function testable in isolation, with tests on real data slices.
10. Every model evaluation saves out-of-fold predictions
    (event_time, fold, y_true, y_prob, threshold, model, experiment, labeling);
    tables and figures are built from these files.

## 8. Feature specification (18 features, 4 groups)

Group 1 — Volatility & Range (6)
- `volatility`: EWM std of log_return, span 50 (Bollerslev et al. 2018; Ardia et al. 2018)
- `garman_klass_vol`: 0.5·log(H/L)² − (2·ln2 − 1)·log(C/O)², rolling mean 20 (Fiszeder et al. 2019)
- `high_low_range`: (high − low)/close, rolling mean 20 (Fiszeder et al. 2019)
- `bb_width`: Bollinger Band width = (upper − lower)/MA20 (Christensen et al. 2025)
- `roll_skew`: rolling skewness of log_return, 60 bars (Christensen et al. 2025)
- `roll_kurt`: rolling kurtosis of log_return, 60 bars (Christensen et al. 2025)

Group 2 — Microstructure proxies (4)
- `amihud`: |log_return| / (volume·close + 1e-9) (Ranaldo & Somogyi 2021)
- `cs_spread`: Corwin–Schultz spread estimator (Cenedese et al. 2021)
- `volume_change_ratio`: volume / rolling mean volume(20) − 1 (Piccotti & Schreiber 2020)
- `interact_vol_amihud`: volatility · amihud (Breedon et al. 2023)

Group 3 — Momentum & Return (4)
- `log_return`: log(close / close.shift(1)) (Gu et al. 2020)
- `return_lag_1`: log_return.shift(1) (Christensen et al. 2025)
- `rsi_14`: RSI, 14 bars
- `efficiency_ratio`: |price change(20)| / Σ|bar changes(20)|

Group 4 — Trend & Seasonality (4)
- `ema_deviation`: (close − EMA20)/EMA20
- `vwap_deviation`: (close − VWAP20)/VWAP20
- `time_sin`: sin(2π · minute of day / 1440) (Hasbrouck & Levich 2021)
- `time_cos`: cos(2π · minute of day / 1440) (Hasbrouck & Levich 2021)

Note: amihud and interact_vol_amihud are tiny on 1-minute FX bars. Compute
them in float64 and check they are not all zero after any float32 cast (an
earlier run found them rounded to zero); if they are, raise an error.

## 9. Already fixed in the original code (do not reintroduce)

Time-based embargo; embargo only after the test fold; full-overlap purge;
no hardcoded threshold 0.4658; XGBoost scale_pos_weight computed per fold;
relative paths only.

## 10. Revision-2 progress log

Update after each session: date, session/task, what changed, check results.

| Date | Session / task | Change | Checks |
|---|---|---|---|
| 2026-11-10 | Setup | CLAUDE.md rewritten for revision-2; old version saved to doc/CLAUDE_revision1_backup.md | — |
| 2026-11-10 | S0: branch + infrastructure | Created branch `revision-2` from `v1-submitted`; archived `data/processed` → `data/_archive_processed_revision1` and `results/` → `_archive_results_revision1/`; committed REVISION_PLAN.md; replaced LIGHTWEIGHT_MODE/SAMPLE_ROWS with RUN_MODE env-var system (FCD_MODE=test\|full); mode-specific output dirs `data/processed/<mode>/`, `outputs/<mode>/`; TEST_BUDGET dict; N_JOBS=2 test/−1 full; DL_DEVICE cpu test/auto full; run_all.py runs each phase in subprocess with --test/--only/--from; thread env vars set before numpy import; RandomizedSearchCV n_jobs=1; all to_csv encoding="utf-8" | `python run_all.py --test --only pipeline` → 441,518 bars (2020-03-12→2025-03-31), 38,409 CUSUM events (8.70%); `--only features` → 38,294 adaptive events, 34.31% positive rate, 0 NaN/Inf ✓ |
| 2026-11-10 | S1 Task 1.1: explicit adaptive params | Replaced 8 implicit TBM_ADAPTIVE_* config params with ADAPTIVE_LAMBDA / ADAPTIVE_Q / ADAPTIVE_RANK_WINDOW / ADAPTIVE_SCALE; apply_adaptive_tbm takes these as explicit args; added empty-path skip (A.3 #10) to both TBM functions; logs regime shares %, positive rate, barrier-type shares; saved v1 reference as tests/_v1_labeling_ref.py | pytest tests/test_labeling.py → 3 passed (3.36 s): (a) v1-equiv params match v1 labels on shared events, (b) regime rank is past-only, (c) lambda=1.0 everywhere equals standard TBM ✓ |
| 2026-11-10 | S1 Task 1.2: save OOF predictions | Added save_oof_predictions() to utils.py (standard schema: event_time index, columns fold/y_true/y_prob/threshold/model/experiment/labeling); wired into models_ml.train_evaluate_ml (experiment+labeling params), models_dl.train_evaluate_dl, robustness._train_rf_cv (now returns predictions alongside metrics), evaluation._train_evaluate_ml_standard_kfold; labeling_comparison calls train_evaluate_ml with labeling="standard"; leakage_std_kfold saved from run_leakage_comparison; 8 robustness settings each save robustness_<slug>_rf.parquet | syntax OK on all 5 files; save_oof_predictions smoke test passes; pytest tests/test_labeling.py → 3 passed ✓ |
| 2026-11-10 | S1 Task 1.3: threshold without in-sample bias (A.3 #5) | config.py: THRESHOLD_OOF_CV_SPLITS=3; models_ml: new _threshold_from_oof_cv() runs inner 3-fold PurgedEmbargoKFold on training fold, optimises F1 on OOF probabilities; called before final fit in train_evaluate_ml; models_dl: threshold now uses val_loader (temporal holdout) not train_loader; robustness._train_rf_cv and evaluation._train_evaluate_ml_standard_kfold both import and use _threshold_from_oof_cv; _train_evaluate_ml_standard_kfold gains t1 param | pytest tests/ → 26 passed (5.82 s) incl. 2 new threshold tests: (a) OOF threshold differs from in-sample on ≥1 fold, (b) each training event in exactly one inner test fold ✓ |
| 2026-11-10 | S1 Task 1.4: DL sequence fixes (A.3 #6) | models_dl: new _build_valid_endpoints(orig_positions, lookback, n_context) detects gaps in train_idx (purged/embargoed events) and returns only endpoints whose full lookback window stays within one contiguous segment; training and validation valid_indices now use this helper instead of np.arange; test/validation context replaced — takes (lookback-1) events immediately before each split's first event from the FULL feature array scaled by the train scaler (not X_tr_sc[-ctx_len:] which skipped purged events); dummy-zero labels for context positions (never used as endpoints); timestamp recovery uses actual_te_ctx not ctx_len; SequenceDataset docstring clarifies one sequence = last L CUSUM events not bars | pytest tests/ → 33 passed (6.65 s) incl. 7 new DL sequence tests: (a) _build_valid_endpoints parametrised cases match expected endpoints, (b) no returned endpoint's lookback window crosses a gap, (c) test context row identifiers match full-array positions immediately before test start ✓ |
| 2026-11-10 | S1 Task 1.5: robustness and leakage test (A.3 #7, #8) | robustness.py: _ROBUST_CV_SPLITS changed from 3 to config.CV_N_SPLITS (5 in full mode); apply_standard_tbm replaced by apply_adaptive_tbm with primary adaptive params (config.ADAPTIVE_LAMBDA/Q/RANK_WINDOW/SCALE) in _build_dataset_for_setting so all 8 settings use the same labeling rule; labeling_used always "adaptive"; module docstring updated. evaluation.py: added KFold import; renamed _train_evaluate_ml_standard_kfold to _train_evaluate_ml_contiguous_kfold with cv_type "unpurged_contiguous_kfold"; added _train_evaluate_ml_shuffled_kfold using KFold(shuffle=True, random_state=RANDOM_SEED) — sorts training events by event time before inner PurgedEmbargoKFold threshold selection; format_table5 gains third param shuffled_cv_results, reports three cv_types (purged_embargo, unpurged_contiguous_kfold, shuffled_kfold) with per-type inflation; run_leakage_comparison runs both unpurged variants and saves leakage_contiguous_kfold and leakage_shuffled_kfold OOF files; _plot_leakage_inflation shows both variants per model (circle=contiguous, square=shuffled) | pytest tests/ → 33 passed (7.71 s) ✓ |
| 2026-11-10 | S1 Task 1.6: remove hardcoded results (A.3 #2, #3, #4) | generate_remaining.py deleted and replaced by make_tables.py — reads only outputs/<mode>/predictions and interpretability CSVs, no hardcoded numbers; run_all.py: added "interpretability" phase (after models_dl) running src.interpretability, "final" phase now calls make_tables.py; src/interpretability.py: raises ImportError if captum or shap missing; added _get_test_fold_indices() (selects best-PR-AUC fold from OOF parquet) and valid_endpoints param to _build_sequences_for_ig so IG runs on real test-fold events; config.py: added tree_method="approx" to XGBOOST_PARAMS to fix macOS M1 OpenMP deadlock (LightGBM and XGBoost share OMP thread pool; "approx" avoids the conflict) | pytest tests/ → 33 passed ✓; syntax OK all modified files; pipeline → pipeline+features+models_ml verified (XGBoost deadlock resolved) |
| 2026-11-10 | S2 Task 2.1: Transformer baseline | models_dl.py: added TransformerDetector class (Linear(18→64) → learned positional Embedding(DL_LOOKBACK, 64) → TransformerEncoder(2 layers, d_model=64, nhead=4, dim_feedforward=128, dropout=0.3, batch_first=True) → last token → Linear(64→1) → Sigmoid; 69,505 params); create_dl_models now returns 4 models with model_class key; train_evaluate_dl uses model_cfg["model_class"] instead of hardcoded CrashDetector; _train_fold/_predict_loader/_compute_val_pr_auc type hints changed to nn.Module; added _count_parameters helper; run_all_dl_models prints param counts for all 4 architectures before training | `--test --only models_dl` → RNN/LSTM/GRU/Transformer all complete, 0m 31s ✓ |
| 2026-11-10 | S2 Task 2.2: Logistic Regression baseline | models_ml.py: added LogisticRegression(class_weight="balanced", max_iter=1000, n_jobs=1) to create_ml_models; n_jobs=1 required — lbfgs ignores n_jobs for binary classification and n_jobs>1 triggers joblib worker init that deadlocks on macOS M1 when LightGBM/XGBoost OMP is active; config.py: added "logreg": {"C": [0.01, 0.1, 1, 10]} to ML_TUNING_SPACE and BOOTSTRAP_N (200 test / 1000 full); also fixed XGBOOST_PARAMS["n_jobs"] = 1 if IS_TEST else N_JOBS — "approx" alone was insufficient to prevent the LGBM→XGBoost OMP deadlock on this machine; n_jobs=1 in test mode eliminates OMP use entirely (full mode unaffected) | `--test --only models_ml` → lgbm/xgboost/rf/logreg all complete, 2m 20s ✓ |
| 2026-11-10 | S2 Task 2.3: significance testing | new src/significance.py: block bootstrap (1 trading-day blocks, BOOTSTRAP_N resamples, fixed seed) for ROC-AUC and PR-AUC differences; DeLong (1988) paired ROC-AUC test via O(n log n) structural components (_placement_values using binary search); 3 pairs: GRU vs XGBoost, GRU vs LSTM, Transformer vs GRU; output: outputs/<mode>/tables/significance_tests.csv (columns: comparison, metric, obs_diff, ci_low_95, ci_high_95, p_boot, z_delong, p_delong); run_all.py: added "significance" phase between models_dl and interpretability | `--test --only significance` → 3 pairs × 2 metrics output in 7s; GRU > XGBoost ROC-AUC (p_DeLong=0.007), GRU > LSTM (p=0.000), Transformer < GRU (p=0.000) ✓ |
| 2026-11-11 | S3 T3.1–T3.3: label variants, prevalence metrics, label comparison | config.py: appended LABEL_VARIANTS (L0–L5), LABEL_MATCH_TOLERANCE=0.0025, LABEL_BOOTSTRAP_PAIRS, LABEL_BOOTSTRAP_METRICS, YSTAR_C_VALUES, YSTAR_LOOKBACK_BARS=7200; new src/metrics.py: compute_metrics() returning 12 prevalence-aware metrics (prevalence, ROC-AUC, PR-AUC, PR-AUC lift, normalized AP, Brier, Brier skill score, MCC, F1, F1-all-positive, precision, recall); new src/label_comparison.py (~550 lines): builds L0–L5 on same CUSUM events (standard / adaptive / placebo day-permutation / lower-only / bisection-matched standard); trains lgbm/xgboost/rf (fixed params, no tuning) under purged-embargo CV for each variant; paired block-bootstrap diffs (1-day blocks) for L1−L0, L1−L5, L1−L3; Y* external target (c ∈ {2.0,2.5,3.0}): min(LOW[t+1:t+H]) ≤ close·(1−c·σ60); run_all.py: added label_comparison phase between features and models_ml | `--test --only label_comparison` → 19m 43s, 18 OOF parquets, label_comparison.csv (18×16), label_bootstrap.csv (144×8), ystar_rates.csv (57×11); Y* positive rates c=2.0→6.1%, c=2.5→3.6%, c=3.0→2.4%; L5 prevalence within 0.25pp of L1; no NaN in any metric column ✓ |
| 2026-11-11 | S4 Task 4: sensitivity analysis phase | config.py: added SENSITIVITY_CUSUM_M (5 m values), SENSITIVITY_Q_PAIRS (5), SENSITIVITY_LAMBDA_TRIPLETS (5), SENSITIVITY_RANK_WINDOWS (3), SENSITIVITY_ASYM_MODES (4: both/lower_only/upper_only/lower_1.5x), SENSITIVITY_HORIZONS (3), SENSITIVITY_BOOTSTRAP_METRICS; new src/sensitivity.py (~600 lines): groups A–F swept with LightGBM (fixed params, no tuning) under purged-embargo CV; L0/L1/L5 labels per config; hash-based OOF caching for crash-resilient resume (D_rw1440 and E_both auto-deduplicated via same hash); _apply_adaptive_sensitivity implements all 4 scale modes (delegates "both"/"lower_only" to labeling.py, implements "upper_only"/"lower_1.5x" inline); block-bootstrap L1−L5 diffs; 6-panel figure; run_all.py: added "sensitivity" phase between robustness and final | `--test --only sensitivity` → 15m 0s, 12 configs (2 per group), 33 OOF parquets (11 unique hashes), sensitivity_metrics.csv (36×25), sensitivity_bootstrap.csv (48×8); 0 NaN in all metric and bootstrap columns; second run from cache: all 12 cached instantly ✓ |
| 2026-11-11 | S5 T5.1–T5.3: walk-forward, deployment metrics, ETHUSD second-market | config.py: added MARKET (from FCD_MARKET env var), PROCESSED_DATA_DIR/OUTPUTS_DIR/RAW_DATA_FILE now include MARKET subdir; LABEL_COMPARISON_VARIANTS/ML_MODELS/DL_MODELS conditional on MARKET (ETHUSD: L0/L1/L3/L5, lgbm/xgboost, gru); WF_N_BLOCKS_TEST=3, WF_PSI_N_BINS=10, WF_RETRAIN_SCHEDULES, WF_FULL_BLOCK_STARTS/ENDS (8 fixed 6-month blocks 2021-H2→2025-Q1). run_all.py: early --market parsing sets FCD_MARKET before env-var block; walk_forward + deployment phases added after sensitivity; ETHUSD restricts to pipeline/features/label_comparison with warning. src/walk_forward.py (new, ~530 lines): expanding-window evaluation, LightGBM retrain/train_once × L0/L1 and GRU × L0/L1; test blocks dynamic (test mode: 3 equal-width from last 75% of events) or fixed (full mode); purge: event_time < block_start AND t1 < block_start (no embargo); PSI per feature per block; walk_forward_metrics.csv, walk_forward_psi.csv, walk_forward_panels.png. src/deployment.py (new, ~310 lines): serialized size (pickle bytes), peak memory (tracemalloc), single-event latency (median + p99 over 1000 calls), training time per fold for lgbm/xgboost/gru/transformer; deployment.csv. src/label_comparison.py: build_label_variants accepts variant_ids param; uses LABEL_COMPARISON_* config vars; trains DL models when LABEL_COMPARISON_DL_MODELS non-empty. | `--test --only walk_forward` → 18 rows walk_forward_metrics.csv, 108 rows walk_forward_psi.csv, no NaN, 1m 0s ✓; `--test --only deployment` → deployment.csv 4 models (lgbm/xgboost/gru/transformer) all measured ✓; `--market ETHUSD --only pipeline` → saves to data/processed/test/ETHUSD/ ✓; ETHUSD walk_forward skipped with warning ✓; pytest tests/ → 33 passed ✓ |
| 2026-11-11 | S6 T6: interpretability — TreeSHAP + IG + feature_effects | src/interpretability.py rewritten: TreeSHAP runs on LightGBM AND XGBoost (each on its best test-fold events from main_ml_*.parquet); dependence plots for data-driven top-5 features per model; mean |SHAP| per volatility regime (from labels_adaptive.parquet); Signed IG for GRU AND Transformer (baseline = training-fold feature means broadcast to full sequence, not zero); mean signed attribution per feature + heatmap over sequence × feature; Spearman ρ between averaged SHAP rank and averaged IG rank; feature_effects.csv (18 rows): feature, mean_abs_shap_lgbm, mean_abs_shap_xgb, mean_abs_shap, rank, direction (sign of Spearman(feature_value, shap_value) — computed never hardcoded), shap_regime_high/normal/low; _load_best_dl_model extended to Transformer via create_dl_models(); integrated_gradients_analysis returns mean_signed_ig DataFrame; _get_test_fold_indices_ml helper for ML OOF parquets; all existing public API preserved. | `--test --only interpretability` → 28s; shap_summary + shap_dependence for lgbm+xgboost; ig_summary + ig_heatmap for gru+transformer; feature_effects.csv (18×9), spearman_shap_ig.csv (rho=0.43), table6_feature_rankings.csv; 0 NaN; pytest tests/ → 33 passed ✓ |
| 2026-11-11 | S7 T7.1–T7.4: operating points, make_tables fixes, advisor guide | new src/operating_points.py: precision/recall at 1/2/5/10 alerts per trading day (threshold calibrated via leave-one-fold-out on OOF parquets), F2-max threshold, top-10% precision, expected alerts/day at F1 threshold; outputs operating_points.csv (56 rows = 8 models × 7 points); added operating_points phase to run_all.py (between deployment and final). make_tables.py: fixed Table 6 section (loads table6_feature_rankings.csv directly instead of recomputing from missing shap_feature_importance.csv); fixed abstract statistics to read feature_effects.csv; fixed completeness-check figure extensions (all .png, shap_summary_lightgbm.png); fixed table8 column references (pr_auc not pr_auc_mean, case-insensitive baseline match); added RESULTS_INDEX.md generation. RUN_FOR_ADVISOR.md written. | `--only robustness` → 11m 2s ✓; `--only significance` → 22s ✓; `--only operating_points` → 14s, 56 rows, 0 unexpected NaN ✓; `--only final` → 3s, all tables/figures/RESULTS_INDEX.md written ✓ |
