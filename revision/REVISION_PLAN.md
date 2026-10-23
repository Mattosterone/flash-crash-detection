# REVISION_PLAN.md — ESWA-S-26-24318, Revision 1 (แผน 3 วัน: 19–21 ต.ค. 2026, scope เต็ม)

> ไฟล์นี้ให้ Claude Code อ่านคู่กับ CLAUDE.md ก่อนเริ่มทุก phase
> แผนฉบับเต็มพร้อมเหตุผลอยู่ใน doc "ESWA Revision Plan — Adaptive Event Labeling (R1)"

## 0. ข้อเท็จจริงที่ต้องรู้ (อย่าเปลี่ยนโดยไม่ตั้งใจ)

ค่าที่ใช้สร้างผลใน paper ที่ส่งไป (submitted v1, `results/results_2/`):

| Parameter | ค่าที่รันจริง | Paper เขียนไว้ (ผิด) |
|---|---|---|
| CUSUM m | 3.0 (170,846 events, 7.74%) | 2.0 |
| Standard TBM | PT = SL = 5.0σ, H = 60 bars | ตรง |
| Adaptive λ (low / normal / high) | 0.4 / 1.0 / 0.2 → barrier 2.0σ / 5.0σ / 1.0σ | 0.75 / 1.00 / 1.25 |
| Volatility-rank window | 100 bars | 1,440 bars |
| q_low / q_high | 0.25 / 0.75 | ตรง |
| RNN input | 20 CUSUM events ล่าสุด | 20 bars |

กฎของ revision:
1. ห้าม hardcode ตัวเลขหรือข้อความผลลัพธ์ในตาราง/รูป ทุกค่าต้องอ่านจากไฟล์ผลหรือ config
2. ทุกโมเดลทุกการทดลองต้องบันทึก OOF predictions ราย event
3. ผล lightweight ใช้ตรวจว่า pipeline ทำงานถูกเท่านั้น ห้ามนำไปตีความหรือใส่ paper
4. lightweight กับ full ต้องเขียนผลคนละโฟลเดอร์ (ห้ามทับ `data/processed` ของ full) และแยกโฟลเดอร์ตามตลาด (EURUSD / ETHUSD)

## 1. ขอบเขต (อัปเดต 19 ต.ค.: ทำครบทุกข้อของ reviewer)

บทบาทของเรา = เขียนโค้ดที่ไม่ error + ทดสอบด้วย lightweight บน M1 → ส่งให้อาจารย์รันเต็มบน HPC ดังนั้น compute ไม่ใช่ข้อจำกัด ทุกการทดลองจึงอยู่ใน scope:

| ID | การทดลอง | ตอบ |
|---|---|---|
| E1 | prevalence-aware metrics + bootstrap CI | R5#7 |
| E2 | prevalence-matched standard (A5) + target กลาง Y* | R5#7, R5#8 |
| E3 | ablation A0–A5 (รวม placebo, lower-only) | R5#3, R5#6 |
| E4 | m × H one-at-a-time + factorial q (3) × λ-set (4) × window (3) = 36 configs | R3#4, R5#4, R5#5, R5#9 |
| E5 | Transformer encoder + TCN + Logistic Regression | R3#3 |
| E6 | bootstrap/DeLong + tree ที่มี lag features + GRU lookback {5,10,20,40} | R2#1 |
| E7 | walk-forward รายเดือน, retrain {none, 12, 3, 1 เดือน}, LightGBM + GRU (GRU retrain รายไตรมาส) + PSI + deployment metrics | R3#5, R5#10 |
| E8 | TreeSHAP + signed IG + SHAP แยก regime | R3#2 |
| E9 | alert budget, F2, precision@top-k, cost curve | R3#6, R3#7 |
| E10 | ตลาดที่ 2: ETH/USD 1 นาที (`data/raw/ETHUSD_1.csv`) | R5#10 |

### ข้อมูล ETH/USD (ตรวจแล้ว 19 ต.ค.)
- 128,875 bars, 2026-01-01 ถึง 2026-03-31 (3 เดือน), gap 1 นาที 99.5%, ไม่มี duplicate, volume > 0 ทุกแถว, format เดียวกับ EURUSD (unix, O, H, L, C, volume, trades)
- ข้อจำกัดที่ต้องเขียนใน paper: (1) เป็น crypto ไม่ใช่ FX → เรียกว่า "additional market" ซึ่ง R5#10 เปิดทางไว้ ("additional market or currency pair") (2) ช่วงเวลาไม่ทับกับ EUR/USD (3) 3 เดือน → ~10k events, walk-forward ได้แค่ 2 test months (4) ตลาด 24/7
- ถ้าหา ETH/USD ย้อนหลัง 2020-03 ถึง 2025-03 ได้ (format เดียวกัน) ให้วางไฟล์แทน โค้ดไม่ต้องแก้
- กฎ: ใช้พารามิเตอร์ชุดเดียวกับ EUR/USD ทั้งหมด (m, barrier, λ, q, window, H) ห้ามจูนใหม่สำหรับ ETH — เพื่อทดสอบ generalization จริง

## 2. Timeline

| วัน | งาน | Gate ตอนจบวัน |
|---|---|---|
| วันที่ 1 (จ. 19) | P0–P6: freeze, config modes, labeling refactor, bug fixes, OOF + stats, modules ใหม่, lightweight end-to-end | lightweight run ผ่าน sanity checklist (ข้อ 4) |
| วันที่ 2 (อ. 20) | P7: สลับ full + เตรียม HPC package ส่งอาจารย์ตั้งแต่เช้า · ระหว่างรอ: เขียนส่วนที่ไม่ต้องใช้ผล (related-work table, refs ใหม่, terminology, 4.5, deployment, response letter skeleton) | ทุก job HPC จบ, OOF ครบ |
| วันที่ 3 (พ. 21) | P8: `make_tables.py`, แปลผลตาม PREREG, เขียน Results/Abstract/Conclusion, response letter, ส่งอาจารย์ | อาจารย์อ่าน |

## 3. Phases สำหรับ Claude Code (วันที่ 1)

ทำทีละ phase, ให้ Claude Code แสดง diff + ผล test ก่อน commit, 1 phase = 1 commit

### P0 — Freeze & safety (30 นาที)
```text
Read CLAUDE.md and revision/REVISION_PLAN.md. Phase P0 only.
1. Commit the pending config.py/src/evaluation.py changes as "chore: snapshot of code used for submitted results". Tag that commit v1-submitted. Create and switch to branch revision-1.
2. Copy data/processed -> data/processed_submitted_v1 and results/results_2 -> results/submitted_v1 (read-only references; add both to .gitignore if large).
3. Add a "Revision mode" section to CLAUDE.md summarising section 0 of revision/REVISION_PLAN.md (as-run parameters + the 4 revision rules).
No modelling code changes. Show me the diff.
```

### P1 — Run modes: light / full (1 ชม.)
```text
Phase P1. Make lightweight vs full runs fully separated and switchable without editing code.
- config.py: RUN_MODE = os.environ.get("FCD_MODE", "light") in {"light","full"}; LIGHTWEIGHT_MODE = RUN_MODE == "light".
- PROCESSED_DATA_DIR = data/processed/<RUN_MODE>; RESULTS_DIR = results/revision_<RUN_MODE>; subfolders tables/, figures/, oof/, experiments/, logs/.
- run_all.py --full must set os.environ["FCD_MODE"]="full" BEFORE importing config (move imports into main or set env at top).
- Add a SMOKE budget dict used only in light mode: DL_MAX_EPOCHS=3, TUNING_N_ITER=3, BOOTSTRAP_N=50, IG/SHAP samples=500, walk-forward = last 3 test months only, E4 grid = 2 configs.
- Every run writes manifest.json (RUN_MODE, git SHA, timestamp, full config dump, data row counts).
- Every table/figure produced in light mode gets the suffix _LIGHT and a footer "LIGHTWEIGHT – not for paper".
- Copy data/processed_submitted_v1/* into data/processed/EURUSD/full/ so full-mode code finds the submitted intermediates.
- Market support: MARKET = os.environ.get("FCD_MARKET", "EURUSD") in {"EURUSD","ETHUSD"}; RAW_DATA_FILE = data/raw/<MARKET>_1.csv; all output paths include the market: data/processed/<MARKET>/<RUN_MODE>, results/revision_<RUN_MODE>/<MARKET>/. Both raw files share the format (unix_ts, open, high, low, close, volume, trades). Log MARKET in manifest.json.
- In light mode, if the raw file has fewer rows than SAMPLE_ROWS (ETHUSD has 128,875), use all rows and log it.
Test: python run_all.py --skip-to final in light mode must not touch data/processed/EURUSD/full; FCD_MARKET=ETHUSD FCD_MODE=light python -m src.pipeline_runner must run without error and report events + positive rates.
```

### P2 — Labeling refactor + reproduction test (2 ชม.)
```text
Phase P2. Refactor src/labeling.py adaptive TBM.
- Replace the hidden factors (TBM_ADAPTIVE_PT_*_VOL / TBM_PROFIT_TAKING) with explicit config:
  ADAPTIVE_LAMBDA = {"low": 0.4, "normal": 1.0, "high": 0.2}  # as-run, submitted v1
  ADAPTIVE_Q = (0.25, 0.75); ADAPTIVE_RANK_WINDOW = 100
  ADAPTIVE_SCALE_MODE in {"both","lower_only"}; ADAPTIVE_REGIME_MODE in {"vol_rank","placebo"}
  Placebo = regimes permuted in whole-day blocks with a fixed seed, preserving regime proportions.
- Define LABEL_VARIANTS in config:
  A0 standard 5σ; A1 as-run adaptive; A2 paper-described (λ 0.75/1.0/1.25, window 1440); A3 placebo of A1; A4 lower_only of A1; A5 prevalence-matched standard (k found by bisection so positive rate equals A1's).
- Fix the zero-horizon edge case (empty path before a data gap > H): drop those events and log the count.
- Speed: vectorise or numba-jit the first-touch search (E4 will relabel many times).
- tests/test_labeling.py: (a) A1 on full df_clean reproduces data/processed_submitted_v1/labels_adaptive.parquet bin column 100% after dropping zero-horizon events; (b) A0 reproduces labels_standard.parquet; (c) rank uses only past data (perturbing future bars does not change labels at t); (d) placebo keeps regime proportions within 0.5%.
```

### P3 — Correctness fixes (2–3 ชม.)
```text
Phase P3. Fix these, each with a short test where possible:
1. Threshold selection: no longer on in-sample training predictions. Trees: threshold from OOF predictions of an inner 3-fold PurgedEmbargoKFold on the training fold. DL: threshold from the validation split predictions. Keep F1 as the criterion but ALSO store the full OOF probabilities so other operating points can be computed later.
2. models_dl.py: test context = the (lookback-1) events immediately before the test start taken from the full feature matrix (features only, no labels); training/validation sequences must not span the removed test/purge/embargo gap.
3. robustness.py: relabel with the same scheme as the baseline (pass label variant id), use 5 folds like the main experiments.
4. Delete the hardcoded DL rows of Table 6, the hardcoded "m=2.0" strings and the "(lightweight)" notes in generate_remaining.py; Figure 7/8 IG must come from interpretability.py (P5).
5. Rename the leakage comparison "unpurged contiguous KFold" and add a shuffled KFold variant.
6. Every model run saves OOF parquet: event_time, fold, y, proba, threshold, model, label_variant, run_mode.
```

### P4 — Evaluation statistics + Y* (2 ชม.)
```text
Phase P4. New src/stats.py and src/targets.py.
stats.py:
- prevalence_metrics(y, p, thr): prevalence, roc_auc, pr_auc, pr_lift = pr_auc/prev, nap = (pr_auc-prev)/(1-prev), brier, bss = 1 - brier/(prev*(1-prev)), mcc, f1, f1_allpos = 2prev/(1+prev), f2, precision, recall.
- block_bootstrap_diff(df_a, df_b, metric, block="1D", n=config.BOOTSTRAP_N, seed): paired on common events, returns mean diff + 95% CI.
- delong_test(y, p1, p2).
- alert_budget(oof, alerts_per_day=[1,2,5,10]): threshold, precision, recall per budget; precision_at_top(frac=0.1); cost_curve(ratios=[1,2,5,10]).
targets.py:
- y_star(df_clean, events, horizon=60, c=2.0): 1 if min(low[t+1..t+H])/close_t - 1 <= -c * sigma60_t where sigma60_t = std of 60-bar log returns over the past 5 days (past-only). Also y_star_bps(threshold_bps=15). Values c and bps come from revision/PREREG.md.
- find_barrier_for_rate(target_rate): bisection on k for standard TBM.
Tests on synthetic data: random scores give pr_lift≈1, nap≈0, bss<=0; perfect scores give nap=1.
```

### P5 — Experiment modules (3 ชม.)
```text
Phase P5. Add, each runnable as python -m src.<module> and as a run_all phase:
1. src/label_experiments.py — E1–E4: for each LABEL_VARIANT train LightGBM/XGBoost/RF (fixed params, no tuning) under 5-fold purged CV, save OOF; evaluate each on its own label (prevalence_metrics) AND on y_star; bootstrap diffs vs A0 and vs A5. E4 grid: m in {2.0,2.5,3.0,3.5,4.0}, H in {30,60,120} one-at-a-time, plus full factorial q {(0.2,0.8),(0.25,0.75),(0.33,0.67)} x λ-set {as-run, paper, mild 0.9/1/1.1, inverse} x window {100, 480, 1440} (36 configs); LightGBM, with XGBoost on the 5 best/worst configs. Each config is cached by a hash so a crashed job resumes where it stopped. Output experiments/*.csv.
2. models_dl.py — add "transformer": learned positional embedding, TransformerEncoder 2 layers, d_model 64, nhead 4, ff 128, dropout 0.1, last-token head; same training loop. Also add "tcn": 3 dilated causal Conv1d blocks (channels 64, kernel 3, dilations 1/2/4) + global average pool head. models_ml.py — add "logreg" (L2, class_weight balanced, C tuned in inner CV).
3. src/walk_forward.py — E7: monthly test blocks 2021-01..2025-03, expanding train restricted to events with t1 < test start, retrain every {1, 3, 12} months or never; LightGBM for all schedules, GRU for {never, 3 months}; save monthly metrics + feature PSI vs training window. Deployment metrics for LightGBM, XGBoost, GRU, Transformer: serialized size (joblib / torch state_dict), peak RSS during scoring (psutil), single-event latency p50/p99 over 1000 calls.
4. interpretability.py — E8: add to run_all after models_dl. TreeSHAP for XGBoost and LightGBM on each fold's test events (cap 20k full / 500 light): beeswarm, dependence plots for top 5, mean |SHAP| by regime. Signed IG (captum) for GRU per fold model, baseline = training-fold mean, cap 5k events: signed mean per feature + time-step heatmap. Spearman between SHAP and IG rankings.
5. src/significance.py — E6: bootstrap CI + DeLong for GRU vs XGBoost, GRU vs LSTM, Transformer vs GRU on pooled OOF; lookback ablation L in {5,10,20,40} for GRU (full mode only). Lag-feature trees: XGBoost/LightGBM with, for the 6 top features, lags 1..5 and rolling mean/std over the previous 20 events — tests whether GRU's edge is temporal context or architecture.
6. src/market_transfer.py — E10: for FCD_MARKET=ETHUSD run the pipeline with the EURUSD parameters unchanged, then A0, A1, A5 (+ A3) with LightGBM, XGBoost, GRU; E1 metrics + Y*; save to results/revision_<mode>/ETHUSD/. A summary table compares EURUSD vs ETHUSD side by side.
```

### P5.5 — Resource safety (เพิ่ม 20 ต.ค. หลังเครื่องดับตอน P6)
สาเหตุ: `RandomizedSearchCV(n_jobs=-1)` × `LGBMClassifier(n_jobs=-1)` = 8 processes × 8 threads บน M1 8 GB และ run_all รันทุก phase ใน process เดียว (runpy) ทำให้ memory สะสม + lightgbm/xgboost/torch โหลด OpenMP คนละตัวใน process เดียวกัน
```text
Phase P5.5 — resource safety. The light run crashed the whole Mac (8 GB) during models_ml lgbm fold 1 with tune=True.
Root cause: nested parallelism (RandomizedSearchCV n_jobs=-1 x model n_jobs=-1) and all phases in one process via runpy.
1. config.py: N_JOBS = int(os.environ.get("FCD_N_JOBS", 2 if LIGHTWEIGHT_MODE else -1)). Use exactly ONE level of parallelism:
   search/CV wrappers (RandomizedSearchCV, any joblib.Parallel) use n_jobs=1; models (LGBM, XGB, RF, LogReg) use n_jobs=N_JOBS. Remove every hardcoded n_jobs=-1 in src/ and config.py.
2. run_all.py: set OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS = N_JOBS (as str) at the very top BEFORE importing numpy/sklearn/lightgbm/torch; torch.set_num_threads(N_JOBS) in models_dl.
3. run_all.py: run each phase as its own subprocess (subprocess.run([sys.executable, "-m", module], env=os.environ, check=False)), log return code, continue to the next phase on failure (same DONE-marker logic as run_full.sh). Add --only PHASE.
4. Light budgets: tuning n_iter=2 and inner CV 3 folds; RF n_estimators=100; DL batch 64, epochs 3; SHAP/IG 500; bootstrap 50; E4 2 configs; walk-forward 3 months.
5. Memory log: after each fold and each phase, log current and peak RSS (psutil) to results/.../logs/memory.log. Add a guard: if available system memory < 1.0 GB, log an error and stop the current phase cleanly (raise) instead of letting macOS freeze.
6. DL in light mode: default device cpu (FCD_DL_DEVICE overrides); keep auto CUDA>MPS>CPU in full mode.
Test: FCD_MODE=light python run_all.py --only models_ml while I watch Activity Monitor; report peak RSS per model. Then run the remaining phases one by one with --only.
```

### P5.6 — Tiny mode สำหรับทดสอบ code path บน M1 (เพิ่ม 20 ต.ค.)
```text
Phase P5.6 — add FCD_MODE=tiny: a code-path test only (numbers are meaningless), must finish the whole chain in < 20 min and stay < 500 MB RSS.
- tiny inherits light, then overrides: SAMPLE_ROWS=100_000; N_JOBS=1; no hyperparameter tuning (tune=False); inner threshold CV 2 folds; LGBM/XGB n_estimators=20; RF n_estimators=20, max_depth=4; LogReg max_iter=200.
- DL (RNN/LSTM/GRU/Transformer/TCN): device cpu, epochs=1, hidden/d_model=16, batch 32, lookback 10; lookback ablation only L in {5,10}.
- SHAP/IG samples=50; BOOTSTRAP_N=10; E4 = 1 config one-at-a-time + 1 factorial config; walk-forward = 1 test month, retrain schedules {never, 1 month}; significance on what exists.
- ETHUSD in tiny uses the same caps.
- Outputs go to results/revision_tiny/<MARKET>/ with suffix _TINY.
- Add scripts/tiny_test.sh: runs every phase with --only, one at a time, for EURUSD then ETHUSD, prints PASS/FAIL per phase and the error tail for failures, and continues on failure. At the end print a summary table.
Do not change any full-mode default.
```
รันทีละ phase ด้วย `--only` ปิดแอปอื่นทั้งหมด เสียบสายชาร์จ เปิด Activity Monitor ไว้ ถ้า FAIL ให้ส่ง error tail ให้ Claude Code แก้ แล้วรันเฉพาะ phase นั้นซ้ำ

### P5.7 — แก้ silent failures ที่พบจาก tiny_test (เพิ่ม 20 ต.ค. 17:30)
```text
Phase P5.7. tiny_test reports PASS for every phase, but several sub-experiments failed silently (caught exceptions logged as WARNING). Fix all of them, then make silent failures impossible.
1. label_experiments.py E4: "cusum_filter() got an unexpected keyword argument 'threshold_multiplier'" -> every m != 3.0 config is skipped. Call cusum_filter with its real signature (check src/cusum.py) so m in {2.0,2.5,3.0,3.5,4.0} all run. This answers reviewer R3#4 and is P0.
2. market_transfer.py E10: "cannot import name '_get_class_weights_tensor' from 'src.models_dl'" -> all DL variants on ETHUSD are skipped. Use the existing pos_weight logic in models_dl.py (or add that helper there) so GRU runs for A0/A1/A3/A5.
3. e1_e3_summary.csv: pr_auc_ystar and mcc_ystar are NaN for all 18 rows -> the Y* evaluation (E2, reviewer R5#8) is not working. Fix the alignment of OOF event_time with the Y* series (timezone/index mismatch is the usual cause). Also add roc_auc_ystar, nap_ystar, prevalence_ystar and bootstrap diffs on Y* (A1-A0, A1-A5, A1-A3), because PREREG uses MCC, nap and ROC-AUC on Y*.
4. Log the Y* positive rate for each market. If it is above 50% in light mode, print a clear WARNING (Y* is meant to be a stress target; we may need c=3.0).
5. interpretability.py: captum is missing on my Mac. Install it in my environment (pip install captum) and make missing captum a hard error in full mode (no silent skip). Check the "Mean of empty slice" warnings at lines ~798-842 (probably an empty regime group); handle empty groups explicitly.
6. No more silent failures: every try/except around an experiment, variant, config or model must append to results/.../FAILURES.csv (phase, item, error). run_all.py exits non-zero for a phase if that phase added any failure. In tiny/light mode this makes tiny_test show FAIL. In full mode the chain continues, but run_full.sh prints FAILURES.csv at the end.
7. tiny_test.sh: after each phase, also fail if any expected output is missing or if any key metric column is entirely NaN (check e1_e3_summary, e4_summary has 5 m values + 3 H values + factorial rows, e10 contains DL rows for ETHUSD).
Then rerun scripts/tiny_test.sh and show me the summary table plus FAILURES.csv (must be empty).
```

### P6 — Lightweight end-to-end + sanity gate (1–2 ชม.)
```text
Phase P6. Run FCD_MODE=light python run_all.py end to end, then check every item of the sanity checklist in revision/REVISION_PLAN.md section 4 and report pass/fail per item with numbers. Fix failures before declaring done. Report total runtime per phase.
```

## 4. Sanity checklist (gate ของ lightweight)

- [ ] test_labeling ผ่านทั้ง 4 ข้อ (รันบน full df_clean)
- [ ] ทุก label variant log positive rate; A3 regime proportions ตรง A1; A5 positive rate ห่าง A1 ไม่เกิน 0.5 pp
- [ ] OOF ทุกไฟล์: test event ปรากฏครั้งเดียวต่อโมเดล, ไม่มี NaN, ไม่มี event ใดอยู่ทั้ง train และ test ใน fold เดียวกัน
- [ ] โมเดลสุ่มได้ pr_lift ≈ 1 และ bss ≤ 0
- [ ] ไม่มีไฟล์ใน `data/processed/EURUSD/full/` ถูกแก้ (ตรวจ mtime)
- [ ] ทุกตาราง/รูปมี suffix _LIGHT และ manifest.json
- [ ] Transformer, TCN, LogReg, walk-forward, SHAP, IG, significance รันจบไม่ error
- [ ] FCD_MARKET=ETHUSD รันจบใน light mode และเขียนผลแยกโฟลเดอร์
- [ ] scripts/hpc_smoke.sh ผ่านบน M1 และรันซ้ำแล้ว skip ขั้นที่เสร็จแล้วได้
- [ ] เวลารวม lightweight < 1.5 ชม. บน M1

## 5. วันที่ 2 — package สำหรับอาจารย์รันบน HPC

เป้าหมาย: อาจารย์รันคำสั่งเดียวแล้วได้ผลครบ โดยไม่ต้องแก้โค้ดและไม่ต้องถามเรา

```text
Phase P7. Prepare an HPC hand-off package for my advisor, who will run it without my help.
1. scripts/run_full.sh: runs, in order and each in its own try-block so one failure does not stop the rest,
   (a) FCD_MARKET=EURUSD FCD_MODE=full python run_all.py --full
   (b) python -m src.label_experiments   (E1–E4)
   (c) python -m src.walk_forward        (E7)
   (d) python -m src.significance        (E6)
   (e) FCD_MARKET=ETHUSD: pipeline + python -m src.market_transfer (E10)
   (f) python -m src.make_tables
   Each step writes a DONE marker; re-running the script skips finished steps (resume after crash/timeout).
2. scripts/hpc_smoke.sh: the same chain in light mode with tiny budgets (< 10 min) to check the HPC environment first.
3. scripts/slurm_template.sh with placeholders for partition/GPU/time (my advisor fills them), and the same commands without SLURM for a plain GPU server.
4. environment: requirements_lock.txt from my working env (pip freeze), python version, a check_env.py that verifies torch/CUDA, lightgbm, xgboost, shap, captum versions and data files (with sha256 of both raw CSVs).
5. README_HPC.md (English, short): what to install, the two commands (smoke, full), expected runtime per step, where outputs go, which folder to zip and send back (results/revision_full/ only — no data).
6. Devices: auto-select CUDA > MPS > CPU; never hardcode a path or device.
Then run scripts/hpc_smoke.sh locally on my M1 and show me it passes end to end.
```
เวลาที่คาดบน HPC (อ้างอิง results_2): main pipeline 2–4 ชม., label experiments รวม E4 36 configs 3–6 ชม., walk-forward ที่มี GRU 3–6 ชม., ETH ~1 ชม. → แจ้งอาจารย์ว่ารวมราว 10–16 ชม. (รันข้ามคืนได้)

## 6. วันที่ 3 — ตาราง/รูปจาก OOF

```text
Phase P8. src/make_tables.py builds every revised table and figure ONLY from results/revision_full (OOF, experiments csv, manifest). No numbers typed by hand. Output a single results/revision_full/RESULTS_SUMMARY.md listing each table with its source file.
```
