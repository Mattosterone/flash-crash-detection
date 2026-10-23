# Flash Crash Detection — HPC Run Guide

This guide is for running the full paper experiments on an HPC server.
All code is ready; no code changes are needed.

---

## 1. Setup

### Clone and enter the repo
```bash
git clone <REPO_URL> flash-crash-detection
cd flash-crash-detection
git checkout revision-1
```

### Install dependencies
```bash
pip install -r requirements_lock.txt
# For CUDA PyTorch (replace cu121 with your CUDA version):
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Or with conda:
```bash
conda create -n fcd python=3.12
conda activate fcd
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
pip install -r requirements_lock.txt
```

### Copy raw data files
The CSV files are sent separately (they are git-ignored — not in the repo).
Place both in `data/raw/`:

| File | Size | SHA-256 |
|------|------|---------|
| `data/raw/EURUSD_1.csv` | 128 MB | `fb5a768d609c5b58a74916d71e25b4036e28b2632e949a706c6d65cc5e30826b` |
| `data/raw/ETHUSD_1.csv` | 7.4 MB | `672c261c71e8b09e798a5f7f267caa34d716d65bac6371b7eb221355cd302d26` |

`check_env.py` will verify both sizes and checksums before the pipeline runs.

---

## 2. Verify the environment

```bash
python check_env.py
```

This checks Python version, CUDA, all package versions, and data file checksums.
Fix any `FAIL` items before proceeding.

---

## 3. Smoke test (~10 minutes)

Run this first to confirm the pipeline works end-to-end.
Default mode is `tiny` (minimal budgets — fast code-path check).
Use `SMOKE_MODE=light` on HPC nodes where tiny budgets produce empty outputs.

```bash
# Tiny mode (default — fastest, for CI / quick check):
bash scripts/hpc_smoke.sh

# Light mode (larger budgets — recommended on HPC before full run):
SMOKE_MODE=light bash scripts/hpc_smoke.sh
```

Outputs land under `results/revision_${SMOKE_MODE}/`.
If any step fails, check the log in `results/revision_${SMOKE_MODE}/EURUSD/logs/`.
Fix the issue and re-run — completed steps are skipped automatically.

---

## 4. Full run (~12–16 hours)

Once the smoke test passes:

```bash
bash scripts/run_full.sh
```

Every phase runs as its own step (`run_all.py --full --only <phase>`) with its own
DONE marker.  A failed phase is skipped on re-run; all other phases continue.

### With SLURM

Fill in the placeholders in `scripts/slurm_template.sh` (partition, GPU, memory, time)
and submit:

```bash
sbatch scripts/slurm_template.sh
```

---

## 5. Expected runtimes (GPU server with A100/V100)

| Phase | Description | Expected time |
|-------|-------------|--------------|
| `pipeline` | Data → CUSUM → Labeling | ~10 min |
| `features` | Feature engineering (18 features) | ~5 min |
| `models_ml` | LightGBM / XGBoost / RF (nested CV, tuned) | ~2 h |
| `models_dl` | RNN / LSTM / GRU (5-fold, early stopping) | ~4–6 h |
| `evaluation` | Table 4/5 + Figures 4–6 | ~1 h |
| `robustness` | Table 8 + Figure 10 | ~30 min |
| `label_experiments` | E1–E4: label variants + sensitivity grid | ~3–5 h |
| `walk_forward` | E7: monthly walk-forward, 4 retrain schedules | ~3–5 h |
| `interpretability` | E8: SHAP + Integrated Gradients | ~30 min |
| `significance` | E6: bootstrap CI, DeLong tests, ablations | ~1–2 h |
| `market_transfer` (ETHUSD) | E10: cross-market transfer | ~1–2 h |
| `final` | Tables 1/2/6 + Figures 2/3/8 | ~1 min |
| `make_tables` | Assemble all tables and figures from OOF parquets | ~5 min |
| **Total** | | **~10–16 h** |

---

## 6. Output locations

| Location | Contents |
|----------|----------|
| `results/revision_full/EURUSD/` | EURUSD paper results |
| `results/revision_full/EURUSD/tables/` | CSV tables (Table 1–8) |
| `results/revision_full/EURUSD/figures/` | PDF/PNG figures |
| `results/revision_full/EURUSD/oof/` | OOF prediction parquets (per model/variant) |
| `results/revision_full/EURUSD/experiments/` | E1–E4, E7 experiment CSVs |
| `results/revision_full/EURUSD/logs/` | Phase logs, memory.log, FAILURES.csv |
| `results/revision_full/ETHUSD/` | ETHUSD paper results (same structure) |

---

## 7. What to send back

**Zip only the results folder — do NOT include data/ (too large):**

```bash
zip -r results_revision_full_$(date +%Y%m%d).zip results/revision_full/
```

Send the zip file. Do not include:
- `data/` directory
- `data/processed/` directory
- Python caches (`__pycache__/`, `*.pyc`)

---

## 8. Troubleshooting

### CUDA out of memory
Set `FCD_DL_DEVICE=cpu` to force CPU for all DL phases:
```bash
FCD_DL_DEVICE=cpu bash scripts/run_full.sh
```
To keep GPU for ML but reduce DL memory use, lower the DL batch size:
```bash
FCD_DL_BATCH_SIZE=32 bash scripts/run_full.sh
```
Do NOT set `FCD_MODE=light` for DL — that changes the dataset size and
invalidates the paper results.

### A step failed — how to retry just that step?
```bash
# Remove the DONE marker for that step, then re-run the script:
rm results/revision_full/EURUSD/logs/done/<step_name>.done
bash scripts/run_full.sh
```

### Check which steps are done
```bash
ls results/revision_full/EURUSD/logs/done/
ls results/revision_full/ETHUSD/logs/done/
```

### View live progress
```bash
# Replace <phase> with e.g. models_dl, walk_forward, etc.
tail -f results/revision_full/EURUSD/logs/<phase>.log
```

### FAILURES.csv
Silent failures (caught exceptions inside a phase) are logged here:
```
results/revision_full/EURUSD/FAILURES.csv
results/revision_full/ETHUSD/FAILURES.csv
```
Both files are printed automatically at the end of `run_full.sh`.

---

## 9. Device selection

Device is selected automatically at runtime: **CUDA → MPS (Apple) → CPU**.
No code changes needed. Verify with `python check_env.py`.
