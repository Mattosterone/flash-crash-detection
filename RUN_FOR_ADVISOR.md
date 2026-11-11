# RUN_FOR_ADVISOR.md

Instructions for running the full pipeline and returning results.

## Requirements

Python 3.11 or 3.12.  Install all dependencies once:

```
pip install -r requirements.txt
```

No other setup is needed.  The pipeline runs entirely on CPU; a GPU is used
automatically if CUDA or MPS is available but is not required.

---

## Command 1 — EUR/USD (primary market)

```
python run_all.py
```

This processes `data/raw/EURUSD_1.csv` (2,207,595 rows, 2020-03-12 to
2025-03-31) through all pipeline phases and writes every table and figure to
`outputs/full/EURUSD/`.

**Expected runtimes (approximate, based on test-mode timings × 5):**

| Phase | Approximate time |
|---|---|
| pipeline | 2–3 min |
| features | 3–5 min |
| label_comparison | 90–120 min |
| models_ml | 10–20 min |
| models_dl | 20–40 min |
| significance | 1–2 min |
| interpretability | 2–5 min |
| evaluation | 5–10 min |
| robustness | 10–20 min |
| sensitivity | 60–90 min |
| walk_forward | 5–10 min |
| deployment | 2–5 min |
| operating_points | 1–2 min |
| final (make_tables) | 2–5 min |
| **Total** | **~4–6 hours** |

A failed phase prints the error and stops immediately.  To resume from a
specific phase after fixing an issue:

```
python run_all.py --from <phase_name>
```

---

## Command 2 — ETH/USD (second market)

```
python run_all.py --market ETHUSD
```

This processes `data/raw/ETHUSD_1.csv` (128,875 rows, 2026-01-01 to
2026-03-31) through the pipeline, features, and label-comparison phases.
Outputs go to `outputs/full/ETHUSD/`.

Expected runtime: **15–30 minutes**.

---

## Outputs

After both commands complete, the results are in:

```
outputs/full/
├── EURUSD/
│   ├── tables/        ← all CSV tables (Table 1 – 8 + supplementary)
│   ├── figures/       ← all PNG/PDF figures
│   ├── predictions/   ← OOF prediction parquets (one per model)
│   ├── logs/          ← per-module log files
│   └── RESULTS_INDEX.md   ← index of every file and which phase produced it
└── ETHUSD/
    ├── tables/
    ├── figures/
    ├── predictions/
    └── logs/
```

---

## What to zip and send back

Please zip and send the following two folders:

```
outputs/full/
```

You do not need to include `data/`, `data/processed/`, or any model checkpoint
files.  The zip should contain only the `outputs/full/` tree.

If the zip is large, `outputs/full/EURUSD/predictions/` can be excluded; the
CSV tables and figures are sufficient for the paper.

---

## Notes

- Test mode (`python run_all.py --test`) runs the same code on the last 20 % of
  each dataset with reduced training budgets.  It finishes in roughly 60–90
  minutes.  Test-mode numbers are for finding bugs only and must not be used
  in the paper.
- All parameters are in `config.py`.  Do not change any parameter without
  discussing it first.
- If a phase fails with `FileNotFoundError`, check that the preceding phase
  completed successfully and that its output files exist in
  `outputs/full/EURUSD/`.
