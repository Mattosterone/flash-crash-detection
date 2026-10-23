"""
make_tables.py — P8: Assemble all revised tables and figures from OOF parquets.

Reads ONLY from results/revision_full/<MARKET>/ (or the current RUN_MODE dir).
No numbers are typed by hand — every cell comes from a file.

Outputs a RESULTS_SUMMARY.md listing each table with its source file.

Usage:
  python -m src.make_tables
  FCD_MODE=full python -m src.make_tables
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.utils import setup_logging

logger = setup_logging(__name__)


def main() -> None:
    logger.info(
        "make_tables | RUN_MODE=%s  MARKET=%s", config.RUN_MODE, config.MARKET
    )

    # ── Delegate to generate_remaining.py for legacy table/figure generation ──
    # generate_remaining.py reads from processed data and OOF files and writes
    # tables/figures to config.TABLES_DIR / config.FIGURES_DIR.
    legacy_script = config.PROJECT_ROOT / "generate_remaining.py"
    if legacy_script.exists():
        logger.info("Running generate_remaining.py for legacy tables/figures …")
        import runpy
        runpy.run_path(str(legacy_script), run_name="__main__")
    else:
        logger.warning(
            "generate_remaining.py not found — skipping legacy table generation"
        )

    # ── Collect source-file mapping ──────────────────────────────────────────
    table_sources: list[dict] = []

    def _register(label: str, path: Path) -> None:
        exists = path.exists()
        table_sources.append({
            "label": label,
            "path": str(path.relative_to(config.PROJECT_ROOT)),
            "exists": exists,
        })
        if exists:
            logger.info("  [OK] %-35s  %s", label, path.name)
        else:
            logger.warning("  [MISSING] %-35s  %s", label, path)

    # Tables
    for csv_name, label in [
        ("table1_dataset_summary.csv",        "Table 1: Dataset summary"),
        ("table2_class_distribution.csv",     "Table 2: Class distribution"),
        ("table3_main_performance.csv",       "Table 3: Main performance (6 models)"),
        ("table4_label_comparison.csv",       "Table 4: Standard vs adaptive"),
        ("table5_leakage_comparison.csv",     "Table 5: Leakage inflation"),
        ("table6_top_features.csv",           "Table 6: Top features per model family"),
        ("table7_computational.csv",          "Table 7: Computational feasibility"),
        ("table8_robustness.csv",             "Table 8: Robustness checks"),
    ]:
        _register(label, config.TABLES_DIR / csv_name)

    # Experiment CSVs (E1–E4)
    for csv_name, label in [
        ("e1_e3_summary.csv",                "E1–E3: Label variant ablation"),
        ("e4_summary.csv",                   "E4: Sensitivity grid"),
        ("e1_e3_bootstrap_diffs.csv",        "E1–E3: Bootstrap diffs"),
        ("ystar_sanity.csv",                 "Y* sanity check"),
        ("ystar_all_c.csv",                  "Y* ROC-AUC across all c values"),
        ("ystar_primary_c.json",             "Y* primary c selection"),
    ]:
        _register(label, config.EXPERIMENTS_DIR / csv_name)

    # Figures
    for fig_name, label in [
        ("figure2_pr_curves.png",            "Figure 2: PR curves"),
        ("figure3_model_ranking.png",        "Figure 3: Model ranking"),
        ("figure4_class_distribution.png",   "Figure 4: Class distribution"),
        ("figure5_performance_diff.png",     "Figure 5: Performance difference"),
        ("figure6_leakage.png",              "Figure 6: Leakage inflation"),
        ("figure7_shap_summary.png",         "Figure 7: SHAP summary"),
        ("figure8_ig_summary.png",           "Figure 8: Integrated Gradients"),
        ("figure9_local_explanation.png",    "Figure 9: Local explanation"),
        ("figure10_sensitivity.png",         "Figure 10: Sensitivity analysis"),
    ]:
        _register(label, config.FIGURES_DIR / fig_name)

    # ── Write RESULTS_SUMMARY.md ─────────────────────────────────────────────
    summary_path = config.RESULTS_DIR / "RESULTS_SUMMARY.md"
    n_ok = sum(1 for t in table_sources if t["exists"])
    n_missing = len(table_sources) - n_ok

    with open(summary_path, "w") as fh:
        fh.write(f"# Results Summary\n\n")
        fh.write(f"RUN_MODE: `{config.RUN_MODE}`  |  MARKET: `{config.MARKET}`\n\n")
        fh.write(f"**{n_ok} / {len(table_sources)} outputs present** "
                 f"({n_missing} missing)\n\n")
        fh.write("| Output | File | Status |\n")
        fh.write("|--------|------|--------|\n")
        for t in table_sources:
            status = "✓" if t["exists"] else "MISSING"
            fh.write(f"| {t['label']} | `{t['path']}` | {status} |\n")

    logger.info("RESULTS_SUMMARY.md written -> %s", summary_path)
    logger.info(
        "make_tables complete: %d/%d outputs present", n_ok, len(table_sources)
    )

    if n_missing > 0:
        logger.warning(
            "%d output(s) still missing — check earlier phase logs", n_missing
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
