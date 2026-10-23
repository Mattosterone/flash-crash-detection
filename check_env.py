#!/usr/bin/env python
"""
check_env.py — Verify the HPC environment before running the full pipeline.

Checks:
  - Python version (≥ 3.10)
  - PyTorch + CUDA / MPS availability
  - LightGBM, XGBoost, SHAP, captum versions
  - Required data files with SHA-256 checksums

Usage:
  python check_env.py

Exit code 0 = all checks passed.
Exit code 1 = one or more checks FAILED.
"""

import hashlib
import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ─────────────────────────────────────────────────────────────────────────────
# Expected SHA-256 checksums (computed on the developer's M1 MacBook Air).
# If the HPC received a different copy of the raw CSVs, update these values.
# ─────────────────────────────────────────────────────────────────────────────
EXPECTED_SHA256 = {
    "data/raw/EURUSD_1.csv": "fb5a768d609c5b58a74916d71e25b4036e28b2632e949a706c6d65cc5e30826b",
    "data/raw/ETHUSD_1.csv": "672c261c71e8b09e798a5f7f267caa34d716d65bac6371b7eb221355cd302d26",
}

# Minimum required versions (non-strict — newer is fine)
MIN_VERSIONS = {
    "torch":      (2, 0),
    "lightgbm":   (4, 0),
    "xgboost":    (1, 7),
    "sklearn":    (1, 3),
    "shap":       (0, 40),
    "captum":     (0, 6),
    "pandas":     (2, 0),
    "numpy":      (1, 24),
    "scipy":      (1, 10),
    "psutil":     (5, 9),
    "pyarrow":    (12, 0),
}

IMPORT_ALIASES = {
    "sklearn": "sklearn",
    "torch": "torch",
}

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"
INFO = "\033[96m INFO\033[0m"
WARN = "\033[93m WARN\033[0m"


def _version_tuple(version_str: str) -> tuple:
    """Parse 'X.Y.Z.something' → (X, Y, Z)."""
    parts = []
    for p in version_str.split(".")[:3]:
        try:
            parts.append(int(p))
        except ValueError:
            break
    return tuple(parts)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    n_fail = 0
    print("=" * 60)
    print("  Flash Crash Detection — Environment Check")
    print(f"  {platform.platform()}")
    print("=" * 60)

    # ── Python version ────────────────────────────────────────────────────────
    py_ver = sys.version_info
    ok = py_ver >= (3, 10)
    tag = PASS if ok else FAIL
    print(f"[{tag}] Python {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if not ok:
        print("       Requires Python ≥ 3.10")
        n_fail += 1

    # ── Package versions ──────────────────────────────────────────────────────
    print()
    print("  Package versions:")
    for pkg, min_ver in MIN_VERSIONS.items():
        import_name = IMPORT_ALIASES.get(pkg, pkg)
        try:
            mod = importlib.import_module(import_name)
            ver_str = getattr(mod, "__version__", "0.0.0")
            ver_tup = _version_tuple(ver_str)
            ok = ver_tup >= min_ver
            tag = PASS if ok else FAIL
            print(f"  [{tag}] {pkg:<12} {ver_str}")
            if not ok:
                print(f"         Requires ≥ {'.'.join(str(v) for v in min_ver)}")
                n_fail += 1
        except ImportError as exc:
            print(f"  [{FAIL}] {pkg:<12} NOT INSTALLED ({exc})")
            n_fail += 1

    # ── PyTorch device availability ───────────────────────────────────────────
    print()
    print("  Compute devices:")
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            n_gpus = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  [{PASS}] CUDA available — {n_gpus} GPU(s): {gpu_name}")
        else:
            print(f"  [{WARN}] CUDA not available")

        try:
            mps_ok = torch.backends.mps.is_available()
            if mps_ok:
                print(f"  [{INFO}] MPS (Apple Silicon) available")
        except AttributeError:
            mps_ok = False

        if not cuda_ok and not mps_ok:
            print(f"  [{WARN}] Only CPU available — DL training will be slow")

    except ImportError:
        pass  # already caught above

    # ── LightGBM device ───────────────────────────────────────────────────────
    try:
        import lightgbm as lgb
        devices = lgb.basic.get_device_type() if hasattr(lgb.basic, "get_device_type") else "n/a"
        print(f"  [{INFO}] LightGBM device: {devices}")
    except Exception:
        pass

    # ── Data files ────────────────────────────────────────────────────────────
    print()
    print("  Data files:")
    for rel_path, expected_sha in EXPECTED_SHA256.items():
        full_path = ROOT / rel_path
        if not full_path.exists():
            print(f"  [{FAIL}] {rel_path}  NOT FOUND")
            n_fail += 1
            continue
        size_mb = full_path.stat().st_size / (1 << 20)
        print(f"  [{INFO}] {rel_path}  ({size_mb:.1f} MB) — computing SHA-256…", end="", flush=True)
        actual_sha = _sha256(full_path)
        if actual_sha == expected_sha:
            print(f"\r  [{PASS}] {rel_path}  ({size_mb:.1f} MB)  SHA-256 OK")
        else:
            print(f"\r  [{FAIL}] {rel_path}  SHA-256 MISMATCH")
            print(f"         expected: {expected_sha}")
            print(f"         actual:   {actual_sha}")
            n_fail += 1

    # ── Quick import test (critical src modules) ───────────────────────────────
    print()
    print("  Core module imports:")
    critical_modules = [
        "config",
        "src.data_prep",
        "src.cusum",
        "src.labeling",
        "src.features",
        "src.purged_cv",
        "src.models_ml",
        "src.models_dl",
        "src.evaluation",
        "src.targets",
        "src.stats",
        "src.label_experiments",
        "src.walk_forward",
        "src.significance",
        "src.market_transfer",
    ]
    sys.path.insert(0, str(ROOT))
    for mod_name in critical_modules:
        try:
            importlib.import_module(mod_name)
            print(f"  [{PASS}] import {mod_name}")
        except Exception as exc:
            print(f"  [{FAIL}] import {mod_name}  →  {exc}")
            n_fail += 1

    # ── Final verdict ─────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    if n_fail == 0:
        print(f"  [{PASS}] All checks passed — environment is ready.")
        print("  Next: bash scripts/hpc_smoke.sh")
    else:
        print(f"  [{FAIL}] {n_fail} check(s) FAILED — fix before running run_full.sh")
    print("=" * 60)

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
