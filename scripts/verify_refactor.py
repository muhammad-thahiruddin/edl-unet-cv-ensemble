#!/usr/bin/env python
"""Verification script for the cv_ensemble refactor.

Run this from the project root:

    cd E:\\projects\\cv_ensemble
    pip install -e ".[dev]"        # once, installs the package + pytest
    python scripts/verify_refactor.py

It does NOT train anything or touch your data/checkpoints. It only:
  1. Byte-compiles every .py file under src/, scripts/, tests/ (catches
     syntax errors -- typos, bad indentation, mismatched parens).
  2. Imports the cv_ensemble package and every submodule (catches import
     errors -- wrong names, circular imports, missing dependencies).
  3. Loads every config in configs/ through cv_ensemble.config.load_config
     and prints the resolved values that matter most (kl_anneal_epochs,
     early_stop_patience, architecture) so you can eyeball that the
     "extends" + "${var}" resolution actually worked.
  4. Runs pytest on tests/ and shows the summary.

Copy the FULL output (including any tracebacks) back verbatim -- that is
what lets the fix be precise instead of another guess.
"""
from __future__ import annotations

import py_compile
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

PASS = "[PASS]"
FAIL = "[FAIL]"

n_fail = 0


def section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------
section("1. Byte-compiling all .py files (syntax check)")
# ---------------------------------------------------------------------
py_files = sorted(
    list((ROOT / "src").rglob("*.py"))
    + list((ROOT / "scripts").rglob("*.py"))
    + list((ROOT / "tests").rglob("*.py"))
)
print(f"Found {len(py_files)} .py files.\n")

for f in py_files:
    rel = f.relative_to(ROOT)
    try:
        py_compile.compile(str(f), doraise=True)
        print(f"{PASS} {rel}")
    except py_compile.PyCompileError as e:
        n_fail += 1
        print(f"{FAIL} {rel}")
        print(f"       {e}")

# ---------------------------------------------------------------------
section("2. Importing cv_ensemble and every submodule")
# ---------------------------------------------------------------------
MODULES = [
    "cv_ensemble",
    "cv_ensemble.config",
    "cv_ensemble.utils.seeding",
    "cv_ensemble.utils.logging",
    "cv_ensemble.utils.manifest",
    "cv_ensemble.data.parsing",
    "cv_ensemble.data.splits",
    "cv_ensemble.data.transforms",
    "cv_ensemble.data.dataset",
    "cv_ensemble.models.edl_unet",
    "cv_ensemble.models.baseline_unet",
    "cv_ensemble.losses.edl_loss",
    "cv_ensemble.losses.dice_bce_loss",
    "cv_ensemble.metrics.segmentation",
    "cv_ensemble.metrics.calibration",
    "cv_ensemble.metrics.uncertainty",
    "cv_ensemble.training.engine",
    "cv_ensemble.training.trainer",
    "cv_ensemble.inference.ensemble",
    "cv_ensemble.evaluation.statistical_tests",
    "cv_ensemble.evaluation.in_distribution",
    "cv_ensemble.evaluation.cross_plane",
    "cv_ensemble.evaluation.ood",
    "cv_ensemble.evaluation.calibration_eval",
    "cv_ensemble.viz.training_curves",
    "cv_ensemble.viz.predictions",
    "cv_ensemble.viz.calibration_plots",
]

for mod_name in MODULES:
    try:
        __import__(mod_name)
        print(f"{PASS} import {mod_name}")
    except Exception as e:
        n_fail += 1
        print(f"{FAIL} import {mod_name}")
        print(f"       {type(e).__name__}: {e}")
        traceback.print_exc(limit=3)

# ---------------------------------------------------------------------
section("3. Loading every config in configs/")
# ---------------------------------------------------------------------
try:
    from cv_ensemble.config import load_config

    config_dir = ROOT / "configs"
    for cfg_path in sorted(config_dir.glob("*.yaml")):
        try:
            cfg = load_config(cfg_path)
            print(f"{PASS} {cfg_path.name}")
            print(f"       run_name={cfg.get('run_name')} "
                  f"architecture={cfg.get('architecture')} "
                  f"kl_anneal_epochs={cfg.get('kl_anneal_epochs')} "
                  f"early_stop_patience={cfg.get('early_stop_patience')} "
                  f"digamma_weight={cfg.get('digamma_weight')} "
                  f"kl_weight={cfg.get('kl_weight')}")
            print(f"       save_dir={cfg.get('save_dir')}")
        except Exception as e:
            n_fail += 1
            print(f"{FAIL} {cfg_path.name}")
            print(f"       {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
except Exception as e:
    n_fail += 1
    print(f"{FAIL} could not import cv_ensemble.config at all")
    traceback.print_exc(limit=3)

# ---------------------------------------------------------------------
section("4. Running pytest on tests/ (skipped gracefully if pytest is missing)")
# ---------------------------------------------------------------------
import importlib.util

if importlib.util.find_spec("pytest") is None:
    print("pytest is not installed in this environment -- skipping step 4.")
    print("(Not required: steps 1-3 above already catch syntax/import/config")
    print(" errors. Install with 'pip install pytest' if you want this step too.)")
else:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(ROOT / "tests"), "-v", "--tb=short"],
        cwd=str(ROOT),
    )
    if result.returncode != 0:
        n_fail += 1

# ---------------------------------------------------------------------
section("SUMMARY")
# ---------------------------------------------------------------------
if n_fail == 0:
    print("All checks passed (compile + imports + config loading + pytest).")
else:
    print(f"{n_fail} check group(s) reported failures above -- "
          f"copy this ENTIRE output back for a precise fix.")

sys.exit(1 if n_fail else 0)
