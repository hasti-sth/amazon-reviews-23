"""Paths and constants shared by all Phase 2 code (single source of truth)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"      # cached raw subset (not committed)
PROC_DIR = ROOT / "data" / "processed"       # cleaned data, features, assignments (not committed)
FIG_DIR = ROOT / "figures" / "phase2"
REPORT_DIR = ROOT / "reports" / "phase2"
MODEL_DIR = ROOT / "models"                  # fitted pipelines (not committed)

CATEGORY = "Musical_Instruments"
SEED = 42

# Product-level split: StratifiedGroupKFold with 7 folds -> 1 fold test, 1 fold validation, 5 folds train (~71/14/14 %).
N_SPLIT_FOLDS = 7
TEST_FOLD, VAL_FOLD = 0, 1

# Last review date in the data; reference point for the feature "review age".
REFERENCE_DATE = "2023-09-08"

# Numbers produced in Phase 1 (reports/phase1_key_numbers.json). Phase 2 must reproduce them from the raw files.
PHASE1_EXPECTED = {
    "keyboard_items": 2133,
    "guitar_items": 6249,
    "products": 8382,
    "reviews_raw": 94146,
    "reviews_clean": 93085,
    "users": 85660,
}


def ensure_dirs():
    for folder in (INTERIM_DIR, PROC_DIR, FIG_DIR, REPORT_DIR, MODEL_DIR):
        folder.mkdir(parents=True, exist_ok=True)
