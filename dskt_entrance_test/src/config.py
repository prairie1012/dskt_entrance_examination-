"""Central configuration for paths, random seed, and feature groups."""

from __future__ import annotations

import os
from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DSKT_DATA_DIR", r"D:\DSKT\entrance_test"))

OUTPUT_DIR = PROJECT_ROOT / "outputs"
SPLITS_DIR = OUTPUT_DIR / "splits"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Reproducibility
SEED = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20  # Fraction of the full dataset (train=0.60, val=0.20, test=0.20)

# Dataset file registry
FILES = {
    "01_mri_dx": "01_mri_summary_dx.csv",
    "02_mri_mmse": "02_mri_summary_mmse.csv",
    "03_ct_reduced": "03_cortical_thickness_reduced.csv",
    "03b_ct_full": "03b_cortical_thickness_full.csv",
    "04_multi_complete": "04_multimodal_complete.csv",
    "05_multi_missing": "05_multimodal_missing.csv",
    "06_external": "06_external_hospital.csv",
}

# Column definitions
ID_COL = "SYNTH_ID"
COHORT_COL = "SYNTH_COHORT"
TARGET_DX = "DX"
DX_ORDER = ["CN", "MCI", "AD"]
ALL_TARGET_LIKE_COLS = ["DX", "DX_AD_CN", "MMSE"]
META_COLS = [ID_COL, COHORT_COL]

DEMOGRAPHIC_COLS = ["AGE", "PTGENDER", "PTEDUCAT"]
CAT_COLS = ["PTGENDER"]

RAW_MRI_COLS = [
    "Ventricles",
    "Hippocampus",
    "WholeBrain",
    "Entorhinal",
    "Fusiform",
    "MidTemp",
]
ICV_COL = "ICV"
RATIO_COLS = [f"{col}_ICV_ratio" for col in RAW_MRI_COLS]

BIOMARKER_COLS = ["ABETA", "TAU", "PTAU", "AMYLOID_PET", "FDG"]
GENETIC_COLS = ["APOE4"]
DEFAULT_SUMMARY_COLS = [
    "LH_Default_mean",
    "RH_Default_mean",
    "Bilateral_Default_mean",
    "Default_asymmetry",
    "Default_combined_mean",
]

# Feature columns strictly allowed to check missingness / model inputs (no ID, cohort, targets)
FORBIDDEN_FEATURE_COLS = set(META_COLS + ALL_TARGET_LIKE_COLS)

# Primary modeling feature set on 01_mri_summary_dx.csv (demographics + ICV-normalized ratios)
PRIMARY_FEATURES_01 = DEMOGRAPHIC_COLS + RATIO_COLS

# Path to canonical stratified ID split
SPLIT_FILE = SPLITS_DIR / "splits_by_synth_id.csv"
