"""Shared helpers for loading data, saving outputs, and canonical ID splitting."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Dict

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.model_selection import train_test_split

from config import (
    DATA_DIR,
    DX_ORDER,
    FIGURES_DIR,
    FILES,
    ID_COL,
    OUTPUT_DIR,
    SEED,
    SPLIT_FILE,
    SPLITS_DIR,
    TABLES_DIR,
    TARGET_DX,
    TEST_SIZE,
    VAL_SIZE,
)


def ensure_output_dirs() -> None:
    """Create output directories if they do not exist."""
    for directory in (OUTPUT_DIR, SPLITS_DIR, TABLES_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_csv(key: str) -> pd.DataFrame:
    """Load one of the entrance test CSV files by registry key."""
    if key not in FILES:
        raise KeyError(f"Unknown dataset key: {key}. Expected one of {list(FILES)}")
    path = DATA_DIR / FILES[key]
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}\n"
            f"Check DATA_DIR in src/config.py or set env var DSKT_DATA_DIR."
        )
    return pd.read_csv(path)


def save_table(df: pd.DataFrame, filename: str, index: bool = False) -> Path:
    """Save a DataFrame to outputs/tables/."""
    ensure_output_dirs()
    out_path = TABLES_DIR / filename
    df.to_csv(out_path, index=index, encoding="utf-8-sig")
    print(f"[Saved table]  {out_path}")
    return out_path


def save_figure(fig: matplotlib.figure.Figure, filename: str) -> Path:
    """Save a matplotlib figure to outputs/figures/ and close it."""
    ensure_output_dirs()
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[Saved figure] {out_path}")
    return out_path


def get_or_create_splits(df_01: pd.DataFrame | None = None, force: bool = False) -> pd.DataFrame:
    """Create or load the canonical stratified train/val/test split by SYNTH_ID.

    Ensures all rows sharing the same SYNTH_ID stay in the same split.
    """
    ensure_output_dirs()
    if SPLIT_FILE.exists() and not force:
        splits = pd.read_csv(SPLIT_FILE)
        return splits

    if df_01 is None:
        df_01 = load_csv("01_mri_dx")

    unique_df = df_01[[ID_COL, TARGET_DX]].drop_duplicates(subset=[ID_COL]).copy()
    if unique_df[ID_COL].isna().any():
        raise ValueError(f"Missing values found in {ID_COL}.")
    if unique_df[TARGET_DX].isna().any():
        raise ValueError(f"Missing values found in {TARGET_DX}.")

    # Verify no conflicting DX label for the same SYNTH_ID
    n_labels_per_id = df_01.groupby(ID_COL)[TARGET_DX].nunique()
    if (n_labels_per_id > 1).any():
        bad_ids = n_labels_per_id[n_labels_per_id > 1].index.tolist()[:5]
        raise ValueError(f"Conflicting {TARGET_DX} labels for IDs: {bad_ids}")

    # Step 1: hold out test set
    dev_df, test_df = train_test_split(
        unique_df,
        test_size=TEST_SIZE,
        stratify=unique_df[TARGET_DX],
        random_state=SEED,
    )
    # Step 2: split remaining dev set into train and val
    relative_val_size = VAL_SIZE / (1.0 - TEST_SIZE)
    train_df, val_df = train_test_split(
        dev_df,
        test_size=relative_val_size,
        stratify=dev_df[TARGET_DX],
        random_state=SEED,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    splits = pd.concat([train_df, val_df, test_df], ignore_index=True)
    splits = splits.sort_values(ID_COL).reset_index(drop=True)

    # Sanity check: zero overlap across splits
    split_sets = {
        name: set(grp[ID_COL]) for name, grp in splits.groupby("split")
    }
    assert not (split_sets["train"] & split_sets["val"])
    assert not (split_sets["train"] & split_sets["test"])
    assert not (split_sets["val"] & split_sets["test"])

    splits.to_csv(SPLIT_FILE, index=False, encoding="utf-8-sig")
    print(f"[Saved split]  {SPLIT_FILE} (n_unique_ids={len(splits)}, seed={SEED})")
    return splits


def attach_split(df: pd.DataFrame, splits: pd.DataFrame | None = None) -> pd.DataFrame:
    """Merge canonical split column onto any internal DataFrame using SYNTH_ID."""
    if splits is None:
        splits = get_or_create_splits()
    merged = df.merge(splits[[ID_COL, "split"]], on=ID_COL, how="left", validate="m:1")
    unmatched = int(merged["split"].isna().sum())
    if unmatched > 0:
        print(f"[Warning] {unmatched} rows did not match canonical split IDs.")
    return merged


def split_class_summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Return sample count and percentage per DX class within each split."""
    ct = pd.crosstab(splits["split"], splits[TARGET_DX]).reindex(
        index=["train", "val", "test"],
        columns=DX_ORDER,
        fill_value=0,
    )
    ct["total"] = ct.sum(axis=1)
    for cls in DX_ORDER:
        ct[f"{cls}_pct"] = (ct[cls] / ct["total"] * 100.0).round(2)
    return ct.reset_index()


def write_environment_info() -> Dict[str, object]:
    """Save library versions, seed, and data path to outputs/environment_info.json."""
    ensure_output_dirs()
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "data_dir": str(DATA_DIR),
        "seed": SEED,
        "packages": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
    }
    out_path = OUTPUT_DIR / "environment_info.json"
    out_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved env]    {out_path}")
    return info
