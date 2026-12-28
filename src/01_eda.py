# %% [markdown]
# # Bước 1: Hiểu dữ liệu, kiểm tra trùng ID, tạo split chuẩn và EDA bảng `01`
# Chạy script này đầu tiên để sinh bảng tổng quan cả 7 tệp, ma trận trùng `SYNTH_ID`,
# danh sách cột phục vụ lập từ điển dữ liệu, file chia tập train/val/test cố định,
# và các biểu đồ EDA trên tập phát triển (train + val) của bảng `01_mri_summary_dx.csv`.

# %%
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    ALL_TARGET_LIKE_COLS,
    COHORT_COL,
    DEMOGRAPHIC_COLS,
    DX_ORDER,
    FILES,
    ICV_COL,
    ID_COL,
    RATIO_COLS,
    RAW_MRI_COLS,
    TARGET_DX,
)
from utils import (
    attach_split,
    get_or_create_splits,
    load_csv,
    save_figure,
    save_table,
    split_class_summary,
    write_environment_info,
)

sns.set_theme(style="whitegrid", context="notebook")


# %%
def build_overview_and_overlap() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Summarize all 7 CSV files and compute pairwise SYNTH_ID overlap."""
    datasets: dict[str, pd.DataFrame] = {}
    overview_rows: list[dict[str, object]] = []

    for key, filename in FILES.items():
        df = load_csv(key)
        datasets[key] = df
        n_unique_ids = int(df[ID_COL].nunique(dropna=True))
        n_dup_ids = int(df[ID_COL].duplicated().sum())
        n_dup_rows = int(df.duplicated().sum())
        target_candidates = [c for c in ALL_TARGET_LIKE_COLS if c in df.columns]
        cohorts = (
            ", ".join(sorted(df[COHORT_COL].dropna().astype(str).unique()))
            if COHORT_COL in df.columns
            else "N/A"
        )
        overview_rows.append(
            {
                "dataset_key": key,
                "filename": filename,
                "n_rows": len(df),
                "n_cols": df.shape[1],
                "n_unique_synth_id": n_unique_ids,
                "n_duplicate_id_rows": n_dup_ids,
                "n_exact_duplicate_rows": n_dup_rows,
                "target_candidates": ", ".join(target_candidates),
                "total_missing_cells": int(df.isna().sum().sum()),
                "cohorts": cohorts,
            }
        )

    overview_df = pd.DataFrame(overview_rows)
    save_table(overview_df, "01_dataset_overview.csv")

    keys = list(datasets.keys())
    id_sets = {k: set(datasets[k][ID_COL].dropna()) for k in keys}
    overlap_matrix = pd.DataFrame(index=keys, columns=keys, dtype=int)
    for k1 in keys:
        for k2 in keys:
            overlap_matrix.loc[k1, k2] = len(id_sets[k1] & id_sets[k2])
    save_table(overlap_matrix, "01_id_overlap_matrix.csv", index=True)

    return datasets, overview_df, overlap_matrix


# %%
def build_column_inventory(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create a column inventory across all files to support data dictionary drafting."""
    all_cols: dict[str, list[str]] = {}
    for key, df in datasets.items():
        for col in df.columns:
            all_cols.setdefault(col, []).append(key)

    def infer_group(col: str) -> str:
        if col in (ID_COL, COHORT_COL):
            return "identifier_meta"
        if col in ALL_TARGET_LIKE_COLS:
            return "target_or_derived_label"
        if col in DEMOGRAPHIC_COLS:
            return "demographic"
        if col == "APOE4":
            return "genetic"
        if col == ICV_COL or col in RAW_MRI_COLS:
            return "mri_summary_raw"
        if col in RATIO_COLS:
            return "mri_icv_ratio"
        if col in ("ABETA", "TAU", "PTAU", "AMYLOID_PET", "FDG"):
            return "biomarker"
        if col.startswith(("LH_", "RH_")) and not col.endswith("_mean"):
            return "cortical_thickness_parcel"
        if col.endswith(("_mean", "_asymmetry")):
            return "cortical_thickness_summary"
        return "other"

    rows = []
    for col, keys in all_cols.items():
        sample_series = datasets[keys[0]][col]
        rows.append(
            {
                "column_name": col,
                "inferred_group": infer_group(col),
                "dtype_sample": str(sample_series.dtype),
                "present_in_files": ", ".join(keys),
                "n_files": len(keys),
            }
        )
    inv_df = pd.DataFrame(rows).sort_values(["inferred_group", "column_name"]).reset_index(drop=True)
    save_table(inv_df, "01_column_inventory.csv")

    group_counts = inv_df["inferred_group"].value_counts().rename_axis("inferred_group").reset_index(name="n_columns")
    save_table(group_counts, "01_column_group_counts.csv")
    return inv_df


# %%
def eda_table_01(df_01: pd.DataFrame, splits: pd.DataFrame) -> None:
    """Deep EDA on 01_mri_summary_dx.csv.

    Label-informed feature exploration is restricted to the development split (train + val)
    to avoid peeking at the held-out test set.
    """
    df = attach_split(df_01, splits)
    dev_df = df[df["split"].isin(["train", "val"])].copy()

    # 1. Overall DX counts & split distribution
    dx_overall = (
        df[TARGET_DX]
        .value_counts()
        .reindex(DX_ORDER, fill_value=0)
        .rename_axis(TARGET_DX)
        .reset_index(name="count")
    )
    dx_overall["pct"] = (dx_overall["count"] / len(df) * 100.0).round(2)
    save_table(dx_overall, "01_dx_distribution_overall.csv")

    split_summary = split_class_summary(splits)
    save_table(split_summary, "01_split_class_distribution.csv")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sns.barplot(data=dx_overall, x=TARGET_DX, y="count", order=DX_ORDER, hue=TARGET_DX, legend=False, ax=ax)
    for idx, row in dx_overall.iterrows():
        ax.text(idx, row["count"] + 8, f"{row['count']} ({row['pct']:.1f}%)", ha="center", va="bottom", fontsize=10)
    ax.set_title(f"Phân bố nhãn DX trên toàn bộ bảng 01 (n = {len(df)})")
    ax.set_xlabel("Nhãn chẩn đoán (DX)")
    ax.set_ylabel("Số mẫu")
    save_figure(fig, "01_dx_distribution.png")
    plt.close(fig)

    # 2. Summary statistics by DX on development split (train + val)
    numeric_cols = ["AGE", "PTEDUCAT", ICV_COL] + RAW_MRI_COLS + RATIO_COLS
    summary_stats = (
        dev_df.groupby(TARGET_DX)[numeric_cols]
        .agg(["count", "mean", "std", "median"])
        .reindex(DX_ORDER)
    )
    save_table(summary_stats, "01_dev_summary_by_dx.csv", index=True)

    # Gender distribution by DX on dev split
    gender_ct = pd.crosstab(dev_df[TARGET_DX], dev_df["PTGENDER"]).reindex(DX_ORDER)
    gender_ct["total"] = gender_ct.sum(axis=1)
    for col in [c for c in gender_ct.columns if c != "total"]:
        gender_ct[f"{col}_pct"] = (gender_ct[col] / gender_ct["total"] * 100.0).round(2)
    save_table(gender_ct, "01_dev_gender_by_dx.csv", index=True)

    # 3. Feature distributions by DX on dev split
    plot_features = [
        "AGE",
        "Hippocampus",
        "Hippocampus_ICV_ratio",
        "Ventricles_ICV_ratio",
        "Entorhinal_ICV_ratio",
        "WholeBrain_ICV_ratio",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, feat in zip(axes.flat, plot_features):
        sns.boxplot(
            data=dev_df,
            x=TARGET_DX,
            y=feat,
            order=DX_ORDER,
            hue=TARGET_DX,
            legend=False,
            ax=ax,
        )
        ax.set_title(feat)
        ax.set_xlabel("")
    fig.suptitle(f"Phân bố các biến đại diện theo DX trên tập phát triển (train+val, n = {len(dev_df)})", y=1.01)
    fig.tight_layout()
    save_figure(fig, "01_dev_features_by_dx.png")
    plt.close(fig)

    # 4. Correlation matrix on dev split (highlights raw vs ICV ratios & multicollinearity)
    corr_df = dev_df.copy()
    corr_df["PTGENDER_Male"] = (corr_df["PTGENDER"].astype(str).str.lower() == "male").astype(int)
    corr_cols = ["AGE", "PTGENDER_Male", "PTEDUCAT", ICV_COL] + RAW_MRI_COLS + RATIO_COLS
    corr_mat = corr_df[corr_cols].corr(method="pearson")
    save_table(corr_mat.round(4), "01_dev_correlation_matrix.csv", index=True)

    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    sns.heatmap(corr_mat, cmap="coolwarm", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title(f"Ma trận tương quan Pearson (tập phát triển, n = {len(dev_df)})")
    save_figure(fig, "01_dev_correlation_heatmap.png")
    plt.close(fig)


# %%
def main() -> None:
    write_environment_info()
    datasets, overview_df, overlap_matrix = build_overview_and_overlap()
    print("\n=== TỔNG QUAN 7 TỆP DỮ LIỆU ===")
    print(overview_df.to_string(index=False))
    print("\n=== MA TRẬN TRÙNG SYNTH_ID ===")
    print(overlap_matrix.to_string())

    build_column_inventory(datasets)

    splits = get_or_create_splits(datasets["01_mri_dx"])
    print("\n=== PHÂN BỐ LỚP THEO SPLIT (SYNTH_ID) ===")
    print(split_class_summary(splits).to_string(index=False))

    eda_table_01(datasets["01_mri_dx"], splits)
    print("\n[Done] Bước 1 hoàn tất. Xem bảng trong outputs/tables/ và biểu đồ trong outputs/figures/.")


if __name__ == "__main__":
    main()
