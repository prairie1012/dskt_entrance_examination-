# %% [markdown]
# # Bước 2: Đánh giá dữ liệu thiếu và nhiễu
# - Đối chiếu `04_multimodal_complete.csv` và `05_multimodal_missing.csv` theo `SYNTH_ID`
# - Báo cáo thiếu theo cột, tỷ lệ thiếu ít nhất 1 đặc trưng đầu vào, nhóm cột cùng thiếu
# - Kiểm tra `DX` vs `DX_AD_CN` và phân tích thiếu theo `DX` trên tập phát triển (kèm mẫu số)
# - Chạy các phép kiểm tra tính nhất quán & miền giá trị trên `01`, `03b`, `04`, `05`, `06`
# - Minh họa chiến lược điền thiếu cho `05`: Median (fit trên train) + Cờ đánh dấu thiếu (`add_indicator=True`)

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
from sklearn.impute import SimpleImputer

from config import (
    ALL_TARGET_LIKE_COLS,
    DX_ORDER,
    FORBIDDEN_FEATURE_COLS,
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
)

sns.set_theme(style="whitegrid", context="notebook")


# %%
def compare_04_05_and_06() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare missingness between 04 (complete), 05 (missing), and 06 (external)."""
    df04 = load_csv("04_multi_complete").sort_values(ID_COL).reset_index(drop=True)
    df05 = load_csv("05_multi_missing").sort_values(ID_COL).reset_index(drop=True)
    df06 = load_csv("06_external").sort_values(ID_COL).reset_index(drop=True)

    # Check exact ID alignment between 04 and 05
    same_ids = df04[ID_COL].equals(df05[ID_COL])
    print(f"ID alignment exact between 04 and 05: {same_ids} (n04={len(df04)}, n05={len(df05)})")

    common_cols = [c for c in df04.columns if c in df05.columns]
    input_feature_cols = [c for c in common_cols if c not in FORBIDDEN_FEATURE_COLS]

    # Verify non-missing entries in 05 match 04
    value_diffs = []
    for col in common_cols:
        if col == ID_COL:
            continue
        m = df04[col].notna() & df05[col].notna()
        if pd.api.types.is_numeric_dtype(df04[col]):
            diff = (df04.loc[m, col] - df05.loc[m, col]).abs()
            n_diff = int((diff > 1e-8).sum())
        else:
            n_diff = int((df04.loc[m, col].astype(str) != df05.loc[m, col].astype(str)).sum())
        if n_diff > 0:
            value_diffs.append({"column": col, "n_non_null_mismatch": n_diff})
    diff_df = pd.DataFrame(value_diffs) if value_diffs else pd.DataFrame(columns=["column", "n_non_null_mismatch"])
    save_table(diff_df, "02_04_vs_05_non_null_mismatch.csv")
    print(f"Non-null columns differing between 04 and 05: {len(value_diffs)}")

    # Column-level missingness table
    rows = []
    for col in common_cols:
        m04 = int(df04[col].isna().sum())
        m05 = int(df05[col].isna().sum())
        m06 = int(df06[col].isna().sum()) if col in df06.columns else np.nan
        rows.append(
            {
                "column": col,
                "is_input_feature": col in input_feature_cols,
                "n_miss_04": m04,
                "pct_miss_04": round(m04 / len(df04) * 100.0, 2),
                "n_miss_05": m05,
                "pct_miss_05": round(m05 / len(df05) * 100.0, 2),
                "n_miss_06": m06,
                "pct_miss_06": round(m06 / len(df06) * 100.0, 2) if pd.notna(m06) else np.nan,
            }
        )
    miss_tbl = pd.DataFrame(rows).sort_values("pct_miss_05", ascending=False).reset_index(drop=True)
    save_table(miss_tbl, "02_missing_04_vs_05_vs_06.csv")

    # % rows missing at least one input feature
    any_miss_04 = int(df04[input_feature_cols].isna().any(axis=1).sum())
    any_miss_05 = int(df05[input_feature_cols].isna().any(axis=1).sum())
    any_miss_06 = int(df06[input_feature_cols].isna().any(axis=1).sum())
    row_miss_summary = pd.DataFrame(
        [
            {"dataset": "04_multi_complete", "n_rows": len(df04), "n_rows_any_input_missing": any_miss_04, "pct": round(any_miss_04 / len(df04) * 100.0, 2)},
            {"dataset": "05_multi_missing", "n_rows": len(df05), "n_rows_any_input_missing": any_miss_05, "pct": round(any_miss_05 / len(df05) * 100.0, 2)},
            {"dataset": "06_external", "n_rows": len(df06), "n_rows_any_input_missing": any_miss_06, "pct": round(any_miss_06 / len(df06) * 100.0, 2)},
        ]
    )
    save_table(row_miss_summary, "02_rows_any_input_missing.csv")
    print("\n=== TỶ LỆ MẪU THIẾU >= 1 ĐẶC TRƯNG ĐẦU VÀO ===")
    print(row_miss_summary.to_string(index=False))

    # Plot missingness rates for columns with any missingness in 05 or 06
    cols_with_miss = miss_tbl[(miss_tbl["n_miss_05"] > 0) | (miss_tbl["n_miss_06"] > 0)].copy()
    if not cols_with_miss.empty:
        plot_df = cols_with_miss.melt(
            id_vars=["column"],
            value_vars=["pct_miss_05", "pct_miss_06"],
            var_name="dataset",
            value_name="missing_pct",
        )
        plot_df["dataset"] = plot_df["dataset"].map({"pct_miss_05": "05_multi_missing", "pct_miss_06": "06_external"})
        fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(cols_with_miss))))
        sns.barplot(data=plot_df, y="column", x="missing_pct", hue="dataset", ax=ax)
        ax.set_title("Tỷ lệ giá trị thiếu theo cột: bảng 05 (nội bộ) vs bảng 06 (bệnh viện ngoài)")
        ax.set_xlabel("Tỷ lệ thiếu (%)")
        ax.set_ylabel("")
        save_figure(fig, "02_missing_rate_05_vs_06.png")
        plt.close(fig)

    # Co-missingness correlation & top patterns in 05 (input features with missingness)
    miss_input_cols = [c for c in input_feature_cols if df05[c].isna().sum() > 0]
    if miss_input_cols:
        miss_ind = df05[miss_input_cols].isna().astype(int)
        if len(miss_input_cols) >= 2:
            comiss_corr = miss_ind.corr()
            save_table(comiss_corr.round(4), "02_comissingness_corr_05.csv", index=True)
            fig, ax = plt.subplots(figsize=(7.5, 6.2))
            sns.heatmap(comiss_corr, annot=True, fmt=".2f", cmap="Blues", vmin=-0.1, vmax=1.0, ax=ax)
            ax.set_title("Tương quan đồng thiếu (co-missingness) giữa các cột đầu vào ở bảng 05")
            save_figure(fig, "02_comissingness_heatmap_05.png")
            plt.close(fig)

        patterns = (
            miss_ind.apply(lambda r: ", ".join([c for c, v in r.items() if v == 1]) or "<complete>", axis=1)
            .value_counts()
            .head(20)
            .rename_axis("missing_pattern")
            .reset_index(name="n_rows")
        )
        patterns["pct"] = (patterns["n_rows"] / len(df05) * 100.0).round(2)
        save_table(patterns, "02_top_missing_patterns_05.csv")

    # DX vs DX_AD_CN crosstab (explains structural blanks for MCI)
    dx_ct = pd.crosstab(
        df05[TARGET_DX].fillna("<MISSING>"),
        df05["DX_AD_CN"].fillna("<MISSING>"),
        margins=True,
    )
    save_table(dx_ct, "02_dx_vs_dx_ad_cn_crosstab.csv", index=True)
    print("\n=== BẢNG CHÉO DX vs DX_AD_CN (bảng 05) ===")
    print(dx_ct.to_string())

    # Missingness by DX on development split (train + val) with explicit denominators
    splits = get_or_create_splits()
    df05_split = attach_split(df05, splits)
    dev05 = df05_split[df05_split["split"].isin(["train", "val"])].copy()

    if miss_input_cols:
        by_dx_rows = []
        for dx_val in DX_ORDER:
            sub = dev05[dev05[TARGET_DX] == dx_val]
            denom = len(sub)
            row: dict[str, object] = {
                TARGET_DX: dx_val,
                "n_denominator": denom,
                "pct_any_input_missing": round(sub[input_feature_cols].isna().any(axis=1).mean() * 100.0, 2),
            }
            for col in miss_input_cols:
                n_m = int(sub[col].isna().sum())
                row[f"{col}_n"] = n_m
                row[f"{col}_pct"] = round(n_m / denom * 100.0, 2) if denom > 0 else np.nan
            by_dx_rows.append(row)
        by_dx_df = pd.DataFrame(by_dx_rows)
        save_table(by_dx_df, "02_missing_by_dx_dev.csv")
        print("\n=== TỶ LỆ THIẾU THEO DX TRÊN TẬP PHÁT TRIỂN (bảng 05) ===")
        print(by_dx_df.to_string(index=False))

    return df04, df05, df06


# %%
def run_consistency_and_noise_checks() -> None:
    """Run consistency checks between raw/derived columns, duplicates, ranges, and IQR outliers."""
    df01 = load_csv("01_mri_dx")
    df03b = load_csv("03b_ct_full")
    df04 = load_csv("04_multi_complete")

    consistency_rows = []

    # Check 1: raw_volume / ICV == *_ICV_ratio in 01 and 04
    for name, df in [("01_mri_dx", df01), ("04_multi_complete", df04)]:
        for raw_col, ratio_col in zip(RAW_MRI_COLS, RATIO_COLS):
            expected = df[raw_col] / df[ICV_COL]
            abs_err = (expected - df[ratio_col]).abs()
            tol = 1e-5
            consistency_rows.append(
                {
                    "dataset": name,
                    "check": f"{raw_col}/ICV vs {ratio_col}",
                    "tolerance": tol,
                    "n_checked": int(abs_err.notna().sum()),
                    "n_exceed_tol": int((abs_err > tol).sum()),
                    "max_abs_error": float(abs_err.max()),
                }
            )

    # Check 2: Bilateral_*_mean and *_asymmetry formulas in 03b
    networks = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
    for net in networks:
        lh_col, rh_col = f"LH_{net}_mean", f"RH_{net}_mean"
        bil_col, asym_col = f"Bilateral_{net}_mean", f"{net}_asymmetry"
        if all(c in df03b.columns for c in (lh_col, rh_col, bil_col)):
            err_bil = ((df03b[lh_col] + df03b[rh_col]) / 2.0 - df03b[bil_col]).abs()
            consistency_rows.append(
                {
                    "dataset": "03b_ct_full",
                    "check": f"({lh_col}+{rh_col})/2 vs {bil_col}",
                    "tolerance": 1e-5,
                    "n_checked": int(err_bil.notna().sum()),
                    "n_exceed_tol": int((err_bil > 1e-5).sum()),
                    "max_abs_error": float(err_bil.max()),
                }
            )
        if all(c in df03b.columns for c in (lh_col, rh_col, asym_col)):
            diff_lh_rh = (df03b[lh_col] - df03b[rh_col] - df03b[asym_col]).abs()
            diff_li = (
                (df03b[lh_col] - df03b[rh_col]) / (df03b[lh_col] + df03b[rh_col]) - df03b[asym_col]
            ).abs()
            best_label = "LH-RH" if diff_lh_rh.max() <= diff_li.max() else "(LH-RH)/(LH+RH)"
            best_err = diff_lh_rh if diff_lh_rh.max() <= diff_li.max() else diff_li
            consistency_rows.append(
                {
                    "dataset": "03b_ct_full",
                    "check": f"{best_label} vs {asym_col}",
                    "tolerance": 1e-5,
                    "n_checked": int(best_err.notna().sum()),
                    "n_exceed_tol": int((best_err > 1e-5).sum()),
                    "max_abs_error": float(best_err.max()),
                }
            )

    consistency_df = pd.DataFrame(consistency_rows)
    save_table(consistency_df, "02_consistency_checks.csv")
    print("\n=== KIỂM TRA NHẤT QUÁN CỘT GỐC VS DẪN XUẤT ===")
    print(consistency_df.to_string(index=False))

    # Check 3: Domain ranges, logical constraints, and IQR outliers on 04 (complete)
    range_rules: list[tuple[str, pd.Series, pd.Series]] = [
        ("AGE outside [40, 100]", df04["AGE"], (df04["AGE"] < 40) | (df04["AGE"] > 100)),
        ("PTEDUCAT outside [0, 25]", df04["PTEDUCAT"], (df04["PTEDUCAT"] < 0) | (df04["PTEDUCAT"] > 25)),
        ("APOE4 not in {0, 1, 2}", df04["APOE4"], ~df04["APOE4"].isin([0, 1, 2])),
        ("MMSE outside [0, 30]", df04["MMSE"], (df04["MMSE"] < 0) | (df04["MMSE"] > 30)),
        ("Hippocampus > WholeBrain", df04["Hippocampus"], df04["Hippocampus"] > df04["WholeBrain"]),
        ("WholeBrain > ICV", df04["WholeBrain"], df04["WholeBrain"] > df04[ICV_COL]),
        ("Ventricles <= 0", df04["Ventricles"], df04["Ventricles"] <= 0),
        ("Hippocampus <= 0", df04["Hippocampus"], df04["Hippocampus"] <= 0),
        ("ABETA <= 0", df04["ABETA"], df04["ABETA"] <= 0),
        ("TAU <= 0", df04["TAU"], df04["TAU"] <= 0),
        ("PTAU <= 0", df04["PTAU"], df04["PTAU"] <= 0),
        ("AMYLOID_PET <= 0", df04["AMYLOID_PET"], df04["AMYLOID_PET"] <= 0),
        ("FDG <= 0", df04["FDG"], df04["FDG"] <= 0),
    ]
    range_rows = []
    for label, s, flag in range_rules:
        range_rows.append(
            {
                "rule": label,
                "n_checked": int(s.notna().sum()),
                "n_flagged": int(flag.fillna(False).sum()),
                "min_val": round(float(s.min()), 4),
                "max_val": round(float(s.max()), 4),
            }
        )
    range_df = pd.DataFrame(range_rows)
    save_table(range_df, "02_domain_range_checks_04.csv")
    print("\n=== KIỂM TRA MIỀN GIÁ TRỊ & LOGIC (bảng 04) ===")
    print(range_df.to_string(index=False))

    # Check 4: IQR outliers on 01_mri_summary_dx numeric features
    outlier_rows = []
    num_cols = ["AGE", "PTEDUCAT", ICV_COL] + RAW_MRI_COLS + RATIO_COLS
    for col in num_cols:
        s = df01[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        n_15 = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        n_30 = int(((s < q1 - 3.0 * iqr) | (s > q3 + 3.0 * iqr)).sum())
        outlier_rows.append(
            {
                "column": col,
                "q1": round(float(q1), 6),
                "q3": round(float(q3), 6),
                "iqr": round(float(iqr), 6),
                "n_outliers_1.5xIQR": n_15,
                "pct_1.5xIQR": round(n_15 / len(s) * 100.0, 2),
                "n_extreme_3.0xIQR": n_30,
                "pct_3.0xIQR": round(n_30 / len(s) * 100.0, 2),
            }
        )
    outlier_df = pd.DataFrame(outlier_rows)
    save_table(outlier_df, "02_iqr_outliers_01.csv")


# %%
def demonstrate_median_with_indicator(df05: pd.DataFrame) -> None:
    """Fit median imputer + missing indicators strictly on train, then verify on val/test."""
    splits = get_or_create_splits()
    df = attach_split(df05, splits)

    input_cols = [c for c in df.columns if c not in FORBIDDEN_FEATURE_COLS and c != "split"]
    num_cols = [c for c in input_cols if pd.api.types.is_numeric_dtype(df[c])]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    imputer = SimpleImputer(strategy="median", add_indicator=True)
    imputer.fit(train_df[num_cols])

    ind_cols = [f"{num_cols[idx]}_is_missing" for idx in imputer.indicator_.features_]
    out_cols = num_cols + ind_cols

    train_imp = pd.DataFrame(imputer.transform(train_df[num_cols]), columns=out_cols, index=train_df.index)
    val_imp = pd.DataFrame(imputer.transform(val_df[num_cols]), columns=out_cols, index=val_df.index)
    test_imp = pd.DataFrame(imputer.transform(test_df[num_cols]), columns=out_cols, index=test_df.index)

    assert not train_imp.isna().any().any(), "Unexpected NaN in imputed train!"
    assert not val_imp.isna().any().any(), "Unexpected NaN in imputed val!"
    assert not test_imp.isna().any().any(), "Unexpected NaN in imputed test!"

    plan_rows = []
    for idx, ind_col in zip(imputer.indicator_.features_, ind_cols):
        orig_col = num_cols[idx]
        plan_rows.append(
            {
                "column": orig_col,
                "train_median_used": round(float(imputer.statistics_[idx]), 4),
                "indicator_column": ind_col,
                "n_flagged_train": int(train_imp[ind_col].sum()),
                "n_flagged_val": int(val_imp[ind_col].sum()),
                "n_flagged_test": int(test_imp[ind_col].sum()),
            }
        )
    plan_df = pd.DataFrame(plan_rows)
    save_table(plan_df, "02_imputation_plan_05.csv")
    print("\n=== CHIẾN LƯỢC ĐIỀN THIẾU BẢNG 05: MEDIAN (FIT TRÊN TRAIN) + CỜ THIẾU ===")
    print(plan_df.to_string(index=False))

    # Save a 20-row preview showing imputed values alongside *_is_missing flags
    all_imp = pd.DataFrame(imputer.transform(df[num_cols]), columns=out_cols, index=df.index)
    flagged_orig_cols = [num_cols[idx] for idx in imputer.indicator_.features_]
    preview_cols = [ID_COL, "split"] + flagged_orig_cols + ind_cols
    preview_df = pd.concat([df[[ID_COL, "split"]], all_imp[flagged_orig_cols + ind_cols]], axis=1)[preview_cols].head(20)
    save_table(preview_df, "02_imputed_05_preview.csv")


# %%
def main() -> None:
    _, df05, _ = compare_04_05_and_06()
    run_consistency_and_noise_checks()
    demonstrate_median_with_indicator(df05)
    print("\n[Done] Bước 2 hoàn tất. Xem bảng trong outputs/tables/ và biểu đồ trong outputs/figures/.")


if __name__ == "__main__":
    main()
