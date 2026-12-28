# %% [markdown]
# # Bước 4: 3 thí nghiệm đối chứng tự chọn (A / B / C)
# Chọn **1 thí nghiệm chính** (và tùy chọn 1 kiểm tra độ nhạy) để phân tích sâu trong báo cáo:
# - **Exp A:** So sánh đặc trưng trên bảng `01` — chỉ nhân khẩu học vs MRI gốc vs `*_ICV_ratio` (cùng split & mô hình)
# - **Exp B:** Ảnh hưởng dữ liệu thiếu `04` (đối chứng) vs `05` (thiếu + so sánh 3 cách xử lý thiếu) trên cùng ID
# - **Exp C:** Tổng quát hóa sang bệnh viện ngoài `06_external_hospital.csv` & khảo sát dịch chuyển phân bố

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
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CAT_COLS,
    DEMOGRAPHIC_COLS,
    DX_ORDER,
    FORBIDDEN_FEATURE_COLS,
    ICV_COL,
    ID_COL,
    RATIO_COLS,
    RAW_MRI_COLS,
    SEED,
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


def build_logreg_pipeline(
    feature_cols: list[str],
    imputer_strategy: str = "median",
    add_indicator: bool = False,
) -> Pipeline:
    """Standardized Logistic Regression pipeline with configurable imputation."""
    cat_features = [c for c in feature_cols if c in CAT_COLS]
    num_features = [c for c in feature_cols if c not in CAT_COLS]

    if imputer_strategy == "knn":
        num_imputer = KNNImputer(n_neighbors=5, add_indicator=add_indicator)
    else:
        num_imputer = SimpleImputer(strategy=imputer_strategy, add_indicator=add_indicator)

    num_pipe = Pipeline([("imputer", num_imputer), ("scaler", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    prep = ColumnTransformer(
        [("num", num_pipe, num_features), ("cat", cat_pipe, cat_features)],
        remainder="drop",
    )
    return Pipeline(
        [
            ("prep", prep),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)),
        ]
    )


def score_preds(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Return macro-F1 and balanced accuracy."""
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=DX_ORDER, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
    }


# %%
def experiment_a_raw_vs_icv_ratio(splits: pd.DataFrame) -> None:
    """Exp A: Compare Demographics-only vs Raw MRI vs ICV-normalized ratios on 01."""
    df = attach_split(load_csv("01_mri_dx"), splits)
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    feature_sets = {
        "A1_Demographics_only": DEMOGRAPHIC_COLS,
        "A2_Demo_plus_Raw_MRI": DEMOGRAPHIC_COLS + RAW_MRI_COLS,
        "A3_Demo_plus_Raw_MRI_plus_ICV": DEMOGRAPHIC_COLS + RAW_MRI_COLS + [ICV_COL],
        "A4_Demo_plus_ICV_Ratios": DEMOGRAPHIC_COLS + RATIO_COLS,
    }

    rows = []
    for name, cols in feature_sets.items():
        assert not (set(cols) & FORBIDDEN_FEATURE_COLS)
        pipe = build_logreg_pipeline(cols)
        pipe.fit(train_df[cols], train_df[TARGET_DX])
        pred = pipe.predict(test_df[cols])
        scores = score_preds(test_df[TARGET_DX], pred)
        rows.append({"experiment": name, "n_features": len(cols), "n_test": len(test_df), **scores})

    res_df = pd.DataFrame(rows)
    save_table(res_df, "04_exp_a_raw_vs_icv_ratio.csv")
    print("\n=== EXP A: NHÂN KHẨU HỌC VS MRI GỐC VS TỈ LỆ ICV (bảng 01) ===")
    print(res_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    plot_df = res_df.melt(id_vars=["experiment"], value_vars=["macro_f1", "balanced_accuracy"], var_name="metric", value_name="score")
    sns.barplot(data=plot_df, x="experiment", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=15)
    ax.set_title("Exp A: So sánh nhóm đặc trưng trên cùng split & LogisticRegression")
    ax.set_xlabel("")
    save_figure(fig, "04_exp_a_raw_vs_icv_ratio.png")
    plt.close(fig)


# %%
def experiment_b_missingness_impact(splits: pd.DataFrame) -> None:
    """Exp B: Evaluate 04 (complete control) vs 05 (missing) with 3 imputation strategies."""
    df04 = attach_split(load_csv("04_multi_complete"), splits).sort_values(ID_COL).reset_index(drop=True)
    df05 = attach_split(load_csv("05_multi_missing"), splits).sort_values(ID_COL).reset_index(drop=True)
    assert df04[ID_COL].equals(df05[ID_COL]), "04 and 05 IDs must match 1-to-1."

    feature_cols = [c for c in df04.columns if c not in FORBIDDEN_FEATURE_COLS and c != "split"]
    tr_mask = df04["split"] == "train"
    te_mask = df04["split"] == "test"

    y_train = df04.loc[tr_mask, TARGET_DX]
    y_test = df04.loc[te_mask, TARGET_DX]

    configs = [
        ("B0_Control_04_complete", df04, "median", False),
        ("B1_Missing_05_median", df05, "median", False),
        ("B2_Missing_05_median_plus_indicator", df05, "median", True),
        ("B3_Missing_05_knn5", df05, "knn", False),
    ]

    rows = []
    for name, src_df, strat, ind in configs:
        pipe = build_logreg_pipeline(feature_cols, imputer_strategy=strat, add_indicator=ind)
        # Fit strictly on train split; predict test split from that dataset's own observed values
        pipe.fit(src_df.loc[tr_mask, feature_cols], y_train)
        pred = pipe.predict(src_df.loc[te_mask, feature_cols])
        scores = score_preds(y_test, pred)
        rows.append(
            {
                "experiment": name,
                "train_source": "04" if src_df is df04 else "05",
                "test_source": "04" if src_df is df04 else "05",
                "imputer": f"{strat}{'+indicator' if ind else ''}",
                "n_test": int(te_mask.sum()),
                **scores,
            }
        )

    res_df = pd.DataFrame(rows)
    save_table(res_df, "04_exp_b_missingness_imputation.csv")
    print("\n=== EXP B: ẢNH HƯỞNG DỮ LIỆU THIẾU (04 đối chứng vs 05 thiếu) ===")
    print(res_df.to_string(index=False))


# %%
def experiment_c_external_hospital_shift(splits: pd.DataFrame) -> None:
    """Exp C: Train on internal 05 (locked config) and evaluate on external hospital 06."""
    df05 = attach_split(load_csv("05_multi_missing"), splits)
    df06 = load_csv("06_external")

    common_features = [
        c for c in df05.columns if c in df06.columns and c not in FORBIDDEN_FEATURE_COLS
    ]
    train_df = df05[df05["split"] == "train"]
    int_test_df = df05[df05["split"] == "test"]

    pipe = build_logreg_pipeline(common_features, imputer_strategy="median", add_indicator=True)
    pipe.fit(train_df[common_features], train_df[TARGET_DX])

    int_scores = score_preds(int_test_df[TARGET_DX], pipe.predict(int_test_df[common_features]))
    ext_scores = score_preds(df06[TARGET_DX], pipe.predict(df06[common_features]))

    res_df = pd.DataFrame(
        [
            {"eval_cohort": "05_internal_test", "n_samples": len(int_test_df), **int_scores},
            {"eval_cohort": "06_external_hospital", "n_samples": len(df06), **ext_scores},
        ]
    )
    save_table(res_df, "04_exp_c_external_evaluation.csv")
    print("\n=== EXP C: ĐÁNH GIÁ CHÉO NỘI BỘ (05 test) VS BỆNH VIỆN NGOÀI (06) ===")
    print(res_df.to_string(index=False))

    # Distribution & missingness shift summary across numeric common features
    shift_rows = []
    for col in common_features:
        if pd.api.types.is_numeric_dtype(df05[col]):
            s_int = df05[col].dropna()
            s_ext = df06[col].dropna()
            pooled_std = np.sqrt((s_int.var() + s_ext.var()) / 2.0)
            smd = (s_ext.mean() - s_int.mean()) / pooled_std if pooled_std > 0 else 0.0
            shift_rows.append(
                {
                    "feature": col,
                    "mean_05_internal": round(float(s_int.mean()), 4),
                    "mean_06_external": round(float(s_ext.mean()), 4),
                    "smd_ext_minus_int": round(float(smd), 3),
                    "miss_pct_05": round(float(df05[col].isna().mean() * 100.0), 2),
                    "miss_pct_06": round(float(df06[col].isna().mean() * 100.0), 2),
                }
            )
    shift_df = pd.DataFrame(shift_rows)
    shift_df = shift_df.reindex(shift_df["smd_ext_minus_int"].abs().sort_values(ascending=False).index)
    save_table(shift_df, "04_exp_c_distribution_shift.csv")


# %%
def main() -> None:
    splits = get_or_create_splits()
    experiment_a_raw_vs_icv_ratio(splits)
    experiment_b_missingness_impact(splits)
    experiment_c_external_hospital_shift(splits)
    print("\n[Done] Bước 4 hoàn tất. Chọn 1 thí nghiệm phù hợp nhất với phát hiện EDA để đưa vào phần chính báo cáo.")


if __name__ == "__main__":
    main()
