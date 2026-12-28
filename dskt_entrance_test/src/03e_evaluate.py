# %% [markdown]
# # Bước 3e: Evaluate — Tổng hợp so sánh Baseline & các Model, vẽ biểu đồ & phân tích lỗi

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
from sklearn.metrics import confusion_matrix

from config import DX_ORDER, ID_COL, TARGET_DX
from modeling_common import MODELS_OUT_DIR, load_modeling_splits
from utils import save_figure, save_table

sns.set_theme(style="whitegrid", context="notebook")


def main() -> None:
    metric_files = sorted(MODELS_OUT_DIR.glob("*_test_metrics.csv"))
    val_files = sorted(MODELS_OUT_DIR.glob("*_val.csv"))
    pred_files = sorted(MODELS_OUT_DIR.glob("*_test_predictions.csv"))

    if not metric_files:
        raise FileNotFoundError(
            f"Chưa tìm thấy kết quả model trong {MODELS_OUT_DIR}.\n"
            "Hãy chạy 03a_baseline.py, 03b_logistic_regression.py, 03c_random_forest.py, 03d_gaussian_nb.py trước."
        )

    # 1. Merge validation tuning & test comparison tables
    val_tbl = pd.concat([pd.read_csv(f) for f in val_files], ignore_index=True)
    val_tbl = val_tbl.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    save_table(val_tbl, "03_validation_tuning.csv")

    test_tbl = pd.concat([pd.read_csv(f) for f in metric_files], ignore_index=True)
    test_tbl = test_tbl.sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    save_table(test_tbl, "03_test_metrics.csv")

    print("\n=== BẢNG SO SÁNH TOÀN BỘ MODEL & BASELINE (TRÊN TẬP TEST) ===")
    print(test_tbl.to_string(index=False))

    # 2. Merge test predictions across all models
    preds_df = pd.read_csv(pred_files[0])
    for pf in pred_files[1:]:
        sub_p = pd.read_csv(pf)
        pred_cols = [c for c in sub_p.columns if c.startswith("pred_")]
        preds_df = preds_df.merge(sub_p[[ID_COL] + pred_cols], on=ID_COL, how="inner", validate="1:1")
    save_table(preds_df, "03_test_predictions.csv")

    # 3. Bar chart comparing macro_f1, balanced_accuracy, and per-class recall
    plot_df = test_tbl.melt(
        id_vars=["model"],
        value_vars=["macro_f1", "balanced_accuracy", "recall_CN", "recall_MCI", "recall_AD"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.barplot(data=plot_df, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"So sánh Baseline & các Model trên tập test (n = {len(preds_df)})")
    ax.set_xlabel("")
    ax.set_ylabel("Điểm số")
    ax.legend(title="Chỉ số", bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    save_figure(fig, "03_model_comparison_bar.png")
    plt.close(fig)

    # 4. Confusion matrices grid
    model_names = test_tbl["model"].tolist()
    cms = {
        name: confusion_matrix(preds_df[TARGET_DX], preds_df[f"pred_{name}"], labels=DX_ORDER)
        for name in model_names
    }
    n_models = len(cms)
    ncols = min(4, n_models)
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (name, cm) in zip(axes_flat, cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=DX_ORDER,
            yticklabels=DX_ORDER,
            cbar=False,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
    for ax in axes_flat[n_models:]:
        ax.axis("off")
    fig.suptitle(f"Ma trận nhầm lẫn trên tập test (n = {len(preds_df)})", y=1.02)
    fig.tight_layout()
    save_figure(fig, "03_test_confusion_matrices.png")
    plt.close(fig)

    # 5. Error analysis on the top non-baseline model by validation macro-F1
    non_baseline = test_tbl[~test_tbl["model"].str.startswith("Dummy")]
    top_model = str(non_baseline.iloc[0]["model"]) if not non_baseline.empty else str(test_tbl.iloc[0]["model"])

    _, _, test_df, _ = load_modeling_splits()
    test_merged = test_df.merge(preds_df[[ID_COL, f"pred_{top_model}"]], on=ID_COL, how="inner", validate="1:1")

    cm_top = cms[top_model].copy()
    np.fill_diagonal(cm_top, 0)
    flat_idx = int(np.argmax(cm_top))
    true_idx, pred_idx = divmod(flat_idx, len(DX_ORDER))
    err_true, err_pred = DX_ORDER[true_idx], DX_ORDER[pred_idx]
    err_count = int(cm_top[true_idx, pred_idx])

    sub_true = test_merged[test_merged[TARGET_DX] == err_true].copy()
    n_true_total = len(sub_true)
    sub_true["group"] = np.where(
        sub_true[f"pred_{top_model}"] == err_true,
        f"Đúng ({err_true}->{err_true})",
        np.where(
            sub_true[f"pred_{top_model}"] == err_pred,
            f"Sai nổi bật ({err_true}->{err_pred})",
            "Sai khác",
        ),
    )

    print(
        f"\n=== PHÂN TÍCH LỖI ({top_model}) ===\n"
        f"Lỗi phổ biến nhất: {err_true} -> {err_pred}: {err_count}/{n_true_total} "
        f"({err_count / n_true_total * 100.0:.1f}% số mẫu lớp {err_true} trên test)"
    )

    inspect_cols = ["AGE", "Hippocampus_ICV_ratio", "Ventricles_ICV_ratio", "Entorhinal_ICV_ratio"]
    err_summary = sub_true.groupby("group")[inspect_cols].agg(["count", "mean", "median", "std"])
    save_table(err_summary, "03_error_analysis_summary.csv", index=True)

    keep_groups = [f"Đúng ({err_true}->{err_true})", f"Sai nổi bật ({err_true}->{err_pred})"]
    plot_err = sub_true[sub_true["group"].isin(keep_groups)].copy()
    if len(plot_err) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
        for ax, feat in zip(axes.flat, inspect_cols):
            sns.boxplot(data=plot_err, x="group", y=feat, hue="group", legend=False, ax=ax)
            sns.stripplot(data=plot_err, x="group", y=feat, color="black", alpha=0.35, size=3.5, ax=ax)
            ax.set_title(feat)
            ax.set_xlabel("")
        fig.suptitle(
            f"So sánh đặc trưng nhóm đúng vs sai nổi bật — {top_model} (tập test, n={len(plot_err)})",
            y=1.01,
        )
        fig.tight_layout()
        save_figure(fig, "03_error_analysis_boxplots.png")
        plt.close(fig)

    print("\n[Done] Evaluate hoàn tất. Xem outputs/tables/03_*.csv và outputs/figures/03_*.png.")


if __name__ == "__main__":
    main()
