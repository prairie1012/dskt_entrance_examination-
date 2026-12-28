"""Shared helpers for Step 3 baseline, individual models, and evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CAT_COLS,
    DX_ORDER,
    FORBIDDEN_FEATURE_COLS,
    ID_COL,
    PRIMARY_FEATURES_01,
    TABLES_DIR,
    TARGET_DX,
)
from utils import attach_split, ensure_output_dirs, get_or_create_splits, load_csv

MODELS_OUT_DIR = TABLES_DIR / "models"


def load_modeling_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Load 01_mri_summary_dx.csv with canonical ID splits and check for leakage."""
    df = load_csv("01_mri_dx")
    splits = get_or_create_splits(df)
    df = attach_split(df, splits)

    feature_cols = list(PRIMARY_FEATURES_01)
    leaked = set(feature_cols) & FORBIDDEN_FEATURE_COLS
    assert not leaked, f"Data leakage detected! Remove forbidden cols: {leaked}"

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    return train_df, val_df, test_df, feature_cols


def make_preprocessor(feature_cols: list[str], scale_numeric: bool = True) -> ColumnTransformer:
    """Create a scikit-learn preprocessor fit strictly inside a Pipeline on train data."""
    cat_features = [c for c in feature_cols if c in CAT_COLS]
    num_features = [c for c in feature_cols if c not in CAT_COLS]

    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_features),
            ("cat", cat_pipe, cat_features),
        ],
        remainder="drop",
    )


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, model_name: str) -> dict[str, object]:
    """Compute macro-F1, balanced accuracy, and per-class recall/F1."""
    report = classification_report(
        y_true,
        y_pred,
        labels=DX_ORDER,
        output_dict=True,
        zero_division=0,
    )
    row: dict[str, object] = {
        "model": model_name,
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=DX_ORDER, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
    }
    for cls in DX_ORDER:
        row[f"recall_{cls}"] = round(float(report[cls]["recall"]), 4)
        row[f"f1_{cls}"] = round(float(report[cls]["f1-score"]), 4)
    return row


def run_model_experiment(
    family_name: str,
    configs: list[tuple[str, Pipeline]],
    encode_labels: bool = False,
) -> pd.DataFrame:
    """Tune a model family on validation macro-F1, evaluate once on test, and save per-model outputs."""
    ensure_output_dirs()
    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, feature_cols = load_modeling_splits()
    X_train, y_train = train_df[feature_cols], train_df[TARGET_DX]
    X_val, y_val = val_df[feature_cols], val_df[TARGET_DX]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_DX]

    label_to_int = {cls: idx for idx, cls in enumerate(DX_ORDER)}
    int_to_label = {idx: cls for idx, cls in enumerate(DX_ORDER)}
    y_train_fit = y_train.map(label_to_int) if encode_labels else y_train

    def decode_preds(raw_preds: np.ndarray) -> np.ndarray:
        flat = np.asarray(raw_preds).ravel()
        if encode_labels:
            return np.array([int_to_label[int(v)] for v in flat])
        return flat

    val_rows = []
    best_cfg, best_val_f1, best_pipe = "", -1.0, None

    for cfg_name, pipe in configs:
        pipe.fit(X_train, y_train_fit)
        val_pred = decode_preds(pipe.predict(X_val))
        metrics = evaluate_predictions(y_val, val_pred, f"{family_name} [{cfg_name}]")
        metrics["family"] = family_name
        metrics["config"] = cfg_name
        val_rows.append(metrics)
        if float(metrics["macro_f1"]) > best_val_f1:
            best_val_f1 = float(metrics["macro_f1"])
            best_cfg = cfg_name
            best_pipe = pipe

    assert best_pipe is not None
    val_df_out = pd.DataFrame(val_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    val_path = MODELS_OUT_DIR / f"{family_name}_val.csv"
    val_df_out.to_csv(val_path, index=False, encoding="utf-8-sig")

    test_pred = decode_preds(best_pipe.predict(X_test))
    test_row = evaluate_predictions(y_test, test_pred, family_name)
    test_row["locked_config"] = best_cfg
    test_row["val_macro_f1"] = best_val_f1
    test_row["n_test"] = len(y_test)

    test_df_out = pd.DataFrame([test_row])
    test_path = MODELS_OUT_DIR / f"{family_name}_test_metrics.csv"
    test_df_out.to_csv(test_path, index=False, encoding="utf-8-sig")

    preds_out = test_df[[ID_COL, TARGET_DX]].copy()
    preds_out[f"pred_{family_name}"] = test_pred
    preds_path = MODELS_OUT_DIR / f"{family_name}_test_predictions.csv"
    preds_out.to_csv(preds_path, index=False, encoding="utf-8-sig")

    print(
        f"[{family_name}] best={best_cfg} | val_macro_f1={best_val_f1:.4f} | "
        f"test_macro_f1={test_row['macro_f1']:.4f} | balanced_acc={test_row['balanced_accuracy']:.4f}"
    )
    print(f"  -> Saved {test_path}")
    return test_df_out
