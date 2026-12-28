# %% [markdown]
# # Bước 3b: Logistic Regression (mô hình tuyến tính)

# %%
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import PRIMARY_FEATURES_01, SEED
from modeling_common import make_preprocessor, run_model_experiment


def main() -> None:
    feature_cols = list(PRIMARY_FEATURES_01)
    configs = [
        (
            f"C={c},cw={cw}",
            Pipeline(
                [
                    ("prep", make_preprocessor(feature_cols, scale_numeric=True)),
                    (
                        "clf",
                        LogisticRegression(
                            C=c,
                            class_weight=cw,
                            max_iter=2000,
                            random_state=SEED,
                        ),
                    ),
                ]
            ),
        )
        for c in (0.1, 1.0, 10.0)
        for cw in (None, "balanced")
    ]
    run_model_experiment("LogisticRegression", configs)


if __name__ == "__main__":
    main()
