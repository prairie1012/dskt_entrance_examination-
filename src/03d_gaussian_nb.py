# %% [markdown]
# # Bước 3d: Gaussian Naive Bayes (mô hình xác suất cổ điển)

# %%
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from config import PRIMARY_FEATURES_01
from modeling_common import make_preprocessor, run_model_experiment


def main() -> None:
    feature_cols = list(PRIMARY_FEATURES_01)
    configs = [
        (
            f"var_smooth={vs}",
            Pipeline(
                [
                    ("prep", make_preprocessor(feature_cols, scale_numeric=True)),
                    ("clf", GaussianNB(var_smoothing=vs)),
                ]
            ),
        )
        for vs in (1e-9, 1e-6, 1e-3)
    ]
    run_model_experiment("GaussianNB", configs)


if __name__ == "__main__":
    main()
