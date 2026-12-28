# %% [markdown]
# # Bước 3c: Random Forest (mô hình cây)

# %%
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from config import PRIMARY_FEATURES_01, SEED
from modeling_common import make_preprocessor, run_model_experiment


def main() -> None:
    feature_cols = list(PRIMARY_FEATURES_01)
    configs = [
        (
            f"depth={d},leaf={leaf},cw={cw}",
            Pipeline(
                [
                    ("prep", make_preprocessor(feature_cols, scale_numeric=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=400,
                            max_depth=d,
                            min_samples_leaf=leaf,
                            class_weight=cw,
                            random_state=SEED,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        )
        for d in (6, 12, None)
        for leaf in (2, 5)
        for cw in (None, "balanced")
    ]
    run_model_experiment("RandomForest", configs)


if __name__ == "__main__":
    main()
