# %% [markdown]
# # Bước 3g: LightGBM (`LGBMClassifier`)

# %%
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from config import PRIMARY_FEATURES_01, SEED
from modeling_common import make_preprocessor, run_model_experiment


def main() -> None:
    feature_cols = list(PRIMARY_FEATURES_01)
    configs = [
        (
            f"depth={d},lr={lr},cw={cw}",
            Pipeline(
                [
                    ("prep", make_preprocessor(feature_cols, scale_numeric=False)),
                    (
                        "clf",
                        LGBMClassifier(
                            n_estimators=300,
                            max_depth=d,
                            learning_rate=lr,
                            class_weight=cw,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            random_state=SEED,
                            n_jobs=-1,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        )
        for d in (3, 6)
        for lr in (0.03, 0.08)
        for cw in (None, "balanced")
    ]
    run_model_experiment("LightGBM", configs, encode_labels=True)


if __name__ == "__main__":
    main()
