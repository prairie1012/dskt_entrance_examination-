# %% [markdown]
# # Bước 3h: CatBoost (`CatBoostClassifier`)

# %%
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from catboost import CatBoostClassifier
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
                        CatBoostClassifier(
                            iterations=400,
                            depth=d,
                            learning_rate=lr,
                            auto_class_weights=cw,
                            random_seed=SEED,
                            thread_count=-1,
                            verbose=0,
                        ),
                    ),
                ]
            ),
        )
        for d in (4, 6)
        for lr in (0.03, 0.08)
        for cw in (None, "Balanced")
    ]
    run_model_experiment("CatBoost", configs, encode_labels=True)


if __name__ == "__main__":
    main()
