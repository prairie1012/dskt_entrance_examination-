# %% [markdown]
# # Bước 3f: XGBoost (`XGBClassifier`)

# %%
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from config import PRIMARY_FEATURES_01, SEED
from modeling_common import make_preprocessor, run_model_experiment


def main() -> None:
    feature_cols = list(PRIMARY_FEATURES_01)
    configs = [
        (
            f"depth={d},lr={lr},n={n}",
            Pipeline(
                [
                    ("prep", make_preprocessor(feature_cols, scale_numeric=False)),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=n,
                            max_depth=d,
                            learning_rate=lr,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            tree_method="hist",
                            eval_metric="mlogloss",
                            random_state=SEED,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        )
        for d in (3, 5)
        for lr in (0.03, 0.08)
        for n in (200, 400)
    ]
    run_model_experiment("XGBoost", configs, encode_labels=True)


if __name__ == "__main__":
    main()
