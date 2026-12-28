# %% [markdown]
# # Bước 3a: Baseline (`DummyClassifier - most_frequent`)

# %%
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from config import PRIMARY_FEATURES_01
from modeling_common import make_preprocessor, run_model_experiment


def main() -> None:
    configs = [
        (
            "most_frequent",
            Pipeline(
                [
                    ("prep", make_preprocessor(list(PRIMARY_FEATURES_01), scale_numeric=False)),
                    ("clf", DummyClassifier(strategy="most_frequent")),
                ]
            ),
        )
    ]
    run_model_experiment("Dummy_MostFrequent", configs)


if __name__ == "__main__":
    main()
