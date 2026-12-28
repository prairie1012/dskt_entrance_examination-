# %% [markdown]
# # Bước 3 (Wrapper): Chạy lần lượt Baseline + từng Model + Evaluate

# %%
from __future__ import annotations

import importlib
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> None:
    modules = (
        "03a_baseline",
        "03b_logistic_regression",
        "03c_random_forest",
        "03d_gaussian_nb",
        "03f_xgboost",
        "03g_lightgbm",
        "03h_catboost",
        "03e_evaluate",
    )
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        mod.main()


if __name__ == "__main__":
    main()
