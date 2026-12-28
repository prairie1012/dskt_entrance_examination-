"""Run the full DSKT entrance test pipeline (steps 01 -> 04)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> None:
    for module_name in ("01_eda", "02_missing_noise", "03_modeling", "04_experiments"):
        print(f"\n{'=' * 70}\nRunning {module_name}.py\n{'=' * 70}")
        mod = importlib.import_module(module_name)
        mod.main()


if __name__ == "__main__":
    main()
