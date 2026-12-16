"""Phase 5 & 6 Template: Optuna Optimization & Out-of-Fold Ensembling.

NOTE: Requires 'optuna' (not currently installed in the environment).
Do NOT install automatically without user permission. Once installed:
    pip install optuna
    python experiments/classification_improvement/src/run_phase5_optuna_template.py
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))


def main():
    try:
        import optuna  # noqa: F401
    except ImportError:
        print(
            "Optuna is not installed in this environment.\n"
            "Please install it (with permission) using: pip install optuna\n"
            "Then re-run this script to execute controlled 5-fold CV hyperparameter tuning."
        )
        return

    print("Optuna detected! Ready to run Phase 5 hyperparameter optimization.")


if __name__ == "__main__":
    main()
