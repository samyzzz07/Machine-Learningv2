import time

import pandas as pd
import torch

from ..nn_model import build_nn
from .nn_experiments import evaluate_nn

from ..overfitting_analysis import (
    prepare_data,
    validate_features
)

from .nn_epoch_experiments import (
    OUTPUT_DIR,
    COMPARISON_PATH,
    FOLD_RESULTS_PATH,
    HIDDEN_LAYERS,
    DROPOUT,
    WEIGHT_DECAY,
    LEARNING_RATE,
    BATCH_SIZE,
    DEVICE,
    save_results,
    save_visualizations,
    display_comparison
)


# ==================== CONFIGURATION ====================

NEW_EXPERIMENTS = [
    (17, 11),
    (18, 12),
    (19, 13),
    (20, 14)
]


# ==================== MAIN PIPELINE ====================

def main():

    execution_start = time.perf_counter()

    print("=" * 90)
    print("NEURAL NETWORK - EXTENDED EPOCH EXPERIMENTS")
    print("=" * 90)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    # ==================== LOAD PREVIOUS RESULTS ====================

    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            "Previous epoch experiments were not found."
        )

    if not FOLD_RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Previous epoch fold results were not found."
        )

    previous_results = pd.read_csv(
        COMPARISON_PATH
    )

    previous_fold_results = pd.read_csv(
        FOLD_RESULTS_PATH
    )

    comparison = previous_results.to_dict(
        orient="records"
    )

    all_fold_results = previous_fold_results.to_dict(
        orient="records"
    )

    completed_epochs = set(
        previous_results["epochs"].astype(int)
    )

    print("\nPrevious experiments loaded successfully.")

    print(
        "Completed epoch values:",
        sorted(completed_epochs)
    )

    print(
        "Previous experiments:",
        len(comparison)
    )

    # ==================== DATA PREPARATION ====================

    (
        df,
        group_features,
        X_train,
        y_train,
        splits
    ) = prepare_data()

    all_features = X_train.columns.tolist()

    if len(all_features) != 25:
        raise ValueError(
            "Expected exactly 25 features."
        )

    # ==================== NEW EXPERIMENTS ====================

    for experiment_number, epochs in NEW_EXPERIMENTS:

        # Avoid repeating completed experiments.

        if epochs in completed_epochs:

            print(
                f"\n{epochs} epochs already completed. "
                "Skipping."
            )

            continue

        name = (
            f"Experiment {experiment_number} - "
            f"{epochs} Epochs"
        )

        print("\n" + "=" * 90)
        print(name)
        print("=" * 90)

        print("Hidden layers:", HIDDEN_LAYERS)
        print("Dropout:", DROPOUT)
        print("Weight decay:", WEIGHT_DECAY)
        print("Epochs:", epochs)
        print("Learning rate:", LEARNING_RATE)
        print("Batch size:", BATCH_SIZE)

        # ==================== BUILD MODEL ====================

        model = build_nn(

            selected_features=all_features,

            class_weight="balanced",

            hidden_layers=HIDDEN_LAYERS,

            learning_rate=LEARNING_RATE,

            weight_decay=WEIGHT_DECAY,

            batch_size=BATCH_SIZE,

            epochs=epochs,

            dropout=DROPOUT,

            device=DEVICE,

            verbose=True
        )

        validate_features(
            model,
            all_features
        )

        # ==================== EVALUATE MODEL ====================

        summary, fold_rows = evaluate_nn(

            name,

            model,

            X_train,

            y_train,

            splits
        )

        # ==================== EXPERIMENT METADATA ====================

        summary["features"] = len(
            all_features
        )

        summary["hidden_layers"] = str(
            HIDDEN_LAYERS
        )

        summary["dropout"] = DROPOUT

        summary["weight_decay"] = WEIGHT_DECAY

        summary["epochs"] = epochs

        summary["learning_rate"] = LEARNING_RATE

        summary["batch_size"] = BATCH_SIZE

        # ==================== APPEND RESULTS ====================

        comparison.append(summary)

        all_fold_results.extend(
            fold_rows
        )

        completed_epochs.add(epochs)

        # Save progress after every experiment.

        save_results(comparison)

        pd.DataFrame(
            all_fold_results
        ).to_csv(
            FOLD_RESULTS_PATH,
            index=False
        )

        print(
            f"\nExperiment {experiment_number} saved."
        )

    # ==================== FINAL COMPARISON ====================

    comparison_df = save_results(
        comparison
    )

    display_comparison(
        comparison_df
    )

    # ==================== UPDATE ALL GRAPHS ====================

    save_visualizations(
        comparison_df
    )

    # ==================== EXECUTION SUMMARY ====================

    execution_time = (
        time.perf_counter() - execution_start
    )

    print("\n" + "=" * 90)
    print("EXECUTION SUMMARY")
    print("=" * 90)

    print(
        "Total completed experiments:",
        len(comparison_df)
    )

    print(
        f"Total execution time: "
        f"{execution_time:.2f} seconds"
    )

    print(
        f"Total execution time: "
        f"{execution_time / 60:.2f} minutes"
    )

    print("\nUpdated results saved to:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()