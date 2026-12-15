
import time
import numpy as np
import pandas as pd

from ..main_For_All import (
    ROOT,
    RANDOM_STATE,
    N_SPLITS,
    NN_DEVICE,
    TORCH_AVAILABLE,
    add_dr_variants,
    evaluate_model_cv,
    build_final_rf,
    build_final_nn,
    MakeClassificationCSV,
    ADDITIONAL_FEATURES,
    split_data,
    StratifiedGroupKFold,
)


# ==================== CONFIGURATION ====================

OUTPUT_DIR = ROOT / "outputs/results/remaining_pca_lda"

MAX_GAP_PP = 2.0


# ==================== MAIN ====================

def main():

    start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for NN.")

    import torch

    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)

    print("=" * 90)
    print("FINAL PCA/LDA EXPERIMENTS: RF AND NN")
    print("=" * 90)

    print("Maximum gap:", MAX_GAP_PP, "pp")
    print("NN device:", NN_DEVICE)

    # ==================== DATA ====================

    df = MakeClassificationCSV(
        include_additional=True
    )

    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test

    ) = split_data(
        df,
        group_features=group_features
    )

    if set(groups_train) & set(groups_test):
        raise ValueError("Train/test group overlap.")

    # Test set is not used for evaluation.

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(
        cv.split(
            X_train,
            y_train,
            groups_train
        )
    )

    for train_idx, val_idx in splits:

        if (
            set(groups_train.iloc[train_idx])
            & set(groups_train.iloc[val_idx])
        ):
            raise ValueError("CV group overlap.")

    # ==================== MODELS ====================

    models = [

        (
            "RF Tuned",
            build_final_rf()
        ),

        (
            "NN Tuned",
            build_final_nn(
                device=NN_DEVICE,
                verbose=False
            )
        )
    ]

    rows = []

    # ==================== EXPERIMENTS ====================

    for base_name, base_model in models:

        print("\n" + "=" * 90)
        print(base_name)
        print("=" * 90)

        variants = [
            (base_name, base_model)
        ]

        variants.extend(
            add_dr_variants(
                base_name,
                base_model
            )
        )

        original_auc = None

        for i, (name, model) in enumerate(
            variants,
            start=1
        ):

            print(
                f"\nExperiment {i}/{len(variants)}: {name}",
                flush=True
            )

            row, _ = evaluate_model_cv(
                "2. Tuned" if i == 1 else "3. PCA/LDA",
                name,
                model,
                X_train,
                y_train,
                groups_train,
                splits
            )

            if original_auc is None:

                original_auc = row["CV AUC"]

            row["Base Model"] = base_name

            row["Gap (pp)"] = abs(
                row["Gap (pp)"]
            )

            row["Delta AUC (pp)"] = (
                row["CV AUC"] - original_auc
            ) * 100

            row["Accepted"] = (
                row["Gap (pp)"] <= MAX_GAP_PP
            )

            rows.append(row)

            # Save immediately after every experiment.

            pd.DataFrame(rows).to_csv(
                OUTPUT_DIR / "rf_nn_pca_lda_comparison.csv",
                index=False
            )

    # ==================== FINAL COMPARISON ====================

    results = pd.DataFrame(rows)

    results = results.sort_values(
        ["Base Model", "CV AUC", "Gap (pp)"],
        ascending=[True, False, True]
    )

    results.to_csv(
        OUTPUT_DIR / "rf_nn_pca_lda_comparison.csv",
        index=False
    )

    columns = [
        "Model",
        "Train AUC",
        "CV AUC",
        "Delta AUC (pp)",
        "Gap (pp)",
        "CV Acc",
        "CV Prec",
        "CV Rec",
        "CV F1",
        "CV PR-AUC",
        "Time (s)",
        "Accepted"
    ]

    print("\n" + "=" * 120)
    print("FINAL PCA/LDA COMPARISON")
    print("=" * 120)

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    # ==================== BEST CONFIGURATIONS ====================

    best_rows = []

    for base_name, _ in models:

        accepted = results[
            (results["Base Model"] == base_name)
            & (results["Accepted"])
        ]

        print(f"\nBest accepted {base_name}:")

        if accepted.empty:

            print("No accepted configuration.")
            continue

        # Select highest validation ROC-AUC.
        # In case of a tie, select the smaller gap.

        best = accepted.sort_values(
            ["CV AUC", "Gap (pp)"],
            ascending=[False, True]
        ).iloc[0]

        best_rows.append(best.to_dict())

        print("Model:", best["Model"])
        print(f"CV AUC: {best['CV AUC']:.4%}")
        print(f"CV F1: {best['CV F1']:.4%}")
        print(f"Gap: {best['Gap (pp)']:.4f} pp")
        print(
            f"Improvement: "
            f"{best['Delta AUC (pp)']:+.4f} pp"
        )

    pd.DataFrame(
        best_rows,
        columns=results.columns
    ).to_csv(
        OUTPUT_DIR / "best_configurations.csv",
        index=False
    )

    print("\n" + "=" * 90)

    print(
        f"Total execution time: "
        f"{(time.perf_counter() - start) / 60:.2f} minutes"
    )

    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
