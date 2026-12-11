import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from .preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from .data_split import split_data

from .models import (
    build_hgb,
    build_rf,
    HGB_FEATURES,
    RF_FEATURES,
    LR_FEATURES
)

from .models import (
    SVM_FEATURES,
    build_svm
)

from .svm_tuned import build_final_svm

from .hgb_tuned import build_final_hgb
from .rf_tuned import build_final_rf

from .lr_tuned import (
    LR_BASELINE_PARAMS,
    build_tuned_lr,
    build_final_lr
)

from .hgb_tuned import build_final_hgb
from .rf_tuned import build_final_rf


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = ROOT / "outputs/results/overfitting_analysis"

N_SPLITS = 3

RANDOM_STATE = 42


# ==================== EVALUATION METRICS ====================

SCORING = {
    "accuracy": "accuracy",

    "precision": make_scorer(
        precision_score,
        zero_division=0
    ),

    "recall": make_scorer(
        recall_score,
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        zero_division=0
    ),

    "roc_auc": "roc_auc",

    "pr_auc": "average_precision"
}


# ==================== DATA PREPARATION ====================

def prepare_data():

    df = MakeClassificationCSV(
        include_additional=True
    )

    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    if df.shape[1] != 26:

        raise ValueError(
            "Expected 25 features and one target."
        )

    if len(group_features) != 22:

        raise ValueError(
            "Expected 22 original grouping features."
        )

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

    return (
        df,
        group_features,
        X_train,
        y_train,
        splits
    )


# ==================== FEATURE VALIDATION ====================

def validate_features(model, expected_features):

    used_features = [
        col
        for _, _, columns
        in model.named_steps["preprocessor"].transformers
        for col in columns
    ]

    if (
        len(used_features) != len(expected_features)
        or set(used_features) != set(expected_features)
    ):

        raise ValueError(
            "Selected features do not match "
            "the transformer features."
        )

    return used_features


# ==================== MODEL EVALUATION ====================

def evaluate_model(model, X_train, y_train, splits):

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=splits,
        scoring=SCORING,
        return_train_score=True,
        return_estimator=False,
        n_jobs=1,
        error_score="raise"
    )

    metrics = {}

    fold_results = []

    for metric in SCORING:

        train_scores = results[f"train_{metric}"]

        val_scores = results[f"test_{metric}"]

        gaps = train_scores - val_scores

        metrics[f"train_{metric}"] = float(
            train_scores.mean()
        )

        metrics[f"val_{metric}"] = float(
            val_scores.mean()
        )

        metrics[f"gap_{metric}"] = float(
            gaps.mean()
        )

        metrics[f"train_{metric}_std"] = float(
            train_scores.std()
        )

        metrics[f"val_{metric}_std"] = float(
            val_scores.std()
        )

        for fold in range(len(train_scores)):

            fold_results.append({
                "Fold": fold + 1,
                "Metric": metric,
                "Training": float(train_scores[fold]),
                "Validation": float(val_scores[fold]),
                "Gap": float(gaps[fold])
            })

    metrics["training_time"] = float(
        results["fit_time"].mean()
    )

    # Do not reward negative generalization gaps.

    metrics["overfitting_gap"] = max(
        0.0,
        metrics["gap_roc_auc"]
    )

    if not all(
        np.isfinite(value)
        for value in metrics.values()
    ):

        raise ValueError(
            "Non-finite evaluation metrics detected."
        )

    return metrics, fold_results


# ==================== DISPLAY MODEL RESULTS ====================

def display_model_results(model_name, metrics):

    print("\n" + "=" * 76)

    print(model_name)

    print("=" * 76)

    print(
        f"{'Metric':<20}"
        f"{'Training':>14}"
        f"{'Validation':>14}"
        f"{'Gap (pp)':>14}"
    )

    print("-" * 76)

    for metric in SCORING:

        train_score = metrics[f"train_{metric}"]

        val_score = metrics[f"val_{metric}"]

        gap = metrics[f"gap_{metric}"]

        print(
            f"{metric.upper():<20}"
            f"{train_score:>14.2%}"
            f"{val_score:>14.2%}"
            f"{gap * 100:>14.3f}"
        )

    print("-" * 76)

    print(
        f"Average training time: "
        f"{metrics['training_time']:.4f} seconds"
    )


# ==================== TRAIN VS VALIDATION PLOT ====================

def plot_train_vs_validation(df, metric):

    labels = df["Model"]

    x = np.arange(len(labels))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    train_bars = ax.bar(
        x - width / 2,
        df[f"train_{metric}"],
        width=width,
        label="Training"
    )

    val_bars = ax.bar(
        x + width / 2,
        df[f"val_{metric}"],
        width=width,
        label="Validation"
    )

    ax.bar_label(
        train_bars,
        fmt="%.3f",
        padding=3
    )

    ax.bar_label(
        val_bars,
        fmt="%.3f",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=15
    )

    ax.set_ylabel(metric.upper())

    ax.set_title(
        f"Training vs Validation - {metric.upper()}"
    )

    ax.set_ylim(0, 1.08)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"train_vs_validation_{metric}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================== GENERALIZATION GAP PLOT ====================

def plot_generalization_gap(df):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(
        df["Model"],
        df["gap_roc_auc"] * 100
    )

    ax.bar_label(
        bars,
        fmt="%.2f pp",
        padding=4
    )

    ax.axhline(
        1.5,
        linestyle="--",
        label="Maximum desired gap: 1.5 pp"
    )

    ax.set_ylabel(
        "ROC-AUC Generalization Gap (percentage points)"
    )

    ax.set_title(
        "Overfitting Comparison"
    )

    ax.tick_params(
        axis="x",
        rotation=15
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "roc_auc_generalization_gap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================== MAIN PIPELINE ====================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 80)

    print(
        "HGB, RF, LR and SVM - OVERFITTING ANALYSIS"
    )

    print("=" * 80)

    (
        df,
        group_features,
        X_train,
        y_train,
        splits

    ) = prepare_data()

    # ==================== MODEL CONFIGURATIONS ====================

    # ==================== MODEL CONFIGURATIONS ====================

    experiments = [

        (
            "HGB Baseline",

            build_hgb(
                HGB_FEATURES,
                class_weight="balanced"
            ),

            HGB_FEATURES
        ),

        (
            "HGB Tuned",

            build_final_hgb(),

            HGB_FEATURES
        ),

        (
            "RF Baseline",

            build_rf(
                RF_FEATURES,
                class_weight="balanced"
            ),

            RF_FEATURES
        ),

        (
            "RF Tuned",

            build_final_rf(),

            RF_FEATURES
        ),

        (
            "LR Baseline",

            build_tuned_lr(
                selected_features=LR_FEATURES,
                params=LR_BASELINE_PARAMS.copy()
            ),

            LR_FEATURES
        ),

        (
            "LR Tuned",

            build_final_lr(),

            LR_FEATURES
        ),

        (
            "SVM Baseline",

            build_svm(
                selected_features=SVM_FEATURES,
                C=1.0,
                gamma="scale",
                class_weight="balanced"
            ),

            SVM_FEATURES
        ),

        (
            "SVM Tuned",

            build_final_svm(),

            SVM_FEATURES
        )
    ]

    comparison = []

    all_fold_results = []

    # ==================== EVALUATE MODELS ====================

    for name, model, features in experiments:

        validate_features(
            model,
            features
        )

        metrics, fold_results = evaluate_model(
            model,
            X_train,
            y_train,
            splits
        )

        display_model_results(
            name,
            metrics
        )

        comparison.append({
            "Model": name,
            "Features": len(features),
            **metrics
        })

        for row in fold_results:

            all_fold_results.append({
                "Model": name,
                **row
            })

    comparison_df = pd.DataFrame(
        comparison
    )

    folds_df = pd.DataFrame(
        all_fold_results
    )

    # ==================== FINAL COMPARISON ====================

    print("\n" + "=" * 110)

    print("FINAL OVERFITTING COMPARISON")

    print("=" * 110)

    print(
        f"{'Model':<20}"
        f"{'Train AUC':>13}"
        f"{'Val AUC':>13}"
        f"{'AUC Gap':>13}"
        f"{'Train F1':>13}"
        f"{'Val F1':>13}"
        f"{'F1 Gap':>13}"
    )

    print("-" * 110)

    for _, row in comparison_df.iterrows():

        print(
            f"{row['Model']:<20}"
            f"{row['train_roc_auc']:>13.2%}"
            f"{row['val_roc_auc']:>13.2%}"
            f"{row['gap_roc_auc'] * 100:>13.3f}"
            f"{row['train_f1']:>13.2%}"
            f"{row['val_f1']:>13.2%}"
            f"{row['gap_f1'] * 100:>13.3f}"
        )

    print("-" * 110)

    print("All gaps are expressed in percentage points.")

    # ==================== SAVE RESULTS ====================

    comparison_df.to_csv(
        OUTPUT_DIR / "overfitting_comparison.csv",
        index=False
    )

    folds_df.to_csv(
        OUTPUT_DIR / "fold_results.csv",
        index=False
    )

    # ==================== GENERATE VISUALIZATIONS ====================

    for metric in SCORING:

        plot_train_vs_validation(
            comparison_df,
            metric
        )

    plot_generalization_gap(
        comparison_df
    )

    print("\nResults saved to:")

    print(OUTPUT_DIR)

    return comparison_df


if __name__ == "__main__":

    main()