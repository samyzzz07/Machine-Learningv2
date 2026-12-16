import json
import hashlib
import optuna
import pandas as pd
import sklearn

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

from optuna.samplers import TPESampler
from optuna.trial import TrialState

from ..preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from ..data_split import split_data
from ..models import HGB_FEATURES

from ..hgb_tuned import (
    build_tuned_hgb,
    suggest_hgb_parameters,
    HGB_BASELINE_PARAMS
)


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / "outputs/results/hgb_optuna_16_features"

DATABASE_PATH = OUTPUT_DIR / "hgb_study.db"

STORAGE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

STUDY_NAME = "balanced_hgb_16_features_v1"

TOTAL_TRIALS = 200

N_SPLITS = 3

OPTIMIZATION_METRIC = "roc_auc"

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


# ==================== MODEL EVALUATION ====================

def evaluate_model(model, X_train, y_train, splits):

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=splits,
        scoring=SCORING,
        n_jobs=1,
        return_train_score=False,
        error_score="raise"
    )

    metrics = {}

    for metric in SCORING:

        metrics[metric] = float(
            results[f"test_{metric}"].mean()
        )

        metrics[f"{metric}_std"] = float(
            results[f"test_{metric}"].std()
        )

    metrics["training_time"] = float(
        results["fit_time"].mean()
    )

    return metrics


# ==================== OPTUNA OBJECTIVE ====================

def create_objective(X_train, y_train, splits):

    def objective(trial):

        # Select hyperparameters
        params = suggest_hgb_parameters(trial)

        # Build balanced HGB model
        model = build_tuned_hgb(
            selected_features=HGB_FEATURES,
            params=params
        )

        # Cross-validation
        metrics = evaluate_model(
            model,
            X_train,
            y_train,
            splits
        )

        # Store all evaluation metrics
        for name, value in metrics.items():

            trial.set_user_attr(
                name,
                value
            )

        # Return the optimization metric
        return metrics[OPTIMIZATION_METRIC]

    return objective


# ==================== TRIAL CALLBACK ====================

def trial_callback(study, trial):

    if trial.state != TrialState.COMPLETE:
        return

    metrics = trial.user_attrs

    completed = len(
        study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE,)
        )
    )

    print("\n" + "=" * 70)

    print(
        f"COMPLETED TRIALS: "
        f"{completed}/{TOTAL_TRIALS}"
    )

    print("=" * 70)

    print("Accuracy :", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall   :", round(metrics["recall"], 4))
    print("F1-score :", round(metrics["f1"], 4))
    print("ROC-AUC  :", round(metrics["roc_auc"], 4))
    print("PR-AUC   :", round(metrics["pr_auc"], 4))

    print(
        "Training time:",
        round(metrics["training_time"], 4),
        "seconds"
    )

    print(
        "\nBest optimization score so far:",
        round(study.best_value, 4)
    )

    print("Best trial:", study.best_trial.number)


# ==================== EXTRACT TRIAL RESULTS ====================

def extract_results(study):

    comparison = []

    for trial in study.trials:

        if trial.state != TrialState.COMPLETE:
            continue

        metrics = trial.user_attrs

        comparison.append({

            "Trial": trial.number,

            **trial.params,

            "Accuracy": metrics["accuracy"],

            "Precision": metrics["precision"],

            "Recall": metrics["recall"],

            "F1": metrics["f1"],

            "ROC-AUC": metrics["roc_auc"],

            "ROC-AUC Std": metrics["roc_auc_std"],

            "PR-AUC (AP)": metrics["pr_auc"],

            "Time": metrics["training_time"]
        })

    return pd.DataFrame(comparison)


# ==================== SAVE VISUALIZATIONS ====================

def save_visualizations(study):

    from optuna.visualization.matplotlib import (
        plot_optimization_history,
        plot_param_importances,
        plot_parallel_coordinate,
        plot_slice
    )

    import matplotlib.pyplot as plt

    figures = {
        "optimization_history": plot_optimization_history,
        "hyperparameter_importance": plot_param_importances,
        "parallel_coordinate": plot_parallel_coordinate,
        "parameter_slice": plot_slice
    }

    for name, plot_function in figures.items():

        try:

            plt.close("all")

            axes = plot_function(study)

            if hasattr(axes, "figure"):

                figure = axes.figure

            else:

                figure = plt.gcf()

            figure.set_size_inches(14, 8)

            figure.savefig(
                OUTPUT_DIR / f"{name}.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close("all")

            print(f"Saved: {name}.png")

        except Exception as error:

            print(
                f"Could not generate {name}: {error}"
            )

            plt.close("all")


# ==================== BASELINE COMPARISON ====================

def compare_baseline_and_tuned(
    study,
    X_train,
    y_train,
    splits
):

    # Find the original baseline trial
    baseline_trial = next(
        (
            trial
            for trial in study.trials

            if trial.state == TrialState.COMPLETE
            and trial.params == HGB_BASELINE_PARAMS
        ),
        None
    )

    # Reuse baseline results if available
    if baseline_trial is not None:

        baseline_metrics = baseline_trial.user_attrs

    else:

        baseline_model = build_tuned_hgb(
            selected_features=HGB_FEATURES,
            params=HGB_BASELINE_PARAMS
        )

        baseline_metrics = evaluate_model(
            baseline_model,
            X_train,
            y_train,
            splits
        )

    tuned_metrics = study.best_trial.user_attrs

    comparison = []

    for name, metrics in [
        ("Balanced HGB Baseline", baseline_metrics),
        ("Balanced HGB Tuned", tuned_metrics)
    ]:

        comparison.append({

            "Model": name,

            "Features": len(HGB_FEATURES),

            "Accuracy": metrics["accuracy"],

            "Precision": metrics["precision"],

            "Recall": metrics["recall"],

            "F1": metrics["f1"],

            "ROC-AUC": metrics["roc_auc"],

            "PR-AUC (AP)": metrics["pr_auc"],

            "Time": metrics["training_time"]
        })

    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 100)
    print("BASELINE VS TUNED HGB")
    print("=" * 100)

    print(
        comparison_df.round(4)
        .to_string(index=False)
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "baseline_vs_tuned_hgb.csv",
        index=False
    )

    return comparison_df


# ==================== MAIN PIPELINE ====================

def main():

    print("=" * 80)
    print("BALANCED HGB - OPTUNA HYPERPARAMETER TUNING")
    print("=" * 80)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==================== DATA PREPARATION ====================

    df = MakeClassificationCSV(
        include_additional=True
    )

    # Verify current feature configuration
    if len(HGB_FEATURES) != 16:

        raise ValueError(
            "Expected exactly 16 HGB features."
        )

    # Verify that special requests are included
    if (
        "TotalOfSpecialRequests" not in df.columns
        or "TotalOfSpecialRequests" not in HGB_FEATURES
    ):

        raise ValueError(
            "TotalOfSpecialRequests must be included."
        )

    # Verify all selected features exist
    missing_features = [
        feature
        for feature in HGB_FEATURES
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Verify total available features
    if df.shape[1] != 26:

        raise ValueError(
            "Expected 25 features and one target column."
        )

    # ==================== PRESERVE ORIGINAL GROUPS ====================

    group_features = [
        col for col in df.columns
        if col != "IsCanceled"
        and col not in ADDITIONAL_FEATURES
    ]

    if len(group_features) != 22:

        raise ValueError(
            "Expected 22 original grouping features."
        )

    # ==================== DATA SPLITTING ====================

    (
        X_train, X_test,
        y_train, y_test,
        groups_train, groups_test
    ) = split_data(
        df,
        group_features=group_features
    )

    print("\nSelected HGB features:")

    for feature in HGB_FEATURES:

        print("-", feature)

    print(
        "\nNumber of available features:",
        X_train.shape[1]
    )

    print(
        "Number of selected features:",
        len(HGB_FEATURES)
    )

    # ==================== CROSS-VALIDATION ====================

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

    # ==================== OPTUNA SAMPLER ====================

    sampler = TPESampler(
        seed=RANDOM_STATE,
        n_startup_trials=20
    )

    # ==================== CREATE OR RESUME STUDY ====================

    study = optuna.create_study(

        study_name=STUDY_NAME,

        storage=STORAGE_URL,

        sampler=sampler,

        direction="maximize",

        load_if_exists=True
    )

    # ==================== STUDY CONFIGURATION ====================

    # Prevent mixing trials from different datasets
    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            df,
            index=True
        ).values.tobytes()
    ).hexdigest()

    configuration = {

        "data_hash": data_hash,

        "features": list(HGB_FEATURES),

        "group_features": group_features,

        "folds": N_SPLITS,

        "random_state": RANDOM_STATE,

        "metric": OPTIMIZATION_METRIC,

        "sklearn_version": sklearn.__version__,

        "search_space_version": 1,

        "class_weight": "balanced"
    }

    saved_configuration = study.user_attrs.get(
        "configuration"
    )

    if saved_configuration is None:

        study.set_user_attr(
            "configuration",
            configuration
        )

    elif saved_configuration != configuration:

        raise ValueError(
            "The study configuration has changed. "
            "Use a new STUDY_NAME before continuing."
        )

    # ==================== BASELINE TRIAL ====================

    # Evaluate the original balanced HGB first
    if len(study.trials) == 0:

        study.enqueue_trial(
            HGB_BASELINE_PARAMS
        )

    # ==================== CHECK COMPLETED TRIALS ====================

    completed_trials = len(
        study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE,)
        )
    )

    remaining_trials = max(
        TOTAL_TRIALS - completed_trials,
        0
    )

    print("\n" + "=" * 70)
    print("OPTUNA STUDY INFORMATION")
    print("=" * 70)

    print("Study:", STUDY_NAME)

    print("Total requested trials:", TOTAL_TRIALS)

    print("Completed trials:", completed_trials)

    print("Remaining trials:", remaining_trials)

    print("CV folds:", N_SPLITS)

    print("Selected features:", len(HGB_FEATURES))

    print("Class balancing: Enabled")

    print("Optimization metric:", OPTIMIZATION_METRIC)

    print(
        "Remaining CV trainings:",
        remaining_trials * N_SPLITS
    )

    # ==================== START OPTIMIZATION ====================

    objective = create_objective(
        X_train,
        y_train,
        splits
    )

    if remaining_trials > 0:

        try:

            study.optimize(
                objective,
                n_trials=remaining_trials,
                n_jobs=1,
                callbacks=[trial_callback],
                gc_after_trial=True
            )

        except KeyboardInterrupt:

            print(
                "\nTuning interrupted. "
                "Completed trials are saved."
            )

    else:

        print("\nStudy already completed.")

    # ==================== EXTRACT RESULTS ====================

    comparison = extract_results(study)

    if comparison.empty:

        print("No completed trials available.")

        return

    metric_columns = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC (AP)"
    }

    ranking_column = metric_columns[
        OPTIMIZATION_METRIC
    ]

    comparison = comparison.sort_values(
        by=ranking_column,
        ascending=False
    ).reset_index(drop=True)

    # ==================== SAVE TRIAL RESULTS ====================

    comparison.to_csv(
        OUTPUT_DIR / "hgb_optuna_comparison.csv",
        index=False
    )

    study.trials_dataframe().to_csv(
        OUTPUT_DIR / "hgb_complete_trials.csv",
        index=False
    )

    # ==================== TOP 20 CONFIGURATIONS ====================

    print("\n" + "=" * 100)

    print(
        f"TOP 20 CONFIGURATIONS BY {ranking_column}"
    )

    print("=" * 100)

    print(
        comparison.head(20)
        .round(4)
        .to_string(index=False)
    )

    # ==================== BEST PARAMETERS ====================

    print("\n" + "=" * 70)
    print("BEST HGB PARAMETERS")
    print("=" * 70)

    best_params = study.best_params.copy()

    for name, value in best_params.items():

        print(f"{name}: {value}")

    print("class_weight: balanced")

    print("early_stopping: False")

    print("random_state: 42")

    # ==================== BEST METRICS ====================

    print("\n" + "=" * 70)
    print("BEST HGB CROSS-VALIDATION RESULTS")
    print("=" * 70)

    print("Best trial:", study.best_trial.number)

    for metric in SCORING:

        mean = study.best_trial.user_attrs[metric]

        std = study.best_trial.user_attrs[
            f"{metric}_std"
        ]

        print(
            f"{metric}: "
            f"{mean:.4f} (+/- {std:.4f})"
        )

    print(
        "Training time:",
        round(
            study.best_trial.user_attrs[
                "training_time"
            ],
            4
        ),
        "seconds"
    )

    # ==================== SAVE BEST PARAMETERS ====================

    best_parameters_output = {

        **best_params,

        "class_weight": "balanced",

        "early_stopping": False,

        "random_state": RANDOM_STATE
    }

    with open(
        OUTPUT_DIR / "best_hgb_parameters.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            best_parameters_output,
            file,
            indent=4
        )

    # ==================== SAVE SELECTED FEATURES ====================

    with open(
        OUTPUT_DIR / "hgb_selected_features.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            HGB_FEATURES,
            file,
            indent=4
        )

    # ==================== BEST INDIVIDUAL METRICS ====================

    for metric in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC (AP)"
    ]:

        print("\n" + "=" * 70)

        print(f"BEST CONFIGURATION BY {metric}")

        print("=" * 70)

        print(
            comparison.nlargest(1, metric)
            .round(4)
            .to_string(index=False)
        )

    # ==================== BASELINE VS TUNED ====================

    compare_baseline_and_tuned(
        study,
        X_train,
        y_train,
        splits
    )

    # ==================== GENERATE GRAPHS ====================

    if len(comparison) >= 2:

        save_visualizations(study)

    # ==================== FINAL INFORMATION ====================

    print("\n" + "=" * 80)
    print("OPTUNA TUNING RESULTS SAVED")
    print("=" * 80)

    print("Output directory:", OUTPUT_DIR)

    print("Best trial:", study.best_trial.number)

    print(
        "Best optimization score:",
        round(study.best_value, 4)
    )

    print(
        "Completed trials:",
        len(comparison)
    )

    return study


if __name__ == "__main__":
    main()