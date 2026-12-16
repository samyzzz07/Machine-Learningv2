import json
import hashlib
import inspect
import warnings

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

from sklearn.exceptions import ConvergenceWarning

from optuna.samplers import TPESampler
from optuna.trial import TrialState

from ..preprocessing import (
    MakeClassificationCSV,
    ADDITIONAL_FEATURES
)

from ..data_split import split_data

from ..models import (
    LR_FEATURES,
    build_selected_preprocessor
)

from .. import feature_transformer

from ..lr_tuned import (
    build_tuned_lr,
    suggest_lr_parameters,
    LR_BASELINE_PARAMS
)


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / "outputs/results/lr_optuna_14_features"

DATABASE_PATH = OUTPUT_DIR / "lr_study.db"

STORAGE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

STUDY_NAME = "balanced_lr_14_features_v1"

TOTAL_TRIALS = 100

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


METRIC_COLUMNS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC (AP)"
}


# ==================== MODEL EVALUATION ====================

def evaluate_model(model, X_train, y_train, splits):

    # Detect models that fail to converge
    with warnings.catch_warnings():

        warnings.simplefilter(
            "error",
            ConvergenceWarning
        )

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
        params = suggest_lr_parameters(trial)

        # Store complete model parameters
        trial.set_user_attr(
            "model_params",
            params
        )

        # Build balanced LR
        model = build_tuned_lr(
            selected_features=LR_FEATURES,
            params=params
        )

        try:

            metrics = evaluate_model(
                model,
                X_train,
                y_train,
                splits
            )

        except ConvergenceWarning:

            trial.set_user_attr(
                "converged",
                False
            )

            raise optuna.TrialPruned(
                "Logistic Regression failed to converge."
            )

        trial.set_user_attr(
            "converged",
            True
        )

        # Store all evaluation metrics
        for name, value in metrics.items():

            trial.set_user_attr(
                name,
                value
            )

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

    for metric, display_name in METRIC_COLUMNS.items():

        print(
            f"{display_name}: "
            f"{metrics[metric]:.4f}"
        )

    print(
        "Training time:",
        round(metrics["training_time"], 4),
        "seconds"
    )

    print(
        "Best optimization score:",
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

        row = {
            "Trial": trial.number,
            **metrics["model_params"]
        }

        for metric, display_name in METRIC_COLUMNS.items():

            row[display_name] = metrics[metric]

        row["ROC-AUC Std"] = metrics["roc_auc_std"]

        row["Time"] = metrics["training_time"]

        comparison.append(row)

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

            print(f"Saved: {name}.png")

        except Exception as error:

            print(
                f"Could not generate {name}: {error}"
            )

        finally:

            plt.close("all")


# ==================== BASELINE COMPARISON ====================

def compare_baseline_and_tuned(
    study,
    X_train,
    y_train,
    splits
):

    baseline_trial = next(
        (
            trial
            for trial in study.trials

            if trial.state == TrialState.COMPLETE

            and trial.user_attrs.get("model_params")
            == LR_BASELINE_PARAMS
        ),
        None
    )

    # Reuse the baseline trial if available
    if baseline_trial is not None:

        baseline_metrics = baseline_trial.user_attrs

    else:

        baseline_model = build_tuned_lr(
            selected_features=LR_FEATURES,
            params=LR_BASELINE_PARAMS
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
        ("Balanced LR Baseline", baseline_metrics),
        ("Balanced LR Tuned", tuned_metrics)
    ]:

        row = {
            "Model": name,
            "Features": len(LR_FEATURES)
        }

        for metric, display_name in METRIC_COLUMNS.items():

            row[display_name] = metrics[metric]

        row["Time"] = metrics["training_time"]

        comparison.append(row)

    comparison_df = pd.DataFrame(comparison)

    print("\n" + "=" * 100)
    print("BASELINE VS TUNED LOGISTIC REGRESSION")
    print("=" * 100)

    print(
        comparison_df.round(4)
        .to_string(index=False)
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "baseline_vs_tuned_lr.csv",
        index=False
    )

    return comparison_df


# ==================== STUDY CONFIGURATION ====================

def get_study_configuration(df, group_features):

    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            df,
            index=True
        ).values.tobytes()
    ).hexdigest()

    # Detect changes in preprocessing and model code
    source_code = "\n".join([
        inspect.getsource(MakeClassificationCSV),
        inspect.getsource(feature_transformer),
        inspect.getsource(build_selected_preprocessor),
        inspect.getsource(split_data),
        inspect.getsource(build_tuned_lr),
        inspect.getsource(suggest_lr_parameters),
        inspect.getsource(evaluate_model),
        inspect.getsource(create_objective)
    ])

    code_hash = hashlib.sha256(
        source_code.encode("utf-8")
    ).hexdigest()

    return {

        "data_hash": data_hash,

        "code_hash": code_hash,

        "features": list(LR_FEATURES),

        "group_features": group_features,

        "columns": df.columns.tolist(),

        "dtypes": df.dtypes.astype(str).tolist(),

        "folds": N_SPLITS,

        "random_state": RANDOM_STATE,

        "metric": OPTIMIZATION_METRIC,

        "sklearn_version": sklearn.__version__,

        "optuna_version": optuna.__version__,

        "pandas_version": pd.__version__,

        "baseline_params": LR_BASELINE_PARAMS,

        "class_weight": "balanced"
    }


# ==================== MAIN PIPELINE ====================

def main():

    print("=" * 80)
    print("BALANCED LOGISTIC REGRESSION - OPTUNA TUNING")
    print("=" * 80)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ==================== DATA PREPARATION ====================

    df = MakeClassificationCSV(
        include_additional=True
    )

    if len(LR_FEATURES) != 14:

        raise ValueError(
            "Expected exactly 14 LR features."
        )

    if df.shape[1] != 26:

        raise ValueError(
            "Expected 25 features and one target column."
        )

    missing_features = [
        feature
        for feature in LR_FEATURES
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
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

    print("\nSelected LR features:")

    for feature in LR_FEATURES:

        print("-", feature)

    print(
        "\nNumber of selected features:",
        len(LR_FEATURES)
    )

    # Validate the model before tuning
    build_tuned_lr(
        selected_features=LR_FEATURES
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

    # ==================== VERIFY STUDY CONFIGURATION ====================

    configuration = get_study_configuration(
        df,
        group_features
    )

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
            "Dataset or model configuration has changed. "
            "Create a new study and output directory."
        )

    # ==================== BASELINE TRIAL ====================

    if len(study.trials) == 0:

        study.enqueue_trial({
            "solver_penalty": "lbfgs_l2",
            "C": 1.0
        })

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

    print("Selected features:", len(LR_FEATURES))

    print("Class balancing: Enabled")

    print("Optimization metric:", OPTIMIZATION_METRIC)

    print(
        "Planned remaining CV trainings:",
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

    study.trials_dataframe().to_csv(
        OUTPUT_DIR / "lr_complete_trials.csv",
        index=False
    )

    comparison = extract_results(study)

    if comparison.empty:

        print("No completed trials available.")

        return study

    ranking_column = METRIC_COLUMNS[
        OPTIMIZATION_METRIC
    ]

    comparison = comparison.sort_values(
        by=ranking_column,
        ascending=False
    ).reset_index(drop=True)

    # ==================== SAVE TRIAL RESULTS ====================

    comparison.to_csv(
        OUTPUT_DIR / "lr_optuna_comparison.csv",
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

    best_params = study.best_trial.user_attrs[
        "model_params"
    ]

    print("\n" + "=" * 70)
    print("BEST LOGISTIC REGRESSION PARAMETERS")
    print("=" * 70)

    for name, value in best_params.items():

        print(f"{name}: {value}")

    print("class_weight: balanced")

    print("max_iter: 2000")

    print("random_state: 42")

    # ==================== BEST METRICS ====================

    print("\n" + "=" * 70)
    print("BEST LR CROSS-VALIDATION RESULTS")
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

        "max_iter": 2000,

        "random_state": RANDOM_STATE
    }

    with open(
        OUTPUT_DIR / "best_lr_parameters.json",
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
        OUTPUT_DIR / "lr_selected_features.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            LR_FEATURES,
            file,
            indent=4
        )

    # ==================== BEST INDIVIDUAL METRICS ====================

    for metric in METRIC_COLUMNS.values():

        print("\n" + "=" * 70)

        print(f"BEST CONFIGURATION BY {metric}")

        print("=" * 70)

        print(
            comparison.nlargest(1, metric)
            .round(4)
            .to_string(index=False)
        )

    # ==================== BASELINE VS TUNED ====================

    try:

        compare_baseline_and_tuned(
            study,
            X_train,
            y_train,
            splits
        )

    except ConvergenceWarning:

        print(
            "Baseline did not converge. "
            "Baseline comparison could not be completed."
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

    if len(comparison) < TOTAL_TRIALS:

        print(
            "Run the pipeline again to reach "
            "the requested number of completed trials."
        )

    return study


if __name__ == "__main__":
    main()
    