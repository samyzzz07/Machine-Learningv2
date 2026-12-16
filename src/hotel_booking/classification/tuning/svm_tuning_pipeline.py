import argparse
import hashlib
import inspect
import json
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sklearn
import optuna

from optuna.samplers import TPESampler
from optuna.trial import TrialState

from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from ..models import SVM_FEATURES

from ..svm_tuned import (
    SVM_BASELINE_PARAMS,
    SVM_FIXED_PARAMS,
    suggest_svm_parameters,
    build_tuned_svm
)

from ..overfitting_analysis import (
    prepare_data,
    validate_features
)


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / "outputs/results/svm_optuna_13_features"

DATABASE_PATH = OUTPUT_DIR / "svm_study.db"

STORAGE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

STUDY_NAME = "balanced_svm_13_features_v1"

TOTAL_TRIALS = 16

RANDOM_STATE = 42

OPTIMIZATION_METRIC = "roc_auc"

optuna.logging.set_verbosity(
    optuna.logging.WARNING
)


# ==================== METRICS ====================

METRIC_NAMES = [

    "accuracy",

    "precision",

    "recall",

    "f1",

    "roc_auc",

    "pr_auc",

    "training_time",

    "scoring_time"

]


# ==================== OBJECTIVE ====================

def create_objective(
    X_train,
    y_train,
    splits
):

    def objective(trial):

        trial_start = time.perf_counter()

        params = suggest_svm_parameters(
            trial
        )

        trial.set_user_attr(
            "model_params",
            params
        )

        print("\n" + "=" * 90)

        print(
            f"TRIAL {trial.number}"
        )

        print("=" * 90)

        for name, value in params.items():

            print(f"{name}: {value}")

        print(
            "Class weight: balanced",
            flush=True
        )

        fold_results = []

        # ==================== FOLD LOOP ====================

        for fold, (train_idx, val_idx) in enumerate(
            splits,
            start=1
        ):

            print(
                f"\nFold {fold}/{len(splits)} - Training...",
                flush=True
            )

            X_fold_train = X_train.iloc[train_idx]

            y_fold_train = y_train.iloc[train_idx]

            X_fold_val = X_train.iloc[val_idx]

            y_fold_val = y_train.iloc[val_idx]

            model = build_tuned_svm(
                selected_features=SVM_FEATURES,
                params=params
            )

            validate_features(
                model,
                SVM_FEATURES
            )

            # ==================== TRAINING ====================

            train_start = time.perf_counter()

            try:

                with warnings.catch_warnings():

                    warnings.simplefilter(
                        "error",
                        ConvergenceWarning
                    )

                    model.fit(
                        X_fold_train,
                        y_fold_train
                    )

            except ConvergenceWarning:

                trial.set_user_attr(
                    "converged",
                    False
                )

                print(
                    "SVM did not converge within the iteration limit.",
                    flush=True
                )

                raise optuna.TrialPruned(
                    "SVM convergence limit reached."
                )

            training_time = (
                time.perf_counter() - train_start
            )

            classifier = model.named_steps[
                "classifier"
            ]

            if classifier.fit_status_ != 0:

                trial.set_user_attr(
                    "converged",
                    False
                )

                raise optuna.TrialPruned(
                    "SVM fit status indicates non-convergence."
                )

            print(
                f"Training time: {training_time:.2f} seconds",
                flush=True
            )

            print(
                "Support vectors:",
                int(classifier.n_support_.sum())
            )

            print(
                "Evaluating validation fold...",
                flush=True
            )

            # ==================== PREDICTIONS ====================

            scoring_start = time.perf_counter()

            scores = model.decision_function(
                X_fold_val
            )

            predictions = model.predict(
                X_fold_val
            )

            scoring_time = (
                time.perf_counter() - scoring_start
            )

            # ==================== CALCULATE METRICS ====================

            metrics = {

                "accuracy": float(
                    accuracy_score(
                        y_fold_val,
                        predictions
                    )
                ),

                "precision": float(
                    precision_score(
                        y_fold_val,
                        predictions,
                        zero_division=0
                    )
                ),

                "recall": float(
                    recall_score(
                        y_fold_val,
                        predictions,
                        zero_division=0
                    )
                ),

                "f1": float(
                    f1_score(
                        y_fold_val,
                        predictions,
                        zero_division=0
                    )
                ),

                "roc_auc": float(
                    roc_auc_score(
                        y_fold_val,
                        scores
                    )
                ),

                "pr_auc": float(
                    average_precision_score(
                        y_fold_val,
                        scores
                    )
                ),

                "training_time": float(
                    training_time
                ),

                "scoring_time": float(
                    scoring_time
                )

            }

            if not all(
                np.isfinite(value)
                for value in metrics.values()
            ):

                raise ValueError(
                    "Non-finite metrics detected."
                )

            fold_results.append(
                metrics
            )

            trial.set_user_attr(
                "fold_results",
                fold_results
            )

            print(
                f"Fold ROC-AUC: {metrics['roc_auc']:.4f}"
            )

            print(
                f"Fold F1: {metrics['f1']:.4f}"
            )

            print(
                f"Scoring time: {scoring_time:.2f} seconds",
                flush=True
            )

        # ==================== AGGREGATE RESULTS ====================

        trial_metrics = {}

        for metric in METRIC_NAMES:

            values = [
                fold[metric]
                for fold in fold_results
            ]

            trial_metrics[metric] = float(
                np.mean(values)
            )

            trial_metrics[f"{metric}_std"] = float(
                np.std(values)
            )

        trial_metrics["total_trial_time"] = float(
            time.perf_counter() - trial_start
        )

        trial.set_user_attr(
            "metrics",
            trial_metrics
        )

        trial.set_user_attr(
            "converged",
            True
        )

        return trial_metrics[
            OPTIMIZATION_METRIC
        ]

    return objective


# ==================== TRIAL CALLBACK ====================

def trial_callback(study, trial):

    completed = [
        t for t in study.trials
        if t.state == TrialState.COMPLETE
    ]

    pruned = [
        t for t in study.trials
        if t.state == TrialState.PRUNED
    ]

    failed = [
        t for t in study.trials
        if t.state == TrialState.FAIL
    ]

    print("\n" + "-" * 90)

    print(
        f"TRIAL {trial.number} - {trial.state.name}"
    )

    print("-" * 90)

    print("Completed:", len(completed))
    print("Pruned:", len(pruned))
    print("Failed:", len(failed))

    if trial.state == TrialState.COMPLETE:

        metrics = trial.user_attrs["metrics"]

        params = trial.user_attrs[
            "model_params"
        ]

        print(
            "Kernel:",
            params["kernel"]
        )

        print(
            f"Validation ROC-AUC: "
            f"{metrics['roc_auc']:.4f}"
        )

        print(
            f"Validation F1: "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"Trial duration: "
            f"{metrics['total_trial_time']:.2f} seconds"
        )

    if completed:

        print(
            f"Best trial: {study.best_trial.number}"
        )

        print(
            f"Best ROC-AUC: {study.best_value:.4f}"
        )

    print("-" * 90, flush=True)

    # Save progress after every finished trial

    study.trials_dataframe().to_csv(
        OUTPUT_DIR / "svm_all_trials.csv",
        index=False
    )


# ==================== STUDY CONFIGURATION ====================

def get_study_configuration(
    df,
    group_features,
    splits
):

    dataset_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            df,
            index=True
        ).to_numpy().tobytes()
    ).hexdigest()

    fold_hash = hashlib.sha256()

    for train_idx, val_idx in splits:

        fold_hash.update(
            np.asarray(
                train_idx,
                dtype=np.int64
            ).tobytes()
        )

        fold_hash.update(
            b"|validation|"
        )

        fold_hash.update(
            np.asarray(
                val_idx,
                dtype=np.int64
            ).tobytes()
        )

        fold_hash.update(
            b"|next_fold|"
        )

    source = "\n".join([

        inspect.getsource(
            suggest_svm_parameters
        ),

        inspect.getsource(
            build_tuned_svm
        ),

        inspect.getsource(
            create_objective
        )

    ])

    source_hash = hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()

    configuration = {

        "dataset_hash": dataset_hash,

        "fold_hash": fold_hash.hexdigest(),

        "source_hash": source_hash,

        "features": list(SVM_FEATURES),

        "group_features": list(group_features),

        "fixed_parameters": SVM_FIXED_PARAMS,

        "baseline_parameters": SVM_BASELINE_PARAMS,

        "n_splits": len(splits),

        "random_state": RANDOM_STATE,

        "optimization_metric": OPTIMIZATION_METRIC,

        "sklearn_version": sklearn.__version__,

        "optuna_version": optuna.__version__

    }

    return configuration


# ==================== INITIAL KERNEL TRIALS ====================

def enqueue_initial_trials(study):

    initial_trials = [

        # Trial 0: Original RBF baseline

        {
            "kernel": "rbf",
            "C": 1.0,
            "gamma_mode": "scale"
        },

        # Trial 1: Linear kernel

        {
            "kernel": "linear",
            "C": 1.0
        },

        # Trial 2: Polynomial kernel

        {
            "kernel": "poly",
            "C": 1.0,
            "gamma_mode": "scale",
            "degree": 2,
            "poly_coef0": 0.5
        },

        # Trial 3: Sigmoid kernel

        {
            "kernel": "sigmoid",
            "C": 1.0,
            "gamma_mode": "scale",
            "sigmoid_coef0": 0.0
        }

    ]

    for params in initial_trials:

        study.enqueue_trial(
            params
        )


# ==================== EXTRACT RESULTS ====================

def extract_results(study):

    rows = []

    for trial in study.trials:

        if trial.state != TrialState.COMPLETE:

            continue

        params = trial.user_attrs[
            "model_params"
        ]

        metrics = trial.user_attrs[
            "metrics"
        ]

        row = {

            "Trial": trial.number,

            **params,

            "Accuracy": metrics["accuracy"],

            "Precision": metrics["precision"],

            "Recall": metrics["recall"],

            "F1": metrics["f1"],

            "ROC-AUC": metrics["roc_auc"],

            "ROC-AUC Std": metrics["roc_auc_std"],

            "PR-AUC": metrics["pr_auc"],

            "Training Time": metrics["training_time"],

            "Scoring Time": metrics["scoring_time"],

            "Trial Duration": metrics["total_trial_time"]

        }

        rows.append(row)

    if not rows:

        return pd.DataFrame()

    results_df = (
        pd.DataFrame(rows)
        .sort_values(
            by="ROC-AUC",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return results_df


# ==================== VISUALIZATIONS ====================

def save_visualizations(results_df):

    ordered_df = results_df.sort_values(
        "Trial"
    )

    # ==================== OPTIMIZATION HISTORY ====================

    plt.figure(figsize=(11, 6))

    for kernel, kernel_df in ordered_df.groupby(
        "kernel"
    ):

        plt.scatter(
            kernel_df["Trial"],
            kernel_df["ROC-AUC"],
            label=kernel
        )

    plt.plot(

        ordered_df["Trial"],

        ordered_df["ROC-AUC"].cummax(),

        linestyle="--",

        label="Best ROC-AUC so far"

    )

    plt.xlabel("Trial")

    plt.ylabel("Validation ROC-AUC")

    plt.title("SVM Optuna Optimization History")

    plt.legend()

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "svm_optimization_history.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==================== KERNEL COMPARISON ====================

    best_per_kernel = (
        results_df
        .sort_values(
            "ROC-AUC",
            ascending=False
        )
        .drop_duplicates(
            subset="kernel"
        )
    )

    plt.figure(figsize=(9, 6))

    bars = plt.bar(

        best_per_kernel["kernel"],

        best_per_kernel["ROC-AUC"]

    )

    plt.bar_label(
        bars,
        fmt="%.4f",
        padding=3
    )

    plt.ylim(0, 1)

    plt.xlabel("Kernel")

    plt.ylabel("Best Validation ROC-AUC")

    plt.title("SVM Kernel Performance Comparison")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "svm_kernel_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==================== SAVE FINAL RESULTS ====================

def save_results(study):

    study.trials_dataframe().to_csv(
        OUTPUT_DIR / "svm_all_trials.csv",
        index=False
    )

    results_df = extract_results(
        study
    )

    if results_df.empty:

        print(
            "\nNo successful trials are available."
        )

        return

    results_df.to_csv(
        OUTPUT_DIR / "svm_complete_trials.csv",
        index=False
    )

    # ==================== BEST PARAMETERS ====================

    best_trial = study.best_trial

    best_params = best_trial.user_attrs[
        "model_params"
    ]

    best_metrics = best_trial.user_attrs[
        "metrics"
    ]

    print("\n" + "=" * 90)

    print("BEST SVM PARAMETERS")

    print("=" * 90)

    print(
        "Best trial:",
        best_trial.number
    )

    for name, value in best_params.items():

        print(
            f"{name}: {value}"
        )

    print("\nFixed parameters:")

    for name, value in SVM_FIXED_PARAMS.items():

        print(
            f"{name}: {value}"
        )

    with open(

        OUTPUT_DIR / "best_svm_parameters.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            best_params,
            file,
            indent=4
        )

    with open(

        OUTPUT_DIR / "best_svm_metrics.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            best_metrics,
            file,
            indent=4
        )

    with open(

        OUTPUT_DIR / "svm_selected_features.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            SVM_FEATURES,
            file,
            indent=4
        )

    # ==================== BASELINE VS TUNED ====================

    comparison = []

    baseline_trial = next(

        (

            trial

            for trial in study.trials

            if (
                trial.state == TrialState.COMPLETE
                and trial.user_attrs.get("model_params")
                == SVM_BASELINE_PARAMS
            )

        ),

        None

    )

    if baseline_trial is not None:

        metrics = baseline_trial.user_attrs[
            "metrics"
        ]

        comparison.append({

            "Model": "SVM Baseline",

            "Kernel": "rbf",

            "Features": len(SVM_FEATURES),

            "Accuracy": metrics["accuracy"],

            "Precision": metrics["precision"],

            "Recall": metrics["recall"],

            "F1": metrics["f1"],

            "ROC-AUC": metrics["roc_auc"],

            "PR-AUC": metrics["pr_auc"],

            "Training Time": metrics["training_time"]

        })

    else:

        print(
            "\nThe queued baseline did not complete successfully."
        )

    comparison.append({

        "Model": "SVM Tuned",

        "Kernel": best_params["kernel"],

        "Features": len(SVM_FEATURES),

        "Accuracy": best_metrics["accuracy"],

        "Precision": best_metrics["precision"],

        "Recall": best_metrics["recall"],

        "F1": best_metrics["f1"],

        "ROC-AUC": best_metrics["roc_auc"],

        "PR-AUC": best_metrics["pr_auc"],

        "Training Time": best_metrics["training_time"]

    })

    comparison_df = pd.DataFrame(
        comparison
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "baseline_vs_tuned_svm.csv",
        index=False
    )

    print("\n" + "=" * 120)

    print("BASELINE VS TUNED SVM")

    print("=" * 120)

    print(
        comparison_df.round(4).to_string(
            index=False
        )
    )

    # ==================== BEST TRIAL PER KERNEL ====================

    best_per_kernel = (
        results_df
        .drop_duplicates(
            subset="kernel"
        )
    )

    best_per_kernel.to_csv(
        OUTPUT_DIR / "svm_best_per_kernel.csv",
        index=False
    )

    print("\n" + "=" * 100)

    print("BEST RESULT PER KERNEL")

    print("=" * 100)

    columns = [

        "Trial",

        "kernel",

        "Accuracy",

        "Precision",

        "Recall",

        "F1",

        "ROC-AUC",

        "PR-AUC",

        "Training Time",

        "Trial Duration"

    ]

    print(
        best_per_kernel[columns]
        .round(4)
        .to_string(index=False)
    )

    # ==================== TOP TRIALS ====================

    print("\n" + "=" * 100)

    print("TOP 10 SVM TRIALS")

    print("=" * 100)

    print(

        results_df[columns]

        .head(10)

        .round(4)

        .to_string(index=False)

    )

    # ==================== VISUALIZATIONS ====================

    save_visualizations(
        results_df
    )

    print("\nResults saved to:")

    print(OUTPUT_DIR)


# ==================== MAIN PIPELINE ====================

def main(total_trials=TOTAL_TRIALS):

    execution_start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 90)

    print("SVM HYPERPARAMETER TUNING - OPTUNA")

    print("=" * 90)

    print(
        "Optimization metric:",
        OPTIMIZATION_METRIC
    )

    print(
        "Target trial attempts:",
        total_trials
    )

    print(
        "Selected features:",
        len(SVM_FEATURES)
    )

    # ==================== DATA PREPARATION ====================

    (

        df,

        group_features,

        X_train,

        y_train,

        splits

    ) = prepare_data()

    # ==================== CREATE STUDY ====================

    sampler = TPESampler(

        seed=RANDOM_STATE,

        n_startup_trials=8

    )

    study = optuna.create_study(

        direction="maximize",

        sampler=sampler,

        storage=STORAGE_URL,

        study_name=STUDY_NAME,

        load_if_exists=True

    )

    configuration = get_study_configuration(
        df,
        group_features,
        splits
    )

    previous_configuration = study.user_attrs.get(
        "configuration"
    )

    if previous_configuration is None:

        study.set_user_attr(
            "configuration",
            configuration
        )

    elif previous_configuration != configuration:

        raise RuntimeError(

            "The study configuration has changed. "

            "Use a new study name or output directory."

        )

    # ==================== QUEUE INITIAL KERNELS ====================

    if len(study.trials) == 0:

        enqueue_initial_trials(
            study
        )

    # ==================== RESUME STUDY ====================

    finished_trials = [

        trial

        for trial in study.trials

        if trial.state in (

            TrialState.COMPLETE,

            TrialState.PRUNED,

            TrialState.FAIL

        )

    ]

    remaining_trials = max(

        0,

        total_trials - len(finished_trials)

    )

    print("\n" + "=" * 90)

    print("STUDY PROGRESS")

    print("=" * 90)

    print(
        "Previous trial attempts:",
        len(finished_trials)
    )

    print(
        "Remaining trial attempts:",
        remaining_trials
    )

    # ==================== OPTIMIZATION ====================

    try:

        if remaining_trials > 0:

            study.optimize(

                create_objective(
                    X_train,
                    y_train,
                    splits
                ),

                n_trials=remaining_trials,

                n_jobs=1,

                callbacks=[trial_callback],

                gc_after_trial=True

            )

    except KeyboardInterrupt:

        print(
            "\nTuning interrupted. Saving available results..."
        )

    finally:

        save_results(
            study
        )

    # ==================== EXECUTION SUMMARY ====================

    execution_time = (
        time.perf_counter() - execution_start
    )

    print("\n" + "=" * 90)

    print("EXECUTION SUMMARY")

    print("=" * 90)

    print(
        f"Current session time: "
        f"{execution_time:.2f} seconds"
    )

    print(
        f"Current session time: "
        f"{execution_time / 60:.2f} minutes"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--trials",

        type=int,

        default=TOTAL_TRIALS

    )

    args = parser.parse_args()

    if args.trials < 4:

        parser.error(
            "--trials must be at least 4."
        )

    main(
        total_trials=args.trials
    )