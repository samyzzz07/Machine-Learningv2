import argparse
import hashlib
import inspect
import json
import warnings
import time

from sklearn.exceptions import ConvergenceWarning

from ..models import SVM_FEATURES

from ..svm_tuned import (
    SVM_BASELINE_PARAMS,
    SVM_TUNED_PARAMS,
    SVM_FIXED_PARAMS,
    build_tuned_svm
)

from ..overfitting_analysis import SCORING
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import optuna
import sklearn

from optuna.samplers import NSGAIISampler
from optuna.trial import TrialState

from .. import feature_transformer

from ..preprocessing import MakeClassificationCSV
from ..data_split import split_data

from ..models import (
    HGB_FEATURES,
    RF_FEATURES,
    build_selected_preprocessor
)

from ..hgb_tuned import (
    HGB_BASELINE_PARAMS,
    HGB_TUNED_PARAMS,
    build_tuned_hgb
)

from ..rf_tuned import (
    RF_BASELINE_PARAMS,
    RF_TUNED_PARAMS,
    build_tuned_rf
)

from ..overfitting_analysis import (
    prepare_data,
    validate_features,
    evaluate_model,
    N_SPLITS,
    RANDOM_STATE
)


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

TOTAL_TRIALS = 200

POPULATION_SIZE = 20

MAX_GAP = 0.015

STUDY_VERSION = "v5"


# Hide unnecessary Optuna informational messages

optuna.logging.set_verbosity(
    optuna.logging.WARNING
)


# ==================== HGB SEARCH SPACE ====================

def suggest_hgb_parameters(trial):

    return {

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.2,
            log=True
        ),

        "max_iter": trial.suggest_int(
            "max_iter",
            50,
            500,
            step=50
        ),

        "max_leaf_nodes": trial.suggest_categorical(
            "max_leaf_nodes",
            [7, 15, 31, 47, 63, 79, 95, 111, 127]
        ),

        "max_depth": trial.suggest_categorical(
            "max_depth",
            [None, 3, 4, 6, 8, 12]
        ),

        "min_samples_leaf": trial.suggest_categorical(
            "min_samples_leaf",
            [5, 10, 20, 30, 40, 60, 80, 100, 150]
        ),

        "l2_regularization": trial.suggest_categorical(
            "l2_regularization",
            [
                0.0,
                0.001,
                0.01,
                0.1,
                1.0,
                5.0,
                10.0,
                20.0,
                50.0,
                100.0
            ]
        ),

        "max_bins": trial.suggest_categorical(
            "max_bins",
            [64, 128, 255]
        )
    }


# ==================== RF SEARCH SPACE ====================

def suggest_rf_parameters(trial):

    params = {

        "n_estimators": trial.suggest_int(
            "n_estimators",
            100,
            500,
            step=50
        ),

        "max_depth": trial.suggest_categorical(
            "max_depth",
            [None, 6, 8, 10, 12, 15, 20, 30, 40]
        ),

        "min_samples_split": trial.suggest_int(
            "min_samples_split",
            2,
            40,
            step=2
        ),

        "min_samples_leaf": trial.suggest_categorical(
            "min_samples_leaf",
            [1, 2, 3, 5, 8, 12, 16, 24, 32, 48]
        ),

        "max_features": trial.suggest_categorical(
            "max_features",
            ["sqrt", "log2", 0.1, 0.25, 0.5]
        ),

        "criterion": trial.suggest_categorical(
            "criterion",
            ["gini", "entropy"]
        ),

        "bootstrap": trial.suggest_categorical(
            "bootstrap",
            [True, False]
        )
    }

    if params["bootstrap"]:

        params["max_samples"] = trial.suggest_categorical(
            "max_samples",
            [None, 0.5, 0.6, 0.7, 0.85]
        )

    else:

        params["max_samples"] = None

    return params


# ==================== MODEL CONFIGURATIONS ====================

CONFIGS = {

    "hgb": {

        "name": "HistGradientBoosting",

        "features": HGB_FEATURES,

        "baseline": HGB_BASELINE_PARAMS,

        "reference": HGB_TUNED_PARAMS,

        "builder": build_tuned_hgb,

        "suggest": suggest_hgb_parameters
    },

    "rf": {

        "name": "Random Forest",

        "features": RF_FEATURES,

        "baseline": RF_BASELINE_PARAMS,

        "reference": RF_TUNED_PARAMS,

        "builder": build_tuned_rf,

        "suggest": suggest_rf_parameters
    }
}


# ==================== COMPLETED TRIALS ====================

def get_completed_trials(study):

    return study.get_trials(
        deepcopy=False,
        states=(TrialState.COMPLETE,)
    )


# ==================== MODEL VALIDATION ====================

def build_checked_model(config, params):

    model = config["builder"](
        selected_features=config["features"],
        params=params.copy()
    )

    validate_features(
        model,
        config["features"]
    )

    return model


# ==================== OPTUNA OBJECTIVE ====================

def create_objective(
    config,
    X_train,
    y_train,
    splits
):

    def objective(trial):

        params = config["suggest"](trial)

        trial.set_user_attr(
            "model_params",
            params
        )

        # Detect duplicate configurations

        previous_trial = next(
            (
                old_trial
                for old_trial in get_completed_trials(trial.study)

                if old_trial.user_attrs.get("model_params")
                == params
            ),
            None
        )

        if previous_trial is not None:

            metrics = previous_trial.user_attrs[
                "metrics"
            ].copy()

            trial.set_user_attr(
                "reused_from",
                previous_trial.number
            )

        else:

            model = build_checked_model(
                config,
                params
            )

            metrics, _ = evaluate_model(
                model,
                X_train,
                y_train,
                splits
            )

            trial.set_user_attr(
                "reused_from",
                None
            )

        train_auc = metrics["train_roc_auc"]

        validation_auc = metrics["val_roc_auc"]

        # Absolute difference between training
        # and validation ROC-AUC

        gap = abs(
            train_auc - validation_auc
        )

        metrics["overfitting_gap"] = float(gap)

        trial.set_user_attr(
            "metrics",
            metrics
        )

        # Objective 1: Maximize validation ROC-AUC
        # Objective 2: Minimize generalization gap

        return validation_auc, gap

    return objective


# ==================== HARD GAP CONSTRAINT ====================

def gap_constraint(trial):

    gap = trial.user_attrs[
        "metrics"
    ]["overfitting_gap"]

    # Optuna considers a constraint satisfied
    # when its value is <= 0.
    #
    # Therefore:
    # gap <= 0.015 is accepted.
    # gap > 0.015 is rejected.

    return (
        float(gap - MAX_GAP),
    )


# ==================== TRIAL DURATION ====================

def get_trial_duration(trial):

    if trial.duration is None:

        return None

    return trial.duration.total_seconds()


# ==================== LIVE TERMINAL RESULTS ====================

def create_callback(total_trials):

    rows_printed = 0

    def callback(study, trial):

        nonlocal rows_printed

        if trial.state != TrialState.COMPLETE:

            return

        metrics = trial.user_attrs["metrics"]

        completed = len(
            get_completed_trials(study)
        )

        train_auc = metrics["train_roc_auc"]

        val_auc = metrics["val_roc_auc"]

        gap = metrics["overfitting_gap"]

        val_f1 = metrics["val_f1"]

        # Total duration of the complete Optuna trial

        trial_time = get_trial_duration(trial)

        time_text = (
            f"{trial_time:.2f}"
            if trial_time is not None
            else "N/A"
        )

        accepted = gap <= MAX_GAP

        status = (
            "ACCEPTED"
            if accepted
            else "REJECTED"
        )

        reused_from = trial.user_attrs.get(
            "reused_from"
        )

        fit_status = (
            f"Reuse #{reused_from}"
            if reused_from is not None
            else "New fit"
        )

        # Repeat the header every 20 trials

        if rows_printed % 20 == 0:

            print("\n" + "=" * 125)

            print(
                "LIVE MULTI-OBJECTIVE TUNING RESULTS"
            )

            print(
                f"Maximum accepted gap: "
                f"{MAX_GAP * 100:.2f} pp"
            )

            print("=" * 125)

            print(
                f"{'Progress':<12}"
                f"{'Trial':>7}"
                f"{'Train AUC':>13}"
                f"{'Val AUC':>13}"
                f"{'Gap (pp)':>12}"
                f"{'Val F1':>12}"
                f"{'Time (s)':>11}"
                f"{'Status':>14}"
                f"  {'Fit':<15}"
            )

            print("-" * 125)

        progress = f"{completed}/{total_trials}"

        print(
            f"{progress:<12}"
            f"{trial.number:>7}"
            f"{train_auc:>13.2%}"
            f"{val_auc:>13.2%}"
            f"{gap * 100:>12.4f}"
            f"{val_f1:>12.2%}"
            f"{time_text:>11}"
            f"{status:>14}"
            f"  {fit_status:<15}",
            flush=True
        )

        rows_printed += 1

    return callback


# ==================== STUDY FINGERPRINT ====================

def get_study_configuration(
    df,
    group_features,
    splits,
    config
):

    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            df,
            index=True
        ).values.tobytes()
    ).hexdigest()

    source_code = "\n".join(

        inspect.getsource(obj)

        for obj in [

            MakeClassificationCSV,

            feature_transformer,

            build_selected_preprocessor,

            split_data,

            prepare_data,

            validate_features,

            evaluate_model,

            config["builder"],

            config["suggest"],

            build_checked_model,

            create_objective,

            gap_constraint
        ]
    )

    code_hash = hashlib.sha256(
        source_code.encode("utf-8")
    ).hexdigest()

    fold_hash = hashlib.sha256()

    for train_indices, val_indices in splits:

        for indices in (
            train_indices,
            val_indices
        ):

            fold_hash.update(
                np.asarray(
                    [len(indices)],
                    dtype="<i8"
                ).tobytes()
            )

            fold_hash.update(
                np.asarray(
                    indices,
                    dtype="<i8"
                ).tobytes()
            )

    return {

        "study_version": STUDY_VERSION,

        "data_hash": data_hash,

        "code_hash": code_hash,

        "fold_hash": fold_hash.hexdigest(),

        "columns": df.columns.tolist(),

        "dtypes": df.dtypes.astype(str).tolist(),

        "features": list(config["features"]),

        "group_features": group_features,

        "baseline": config["baseline"],

        "reference": config["reference"],

        "max_gap": MAX_GAP,

        "gap_definition": "absolute_difference",

        "folds": N_SPLITS,

        "random_state": RANDOM_STATE,

        "population_size": POPULATION_SIZE,

        "class_weight": "balanced",

        "sklearn_version": sklearn.__version__,

        "optuna_version": optuna.__version__,

        "pandas_version": pd.__version__,

        "numpy_version": np.__version__
    }


# ==================== REFERENCE TRIALS ====================

def find_reference(trials, params):

    return next(
        (
            trial
            for trial in trials

            if trial.user_attrs.get("model_params")
            == params
        ),
        None
    )


# ==================== PARETO FRONT ====================

def get_pareto_front(trials):

    feasible_trials = [

        trial
        for trial in trials

        if trial.values[1] <= MAX_GAP
    ]

    pareto_trials = []

    for candidate in feasible_trials:

        candidate_auc = candidate.values[0]

        candidate_gap = candidate.values[1]

        dominated = any(

            other.values[0] >= candidate_auc

            and other.values[1] <= candidate_gap

            and (

                other.values[0] > candidate_auc

                or other.values[1] < candidate_gap
            )

            for other in feasible_trials
        )

        if not dominated:

            pareto_trials.append(candidate)

    return pareto_trials


# ==================== RESULT ROW ====================

def create_result_row(label, trial):

    return {

        "Model": label,

        "Trial": trial.number,

        **trial.user_attrs["metrics"],

        **trial.user_attrs["model_params"],

        "Trial Duration (s)": get_trial_duration(trial),

        "Accepted": (
            trial.values[1] <= MAX_GAP
        ),

        "Reused from": trial.user_attrs.get(
            "reused_from"
        )
    }


# ==================== DISPLAY RESULTS ====================

def print_results_table(df):

    print(
        f"{'Configuration':<32}"
        f"{'Trial':>7}"
        f"{'Train AUC':>13}"
        f"{'Val AUC':>13}"
        f"{'Gap (pp)':>12}"
        f"{'Accuracy':>12}"
        f"{'Val F1':>11}"
        f"{'Time (s)':>11}"
        f"{'Accepted':>11}"
    )

    print("-" * 122)

    for _, row in df.iterrows():

        status = (
            "YES"
            if row["Accepted"]
            else "NO"
        )

        duration = row["Trial Duration (s)"]

        time_text = (
            f"{duration:.2f}"
            if pd.notna(duration)
            else "N/A"
        )

        print(
            f"{row['Model']:<32}"
            f"{int(row['Trial']):>7}"
            f"{row['train_roc_auc']:>13.2%}"
            f"{row['val_roc_auc']:>13.2%}"
            f"{row['overfitting_gap'] * 100:>12.4f}"
            f"{row['val_accuracy']:>12.2%}"
            f"{row['val_f1']:>11.2%}"
            f"{time_text:>11}"
            f"{status:>11}"
        )

    print("-" * 122)


# ==================== PARETO VISUALIZATION ====================

def plot_pareto(
    results,
    pareto,
    selected,
    output_dir,
    model_name
):

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    rejected = results[
        ~results["Accepted"]
    ]

    accepted = results[
        results["Accepted"]
    ]

    ax.scatter(
        rejected["overfitting_gap"] * 100,
        rejected["val_roc_auc"] * 100,
        alpha=0.4,
        label="Rejected trials"
    )

    ax.scatter(
        accepted["overfitting_gap"] * 100,
        accepted["val_roc_auc"] * 100,
        alpha=0.8,
        label="Accepted trials"
    )

    if not pareto.empty:

        pareto = (

            pareto.sort_values(
                "overfitting_gap"
            )

            .drop_duplicates(
                subset=[
                    "overfitting_gap",
                    "val_roc_auc"
                ]
            )
        )

        ax.plot(
            pareto["overfitting_gap"] * 100,
            pareto["val_roc_auc"] * 100,
            "o-",
            label="Pareto front"
        )

    if selected is not None:

        ax.scatter(
            selected.values[1] * 100,
            selected.values[0] * 100,
            marker="*",
            s=250,
            label="Selected model",
            zorder=5
        )

    ax.axvline(
        MAX_GAP * 100,
        linestyle="--",
        label="Maximum accepted gap"
    )

    ax.set_xlabel(
        "Generalization Gap (percentage points)"
    )

    ax.set_ylabel(
        "Validation ROC-AUC (%)"
    )

    ax.set_title(
        f"{model_name} - Multi-Objective Optimization"
    )

    ax.grid(alpha=0.3)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "pareto_front.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================== MODEL COMPARISON VISUALIZATION ====================

def plot_comparison(
    comparison,
    output_dir,
    model_name
):

    x = np.arange(len(comparison))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    train_bars = ax.bar(
        x - width / 2,
        comparison["train_roc_auc"] * 100,
        width=width,
        label="Training ROC-AUC"
    )

    val_bars = ax.bar(
        x + width / 2,
        comparison["val_roc_auc"] * 100,
        width=width,
        label="Validation ROC-AUC"
    )

    ax.bar_label(
        train_bars,
        fmt="%.2f",
        padding=3
    )

    ax.bar_label(
        val_bars,
        fmt="%.2f",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        comparison["Model"],
        rotation=20,
        ha="right"
    )

    ax.set_ylabel("ROC-AUC (%)")

    ax.set_title(
        f"{model_name} - Training vs Validation"
    )

    ax.set_ylim(0, 108)

    ax.grid(
        axis="y",
        alpha=0.3
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "train_vs_validation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================== SAVE JSON ====================

def save_json(path, data):

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


# ==================== SAVE AND SELECT RESULTS ====================

def save_results(
    study,
    config,
    output_dir,
    total_trials
):

    trials = get_completed_trials(study)

    study.trials_dataframe().to_csv(
        output_dir / "all_trials.csv",
        index=False
    )

    # Remove outdated selection files

    for filename in [

        "selected_candidate.json",

        "selected_parameters.json",

        "selection_status.json"
    ]:

        (output_dir / filename).unlink(
            missing_ok=True
        )

    if not trials:

        print("No completed trials available.")

        return

    # ==================== ACCEPTED TRIALS ====================

    accepted_trials = [

        trial
        for trial in trials

        if trial.values[1] <= MAX_GAP
    ]

    # ==================== PARETO FRONT ====================

    pareto_trials = get_pareto_front(trials)

    pareto_ids = {
        trial.number
        for trial in pareto_trials
    }

    # ==================== AUTOMATIC MODEL SELECTION ====================

    # Select highest validation AUC among
    # configurations satisfying the gap constraint.
    #
    # If AUC values are equal, prefer the smaller gap.

    selected = max(

        accepted_trials,

        key=lambda trial: (

            trial.values[0],

            -trial.values[1],

            -trial.number
        ),

        default=None
    )

    # Configuration with the smallest accepted gap

    smallest_gap = min(

        accepted_trials,

        key=lambda trial: (

            trial.values[1],

            -trial.values[0]
        ),

        default=None
    )

    # Highest validation AUC regardless of gap

    highest_auc = max(

        trials,

        key=lambda trial: (

            trial.values[0],

            -trial.values[1]
        )
    )

    # ==================== REFERENCE MODELS ====================

    baseline = find_reference(
        trials,
        config["baseline"]
    )

    reference = find_reference(
        trials,
        config["reference"]
    )

    # ==================== ALL RESULTS ====================

    rows = []

    for trial in trials:

        row = create_result_row(
            "Search",
            trial
        )

        row["Pareto"] = (
            trial.number in pareto_ids
        )

        rows.append(row)

    results = pd.DataFrame(rows)

    results = results.sort_values(
        ["val_roc_auc", "overfitting_gap"],
        ascending=[False, True]
    )

    results.to_csv(
        output_dir / "completed_trials.csv",
        index=False
    )

    accepted_df = results[
        results["Accepted"]
    ].copy()

    accepted_df.to_csv(
        output_dir / "accepted_trials.csv",
        index=False
    )

    pareto_df = results[
        results["Pareto"]
    ].copy()

    pareto_df.to_csv(
        output_dir / "pareto_front.csv",
        index=False
    )

    # ==================== FINAL COMPARISON ====================

    comparisons = [

        ("Original baseline", baseline),

        ("Previous tuned", reference),

        ("Highest AUC overall", highest_auc),

        ("Smallest accepted gap", smallest_gap),

        ("Selected candidate", selected)
    ]

    comparison = pd.DataFrame([

        create_result_row(label, trial)

        for label, trial in comparisons

        if trial is not None
    ])

    comparison.to_csv(
        output_dir / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 125)

    print("FINAL MODEL COMPARISON")

    print("=" * 125)

    print_results_table(comparison)

    # ==================== TOP ACCEPTED CONFIGURATIONS ====================

    print("\n" + "=" * 125)

    print("TOP 15 ACCEPTED CONFIGURATIONS")

    print("=" * 125)

    if accepted_df.empty:

        print(
            "No configuration satisfies "
            "the maximum gap constraint."
        )

    else:

        top_accepted = (

            accepted_df.drop_duplicates(
                subset=list(
                    config["baseline"].keys()
                )
            )

            .sort_values(
                ["val_roc_auc", "overfitting_gap"],
                ascending=[False, True]
            )

            .head(15)
        )

        print_results_table(top_accepted)

    # ==================== PARETO FRONT RESULTS ====================

    print("\n" + "=" * 125)

    print("PARETO FRONT CONFIGURATIONS")

    print("=" * 125)

    if pareto_df.empty:

        print("No feasible Pareto configurations.")

    else:

        print_results_table(

            pareto_df.drop_duplicates(
                subset=list(
                    config["baseline"].keys()
                )
            ).sort_values(
                "overfitting_gap"
            )
        )

    # ==================== TIMING STATISTICS ====================

    unique_configurations = sum(

        trial.user_attrs.get("reused_from") is None

        for trial in trials
    )

    reused_configurations = (
        len(trials) - unique_configurations
    )

    durations = [

        get_trial_duration(trial)

        for trial in trials

        if trial.duration is not None
    ]

    new_fit_durations = [

        get_trial_duration(trial)

        for trial in trials

        if (
            trial.duration is not None

            and trial.user_attrs.get("reused_from") is None
        )
    ]

    total_trial_time = float(
        sum(durations)
    )

    average_trial_time = (
        float(np.mean(durations))
        if durations
        else None
    )

    average_new_fit_time = (
        float(np.mean(new_fit_durations))
        if new_fit_durations
        else None
    )

    fastest_trial = (
        min(durations)
        if durations
        else None
    )

    slowest_trial = (
        max(durations)
        if durations
        else None
    )

    timing_summary = {

        "total_completed_trial_seconds": total_trial_time,

        "average_trial_seconds": average_trial_time,

        "average_new_fit_trial_seconds": average_new_fit_time,

        "fastest_trial_seconds": fastest_trial,

        "slowest_trial_seconds": slowest_trial
    }

    save_json(
        output_dir / "timing_summary.json",
        timing_summary
    )

    # ==================== OPTIMIZATION SUMMARY ====================

    summary = {

        "model": config["name"],

        "status": (
            "success"
            if selected is not None
            else "no_accepted_candidate"
        ),

        "provisional": len(trials) < total_trials,

        "completed_trials": len(trials),

        "unique_configurations": unique_configurations,

        "reused_configurations": reused_configurations,

        "maximum_gap": MAX_GAP,

        "accepted_trials": len(accepted_trials),

        "pareto_trials": len(pareto_trials),

        "highest_validation_auc": highest_auc.values[0],

        "timing": timing_summary,

        "selected_trial": (
            selected.number
            if selected is not None
            else None
        )
    }

    print("\n" + "=" * 80)

    print("OPTIMIZATION SUMMARY")

    print("=" * 80)

    print(
        f"{'Completed trials:':<40}"
        f"{len(trials)}"
    )

    print(
        f"{'Unique configurations:':<40}"
        f"{unique_configurations}"
    )

    print(
        f"{'Reused configurations:':<40}"
        f"{reused_configurations}"
    )

    print(
        f"{'Maximum accepted gap:':<40}"
        f"{MAX_GAP * 100:.2f} pp"
    )

    print(
        f"{'Accepted trials:':<40}"
        f"{len(accepted_trials)}"
    )

    print(
        f"{'Rejected trials:':<40}"
        f"{len(trials) - len(accepted_trials)}"
    )

    print(
        f"{'Pareto front trials:':<40}"
        f"{len(pareto_trials)}"
    )

    # ==================== TIMING SUMMARY ====================

    print("\n" + "=" * 80)

    print("TIMING SUMMARY")

    print("=" * 80)

    print(
        f"{'Total completed-trial duration:':<40}"
        f"{total_trial_time:.2f} seconds"
    )

    print(
        f"{'Total duration in minutes:':<40}"
        f"{total_trial_time / 60:.2f} minutes"
    )

    print(
        f"{'Total duration in hours:':<40}"
        f"{total_trial_time / 3600:.4f} hours"
    )

    if average_trial_time is not None:

        print(
            f"{'Average trial duration:':<40}"
            f"{average_trial_time:.2f} seconds"
        )

    if average_new_fit_time is not None:

        print(
            f"{'Average new-fit trial duration:':<40}"
            f"{average_new_fit_time:.2f} seconds"
        )

    if fastest_trial is not None:

        print(
            f"{'Fastest trial:':<40}"
            f"{fastest_trial:.2f} seconds"
        )

    if slowest_trial is not None:

        print(
            f"{'Slowest trial:':<40}"
            f"{slowest_trial:.2f} seconds"
        )

    # ==================== SELECTED MODEL ====================

    if selected is not None:

        metrics = selected.user_attrs["metrics"]

        params = selected.user_attrs["model_params"]

        selected_duration = get_trial_duration(
            selected
        )

        summary["metrics"] = metrics

        summary["model_params"] = params

        summary["selected_trial_duration_seconds"] = (
            selected_duration
        )

        print("\n" + "=" * 80)

        print("SUCCESSFUL TUNING - SELECTED CONFIGURATION")

        print("=" * 80)

        print(
            f"{'Selected trial:':<35}"
            f"{selected.number}"
        )

        print(
            f"{'Training ROC-AUC:':<35}"
            f"{metrics['train_roc_auc']:.4%}"
        )

        print(
            f"{'Validation ROC-AUC:':<35}"
            f"{metrics['val_roc_auc']:.4%}"
        )

        print(
            f"{'Generalization gap:':<35}"
            f"{metrics['overfitting_gap'] * 100:.4f} pp"
        )

        print(
            f"{'Maximum allowed gap:':<35}"
            f"{MAX_GAP * 100:.2f} pp"
        )

        if selected_duration is not None:

            print(
                f"{'Trial duration:':<35}"
                f"{selected_duration:.2f} seconds"
            )

        print(
            f"{'Average training time per fold:':<35}"
            f"{metrics['training_time']:.4f} seconds"
        )

        print("\nVALIDATION METRICS")

        print("-" * 60)

        for metric in [

            "accuracy",

            "precision",

            "recall",

            "f1",

            "roc_auc",

            "pr_auc"
        ]:

            print(
                f"{metric.upper():<25}"
                f"{metrics[f'val_{metric}']:.4%}"
            )

        print("\nSELECTED HYPERPARAMETERS")

        print("-" * 60)

        for name, value in params.items():

            print(
                f"{name:<30}{value}"
            )

        print(
            f"{'class_weight':<30}balanced"
        )

        print(
            f"{'random_state':<30}{RANDOM_STATE}"
        )

        save_json(
            output_dir / "selected_parameters.json",
            params
        )

        save_json(
            output_dir / "selected_candidate.json",
            summary
        )

    else:

        print("\n" + "=" * 80)

        print("NO ACCEPTED CONFIGURATION")

        print("=" * 80)

        print(
            "No trial achieved a generalization gap "
            "within the maximum accepted limit."
        )

        best_low_gap = min(

            trials,

            key=lambda trial: (

                trial.values[1],

                -trial.values[0]
            )
        )

        print(
            f"Smallest achieved gap: "
            f"{best_low_gap.values[1] * 100:.4f} pp"
        )

        print(
            f"Corresponding validation AUC: "
            f"{best_low_gap.values[0]:.4%}"
        )

        print(
            "Previous tuned parameters remain unchanged."
        )

    save_json(
        output_dir / "selection_status.json",
        summary
    )

    # ==================== VISUALIZATIONS ====================

    plot_pareto(
        results,
        pareto_df,
        selected,
        output_dir,
        config["name"]
    )

    plot_comparison(
        comparison,
        output_dir,
        config["name"]
    )

    if len(trials) < total_trials:

        print(
            "\nResults are provisional. "
            "Resume tuning to complete the requested trials."
        )

    print("\nResults saved to:")

    print(output_dir)

    return comparison

# ==================== SVM SEARCH SPACE ====================

def suggest_svm_multiobjective_parameters(trial):

    params = {
        "kernel": "rbf",

        "C": trial.suggest_float(
            "C",
            0.001,
            10.0,
            log=True
        )
    }

    gamma_mode = trial.suggest_categorical(
        "gamma_mode",
        ["scale", "numeric"]
    )

    if gamma_mode == "scale":

        params["gamma"] = "scale"

    else:

        params["gamma"] = trial.suggest_float(
            "gamma",
            0.00001,
            1.0,
            log=True
        )

    return params


# ==================== SVM MODEL CONFIGURATION ====================

SVM_CONFIG = {
    "name": "Support Vector Machine",

    "features": SVM_FEATURES,

    "baseline": SVM_BASELINE_PARAMS.copy(),

    "reference": SVM_TUNED_PARAMS.copy(),

    "builder": build_tuned_svm,

    "suggest": suggest_svm_multiobjective_parameters
}


# ==================== SVM EVALUATION ====================

def evaluate_svm_multiobjective(
    model,
    X_train,
    y_train,
    splits
):

    fold_metrics = []

    for fold, split in enumerate(
        splits,
        start=1
    ):

        print(
            f"\nFold {fold}/{len(splits)} - "
            "Training and evaluating SVM...",
            flush=True
        )

        fold_start = time.perf_counter()

        # Reuse our original overfitting evaluator,
        # but evaluate one fold at a time for live progress.

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                ConvergenceWarning
            )

            metrics, _ = evaluate_model(
                model,
                X_train,
                y_train,
                [split]
            )

        fold_metrics.append(metrics)

        fold_duration = (
            time.perf_counter() - fold_start
        )

        print(
            f"Training ROC-AUC: "
            f"{metrics['train_roc_auc']:.4%}"
        )

        print(
            f"Validation ROC-AUC: "
            f"{metrics['val_roc_auc']:.4%}"
        )

        print(
            f"ROC-AUC gap: "
            f"{abs(metrics['gap_roc_auc']) * 100:.4f} pp"
        )

        print(
            f"Training time: "
            f"{metrics['training_time']:.2f} seconds"
        )

        print(
            f"Total fold duration: "
            f"{fold_duration:.2f} seconds",
            flush=True
        )

    # ==================== AGGREGATE ALL FOLDS ====================

    results = {}

    for metric in SCORING:

        train_scores = np.asarray([
            fold[f"train_{metric}"]
            for fold in fold_metrics
        ])

        val_scores = np.asarray([
            fold[f"val_{metric}"]
            for fold in fold_metrics
        ])

        results[f"train_{metric}"] = float(
            train_scores.mean()
        )

        results[f"val_{metric}"] = float(
            val_scores.mean()
        )

        results[f"gap_{metric}"] = float(
            (train_scores - val_scores).mean()
        )

        results[f"train_{metric}_std"] = float(
            train_scores.std()
        )

        results[f"val_{metric}_std"] = float(
            val_scores.std()
        )

    results["training_time"] = float(
        np.mean([
            fold["training_time"]
            for fold in fold_metrics
        ])
    )

    # Absolute difference between mean training
    # and mean validation ROC-AUC.

    results["overfitting_gap"] = float(
        abs(
            results["train_roc_auc"]
            - results["val_roc_auc"]
        )
    )

    if not all(
        np.isfinite(value)
        for value in results.values()
    ):

        raise ValueError(
            "Non-finite evaluation metrics detected."
        )

    return results


# ==================== SVM OBJECTIVE ====================

def create_svm_multiobjective_objective(
    config,
    X_train,
    y_train,
    splits
):

    def objective(trial):

        params = config["suggest"](trial)

        trial.set_user_attr(
            "model_params",
            params
        )

        print("\n" + "=" * 80)

        print(
            f"SVM MULTI-OBJECTIVE TRIAL {trial.number}"
        )

        print("=" * 80)

        for name, value in params.items():

            print(f"{name}: {value}")

        # ==================== DUPLICATE DETECTION ====================

        previous_trial = next(

            (
                old_trial

                for old_trial in get_completed_trials(
                    trial.study
                )

                if old_trial.user_attrs.get(
                    "model_params"
                ) == params
            ),

            None
        )

        if previous_trial is not None:

            metrics = previous_trial.user_attrs[
                "metrics"
            ].copy()

            trial.set_user_attr(
                "reused_from",
                previous_trial.number
            )

            print(
                f"Reusing trial {previous_trial.number}",
                flush=True
            )

        else:

            model = build_checked_model(
                config,
                params
            )

            try:

                metrics = evaluate_svm_multiobjective(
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

                print(
                    "\nSVM did not converge within "
                    "the iteration limit.",
                    flush=True
                )

                raise optuna.TrialPruned(
                    "SVM convergence limit reached."
                )

            trial.set_user_attr(
                "reused_from",
                None
            )

        trial.set_user_attr(
            "converged",
            True
        )

        trial.set_user_attr(
            "metrics",
            metrics
        )

        validation_auc = metrics["val_roc_auc"]

        gap = metrics["overfitting_gap"]

        # Objective 1: maximize validation ROC-AUC
        # Objective 2: minimize absolute ROC-AUC gap

        return validation_auc, gap

    return objective


# ==================== SVM CONSTRAINT ====================

def svm_gap_constraint(trial):

    metrics = trial.user_attrs.get("metrics")

    if metrics is None:

        return (1.0,)

    return gap_constraint(trial)


# ==================== SVM INITIAL TRIALS ====================

def encode_svm_trial(params):

    if params["kernel"] != "rbf":

        return None

    C = float(params["C"])

    if not 0.001 <= C <= 10.0:

        return None

    gamma = params.get("gamma", "scale")

    encoded = {
        "C": C
    }

    if gamma == "scale":

        encoded["gamma_mode"] = "scale"

    else:

        gamma = float(gamma)

        if not 0.00001 <= gamma <= 1.0:

            return None

        encoded["gamma_mode"] = "numeric"

        encoded["gamma"] = gamma

    return encoded


def enqueue_svm_initial_trials(study):

    configurations = [

        # Original selected-feature baseline
        SVM_CONFIG["baseline"],

        # Previous single-objective tuned SVM
        SVM_CONFIG["reference"],

        # More strongly regularized configurations
        {
            "kernel": "rbf",
            "C": 0.1,
            "gamma": "scale"
        },

        {
            "kernel": "rbf",
            "C": 0.5,
            "gamma": "scale"
        },

        {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": 0.001
        },

        {
            "kernel": "rbf",
            "C": 0.5,
            "gamma": 0.01
        },

        {
            "kernel": "rbf",
            "C": 0.1,
            "gamma": 0.01
        },

        {
            "kernel": "rbf",
            "C": 0.01,
            "gamma": "scale"
        }
    ]

    for params in configurations:

        encoded = encode_svm_trial(params)

        if encoded is None:

            print(
                "Skipping reference outside search space:",
                params
            )

            continue

        study.enqueue_trial(
            encoded,
            skip_if_exists=True
        )


# ==================== SVM MULTI-OBJECTIVE MAIN ====================

def run_svm_multiobjective(total_trials=100):

    execution_start = time.perf_counter()

    config = SVM_CONFIG

    output_dir = ROOT / (
        "outputs/results/"
        "svm_max_gap_0p015_13_features_v1"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 90)

    print(
        "SVM - MULTI-OBJECTIVE OPTUNA TUNING"
    )

    print("=" * 90)

    # ==================== DATA PREPARATION ====================

    (
        df,
        group_features,
        X_train,
        y_train,
        splits

    ) = prepare_data()

    if len(config["features"]) != 13:

        raise ValueError(
            "Expected exactly 13 SVM features."
        )

    if not set(
        config["features"]
    ).issubset(X_train.columns):

        raise ValueError(
            "Selected SVM features missing from dataset."
        )

    build_checked_model(
        config,
        config["baseline"]
    )

    build_checked_model(
        config,
        config["reference"]
    )

    # ==================== CREATE STUDY ====================

    sampler = NSGAIISampler(
        seed=RANDOM_STATE,
        population_size=POPULATION_SIZE,
        constraints_func=svm_gap_constraint
    )

    database_path = output_dir / "study.db"

    study = optuna.create_study(

        study_name="balanced_svm_max_gap_0p015_v1",

        storage=(
            f"sqlite:///{database_path.as_posix()}"
        ),

        directions=[
            "maximize",
            "minimize"
        ],

        sampler=sampler,

        load_if_exists=True
    )

    # ==================== STUDY FINGERPRINT ====================

    configuration = get_study_configuration(
        df,
        group_features,
        splits,
        config
    )

    configuration["svm_fixed_parameters"] = (
        SVM_FIXED_PARAMS.copy()
    )

    svm_source = "\n".join([

        inspect.getsource(
            evaluate_svm_multiobjective
        ),

        inspect.getsource(
            create_svm_multiobjective_objective
        ),

        inspect.getsource(
            svm_gap_constraint
        )
    ])

    configuration["svm_source_hash"] = (
        hashlib.sha256(
            svm_source.encode("utf-8")
        ).hexdigest()
    )

    saved_configuration = study.user_attrs.get(
        "configuration"
    )

    if saved_configuration is None:

        if study.trials:

            raise ValueError(
                "Existing study has no configuration fingerprint."
            )

        study.set_user_attr(
            "configuration",
            configuration
        )

    elif saved_configuration != configuration:

        raise ValueError(
            "SVM study configuration has changed. "
            "Use a new study version or output directory."
        )

    # ==================== INITIAL TRIALS ====================

    if len(study.trials) == 0:

        enqueue_svm_initial_trials(study)

    # ==================== RESUME STUDY ====================

    completed_trials = len(
        get_completed_trials(study)
    )

    remaining_trials = max(
        total_trials - completed_trials,
        0
    )

    print("\n" + "=" * 90)

    print("OPTIMIZATION CONFIGURATION")

    print("=" * 90)

    settings = {

        "Model": "Balanced SVM",

        "Kernel": "RBF",

        "Selected features": len(SVM_FEATURES),

        "Algorithm": "NSGA-II",

        "Population size": POPULATION_SIZE,

        "Target completed trials": total_trials,

        "Completed trials": completed_trials,

        "Remaining trial attempts this run": remaining_trials,

        "Cross-validation folds": len(splits),

        "Objective 1": "Maximize validation ROC-AUC",

        "Objective 2": "Minimize absolute ROC-AUC gap",

        "Maximum accepted gap": "1.5 pp"
    }

    for name, value in settings.items():

        print(f"{name:<38}: {value}")

    objective = create_svm_multiobjective_objective(
        config,
        X_train,
        y_train,
        splits
    )

    # ==================== LIVE CALLBACK ====================

    original_callback = create_callback(
        total_trials
    )

    def svm_callback(study, trial):

        if trial.state == TrialState.COMPLETE:

            original_callback(study, trial)

        else:

            print(
                f"Trial {trial.number}: "
                f"{trial.state.name}",
                flush=True
            )

        completed = len(
            get_completed_trials(study)
        )

        pruned = len(
            study.get_trials(
                states=(TrialState.PRUNED,)
            )
        )

        print(
            f"Completed: {completed}/{total_trials} | "
            f"Pruned: {pruned}",
            flush=True
        )

        # Save progress after every trial.

        study.trials_dataframe().to_csv(
            output_dir / "all_trials.csv",
            index=False
        )

    # ==================== START OPTIMIZATION ====================

    try:

        if remaining_trials > 0:

            study.optimize(

                objective,

                n_trials=remaining_trials,

                n_jobs=1,

                callbacks=[svm_callback],

                gc_after_trial=True
            )

        else:

            print(
                "\nRequested trials already completed."
            )

    except KeyboardInterrupt:

        print(
            "\nTuning interrupted. "
            "Completed trials are saved."
        )

    finally:

        save_results(
            study,
            config,
            output_dir,
            total_trials
        )

    # ==================== EXECUTION SUMMARY ====================

    execution_time = (
        time.perf_counter() - execution_start
    )

    print("\n" + "=" * 90)

    print("SVM EXECUTION SUMMARY")

    print("=" * 90)

    for state in [
        TrialState.COMPLETE,
        TrialState.PRUNED,
        TrialState.FAIL
    ]:

        count = len(
            study.get_trials(
                states=(state,)
            )
        )

        print(f"{state.name:<25}: {count}")

    print(
        f"Current session duration: "
        f"{execution_time / 60:.2f} minutes"
    )

    print(
        f"Current session duration: "
        f"{execution_time / 3600:.2f} hours"
    )

    print("\nResults saved to:")

    print(output_dir)

    return study

# ==================== MAIN PIPELINE ====================

def main(
    model_name,
    total_trials=TOTAL_TRIALS
):

    if model_name == "svm":

        return run_svm_multiobjective(
            total_trials=total_trials
        )

    config = CONFIGS[model_name]

    output_dir = ROOT / (

        f"outputs/results/"

        f"{model_name}_max_gap_0p015_"

        f"16_features_{STUDY_VERSION}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 80)

    print(
        f"{config['name'].upper()} - "
        "MULTI-OBJECTIVE OPTUNA TUNING"
    )

    print("=" * 80)

    # ==================== DATA PREPARATION ====================

    (
        df,
        group_features,
        X_train,
        y_train,
        splits

    ) = prepare_data()

    if len(config["features"]) != 16:

        raise ValueError(
            "Expected exactly 16 selected features."
        )

    if not set(
        config["features"]
    ).issubset(X_train.columns):

        raise ValueError(
            "Selected features missing from dataset."
        )

    # Validate baseline and previous tuned models

    build_checked_model(
        config,
        config["baseline"]
    )

    build_checked_model(
        config,
        config["reference"]
    )

    # ==================== OPTUNA SAMPLER ====================

    sampler = NSGAIISampler(

        seed=RANDOM_STATE,

        population_size=POPULATION_SIZE,

        constraints_func=gap_constraint
    )

    # ==================== CREATE OR RESUME STUDY ====================

    database_path = output_dir / "study.db"

    study = optuna.create_study(

        study_name=(
            f"balanced_{model_name}_"
            f"max_gap_0p015_{STUDY_VERSION}"
        ),

        storage=(
            f"sqlite:///{database_path.as_posix()}"
        ),

        directions=[
            "maximize",
            "minimize"
        ],

        sampler=sampler,

        load_if_exists=True
    )

    # ==================== VERIFY CONFIGURATION ====================

    configuration = get_study_configuration(

        df,

        group_features,

        splits,

        config
    )

    saved_configuration = study.user_attrs.get(
        "configuration"
    )

    if saved_configuration is None:

        if study.trials:

            raise ValueError(
                "Existing study has no configuration fingerprint."
            )

        study.set_user_attr(
            "configuration",
            configuration
        )

    elif saved_configuration != configuration:

        raise ValueError(

            "Study configuration has changed. "

            "Use a new study version or rename "
            "the previous output directory."
        )

    # ==================== REFERENCE CONFIGURATIONS ====================

    for params in [

        config["baseline"],

        config["reference"]
    ]:

        existing_trials = study.get_trials(

            deepcopy=False,

            states=(

                TrialState.COMPLETE,

                TrialState.WAITING
            )
        )

        already_exists = any(

            trial.user_attrs.get("model_params")
            == params

            or trial.system_attrs.get("fixed_params")
            == params

            for trial in existing_trials
        )

        if not already_exists:

            study.enqueue_trial(
                params.copy()
            )

    # ==================== REMAINING TRIALS ====================

    completed_trials = len(
        get_completed_trials(study)
    )

    remaining_trials = max(

        total_trials - completed_trials,

        0
    )

    print("\n" + "=" * 80)

    print("OPTIMIZATION CONFIGURATION")

    print("=" * 80)

    settings = {

        "Model": config["name"],

        "Algorithm": "NSGA-II",

        "Total trials": total_trials,

        "Completed trials": completed_trials,

        "Remaining trials": remaining_trials,

        "Selected features": len(config["features"]),

        "Cross-validation folds": N_SPLITS,

        "Class balancing": "Enabled",

        "Objective 1": "Maximize validation ROC-AUC",

        "Objective 2": "Minimize generalization gap",

        "Maximum accepted gap": "1.5 percentage points",

        "Maximum remaining CV fits": (
            remaining_trials * N_SPLITS
        )
    }

    for name, value in settings.items():

        print(
            f"{name:<35}: {value}"
        )

    # ==================== OPTUNA OBJECTIVE ====================

    objective = create_objective(

        config,

        X_train,

        y_train,

        splits
    )

    # ==================== START OPTIMIZATION ====================

    try:

        if remaining_trials > 0:

            study.optimize(

                objective,

                n_trials=remaining_trials,

                n_jobs=1,

                callbacks=[
                    create_callback(total_trials)
                ],

                gc_after_trial=True
            )

        else:

            print(
                "\nRequested trials already completed."
            )

    except KeyboardInterrupt:

        print(
            "\nTuning interrupted. "
            "Completed trials are saved."
        )

    # ==================== SAVE RESULTS ====================

    save_results(

        study,

        config,

        output_dir,

        total_trials
    )

    return study


# ==================== COMMAND LINE ARGUMENTS ====================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
    "model",
    choices=["hgb", "rf", "svm"]
    )

    parser.add_argument(

        "--trials",

        type=int,

        default=TOTAL_TRIALS
    )

    args = parser.parse_args()

    if args.trials < 2:

        parser.error(
            "At least two trials are required."
        )

    main(

        args.model,

        args.trials
    )