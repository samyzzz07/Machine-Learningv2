import argparse
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import torch

from optuna.trial import TrialState

from . import nn_tuning_pipeline as single

from ..models import NN_FEATURES

from ..nn_tuned import (
    NN_BASELINE_PARAMS,
    NN_FIXED_PARAMS,
    build_tuned_nn
)

from ..overfitting_analysis import (
    prepare_data,
    validate_features,
    evaluate_model
)


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[4]

OUTPUT_DIR = ROOT / (
    "outputs/results/nn_max_gap_0p015_12_features_v1"
)

DATABASE_PATH = OUTPUT_DIR / "nn_multiobjective_study.db"

STUDY_NAME = "balanced_nn_max_gap_0p015_v1"

DEFAULT_TRIALS = 200

POPULATION_SIZE = 20

MAX_GAP = 0.015

RANDOM_STATE = 42

DEVICE = "cuda"

ARCHITECTURES = single.ARCHITECTURES

MIN_EPOCHS = 3
MAX_EPOCHS = 30


# ==================== HELPER FUNCTIONS ====================

def get_completed_trials(study):

    return study.get_trials(
        deepcopy=False,
        states=(TrialState.COMPLETE,)
    )


def parameter_key(params):

    return json.dumps(
        params,
        sort_keys=True
    )


def gap_constraint(trial):

    metrics = trial.user_attrs.get("metrics", {})

    gap = metrics.get(
        "overfitting_gap",
        1.0
    )

    return (gap - MAX_GAP,)


def ranking_key(trial):

    metrics = trial.user_attrs["metrics"]

    return (
        -metrics["val_roc_auc"],
        metrics["overfitting_gap"],
        trial.number
    )


def is_accepted(trial):

    return (
        trial.user_attrs["metrics"]["overfitting_gap"]
        <= MAX_GAP
    )


def count_new_trials(study):

    return sum(
        trial.user_attrs.get("evaluation_source") == "new"
        for trial in get_completed_trials(study)
    )


# ==================== VERIFY PREVIOUS STUDY ====================

def load_verified_single_study(
    df,
    group_features,
    X_train,
    y_train,
    splits
):

    if not single.DATABASE_PATH.exists():

        raise FileNotFoundError(
            "Single-objective study database not found."
        )

    _, fingerprint = single.get_study_configuration(
        df,
        group_features,
        X_train,
        y_train,
        splits
    )

    study = optuna.load_study(
        study_name=single.STUDY_NAME,
        storage=(
            f"sqlite:///{single.DATABASE_PATH.as_posix()}"
        )
    )

    saved_fingerprint = study.user_attrs.get(
        "configuration_fingerprint"
    )

    if saved_fingerprint != fingerprint:

        raise RuntimeError(
            "The single-objective study configuration "
            "does not match the current data or source code. "
            "Previous evaluations cannot be safely reused."
        )

    completed = get_completed_trials(study)

    if len(completed) < 200:

        raise RuntimeError(
            "Expected at least 200 completed "
            "single-objective trials."
        )

    print(
        "\nVerified previous single-objective trials:",
        len(completed)
    )

    return study, fingerprint


# ==================== SEARCH SPACE ====================

def suggest_parameters(trial):

    architecture = trial.suggest_categorical(
        "architecture",
        list(ARCHITECTURES.keys())
    )

    return {
        "hidden_layers": ARCHITECTURES[architecture],

        "dropout": trial.suggest_float(
            "dropout",
            0.2,
            0.7
        ),

        "weight_decay": trial.suggest_float(
            "weight_decay",
            0.00001,
            0.1,
            log=True
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.0001,
            0.01,
            log=True
        ),

        "batch_size": trial.suggest_categorical(
            "batch_size",
            [128, 256, 512, 1024]
        ),

        "epochs": trial.suggest_int(
            "epochs",
            MIN_EPOCHS,
            MAX_EPOCHS
        )
    }


# ==================== EVALUATION CACHE ====================

def build_evaluation_cache(
    single_study,
    multi_study
):

    cache = {}

    for trial in get_completed_trials(single_study):

        key = parameter_key(trial.params)

        cache.setdefault(
            key,
            {
                "metrics": trial.user_attrs["metrics"],
                "model_params": trial.user_attrs["model_params"],
                "origin_study": single_study.study_name,
                "origin_trial": trial.number
            }
        )

    for trial in get_completed_trials(multi_study):

        key = parameter_key(trial.params)

        cache.setdefault(
            key,
            {
                "metrics": trial.user_attrs["metrics"],
                "model_params": trial.user_attrs["model_params"],
                "origin_study": trial.user_attrs["origin_study"],
                "origin_trial": trial.user_attrs["origin_trial"]
            }
        )

    return cache


# ==================== MULTI-OBJECTIVE FUNCTION ====================

def create_objective(
    X_train,
    y_train,
    splits,
    cache
):

    def objective(trial):

        params = suggest_parameters(trial)

        key = parameter_key(trial.params)

        start_time = time.perf_counter()

        # ==================== REUSE PREVIOUS EVALUATION ====================

        if key in cache:

            previous = cache[key]

            metrics = previous["metrics"].copy()

            saved_params = previous["model_params"].copy()

            source = "reused"

            origin_study = previous["origin_study"]

            origin_trial = previous["origin_trial"]

            evaluation_duration = 0.0

            print(
                f"\nReusing evaluation from "
                f"{origin_study}, trial {origin_trial}."
            )

        # ==================== NEW MODEL EVALUATION ====================

        else:

            model = build_tuned_nn(
                selected_features=NN_FEATURES,
                params=params,
                device=DEVICE,
                verbose=False
            )

            validate_features(
                model,
                NN_FEATURES
            )

            metrics, _ = evaluate_model(
                model,
                X_train,
                y_train,
                splits
            )

            metrics = {
                key: float(value)
                for key, value in metrics.items()
            }

            metrics["overfitting_gap"] = abs(
                metrics["train_roc_auc"]
                - metrics["val_roc_auc"]
            )

            saved_params = params.copy()

            saved_params["hidden_layers"] = list(
                params["hidden_layers"]
            )

            source = "new"

            origin_study = trial.study.study_name

            origin_trial = trial.number

            evaluation_duration = (
                time.perf_counter() - start_time
            )

        # ==================== VALIDATE METRICS ====================

        metrics["overfitting_gap"] = abs(
            metrics["train_roc_auc"]
            - metrics["val_roc_auc"]
        )

        if not all(
            np.isfinite(value)
            for value in metrics.values()
        ):

            raise ValueError(
                "Non-finite metrics detected."
            )

        # ==================== SAVE TRIAL INFORMATION ====================

        trial.set_user_attr(
            "model_params",
            saved_params
        )

        trial.set_user_attr(
            "metrics",
            metrics
        )

        trial.set_user_attr(
            "evaluation_source",
            source
        )

        trial.set_user_attr(
            "origin_study",
            origin_study
        )

        trial.set_user_attr(
            "origin_trial",
            origin_trial
        )

        trial.set_user_attr(
            "evaluation_duration_seconds",
            float(evaluation_duration)
        )

        trial.set_user_attr(
            "accepted",
            metrics["overfitting_gap"] <= MAX_GAP
        )

        cache[key] = {
            "metrics": metrics,
            "model_params": saved_params,
            "origin_study": origin_study,
            "origin_trial": origin_trial
        }

        # OBJECTIVE 1: Maximize validation ROC-AUC
        # OBJECTIVE 2: Minimize generalization gap

        return (
            metrics["val_roc_auc"],
            metrics["overfitting_gap"]
        )

    return objective


# ==================== STUDY FINGERPRINT ====================

def get_multi_configuration(single_fingerprint):

    source = "\n".join([
        inspect.getsource(suggest_parameters),
        inspect.getsource(create_objective),
        inspect.getsource(gap_constraint),
        inspect.getsource(build_evaluation_cache)
    ])

    configuration = {
        "single_objective_fingerprint": single_fingerprint,
        "study_name": STUDY_NAME,
        "selected_features": NN_FEATURES,
        "architectures": ARCHITECTURES,
        "population_size": POPULATION_SIZE,
        "maximum_gap": MAX_GAP,
        "min_epochs": MIN_EPOCHS,
        "max_epochs": MAX_EPOCHS,
        "random_state": RANDOM_STATE,
        "objectives": [
            "maximize_validation_roc_auc",
            "minimize_generalization_gap"
        ],
        "source_hash": hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()
    }

    fingerprint = hashlib.sha256(
        json.dumps(
            configuration,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()

    return configuration, fingerprint


# ==================== CREATE OR RESUME STUDY ====================

def create_study(
    single_fingerprint,
    recover_running=False
):

    configuration, fingerprint = get_multi_configuration(
        single_fingerprint
    )

    sampler = optuna.samplers.NSGAIISampler(
        population_size=POPULATION_SIZE,
        seed=RANDOM_STATE,
        constraints_func=gap_constraint
    )

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=(
            f"sqlite:///{DATABASE_PATH.as_posix()}"
        ),
        directions=["maximize", "minimize"],
        sampler=sampler,
        load_if_exists=True
    )

    saved_fingerprint = study.user_attrs.get(
        "configuration_fingerprint"
    )

    if saved_fingerprint is None:

        if study.trials:

            raise RuntimeError(
                "Existing study has no configuration fingerprint."
            )

        study.set_user_attr(
            "configuration_fingerprint",
            fingerprint
        )

        study.set_user_attr(
            "configuration",
            json.loads(json.dumps(configuration))
        )

    elif saved_fingerprint != fingerprint:

        raise RuntimeError(
            "Multi-objective study configuration has changed. "
            "Cannot safely resume."
        )

    running_trials = study.get_trials(
        deepcopy=False,
        states=(TrialState.RUNNING,)
    )

    if running_trials and not recover_running:

        raise RuntimeError(
            "Interrupted running trials found. "
            "Confirm that the previous process has stopped "
            "and use --recover-running."
        )

    for trial in running_trials:

        study.tell(
            trial.number,
            state=TrialState.FAIL
        )

        print(
            f"Recovered interrupted trial {trial.number}."
        )

    with open(
        OUTPUT_DIR / "study_configuration.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "fingerprint": fingerprint,
                "configuration": configuration
            },
            file,
            indent=4
        )

    return study


# ==================== INITIAL POPULATION ====================

def enqueue_previous_candidates(
    study,
    single_study
):

    if study.user_attrs.get("initial_population_queued"):

        return

    completed = get_completed_trials(single_study)

    compatible = [
        trial
        for trial in completed
        if MIN_EPOCHS <= trial.params["epochs"] <= MAX_EPOCHS
    ]

    accepted = sorted(
        [
            trial
            for trial in compatible
            if is_accepted(trial)
        ],
        key=ranking_key
    )

    ranked = sorted(
        compatible,
        key=ranking_key
    )

    baseline = next(
        (
            trial
            for trial in compatible
            if trial.params == single.BASELINE_TRIAL
        ),
        None
    )

    candidates = []

    if baseline is not None:

        candidates.append(baseline)

    if accepted:

        candidates.append(accepted[0])

    if ranked:

        candidates.append(ranked[0])

    candidates.extend(accepted)

    candidates.extend(ranked)

    selected = []

    seen = set()

    for trial in candidates:

        key = parameter_key(trial.params)

        if key in seen:

            continue

        selected.append(trial)

        seen.add(key)

        if len(selected) == POPULATION_SIZE:

            break

    for trial in selected:

        study.enqueue_trial(
            trial.params,
            skip_if_exists=True
        )

        print(
            f"Queued previous trial {trial.number} | "
            f"AUC: "
            f"{trial.user_attrs['metrics']['val_roc_auc']:.4%} | "
            f"Gap: "
            f"{trial.user_attrs['metrics']['overfitting_gap'] * 100:.4f} pp"
        )

    study.set_user_attr(
        "initial_population_queued",
        True
    )

    print(
        "\nInitial population size:",
        len(selected)
    )

    print(
        "These configurations will reuse previous evaluations."
    )


# ==================== PROGRESS CALLBACK ====================

def create_callback(target_trials):

    def callback(study, trial):

        if trial.state != TrialState.COMPLETE:

            return

        metrics = trial.user_attrs["metrics"]

        completed = get_completed_trials(study)

        accepted = sorted(
            [
                item
                for item in completed
                if is_accepted(item)
            ],
            key=ranking_key
        )

        print("\n" + "=" * 95)

        print("Trial:", trial.number)

        print(
            "Evaluation source:",
            trial.user_attrs["evaluation_source"]
        )

        print(
            f"New evaluations: "
            f"{count_new_trials(study)}/{target_trials}"
        )

        print(
            "Total completed study trials:",
            len(completed)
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
            f"Validation F1: "
            f"{metrics['val_f1']:.4%}"
        )

        print(
            f"Generalization gap: "
            f"{metrics['overfitting_gap'] * 100:.4f} pp"
        )

        print(
            "Constraint:",
            "ACCEPTED" if is_accepted(trial) else "REJECTED"
        )

        print(
            f"Average fit time: "
            f"{metrics['training_time']:.4f} s"
        )

        print(
            f"Evaluation duration: "
            f"{trial.user_attrs['evaluation_duration_seconds']:.2f} s"
        )

        print("Accepted configurations:", len(accepted))

        if accepted:

            best = accepted[0]

            print("\nBEST ACCEPTED CONFIGURATION")

            print("Trial:", best.number)

            print(
                f"ROC-AUC: "
                f"{best.user_attrs['metrics']['val_roc_auc']:.4%}"
            )

            print(
                f"Gap: "
                f"{best.user_attrs['metrics']['overfitting_gap'] * 100:.4f} pp"
            )

        print("=" * 95)

    return callback


# ==================== RESULTS DATAFRAME ====================

def create_results_dataframe(study):

    rows = []

    for trial in get_completed_trials(study):

        row = {
            "trial": trial.number,
            "evaluation_source": trial.user_attrs["evaluation_source"],
            "origin_study": trial.user_attrs["origin_study"],
            "origin_trial": trial.user_attrs["origin_trial"],
            "accepted": is_accepted(trial),
            "evaluation_duration_seconds": trial.user_attrs[
                "evaluation_duration_seconds"
            ]
        }

        row.update(trial.params)

        row.update(trial.user_attrs["metrics"])

        rows.append(row)

    return pd.DataFrame(rows)


# ==================== FEASIBLE PARETO FRONT ====================

def get_feasible_pareto_front(df):

    accepted = df.loc[df["accepted"]].copy()

    pareto_indices = []

    for index, row in accepted.iterrows():

        dominates = (
            (
                accepted["val_roc_auc"]
                >= row["val_roc_auc"]
            )
            &
            (
                accepted["overfitting_gap"]
                <= row["overfitting_gap"]
            )
            &
            (
                (
                    accepted["val_roc_auc"]
                    > row["val_roc_auc"]
                )
                |
                (
                    accepted["overfitting_gap"]
                    < row["overfitting_gap"]
                )
            )
        )

        if not dominates.any():

            pareto_indices.append(index)

    return accepted.loc[pareto_indices].sort_values(
        ["overfitting_gap", "val_roc_auc"],
        ascending=[True, False]
    )


# ==================== GRAPH HELPER ====================

def save_graph(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==================== VISUALIZATIONS ====================

def save_visualizations(df, pareto):

    df = df.sort_values("trial")

    new = df.loc[
        df["evaluation_source"] == "new"
    ]

    reused = df.loc[
        df["evaluation_source"] == "reused"
    ]

    # Graph 1: Optimization history

    plt.figure(figsize=(12, 6))

    plt.scatter(
        reused["trial"],
        reused["val_roc_auc"] * 100,
        label="Reused evaluation",
        alpha=0.6
    )

    plt.scatter(
        new["trial"],
        new["val_roc_auc"] * 100,
        label="New evaluation",
        alpha=0.7
    )

    feasible_history = df["val_roc_auc"].where(
        df["accepted"]
    ).cummax().ffill()

    plt.plot(
        df["trial"],
        feasible_history * 100,
        linewidth=2,
        label="Best accepted ROC-AUC"
    )

    plt.xlabel("Trial")
    plt.ylabel("Validation ROC-AUC (%)")
    plt.title("NN Multi-Objective Optimization History")
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph("optimization_history.png")

    # Graph 2: Training vs validation ROC-AUC

    plt.figure(figsize=(12, 6))

    plt.plot(
        df["trial"],
        df["train_roc_auc"] * 100,
        label="Training ROC-AUC"
    )

    plt.plot(
        df["trial"],
        df["val_roc_auc"] * 100,
        label="Validation ROC-AUC"
    )

    plt.xlabel("Trial")
    plt.ylabel("ROC-AUC (%)")
    plt.title("Training vs Validation ROC-AUC")
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph("training_vs_validation_auc.png")

    # Graph 3: Generalization gap

    plt.figure(figsize=(12, 6))

    plt.scatter(
        df["trial"],
        df["overfitting_gap"] * 100,
        alpha=0.7
    )

    plt.axhline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum accepted gap"
    )

    plt.xlabel("Trial")
    plt.ylabel("Generalization Gap (pp)")
    plt.title("NN Generalization Gap by Trial")
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph("generalization_gap.png")

    # Graph 4: Pareto front

    plt.figure(figsize=(11, 7))

    accepted = df.loc[df["accepted"]]

    rejected = df.loc[~df["accepted"]]

    plt.scatter(
        rejected["overfitting_gap"] * 100,
        rejected["val_roc_auc"] * 100,
        label="Rejected",
        alpha=0.5
    )

    plt.scatter(
        accepted["overfitting_gap"] * 100,
        accepted["val_roc_auc"] * 100,
        label="Accepted",
        alpha=0.7
    )

    if not pareto.empty:

        plt.plot(
            pareto["overfitting_gap"] * 100,
            pareto["val_roc_auc"] * 100,
            marker="o",
            linewidth=2,
            label="Feasible Pareto front"
        )

    plt.axvline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Gap constraint: 1.5 pp"
    )

    plt.xlabel("Generalization Gap (pp)")
    plt.ylabel("Validation ROC-AUC (%)")
    plt.title("NN Multi-Objective Pareto Front")
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph("pareto_front.png")

    # Graph 5: Training time for new evaluations

    if not new.empty:

        plt.figure(figsize=(12, 6))

        plt.scatter(
            new["trial"],
            new["training_time"],
            alpha=0.7
        )

        plt.xlabel("Trial")
        plt.ylabel("Average Fit Time (s)")
        plt.title("Training Time - New Evaluations")
        plt.grid(alpha=0.3)

        save_graph("training_time.png")


# ==================== SAVE FINAL RESULTS ====================

def save_results(
    study,
    single_fingerprint,
    target_trials
):

    study.trials_dataframe().to_csv(
        OUTPUT_DIR / "all_optuna_trials.csv",
        index=False
    )

    completed = get_completed_trials(study)

    if not completed:

        print("No completed trials to export.")

        return

    df = create_results_dataframe(study)

    df.to_csv(
        OUTPUT_DIR / "completed_trials.csv",
        index=False
    )

    unique_df = df.drop_duplicates(
        subset=[
            "architecture",
            "dropout",
            "weight_decay",
            "learning_rate",
            "batch_size",
            "epochs"
        ]
    ).copy()

    ranked = unique_df.sort_values(
        ["val_roc_auc", "overfitting_gap", "trial"],
        ascending=[False, True, True]
    )

    ranked.to_csv(
        OUTPUT_DIR / "ranked_trials.csv",
        index=False
    )

    accepted_df = ranked.loc[
        ranked["accepted"]
    ]

    accepted_df.to_csv(
        OUTPUT_DIR / "accepted_trials.csv",
        index=False
    )

    pareto = get_feasible_pareto_front(unique_df)

    pareto.to_csv(
        OUTPUT_DIR / "pareto_front.csv",
        index=False
    )

    new_count = count_new_trials(study)

    accepted = sorted(
        [
            trial
            for trial in completed
            if is_accepted(trial)
        ],
        key=ranking_key
    )

    selection_path = (
        OUTPUT_DIR / "selected_candidate.json"
    )

    if accepted:

        best = accepted[0]

        metrics = best.user_attrs["metrics"]

        selection = {
            "trial_number": best.number,
            "selected_features": NN_FEATURES,
            "feature_count": len(NN_FEATURES),
            "parameters": best.user_attrs["model_params"],
            "fixed_parameters": NN_FIXED_PARAMS,
            "metrics": metrics,
            "evaluation_source": best.user_attrs["evaluation_source"],
            "origin_study": best.user_attrs["origin_study"],
            "origin_trial": best.user_attrs["origin_trial"],
            "single_objective_fingerprint": single_fingerprint,
            "study_fingerprint": study.user_attrs[
                "configuration_fingerprint"
            ],
            "target_met": new_count >= target_trials
        }

        with open(
            selection_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                selection,
                file,
                indent=4
            )

        print("\n" + "=" * 100)

        print("BEST ACCEPTED MULTI-OBJECTIVE CONFIGURATION")

        print("=" * 100)

        print("Trial:", best.number)

        print(
            "Original evaluation:",
            best.user_attrs["origin_study"],
            best.user_attrs["origin_trial"]
        )

        print("\nHYPERPARAMETERS")

        for key, value in selection["parameters"].items():

            print(f"{key}: {value}")

        print("\nMETRICS")

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc"
        ]:

            print(
                f"Training {metric}: "
                f"{metrics[f'train_{metric}']:.4%}"
            )

            print(
                f"Validation {metric}: "
                f"{metrics[f'val_{metric}']:.4%}"
            )

        print(
            f"\nGeneralization gap: "
            f"{metrics['overfitting_gap'] * 100:.4f} pp"
        )

        print(
            f"Average fit time: "
            f"{metrics['training_time']:.4f} seconds"
        )

    else:

        if selection_path.exists():

            selection_path.unlink()

        print(
            "\nNo configuration satisfies "
            "the 1.5 pp constraint."
        )

    save_visualizations(
        df,
        pareto
    )

    summary = {
        "target_new_trials": target_trials,
        "new_trials": new_count,
        "reused_trials": len(completed) - new_count,
        "total_completed_trials": len(completed),
        "unique_configurations": len(unique_df),
        "accepted_unique_configurations": len(accepted_df),
        "new_accepted_trials": int(
            (
                (df["evaluation_source"] == "new")
                & df["accepted"]
            ).sum()
        ),
        "total_new_evaluation_seconds": float(
            df["evaluation_duration_seconds"].sum()
        ),
        "target_met": new_count >= target_trials
    }

    with open(
        OUTPUT_DIR / "timing_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nMULTI-OBJECTIVE STUDY SUMMARY")

    print("-" * 80)

    for key, value in summary.items():

        print(f"{key}: {value}")


# ==================== MAIN PIPELINE ====================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help="Target number of NEW completed evaluations."
    )

    parser.add_argument(
        "--recover-running",
        action="store_true"
    )

    args = parser.parse_args()

    if args.trials < 1:

        parser.error("--trials must be at least 1.")

    start_time = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    print("=" * 100)
    print("NEURAL NETWORK - MULTI-OBJECTIVE TUNING")
    print("=" * 100)

    print("GPU:", torch.cuda.get_device_name(0))

    print("New trial target:", args.trials)

    # ==================== PREPARE DATA ====================

    (
        df,
        group_features,
        X_train,
        y_train,
        splits
    ) = prepare_data()

    if len(NN_FEATURES) != 12:

        raise ValueError(
            "Expected exactly 12 NN features."
        )

    # ==================== VERIFY PREVIOUS STUDY ====================

    single_study, single_fingerprint = (
        load_verified_single_study(
            df,
            group_features,
            X_train,
            y_train,
            splits
        )
    )

    # ==================== CREATE MULTI-OBJECTIVE STUDY ====================

    study = create_study(
        single_fingerprint,
        recover_running=args.recover_running
    )

    enqueue_previous_candidates(
        study,
        single_study
    )

    cache = build_evaluation_cache(
        single_study,
        study
    )

    print("\nCached configurations:", len(cache))

    print(
        "Existing new evaluations:",
        count_new_trials(study)
    )

    objective = create_objective(
        X_train,
        y_train,
        splits,
        cache
    )

    callback = create_callback(args.trials)

    remaining = max(
        0,
        args.trials - count_new_trials(study)
    )

    # Protect against excessive duplicate proposals.

    max_attempts = max(
        100,
        remaining * 3 + POPULATION_SIZE
    )

    attempts = 0

    try:

        while (
            count_new_trials(study) < args.trials
            and attempts < max_attempts
        ):

            study.optimize(
                objective,
                n_trials=1,
                n_jobs=1,
                callbacks=[callback],
                gc_after_trial=True
            )

            attempts += 1

        if count_new_trials(study) < args.trials:

            print(
                "\nAttempt limit reached. "
                "Run the same command to continue."
            )

    except KeyboardInterrupt:

        print(
            "\nTuning interrupted. "
            "Completed trials remain saved."
        )

    finally:

        save_results(
            study,
            single_fingerprint,
            args.trials
        )

    duration = time.perf_counter() - start_time

    print("\n" + "=" * 100)

    print("EXECUTION SUMMARY")

    print("=" * 100)

    print(
        f"Session execution time: {duration:.2f} seconds"
    )

    print(
        f"Session execution time: {duration / 60:.2f} minutes"
    )

    print("\nResults saved to:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()