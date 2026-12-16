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

from .. import nn_model
from .. import nn_tuned
from .. import feature_transformer
from .. import data_split
from .. import overfitting_analysis

from ..models import (
    NN_FEATURES,
    build_selected_preprocessor
)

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
    "outputs/results/nn_single_objective_12_features_v1"
)

DATABASE_PATH = OUTPUT_DIR / "nn_optuna_study.db"

STUDY_NAME = "balanced_nn_12_features_v1"

DEFAULT_TRIALS = 200

RANDOM_STATE = 42

MAX_GAP = 0.015

DEVICE = "cuda"


# ==================== ARCHITECTURE SEARCH SPACE ====================

ARCHITECTURES = {
    "32": (32,),
    "64": (64,),
    "128": (128,),
    "64_32": (64, 32),
    "128_64": (128, 64),
    "128_64_32": (128, 64, 32),
    "256_128_64": (256, 128, 64),
    "256_128_64_32": (256, 128, 64, 32)
}


# ==================== BASELINE TRIAL ====================

BASELINE_TRIAL = {
    "architecture": "128_64_32",
    "dropout": NN_BASELINE_PARAMS["dropout"],
    "weight_decay": NN_BASELINE_PARAMS["weight_decay"],
    "learning_rate": NN_BASELINE_PARAMS["learning_rate"],
    "batch_size": NN_BASELINE_PARAMS["batch_size"],
    "epochs": NN_BASELINE_PARAMS["epochs"]
}


# ==================== HYPERPARAMETER SEARCH SPACE ====================

def suggest_parameters(trial):

    architecture = trial.suggest_categorical(
        "architecture",
        list(ARCHITECTURES.keys())
    )

    params = {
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
            5,
            60
        )
    }

    return params


# ==================== STUDY FINGERPRINT ====================

def get_study_configuration(
    df,
    group_features,
    X_train,
    y_train,
    splits
):

    dataset_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            df,
            index=True
        ).to_numpy().tobytes()
    ).hexdigest()

    training_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            X_train,
            index=True
        ).to_numpy().tobytes()
        +
        pd.util.hash_pandas_object(
            y_train,
            index=True
        ).to_numpy().tobytes()
    ).hexdigest()

    fold_hash = hashlib.sha256()

    for train_idx, val_idx in splits:

        train_idx = np.asarray(
            train_idx,
            dtype=np.int64
        )

        val_idx = np.asarray(
            val_idx,
            dtype=np.int64
        )

        fold_hash.update(
            train_idx.tobytes()
        )

        fold_hash.update(
            val_idx.tobytes()
        )

    sources = [
        inspect.getsource(nn_model),
        inspect.getsource(nn_tuned),
        inspect.getsource(feature_transformer),
        inspect.getsource(data_split),
        inspect.getsource(overfitting_analysis),
        inspect.getsource(build_selected_preprocessor),
        inspect.getsource(suggest_parameters),
        inspect.getsource(create_objective)
    ]

    source_hash = hashlib.sha256(
        "\n".join(sources).encode("utf-8")
    ).hexdigest()

    configuration = {
        "study_name": STUDY_NAME,
        "dataset_hash": dataset_hash,
        "training_hash": training_hash,
        "fold_hash": fold_hash.hexdigest(),
        "source_hash": source_hash,
        "dataset_shape": list(df.shape),
        "dataset_columns": df.columns.tolist(),
        "dataset_dtypes": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },
        "group_features": list(group_features),
        "selected_features": NN_FEATURES,
        "baseline_parameters": NN_BASELINE_PARAMS,
        "fixed_parameters": NN_FIXED_PARAMS,
        "architectures": ARCHITECTURES,
        "cv_folds": len(splits),
        "objective": "maximize_validation_roc_auc",
        "maximum_gap": MAX_GAP,
        "random_state": RANDOM_STATE,
        "device": DEVICE,
        "torch_version": str(torch.__version__),
        "optuna_version": str(optuna.__version__)
    }

    serialized = json.dumps(
        configuration,
        sort_keys=True
    )

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    return configuration, fingerprint


# ==================== OBJECTIVE FUNCTION ====================

def create_objective(
    X_train,
    y_train,
    splits
):

    def objective(trial):

        params = suggest_parameters(trial)

        trial_start = time.perf_counter()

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

        # Use the absolute difference between mean
        # training and validation ROC-AUC.

        metrics["overfitting_gap"] = abs(
            metrics["train_roc_auc"]
            - metrics["val_roc_auc"]
        )

        metrics = {
            key: float(value)
            for key, value in metrics.items()
        }

        if not all(
            np.isfinite(value)
            for value in metrics.values()
        ):

            raise ValueError(
                "Non-finite model metrics detected."
            )

        duration = (
            time.perf_counter() - trial_start
        )

        saved_params = params.copy()

        saved_params["hidden_layers"] = list(
            saved_params["hidden_layers"]
        )

        trial.set_user_attr(
            "model_params",
            saved_params
        )

        trial.set_user_attr(
            "metrics",
            metrics
        )

        trial.set_user_attr(
            "duration_seconds",
            float(duration)
        )

        trial.set_user_attr(
            "accepted",
            metrics["overfitting_gap"] <= MAX_GAP
        )

        # SINGLE OBJECTIVE:
        # Maximize validation ROC-AUC only.

        return metrics["val_roc_auc"]

    return objective


# ==================== COMPLETED TRIALS ====================

def get_completed_trials(study):

    return study.get_trials(
        deepcopy=False,
        states=(TrialState.COMPLETE,)
    )


# ==================== PROGRESS CALLBACK ====================

def create_callback(target_trials):

    def callback(study, trial):

        completed = len(
            get_completed_trials(study)
        )

        print("\n" + "=" * 100)

        print(
            f"COMPLETED TRIALS: "
            f"{completed}/{target_trials}"
        )

        print(
            "Trial number:",
            trial.number
        )

        print(
            "State:",
            trial.state.name
        )

        if trial.state != TrialState.COMPLETE:

            print("=" * 100)

            return

        metrics = trial.user_attrs["metrics"]

        params = trial.user_attrs["model_params"]

        gap = metrics["overfitting_gap"]

        print("\nPARAMETERS")

        for key, value in params.items():

            print(f"{key}: {value}")

        print("\nRESULTS")

        print(
            f"Training ROC-AUC: "
            f"{metrics['train_roc_auc']:.4%}"
        )

        print(
            f"Validation ROC-AUC: "
            f"{metrics['val_roc_auc']:.4%}"
        )

        print(
            f"Validation Accuracy: "
            f"{metrics['val_accuracy']:.4%}"
        )

        print(
            f"Validation F1: "
            f"{metrics['val_f1']:.4%}"
        )

        print(
            f"Generalization gap: "
            f"{gap * 100:.4f} pp"
        )

        print(
            f"Average fit time: "
            f"{metrics['training_time']:.4f} s"
        )

        print(
            f"Trial duration: "
            f"{trial.user_attrs['duration_seconds']:.2f} s"
        )

        print(
            "Gap constraint:",
            "ACCEPTED" if gap <= MAX_GAP else "REJECTED"
        )

        print("\nBEST TRIAL SO FAR")

        best = study.best_trial

        best_metrics = best.user_attrs["metrics"]

        print("Best trial:", best.number)

        print(
            f"Best validation ROC-AUC: "
            f"{best.value:.4%}"
        )

        print(
            f"Best trial gap: "
            f"{best_metrics['overfitting_gap'] * 100:.4f} pp"
        )

        accepted_trials = [
            item
            for item in get_completed_trials(study)
            if item.user_attrs["metrics"]["overfitting_gap"]
            <= MAX_GAP
        ]

        print(
            "Accepted trials:",
            len(accepted_trials)
        )

        if accepted_trials:

            best_accepted = sorted(
                accepted_trials,
                key=lambda item: (
                    -item.value,
                    item.user_attrs["metrics"]["overfitting_gap"],
                    item.number
                )
            )[0]

            print(
                f"Best accepted ROC-AUC: "
                f"{best_accepted.value:.4%}"
            )

        print("=" * 100)

    return callback


# ==================== CREATE OR RESUME STUDY ====================

def create_study(
    configuration,
    fingerprint,
    recover_running=False
):

    sampler = optuna.samplers.TPESampler(
        seed=RANDOM_STATE,
        n_startup_trials=20
    )

    storage_url = (
        f"sqlite:///{DATABASE_PATH.as_posix()}"
    )

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage_url,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True
    )

    saved_fingerprint = study.user_attrs.get(
        "configuration_fingerprint"
    )

    if saved_fingerprint is None:

        if study.trials:

            raise RuntimeError(
                "Existing study has trials but no fingerprint. "
                "Cannot safely resume."
            )

        study.set_user_attr(
            "configuration_fingerprint",
            fingerprint
        )

        study.set_user_attr(
            "configuration",
            json.loads(
                json.dumps(configuration)
            )
        )

    elif saved_fingerprint != fingerprint:

        raise RuntimeError(
            "Study configuration has changed. "
            "The existing results cannot be safely reused."
        )

    running_trials = study.get_trials(
        deepcopy=False,
        states=(TrialState.RUNNING,)
    )

    if running_trials:

        if not recover_running:

            raise RuntimeError(
                "Running trials were found. "
                "If the previous process has stopped, "
                "rerun with --recover-running."
            )

        for trial in running_trials:

            study.tell(
                trial.number,
                state=TrialState.FAIL
            )

            print(
                f"Recovered interrupted trial "
                f"{trial.number}."
            )

    if not study.trials:

        study.enqueue_trial(
            BASELINE_TRIAL
        )

        print(
            "Baseline configuration added "
            "as the first trial."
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


# ==================== CREATE RESULTS DATAFRAME ====================

def create_results_dataframe(study):

    rows = []

    for trial in get_completed_trials(study):

        params = trial.user_attrs["model_params"]

        metrics = trial.user_attrs["metrics"]

        row = {
            "trial": trial.number,
            "architecture": trial.params["architecture"],
            "hidden_layers": str(
                tuple(params["hidden_layers"])
            ),
            "dropout": params["dropout"],
            "weight_decay": params["weight_decay"],
            "learning_rate": params["learning_rate"],
            "batch_size": params["batch_size"],
            "epochs": params["epochs"],
            "duration_seconds": trial.user_attrs[
                "duration_seconds"
            ],
            "accepted": trial.user_attrs["accepted"]
        }

        row.update(metrics)

        rows.append(row)

    if not rows:

        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(
        "trial"
    ).reset_index(drop=True)


# ==================== SAVE TRIAL PARAMETERS ====================

def save_trial_details(
    trial,
    filename
):

    details = {
        "trial_number": trial.number,
        "selected_features": NN_FEATURES,
        "feature_count": len(NN_FEATURES),
        "parameters": trial.user_attrs["model_params"],
        "fixed_parameters": NN_FIXED_PARAMS,
        "metrics": trial.user_attrs["metrics"],
        "accepted": trial.user_attrs["accepted"],
        "objective_value": float(trial.value)
    }

    with open(
        OUTPUT_DIR / filename,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            details,
            file,
            indent=4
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

def save_visualizations(df):

    df = df.sort_values("trial")

    # Graph 1: Optimization history

    plt.figure(figsize=(12, 6))

    plt.scatter(
        df["trial"],
        df["val_roc_auc"] * 100,
        alpha=0.45,
        label="Trial ROC-AUC"
    )

    plt.plot(
        df["trial"],
        df["val_roc_auc"].cummax() * 100,
        linewidth=2,
        label="Best ROC-AUC so far"
    )

    plt.xlabel("Trial")
    plt.ylabel("Validation ROC-AUC (%)")
    plt.title("Neural Network - Optuna Optimization History")
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph("optimization_history.png")

    # Graph 2: Training vs validation ROC-AUC

    plt.figure(figsize=(12, 6))

    plt.plot(
        df["trial"],
        df["train_roc_auc"] * 100,
        alpha=0.8,
        label="Training ROC-AUC"
    )

    plt.plot(
        df["trial"],
        df["val_roc_auc"] * 100,
        alpha=0.8,
        label="Validation ROC-AUC"
    )

    plt.xlabel("Trial")
    plt.ylabel("ROC-AUC (%)")
    plt.title("Neural Network - Training vs Validation")
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph("training_vs_validation_auc.png")

    # Graph 3: Generalization gap

    plt.figure(figsize=(12, 6))

    plt.scatter(
        df["trial"],
        df["overfitting_gap"] * 100,
        alpha=0.65
    )

    plt.axhline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum accepted gap: 1.5 pp"
    )

    plt.xlabel("Trial")
    plt.ylabel("Generalization Gap (pp)")
    plt.title("Neural Network - Generalization Gap by Trial")
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph("generalization_gap.png")

    # Graph 4: Validation ROC-AUC vs gap

    plt.figure(figsize=(11, 7))

    accepted = df.loc[df["accepted"]]

    rejected = df.loc[~df["accepted"]]

    plt.scatter(
        rejected["overfitting_gap"] * 100,
        rejected["val_roc_auc"] * 100,
        alpha=0.65,
        label="Rejected configurations"
    )

    plt.scatter(
        accepted["overfitting_gap"] * 100,
        accepted["val_roc_auc"] * 100,
        alpha=0.8,
        label="Accepted configurations"
    )

    plt.axvline(
        MAX_GAP * 100,
        color="red",
        linestyle="--",
        label="Maximum accepted gap"
    )

    best_auc = df.sort_values(
        ["val_roc_auc", "overfitting_gap"],
        ascending=[False, True]
    ).iloc[0]

    plt.annotate(
        f"Best AUC: Trial {int(best_auc['trial'])}",
        (
            best_auc["overfitting_gap"] * 100,
            best_auc["val_roc_auc"] * 100
        ),
        xytext=(8, 10),
        textcoords="offset points"
    )

    if not accepted.empty:

        best_accepted = accepted.sort_values(
            ["val_roc_auc", "overfitting_gap"],
            ascending=[False, True]
        ).iloc[0]

        plt.annotate(
            f"Best accepted: Trial "
            f"{int(best_accepted['trial'])}",
            (
                best_accepted["overfitting_gap"] * 100,
                best_accepted["val_roc_auc"] * 100
            ),
            xytext=(8, -15),
            textcoords="offset points"
        )

    plt.xlabel("Generalization Gap (pp)")
    plt.ylabel("Validation ROC-AUC (%)")
    plt.title("Neural Network - Performance vs Generalization")
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph("auc_vs_gap.png")

    # Graph 5: Architecture comparison

    architecture_results = df.groupby(
        "architecture"
    )["val_roc_auc"].max().sort_values()

    plt.figure(figsize=(10, 6))

    bars = plt.barh(
        architecture_results.index,
        architecture_results.values * 100
    )

    plt.bar_label(
        bars,
        fmt="%.3f",
        padding=4
    )

    plt.xlabel("Best Validation ROC-AUC (%)")
    plt.ylabel("Architecture")
    plt.title("Neural Network - Best AUC by Architecture")

    save_graph("architecture_comparison.png")

    # Graph 6: Training time

    plt.figure(figsize=(12, 6))

    plt.scatter(
        df["trial"],
        df["training_time"],
        alpha=0.65
    )

    plt.xlabel("Trial")
    plt.ylabel("Average Fit Time (s)")
    plt.title("Neural Network - Training Time by Trial")
    plt.grid(alpha=0.3)

    save_graph("training_time.png")


# ==================== DISPLAY TRIAL ====================

def display_trial(
    title,
    trial
):

    params = trial.user_attrs["model_params"]

    metrics = trial.user_attrs["metrics"]

    print("\n" + title)
    print("-" * 80)

    print("Trial:", trial.number)

    print("\nHYPERPARAMETERS")

    for key, value in params.items():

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

    print(
        "Gap constraint:",
        "ACCEPTED"
        if metrics["overfitting_gap"] <= MAX_GAP
        else "REJECTED"
    )


# ==================== SAVE FINAL RESULTS ====================

def save_results(
    study,
    target_trials
):

    # Includes failed and interrupted trials.

    study.trials_dataframe().to_csv(
        OUTPUT_DIR / "all_optuna_trials.csv",
        index=False
    )

    completed_trials = get_completed_trials(study)

    if not completed_trials:

        print("No completed trials to export.")

        return

    df = create_results_dataframe(study)

    df.to_csv(
        OUTPUT_DIR / "completed_trials.csv",
        index=False
    )

    ranked_df = df.sort_values(
        ["val_roc_auc", "overfitting_gap", "trial"],
        ascending=[False, True, True]
    )

    ranked_df.to_csv(
        OUTPUT_DIR / "ranked_trials.csv",
        index=False
    )

    accepted_df = ranked_df.loc[
        ranked_df["accepted"]
    ]

    accepted_df.to_csv(
        OUTPUT_DIR / "accepted_trials.csv",
        index=False
    )

    # ==================== BEST SINGLE-OBJECTIVE TRIAL ====================

    best_trial = sorted(
        completed_trials,
        key=lambda trial: (
            -trial.value,
            trial.user_attrs["metrics"]["overfitting_gap"],
            trial.number
        )
    )[0]

    save_trial_details(
        best_trial,
        "best_single_objective.json"
    )

    # ==================== BEST ACCEPTED TRIAL ====================

    accepted_trials = [
        trial
        for trial in completed_trials
        if trial.user_attrs["metrics"]["overfitting_gap"]
        <= MAX_GAP
    ]

    best_accepted = None

    if accepted_trials:

        best_accepted = sorted(
            accepted_trials,
            key=lambda trial: (
                -trial.value,
                trial.user_attrs["metrics"]["overfitting_gap"],
                trial.number
            )
        )[0]

        save_trial_details(
            best_accepted,
            "best_accepted_trial.json"
        )

    else:

        accepted_path = (
            OUTPUT_DIR / "best_accepted_trial.json"
        )

        if accepted_path.exists():

            accepted_path.unlink()

    # ==================== BASELINE COMPARISON ====================

    baseline_trial = next(
        (
            trial
            for trial in completed_trials
            if trial.params == BASELINE_TRIAL
        ),
        None
    )

    comparison_rows = []

    candidates = [
        ("Baseline", baseline_trial),
        ("Best Single Objective", best_trial),
        ("Best Accepted", best_accepted)
    ]

    for label, trial in candidates:

        if trial is None:

            continue

        metrics = trial.user_attrs["metrics"]

        row = {
            "Model": label,
            "Trial": trial.number,
            "Features": len(NN_FEATURES)
        }

        row.update(metrics)

        comparison_rows.append(row)

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    # ==================== FINAL VISUALIZATIONS ====================

    save_visualizations(df)

    # ==================== FINAL SUMMARY ====================

    print("\n" + "=" * 100)

    print("NEURAL NETWORK OPTUNA - FINAL SUMMARY")

    print("=" * 100)

    print(
        "Completed trials:",
        len(completed_trials),
        "/",
        target_trials
    )

    print(
        "Accepted trials:",
        len(accepted_trials)
    )

    print(
        "Rejected completed trials:",
        len(completed_trials) - len(accepted_trials)
    )

    if baseline_trial is not None:

        display_trial(
            "BASELINE CONFIGURATION",
            baseline_trial
        )

    display_trial(
        "BEST SINGLE-OBJECTIVE CONFIGURATION",
        best_trial
    )

    if best_accepted is not None:

        display_trial(
            "BEST ACCEPTED CONFIGURATION",
            best_accepted
        )

    else:

        print(
            "\nNo completed trial satisfies "
            "the 1.5 pp constraint."
        )

    # ==================== COMPARISON TABLE ====================

    columns = [
        "Model",
        "Trial",
        "Features",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "train_roc_auc",
        "val_roc_auc",
        "val_pr_auc",
        "overfitting_gap",
        "training_time"
    ]

    display_df = comparison_df[columns].copy()

    display_df["overfitting_gap"] *= 100

    display_df = display_df.rename(
        columns={
            "val_accuracy": "Accuracy",
            "val_precision": "Precision",
            "val_recall": "Recall",
            "val_f1": "F1",
            "train_roc_auc": "Train AUC",
            "val_roc_auc": "Val AUC",
            "val_pr_auc": "PR-AUC",
            "overfitting_gap": "Gap (pp)",
            "training_time": "Fit Time (s)"
        }
    )

    print("\n" + "=" * 150)

    print("FINAL MODEL COMPARISON")

    print("=" * 150)

    print(
        display_df.round(4).to_string(index=False)
    )

    # ==================== TUNING DECISION ====================

    best_gap = best_trial.user_attrs[
        "metrics"
    ]["overfitting_gap"]

    print("\nTUNING DECISION")

    print("-" * 80)

    if len(completed_trials) < target_trials:

        print(
            "The requested tuning budget "
            "has not been completed yet."
        )

    elif best_gap <= MAX_GAP:

        print(
            "The best single-objective configuration "
            "satisfies our generalization constraint."
        )

        print(
            "Additional multi-objective tuning "
            "is not necessary."
        )

    else:

        print(
            "The best single-objective configuration "
            "exceeds our generalization constraint."
        )

        print(
            "Multi-objective tuning is recommended."
        )

    timing_summary = {
        "completed_trials": len(completed_trials),
        "target_trials": target_trials,
        "accepted_trials": len(accepted_trials),
        "total_completed_trial_seconds": float(
            df["duration_seconds"].sum()
        ),
        "average_trial_seconds": float(
            df["duration_seconds"].mean()
        ),
        "average_fit_seconds": float(
            df["training_time"].mean()
        )
    }

    with open(
        OUTPUT_DIR / "timing_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            timing_summary,
            file,
            indent=4
        )


# ==================== MAIN PIPELINE ====================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help="Target total number of completed trials."
    )

    parser.add_argument(
        "--recover-running",
        action="store_true",
        help="Mark interrupted running trials as failed."
    )

    args = parser.parse_args()

    if args.trials < 1:

        parser.error(
            "--trials must be at least 1."
        )

    start_time = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    print("=" * 100)

    print("NEURAL NETWORK - SINGLE-OBJECTIVE OPTUNA TUNING")

    print("=" * 100)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print("PyTorch:", torch.__version__)

    print("Optuna:", optuna.__version__)

    print("Target completed trials:", args.trials)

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
            "Expected exactly 12 selected features."
        )

    missing_features = set(
        NN_FEATURES
    ) - set(X_train.columns)

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    print("\nSELECTED FEATURES")

    for feature in NN_FEATURES:

        print("  -", feature)

    # ==================== VERIFY STUDY CONFIGURATION ====================

    configuration, fingerprint = get_study_configuration(
        df,
        group_features,
        X_train,
        y_train,
        splits
    )

    study = create_study(
        configuration,
        fingerprint,
        recover_running=args.recover_running
    )

    # ==================== RESUME PROGRESS ====================

    completed = len(
        get_completed_trials(study)
    )

    remaining = max(
        0,
        args.trials - completed
    )

    print("\nSTUDY PROGRESS")

    print("-" * 80)

    print("Completed trials:", completed)

    print("Remaining trials:", remaining)

    print("Study database:", DATABASE_PATH)

    # ==================== OPTUNA OPTIMIZATION ====================

    try:

        if remaining > 0:

            objective = create_objective(
                X_train,
                y_train,
                splits
            )

            study.optimize(
                objective,
                n_trials=remaining,
                n_jobs=1,
                callbacks=[
                    create_callback(args.trials)
                ],
                gc_after_trial=True,
                show_progress_bar=False
            )

        else:

            print(
                "\nRequested number of trials "
                "already completed."
            )

    except KeyboardInterrupt:

        print(
            "\nTuning interrupted. "
            "Completed trials remain saved."
        )

    finally:

        save_results(
            study,
            args.trials
        )

    # ==================== EXECUTION SUMMARY ====================

    execution_time = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 100)

    print("EXECUTION SUMMARY")

    print("=" * 100)

    print(
        f"Current session execution time: "
        f"{execution_time:.2f} seconds"
    )

    print(
        f"Current session execution time: "
        f"{execution_time / 60:.2f} minutes"
    )

    print(
        f"Current session execution time: "
        f"{execution_time / 3600:.2f} hours"
    )

    print("\nResults saved to:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()