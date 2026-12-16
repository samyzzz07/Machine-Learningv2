import os

# Prevent unnecessary internal thread oversubscription.
# Each worker will concentrate on one SVM fit.

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import hashlib
import inspect
import multiprocessing
import threading
import time
import warnings

from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed
)

import numpy as np
import optuna

from optuna.samplers import NSGAIISampler
from optuna.trial import TrialState
from optuna.storages import RDBStorage

from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from . import multiobjective_tuning as original

from ..svm_tuned import SVM_FIXED_PARAMS

from ..overfitting_analysis import (
    SCORING,
    evaluate_model,
    prepare_data
)


# ==================== CONFIGURATION ====================

PARALLEL_TRIALS = 2

PARALLEL_FOLDS = 3

MAX_WORKERS = (
    PARALLEL_TRIALS * PARALLEL_FOLDS
)

TOTAL_TRIALS = 30

OUTPUT_DIR = original.ROOT / (
    "outputs/results/"
    "svm_max_gap_0p015_13_features_v1"
)

DATABASE_PATH = OUTPUT_DIR / "study.db"

STUDY_NAME = "balanced_svm_max_gap_0p015_v1"

PRINT_LOCK = threading.Lock()

CALLBACK_LOCK = threading.Lock()


# ==================== WORKER DATA ====================

# Each worker receives the dataset only once,
# rather than receiving it again for every fold.

WORKER_X_TRAIN = None

WORKER_Y_TRAIN = None

WORKER_SPLITS = None


# ==================== SAFE PRINTING ====================

def safe_print(*args, **kwargs):

    with PRINT_LOCK:

        print(
            *args,
            **kwargs,
            flush=True
        )


# ==================== WORKER INITIALIZATION ====================

def initialize_worker(
    X_train,
    y_train,
    splits
):

    global WORKER_X_TRAIN
    global WORKER_Y_TRAIN
    global WORKER_SPLITS

    WORKER_X_TRAIN = X_train

    WORKER_Y_TRAIN = y_train

    WORKER_SPLITS = splits


# ==================== INDIVIDUAL FOLD ====================

def evaluate_fold(
    params,
    fold_index
):

    fold_start = time.perf_counter()

    config = original.SVM_CONFIG

    model = original.build_checked_model(
        config,
        params
    )

    split = WORKER_SPLITS[fold_index]

    try:

        with threadpool_limits(limits=1):

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    ConvergenceWarning
                )

                metrics, _ = evaluate_model(
                    model,
                    WORKER_X_TRAIN,
                    WORKER_Y_TRAIN,
                    [split]
                )

    except ConvergenceWarning:

        return {
            "fold": fold_index + 1,
            "converged": False,
            "metrics": None,
            "duration": (
                time.perf_counter() - fold_start
            )
        }

    return {

        "fold": fold_index + 1,

        "converged": True,

        "metrics": metrics,

        "duration": (
            time.perf_counter() - fold_start
        )
    }


# ==================== AGGREGATE FOLDS ====================

def aggregate_fold_metrics(fold_metrics):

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

    # Same absolute generalization gap
    # used in the original implementation.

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


# ==================== PARALLEL FOLD EVALUATION ====================

def evaluate_parallel(
    executor,
    params,
    trial_number,
    n_splits
):

    safe_print(

        f"\n[Trial {trial_number}] "

        f"Starting {n_splits} parallel CV folds..."
    )

    futures = [

        executor.submit(

            evaluate_fold,

            params.copy(),

            fold_index
        )

        for fold_index in range(n_splits)
    ]

    fold_results = {}

    non_converged = False

    for future in as_completed(futures):

        result = future.result()

        fold = result["fold"]

        duration = result["duration"]

        if not result["converged"]:

            non_converged = True

            safe_print(

                f"[Trial {trial_number}] "

                f"Fold {fold}/{n_splits} - "

                f"NON-CONVERGENCE | "

                f"Time: {duration:.2f}s"
            )

            continue

        metrics = result["metrics"]

        fold_results[fold] = metrics

        gap = abs(

            metrics["train_roc_auc"]

            - metrics["val_roc_auc"]
        )

        safe_print(

            f"[Trial {trial_number}] "

            f"Fold {fold}/{n_splits} | "

            f"Train AUC: "
            f"{metrics['train_roc_auc']:.4%} | "

            f"Val AUC: "
            f"{metrics['val_roc_auc']:.4%} | "

            f"Gap: {gap * 100:.4f} pp | "

            f"Fit: {metrics['training_time']:.2f}s | "

            f"Total: {duration:.2f}s"
        )

    # All submitted folds are allowed to finish.
    # If any fold failed to converge,
    # the entire trial is rejected.

    if non_converged:

        raise optuna.TrialPruned(

            "At least one SVM fold did not converge."
        )

    if len(fold_results) != n_splits:

        raise RuntimeError(
            "Missing cross-validation fold results."
        )

    # Maintain the original fold order,
    # regardless of which worker finishes first.

    ordered_metrics = [

        fold_results[fold]

        for fold in range(1, n_splits + 1)
    ]

    return aggregate_fold_metrics(
        ordered_metrics
    )


# ==================== OPTUNA OBJECTIVE ====================

def create_parallel_objective(
    executor,
    n_splits
):

    config = original.SVM_CONFIG

    def objective(trial):

        params = config["suggest"](trial)

        trial.set_user_attr(
            "model_params",
            params
        )

        trial.set_user_attr(
            "execution_mode",
            "parallel_2_trials_3_folds"
        )

        trial.set_user_attr(
            "parallel_workers",
            MAX_WORKERS
        )

        safe_print(

            "\n" + "=" * 85 + "\n"

            f"STARTING SVM TRIAL {trial.number}\n"

            f"Kernel: {params['kernel']}\n"

            f"C: {params['C']}\n"

            f"Gamma: {params['gamma']}\n"

            + "=" * 85
        )

        # ==================== DUPLICATE DETECTION ====================

        previous_trial = next(

            (

                old_trial

                for old_trial in
                original.get_completed_trials(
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

            safe_print(

                f"[Trial {trial.number}] "

                f"Reusing completed trial "

                f"{previous_trial.number}"
            )

        else:

            try:

                metrics = evaluate_parallel(

                    executor,

                    params,

                    trial.number,

                    n_splits
                )

            except optuna.TrialPruned:

                trial.set_user_attr(

                    "converged",

                    False
                )

                raise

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

        # Objective 1: Maximize validation AUC.
        # Objective 2: Minimize absolute AUC gap.

        return (

            metrics["val_roc_auc"],

            metrics["overfitting_gap"]
        )

    return objective


# ==================== ORIGINAL STUDY FINGERPRINT ====================

def get_original_configuration(
    df,
    group_features,
    splits
):

    # Reproduce the exact original study fingerprint.
    #
    # Do not overwrite the stored fingerprint.
    # The model, dataset, folds, search space and
    # metric calculations must remain unchanged.

    configuration = original.get_study_configuration(

        df,

        group_features,

        splits,

        original.SVM_CONFIG
    )

    configuration["svm_fixed_parameters"] = (
        SVM_FIXED_PARAMS.copy()
    )

    svm_source = "\n".join([

        inspect.getsource(
            original.evaluate_svm_multiobjective
        ),

        inspect.getsource(
            original.create_svm_multiobjective_objective
        ),

        inspect.getsource(
            original.svm_gap_constraint
        )
    ])

    configuration["svm_source_hash"] = (

        hashlib.sha256(

            svm_source.encode("utf-8")

        ).hexdigest()
    )

    return configuration


# ==================== CALLBACK ====================

def create_parallel_callback(total_trials):

    original_callback = original.create_callback(
        total_trials
    )

    def callback(study, trial):

        # Two trials can finish around the same time.
        # Protect shared output files and result tables.

        with CALLBACK_LOCK:

            with PRINT_LOCK:

                if trial.state == TrialState.COMPLETE:

                    original_callback(
                        study,
                        trial
                    )

                else:

                    print(

                        f"\nTrial {trial.number}: "

                        f"{trial.state.name}",

                        flush=True
                    )

                completed = len(

                    study.get_trials(

                        states=(
                            TrialState.COMPLETE,
                        )
                    )
                )

                pruned = len(

                    study.get_trials(

                        states=(
                            TrialState.PRUNED,
                        )
                    )
                )

                failed = len(

                    study.get_trials(

                        states=(
                            TrialState.FAIL,
                        )
                    )
                )

                running = len(

                    study.get_trials(

                        states=(
                            TrialState.RUNNING,
                        )
                    )
                )

                print(

                    f"Completed: "
                    f"{completed}/{total_trials} | "

                    f"Pruned: {pruned} | "

                    f"Failed: {failed} | "

                    f"Running: {running}",

                    flush=True
                )

            # Save the current study progress.

            study.trials_dataframe().to_csv(

                OUTPUT_DIR / "all_trials.csv",

                index=False
            )

    return callback


# ==================== RECOVER INTERRUPTED TRIALS ====================

def recover_interrupted_trials(study):

    running_trials = study.get_trials(

        states=(
            TrialState.RUNNING,
        )
    )

    for trial in running_trials:

        safe_print(

            f"Marking interrupted trial "

            f"{trial.number} as FAIL."
        )

        study.tell(

            trial.number,

            state=TrialState.FAIL
        )


# ==================== MAIN PIPELINE ====================

def main(
    total_trials=TOTAL_TRIALS,
    recover_running=False,
    max_attempts=None
):

    execution_start = time.perf_counter()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    safe_print("=" * 90)

    safe_print(
        "PARALLEL SVM MULTI-OBJECTIVE OPTUNA TUNING"
    )

    safe_print("=" * 90)

    # ==================== DATA PREPARATION ====================

    (

        df,

        group_features,

        X_train,

        y_train,

        splits

    ) = prepare_data()

    config = original.SVM_CONFIG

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

    if len(splits) != PARALLEL_FOLDS:

        raise ValueError(
            "Expected exactly three CV folds."
        )

    # Validate model configurations.

    original.build_checked_model(

        config,

        config["baseline"]
    )

    original.build_checked_model(

        config,

        config["reference"]
    )

    # ==================== CREATE SAMPLER ====================

    sampler = NSGAIISampler(

        seed=original.RANDOM_STATE,

        population_size=original.POPULATION_SIZE,

        constraints_func=original.svm_gap_constraint
    )

    # Longer SQLite lock timeout because
    # two Optuna trials can write simultaneously.

    storage = RDBStorage(

        url=(
            f"sqlite:///{DATABASE_PATH.as_posix()}"
        ),

        engine_kwargs={

            "connect_args": {

                "timeout": 120
            }
        }
    )

    # ==================== LOAD EXISTING STUDY ====================

    study = optuna.create_study(

        study_name=STUDY_NAME,

        storage=storage,

        directions=[

            "maximize",

            "minimize"
        ],

        sampler=sampler,

        load_if_exists=True
    )

    # ==================== VERIFY ORIGINAL CONFIGURATION ====================

    configuration = get_original_configuration(

        df,

        group_features,

        splits
    )

    saved_configuration = study.user_attrs.get(
        "configuration"
    )

    if saved_configuration is None:

        if study.trials:

            raise RuntimeError(

                "Existing study has no configuration "

                "fingerprint. Cannot safely resume."
            )

        study.set_user_attr(

            "configuration",

            configuration
        )

    elif saved_configuration != configuration:

        different_keys = sorted([

            key

            for key in (

                set(saved_configuration)

                | set(configuration)
            )

            if saved_configuration.get(key)

            != configuration.get(key)
        ])

        raise RuntimeError(

            "Original study configuration has changed. "

            "Cannot safely resume.\n"

            f"Different keys: {different_keys}"
        )

    safe_print(
        "\nStudy fingerprint verified successfully."
    )

    # Record execution changes separately,
    # without replacing the scientific configuration.

    study.set_user_attr(

        "parallel_execution_v1",

        {

            "parallel_trials": PARALLEL_TRIALS,

            "parallel_folds": PARALLEL_FOLDS,

            "max_workers": MAX_WORKERS
        }
    )

    # ==================== INTERRUPTED TRIALS ====================

    running_trials = study.get_trials(

        states=(
            TrialState.RUNNING,
        )
    )

    if running_trials:

        if recover_running:

            recover_interrupted_trials(study)

        else:

            raise RuntimeError(

                "Existing RUNNING trials detected. "

                "Make sure the previous process has stopped. "

                "Then use --recover-running if necessary."
            )

    # ==================== INITIAL TRIALS ====================

    if len(study.trials) == 0:

        original.enqueue_svm_initial_trials(
            study
        )

    # ==================== RESUME PROGRESS ====================

    completed_trials = len(

        original.get_completed_trials(
            study
        )
    )

    remaining_trials = max(

        total_trials - completed_trials,

        0
    )

    # Limit attempts during this session.
    # Pruned trials do not count as completed trials.

    if max_attempts is None:

        max_attempts = remaining_trials * 2

    safe_print("\n" + "=" * 90)

    safe_print("PARALLEL EXECUTION CONFIGURATION")

    safe_print("=" * 90)

    settings = {

        "Model": "Balanced RBF SVM",

        "Parallel trials": PARALLEL_TRIALS,

        "Parallel folds": PARALLEL_FOLDS,

        "Simultaneous SVM fits": MAX_WORKERS,

        "Selected features": len(
            config["features"]
        ),

        "Target completed trials": total_trials,

        "Previously completed trials": completed_trials,

        "Remaining completed trials": remaining_trials,

        "Maximum new attempts this session": max_attempts,

        "Maximum accepted gap": "1.5 pp",

        "Kernel cache per fit": (

            f"{SVM_FIXED_PARAMS['cache_size']} MB"
        ),

        "Maximum combined kernel cache": (

            f"{MAX_WORKERS * SVM_FIXED_PARAMS['cache_size']} MB"
        ),

        "Study database": str(DATABASE_PATH)
    }

    for name, value in settings.items():

        safe_print(
            f"{name:<40}: {value}"
        )

    # ==================== PROCESS POOL ====================

    callback = create_parallel_callback(
        total_trials
    )

    attempts_this_session = 0

    try:

        if remaining_trials > 0:

            # Windows-compatible multiprocessing.

            context = multiprocessing.get_context(
                "spawn"
            )

            with ProcessPoolExecutor(

                max_workers=MAX_WORKERS,

                mp_context=context,

                initializer=initialize_worker,

                initargs=(

                    X_train,

                    y_train,

                    splits
                )

            ) as executor:

                objective = create_parallel_objective(

                    executor,

                    len(splits)
                )

                # Continue until the requested number
                # of completed trials is reached,
                # or the session attempt limit is reached.

                while True:

                    completed = len(

                        original.get_completed_trials(
                            study
                        )
                    )

                    remaining = max(

                        total_trials - completed,

                        0
                    )

                    attempts_left = max(

                        max_attempts
                        - attempts_this_session,

                        0
                    )

                    if remaining == 0:

                        break

                    if attempts_left == 0:

                        safe_print(

                            "\nSession attempt limit reached. "

                            "You can resume using the same command."
                        )

                        break

                    batch_size = min(

                        remaining,

                        attempts_left
                    )

                    # Optuna executes two trial objectives
                    # concurrently. Each objective submits
                    # three folds to the shared process pool.

                    study.optimize(

                        objective,

                        n_trials=batch_size,

                        n_jobs=PARALLEL_TRIALS,

                        callbacks=[callback],

                        gc_after_trial=True
                    )

                    attempts_this_session += batch_size

        else:

            safe_print(

                "\nRequested number of completed "

                "trials already available."
            )

    except KeyboardInterrupt:

        safe_print(

            "\nExecution interrupted. "

            "Saving completed trials."
        )

    finally:

        # Reuse the original result analysis,
        # candidate selection and visualization code.

        original.save_results(

            study,

            config,

            OUTPUT_DIR,

            total_trials
        )

    # ==================== EXECUTION SUMMARY ====================

    execution_time = (

        time.perf_counter()

        - execution_start
    )

    safe_print("\n" + "=" * 90)

    safe_print("PARALLEL EXECUTION SUMMARY")

    safe_print("=" * 90)

    for state in [

        TrialState.COMPLETE,

        TrialState.PRUNED,

        TrialState.FAIL,

        TrialState.RUNNING
    ]:

        count = len(

            study.get_trials(

                states=(state,)
            )
        )

        safe_print(
            f"{state.name:<30}: {count}"
        )

    safe_print(

        f"{'Session duration (seconds)':<30}: "

        f"{execution_time:.2f}"
    )

    safe_print(

        f"{'Session duration (minutes)':<30}: "

        f"{execution_time / 60:.2f}"
    )

    safe_print(

        f"{'Session duration (hours)':<30}: "

        f"{execution_time / 3600:.4f}"
    )

    safe_print(
        "\nResults saved to:"
    )

    safe_print(OUTPUT_DIR)

    return study


# ==================== COMMAND LINE ====================

if __name__ == "__main__":

    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--trials",

        type=int,

        default=TOTAL_TRIALS
    )

    parser.add_argument(

        "--recover-running",

        action="store_true"
    )

    parser.add_argument(

        "--max-attempts",

        type=int,

        default=None
    )

    args = parser.parse_args()

    if args.trials < 2:

        parser.error(
            "--trials must be at least 2."
        )

    if (

        args.max_attempts is not None

        and args.max_attempts < 1
    ):

        parser.error(
            "--max-attempts must be at least 1."
        )

    main(

        total_trials=args.trials,

        recover_running=args.recover_running,

        max_attempts=args.max_attempts
    )