"""Run a standalone Optuna E-means study and compare it with the Phase 1 baseline."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hotel_booking.clustering.config import DATA_PATH, SEED
from hotel_booking.clustering.model.emeans_model import EMeans, FeatureMatrix
from hotel_booking.clustering.model.emeans_optuna import (
    build_emeans_pipeline,
    tune_emeans_with_optuna,
)
from hotel_booking.clustering.preprocessing.data_loader import load_phase1_data
from hotel_booking.clustering.score_logger import log_model_score
from hotel_booking.clustering.run_emeans import (
    _clustered_rows,
    _plot_selected,
    _sample_indices,
    _save_plot,
    _supplementary_data,
    _valid_metric_labels,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "emeans_optuna"
BASELINE_K = 6


def _evaluate(
    model: EMeans, X_val: FeatureMatrix, seed: int
) -> tuple[dict[str, object], np.ndarray]:
    tick = perf_counter()
    labels, losses = model.predict_with_loss(X_val)
    prediction_time = perf_counter() - tick
    sample = _sample_indices(len(labels), 5000, seed)
    X_supplementary, supplementary_rows = _supplementary_data(X_val, seed)
    counts = np.bincount(labels, minlength=model.n_clusters)
    training_counts = np.bincount(model.labels_, minlength=model.n_clusters)
    metrics = {
        "n_clusters": model.n_clusters,
        "n_clusters_found": int(np.count_nonzero(counts)),
        "n_train_clusters_found": int(np.count_nonzero(training_counts)),
        "n_train": len(model.labels_),
        "n_validation": len(labels),
        "batch_size": model.batch_size_,
        "decay": model.decay_,
        "max_epochs": model.max_epochs,
        "random_state": model.random_state,
        "val_silhouette": np.nan,
        "val_calinski_harabasz": np.nan,
        "val_davies_bouldin": np.nan,
        "val_silhouette_sample_size": len(sample),
        "val_supplementary_sample_size": len(supplementary_rows),
        "train_inertia": model.inertia_,
        "val_inertia": float(losses.sum()),
        "val_mean_squared_loss": float(losses.mean()),
        "val_cluster_counts": json.dumps(counts.tolist()),
        "val_cluster_proportions": json.dumps((counts / len(labels)).tolist()),
        "prediction_time_sec": prediction_time,
    }
    if _valid_metric_labels(labels[sample]):
        metrics["val_silhouette"] = silhouette_score(X_val[sample], labels[sample])
    sampled_labels = labels[supplementary_rows]
    if _valid_metric_labels(sampled_labels):
        metrics["val_calinski_harabasz"] = calinski_harabasz_score(X_supplementary, sampled_labels)
        metrics["val_davies_bouldin"] = davies_bouldin_score(X_supplementary, sampled_labels)
    return metrics, labels


def _plot_history(trials: pd.DataFrame, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    complete = trials.loc[trials["state"] == "COMPLETE"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(complete["number"], complete["value"], alpha=0.65, label="Completed trials")
    ax.step(complete["number"], complete["value"].cummax(), where="post", label="Best so far")
    best = complete.loc[complete["value"].idxmax()]
    ax.scatter(best["number"], best["value"], marker="*", s=140, label="Selected trial")
    ax.set(
        title="E-means Optuna study",
        xlabel="Trial number",
        ylabel="Mean cross-validation silhouette",
    )
    ax.legend()
    _save_plot(fig, output_dir, "optuna_optimization_history")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--baseline-k", type=int, default=BASELINE_K)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    _, (train, val, _), groups = load_phase1_data(args.data)
    if not 2 <= args.baseline_k <= len(train):
        parser.error("--baseline-k must be between two and the number of training rows")
    print(f"Tuning on {len(train):,} training bookings with {args.cv}-fold cross-validation.")
    print(f"Final comparison uses {len(val):,} validation bookings.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    started = perf_counter()
    study = tune_emeans_with_optuna(
        train,
        groups,
        n_trials=args.trials,
        cv_splits=args.cv,
        k_min=args.k_min,
        k_max=args.k_max,
        baseline_k=args.baseline_k,
        seed=args.seed,
    )
    tuning_time = perf_counter() - started
    trials = study.trials_dataframe()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    completed = trials["state"] == "COMPLETE"
    if not completed.any():
        trials.to_csv(OUTPUT_DIR / "optuna_trials.csv", index=False)
        raise SystemExit("No valid Optuna trials completed. See optuna_trials.csv.")
    best = study.best_trial
    trials["is_best_trial"] = trials["number"] == best.number
    trials.to_csv(OUTPUT_DIR / "optuna_trials.csv", index=False)

    baseline = build_emeans_pipeline(groups, {"n_clusters": args.baseline_k}, args.seed)
    tuned = build_emeans_pipeline(groups, best.params, args.seed)
    records = []
    validation = {}
    for variant, pipe in (("baseline", baseline), ("optuna_tuned", tuned)):
        tick = perf_counter()
        pipe.fit(train)
        fit_time = perf_counter() - tick
        X_val = pipe.named_steps["preprocessor"].transform(val)
        record, labels = _evaluate(pipe.named_steps["emeans"], X_val, args.seed)
        records.append({"variant": variant, **record, "fit_time_sec": fit_time})
        validation[variant] = (X_val, labels)

    records[1].update(
        optuna_trial=best.number,
        cv_silhouette_mean=best.value,
        cv_silhouette_std=best.user_attrs["cv_silhouette_std"],
        cv_splits=args.cv,
        tuning_time_sec=tuning_time,
    )
    comparison = pd.DataFrame(records)
    X_val, labels = validation["optuna_tuned"]
    model_path = OUTPUT_DIR / "emeans_optuna_model.pkl"
    joblib.dump(tuned, model_path)
    if not np.array_equal(joblib.load(model_path).predict(val), labels):
        raise RuntimeError("Reloaded tuned E-means predictions differ from the evaluated labels.")

    comparison.to_csv(OUTPUT_DIR / "baseline_vs_tuned_emeans.csv", index=False)
    for row in comparison.to_dict(orient="records"):
        props = json.loads(row["val_cluster_proportions"])
        log_model_score(
            model="E-Means",
            variant=row["variant"],
            n_clusters=row["n_clusters"],
            cv_silhouette=row.get("cv_silhouette_mean"),
            val_silhouette=row["val_silhouette"],
            val_davies_bouldin=row["val_davies_bouldin"],
            val_calinski_harabasz=row["val_calinski_harabasz"],
            min_cluster_pct=(100.0 * min(props)) if props else None,
            fit_time_sec=row.get("fit_time_sec"),
            tuning_time_sec=row.get("tuning_time_sec"),
            extra_metrics={
                "val_mean_squared_loss": row["val_mean_squared_loss"],
                "prediction_time_sec": row["prediction_time_sec"],
            },
            hyperparameters={
                "batch_size": row["batch_size"],
                "decay": row["decay"],
                "max_epochs": row["max_epochs"],
            },
            source_script="run_emeans_optuna.py",
        )
    tuned_model = tuned.named_steps["emeans"]
    _clustered_rows(train, val, tuned_model, labels).to_csv(
        OUTPUT_DIR / "emeans_optuna_clustered.csv", index=False
    )
    X_train = tuned.named_steps["preprocessor"].transform(train)
    _plot_selected(tuned_model, X_train, X_val, labels, args.seed, OUTPUT_DIR)
    _plot_history(trials, OUTPUT_DIR)
    print(f"Trial {best.number} scored {best.value:.5f} in CV with {best.params}.")
    print(
        comparison[["variant", "n_clusters", "val_silhouette", "val_mean_squared_loss"]].to_string(
            index=False
        )
    )
    print(f"Completed {int(completed.sum())}/{len(trials)} trials in {tuning_time:.2f} seconds.")
    print(f"Saved tuned artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
