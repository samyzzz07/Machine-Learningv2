"""Tune the shared E-means estimator using cross-validation on training bookings."""

from collections.abc import Mapping

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from hotel_booking.clustering.config import SEED
from hotel_booking.clustering.model.emeans_model import EMeans, FeatureMatrix
from hotel_booking.clustering.preprocessing import data_loader

BATCH_SIZES = (None, 64, 128, 256, 512, 1024, 2048)


def build_emeans_pipeline(
    feature_groups: data_loader.FeatureGroups,
    params: Mapping[str, int | float | str | None],
    seed: int,
) -> Pipeline:
    """Pair shared preprocessing with E-means for prediction on loader-engineered rows."""
    return Pipeline(
        [
            ("preprocessor", data_loader.build_preprocessor(feature_groups)),
            ("emeans", _build_model(params, seed)),
        ]
    )


def _build_model(params: Mapping[str, int | float | str | None], seed: int) -> EMeans:
    batch = params.get("batch_size")
    step = params.get("initial_step")
    return EMeans(
        n_clusters=int(params["n_clusters"]),
        batch_size=None if batch is None else int(batch),
        decay=None if step is None else 1.0 - float(step),
        max_epochs=int(params.get("max_epochs", 5)),
        random_state=seed,
    )


def _prepare_folds(
    train: pd.DataFrame,
    feature_groups: data_loader.FeatureGroups,
    cv_splits: int,
    sample_size: int,
    seed: int,
) -> list[tuple[FeatureMatrix, FeatureMatrix, np.ndarray]]:
    folds = []
    splitter = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    sample_rng = np.random.default_rng(seed)
    for fit_rows, score_rows in splitter.split(train):
        fit, score = train.iloc[fit_rows], train.iloc[score_rows]
        if "ADR_clipped" in feature_groups.all_features:
            # Refit the loader's optional outer-training cap inside this fold.
            cap = fit["ADR"].quantile(0.99)
            fit = data_loader.engineer_features(fit, use_adr=True, adr_cap=cap)
            score = data_loader.engineer_features(score, use_adr=True, adr_cap=cap)
        preprocessor = data_loader.build_preprocessor(feature_groups)
        X_fit = preprocessor.fit_transform(fit)
        X_score = preprocessor.transform(score)
        sample = np.sort(
            sample_rng.choice(len(score), size=min(sample_size, len(score)), replace=False)
        )
        folds.append((X_fit, X_score, sample))
    return folds


def tune_emeans_with_optuna(
    train: pd.DataFrame,
    feature_groups: data_loader.FeatureGroups,
    *,
    n_trials: int = 50,
    cv_splits: int = 3,
    k_min: int = 2,
    k_max: int = 10,
    baseline_k: int = 6,
    silhouette_sample_size: int = 2000,
    seed: int = SEED,
) -> optuna.Study:
    """Maximize mean held-out fold silhouette with fixed folds and score samples."""
    if n_trials < 1 or silhouette_sample_size < 3:
        raise ValueError("Use at least one trial and three silhouette sample rows.")
    if not 2 <= cv_splits <= len(train):
        raise ValueError("CV splits must be between two and the number of training rows.")
    smallest_score_fold = len(train) // cv_splits
    if not 2 <= k_min <= k_max < min(smallest_score_fold, silhouette_sample_size):
        raise ValueError("Cluster bounds must allow silhouette on every scoring fold and sample.")
    folds = _prepare_folds(train, feature_groups, cv_splits, silhouette_sample_size, seed)

    def objective(trial: optuna.Trial) -> float:
        k = trial.suggest_int("n_clusters", k_min, k_max)
        params = {
            "n_clusters": k,
            "batch_size": trial.suggest_categorical("batch_size", BATCH_SIZES),
            "max_epochs": trial.suggest_int("max_epochs", 3, 12),
        }
        if trial.suggest_categorical("decay_mode", ("auto", "manual")) == "manual":
            params["initial_step"] = trial.suggest_float("initial_step", 0.005, 1.0, log=True)

        scores = []
        for fold, (X_fit, X_score, sample) in enumerate(folds):
            model = _build_model(params, seed).fit(X_fit)
            labels = model.predict(X_score)
            trial.set_user_attr(f"fold_{fold}_batch_size", model.batch_size_)
            trial.set_user_attr(f"fold_{fold}_decay", model.decay_)
            if np.unique(model.labels_).size != k or np.unique(labels).size != k:
                trial.set_user_attr("prune_reason", f"Empty cluster in fold {fold}")
                raise optuna.TrialPruned()
            sampled_labels = labels[sample]
            if np.unique(sampled_labels).size != k:
                trial.set_user_attr("prune_reason", f"Missing cluster in fold {fold} sample")
                raise optuna.TrialPruned()
            score = float(silhouette_score(X_score[sample], sampled_labels))
            scores.append(score)
            trial.set_user_attr(f"fold_{fold}_silhouette", score)
        trial.set_user_attr("cv_silhouette_std", float(np.std(scores)))
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    # Anchor the study with the original recipe when its k is in range.
    if k_min <= baseline_k <= k_max:
        study.enqueue_trial(
            {"n_clusters": baseline_k, "batch_size": None, "max_epochs": 5, "decay_mode": "auto"}
        )
    study.optimize(objective, n_trials=n_trials)
    return study
