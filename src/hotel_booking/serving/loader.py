"""Load fitted models across classification, clustering and regression tasks.

Wraps each repository artifact format behind a consistent inference adapter so
``InferenceService`` and the Streamlit UI never duplicate preprocessing or
touch ``joblib`` directly.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hotel_booking.data.load import MISSING_TOKENS
from hotel_booking.serving.schemas import (
    CLASSIFICATION_FEATURES,
    CLUSTERING_FEATURES,
    HIDDEN_OPTIONAL_FEATURES,
    INTERNAL_CATEGORY_SENTINELS,
    MONTHS,
    REGRESSION_FEATURES,
    InputSchema,
    ModelArtifact,
    build_reference_schema,
    spec_from_hints,
)
from hotel_booking.utils.paths import PROJECT_ROOT

_MONTH_LOOKUP = {name.lower(): idx for idx, name in enumerate(MONTHS, start=1)}
_CLS_ENGINEERED = frozenset(
    {
        "has_agent",
        "total_guests",
        "total_nights",
        "has_children",
        "is_prev_canceller",
        "arrival_days",
    }
)


class ModelLoadError(RuntimeError):
    """A model file exists but cannot be served; message explains why and what to do."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message if not hint else f"{message}\n  Hint: {hint}")
        self.reason = message
        self.hint = hint


@dataclass
class LoadedModel:
    artifact: ModelArtifact
    estimator: Any
    schema: InputSchema
    warnings: list[str] = field(default_factory=list)
    score_kind: str = "value"
    persona_map: dict[int, dict[str, Any]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Date & feature helpers
# ---------------------------------------------------------------------------


def _build_date_series(df: pd.DataFrame) -> pd.Series:
    if "date" in df.columns and df["date"].notna().all():
        return pd.to_datetime(df["date"], errors="raise")
    year = pd.to_numeric(df.get("ArrivalDateYear", 2017), errors="raise")
    raw_month = df.get("ArrivalDateMonth", "July")
    if isinstance(raw_month, pd.Series):
        month_text = raw_month.astype(str).str.strip().str.lower()
        month = pd.to_numeric(month_text, errors="coerce").fillna(month_text.map(_MONTH_LOOKUP))
    else:
        month = _MONTH_LOOKUP.get(str(raw_month).strip().lower(), 7)
    day = pd.to_numeric(df.get("ArrivalDateDayOfMonth", 15), errors="raise")
    return pd.to_datetime({"year": year, "month": month, "day": day}, errors="raise")


def _coerce_numeric_agent(series: pd.Series) -> pd.Series:
    cleaned = series.replace("", np.nan)
    numeric = pd.to_numeric(cleaned, errors="coerce").fillna(0)
    return numeric


def _prepare_classification_frame(raw_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    from hotel_booking.classification.preprocessing import preprocess_new_bookings

    df = raw_df.copy()
    if "date" not in df.columns:
        df["date"] = _build_date_series(df)
    if "Agent" in df.columns:
        df["Agent"] = _coerce_numeric_agent(df["Agent"])
    else:
        df["Agent"] = 0
    if "Children" in df.columns:
        df["Children"] = pd.to_numeric(df["Children"], errors="coerce").fillna(0)
    else:
        df["Children"] = 0
    if "Country" in df.columns:
        df["Country"] = df["Country"].replace("", np.nan).fillna("Unknown").astype(str)
    else:
        df["Country"] = "Unknown"

    processed = preprocess_new_bookings(df)
    missing = [col for col in features if col not in processed.columns]
    if missing:
        raise ValueError(f"Missing classification features after preprocessing: {missing}")
    out = processed.loc[:, features].copy()
    for col, fill in (("Children", 0), ("Country", "Unknown"), ("Agent", 0)):
        if col in out.columns:
            out[col] = out[col].fillna(fill)
    return out


# ---------------------------------------------------------------------------
# Adapters for repository-native artifacts
# ---------------------------------------------------------------------------


class _ClassificationDictAdapter:
    """Adapter for individual classification ``.joblib`` bundles from ``export_models.py``."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.pipeline = bundle["pipeline"]
        self.features: list[str] = list(bundle["features"])
        self.score_kind: str = str(bundle.get("score_kind", "probability"))
        self.threshold: float = float(bundle.get("threshold", 0.5))

    def _transform(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        return _prepare_classification_frame(raw_df, self.features)

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        scores = self.score(raw_df)
        return (scores >= self.threshold).astype(int)

    def score(self, raw_df: pd.DataFrame) -> np.ndarray:
        X = self._transform(raw_df)
        if self.score_kind == "decision_score" and hasattr(self.pipeline, "decision_function"):
            return np.asarray(self.pipeline.decision_function(X), dtype="float64").ravel()
        if hasattr(self.pipeline, "predict_proba"):
            proba = np.asarray(self.pipeline.predict_proba(X), dtype="float64")
            return proba[:, 1] if proba.ndim == 2 and proba.shape[1] >= 2 else proba.ravel()
        if hasattr(self.pipeline, "decision_function"):
            return np.asarray(self.pipeline.decision_function(X), dtype="float64").ravel()
        return np.asarray(self.pipeline.predict(X), dtype="float64").ravel()

    def predict_proba(self, raw_df: pd.DataFrame) -> np.ndarray:
        if self.score_kind != "probability":
            raise AttributeError("Decision-score classifier does not expose calibrated probabilities")
        pos = self.score(raw_df)
        return np.column_stack([1.0 - pos, pos])


class _ClassificationStackAdapter:
    """Adapter for ``final_stacking_model.joblib`` (Experiment 10 ensemble)."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.base_models: dict[str, Any] = bundle["base_models"]
        self.meta_model = bundle["meta_model"]
        self.members: list[str] = list(bundle["members"])
        self.features: list[str] = list(bundle["features"])
        self.threshold: float = float(bundle.get("threshold", 0.5))
        self.score_kind = "probability"

    def _member_scores(self, raw_df: pd.DataFrame) -> dict[str, np.ndarray]:
        X = _prepare_classification_frame(raw_df, self.features)
        scores: dict[str, np.ndarray] = {}
        for member in self.members:
            est = self.base_models[member]
            if hasattr(est, "predict_proba"):
                proba = np.asarray(est.predict_proba(X), dtype="float64")
                scores[member] = proba[:, 1] if proba.ndim == 2 else proba.ravel()
            elif hasattr(est, "decision_function"):
                scores[member] = np.asarray(est.decision_function(X), dtype="float64").ravel()
            else:
                scores[member] = np.asarray(est.predict(X), dtype="float64").ravel()
        return scores

    def predict_member_scores(self, raw_df: pd.DataFrame) -> dict[str, float]:
        return {k: float(v[0]) for k, v in self._member_scores(raw_df).items()}

    def predict_proba(self, raw_df: pd.DataFrame) -> np.ndarray:
        member_scores = self._member_scores(raw_df)
        meta_X = pd.DataFrame(member_scores, columns=self.members)
        return np.asarray(self.meta_model.predict_proba(meta_X), dtype="float64")

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(raw_df)[:, 1]
        return (proba >= self.threshold).astype(int)


class _ClusteringArtifactAdapter:
    """Unified adapter for the 13 predictive clustering ``.pkl`` artifacts."""

    def __init__(self, payload: Any, artifact: ModelArtifact) -> None:
        self.artifact = artifact
        self.mode = "pipeline"
        self.pipeline: Any = None
        self.preprocessor: Any = None
        self.pca_model: Any = None
        self.model: Any = None
        self.feature_names: list[str] | None = None
        self.use_adr: bool = False
        self.adr_cap: float | None = None

        if isinstance(payload, dict) and "pipeline" in payload:
            self.mode = "dict_pipeline"
            self.pipeline = payload["pipeline"]
            self.feature_names = list(payload.get("feature_names") or [])
            self.use_adr = bool(payload.get("use_adr", False))
            self.adr_cap = payload.get("adr_cap")
            if not hasattr(self.pipeline, "predict"):
                raise ModelLoadError(
                    f"{artifact.model_name} does not expose a `.predict()` method.",
                    "Select a predictive clustering model such as GMM (Optuna 4D) or K-Means (Optuna 4D).",
                )
        elif isinstance(payload, dict) and "model" in payload:
            self.mode = "dict_model"
            self.model = payload["model"]
            self.preprocessor = payload.get("preprocessor")
            self.pca_model = payload.get("pca_model")
            self.feature_names = list(payload.get("feature_names") or [])
            self.use_adr = bool(payload.get("use_adr", False))
            self.adr_cap = payload.get("adr_cap")
            if not hasattr(self.model, "predict"):
                raise ModelLoadError(
                    f"{artifact.model_name} ({type(self.model).__name__}) is fit-only and cannot score new bookings.",
                    "Select HDBSCAN (Optuna 4D) or HDBSCAN (Continuous FAMD) from the dropdown instead.",
                )
        elif hasattr(payload, "steps") and hasattr(payload, "predict"):
            self.mode = "direct_pipeline"
            self.pipeline = payload
            in_names = getattr(payload, "feature_names_in_", None)
            self.feature_names = [str(c) for c in in_names] if in_names is not None else None
        else:
            raise ModelLoadError(
                f"{artifact.model_name} ({type(payload).__name__}) has no saved preprocessing pipeline.",
                "Select E-Means (Optuna) or E-Means (2D PCA) from the dropdown instead.",
            )

    @property
    def supports_proba(self) -> bool:
        target = self.pipeline if self.pipeline is not None else self.model
        return hasattr(target, "predict_proba")

    def _prepare_matrix(self, raw_df: pd.DataFrame) -> Any:
        from hotel_booking.clustering.preprocessing.data_loader import (
            as_dense_float,
            engineer_features,
        )
        from hotel_booking.clustering.preprocessing.hdbscan_preprocessing import (
            engineer_hdbscan_continuous_features,
        )

        df = raw_df.copy()
        defaults = {
            "StaysInWeekendNights": 1,
            "StaysInWeekNights": 2,
            "Adults": 2,
            "Children": 0,
            "Babies": 0,
            "PreviousCancellations": 0,
            "PreviousBookingsNotCanceled": 0,
            "TotalOfSpecialRequests": 0,
            "LeadTime": 45,
            "MarketSegment": "Online TA",
            "Meal": "BB",
            "ReservedRoomType": "A",
            "CustomerType": "Transient",
            "ADR": 100.0,
        }
        for col, val in defaults.items():
            if col not in df.columns:
                df[col] = val

        fnames = self.feature_names or []
        if "WeekendRatio" in fnames or "RequestsPerNight" in fnames:
            df = engineer_hdbscan_continuous_features(df)
        else:
            df = engineer_features(df, use_adr=self.use_adr, adr_cap=self.adr_cap)

        if self.mode == "direct_pipeline":
            # Ensure every expected column exists for pipelines fitted on a full table.
            if self.feature_names:
                for col in self.feature_names:
                    if col not in df.columns:
                        df[col] = 0
                return df[self.feature_names]
            return df

        selected = df[self.feature_names] if self.feature_names else df
        if self.mode == "dict_pipeline":
            return selected

        X = selected
        if self.preprocessor is not None:
            X = as_dense_float(self.preprocessor.transform(X))
        else:
            X = as_dense_float(X)
        if self.pca_model is not None:
            X = self.pca_model.transform(X)
        return X

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        X = self._prepare_matrix(raw_df)
        if self.pipeline is not None:
            return np.asarray(self.pipeline.predict(X), dtype=int).ravel()
        return np.asarray(self.model.predict(X), dtype=int).ravel()

    def predict_proba(self, raw_df: pd.DataFrame) -> np.ndarray:
        if not self.supports_proba:
            raise AttributeError("Clustering model does not expose segment probabilities")
        X = self._prepare_matrix(raw_df)
        target = self.pipeline if self.pipeline is not None else self.model
        return np.asarray(target.predict_proba(X), dtype="float64")


class _RegressionV2Adapter:
    """Adapter for V2 regression pipelines and ``V2FinalEnsemble`` (15-col schema + zero rule)."""

    def __init__(self, estimator: Any, *, apply_zero_rule: bool = True) -> None:
        self.estimator = estimator
        self.apply_zero_rule = apply_zero_rule

    def _prepare(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        from hotel_booking.regression.preprocessing_v2 import V2_REQUIRED_RAW_COLUMNS

        df = raw_df.copy()
        if "date" not in df.columns:
            df["date"] = _build_date_series(df)
        if "Agent" in df.columns:
            df["Agent"] = _coerce_numeric_agent(df["Agent"])
        # Drop UI date-part columns (ArrivalDateYear/Month/DayOfMonth) so V2 leakage
        # validation receives the exact 15 booking-time columns it expects.
        return df.loc[:, V2_REQUIRED_RAW_COLUMNS].copy()

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        df = self._prepare(raw_df)
        if self.apply_zero_rule:
            from hotel_booking.regression.preprocessing_v2 import predict_adr_with_zero_rule

            return np.asarray(predict_adr_with_zero_rule(df, self.estimator), dtype="float64")
        return np.asarray(self.estimator.predict(df), dtype="float64")

    def predict_components(self, raw_df: pd.DataFrame) -> dict[str, np.ndarray] | None:
        if hasattr(self.estimator, "predict_components"):
            return self.estimator.predict_components(self._prepare(raw_df))
        return None


def _is_v2_regression_estimator(obj: Any) -> bool:
    """Detect ``V2FinalEnsemble`` or any sklearn pipeline using a V2 regression preprocessor."""
    if type(obj).__name__ == "V2FinalEnsemble":
        return True
    for node in _walk(obj):
        cls_name = type(node).__name__
        mod_name = getattr(type(node), "__module__", "")
        if cls_name.startswith("V2") or "regression.preprocessing_v2" in mod_name:
            return True
    return False


# ---------------------------------------------------------------------------
# Unpickling shims & schema extraction
# ---------------------------------------------------------------------------


def _patch_unpickled_estimator(obj: Any) -> Any:
    """Restore compatibility attributes for pipelines pickled on earlier sklearn/repo versions."""
    from sklearn.impute import SimpleImputer

    for node in _walk(obj):
        if isinstance(node, SimpleImputer) and not hasattr(node, "_fill_dtype"):
            stats = getattr(node, "statistics_", None)
            if stats is not None:
                node._fill_dtype = getattr(node, "_fit_dtype", np.asarray(stats).dtype)
        if type(node).__name__ == "FeatureEngineeringTransformer" and not hasattr(
            node, "include_interactions"
        ):
            node.include_interactions = False
    return obj


def _install_xgboost_unpickle_shim() -> None:
    """Fall back to loading the embedded ``Model`` UBJSON payload if cross-OS unserialize fails."""
    try:
        import ctypes

        from xgboost.core import _LIB, Booster, _check_call
    except Exception:
        return
    if getattr(Booster.__setstate__, "_hb_compat_patched", False):
        return

    orig_setstate = Booster.__setstate__
    marker = b"L\x00\x00\x00\x00\x00\x00\x00\x05Model{"

    def _compat_setstate(self: Any, state: dict[str, Any]) -> None:
        try:
            orig_setstate(self, state)
        except Exception:
            buf = state.get("handle")
            if buf is None:
                raise
            raw = bytes(buf)
            idx = raw.find(marker)
            if idx == -1 or not raw.endswith(b"}"):
                raise
            model_ubj = bytearray(raw[idx + len(marker) - 1 : -1])
            handle = ctypes.c_void_p()
            _check_call(_LIB.XGBoosterCreate(None, 0, ctypes.byref(handle)))
            self.handle = handle
            self.load_model(model_ubj)
            for key, value in state.items():
                if key != "handle":
                    setattr(self, key, value)

    _compat_setstate._hb_compat_patched = True  # type: ignore[attr-defined]
    Booster.__setstate__ = _compat_setstate


def _install_sklearn_unpickle_shims() -> None:
    _install_xgboost_unpickle_shim()
    try:
        import sklearn.compose._column_transformer as column_transformer
    except Exception:
        return
    if not hasattr(column_transformer, "_RemainderColsList"):

        class _RemainderColsList(list):  # noqa: N801
            pass

        column_transformer._RemainderColsList = _RemainderColsList


def _children(obj: Any) -> list[Any]:
    found: list[Any] = []
    if hasattr(obj, "steps"):
        found.extend(step for _, step in obj.steps)
    for attr in ("estimators_", "estimators"):
        members = getattr(obj, attr, None)
        if isinstance(members, (list, tuple)):
            for member in members:
                est = member[1] if isinstance(member, tuple) and len(member) >= 2 else member
                if est is not None and not isinstance(est, str):
                    found.append(est)
            if found and attr == "estimators_":
                break
    for attr in ("pipeline", "model", "estimator", "estimator_", "final_estimator_", "stage1_", "stage2_"):
        inner = getattr(obj, attr, None)
        if inner is not None and (hasattr(inner, "fit") or hasattr(inner, "predict")) and not isinstance(inner, type):
            found.append(inner)
    if hasattr(obj, "transformers_"):
        found.extend(t for _, t, _ in obj.transformers_ if hasattr(t, "fit"))
    return found


def _walk(obj: Any, _seen: set[int] | None = None):
    seen = _seen if _seen is not None else set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    yield obj
    for child in _children(obj):
        yield from _walk(child, seen)


def _first_feature_names(estimator: Any) -> list[str] | None:
    """Recursively locate raw ``feature_names_in_`` on pipelines or bare ensembles."""
    names = getattr(estimator, "feature_names_in_", None)
    if names is not None and len(names):
        return [str(n) for n in names]
    if hasattr(estimator, "steps") and estimator.steps:
        first = estimator.steps[0][1]
        names = getattr(first, "feature_names_in_", None)
        if names is not None and len(names):
            return [str(n) for n in names]
    for child in _children(estimator):
        nested = _first_feature_names(child)
        if nested:
            return nested
    return None


def _column_facts(estimator: Any) -> tuple[dict[str, str], dict[str, Any], dict[str, list[str]]]:
    from sklearn.compose import ColumnTransformer

    dtypes: dict[str, str] = {}
    defaults: dict[str, Any] = {}
    categories: dict[str, list[str]] = {}
    for node in _walk(estimator):
        if not isinstance(node, ColumnTransformer) or not hasattr(node, "transformers_"):
            continue
        for name, transformer, cols in node.transformers_:
            if isinstance(transformer, str) or not isinstance(cols, (list, tuple, np.ndarray)):
                continue
            cols = [str(c) for c in cols]
            steps = dict(getattr(transformer, "named_steps", {}) or {})
            imputer = steps.get("imputer")
            onehot = steps.get("onehot") or (
                transformer if type(transformer).__name__ == "OneHotEncoder" else None
            )
            stats = getattr(imputer, "statistics_", None) if imputer is not None else None
            string_stats = stats is not None and any(isinstance(v, str) for v in stats)
            is_cat = (
                name.startswith("cat")
                or onehot is not None
                or string_stats
                or isinstance(getattr(imputer, "fill_value", None), str)
            )
            for col in cols:
                dtypes.setdefault(col, "categorical" if is_cat else "float")
            if stats is not None and len(stats) == len(cols):
                for col, value in zip(cols, stats, strict=True):
                    if isinstance(value, str) and value in INTERNAL_CATEGORY_SENTINELS:
                        continue
                    if isinstance(value, float) and not math.isfinite(value):
                        continue
                    defaults.setdefault(col, value.item() if hasattr(value, "item") else value)
            levels = getattr(onehot, "categories_", None) if onehot is not None else None
            if levels is not None and len(levels) == len(cols):
                for col, values in zip(cols, levels, strict=True):
                    cleaned = [str(v) for v in values if not (isinstance(v, float) and np.isnan(v))]
                    categories.setdefault(col, cleaned)
    return dtypes, defaults, categories


def _load_clustering_personas(artifact: ModelArtifact) -> dict[int, dict[str, Any]]:
    clu_out = PROJECT_ROOT / "src" / "hotel_booking" / "clustering" / "outputs"
    stem = artifact.path.stem.lower()
    candidates: list[Path] = []
    if "2d" in stem:
        if "gmm" in stem:
            candidates.append(clu_out / "gmm_profiling_2d" / "gmm_2d_numeric_profiles.csv")
        elif "kmeans" in stem:
            candidates.append(clu_out / "kmeans_profiling_2d" / "kmeans_2d_numeric_profiles.csv")
        elif "emeans" in stem:
            candidates.append(clu_out / "emeans_profiling_2d" / "emeans_2d_numeric_profiles.csv")
        elif "agglomerative" in stem:
            candidates.append(
                clu_out / "agglomerative_profiling_2d" / "agglomerative_2d_numeric_profiles.csv"
            )
        elif "hdbscan" in stem:
            candidates.append(clu_out / "hdbscan_profiling_2d" / "hdbscan_2d_numeric_profiles.csv")
    elif "gmm" in stem:
        candidates.append(clu_out / "gmm_profiling" / "gmm_numeric_profiles.csv")
    elif "kmeans" in stem:
        candidates.append(clu_out / "kmeans_profiling" / "kmeans_numeric_profiles.csv")
    elif "emeans" in stem:
        candidates.append(clu_out / "emeans_profiling" / "emeans_numeric_profiles.csv")
    elif "agglomerative" in stem:
        candidates.append(clu_out / "agglomerative_profiling" / "agglomerative_numeric_profiles.csv")
    elif "hdbscan_continuous" in stem:
        candidates.append(
            clu_out
            / "hdbscan_profiling"
            / "continuous_famd_pca3"
            / "hdbscan_continuous_famd_pca3_numeric_profiles.csv"
        )
    elif "hdbscan" in stem:
        candidates.append(
            clu_out / "hdbscan_profiling" / "trial_a_4d" / "hdbscan_trial_a_4d_numeric_profiles.csv"
        )

    for path in candidates:
        if not path.is_file():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if "Cluster" not in df.columns:
            continue
        personas: dict[int, dict[str, Any]] = {}
        for row in df.to_dict(orient="records"):
            try:
                cid = int(row["Cluster"])
            except (TypeError, ValueError):
                continue
            personas[cid] = {
                "persona": str(row.get("Persona") or f"Segment {cid}"),
                "share_pct": row.get("share_pct"),
                "cancel_rate_pct": row.get("CancelRate_pct_posthoc"),
                "adr_mean": row.get("ADR_mean_posthoc"),
                "strategy": str(row.get("BusinessStrategy") or ""),
            }
        if personas:
            return personas
    return {}


def extract_schema(estimator: Any, artifact: ModelArtifact | None = None) -> InputSchema:
    """Derive the UI intake ``InputSchema`` from a loaded adapter or sklearn pipeline."""
    task = artifact.task if artifact else "regression"
    model_id = artifact.model_id if artifact else "model"

    if isinstance(estimator, (_ClassificationDictAdapter, _ClassificationStackAdapter)):
        base_cols = [c for c in CLASSIFICATION_FEATURES]
        # Keep any extra raw non-engineered features expected by the model.
        for feat in estimator.features:
            if feat not in _CLS_ENGINEERED and feat not in base_cols:
                base_cols.append(feat)
        dtypes, defaults, categories = _column_facts(
            estimator.pipeline if isinstance(estimator, _ClassificationDictAdapter) else estimator
        )
        features = [
            spec_from_hints(
                name,
                dtype=dtypes.get(name),
                default=defaults.get(name),
                allowed_values=categories.get(name),
            )
            for name in base_cols
        ]
        return InputSchema(
            task="classification",
            model_id=model_id,
            features=features,
            raw_feature_names=base_cols,
        )

    if isinstance(estimator, _ClusteringArtifactAdapter):
        fnames = set(estimator.feature_names or [])
        if "WeekendRatio" in fnames or "RequestsPerNight" in fnames:
            cols = list(CLUSTERING_FEATURES)
        else:
            # 4D Trial A models derive TotalNights, HasWeekend, HasSpecialReq from raw booking fields.
            cols = [
                "LeadTime",
                "StaysInWeekendNights",
                "StaysInWeekNights",
                "Adults",
                "Children",
                "Babies",
                "TotalOfSpecialRequests",
                "PreviousCancellations",
                "PreviousBookingsNotCanceled",
            ]
            if estimator.use_adr:
                cols.append("ADR")
        features = [spec_from_hints(name) for name in cols]
        return InputSchema(
            task="clustering",
            model_id=model_id,
            features=features,
            raw_feature_names=cols,
        )

    if isinstance(estimator, _RegressionV2Adapter):
        cols = list(REGRESSION_FEATURES)
        features = [spec_from_hints(name) for name in cols]
        return InputSchema(
            task="regression",
            model_id=model_id,
            features=features,
            raw_feature_names=cols,
        )

    # Generic sklearn pipeline or bare ensemble
    names = _first_feature_names(estimator)
    raw_names = [str(n) for n in names] if names is not None and len(names) else None
    dtypes, defaults, categories = _column_facts(estimator)
    if not raw_names:
        return build_reference_schema(task, model_id)
    hidden = [n for n in raw_names if n in HIDDEN_OPTIONAL_FEATURES]
    features = [
        spec_from_hints(
            name,
            dtype=dtypes.get(name),
            default=defaults.get(name),
            allowed_values=categories.get(name),
        )
        for name in raw_names
        if name not in hidden
    ]
    return InputSchema(
        task=task,
        model_id=model_id,
        features=features,
        raw_feature_names=list(raw_names),
        hidden_optional_features=hidden,
    )


def merge_schemas(schemas: Sequence[InputSchema], model_id: str = "compare") -> InputSchema:
    """Union of several models' input schemas for multi-model comparison."""
    if not schemas:
        raise ValueError("merge_schemas needs at least one schema")
    features: dict[str, Any] = {}
    raw: list[str] = []
    hidden: list[str] = []
    for schema in schemas:
        for spec in schema.features:
            if spec.name in features:
                existing = features[spec.name]
                if existing.allowed_values and spec.allowed_values:
                    existing.allowed_values = list(
                        dict.fromkeys([*existing.allowed_values, *spec.allowed_values])
                    )
            else:
                features[spec.name] = spec
        raw.extend(n for n in schema.raw_feature_names if n not in raw)
        hidden.extend(n for n in schema.hidden_optional_features if n not in hidden)
    hidden = [h for h in hidden if h not in features]
    return InputSchema(
        task=schemas[0].task,
        model_id=model_id,
        features=list(features.values()),
        raw_feature_names=raw,
        hidden_optional_features=hidden,
    )


# ---------------------------------------------------------------------------
# Frame preparation
# ---------------------------------------------------------------------------


def prepare_inference_frame(
    payloads: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    schema: InputSchema,
) -> pd.DataFrame:
    """Convert validated booking payload(s) into a typed DataFrame."""
    rows = [payloads] if isinstance(payloads, Mapping) else list(payloads)
    numeric = {spec.name for spec in schema.features if spec.is_numeric}
    data: dict[str, list[Any]] = {}
    for name in schema.raw_feature_names:
        values: list[Any] = []
        for row in rows:
            value = row.get(name)
            if isinstance(value, str):
                value = value.strip()
                if value.upper() in MISSING_TOKENS:
                    value = None
            values.append(value)
        if name in numeric:
            data[name] = (
                pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce")
                .astype("float64")
                .tolist()
            )
        else:
            data[name] = [
                np.nan
                if v is None or (isinstance(v, float) and np.isnan(v))
                else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))
                for v in values
            ]
    frame = pd.DataFrame(data, columns=schema.raw_feature_names)
    for name in schema.raw_feature_names:
        if name in numeric:
            frame[name] = frame[name].astype("float64")
        else:
            frame[name] = frame[name].astype("object").where(frame[name].notna(), np.nan)
    return frame


# ---------------------------------------------------------------------------
# Loading & smoke-probing
# ---------------------------------------------------------------------------


def load_model(artifact: ModelArtifact | Path | str, *, probe: bool = True) -> LoadedModel:
    """Load, adapt, introspect and smoke-probe a saved model artifact."""
    import joblib
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning

    if not isinstance(artifact, ModelArtifact):
        from hotel_booking.serving.discovery import parse_artifact_filename

        path = Path(artifact)
        task, name, stage = parse_artifact_filename(path)
        artifact = ModelArtifact(
            model_id=f"{task or 'regression'}/{name}/{stage}",
            task=task or "regression",
            model_name=name,
            stage=stage,
            path=path,
            source=str(path.parent),
        )
    path = artifact.path
    if not path.is_file():
        raise ModelLoadError(f"Artifact not found: {path}", "Check the artifact directory.")

    notes: list[str] = []
    _install_sklearn_unpickle_shims()
    sklearn.set_config(enable_metadata_routing=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        try:
            raw_obj = joblib.load(path)
        except ModuleNotFoundError as exc:
            missing_mod = getattr(exc, "name", str(exc))
            if "torch" in str(missing_mod).lower():
                raise ModelLoadError(
                    f"{artifact.model_name} requires PyTorch (`torch`), which is not installed in this Python environment.",
                    "Install PyTorch (`pip install torch`) or select one of the ready-to-run scikit-learn classifiers (HGB, RF, LR, SVM) from the dropdown.",
                ) from exc
            if "catboost" in str(missing_mod).lower():
                raise ModelLoadError(
                    f"{artifact.model_name} requires CatBoost (`catboost`), which is not installed in this Python 3.15 environment.",
                    "Select HistGradientBoosting (Tuned) or LightGBM (Tuned) from the dropdown, or run the workbench in a Python 3.13/3.14 environment with CatBoost.",
                ) from exc
            raise ModelLoadError(
                f"Could not unpickle {path.name}: missing dependency `{missing_mod}`.",
                f"Install `{missing_mod}` in the active environment and reload.",
            ) from exc
        except Exception as exc:
            raise ModelLoadError(
                f"Could not unpickle {path.name}: {type(exc).__name__}: {exc}",
                "Verify the artifact matches your Python/scikit-learn environment.",
            ) from exc

    if any(issubclass(w.category, InconsistentVersionWarning) for w in caught):
        notes.append("Saved with a different scikit-learn version; predictions may differ slightly.")

    score_kind = "value"
    persona_map: dict[int, dict[str, Any]] = {}

    # Adapt repository-specific serialized objects
    if artifact.task == "classification" and isinstance(raw_obj, dict):
        if "base_models" in raw_obj and "meta_model" in raw_obj:
            estimator: Any = _ClassificationStackAdapter(raw_obj)
            score_kind = "probability"
        elif "pipeline" in raw_obj and "features" in raw_obj:
            estimator = _ClassificationDictAdapter(raw_obj)
            score_kind = estimator.score_kind
        else:
            raise ModelLoadError(f"Unrecognised classification bundle keys in {path.name}.")
    elif artifact.task == "clustering":
        estimator = _ClusteringArtifactAdapter(raw_obj, artifact)
        score_kind = "cluster"
        persona_map = _load_clustering_personas(artifact)
    elif artifact.task == "regression":
        if isinstance(raw_obj, dict) and ("pipeline" in raw_obj or "model" in raw_obj):
            inner = raw_obj.get("pipeline") or raw_obj.get("model")
        else:
            inner = raw_obj
        if _is_v2_regression_estimator(inner):
            estimator = _RegressionV2Adapter(inner, apply_zero_rule=True)
        elif hasattr(inner, "predict"):
            estimator = inner
        else:
            raise ModelLoadError(f"{path.name} does not contain a predictive regression model.")
        score_kind = "value"
    else:
        if not hasattr(raw_obj, "predict"):
            raise ModelLoadError(f"{path.name} does not contain a predictive model.")
        estimator = raw_obj
        score_kind = "probability" if artifact.task == "classification" else "value"

    _patch_unpickled_estimator(estimator)
    schema = extract_schema(estimator, artifact)
    loaded = LoadedModel(
        artifact=artifact,
        estimator=estimator,
        schema=schema,
        warnings=notes,
        score_kind=score_kind,
        persona_map=persona_map,
    )

    if probe:
        frame = prepare_inference_frame(schema.default_payload(), schema)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator.predict(frame)
        except Exception as exc:
            raise ModelLoadError(
                f"{artifact.model_id} failed its inference dry-probe ({type(exc).__name__}: {exc}).",
                "Verify that its expected preprocessing matches the active codebase.",
            ) from exc
    return loaded
