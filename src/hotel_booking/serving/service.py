"""Unified serving entry point for discovery, schema lookup, inference and logging.

``InferenceService`` is the single boundary between the Streamlit UI (and tests)
and the saved classification, clustering, and regression models.
"""

from __future__ import annotations

import csv
import json
import math
import time
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hotel_booking.serving.discovery import (
    build_demo_reports_bundle,
    discover_artifacts,
    load_reports_bundle,
)
from hotel_booking.serving.loader import (
    LoadedModel,
    ModelLoadError,
    _ClassificationDictAdapter,
    _ClassificationStackAdapter,
    _ClusteringArtifactAdapter,
    _RegressionV2Adapter,
    load_model,
    merge_schemas,
    prepare_inference_frame,
)
from hotel_booking.serving.schemas import (
    PRIMARY_METRIC_BY_TASK,
    InputSchema,
    ModelArtifact,
    PredictionResult,
    build_reference_schema,
)


class InputValidationError(ValueError):
    """Raised when a booking payload fails schema validation."""

    def __init__(self, errors: Sequence[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = list(errors)


# ---------------------------------------------------------------------------
# Probability & ensemble-uncertainty helpers
# ---------------------------------------------------------------------------


def positive_proba(estimator: Any, X: Any) -> np.ndarray:
    """Return P(class=1) for probability-based classifiers."""
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X), dtype="float64")
        if proba.ndim == 1:
            return proba
        return proba[:, 1] if proba.shape[1] == 2 else proba[:, -1]
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype="float64")
        return 1.0 / (1.0 + np.exp(-scores))
    return np.asarray(estimator.predict(X), dtype="float64")


def _members(final: Any) -> list[Any]:
    members = getattr(final, "estimators_", None)
    if not isinstance(members, (list, tuple, np.ndarray)) or len(members) < 2:
        return []
    out = []
    for member in members:
        est = member[1] if isinstance(member, tuple) else member
        if est is not None and not isinstance(est, str) and hasattr(est, "predict"):
            out.append(est)
    return out


def compute_uncertainty(estimator: Any, X: Any, task: str) -> dict[str, float] | None:
    """Spread across ensemble members or trees for one booking, if available."""
    try:
        if isinstance(estimator, _RegressionV2Adapter):
            parts = estimator.predict_components(X)
            if parts and len(parts) >= 2:
                vals = np.asarray([float(v[0]) for v in parts.values()], dtype="float64")
                return {
                    "std": float(vals.std(ddof=1)),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "p10": float(np.percentile(vals, 10)),
                    "p90": float(np.percentile(vals, 90)),
                    "n_members": float(vals.size),
                }
            return None

        if isinstance(estimator, _ClassificationStackAdapter):
            member_scores = estimator.predict_member_scores(X)
            # Only probability members are directly comparable on [0, 1].
            probs = [v for k, v in member_scores.items() if "svm" not in k.lower() and 0.0 <= v <= 1.0]
            if len(probs) >= 2:
                arr = np.asarray(probs, dtype="float64")
                return {
                    "std": float(arr.std(ddof=1)),
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "p10": float(np.percentile(arr, 10)),
                    "p90": float(np.percentile(arr, 90)),
                    "n_members": float(arr.size),
                }
            return None

        if isinstance(estimator, _ClassificationDictAdapter):
            return None

        final, Xt = estimator, X
        if hasattr(estimator, "steps") and len(estimator.steps) > 1:
            final = estimator.steps[-1][1]
            Xt = estimator[:-1].transform(X)
        members = _members(final)
        if not members:
            return None
        is_trees = type(members[0]).__name__.startswith(("DecisionTree", "ExtraTree"))
        member_input = Xt
        if is_trees:
            from scipy import sparse

            member_input = Xt.tocsr() if sparse.issparse(Xt) else np.asarray(Xt, dtype="float64")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if task == "classification":
                values = [float(positive_proba(m, member_input)[0]) for m in members]
            else:
                values = [float(np.asarray(m.predict(member_input)).ravel()[0]) for m in members]
        arr = np.asarray([v for v in values if math.isfinite(v)], dtype="float64")
        if arr.size < 2:
            return None
        return {
            "std": float(arr.std(ddof=1)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
            "n_members": float(arr.size),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Demo predictors (used only when no saved artifact exists or demo preview is on)
# ---------------------------------------------------------------------------

DEMO_MODELS: dict[str, list[tuple[str, str, float]]] = {
    "regression": [
        ("V2FinalEnsemble (HGBR+CB+LGBM)", "ensemble", 1.00),
        ("HistGradientBoosting (Tuned)", "optimized", 0.98),
        ("CatBoost (Tuned)", "optimized", 1.02),
        ("LightGBM (Tuned)", "optimized", 0.99),
    ],
    "classification": [
        ("Exp 10 - Enhanced All Five", "ensemble", 1.00),
        ("HGB (Tuned)", "optimized", 0.97),
        ("RF (Tuned)", "optimized", 1.03),
    ],
    "clustering": [
        ("GMM (Optuna 4D)", "optimized", 1.00),
        ("K-Means (Optuna 4D)", "optimized", 1.00),
    ],
}


def demo_artifacts(task: str | None = None) -> list[ModelArtifact]:
    artifacts: list[ModelArtifact] = []
    summaries = build_demo_reports_bundle()["summaries"]
    for name, models in DEMO_MODELS.items():
        if task and name != task:
            continue
        ranked = {(r.model_name, r.stage): r for r in summaries[name].itertuples()}
        for idx, (model, stage, _) in enumerate(models, start=1):
            row = ranked.get((model, stage))
            artifacts.append(
                ModelArtifact(
                    model_id=f"{name}/{model}/{stage}",
                    task=name,
                    model_name=model,
                    stage=stage,
                    path=Path("(demo)"),
                    source="demo",
                    rank=row.rank if row is not None else idx,
                    primary_metric_name=PRIMARY_METRIC_BY_TASK[name],
                    primary_metric_cv=row.primary_value if row is not None else None,
                    primary_metric_holdout=row.holdout_value if row is not None else None,
                    decision_threshold=0.50 if name == "classification" else None,
                    extra_metadata={"is_demo": True, "score_kind": "probability" if name == "classification" else "value"},
                )
            )
    return artifacts


def predict_demo(artifact: ModelArtifact, payload: Mapping[str, Any]) -> PredictionResult:
    """Transparent heuristic used only when no real artifact exists (badged as demo)."""
    scale = next(
        (s for m, _, s in DEMO_MODELS.get(artifact.task, []) if m == artifact.model_name),
        1.0,
    )

    def num(key: str, default: float = 0.0) -> float:
        try:
            return float(payload.get(key) if payload.get(key) is not None else default)
        except (TypeError, ValueError):
            return default

    if artifact.task == "classification":
        logit = (
            -1.2
            + 0.006 * num("LeadTime")
            + 2.5 * (payload.get("DepositType") == "Non Refund")
            + 0.6 * num("PreviousCancellations")
            - 0.5 * num("TotalOfSpecialRequests")
            - 0.6 * num("IsRepeatedGuest")
        ) * scale
        prob = float(1.0 / (1.0 + math.exp(-logit)))
        threshold = artifact.decision_threshold if artifact.decision_threshold is not None else 0.5
        label = int(prob >= threshold)
        return PredictionResult(
            model_id=artifact.model_id,
            model_name=artifact.model_name,
            stage=artifact.stage,
            task=artifact.task,
            prediction=label,
            prediction_label="Canceled (1)" if label else "Not Canceled (0)",
            probability=prob,
            probabilities={"0": 1.0 - prob, "1": prob},
            decision_threshold=threshold,
            score_kind="probability",
            latency_ms=0.1,
            artifact_path="(demo)",
            metadata={"is_demo": True},
        )

    if artifact.task == "clustering":
        lead = num("LeadTime", 45)
        req = num("TotalOfSpecialRequests", 0)
        wknd = num("StaysInWeekendNights", 0)
        if lead > 90 and req == 0:
            seg, persona = 0, "High-Risk Advance Planner"
        elif req > 0:
            seg, persona = 2, "Engaged Special-Request Guest"
        elif wknd > 0:
            seg, persona = 1, "Short Weekend Leisure"
        else:
            seg, persona = 3, "Last-Minute Weekday Stay"
        return PredictionResult(
            model_id=artifact.model_id,
            model_name=artifact.model_name,
            stage=artifact.stage,
            task=artifact.task,
            prediction=seg,
            prediction_label=f"Segment {seg} · {persona}",
            score_kind="cluster",
            latency_ms=0.1,
            artifact_path="(demo)",
            metadata={"is_demo": True, "persona": persona},
        )

    # Regression ADR heuristic (honoring zero-ADR business rule)
    total_nights = num("StaysInWeekendNights", 0) + num("StaysInWeekNights", 0)
    if str(payload.get("MarketSegment") or "") == "Complementary" or total_nights <= 0:
        adr = 0.0
    else:
        month = str(payload.get("ArrivalDateMonth") or "July")
        peak = 1.25 if month in {"July", "August"} else 1.1 if month in {"May", "June"} else 0.92
        room = {"A": 1.0, "B": 1.05, "D": 1.22, "E": 1.38, "F": 1.6, "G": 1.85}.get(
            str(payload.get("ReservedRoomType") or "A"),
            1.1,
        )
        adr = max(
            0.0,
            (
                64.0 * peak * room
                + 9.0 * num("Children")
                + 4.5 * num("Adults")
                - 0.03 * num("LeadTime")
                + 3.0 * num("TotalOfSpecialRequests")
            )
            * scale,
        )
    return PredictionResult(
        model_id=artifact.model_id,
        model_name=artifact.model_name,
        stage=artifact.stage,
        task=artifact.task,
        prediction=round(adr, 2),
        prediction_label=f"€{adr:.2f} ADR",
        score_kind="value",
        uncertainty={
            "min": round(adr * 0.92, 2),
            "max": round(adr * 1.08, 2),
            "std": round(adr * 0.04, 2),
            "n_members": 3.0,
        },
        latency_ms=0.1,
        artifact_path="(demo)",
        metadata={"is_demo": True},
    )


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class InferenceService:
    """Discover, cache, validate and score models for the Streamlit workbench."""

    def __init__(
        self,
        artifact_dirs: Sequence[str | Path] | None = None,
        report_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        *,
        demo: bool = False,
    ) -> None:
        self.artifact_dirs = list(artifact_dirs) if artifact_dirs else None
        self.report_dir = report_dir
        self.output_dir = output_dir
        self.demo = demo
        self._cache: dict[tuple[str, int], LoadedModel] = {}
        self._artifacts: list[ModelArtifact] | None = None

    def refresh(self) -> None:
        self._artifacts = None
        self._cache.clear()

    def list_artifacts(self, task: str | None = None) -> list[ModelArtifact]:
        if self.demo:
            return demo_artifacts(task)
        if self._artifacts is None:
            self._artifacts = discover_artifacts(
                self.artifact_dirs, report_dir=self.report_dir, output_dir=self.output_dir
            )
        return [a for a in self._artifacts if task is None or a.task == task]

    def available_tasks(self) -> list[str]:
        return list(dict.fromkeys(a.task for a in self.list_artifacts()))

    def get_artifact(
        self, model_ref: str | ModelArtifact, task: str | None = None
    ) -> ModelArtifact:
        """Resolve ``model_id``, ``raw_model_id``, model name, filename, or path."""
        if isinstance(model_ref, ModelArtifact):
            return model_ref
        ref = model_ref.strip()
        artifacts = self.list_artifacts(task)
        for artifact in artifacts:
            if ref in {
                artifact.model_id,
                str(artifact.path),
                artifact.extra_metadata.get("raw_model_id"),
            }:
                return artifact
        lowered = ref.lower()
        if lowered.endswith("/tuned"):
            lowered = lowered[:-6] + "/optimized"
        matches = [
            a
            for a in artifacts
            if lowered
            in {
                a.model_id.lower(),
                a.model_name.lower(),
                f"{a.model_name}/{a.stage}".lower(),
                a.path.name.lower(),
                a.path.stem.lower(),
                str(a.extra_metadata.get("raw_model_id", "")).lower(),
            }
        ]
        if matches:
            return matches[0]
        if not self.demo and Path(ref).expanduser().is_file():
            from hotel_booking.serving.discovery import parse_artifact_filename

            path = Path(ref).expanduser().resolve()
            parsed_task, name, stage = parse_artifact_filename(path)
            return ModelArtifact(
                model_id=f"{parsed_task or task or 'regression'}/{name}/{stage}",
                task=parsed_task or task or "regression",
                model_name=name,
                stage=stage,
                path=path,
                source=str(path.parent),
            )
        known = ", ".join(a.model_id for a in artifacts[:12]) or "none"
        raise KeyError(f"Unknown model {model_ref!r}. Known models: {known}")

    def load(self, model_ref: str | ModelArtifact) -> LoadedModel:
        artifact = self.get_artifact(model_ref)
        if artifact.is_demo:
            raise ModelLoadError("Demo models have no local binary artifact to load.")
        key = (str(artifact.path), artifact.path.stat().st_mtime_ns)
        if key not in self._cache:
            self._cache[key] = load_model(artifact)
        return self._cache[key]

    def get_schema(self, model_ref: str | ModelArtifact) -> InputSchema:
        artifact = self.get_artifact(model_ref)
        if artifact.is_demo:
            return build_reference_schema(artifact.task, artifact.model_id)
        try:
            return self.load(artifact).schema
        except ModelLoadError:
            # Allow the UI to still render the form while showing the model-load error on score.
            return build_reference_schema(artifact.task, artifact.model_id)

    def get_shared_schema(self, model_refs: Sequence[str | ModelArtifact]) -> InputSchema:
        schemas = [self.get_schema(ref) for ref in model_refs]
        tasks = {s.task for s in schemas}
        if len(tasks) > 1:
            raise ValueError(f"Cannot compare models from different tasks: {sorted(tasks)}")
        return merge_schemas(schemas, model_id="compare:" + ",".join(s.model_id for s in schemas))

    def reports(self) -> dict[str, Any]:
        if self.demo:
            return build_demo_reports_bundle()
        bundle = load_reports_bundle(self.report_dir, self.output_dir)
        return bundle if bundle["has_real_reports"] else build_demo_reports_bundle()

    def predict(
        self,
        model_ref: str | ModelArtifact,
        payload: Mapping[str, Any],
        *,
        threshold: float | None = None,
        validate: bool = True,
    ) -> PredictionResult:
        artifact = self.get_artifact(model_ref)
        if artifact.is_demo:
            schema = build_reference_schema(artifact.task, artifact.model_id)
            clean, errors = schema.validate_payload(_subset(payload, schema))
            if errors and validate:
                raise InputValidationError(errors)
            if threshold is not None:
                artifact = replace(artifact, decision_threshold=threshold)
            return predict_demo(artifact, clean)

        loaded = self.load(artifact)
        schema = loaded.schema
        clean = dict(payload)
        if validate:
            clean, errors = schema.validate_payload(_subset(payload, schema))
            if errors:
                raise InputValidationError(errors)
        frame = prepare_inference_frame(clean, schema)
        estimator = loaded.estimator

        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if artifact.task == "classification":
                if loaded.score_kind == "decision_score":
                    raw_score = float(estimator.score(frame)[0])
                    prob = None
                else:
                    raw_score = None
                    prob = float(positive_proba(estimator, frame)[0])
            elif artifact.task == "clustering":
                cluster = int(np.asarray(estimator.predict(frame)).ravel()[0])
                cluster_probs = None
                if isinstance(estimator, _ClusteringArtifactAdapter) and estimator.supports_proba:
                    probs_arr = np.asarray(estimator.predict_proba(frame)[0], dtype="float64")
                    cluster_probs = {
                        f"Segment {idx}": float(p) for idx, p in enumerate(probs_arr)
                    }
            else:
                raw_value = float(np.asarray(estimator.predict(frame)).ravel()[0])
        latency_ms = (time.perf_counter() - started) * 1000.0

        metadata: dict[str, Any] = {
            "rank": artifact.rank,
            "source": artifact.source,
            "primary_metric_name": artifact.primary_metric_name,
            "primary_metric_cv": artifact.primary_metric_cv,
            "primary_metric_holdout": artifact.primary_metric_holdout,
            "run_id": artifact.run_id,
            "raw_model_id": artifact.extra_metadata.get("raw_model_id"),
            "warnings": list(loaded.warnings),
            "is_demo": False,
        }
        uncertainty = compute_uncertainty(estimator, frame, artifact.task)
        common = dict(
            model_id=artifact.model_id,
            model_name=artifact.model_name,
            stage=artifact.stage,
            task=artifact.task,
            uncertainty=uncertainty,
            latency_ms=round(latency_ms, 3),
            artifact_path=str(artifact.path),
            metadata=metadata,
        )

        if artifact.task == "classification":
            if loaded.score_kind == "decision_score":
                assert raw_score is not None
                cut = 0.0
                label = int(raw_score >= cut)
                return PredictionResult(
                    prediction=label,
                    prediction_label="Canceled (1)" if label else "Not Canceled (0)",
                    probability=None,
                    probabilities=None,
                    decision_threshold=cut,
                    score_kind="decision_score",
                    decision_score=raw_score,
                    **common,
                )
            assert prob is not None
            cut = threshold if threshold is not None else (artifact.decision_threshold or 0.5)
            label = int(prob >= cut)
            if isinstance(estimator, _ClassificationStackAdapter):
                metadata["member_scores"] = estimator.predict_member_scores(frame)
            return PredictionResult(
                prediction=label,
                prediction_label="Canceled (1)" if label else "Not Canceled (0)",
                probability=prob,
                probabilities={"0": 1.0 - prob, "1": prob},
                decision_threshold=float(cut),
                score_kind="probability",
                **common,
            )

        if artifact.task == "clustering":
            persona_info = loaded.persona_map.get(cluster)
            if persona_info:
                metadata["persona"] = persona_info.get("persona")
                metadata["strategy"] = persona_info.get("strategy")
                metadata["cancel_rate_pct"] = persona_info.get("cancel_rate_pct")
                metadata["adr_mean"] = persona_info.get("adr_mean")
                label_text = f"Segment {cluster} · {persona_info['persona']}"
            else:
                label_text = "Noise (-1)" if cluster == -1 else f"Segment {cluster}"
            top_prob = max(cluster_probs.values()) if cluster_probs else None
            return PredictionResult(
                prediction=cluster,
                prediction_label=label_text,
                probability=top_prob,
                probabilities=cluster_probs,
                score_kind="cluster",
                **common,
            )

        return PredictionResult(
            prediction=raw_value,
            prediction_label=f"€{raw_value:.2f} ADR",
            score_kind="value",
            **common,
        )

    def compare(
        self,
        model_refs: Sequence[str | ModelArtifact],
        payload: Mapping[str, Any],
        *,
        threshold: float | None = None,
    ) -> list[PredictionResult]:
        """Score one booking payload across multiple models; failures are captured per model."""
        results: list[PredictionResult] = []
        for ref in model_refs:
            artifact = self.get_artifact(ref)
            try:
                results.append(self.predict(artifact, payload, threshold=threshold))
            except (ModelLoadError, InputValidationError, ValueError, KeyError) as exc:
                results.append(
                    PredictionResult(
                        model_id=artifact.model_id,
                        model_name=artifact.model_name,
                        stage=artifact.stage,
                        task=artifact.task,
                        prediction=None,
                        prediction_label="error",
                        artifact_path=str(artifact.path),
                        error=str(exc),
                    )
                )
        return results

    @staticmethod
    def append_prediction_log(
        log_path: str | Path,
        payload: Mapping[str, Any],
        results: Sequence[PredictionResult],
    ) -> Path:
        """Append one record per prediction to a ``.jsonl`` (default) or ``.csv`` file."""
        path = Path(log_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        records = [
            {
                "timestamp": stamp,
                "model_id": r.model_id,
                "task": r.task,
                "prediction": r.prediction,
                "prediction_label": r.prediction_label,
                "score_kind": r.score_kind,
                "probability": r.probability,
                "decision_score": r.decision_score,
                "decision_threshold": r.decision_threshold,
                "latency_ms": r.latency_ms,
                "error": r.error,
                "is_demo": bool(r.metadata.get("is_demo")),
                "input": dict(payload),
            }
            for r in results
        ]
        if path.suffix.lower() == ".csv":
            new_file = not path.is_file() or path.stat().st_size == 0
            fields = [k for k in records[0] if k != "input"] + ["input_json"] if records else []
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                if new_file:
                    writer.writeheader()
                for record in records:
                    row = {k: v for k, v in record.items() if k != "input"}
                    row["input_json"] = json.dumps(record["input"], default=str)
                    writer.writerow(row)
        else:
            with path.open("a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, default=str) + "\n")
        return path


def _subset(payload: Mapping[str, Any], schema: InputSchema) -> dict[str, Any]:
    allowed = set(schema.feature_names) | set(schema.hidden_optional_features)
    return {k: v for k, v in payload.items() if k in allowed}


def summarize_results(results: Sequence[PredictionResult]) -> dict[str, Any]:
    """Consensus summary across multiple model results."""
    good = [r for r in results if r.ok and r.prediction is not None]
    if not good:
        return {"n_models": 0}
    task = good[0].task
    if task == "classification":
        probs = [r.probability for r in good if r.probability is not None]
        votes = [int(r.prediction) for r in good]
        positive = sum(votes)
        return {
            "n_models": len(good),
            "votes_canceled": positive,
            "majority_label": "Canceled (1)" if positive * 2 > len(votes) else "Not Canceled (0)",
            "mean_probability": float(np.mean(probs)) if probs else None,
            "probability_spread": float(np.ptp(probs)) if probs else None,
        }
    if task == "clustering":
        def _profile_name(result: PredictionResult) -> str:
            persona = result.metadata.get("persona")
            if persona and str(persona).strip():
                return str(persona).strip()
            label = (result.prediction_label or "").strip()
            if " · " in label:
                return label.split(" · ", 1)[1].strip()
            seg_id = int(result.prediction)
            return "Noise (-1)" if seg_id == -1 else f"Segment {seg_id}"

        profiles = [_profile_name(r) for r in good]
        norm_keys = [" ".join(p.split()).lower() for p in profiles]
        canonical_by_key: dict[str, str] = {}
        for key, display in zip(norm_keys, profiles, strict=True):
            canonical_by_key.setdefault(key, display)

        top_key, top_count = Counter(norm_keys).most_common(1)[0]
        top_profile = canonical_by_key[top_key]
        top_seg = next(
            int(r.prediction)
            for r, key in zip(good, norm_keys, strict=True)
            if key == top_key
        )
        n_distinct = len(set(norm_keys))
        return {
            "n_models": len(good),
            "modal_profile": top_profile,
            "modal_segment": top_seg,
            "modal_count": top_count,
            "unique_profiles": n_distinct,
            "unique_segments": n_distinct,
        }
    values = np.asarray([float(r.prediction) for r in good], dtype="float64")
    return {
        "n_models": len(good),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "spread": float(np.ptp(values)),
    }
