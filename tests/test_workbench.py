"""Tests for the workbench serving layer, model discovery, live inference and reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hotel_booking.serving import (
    InferenceService,
    ModelLoadError,
    build_reference_schema,
    demo_artifacts,
    summarize_results,
)
from hotel_booking.utils.paths import PROJECT_ROOT


def _sample_booking(task: str) -> dict:
    schema = build_reference_schema(task)
    return next(iter(schema.sample_presets().values()))


def test_schema_validation_rejects_impossible_calendar_date() -> None:
    schema = build_reference_schema("classification")
    payload = _sample_booking("classification")
    payload["ArrivalDateYear"] = 2017
    payload["ArrivalDateMonth"] = "February"
    payload["ArrivalDateDayOfMonth"] = 30
    _, errors = schema.validate_payload(payload)
    assert any("February" in err for err in errors)


def test_demo_inference_and_logging(tmp_path: Path) -> None:
    service = InferenceService(demo=True)
    arts = service.list_artifacts("regression")
    assert len(arts) >= 3

    payload = _sample_booking("regression")
    results = service.compare(arts[:3], payload)
    assert all(r.ok for r in results)
    summary = summarize_results(results)
    assert summary["n_models"] == 3
    assert summary["mean"] > 0

    # Zero-ADR rule check in demo regression
    comp = dict(payload)
    comp["MarketSegment"] = "Complementary"
    zero_res = service.predict(arts[0], comp)
    assert zero_res.prediction == 0.0

    jsonl = service.append_prediction_log(tmp_path / "log.jsonl", payload, results)
    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["is_demo"] is True

    csv_log = service.append_prediction_log(tmp_path / "log.csv", payload, results)
    assert csv_log.is_file() and csv_log.stat().st_size > 0


def test_curated_reports_bundle_loads_generated_files() -> None:
    service = InferenceService()
    bundle = service.reports()
    assert bundle["has_real_reports"] is True
    assert bundle["is_demo"] is False
    for task in ("regression", "classification", "clustering"):
        assert task in bundle["summaries"]
        assert not bundle["summaries"][task].empty
    assert "classification_report.md" in bundle["markdown_reports"]
    assert "Exp 10 - Enhanced All Five" in bundle["markdown_reports"]["classification_report.md"]
    assert (PROJECT_ROOT / "docs" / "reports" / "dataset_profile.json").is_file()


def test_classification_local_models_discovery_and_inference() -> None:
    cls_dir = PROJECT_ROOT / "outputs" / "models" / "classification"
    if not cls_dir.is_dir():
        pytest.skip("Local classification .joblib artifacts not installed")

    service = InferenceService()
    artifacts = service.list_artifacts("classification")
    assert len(artifacts) == 36

    payload = _sample_booking("classification")

    # Probability model (HGB Tuned)
    hgb_res = service.predict("tuned/hgb", payload, threshold=0.45)
    assert hgb_res.ok
    assert hgb_res.score_kind == "probability"
    assert hgb_res.probability is not None
    assert 0.0 <= hgb_res.probability <= 1.0
    assert hgb_res.decision_threshold == pytest.approx(0.45)

    # SVM decision-score model must NOT report a probability percentage
    svm_res = service.predict("tuned/svm", payload)
    assert svm_res.ok
    assert svm_res.score_kind == "decision_score"
    assert svm_res.probability is None
    assert svm_res.decision_score is not None
    assert svm_res.decision_threshold == 0.0

    # Multi-model comparison across sklearn models
    comp = service.compare(["tuned/hgb", "tuned/rf", "tuned/lr", "tuned/svm"], payload)
    assert all(r.ok for r in comp)
    summary = summarize_results(comp)
    assert summary["n_models"] == 4


def test_clustering_local_models_discovery_and_inference() -> None:
    clu_dir = PROJECT_ROOT / "outputs" / "models" / "clustering"
    if not clu_dir.is_dir():
        pytest.skip("Local clustering .pkl artifacts not installed")

    service = InferenceService()
    artifacts = service.list_artifacts("clustering")
    assert len(artifacts) == 15

    payload = _sample_booking("clustering")

    # Test representative predictive models across all 5 clustering families
    for stem in (
        "gmm_optuna_model",
        "best_tuned_gmm_model",
        "kmeans_optuna_model",
        "emeans_optuna_model",
        "agglomerative_optuna_model",
        "hdbscan_optuna_model",
        "hdbscan_continuous_optuna_model",
    ):
        res = service.predict(stem, payload)
        assert res.ok, f"{stem} failed: {res.error}"
        assert isinstance(res.prediction, int)
        assert res.score_kind == "cluster"

    # All 5 2D PCA models attach segment persona labels and post-hoc profile metadata
    for stem in (
        "hdbscan_2d_model",
        "kmeans_2d_model",
        "emeans_2d_model",
        "gmm_2d_model",
        "agglomerative_2d_model",
    ):
        res = service.predict(stem, payload)
        assert res.ok, f"{stem} failed: {res.error}"
        assert " · " in res.prediction_label, f"{stem} missing persona label: {res.prediction_label}"
        assert res.metadata.get("persona")
        assert res.metadata.get("adr_mean") is not None
        assert res.metadata.get("cancel_rate_pct") is not None
        assert res.metadata.get("strategy")

    # GMM exposes soft segment probabilities
    gmm_res = service.predict("gmm_optuna_model", payload)
    assert gmm_res.probabilities is not None
    assert sum(gmm_res.probabilities.values()) == pytest.approx(1.0, abs=1e-4)

    # Fit-only HDBSCAN fails gracefully with ModelLoadError
    with pytest.raises(ModelLoadError):
        service.load("best_hdbscan_model")

    # Multi-model clustering comparison: agreement uses segment profile name, not raw cluster ID
    comp = service.compare(["gmm_2d_model", "kmeans_2d_model", "emeans_2d_model"], payload)
    assert all(r.ok for r in comp)
    assert len({r.prediction for r in comp}) > 1  # different numeric cluster IDs across models
    summary = summarize_results(comp)
    assert summary["n_models"] == 3
    assert summary["modal_count"] == 3
    assert summary["unique_profiles"] == 1
    assert summary["modal_profile"] == comp[0].metadata["persona"]


def test_regression_local_models_discovery_and_inference() -> None:
    hgbr_path = PROJECT_ROOT / "outputs" / "models" / "regression" / "hgbr_tuned.joblib"
    if not hgbr_path.is_file():
        pytest.skip("Local regression hgbr_tuned.joblib artifact not installed")

    service = InferenceService()
    artifacts = service.list_artifacts("regression")
    assert len(artifacts) >= 1

    payload = _sample_booking("regression")
    res = service.predict("hgbr_tuned", payload)
    assert res.ok, res.error
    assert isinstance(res.prediction, float)
    assert res.prediction > 0.0

    # Hybrid zero-ADR business rule should route Complementary stays to 0.0
    comp = dict(payload)
    comp["MarketSegment"] = "Complementary"
    zero_res = service.predict("hgbr_tuned", comp)
    assert zero_res.ok
    assert zero_res.prediction == 0.0

    # Appended tuned models from mlartifacts (LinearSVR & HuberRegressor) + multi-model compare
    if (PROJECT_ROOT / "outputs" / "models" / "regression" / "regression_LinearSVR_tuned.joblib").is_file():
        shared = service.get_shared_schema(
            ["hgbr_tuned", "regression_LinearSVR_tuned", "regression_HuberRegressor_tuned"]
        )
        shared_payload = next(iter(shared.sample_presets().values()))
        comp_res = service.compare(
            ["hgbr_tuned", "regression_LinearSVR_tuned", "regression_HuberRegressor_tuned"],
            shared_payload,
        )
        assert all(r.ok for r in comp_res), [(r.model_id, r.error) for r in comp_res if not r.ok]


def test_demo_artifacts_cover_all_tasks() -> None:
    for task in ("regression", "classification", "clustering"):
        arts = demo_artifacts(task)
        assert arts and all(a.is_demo for a in arts)
