"""Supervised and unsupervised model evaluation."""

from hotel_booking.evaluation.representativeness import (
    EvaluationView,
    MedoidRecord,
    MedoidSelection,
    RepresentativenessResult,
    assign_by_nearest_centroid,
    assign_by_nearest_medoid,
    build_matched_k_comparison,
    build_phase1_independent_views,
    evaluate_representativeness,
    expand_excluded_feature_names,
    nested_cv_select_and_evaluate,
    pairwise_dissimilarity,
    select_cluster_medoids,
)

__all__ = [
    "EvaluationView",
    "MedoidRecord",
    "MedoidSelection",
    "RepresentativenessResult",
    "assign_by_nearest_centroid",
    "assign_by_nearest_medoid",
    "build_matched_k_comparison",
    "build_phase1_independent_views",
    "evaluate_representativeness",
    "expand_excluded_feature_names",
    "nested_cv_select_and_evaluate",
    "pairwise_dissimilarity",
    "select_cluster_medoids",
]
