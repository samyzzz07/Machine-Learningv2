"""Tests for Nezar-inspired cluster representativeness evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, squareform
from sklearn.cluster import KMeans

from hotel_booking.cli import main as cli_main
from hotel_booking.clustering.model.validation import medoids as legacy_medoids
from hotel_booking.clustering.model.validation import spearman_condensed
from hotel_booking.clustering.preprocessing.data_loader import load_phase1_data
from hotel_booking.clustering.run_representativeness import run_tight_vs_dispersed_fixture
from hotel_booking.evaluation.representativeness import (
    EvaluationView,
    assign_by_nearest_centroid,
    assign_by_nearest_medoid,
    build_matched_k_comparison,
    build_phase1_independent_views,
    evaluate_representativeness,
    nested_cv_select_and_evaluate,
    pairwise_dissimilarity,
    select_cluster_medoids,
)


def _synthetic_phase1_df(n: int = 240, seed: int = 17) -> pd.DataFrame:
    """Create a structured synthetic Phase 1 booking dataset with clear behavioral groups."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 3, size=n)
    lead_centers = np.array([5.0, 65.0, 180.0])
    week_centers = np.array([1.0, 3.0, 5.0])
    wknd_centers = np.array([0.0, 1.0, 2.0])
    req_centers = np.array([0.0, 1.0, 2.0])
    adr_centers = np.array([85.0, 125.0, 170.0])
    cancel_probs = np.array([0.10, 0.30, 0.65])

    return pd.DataFrame(
        {
            "LeadTime": np.clip(
                np.round(lead_centers[group] + rng.normal(0, 4, n)), 0, 400
            ).astype(int),
            "StaysInWeekendNights": np.clip(
                np.round(wknd_centers[group] + rng.normal(0, 0.3, n)), 0, 4
            ).astype(int),
            "StaysInWeekNights": np.clip(
                np.round(week_centers[group] + rng.normal(0, 0.5, n)), 0, 10
            ).astype(int),
            "Adults": rng.integers(1, 4, n),
            "Children": rng.choice([0.0, 1.0], size=n, p=[0.85, 0.15]),
            "Babies": np.zeros(n, dtype=int),
            "PreviousCancellations": rng.integers(0, 2, n),
            "PreviousBookingsNotCanceled": rng.integers(0, 2, n),
            "TotalOfSpecialRequests": np.clip(
                np.round(req_centers[group] + rng.normal(0, 0.3, n)), 0, 4
            ).astype(int),
            "IsRepeatedGuest": rng.integers(0, 2, n),
            "RequiredCarParkingSpaces": rng.integers(0, 2, n),
            "ADR": np.clip(adr_centers[group] + rng.normal(0, 8.0, n), 20.0, 350.0),
            "MarketSegment": np.where(
                group == 0, "Direct", np.where(group == 1, "Online TA", "Groups")
            ),
            "DepositType": np.where(group == 2, "Non Refund", "No Deposit"),
            "Meal": rng.choice(["BB", "HB", "SC"], size=n),
            "CustomerType": rng.choice(["Transient", "Contract"], size=n),
            "ReservedRoomType": rng.choice(["A", "D", "E"], size=n),
            "IsCanceled": (rng.random(n) < cancel_probs[group]).astype(int),
            "date": pd.date_range("2016-01-01", periods=n, freq="D").astype(str),
        }
    )


def test_tight_vs_merged_dispersed_fixture_detects_failure(tmp_path) -> None:
    """Tight clusters must have low distances; deliberately merged cluster must stand out."""
    out = run_tight_vs_dispersed_fixture(output_dir=tmp_path, n_baseline_repeats=10, seed=42)
    pc = out["per_cluster_df"]
    summary = out["summary_df"]

    for view_name in ("within_feature_space", "independent_external_signal"):
        merged_pc = pc[
            (pc["config_name"] == "fixture_merged_k4") & (pc["view_name"] == view_name)
        ].set_index("cluster_id")
        tight_medians = merged_pc.loc[[0, 1, 2], "median_distance"]
        tight_p90s = merged_pc.loc[[0, 1, 2], "p90_distance"]
        dispersed_median = float(merged_pc.loc[3, "median_distance"])
        dispersed_p90 = float(merged_pc.loc[3, "p90_distance"])

        assert float(tight_medians.max()) < 0.6
        assert float(tight_p90s.max()) < 1.0
        # The merged cluster spans two distant sub-groups, so p90 is dramatically higher.
        assert dispersed_p90 > 5.0 * float(tight_p90s.max())
        assert dispersed_median > float(tight_medians.max())

        # Unmerging into 5 tight clusters slashes both sample-weighted and cluster-averaged error.
        s_merged = summary[
            (summary["config_name"] == "fixture_merged_k4") & (summary["view_name"] == view_name)
        ].iloc[0]
        s_clean = summary[
            (summary["config_name"] == "fixture_kmeans_k5") & (summary["view_name"] == view_name)
        ].iloc[0]
        assert (
            s_clean["assigned_sample_weighted_mean"]
            < 0.35 * s_merged["assigned_sample_weighted_mean"]
        )
        assert s_clean["assigned_cluster_avg_p90"] < 0.35 * s_merged["assigned_cluster_avg_p90"]

    assert (tmp_path / "summary_metrics.csv").is_file()
    assert (tmp_path / "baseline_comparison.csv").is_file()
    assert (tmp_path / "per_cluster_diagnostics.csv").is_file()
    assert (tmp_path / "matched_k_comparison.csv").is_file()
    assert (tmp_path / "representativeness_report.md").is_file()
    assert (tmp_path / "figures" / "per_cluster_diagnostics.png").is_file()


def test_deterministic_medoid_selection_and_tie_break_across_metrics() -> None:
    """Medoid selection must be exact and deterministically break ties across metrics."""
    # Symmetric 4-point square: every vertex has identical sum of distances to others.
    X_sym = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )
    labels = np.zeros(4, dtype=int)
    ids = ["id_d", "id_b", "id_a", "id_c"]

    for metric in ("euclidean", "manhattan"):
        sel = select_cluster_medoids(X_sym, labels, metric=metric, sample_ids=ids)
        # Deterministic tie-break selects lexicographically smallest sample_id ("id_a" -> pos 2).
        assert sel.medoids[0].sample_id == "id_a"
        assert sel.medoids[0].train_pos == 2

    # Precomputed Euclidean matrix matches feature-based Euclidean selection.
    D_pre = cdist(X_sym, X_sym, metric="euclidean")
    sel_pre = select_cluster_medoids(D_pre, labels, metric="precomputed", sample_ids=ids)
    assert sel_pre.medoids[0].sample_id == "id_a"
    assert sel_pre.medoids[0].train_pos == 2

    # Spearman O(m*d) medoid sum must match squareform(spearman_condensed) with constant rows.
    X_sp = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.1, 3.2, 4.3],
            [5.0, 5.0, 5.0, 5.0],  # constant row!
            [4.0, 3.0, 2.0, 1.0],
            [1.0, 2.0, 4.0, 3.0],
        ]
    )
    D_sp_ref = squareform(spearman_condensed(X_sp))
    D_sp_ours = pairwise_dissimilarity(X_sp, metric="spearman")
    assert np.allclose(D_sp_ours, D_sp_ref, atol=1e-10)

    sel_sp = select_cluster_medoids(X_sp, np.zeros(len(X_sp), dtype=int), metric="spearman")
    expected_pos = int(np.argmin(D_sp_ref.sum(axis=1)))
    assert sel_sp.medoids[0].train_pos == expected_pos
    legacy_pos = legacy_medoids(X_sp, np.zeros(len(X_sp), dtype=int), metric="spearman")[0]
    assert legacy_pos == expected_pos


def test_singletons_missing_eval_clusters_and_noise_fractions() -> None:
    """Singletons, missing held-out clusters, and noise points are explicitly reported."""
    X_train = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [-0.1, 0.1],
            [10.0, 10.0],  # singleton cluster 1
            [20.0, 20.0],
            [20.2, 20.1],  # cluster 2 (missing in eval)
            [50.0, 50.0],  # noise -1
            [-50.0, -50.0],  # noise -1
        ]
    )
    train_labels = np.array([0, 0, 0, 1, 2, 2, -1, -1])

    X_eval = np.array(
        [
            [0.05, 0.02],
            [-0.05, 0.0],
            [10.2, 9.9],
            [99.0, 99.0],  # unassigned noise -1
        ]
    )
    eval_labels = np.array([0, 0, 1, -1])

    res = evaluate_representativeness(
        X_train_cluster=X_train,
        X_eval_cluster=X_eval,
        train_labels=train_labels,
        eval_labels=eval_labels,
        cluster_metric="euclidean",
        noise_label=-1,
        n_baseline_repeats=5,
        seed=7,
        config_name="edge_case_cfg",
    )

    s = res.summary_df.iloc[0]
    assert s["n_representatives"] == 3
    assert s["n_singletons"] == 1
    assert s["n_train_noise"] == 2
    assert np.isclose(s["train_assigned_fraction"], 6 / 8)
    assert s["n_eval_assigned"] == 3
    assert s["n_eval_unassigned"] == 1
    assert np.isclose(s["eval_assigned_fraction"], 3 / 4)
    assert s["n_clusters_missing_in_eval"] == 1

    pc = res.per_cluster_df.set_index("cluster_id")
    assert bool(pc.loc[1, "is_singleton"]) is True
    assert pc.loc[1, "status"] == "singleton"
    assert bool(pc.loc[2, "missing_in_eval"]) is True
    assert pc.loc[2, "status"] == "missing_in_eval"
    assert pd.isna(pc.loc[2, "median_distance"])


def test_nearest_medoid_assignment_dependence_and_precomputed_mode() -> None:
    """Nearest-medoid assignment flags within-space dependence and supports precomputed D."""
    rng = np.random.default_rng(5)
    X_tr = np.vstack([rng.normal(0.0, 0.2, (20, 3)), rng.normal(4.0, 0.2, (20, 3))])
    X_ev = np.vstack([rng.normal(0.0, 0.2, (10, 3)), rng.normal(4.0, 0.2, (10, 3))])
    tr_labels = np.array([0] * 20 + [1] * 20)

    D_tr = cdist(X_tr, X_tr, metric="euclidean")
    D_ev_tr = cdist(X_ev, X_tr, metric="euclidean")
    med = select_cluster_medoids(D_tr, tr_labels, metric="precomputed")
    ev_labels, rule = assign_by_nearest_medoid(
        None, med, None, metric="precomputed", D_eval_train=D_ev_tr
    )

    ind_view = EvaluationView(
        name="independent_ext",
        is_independent=True,
        description="External view.",
        metric="euclidean",
        X_train=X_tr[:, :1] * 2.0,
        X_eval=X_ev[:, :1] * 2.0,
    )
    res = evaluate_representativeness(
        X_train_cluster=None,
        X_eval_cluster=None,
        D_train_cluster=D_tr,
        D_eval_train_cluster=D_ev_tr,
        train_labels=tr_labels,
        eval_labels=ev_labels,
        cluster_metric="precomputed",
        independent_views=[ind_view],
        assignment_rule=rule,
        uses_nearest_medoid_assignment=True,
        n_baseline_repeats=5,
        seed=5,
    )

    within = res.summary_df[res.summary_df["view_name"] == "within_feature_space"].iloc[0]
    ind = res.summary_df[res.summary_df["view_name"] == "independent_ext"].iloc[0]
    assert bool(within["uses_nearest_medoid_assignment"]) is True
    assert "favor those medoids by construction" in within["medoid_assignment_note"]
    assert ind["medoid_assignment_note"] == ""
    assert np.isclose(
        within["assigned_sample_weighted_mean"],
        within["nearest_rep_sample_weighted_mean"],
    )


def test_within_feature_space_only_mode() -> None:
    """When no independent view is passed, evaluation reports within_feature_space only."""
    rng = np.random.default_rng(12)
    X_tr = np.vstack([rng.normal(0.0, 0.3, (30, 3)), rng.normal(5.0, 0.3, (30, 3))])
    X_ev = np.vstack([rng.normal(0.0, 0.3, (15, 3)), rng.normal(5.0, 0.3, (15, 3))])
    km = KMeans(n_clusters=2, random_state=12, n_init=5).fit(X_tr)

    res = evaluate_representativeness(
        X_train_cluster=X_tr,
        X_eval_cluster=X_ev,
        train_labels=km.labels_,
        eval_labels=km.predict(X_ev),
        independent_views=(),
        n_baseline_repeats=5,
        seed=12,
    )
    assert list(res.summary_df["view_name"]) == ["within_feature_space"]
    assert bool(res.summary_df.iloc[0]["is_independent_view"]) is False
    assert bool(res.summary_df.iloc[0]["independent_view_available"]) is False


def test_phase1_independent_views_drop_overlapping_features(tmp_path) -> None:
    """Independent views automatically exclude any column used in clustering."""
    csv_path = tmp_path / "phase1.csv"
    _synthetic_phase1_df(160).to_csv(csv_path, index=False)

    # Default Trial A (USE_ADR=False, cat_mode="none"): both ADR and IsCanceled are independent.
    _, (df_tr, df_va, _), fg = load_phase1_data(csv_path, use_adr=False, cat_mode="none")
    views_default = {
        v.name: v
        for v in build_phase1_independent_views(
            df_tr, df_va, clustering_features=fg.all_features
        )
    }
    assert "independent_posthoc_outcomes" in views_default
    assert set(views_default["independent_posthoc_outcomes"].feature_names) == {"ADR", "IsCanceled"}
    assert "independent_excluded_attributes" in views_default
    assert "MarketSegment" in views_default["independent_excluded_attributes"].feature_names

    # When use_adr=True and cat_mode="all": ADR and used categoricals must be removed!
    _, (df_tr2, df_va2, _), fg2 = load_phase1_data(csv_path, use_adr=True, cat_mode="all")
    views_adr = {
        v.name: v
        for v in build_phase1_independent_views(
            df_tr2, df_va2, clustering_features=fg2.all_features
        )
    }
    assert views_adr["independent_posthoc_outcomes"].feature_names == ("IsCanceled",)
    excl_feats = set(views_adr["independent_excluded_attributes"].feature_names)
    assert excl_feats.isdisjoint({"Meal", "MarketSegment", "DepositType", "ReservedRoomType"})


def test_radius_gated_centroid_assigner_marks_outliers_unassigned() -> None:
    """Radius-gated nearest-centroid assignment marks distant held-out outliers as noise (-1)."""
    rng = np.random.default_rng(3)
    X_tr = np.vstack([rng.normal(0.0, 0.2, (40, 2)), rng.normal(5.0, 0.2, (40, 2))])
    tr_labels = np.array([0] * 40 + [1] * 40)
    X_ev = np.array([[0.05, -0.05], [5.1, 4.9], [50.0, 50.0]])

    assigned, rule = assign_by_nearest_centroid(
        X_tr, tr_labels, X_ev, metric="euclidean", noise_label=-1, max_radius_quantile=0.99
    )
    assert assigned[0] == 0
    assert assigned[1] == 1
    assert assigned[2] == -1
    assert "radius_gated_nearest_training_centroid" in rule


def test_nested_cv_keeps_independent_view_out_of_inner_selection() -> None:
    """Inner tuning must use within-feature-space only and never touch independent views."""
    rng = np.random.default_rng(99)
    n = 150
    centers = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    g = rng.integers(0, 3, size=n)
    df = pd.DataFrame(
        {
            "x1": centers[g, 0] + rng.normal(0, 0.25, n),
            "x2": centers[g, 1] + rng.normal(0, 0.25, n),
            "ext": g * 3.0 + rng.normal(0, 0.2, n),
        }
    )

    def fit_and_assign(tr_df: pd.DataFrame, ev_df: pd.DataFrame, cfg: dict) -> dict:
        X_tr = tr_df[["x1", "x2"]].to_numpy()
        X_ev = ev_df[["x1", "x2"]].to_numpy()
        km = KMeans(n_clusters=int(cfg["k"]), random_state=42, n_init=5).fit(X_tr)
        return {
            "X_train_cluster": X_tr,
            "X_eval_cluster": X_ev,
            "train_labels": km.labels_,
            "eval_labels": km.predict(X_ev),
            "cluster_metric": "euclidean",
            "assignment_rule": "native_predict (KMeans)",
            "uses_nearest_medoid_assignment": False,
        }

    ind_calls = {"count": 0}

    def build_ind(tr_df: pd.DataFrame, ev_df: pd.DataFrame) -> list[EvaluationView]:
        ind_calls["count"] += 1
        return [
            EvaluationView(
                name="independent_ext",
                is_independent=True,
                description="External signal.",
                metric="euclidean",
                X_train=tr_df[["ext"]].to_numpy(),
                X_eval=ev_df[["ext"]].to_numpy(),
            )
        ]

    outer_df, inner_df = nested_cv_select_and_evaluate(
        df,
        candidate_configs=[
            {"config_name": "km_k2", "model_name": "K-Means", "k": 2},
            {"config_name": "km_k3", "model_name": "K-Means", "k": 3},
        ],
        fit_and_assign_fn=fit_and_assign,
        build_independent_views_fn=build_ind,
        outer_splits=3,
        inner_splits=2,
        n_baseline_repeats=4,
        seed=42,
    )
    # Independent view builder is called strictly once per outer fold (never in inner folds).
    assert ind_calls["count"] == 3
    assert set(outer_df["view_name"]) == {"within_feature_space", "independent_ext"}
    assert len(inner_df) == 6  # 3 outer folds x 2 candidate configs
    # k=3 should win on 3-cluster data.
    assert (outer_df["config_name"] == "km_k3").all()


def test_matched_k_comparison_ranks_models_at_same_k() -> None:
    """Matched-k comparison ranks configurations sharing identical representative counts."""
    rng = np.random.default_rng(14)
    X_tr = np.vstack([rng.normal(0.0, 0.2, (30, 2)), rng.normal(6.0, 0.2, (30, 2))])
    X_ev = np.vstack([rng.normal(0.0, 0.2, (15, 2)), rng.normal(6.0, 0.2, (15, 2))])
    good_tr = np.array([0] * 30 + [1] * 30)
    good_ev = np.array([0] * 15 + [1] * 15)
    # Deliberately bad random partition at the exact same k=2.
    bad_tr = rng.integers(0, 2, size=60)
    bad_ev = rng.integers(0, 2, size=30)

    r_good = evaluate_representativeness(
        X_train_cluster=X_tr,
        X_eval_cluster=X_ev,
        train_labels=good_tr,
        eval_labels=good_ev,
        n_baseline_repeats=5,
        seed=14,
        config_name="good_k2",
        model_name="Good",
    )
    r_bad = evaluate_representativeness(
        X_train_cluster=X_tr,
        X_eval_cluster=X_ev,
        train_labels=bad_tr,
        eval_labels=bad_ev,
        n_baseline_repeats=5,
        seed=14,
        config_name="bad_k2",
        model_name="Bad",
    )
    matched = build_matched_k_comparison(
        pd.concat([r_good.summary_df, r_bad.summary_df], ignore_index=True)
    )
    assert len(matched) == 2
    assert matched.iloc[0]["config_name"] == "good_k2"
    assert int(matched.iloc[0]["rank_nearest_rep_at_k"]) == 1
    assert float(r_good.summary_df.iloc[0]["gain_nearest_vs_global_random_pct"]) > 0.0


def test_cli_representativeness_fixture_and_synthetic_phase1(tmp_path, monkeypatch, capsys) -> None:
    """Normal CLI entry point executes both verification fixture and Phase 1 workflow."""
    fixture_dir = tmp_path / "fixture_out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "hotel-booking",
            "representativeness",
            "--verify-fixture",
            "--baseline-repeats",
            "5",
            "--output-dir",
            str(fixture_dir),
        ],
    )
    rc_fix = cli_main()
    assert rc_fix == 0
    assert (fixture_dir / "representativeness_report.md").is_file()
    assert "Fixture verification completed" in capsys.readouterr().out

    csv_path = tmp_path / "synthetic_h2.csv"
    _synthetic_phase1_df(260).to_csv(csv_path, index=False)
    phase1_dir = tmp_path / "phase1_out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "hotel-booking",
            "representativeness",
            "--data",
            str(csv_path),
            "--models",
            "kmeans",
            "gmm",
            "emeans",
            "agglomerative",
            "hdbscan",
            "spearman",
            "--k-values",
            "3",
            "4",
            "--baseline-repeats",
            "4",
            "--output-dir",
            str(phase1_dir),
        ],
    )
    rc_real = cli_main()
    assert rc_real == 0
    assert (phase1_dir / "summary_metrics.csv").is_file()
    assert (phase1_dir / "distance_vs_k.csv").is_file()
    assert (phase1_dir / "matched_k_comparison.csv").is_file()
    assert (phase1_dir / "holdout_final_evaluation.csv").is_file()
    assert (phase1_dir / "representativeness_report.md").is_file()
    assert (phase1_dir / "figures" / "distance_vs_k.png").is_file()

    holdout = pd.read_csv(phase1_dir / "holdout_final_evaluation.csv")
    assert set(holdout["view_name"]) >= {
        "within_feature_space",
        "independent_posthoc_outcomes",
        "independent_excluded_attributes",
    }
    report_text = (phase1_dir / "representativeness_report.md").read_text(encoding="utf-8")
    assert "Nearest-Medoid Dependence Disclosure" in report_text
