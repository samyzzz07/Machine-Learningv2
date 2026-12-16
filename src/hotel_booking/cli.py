"""Command-line entry point for the hotel-booking project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from hotel_booking.clustering.run_representativeness import (
    add_representativeness_arguments,
    run_from_args,
)
from hotel_booking.services.analysis import analyze_dataset


def build_parser() -> argparse.ArgumentParser:
    """Build the command parser."""
    parser = argparse.ArgumentParser(
        prog="hotel-booking",
        description=(
            "Analyze, validate, audit, evaluate clustering, "
            "and run ADR regression models on the City Hotel H2 dataset."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("analyze", "Print a compact data-quality profile."),
        ("validate", "Check the dataset schema and target labels."),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument(
            "--data",
            type=Path,
            default=Path("data/raw/H2.csv"),
            help="Path to H2 CSV (default: data/raw/H2.csv).",
        )

    rep_parser = subparsers.add_parser(
        "representativeness",
        help="Run Nezar-inspired cluster representativeness evaluation.",
    )
    add_representativeness_arguments(rep_parser)

    audit_cmd = subparsers.add_parser(
        "leakage-audit",
        help="Run leakage enforcement checks and emit JSON/CSV/Markdown audit reports.",
    )
    audit_cmd.add_argument("--data", type=Path, default=Path("data/raw/H2.csv"))
    audit_cmd.add_argument("--split-mode", choices=("v2", "source"), default="v2")
    audit_cmd.add_argument("--grouping-mode", choices=("v2", "source"), default="v2")
    audit_cmd.add_argument("--feature-contract", choices=("v2", "source"), default="v2")
    audit_cmd.add_argument(
        "--leakage-mode",
        choices=("strict", "warn", "report_only"),
        default="strict",
    )
    audit_cmd.add_argument("--output-dir", type=Path, default=None)
    audit_cmd.add_argument("--seed", type=int, default=42)

    reg_cmd = subparsers.add_parser(
        "regression-v2",
        help="Train/evaluate V2 and extended ADR regression models + ensembles.",
    )
    reg_cmd.add_argument("--data", type=Path, default=Path("data/raw/H2.csv"))
    reg_cmd.add_argument(
        "--models",
        type=str,
        default="hgbr,lightgbm,catboost",
        help="Comma-separated model keys from registry, or 'all'.",
    )
    reg_cmd.add_argument("--include-extended", action="store_true")
    reg_cmd.add_argument(
        "--ensemble",
        choices=(
            "none",
            "equal",
            "weighted",
            "median",
            "trimmed_mean",
            "stacking",
            "l1_blend",
            "shrunk_l1_blend",
        ),
        default="equal",
    )
    reg_cmd.add_argument("--split-mode", choices=("v2", "source"), default="v2")
    reg_cmd.add_argument(
        "--cv-mode",
        choices=("kfold", "group_kfold", "forward_chaining"),
        default="kfold",
    )
    reg_cmd.add_argument("--grouping-mode", choices=("v2", "source"), default="v2")
    reg_cmd.add_argument("--feature-contract", choices=("v2", "source"), default="v2")
    reg_cmd.add_argument("--primary-metric", choices=("rmse", "mae"), default="rmse")
    reg_cmd.add_argument(
        "--leakage-mode",
        choices=("strict", "warn", "report_only"),
        default=None,
    )
    reg_cmd.add_argument("--n-splits", type=int, default=3)
    reg_cmd.add_argument("--use-otb", action="store_true")
    reg_cmd.add_argument("--use-season-priors", action="store_true")
    reg_cmd.add_argument("--recency-half-life", type=float, default=None)
    reg_cmd.add_argument("--output-dir", type=Path, default=None)
    reg_cmd.add_argument("--seed", type=int, default=42)
    return parser


def _prepare_cli_splits(
    raw_df: pd.DataFrame,
    *,
    split_mode: str,
    grouping_mode: str,
    feature_contract: str,
    leakage_mode: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, Any], dict[str, Any]]:
    from hotel_booking.leakage.audit import compute_split_audit, run_leakage_checks
    from hotel_booking.leakage.guards import (
        group_holdout_indices,
        near_duplicate_groups,
        select_features_for_contract,
    )
    from hotel_booking.regression.dataset_v2 import (
        _clean_for_source_split,
        build_source_chronological_splits,
        build_v2_zero_leakage_splits,
    )

    if split_mode == "source":
        X_train, X_test, y_train, y_test, meta = build_source_chronological_splits(
            raw_df,
            seed=seed,
            grouping_mode=grouping_mode,
            feature_contract=feature_contract,
            leakage_mode="report_only",
            leakage_report_dir=None,
        )
        return (
            X_train,
            X_test,
            y_train,
            y_test,
            meta["leakage_audit"],
            meta["split_audit"],
        )

    # split_mode == "v2"
    if feature_contract == "v2":
        indices = np.arange(len(raw_df))
        tr_idx, te_idx = train_test_split(indices, test_size=0.2, random_state=seed, shuffle=True)
        train_df, test_df, summary = build_v2_zero_leakage_splits(
            raw_df,
            tr_idx.tolist(),
            te_idx.tolist(),
            grouping_mode=grouping_mode,
            feature_contract="v2",
            leakage_mode="report_only",
        )
        X_train = train_df.drop(columns=["ADR"])
        y_train = train_df["ADR"]
        X_test = test_df.drop(columns=["ADR"])
        y_test = test_df["ADR"]
        split_audit = compute_split_audit(
            raw_df,
            X_train,
            X_test,
            grouping_mode=grouping_mode,
            split_mode="v2",
        )
        return X_train, X_test, y_train, y_test, summary["leakage_audit"], split_audit

    # split_mode == "v2" AND feature_contract == "source":
    cleaned = _clean_for_source_split(raw_df)
    y_all = pd.to_numeric(cleaned["ADR"], errors="raise").astype(float)
    X_all = select_features_for_contract(cleaned, feature_contract="source", task="regression")
    key_frame = X_all.copy()
    if grouping_mode == "source" and "ADR" not in key_frame.columns:
        key_frame["ADR"] = y_all
    groups = near_duplicate_groups(key_frame, grouping_mode=grouping_mode)
    tr_idx, te_idx = group_holdout_indices(groups, test_size=0.2, seed=seed)
    mask_paid = y_all.iloc[tr_idx] > 0.0
    tr_paid_idx = tr_idx[mask_paid.to_numpy(dtype=bool)]
    X_train = X_all.iloc[tr_paid_idx].reset_index(drop=True)
    y_train = y_all.iloc[tr_paid_idx].reset_index(drop=True)
    X_test = X_all.iloc[te_idx].reset_index(drop=True)
    y_test = y_all.iloc[te_idx].reset_index(drop=True)
    leakage_audit = run_leakage_checks(
        X_train,
        X_test,
        y_train,
        y_test,
        feature_contract="source",
        split_mode="v2",
        grouping_mode=grouping_mode,
        enforce_mode=leakage_mode if leakage_mode == "report_only" else "report_only",
    )
    split_audit = compute_split_audit(
        X_all,
        X_train,
        X_test,
        grouping_mode=grouping_mode,
        split_mode="v2",
    )
    return X_train, X_test, y_train, y_test, leakage_audit, split_audit


def _build_configured_pipeline(
    model_key: str,
    *,
    registry: dict[str, Any],
    feature_contract: str,
    use_otb: bool,
    use_season_priors: bool,
    recency_half_life: float | None,
) -> Any:
    from hotel_booking.regression.models_v2.dual_model_search import (
        build_pipeline_from_registry,
    )
    from hotel_booking.regression.models_v2.wrappers import RecencyWeightedPipeline

    spec = registry[model_key]
    overrides: dict[str, Any] = {}
    if spec.preprocessor_kind == "raw_wrapper":
        if model_key.startswith(("detrended_", "log_trend_", "chrono_es_")):
            overrides["use_otb"] = use_otb
            overrides["use_season_priors"] = use_season_priors
        if recency_half_life is not None and model_key.startswith(("detrended_", "log_trend_")):
            overrides["recency_half_life_days"] = float(recency_half_life)
    pipe = build_pipeline_from_registry(
        model_key,
        overrides,
        registry=registry,
        feature_contract=feature_contract,
    )
    if (
        recency_half_life is not None
        and float(recency_half_life) > 0.0
        and spec.preprocessor_kind != "raw_wrapper"
        and isinstance(pipe, Pipeline)
    ):
        return RecencyWeightedPipeline(
            steps=pipe.steps,
            recency_half_life_days=float(recency_half_life),
        )
    return pipe


def _holdout_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4) if len(y_true) >= 2 else float("nan"),
    }


def _run_leakage_audit_cli(args: argparse.Namespace) -> int:
    from hotel_booking.leakage.report import write_leakage_report, write_split_audit_reports

    raw_df = pd.read_csv(args.data)
    _, _, _, _, leakage_audit, split_audit = _prepare_cli_splits(
        raw_df,
        split_mode=args.split_mode,
        grouping_mode=args.grouping_mode,
        feature_contract=args.feature_contract,
        leakage_mode=args.leakage_mode,
        seed=args.seed,
    )
    if args.output_dir is not None:
        write_leakage_report(leakage_audit, args.output_dir)
        write_split_audit_reports(split_audit, args.output_dir)
    print(json.dumps(leakage_audit, indent=2))
    if args.leakage_mode == "strict" and leakage_audit["overall_status"] == "FAIL":
        return 1
    return 0


def _run_regression_v2_cli(args: argparse.Namespace) -> int:
    from hotel_booking.leakage.report import write_leakage_report, write_split_audit_reports
    from hotel_booking.regression.models_v2.cv_utils import run_v2_cv
    from hotel_booking.regression.models_v2.dual_model_search import get_model_registry
    from hotel_booking.regression.models_v2.ensembles import (
        choose_promotion,
        select_diverse_ensemble_pool,
        write_holdout_diagnostics,
    )
    from hotel_booking.regression.models_v2.final_ensemble import build_v2_ensemble
    from hotel_booking.regression.preprocessing_v2 import predict_adr_with_zero_rule

    eff_leakage_mode = (
        args.leakage_mode
        if args.leakage_mode is not None
        else ("strict" if args.split_mode == "source" else "warn")
    )
    raw_df = pd.read_csv(args.data)
    X_train, X_test, y_train, y_test, leakage_audit, split_audit = _prepare_cli_splits(
        raw_df,
        split_mode=args.split_mode,
        grouping_mode=args.grouping_mode,
        feature_contract=args.feature_contract,
        leakage_mode=eff_leakage_mode,
        seed=args.seed,
    )

    if args.output_dir is not None:
        write_leakage_report(leakage_audit, args.output_dir)
        write_split_audit_reports(split_audit, args.output_dir)

    if eff_leakage_mode == "strict" and leakage_audit["overall_status"] == "FAIL":
        err_payload = {"error": "Strict leakage check failed", "audit": leakage_audit}
        print(json.dumps(err_payload, indent=2))
        return 1

    full_reg = get_model_registry(include_extended=True)
    if args.models.strip().lower() == "all":
        selected_keys = list(get_model_registry(include_extended=args.include_extended).keys())
    else:
        selected_keys = [k.strip() for k in args.models.split(",") if k.strip()]
        unknown = [k for k in selected_keys if k not in full_reg]
        if unknown:
            print(f"Unknown model keys: {unknown}")
            return 1

    scored_models: list[dict[str, Any]] = []
    fitted_pipes: dict[str, Any] = {}
    y_test_arr = y_test.to_numpy(dtype=float)

    for key in selected_keys:

        def _factory(k: str = key) -> Any:
            return _build_configured_pipeline(
                k,
                registry=full_reg,
                feature_contract=args.feature_contract,
                use_otb=args.use_otb,
                use_season_priors=args.use_season_priors,
                recency_half_life=args.recency_half_life,
            )

        cv_res = run_v2_cv(
            _factory,
            X_train,
            y_train,
            model_name=full_reg[key].name,
            n_splits=args.n_splits,
            random_state=args.seed,
            cv_mode=args.cv_mode,
            grouping_mode=args.grouping_mode,
            feature_contract=args.feature_contract,
            split_mode=args.split_mode,
            enforce_leakage=eff_leakage_mode,
            min_train_checkout_days=0 if len(X_train) < 500 else 365,
        )
        pipe = _factory().fit(X_train, y_train)
        fitted_pipes[key] = pipe
        preds = predict_adr_with_zero_rule(X_test, pipe)
        scored_models.append(
            {
                "model_key": key,
                "model_name": full_reg[key].name,
                "cv_metrics": cv_res["metrics"],
                "holdout_metrics": _holdout_metrics(y_test_arr, preds),
            }
        )

    metric_key = "val_mae_mean" if args.primary_metric == "mae" else "val_rmse_mean"
    pool = select_diverse_ensemble_pool(
        scored_models, k=min(4, len(scored_models)), metric_key=metric_key
    )

    ensemble_summary: dict[str, Any] | None = None
    best_name = pool[0]["model_key"] if pool else selected_keys[0]
    best_pipe = fitted_pipes[best_name]

    if args.ensemble != "none" and len(pool) >= 2:
        ens_estimators = [
            (
                item["model_key"],
                _build_configured_pipeline(
                    item["model_key"],
                    registry=full_reg,
                    feature_contract=args.feature_contract,
                    use_otb=args.use_otb,
                    use_season_priors=args.use_season_priors,
                    recency_half_life=args.recency_half_life,
                ),
            )
            for item in pool
        ]
        ens_est = build_v2_ensemble(
            strategy=args.ensemble,
            estimators=ens_estimators,
            cv_mode=args.cv_mode,
            n_splits=min(args.n_splits, 3),
            grouping_mode=args.grouping_mode,
            min_train_checkout_days=0 if len(X_train) < 500 else 365,
            min_oof_rows=min(30, max(10, len(X_train) // 4)),
            seed=args.seed,
        )
        ens_est.fit(X_train, y_train)
        ens_preds = predict_adr_with_zero_rule(X_test, ens_est)
        ens_holdout = _holdout_metrics(y_test_arr, ens_preds)
        ensemble_summary = {
            "strategy": args.ensemble,
            "members": [item["model_key"] for item in pool],
            "holdout_metrics": ens_holdout,
            "promotion_vs_best_single": choose_promotion(
                ens_holdout[args.primary_metric],
                pool[0]["holdout_metrics"][args.primary_metric],
            ),
        }
        best_name = f"ensemble_{args.ensemble}"
        best_pipe = ens_est

    diag_paths: dict[str, str] | None = None
    if args.output_dir is not None:
        diag = write_holdout_diagnostics(best_name, best_pipe, X_test, y_test, args.output_dir)
        diag_paths = {k: str(v) for k, v in diag.items()}

    report: dict[str, Any] = {
        "flags": {
            "split_mode": args.split_mode,
            "cv_mode": args.cv_mode,
            "grouping_mode": args.grouping_mode,
            "feature_contract": args.feature_contract,
            "primary_metric": args.primary_metric,
            "leakage_mode": eff_leakage_mode,
            "use_otb": args.use_otb,
            "use_season_priors": args.use_season_priors,
            "recency_half_life": args.recency_half_life,
        },
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "leakage_audit": leakage_audit,
        "models": scored_models,
        "ensemble": ensemble_summary,
        "diagnostics_paths": diag_paths,
    }
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "regression_v2_summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    """Run a CLI command and return a process exit code."""
    args = build_parser().parse_args()
    if args.command == "representativeness":
        return run_from_args(args)

    if not args.data.is_file():
        print(f"Dataset not found: {args.data}. See data/README.md for setup instructions.")
        return 2

    if args.command == "leakage-audit":
        return _run_leakage_audit_cli(args)
    if args.command == "regression-v2":
        return _run_regression_v2_cli(args)

    _, profile, issues = analyze_dataset(args.data)
    if args.command == "analyze":
        print(json.dumps(profile, indent=2))
    else:
        if issues:
            print("Schema validation failed:")
            for issue in issues:
                print(f"- {issue}")
            return 1
        print(f"Schema validation passed for {args.data}.")
        print(json.dumps({"rows": profile["rows"], "columns": profile["columns"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
