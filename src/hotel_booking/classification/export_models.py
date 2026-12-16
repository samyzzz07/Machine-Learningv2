"""Fit/export the original selected classification configurations once.

Does not run cross-validation, tuning, feature selection or stack training.
Uses the original grouped training split. Saved artifacts are resumable.
"""

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch

from .main_For_All import add_dr_variants, build_final_lgbm
from .main_pipeline import MEMBERS, MODEL_NAME, MODEL_PATH, prepare_data
from .model_registry import build_baseline_models, build_tuned_models
from .nested_stacking_experiments import get_scores
from .pca_lda_experiments import fit_pipeline_with_groups
from .preprocessing import INPUT_PATH

ROOT = MODEL_PATH.parent / "individual"
FAMILIES = ("HGB", "RF", "LR", "SVM", "NN")
VARIANTS = {
    "Num-PCA(95%)": "pca/numerical_95",
    "Full-PCA(95%)": "pca/full_95",
    "LDA(1)": "lda/only",
    "Orig+OOF-LDA": "combined/original_lda",
    "Orig+PCA+OOF-LDA": "combined/original_pca_lda",
}
# The following are the exact five members of the finalized ensemble.
REUSE = {
    "tuned/hgb": "HGB",
    "tuned/svm": "SVM",
    "combined/original_lda/rf": "RF_LDA",
    "combined/original_pca_lda/nn": "NN_PCA_LDA",
    "combined/original_lda/lr": "LR_LDA",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configs(device, include_lightgbm):
    baselines = build_baseline_models(device=device)
    tuned = build_tuned_models(device=device)
    for name in FAMILIES:
        key = name.lower()
        yield name, f"baseline/{key}", baselines[name]
        yield name, f"tuned/{key}", tuned[name]
        for label, pipe in add_dr_variants(name, tuned[name]):
            variant = label.removeprefix(name + " + ")
            yield name, f"{VARIANTS[variant]}/{key}", pipe
    if include_lightgbm:
        yield "LGBM", "tuned/lightgbm", build_final_lgbm()


def provenance(device, reuse):
    source = Path(__file__).resolve().parent
    names = [
        "export_models.py",
        "models.py",
        "model_registry.py",
        "preprocessing.py",
        "data_split.py",
        "feature_transformer.py",
        "hgb_tuned.py",
        "rf_tuned.py",
        "lr_tuned.py",
        "svm_tuned.py",
        "nn_model.py",
        "nn_tuned.py",
        "nn_final.py",
        "main_For_All.py",
        "pca_lda_experiments.py",
        "main_pipeline.py",
    ]
    return {
        "training_data_sha256": sha256(INPUT_PATH),
        "sources_sha256": {name: sha256(source / name) for name in names},
        "versions": {
            name: version(name)
            for name in ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "torch", "lightgbm")
        },
        "python": platform.python_version(),
        "device": device,
        "reused_stack_sha256": sha256(MODEL_PATH) if reuse else None,
        "split_seed": 42,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--families", nargs="+", choices=[*FAMILIES, "LGBM"])
    parser.add_argument("--include-lightgbm", action="store_true")
    parser.add_argument(
        "--reuse-final-members",
        action="store_true",
        help="Use five members from the trusted Exp10 artifact made with the same training dataset and configuration.",
    )
    args = parser.parse_args()
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu or install compatible CUDA PyTorch.")
    if args.families and "LGBM" in args.families and not args.include_lightgbm:
        parser.error("LGBM requires --include-lightgbm")
    sklearn.set_config(enable_metadata_routing=True)
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Restore Aly's official model first: {MODEL_PATH}")
    # This calls the official data preparation; it regenerates the extended CSV,
    # but never invokes training or accesses the test set for selection.
    X, _X_test, y, _y_test, groups, _groups_test = prepare_data()
    features = X.columns.tolist()
    smoke = X.iloc[:10]
    stack = joblib.load(MODEL_PATH)
    if (
        stack["model_name"] != MODEL_NAME
        or list(stack["members"]) != list(MEMBERS)
        or list(stack["features"]) != features
    ):
        raise ValueError("Official stack name, members or feature schema do not match.")
    # Reuse only when the user explicitly confirms common training provenance.
    origin = provenance(device, args.reuse_final_members)
    fingerprint = hashlib.sha256(json.dumps(origin, sort_keys=True).encode()).hexdigest()
    ROOT.mkdir(parents=True, exist_ok=True)
    selected = set(args.families or [*FAMILIES, *(["LGBM"] if args.include_lightgbm else [])])
    print(f"Training samples: {len(X)} | device: {device}")
    for family, model_id, candidate in configs(device, args.include_lightgbm):
        if family not in selected:
            continue
        path = ROOT / (model_id + ".joblib")
        if path.exists():
            previous = joblib.load(path)
            if previous.get("fingerprint") != fingerprint or previous.get("model_id") != model_id:
                raise RuntimeError(
                    f"Existing artifact differs: {path}. Back up and move the individual directory before changing source/data/options."
                )
            get_scores(previous["pipeline"], smoke)
            print(f"SKIPPED (verified existing): {model_id}", flush=True)
            del previous
            continue
        started = time.perf_counter()
        if args.reuse_final_members and model_id in REUSE:
            fitted = stack["base_models"][REUSE[model_id]]
            # Compare classifier parameters and preprocessing input columns. The
            # actual enhanced pipeline uses the same add_dr_variants builder.
            old = fitted.named_steps["classifier"].get_params(deep=False)
            new = candidate.named_steps["classifier"].get_params(deep=False)
            for params in (old, new):
                params.pop("device", None)
                params.pop("verbose", None)

            def input_columns(pipe):
                return [
                    (name, list(cols))
                    for name, _, cols in pipe.named_steps["preprocessor"].transformers
                ]

            if (
                old != new
                or list(fitted.named_steps) != list(candidate.named_steps)
                or input_columns(fitted) != input_columns(candidate)
            ):
                raise RuntimeError(
                    f"Saved member configuration differs for {model_id}; export without reuse instead."
                )
            method = "reused_official_exp10_member"
        else:
            print(f"FITTING: {model_id}", flush=True)
            fitted = fit_pipeline_with_groups(candidate, X, y, groups)
            method = "fit_once_on_original_training_split"
        if not np.array_equal(fitted.classes_, [0, 1]):
            raise ValueError(f"Unexpected class order in {model_id}")
        score_kind = "probability" if hasattr(fitted, "predict_proba") else "decision_score"
        threshold = 0.5 if score_kind == "probability" else 0.0
        before = get_scores(fitted, smoke)
        artifact = {
            "model_id": model_id,
            "pipeline": fitted,
            "features": features,
            "score_kind": score_kind,
            "threshold": threshold,
            "positive_class": 1,
            "training_samples": len(X),
            "method": method,
            "provenance": origin,
            "fingerprint": fingerprint,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        joblib.dump(artifact, temp, compress=3)
        restored = joblib.load(temp)
        after = get_scores(restored["pipeline"], smoke)
        np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(before >= threshold, after >= threshold)
        temp.replace(path)
        print(
            f"SAVED + RELOAD VERIFIED: {model_id} | {time.perf_counter() - started:.1f}s",
            flush=True,
        )
        del restored, artifact, fitted
    entries = [
        {
            "model_id": p.relative_to(ROOT).with_suffix("").as_posix(),
            "path": p.relative_to(ROOT.parent).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        }
        for p in sorted(ROOT.rglob("*.joblib"))
    ]
    # Keep Exp10 separate and untouched. This index makes the package auditable.
    manifest = {
        "official_stack": {"path": MODEL_PATH.name, "sha256": sha256(MODEL_PATH)},
        "individual_count": len(entries),
        "models": entries,
        "provenance": origin,
    }
    tmp_manifest = ROOT / "manifest.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_manifest.replace(ROOT / "manifest.json")
    print(f"\nTotal individual pipelines on disk: {len(entries)}")
    print("Existing official stack preserved:", MODEL_PATH)
    print("Manifest:", ROOT / "manifest.json")


if __name__ == "__main__":
    main()
