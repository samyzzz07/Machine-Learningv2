"""Real-data smoke test for the regression preprocessing module.

Scope: confirm that models/shared/preprocessing/regression.py can load the
real cleaned dataset, split features and target with get_xy(), and
fit/transform with build_preprocessor().

This file does NOT train models, tune hyperparameters, compute model
performance, or support model selection. It reads one CSV and writes nothing.

Run directly:  python tests\\test_regression_preprocessing_smoke.py
Run in pytest: python -m pytest tests\\test_regression_preprocessing_smoke.py -s -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

# tests/<this file> -> parents[0] = tests, parents[1] = repository root
REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "models" / "shared" / "preprocessing" / "regression.py"
EXPECTED_DATA_PATH = REPO_ROOT / "data" / "processed" / "H2_cleaned.csv"

# Private module name so we never collide with (or shadow) any installed package.
_MODULE_NAME = "_regression_preprocessing_under_test"

REQUIRED_NAMES = ("get_xy", "build_preprocessor", "TARGET", "FEATURES", "CLEANED_PATH")


class SmokeTestError(AssertionError):
    """Raised when a smoke-test check fails."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeTestError(message)


def load_regression_module():
    """Load regression.py directly from its file path.

    The repository root is first placed on sys.path so that any imports of
    other project modules inside regression.py can resolve.

    spec_from_file_location sets the module's __file__ to MODULE_FILE, so the
    module's own `Path(__file__).resolve().parents[3]` repo-root calculation
    behaves exactly as it does in normal use.
    """
    if not MODULE_FILE.is_file():
        raise ImportError(f"Preprocessing module file not found: {MODULE_FILE}")

    # Ensure the repository root is importable BEFORE executing the module.
    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    spec = importlib.util.spec_from_file_location(_MODULE_NAME, MODULE_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import spec for: {MODULE_FILE}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module  # register before exec, as the import system does
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(_MODULE_NAME, None)
        raise ImportError(
            f"Executing {MODULE_FILE} failed: {type(exc).__name__}: {exc}\n"
            f"The repository root ({REPO_ROOT}) was on sys.path during loading. "
            "If the module uses relative imports (e.g. 'from . import x'), those "
            "cannot resolve when the file is loaded by path; send me the full "
            "traceback."
        ) from exc
    return module


def _stored_values(matrix) -> np.ndarray:
    """Return the values to inspect without densifying sparse matrices.

    For sparse input only explicitly stored entries are returned; implicit
    zeros are finite by definition, so this check is exact.
    """
    if sp.issparse(matrix):
        if matrix.format not in ("csr", "csc", "coo"):
            matrix = matrix.tocsr()
        return matrix.data
    return np.asarray(matrix)


def _count_nonfinite(values: np.ndarray) -> tuple[int, int]:
    """Return (nan_count, inf_count) for a numeric array."""
    return int(np.isnan(values).sum()), int(np.isinf(values).sum())


def run_smoke_test() -> None:
    # ---- load module by file path -----------------------------------------
    reg = load_regression_module()
    print(f"Module file:             {Path(reg.__file__).resolve()}")

    missing_names = [n for n in REQUIRED_NAMES if not hasattr(reg, n)]
    _check(not missing_names, f"regression.py is missing expected names: {missing_names}")
    target = reg.TARGET

    # The module derives its own repo root from __file__; it must match ours.
    module_root = getattr(reg, "REPO_ROOT", None)
    if module_root is not None:
        _check(
            Path(module_root).resolve() == REPO_ROOT.resolve(),
            f"Module REPO_ROOT ({module_root}) differs from this script's repo root "
            f"({REPO_ROOT}).",
        )

    # ---- dataset path consistency -----------------------------------------
    data_path = Path(reg.CLEANED_PATH).resolve()
    _check(
        data_path == EXPECTED_DATA_PATH.resolve(),
        "Module CLEANED_PATH does not point at the expected dataset.\n"
        f"  Module CLEANED_PATH: {data_path}\n"
        f"  Expected:            {EXPECTED_DATA_PATH.resolve()}\n"
        "Refusing to test a different dataset.",
    )
    _check(data_path.is_file(), f"Cleaned dataset not found at: {data_path}")

    df = pd.read_csv(data_path)  # errors propagate on purpose
    print(f"Dataset path:            {data_path}")
    print(f"Dataset shape:           {df.shape}")
    _check(len(df) > 0, "Dataset has zero rows.")

    # ---- separate features and target -------------------------------------
    try:
        X, y = reg.get_xy(df)
    except Exception as exc:
        raise SmokeTestError(
            f"get_xy() failed on the real dataset: {type(exc).__name__}: {exc}\n"
            f"Dataset columns: {list(df.columns)}"
        ) from exc

    print(f"Original feature shape:  {X.shape}")
    print(f"Target shape:            {y.shape}")

    _check(target not in X.columns, f"Target '{target}' is present in the input features.")
    _check(
        list(X.columns) == list(reg.FEATURES),
        "X columns differ from FEATURES.\n"
        f"  Expected: {list(reg.FEATURES)}\n  Got:      {list(X.columns)}",
    )
    forbidden = sorted(set(X.columns) & set(getattr(reg, "FORBIDDEN", [])))
    _check(not forbidden, f"Forbidden (leakage) columns found in X: {forbidden}")
    _check(len(X) > 0 and len(y) > 0, f"Empty X or y after get_xy(): X={len(X)}, y={len(y)}.")
    _check(len(X) == len(y), f"Row mismatch: X has {len(X)} rows, y has {len(y)}.")
    _check(X.index.equals(y.index), "X and y do not share the same index.")

    # ---- target validity (reported only; nothing is modified) -------------
    _check(
        pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y),
        f"Target dtype is not numeric: {y.dtype}",
    )
    y_values = y.to_numpy(dtype=float)
    y_nan, y_inf = _count_nonfinite(y_values)
    print(f"Target dtype:            {y.dtype}")
    print(f"Target missing (NaN):    {y_nan}")
    print(f"Target non-finite (inf): {y_inf}")
    _check(y_nan == 0, f"Target contains {y_nan} missing values.")
    _check(y_inf == 0, f"Target contains {y_inf} infinite values.")
    print(
        f"Target min/median/mean/max: {y_values.min():.2f} / "
        f"{np.median(y_values):.2f} / {y_values.mean():.2f} / {y_values.max():.2f}"
    )
    print(
        f"Target zero rows: {int((y_values == 0).sum())} | "
        f"negative rows: {int((y_values < 0).sum())}  (informational only)"
    )

    # ---- fit and transform (smoke test only) ------------------------------
    try:
        preprocessor = reg.build_preprocessor()
        X_t = preprocessor.fit_transform(X)
    except Exception as exc:
        raise SmokeTestError(
            f"build_preprocessor().fit_transform(X) failed: {type(exc).__name__}: {exc}"
        ) from exc

    is_sparse = sp.issparse(X_t)
    print(f"Transformed feature shape: {X_t.shape}")
    print(f"Transformed output type:   {type(X_t).__name__}")
    print(f"Transformed is sparse:     {is_sparse}")
    print(f"Transformed dtype:         {X_t.dtype}")

    # Validate dimensions BEFORE any density calculation (avoids division by zero).
    _check(X_t.ndim == 2, f"Transformed output is not 2-D: ndim={X_t.ndim}")
    n_rows, n_cols = X_t.shape
    _check(n_rows > 0, f"Transformed output has zero rows: shape={X_t.shape}")
    _check(n_cols > 0, f"Transformed output has zero columns: shape={X_t.shape}")
    _check(n_rows == len(X), f"Transformed rows ({n_rows}) != input rows ({len(X)}).")
    _check(
        np.issubdtype(X_t.dtype, np.number),
        f"Transformed dtype is not numeric: {X_t.dtype}",
    )

    if is_sparse:
        density = X_t.nnz / (n_rows * n_cols)
        print(f"Stored nonzeros / density: {X_t.nnz} / {density:.4f}")

    xt_nan, xt_inf = _count_nonfinite(_stored_values(X_t))
    print(f"Transformed missing (NaN):    {xt_nan}")
    print(f"Transformed non-finite (inf): {xt_inf}")
    _check(xt_nan == 0, f"Transformed features contain {xt_nan} missing values.")
    _check(xt_inf == 0, f"Transformed features contain {xt_inf} infinite values.")

    # ---- feature names (failure to retrieve is reported, not hidden) ------
    try:
        names = preprocessor.get_feature_names_out()
    except Exception as exc:
        print(f"Feature names unavailable: {type(exc).__name__}: {exc}")
    else:
        print(
            f"Feature names: {len(names)} | match columns: {len(names) == n_cols} "
            f"| unique: {len(set(names)) == len(names)}"
        )
        _check(len(names) == n_cols, "Feature-name count differs from transformed width.")

    # ---- transform() on a slice must keep the fitted width ----------------
    X_slice_t = preprocessor.transform(X.iloc[:1000])
    print(f"transform() on first 1000 rows: {X_slice_t.shape}")
    _check(
        X_slice_t.shape[1] == n_cols,
        f"transform() width {X_slice_t.shape[1]} != fit_transform() width {n_cols}.",
    )

    print("\nSMOKE TEST PASSED: preprocessing works on the real dataset.")


@pytest.mark.skipif(
    not EXPECTED_DATA_PATH.is_file(),
    reason="Real H2_cleaned.csv dataset is gitignored and absent in CI.",
)
def test_regression_preprocessing_smoke() -> None:
    """Pytest entry point."""
    run_smoke_test()


if __name__ == "__main__":
    run_smoke_test()