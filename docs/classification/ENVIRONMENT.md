# Environment and reproducibility

The original final model was trained on Windows using Python 3.15.2, scikit-learn 1.9.1, PyTorch 2.14.1+cu130 and an NVIDIA RTX 4050 with CUDA. The local editable install fixed module resolution for serialized objects. The project minimum Python version is defined in `pyproject.toml`; minimum dependency constraints do not constitute an exact environment lock.

## Environment observed while generating this documentation

Python: 3.15.2

| Package | Installed version |
|---|---|
| scikit-learn | 1.9.1 |
| torch | 2.14.1+cu130 |
| numpy | 2.5.4 |
| pandas | 3.1.0 |
| scipy | 1.18.1 |
| joblib | 1.6.0 |
| optuna | 5.1.0 |
| lightgbm | 4.7.0 |
| matplotlib | 3.11.2 |
| streamlit | Not installed in script environment |
| PyYAML | 6.0.4 |

The above table is observed from the Python interpreter running this script, not an assertion that every listed version was used in every historical experiment. Check it against the original training environment before reproducing results.

## Setup

Use compatible Python and package builds, with particular attention to scikit-learn, NumPy, SciPy, joblib and PyTorch. Install the appropriate CPU or CUDA PyTorch build for the machine; CUDA is optional for inference. Historical NN tuning scripts may expect CUDA.

```powershell
python -m pip install -e .
python -c "import hotel_booking, sklearn, torch; print(hotel_booking.__file__); print(sklearn.__version__); print(torch.__version__); print(torch.cuda.is_available())"
```

If the exact environment is already installed, use `python -m pip install -e . --no-deps` to avoid unintended upgrades. Do not load untrusted joblib files: deserialization can execute code. The saved artifact may refer to original Python module paths, so use the repository checkout and editable install. CPU-only inference passed with CUDA disabled in the original installed environment; a different CPU-only build has not independently been tested.

## Reproduction and artifacts

- Seed 42 and grouped split are defined in source.
- Preserve the original Optuna databases and configuration fingerprints.
- Use the original processed data and official model pipeline.
- The official training command overwrites the existing fitted artifact; no retraining is needed for inference.
- The final report's model metadata records the saved model details. The joblib is delivered separately where model binaries are excluded.

Official model SHA-256 (verified against local backup):

`fb15d420970440d3bb24f03640b4d63123cd974bc1e0df158bd1f10ea50364ca`

## Complete classification model collection

The classification deployment contains:

- 5 fitted baseline classifiers.
- 5 fitted tuned classifiers.
- 25 fitted dimensionality reduction variants.
- 1 official Experiment 10 stacking ensemble.

All 36 models are distributed separately from GitHub.

The verified local archive is:

`classification_all_models_verified.zip`

## Restoration on a teammate's computer

Clone or update the repository to the appropriate branch.

Install the compatible Python environment and the local
package from the repository root:

```powershell
python -m pip install -e .
```

If compatible dependencies are already installed:

```powershell
python -m pip install -e . --no-deps
```

Obtain the trusted classification model archive from
the team through offline file sharing.

For a fresh repository checkout without existing models:

```powershell
Expand-Archive "$HOME\Downloads\classification_all_models_verified.zip" -DestinationPath "outputs/models/classification"
```

If fitted models already exist, back them up before
restoring another model collection.

The expected directory structure is:

```text
outputs/models/classification/
    final_stacking_model.joblib
    model_metadata.json
    individual/
```

The individual directory contains the 35 fitted pipelines
organized by model configuration.

Additional export metadata and manifests should be
preserved when supplied.

## Verify the restored collection

List the available models:

```powershell
python -m hotel_booking.classification.predict_any --list
```

Count the available models:

```powershell
(python -m hotel_booking.classification.predict_any --list | Measure-Object -Line).Lines
```

Expected count: 36.

Perform a prediction smoke test:

```powershell
python -m hotel_booking.classification.predict_any --model all --input data/processed/H2_cleaned.csv --output outputs/results/restoration_smoke_test.csv --limit 10
```

The cleaned dataset must be available locally before
running this test.

Expected result: 360 predictions from 36 models.

This test verifies artifact loading and inference, not
independent predictive performance.

## Version control and submission policy

The following directories are excluded from Git tracking:

- outputs/models/
- artifacts/ (generated contents)

Do not force-add trained model binaries or local backup
archives to GitHub.

The fitted pipelines should also remain excluded from
the official submission archive, according to the
project submission requirements.

Do not rerun training or model export merely to restore
a working deployment.

Only deserialize trusted model artifacts. Compatible
dependency versions and original model class paths must
be preserved.
