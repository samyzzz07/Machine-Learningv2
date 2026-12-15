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
