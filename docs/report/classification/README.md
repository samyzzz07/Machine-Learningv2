# Classification report materials

This directory contains curated copies of generated experimental results, not the original Optuna databases or model binaries. Keep original results under `outputs/results/` and preserve study databases locally. Counts below reflect the files present when this index was created.

| Category | CSV | PNG | JSON | Status |
|---|---:|---:|---:|---|
| baseline_vs_tuned | 3 | 10 | 0 | Available |
| final_model | 3 | 4 | 1 | Available |
| hgb | 15 | 11 | 9 | Available |
| rf | 8 | 6 | 6 | Available |
| lr | 0 | 0 | 0 | Pending transfer from Salma |
| svm | 13 | 5 | 7 | Available |
| nn | 21 | 37 | 9 | Available |
| dimensionality_reduction | 0 | 0 | 0 | Pending transfer from Salma |
| stacking | 0 | 0 | 0 | Pending transfer from Salma |

## Main evidence

- `final_model/final_model_comparison.csv`: final test evaluation and previous-CV references.
- `final_model/fit_times.csv`: fitting times.
- `final_model/meta_model_coefficients.csv`: meta-model coefficients.
- `final_model/model_metadata.json`: saved Experiment 10 metadata.
- `final_model/roc_curves.png`, `pr_curves.png` and confusion matrices: final comparison plots.
- `baseline_vs_tuned/final_classifiers_comparison.csv`, `overfitting_comparison.csv`, `fold_results.csv`: ten-model comparison evidence.
- `hgb/`, `rf/`, `svm/`, `nn/`: historical tuning and feature/regularization experiment outputs.

## Pending collection

Collect original LR tuning and feature selection results, PCA/LDA results (`pca_lda_experiments`, `main_for_all`, `remaining_pca_lda`), and nested/enhanced stacking results from Salma. Preserve separate source directories under the corresponding category. Do not rerun experiments solely to populate this index or substitute fabricated metrics. Update this index after collection.

The final evaluation, unified baseline/tuned comparisons and local tuning artifacts are available now. The complete historical result collection and final project report remain unfinished.
