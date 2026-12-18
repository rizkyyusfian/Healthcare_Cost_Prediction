# Healthcare cost prediction

This regression study asks two different questions. One dataset records **charges** and the other records **insurance premiums**. Each has its own features, target and error scale. The analysis compares model families within each dataset.

## Data profile

| Local table | Rows | Predictors | Target | Exact duplicate rows |
|---|---:|---:|---|---:|
| medical1300.csv | 1,338 | 6 | charges | 1 |
| medical900.csv | 986 | 10 | PremiumPrice | 0 |

```mermaid
flowchart LR
 A[Charges table] --> B[Separate preprocessing and split]
 C[Premium table] --> D[Separate preprocessing and split]
 B --> E[Charges experiment]
 D --> F[Premium experiment]
 E --> G[Report errors by target]
 F --> G
```

## Recorded LightGBM comparison

The saved outputs in [main.ipynb](main.ipynb) show the following baseline and tuned runs. Grid search used five folds and optimized negative mean absolute error.

| Target | Configuration | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---:|---:|---:|
| charges | Baseline | 4,842.09 | 6,601.35 | 0.763 |
| charges | Tuned | 2,471.61 | 4,245.60 | 0.902 |
| PremiumPrice | Baseline | 2,792.83 | 3,481.26 | 0.716 |
| PremiumPrice | Tuned | 1,281.87 | 2,165.29 | 0.890 |

These historical runs show lower absolute error after tuning on both tasks. The table illustrates one model family. It does not establish a winner across the full benchmark or confirm generalization to a new population. The training runs have not been repeated for this summary.

## Explore locally

Start with [EDA.ipynb](EDA.ipynb) for distributions and feature relationships. Continue to [main.ipynb](main.ipynb) for regression, tree ensembles and grid search.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab pandas numpy matplotlib seaborn scikit-learn catboost lightgbm xgboost
jupyter lab main.ipynb
```

Dependencies are inferred from imports. The local training notebook expects `dataset/medical1300.csv` and `dataset/medical900.csv`. The EDA notebook has Colab-specific paths. In a local copy, skip the Drive mount and point its CSV readers at the same files. Inspect cells before executing. Fit fresh models instead of loading untrusted pickle files. Reduce the grid and worker count for an initial smoke test.

## Evaluation boundaries

Use an untouched test set for each task. Fit preprocessing on training folds only. Check the duplicate row before splitting, compare against a median predictor, and inspect residuals by subgroup. Keep outputs aggregate. This educational analysis is unsuitable for patient-level decisions or individual pricing.

## Credits

[Muhammad Rizky Yusfian Yusuf](https://github.com/rizkyyusfian) · [MIT for original contributions](LICENSE.md). Data sources and third-party artifacts retain their own terms.
