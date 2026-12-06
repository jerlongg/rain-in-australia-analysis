# Saved models

Fitted in `notebook/data_analysis_2.ipynb` on the chronological train + validation
split and saved for reuse. Do not retrain unless the notebook is re-run.

| File | What it is |
|---|---|
| `hgb_final.pkl` | Final HistGradientBoosting pipeline (tuned) |
| `logreg_final.pkl` | Final logistic-regression pipeline (baseline) |
| `metadata.json` | Feature order, hyper-parameters, threshold, metrics, versions |
| `test_predictions.csv` | Test-set probabilities from both models |
| `tuning_logreg.csv`, `tuning_hgb.csv` | Validation grids |
| `per_station_test.csv` | Test metrics by station |
| `X_test_sample.csv`, `y_test_sample.csv` | First 200 test rows, for a quick check |

## Load and predict

```python
import cloudpickle
import pandas as pd

hgb = cloudpickle.load(open("model/hgb_final.pkl", "rb"))
lr  = cloudpickle.load(open("model/logreg_final.pkl", "rb"))

X = pd.read_csv("model/X_test_sample.csv")   # columns must match metadata.json
p = hgb.predict_proba(X)[:, 1]
```

`cloudpickle` is required because the pipelines contain `MedianImputer`, a class
defined inside the notebook. `joblib.load` will not find that class in a fresh
process.

## Important

- Keep the column order in `metadata.json["feature_columns"]`.
- The decision threshold is `metadata.json["threshold"]` (0.562 at save time).
- Saved with Python 3.12.3, scikit-learn 1.9.1, pandas 3.1.1.
- To regenerate, run the notebook top to bottom; the **Saving models for reuse**
  cell rewrites this folder.
