# Will it Rain Tomorrow?

**Predicting next-day rain across 49 Australian weather stations.**

Group 1 · INS 605 — Data Analysis II
Chheng Seiha · Chhaingchheng Marithina · Hen Chandaro
Prof. Sothea HAS

[Live slides](https://jerlongg.github.io/rain-in-australia-analysis/) ·
[PDF](https://jerlongg.github.io/rain-in-australia-analysis/slides.pdf) ·
[Notebook](notebook/data_analysis_2.ipynb) ·
[Report](<docs/INS605 Group Final Report - Rain in Australia (SUBMIT).pdf>)

---

## Overview

This project predicts whether it will rain more than 1 mm tomorrow at an
Australian weather station, using the public *Rain in Australia* dataset.

The notebook covers the full workflow:

- cleaning and a chronological train/validation/test split;
- missingness analysis and a leak-safe preprocessing pipeline;
- type-aware EDA (Pearson, Spearman, ROC-AUC, mutual information, Cramér's V);
- logistic regression and histogram gradient boosting, tuned on validation;
- a single final test evaluation, bootstrap uncertainty, and per-station checks.

## Dataset

| | |
|---|---|
| Source | [Kaggle — Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) |
| Original collector | Australian Bureau of Meteorology |
| Raw file | 145,460 rows × 23 columns |
| Cleaned | 142,193 rows × 24 columns |
| Stations | 49 |
| Period | 2007-11-01 → 2017-06-25 |
| Target | `RainTomorrow` — rain above 1 mm the next day |
| Rain rate | 22.4% |

The split is chronological by date: **99,499 train / 21,341 validation /
21,353 test**. The test set is used once, at the end.

## Results

| Model | Validation ROC-AUC | Validation PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|
| Logistic regression | 0.8686 | 0.6762 | 0.8610 | 0.6957 |
| HistGradientBoosting | **0.8941** | **0.7264** | **0.8913** | **0.7598** |

Final HistGB at the chosen threshold **0.562**: rain recall **0.751**,
precision **0.618**, F1 **0.678**. The 95% bootstrap interval for test ROC-AUC
is **0.8864–0.8961**; the paired AUC advantage over logistic regression is
**0.0303** and HistGB wins in **100%** of bootstrap samples.

Per-station test AUC ranges from **0.727** (Newcastle) to **0.962** (Uluru).

## Repository

```text
notebook/       data_analysis_2.ipynb   full analysis, results and figures
model/          saved pipelines, metadata, test predictions, tuning grids
slides/         index.html, assets/, make_assets.py, slides.pdf
docs/           rubric and final report
presentation/   earlier deck, kept for history only
.github/        GitHub Pages deployment workflow
```

### Saved models

`model/` contains the fitted final pipelines and the metadata needed to reuse
them:

- `hgb_final.pkl` — final HistGradientBoosting pipeline
- `logreg_final.pkl` — final logistic-regression pipeline
- `metadata.json` — feature order, selected hyper-parameters, threshold, metrics
- `test_predictions.csv`, `per_station_test.csv`, `tuning_*.csv`

The pipelines contain `MedianImputer`, a class defined in the notebook, so load
them with `cloudpickle`:

```python
import cloudpickle
import pandas as pd

hgb = cloudpickle.load(open("model/hgb_final.pkl", "rb"))
X = pd.read_csv("model/X_test_sample.csv")
p = hgb.predict_proba(X)[:, 1]
```

## Reproduce

```bash
# project environment
uv sync
# or: python -m venv .venv && pip install -e .

# run the notebook
.venv/bin/jupyter lab notebook/data_analysis_2.ipynb

# regenerate the deck figures from the cached Kaggle data
.venv/bin/python slides/make_assets.py

# preview the slides locally
cd slides && python3 -m http.server 8000
# http://localhost:8000
```

The first notebook run downloads the data with `kagglehub`, so it needs Kaggle
credentials and internet access.

## Slides

The deck is **36 slides**: title, contents, 26 main slides, conclusion,
references, Q&A, and five appendix slides. Every notebook figure is included;
the 49-station figures are split into two side-by-side panels so all stations
are visible.

- Click any figure to open it full size.
- Formulas are hidden by default; click **Show formula**.
- The appendix includes the dataset dictionary, full correlation matrix, a
  visible formula sheet, tuning grids, station extremes, and reproducibility.
- Press `N` for speaker notes, `F` for fullscreen.

GitHub Pages publishes `slides/` on every push to `main` via
`.github/workflows/pages.yml`.

## Notes

- The **local run** is the source of truth for the deck: threshold **0.562**.
  The earlier Colab run used **0.542**; the AUC difference is under 0.001, and
  the threshold move explains the precision/recall difference.
- The notebook is the source of truth for all numbers and figures.
- The test period ends in 2017; results are not a claim about current weather.
