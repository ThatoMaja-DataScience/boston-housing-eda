# 🏠 Boston Housing: Exploratory Data Analysis & Baseline Models

![CI](https://github.com/ThatoMaja-DataScience/boston-housing-eda/actions/workflows/ci.yml/badge.svg)

An end-to-end analysis of what drives home values in the classic Boston Housing dataset: data quality checks,
cleaning, outlier profiling, univariate and bivariate analysis, then **cross-validated baseline models** that turn
the EDA's findings into measured predictive performance.

The analysis code is a tested Python package (`src/boston_eda/`); the notebook narrates the results and runs
top to bottom in CI.

## Key findings

| | |
|---|---|
| Strongest drivers of price | **LSTAT** (r = −0.74) and **RM** (r = +0.70), confirmed by permutation importance |
| Best model (5-fold CV) | **Gradient Boosting: R² 0.90, RMSE $2.87k**, 41% lower error than linear regression (RMSE $4.88k) |
| Mean baseline | RMSE $9.18k, the bar every model must clear |
| Race-derived feature `B` | Excluded; adding it changes RMSE by ≤ $0.04k for every model |
| Data caveat | `MEDV` is **censored at $50k** (16 homes), so true values above the cap are unknown |

![Model comparison](reports/figures/07_model_comparison.png)

| | |
|---|---|
| ![Predicted vs actual](reports/figures/08_predicted_vs_actual.png) | ![Permutation importance](reports/figures/09_permutation_importance.png) |

## What's in the analysis

| Section | What it does |
|---|---|
| 1. Load | Reads the CSV and reports shape and memory use |
| 2. Data quality | Types, missing-value report and heatmap, duplicate check |
| 3. Cleaning | Median imputation (robust to skew), de-duplication |
| 4. Outliers | IQR fences per feature; outliers flagged, not dropped |
| 5. Distributions | Histograms + KDE, skewness classification |
| 6. Relationships | Correlation heatmap, top-feature scatter plots with trend lines |
| 7. Grouped analysis | Price by river adjacency (`CHAS`) and highway access (`RAD`) |
| 8. Summary | Auto-generated key insights |
| 9. Modelling | Mean baseline, Linear Regression, Ridge + log features, Random Forest and Gradient Boosting on identical CV folds; with/without `B` comparison; predicted-vs-actual and permutation importance |

![Correlation matrix](reports/figures/04_correlation_matrix.png)

## Run it

```bash
git clone https://github.com/ThatoMaja-DataScience/boston-housing-eda.git
cd boston-housing-eda
pip install -r requirements.txt

jupyter notebook Exploratory_Data_Analysis.ipynb     # narrated analysis
python -m pytest -q                                   # tests
PYTHONPATH=src python -m boston_eda.modelling         # models only
```

## Project structure

```
├── Exploratory_Data_Analysis.ipynb   # narrated, executed notebook
├── src/boston_eda/
│   ├── eda.py                        # sections 1-8
│   └── modelling.py                  # section 9: CV models, plots
├── data/boston_house_prices.csv      # 506 rows x 14 columns
├── reports/figures/                  # all generated charts
├── tests/                            # pytest
└── .github/workflows/ci.yml          # tests + notebook execution on every push
```

## Dataset & ethics note

Harrison & Rubinfeld (1978), *Hedonic prices and the demand for clean air*. The copy in `data/` is the one
scikit-learn shipped until v1.2 (BSD-3 licence). The dataset contains `B`, a feature derived from the racial
composition of each town. scikit-learn removed the dataset for that reason. Here `B` is profiled in the EDA
for transparency but **excluded from all models**, and section 9 shows it adds no predictive value. For new work,
the California Housing dataset is the recommended modern alternative.

---

*Author: Thato Maja*
