# Bank Customer Churn Analysis

## Problem
Predict which bank customers are likely to churn so retention teams can intervene early.

## Datasets
- `business-case-study.csv` (10,000 rows, main train/test)
- `churn-rate-prediction.csv` (500 rows, same schema) — used as a holdout scoring demo
- Target: `Exited` (1 = churn). Churn rate ~20.4%.

## ETL
- Dropped identifiers (`RowNumber`, `Surname`) and deduped by `CustomerId`.
- Categorical: `Geography`, `Gender`. Numeric: credit score, age, tenure, balance, products, activity, salary.
- Stratified 80/20 train-test split; one-hot encoding + scaling in a pipeline.

## EDA highlights
- Churn is higher for older customers and varies by geography (Germany highest).
- Balance and activity show meaningful separation; class imbalance (~20% churn).

## Models (test set)
| Model | ROC-AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| Dummy (baseline) | 0.500 | 0.204 | 0.000 |
| Logistic Regression | 0.777 | 0.468 | 0.499 |
| Random Forest (best) | **0.853** | **0.671** | **0.561** |

## Key findings
- Top drivers: age, number of products, balance, activity, geography (see `artifacts/feature_importance.png`).
- The model ranks risk well (ROC-AUC 0.85); threshold can be tuned for recall vs precision.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/churn-analysis/requirements.txt
jupyter lab Practice/churn-analysis/notebook.ipynb
streamlit run Practice/churn-analysis/app.py
```

Artifacts (metrics/plots/scored holdout/model) are in `artifacts/`.
