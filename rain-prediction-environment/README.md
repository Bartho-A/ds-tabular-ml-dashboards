# Rain Prediction (Environment Sensor Data)

## Problem
Predict whether it will rain (`rain` 0/1) from environmental sensor readings.

## Dataset
- `environment.csv` (10,000 rows, 6 columns). No missing values. Rain rate ~30.0%.

## ETL
- Deduped, type-validated numeric ranges.
- Features: temperature, humidity, wind_speed, precipitation, atmospheric_pressure.

## EDA
- Distributions and correlation checked. **Key data-quality finding:** features show near-zero correlation with `rain` (all |r| < 0.02), indicating the target is not explained by these features (likely synthetic/weakly generated labels).

## Models (stratified 80/20 test split)
| Model | ROC-AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| Dummy | 0.500 | 0.300 | 0.000 |
| Logistic Regression | ~0.49 | ~0.30 | ~0.0 |
| Random Forest | **0.519** | **0.316** | 0.047 |

## Findings
- Models perform at ~chance level (AUC ~0.52), consistent with the near-zero feature/target correlations.
- **Conclusion:** this dataset has no predictive signal for rain with the provided features; a real deployment would need informative predictors (e.g. temporal lags, pressure trends, regional weather features) and verified labels.
- The dashboard still exposes the data, EDA, and a transparent "no-signal" result.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/rain-prediction-environment/requirements.txt
jupyter lab Practice/rain-prediction-environment/notebook.ipynb
streamlit run Practice/rain-prediction-environment/app.py
```
