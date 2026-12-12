# Flight Price Prediction

## Problem
Predict flight ticket price (USD) from route, carrier, class, aircraft, distance, and duration.

## Dataset
- `flight.csv` (25,000 rows). No missing values.
- Target: `Price ($)`. Features include airline, origin/destination, class, aircraft type, distance (km), duration.

## ETL
- Deduped records; parsed `Duration` (HH:MM) into `duration_min`; validated numeric price/distance.
- One-hot encoding for categoricals (with min_frequency to control cardinality) + numeric passthrough.

## EDA highlights
- Price rises with distance/duration and differs strongly by class and aircraft type.
- Route/airline add explainable variance.

## Models (80/20 split)
| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy (mean) | 591.07 | 749.28 | -0.002 |
| Ridge | 199.45 | 261.48 | 0.878 |
| Random Forest (best) | **81.07** | **120.60** | **0.974** |

## Findings
- Random Forest explains ~97% of price variance with MAE ~$81, a large lift over baseline.
- Top drivers: distance/duration and class/aircraft/route features (see `artifacts/feature_importance.png`).
- Next steps: add date/seasonality/booking-window features, log-target for skew, and SHAP for route-level explanations.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/flight-price-prediction/requirements.txt
jupyter lab Practice/flight-price-prediction/notebook.ipynb
streamlit run Practice/flight-price-prediction/app.py
```
