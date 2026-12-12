# Website Traffic Forecasting

## Problem
Forecast daily website visitors using historical traffic and calendar/promotion signals.

## Dataset
- `website_traffic.csv` (1,000 rows). Columns: Day, Day_of_Week, Holiday, Promotion, Visitors.

## ETL
- Sorted/deduped by day; encoded day-of-week; built lag/rolling features (lag1, lag7, roll7, roll14).
- Time-based split (first 80% train, last 20% test) to avoid leakage.

## EDA highlights
- Clear weekly pattern and lift on promotion days.

## Models (time-based holdout)
| Model | MAE | RMSE | MAPE % |
|---|---:|---:|---:|
| Naive (lag-1) | 26.77 | 45.33 | 5.85 |
| Moving Avg (7d) | 20.56 | 34.96 | 4.46 |
| Ridge (best) | **21.61** | **34.74** | **4.76** |
| Random Forest | 31.56 | 41.95 | 7.13 |

## Findings
- A simple regularized linear model on calendar + lag/rolling features matches the 7-day average and beats naive; tree model overfit this small series.
- Promotion and recent-traffic lags are the main drivers.
- Next steps: add longer history/seasonality (SARIMAX/Prophet), holiday calendars, and prediction intervals.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/website-traffic-forecasting/requirements.txt
jupyter lab Practice/website-traffic-forecasting/notebook.ipynb
streamlit run Practice/website-traffic-forecasting/app.py
```
