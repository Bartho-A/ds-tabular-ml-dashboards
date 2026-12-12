# Sensor Anomaly Detection

## Problem
Detect anomalous readings in a sensor stream (unsupervised).

## Dataset
- `sendor_data.csv` (9,990 rows, 60 window features + Target).
- **Data note:** rows are overlapping sliding windows (feature columns are shifted copies); the signal is carried by `Target`.

## ETL
- Deduped/sorted; built rolling mean/std and residual features over the target signal.
- Time-ordered split: first 70% train, last 30% test (no shuffling/leakage).

## Method
- Unsupervised **IsolationForest** on [Target, rolling mean, rolling std, residual].
- Transparent proxy for evaluation: top 2% absolute residual z-scores flagged as anomalies.

## Results (test period, vs proxy)
| Method | Precision | Recall | F1 | Flag rate |
|---|---:|---:|---:|---:|
| IsolationForest (contamination=0.02) | 0.37 | 0.36 | **0.37** | 1.8% |
| Z-score residual (|z|>3) | 1.00 | 0.15 | 0.25 | 0.3% |

## Findings
- IsolationForest flags ~2% of points and catches extreme residual spikes; z-score is precise but misses moderate anomalies.
- Because labels are proxy (no ground-truth anomalies provided), treat metrics as relative; calibrate contamination/threshold on real labeled incidents.
- Next steps: confirm with domain labels, add seasonal decomposition, try LSTM autoencoder/Prophet residuals.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/sensor-anomaly-detection/requirements.txt
jupyter lab Practice/sensor-anomaly-detection/notebook.ipynb
streamlit run Practice/sensor-anomaly-detection/app.py
```
