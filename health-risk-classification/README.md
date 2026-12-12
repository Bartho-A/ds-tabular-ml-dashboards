# Health Risk Classification

## Problem
Classify individuals as Healthy / Borderline / Unhealthy from vitals and lifestyle signals.

## Dataset
- `health.csv` (9,000 rows). Target: `Predicted Health` (3 classes, roughly balanced: Healthy 3041, Unhealthy 3003, Borderline 2956).
- Features: age, gender, temperature, pulse, respiration, blood pressure, SpO2, weight, glucose, diet quality.

## ETL
- Deduped; parsed blood pressure into systolic/diastolic; median-imputed numeric gaps; standardized numeric + one-hot categorical.

## EDA
- Distributions and group rates by diet/gender show weak separation across classes.

## Models (stratified 80/20 split)
| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Dummy (most frequent) | 0.338 | 0.168 | 0.171 |
| Logistic Regression | 0.338 | 0.337 | 0.338 |
| Random Forest (best) | **0.337** | **0.336** | **0.336** |

## Findings (data-quality note)
- Performance is ~random for 3 balanced classes (~33%), indicating **no predictive signal** in the provided features (the label appears synthetic/uncorrelated with vitals in this sample).
- A real risk model would need clinically meaningful features, validated labels, and calibration; this project reports the null result transparently.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/health-risk-classification/requirements.txt
jupyter lab Practice/health-risk-classification/notebook.ipynb
streamlit run Practice/health-risk-classification/app.py
```
