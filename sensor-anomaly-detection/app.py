import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import joblib

st.set_page_config(page_title="Sensor Anomaly Dashboard", layout="wide")
BASE = Path(__file__).parent
ART = BASE/"artifacts"
def _find_data_dir():
    here = Path(__file__).resolve().parent
    candidates = [
        here.parents[1] / "Datasets",          # local: Projects/Datasets
        here / "data",                          # bundled with project
        here.parent / "data",                   # repo-level data folder
        Path.cwd() / "Datasets",
        Path.cwd() / "data",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]
DATA = _find_data_dir()

@st.cache_data
def load():
    return pd.read_csv(DATA/"sendor_data.csv")

@st.cache_data
def load_scored():
    p=ART/"scored.csv"
    return pd.read_csv(p) if p.exists() else None

@st.cache_data
def load_metrics():
    return json.loads((ART/"metrics.json").read_text())

df=load(); scored=load_scored(); metrics=load_metrics()
st.title("Sensor Anomaly Detection Dashboard")
st.caption("Unsupervised IsolationForest on rolling-residual features (overlapping-window data).")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Proxy anomaly rate", f"{metrics['anomaly_rate_proxy']:.2%}")
c3.metric("Model flag rate (test)", f"{metrics['results']['IsolationForest']['flag_rate_test']:.2%}")
c4.metric("F1 (vs proxy)", f"{metrics['results']['IsolationForest']['f1']:.3f}")
st.info(metrics['note'])

tab1,tab2,tab3 = st.tabs(["Signal","Model performance","Score explorer"])
with tab1:
    st.subheader("Target signal")
    st.line_chart(df['Target'])
    cols=st.columns(2)
    for col,img,cap in [(cols[0],'anomalies.png','Flagged anomalies'),(cols[1],'zoom_anomalies.png','Zoom (test window)'),(cols[0],'anomaly_score.png','Anomaly score (test)'),(cols[1],'residual_dist.png','Residual distribution')]:
        p=ART/img
        if p.exists(): col.image(str(p), caption=cap, use_container_width=True)
with tab2:
    st.dataframe(pd.DataFrame(metrics['results']).T.style.format('{:.3f}'))
    st.write("Train/test:", metrics['n_train'], "/", metrics['n_test'], "(time-ordered)")
with tab3:
    if scored is not None:
        min_score = float(scored['anomaly_score'].min())
        max_score = float(scored['anomaly_score'].max())
        thr = st.slider("Score threshold (show >=)", min_score, max_score, float(scored['anomaly_score'].quantile(0.98)))
        show = scored[scored['anomaly_score']>=thr]
        st.write(f"{len(show)} points above threshold")
        st.dataframe(show.head(200))
        st.line_chart(scored['anomaly_score'])
    else:
        st.warning("scored.csv not found")
