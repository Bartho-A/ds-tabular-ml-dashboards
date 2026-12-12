import json
from pathlib import Path
import pandas as pd, numpy as np
import streamlit as st, joblib

st.set_page_config(page_title="Rain Prediction Dashboard", layout="wide")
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
    return pd.read_csv(DATA/"environment.csv")
@st.cache_resource
def load_model():
    p = ART/"model.joblib"
    if p.exists():
        return joblib.load(p)
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    df = load().drop_duplicates().dropna()
    X=df.drop(columns=['rain']); y=df['rain']
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    m=RandomForestClassifier(n_estimators=300,random_state=42,class_weight='balanced',n_jobs=-1)
    m.fit(X_train,y_train)
    return m
@st.cache_data
def load_metrics():
    return json.loads((ART/"metrics.json").read_text())

df = load(); metrics = load_metrics(); model = load_model()
st.title("Rain Prediction Dashboard")
st.caption("Best model: "+metrics["best_model"]+" | ROC-AUC: "+str(round(metrics["results"][metrics["best_model"]]["roc_auc"],3))+" (near-chance = weak signal)")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Rain rate", f"{df['rain'].mean():.1%}")
c3.metric("ROC-AUC", f"{metrics['results'][metrics['best_model']]['roc_auc']:.3f}")
c4.metric("PR-AUC", f"{metrics['results'][metrics['best_model']]['pr_auc']:.3f}")
st.info("Data-quality note: features show near-zero correlation with rain (|r| < 0.02), so models perform near chance. This is reported transparently.")
tab1,tab2,tab3 = st.tabs(["EDA","Performance","Predict"])
with tab1:
    cols = st.multiselect("Feature", [c for c in df.columns if c!='rain'], default=['temperature','humidity','precipitation'])
    st.line_chart(df[cols].head(300))
    st.subheader("Distribution by rain")
    feat = st.selectbox("Histogram feature", [c for c in df.columns if c!='rain'])
    st.bar_chart(df.groupby('rain')[feat].mean())
    st.dataframe(df.describe())
with tab2:
    st.dataframe(pd.DataFrame(metrics['results']).T.style.format('{:.3f}'))
    cols = st.columns(2)
    for col,img,cap in [(cols[0],'roc_curve.png','ROC'),(cols[1],'pr_curve.png','PR'),(cols[0],'confusion_matrix.png','Confusion'),(cols[1],'feature_importance.png','Importance')]:
        p=ART/img
        if p.exists(): col.image(str(p), caption=cap, use_container_width=True)
with tab3:
    st.subheader("Try a prediction (illustrative)")
    with st.form('p'):
        temperature=st.slider('temperature', float(df.temperature.min()), float(df.temperature.max()), float(df.temperature.mean()))
        humidity=st.slider('humidity', float(df.humidity.min()), float(df.humidity.max()), float(df.humidity.mean()))
        wind_speed=st.slider('wind_speed', float(df.wind_speed.min()), float(df.wind_speed.max()), float(df.wind_speed.mean()))
        precipitation=st.slider('precipitation', float(df.precipitation.min()), float(df.precipitation.max()), float(df.precipitation.mean()))
        atmospheric_pressure=st.slider('atmospheric_pressure', float(df.atmospheric_pressure.min()), float(df.atmospheric_pressure.max()), float(df.atmospheric_pressure.mean()))
        go=st.form_submit_button('Predict')
    if go:
        row=pd.DataFrame([{'temperature':temperature,'humidity':humidity,'wind_speed':wind_speed,'precipitation':precipitation,'atmospheric_pressure':atmospheric_pressure}])
        prob=float(model.predict_proba(row)[0,1])
        st.metric('Rain probability', f'{prob:.1%}')
        st.caption('Interpret with caution: model has near-chance discrimination on this dataset.')
