import json
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Health Risk Dashboard", layout="wide")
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
    df=pd.read_csv(DATA/"health.csv").drop_duplicates()
    bp = df['Blood Pressure (mmHg)'].astype(str).str.split('/', expand=True)
    df['systolic_bp']=pd.to_numeric(bp[0], errors='coerce')
    df['diastolic_bp']=pd.to_numeric(bp[1], errors='coerce')
    return df

@st.cache_resource
def load_model():
    p = ART/"model.joblib"
    if p.exists():
        return joblib.load(p)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    df = load()
    num = ['Age','Body Temperature (°C)','Pulse Rate (bpm)','Respiration Rate (breaths/min)','Blood Oxygen (%)','Weight (kg)','Blood Glucose Level (mg/dL)','systolic_bp','diastolic_bp']
    for c in num: df[c]=pd.to_numeric(df[c], errors='coerce')
    for c in num: df[c]=df[c].fillna(df[c].median())
    df['Gender']=df['Gender'].fillna('Unknown'); df['Diet Quality']=df['Diet Quality'].fillna('Unknown')
    X=df[num+['Gender','Diet Quality']].copy(); y=df['Predicted Health'].astype(str).str.strip()
    cat_cols=['Gender','Diet Quality']
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'), cat_cols),('num',StandardScaler(), num)])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    pipe=Pipeline([('pre',pre),('model',RandomForestClassifier(n_estimators=300,random_state=42,class_weight='balanced',n_jobs=-1))])
    pipe.fit(X_train,y_train)
    return pipe

@st.cache_data
def load_metrics():
    return json.loads((ART/"metrics.json").read_text())

df=load(); metrics=load_metrics(); model=load_model()
st.title("Health Risk Classification Dashboard")
st.caption("Best model: " + metrics['best_model'] + " | Macro-F1: " + str(round(metrics['results'][metrics['best_model']]['f1_macro'],3)) + " (near-random for 3 classes)")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Records", f"{len(df):,}")
c2.metric("Classes", "3 (balanced)")
c3.metric("Accuracy", f"{metrics['results'][metrics['best_model']]['accuracy']:.3f}")
c4.metric("Macro-F1", f"{metrics['results'][metrics['best_model']]['f1_macro']:.3f}")
st.info("Data-quality note: models perform near random (~33%), indicating no predictive signal in these features/labels. Reported transparently.")

tab1,tab2,tab3 = st.tabs(["Overview","Performance","Classify"])
with tab1:
    f = st.selectbox("Feature", ['Age','Pulse Rate (bpm)','Blood Oxygen (%)','Blood Glucose Level (mg/dL)','systolic_bp','Weight (kg)'])
    st.bar_chart(df.groupby('Predicted Health')[f].mean())
    st.dataframe(df.head(50))
with tab2:
    st.dataframe(pd.DataFrame(metrics['results']).T.style.format('{:.3f}'))
    cols=st.columns(2)
    for col,img,cap in [(cols[0],'confusion_matrix.png','Confusion matrix'),(cols[1],'feature_importance.png','Top drivers'),(cols[0],'eda_distributions.png','Distributions'),(cols[1],'risk_by_factors.png','Risk by factors')]:
        p=ART/img
        if p.exists(): col.image(str(p), caption=cap, use_container_width=True)
with tab3:
    st.subheader("Try a prediction (illustrative)")
    with st.form('p'):
        Age=st.slider('Age', 1, 100, 45)
        Gender=st.selectbox('Gender', sorted(df['Gender'].dropna().unique()))
        Diet=st.selectbox('Diet Quality', sorted(df['Diet Quality'].dropna().unique()))
        Temp=st.number_input('Body Temperature (°C)', 34.0, 42.0, 36.8)
        Pulse=st.number_input('Pulse Rate (bpm)', 40, 180, 75)
        Resp=st.number_input('Respiration Rate (breaths/min)', 8, 40, 16)
        Sys=st.number_input('Systolic BP', 80, 220, 120)
        Dia=st.number_input('Diastolic BP', 40, 140, 80)
        SpO2=st.number_input('Blood Oxygen (%)', 70, 100, 97)
        W=st.number_input('Weight (kg)', 30.0, 200.0, 75.0)
        Glu=st.number_input('Blood Glucose Level (mg/dL)', 50.0, 300.0, 100.0)
        go=st.form_submit_button('Predict')
    if go:
        row=pd.DataFrame([{'Age':Age,'Body Temperature (°C)':Temp,'Pulse Rate (bpm)':Pulse,'Respiration Rate (breaths/min)':Resp,'Blood Oxygen (%)':SpO2,'Weight (kg)':W,'Blood Glucose Level (mg/dL)':Glu,'systolic_bp':Sys,'diastolic_bp':Dia,'Gender':Gender,'Diet Quality':Diet}])
        pred=model.predict(row)[0]
        st.metric('Predicted class', str(pred))
        st.caption('Interpret with caution: model has near-random discrimination on this dataset.')
