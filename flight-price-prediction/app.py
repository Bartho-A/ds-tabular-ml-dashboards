import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import joblib

st.set_page_config(page_title="Flight Price Dashboard", layout="wide")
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

def parse_duration(s):
    try:
        s=str(s).strip()
        if ':' in s:
            h,m=s.split(':'); return int(h)*60+int(m)
        return float(s)
    except: return np.nan

@st.cache_data
def load():
    df=pd.read_csv(DATA/"flight.csv").drop_duplicates()
    df['duration_min']=df['Duration'].apply(parse_duration)
    df['Price ($)']=pd.to_numeric(df['Price ($)'], errors='coerce')
    df['Distance (km)']=pd.to_numeric(df['Distance (km)'], errors='coerce')
    return df.dropna(subset=['Price ($)','duration_min','Distance (km)'])

@st.cache_resource
def load_model():
    p = ART/"model.joblib"
    if p.exists():
        return joblib.load(p)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestRegressor
    df = load()
    target='Price ($)'
    features=['Name','Location','Destination','Class','Aircraft Type','Distance (km)','duration_min']
    X=df[features]; y=df[target]
    cat_cols=['Name','Location','Destination','Class','Aircraft Type']; num_cols=['Distance (km)','duration_min']
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore', min_frequency=50), cat_cols),('num','passthrough',num_cols)])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
    pipe=Pipeline([('pre',pre),('m',RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1, min_samples_leaf=2, max_features='sqrt'))])
    pipe.fit(X_train,y_train)
    return pipe

@st.cache_data
def load_metrics():
    return json.loads((ART/"metrics.json").read_text())

df=load(); metrics=load_metrics(); model=load_model()
best = metrics['best_model']
st.title("Flight Price Prediction Dashboard")
st.caption("Best model: " + best + " | MAE $" + str(round(metrics['results'][best]['mae'])) + " | R2 " + str(round(metrics['results'][best]['r2'],3)))

c1,c2,c3,c4 = st.columns(4)
c1.metric("Flights", f"{len(df):,}")
c2.metric("Median price", f"$" + f"{df['Price ($)'].median():.0f}")
c3.metric("MAE", "$" + str(round(metrics['results'][best]['mae'])))
c4.metric("R2", f"{metrics['results'][best]['r2']:.3f}")

tab1,tab2,tab3 = st.tabs(["Overview","Model performance","Price estimator"])
with tab1:
    f1,f2,f3 = st.columns(3)
    cls = f1.multiselect("Class", sorted(df['Class'].unique()), default=sorted(df['Class'].unique()))
    airline = f2.multiselect("Airline", sorted(df['Name'].unique()), default=sorted(df['Name'].unique())[:5])
    route = f3.selectbox("Route filter (destination)", ["All"]+sorted(df['Destination'].unique().tolist()))
    d=df[df['Class'].isin(cls) & df['Name'].isin(airline)]
    if route!="All": d=d[d['Destination']==route]
    left,right = st.columns(2)
    left.subheader("Median price by class")
    left.bar_chart(d.groupby('Class')['Price ($)'].median())
    right.subheader("Distance vs price (sample)")
    right.scatter_chart(d.sample(min(1000,len(d)), random_state=42), x='Distance (km)', y='Price ($)', color='Class')
    st.dataframe(d.head(50))
with tab2:
    st.dataframe(pd.DataFrame(metrics['results']).T.style.format('{:.3f}'))
    cols=st.columns(2)
    for col,img,cap in [(cols[0],'actual_vs_pred.png','Actual vs predicted'),(cols[1],'residuals.png','Residuals'),(cols[0],'feature_importance.png','Top drivers'),(cols[1],'eda_overview.png','EDA overview')]:
        p=ART/img
        if p.exists(): col.image(str(p), caption=cap, use_container_width=True)
with tab3:
    st.subheader("Estimate a fare")
    with st.form('est'):
        name=st.selectbox('Airline', sorted(df['Name'].unique()))
        loc=st.selectbox('Origin', sorted(df['Location'].unique()))
        dest=st.selectbox('Destination', sorted(df['Destination'].unique()))
        cls2=st.selectbox('Class', sorted(df['Class'].unique()))
        ac=st.selectbox('Aircraft Type', sorted(df['Aircraft Type'].unique()))
        dist=st.number_input('Distance (km)', 100.0, 20000.0, float(df['Distance (km)'].median()))
        dur=st.number_input('Duration (minutes)', 30.0, 2000.0, float(df['duration_min'].median()))
        go=st.form_submit_button('Estimate')
    if go:
        row=pd.DataFrame([{'Name':name,'Location':loc,'Destination':dest,'Class':cls2,'Aircraft Type':ac,'Distance (km)':dist,'duration_min':dur}])
        pred=float(model.predict(row)[0])
        st.metric('Estimated price', f"$ {pred:,.0f}")
        st.caption('Estimate based on historical patterns; actual fares vary by season/booking window.')
