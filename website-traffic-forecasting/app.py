import json
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Website Traffic Forecast", layout="wide")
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
    df=pd.read_csv(DATA/"website_traffic.csv")
    df.columns=[c.strip() for c in df.columns]
    df=df.sort_values('Day')
    return df

@st.cache_data
def load_metrics():
    return json.loads((ART/"metrics.json").read_text())

@st.cache_data
def load_forecast():
    p=ART/"test_forecast.csv"
    return pd.read_csv(p) if p.exists() else None

df=load(); metrics=load_metrics(); fc=load_forecast()
st.title("Website Traffic Forecasting Dashboard")
best=metrics['best_model']
st.caption(f"Best model: {best} | RMSE: {metrics['results'][best]['rmse']:.2f} | MAPE: {metrics['results'][best]['mape_pct']:.2f}%")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Days", f"{len(df):,}")
c2.metric("Avg visitors", f"{df['Visitors'].mean():.0f}")
c3.metric("Best RMSE", f"{metrics['results'][best]['rmse']:.2f}")
c4.metric("Best MAPE", f"{metrics['results'][best]['mape_pct']:.2f}%")

tab1,tab2,tab3 = st.tabs(["Overview","Forecast & performance","What-if"])
with tab1:
    st.subheader("Visitors over time")
    st.line_chart(df.set_index('Day')['Visitors'])
    left,right = st.columns(2)
    left.subheader("By day of week")
    left.bar_chart(df.groupby('Day_of_Week')['Visitors'].mean())
    right.subheader("Promotion lift")
    right.bar_chart(df.groupby('Promotion')['Visitors'].mean())
    st.dataframe(df.tail(50))
with tab2:
    st.dataframe(pd.DataFrame(metrics['results']).T.style.format('{:.3f}'))
    if fc is not None:
        st.subheader("Test-period forecast")
        st.line_chart(fc.set_index('Day')[['Visitors','pred_ridge','pred_rf']])
    cols=st.columns(2)
    for col,img,cap in [(cols[0],'forecast.png','Forecast (test)'),(cols[1],'residuals.png','Residuals'),(cols[0],'feature_importance.png','Feature importance'),(cols[1],'by_dow.png','By day of week')]:
        p=ART/img
        if p.exists(): col.image(str(p), caption=cap, use_container_width=True)
with tab3:
    st.subheader("Simple what-if (Ridge)")
    @st.cache_resource
    def load_bundle():
        p = ART/'model.joblib'
        if p.exists():
            return joblib.load(p)
        from sklearn.linear_model import Ridge
        from sklearn.ensemble import RandomForestRegressor
        dff = load().copy()
        dff.columns=[c.strip() for c in dff.columns]
        dff=dff.sort_values('Day').drop_duplicates('Day').reset_index(drop=True)
        dff['Visitors']=pd.to_numeric(dff['Visitors'], errors='coerce')
        dff=dff.dropna(subset=['Day','Visitors'])
        dow_order=['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
        dff['Day_of_Week']=pd.Categorical(dff['Day_of_Week'], categories=dow_order, ordered=True)
        dff['dow']=dff['Day_of_Week'].cat.codes
        dff['is_weekend']=(dff['dow']>=5).astype(int)
        dff['lag1']=dff['Visitors'].shift(1); dff['lag7']=dff['Visitors'].shift(7)
        dff['roll7']=dff['Visitors'].shift(1).rolling(7).mean(); dff['roll14']=dff['Visitors'].shift(1).rolling(14).mean()
        dff=dff.dropna().copy()
        features=['Day','dow','is_weekend','Holiday','Promotion','lag1','lag7','roll7','roll14']
        X=dff[features]; y=dff['Visitors']; split=int(len(dff)*0.8)
        ridge=Ridge(alpha=1.0).fit(X.iloc[:split], y.iloc[:split])
        rf=RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1, min_samples_leaf=2).fit(X.iloc[:split], y.iloc[:split])
        return {'ridge':ridge,'rf':rf,'features':features}
    bundle=load_bundle()
    ridge=bundle['ridge']; features=bundle['features']
    last=df.iloc[-1]
    with st.form('w'):
        day=int(st.number_input('Day index', int(df['Day'].max())+1, int(df['Day'].max())+365, int(df['Day'].max())+1))
        dow=st.selectbox('Day of week (0=Mon)', list(range(7)), index=int((len(df)%7)))
        holiday=st.selectbox('Holiday', [0,1])
        promo=st.selectbox('Promotion', [0,1])
        lag1=float(st.number_input('Lag1 visitors', 0.0, 2000.0, float(df['Visitors'].iloc[-1])))
        lag7=float(st.number_input('Lag7 visitors', 0.0, 2000.0, float(df['Visitors'].iloc[-7])))
        roll7=float(st.number_input('7-day avg', 0.0, 2000.0, float(df['Visitors'].tail(7).mean())))
        roll14=float(st.number_input('14-day avg', 0.0, 2000.0, float(df['Visitors'].tail(14).mean())))
        go=st.form_submit_button('Forecast')
    if go:
        row=pd.DataFrame([{'Day':day,'dow':dow,'is_weekend':1 if dow>=5 else 0,'Holiday':holiday,'Promotion':promo,'lag1':lag1,'lag7':lag7,'roll7':roll7,'roll14':roll14}])[features]
        pred=float(ridge.predict(row)[0])
        st.metric('Forecast visitors', f"{pred:,.0f}")
