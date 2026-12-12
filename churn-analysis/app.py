import json
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Churn Risk Dashboard", layout="wide")
BASE = Path(__file__).parent
ART = BASE / "artifacts"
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
def load_data():
    a = pd.read_csv(DATA / "business-case-study.csv")
    b = pd.read_csv(DATA / "churn-rate-prediction.csv")
    a["source"] = "main"; b["source"] = "holdout"
    return a, b

@st.cache_resource
def load_model():
    p = ART / "model.joblib"
    if p.exists():
        return joblib.load(p)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import RandomForestClassifier
    a,_b = load_data()
    main = a.drop_duplicates(subset=['CustomerId']).copy()
    main = main.drop(columns=['RowNumber','Surname'], errors='ignore')
    X=main.drop(columns=['Exited','CustomerId','source'], errors='ignore'); y=main['Exited']
    cat_cols = X.select_dtypes(include='object').columns.tolist()
    num_cols = X.select_dtypes(exclude='object').columns.tolist()
    pre = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),('num', StandardScaler(), num_cols)])
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    pipe=Pipeline([('pre',pre),('model',RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', n_jobs=-1))])
    pipe.fit(X_train,y_train)
    return pipe

@st.cache_data
def load_metrics():
    return json.loads((ART / "metrics.json").read_text())

a, b = load_data()
metrics = load_metrics()
model = load_model()

st.title("Bank Customer Churn Risk Dashboard")
st.caption("Best model: " + metrics["best_model"] + " | Test ROC-AUC: " + str(round(metrics["results"][metrics["best_model"]]["roc_auc"], 3)))

# KPIs
c1,c2,c3,c4 = st.columns(4)
c1.metric("Customers (main)", f"{len(a):,}")
c2.metric("Churn rate", f"{a['Exited'].mean():.1%}")
c3.metric("ROC-AUC", f"{metrics['results'][metrics['best_model']]['roc_auc']:.3f}")
c4.metric("PR-AUC", f"{metrics['results'][metrics['best_model']]['pr_auc']:.3f}")

tab1, tab2, tab3 = st.tabs(["Overview", "Drivers & performance", "Score a customer"])

with tab1:
    f1,f2,f3 = st.columns(3)
    geo = f1.multiselect("Geography", sorted(a["Geography"].unique()), default=sorted(a["Geography"].unique()))
    gender = f2.multiselect("Gender", sorted(a["Gender"].unique()), default=sorted(a["Gender"].unique()))
    active = f3.selectbox("Active member", ["All", "Active", "Inactive"])
    d = a[a["Geography"].isin(geo) & a["Gender"].isin(gender)]
    if active == "Active": d = d[d["IsActiveMember"]==1]
    if active == "Inactive": d = d[d["IsActiveMember"]==0]
    left, right = st.columns(2)
    left.subheader("Churn rate by geography")
    left.bar_chart(d.groupby("Geography")["Exited"].mean())
    right.subheader("Churn rate by age band")
    tmp = d.copy(); tmp["age_band"] = pd.cut(tmp["Age"], bins=[18,30,40,50,60,100]).astype(str)
    right.bar_chart(tmp.groupby("age_band", observed=True)["Exited"].mean())
    st.subheader("Sample data")
    st.dataframe(d.head(50))

with tab2:
    st.subheader("Model performance (test)")
    st.dataframe(pd.DataFrame(metrics["results"]).T.style.format("{:.3f}"))
    cols = st.columns(2)
    for col, img, cap in [(cols[0],"roc_curve.png","ROC curve"), (cols[1],"pr_curve.png","PR curve"), (cols[0],"confusion_matrix.png","Confusion matrix"), (cols[1],"feature_importance.png","Top features")]:
        p = ART / img
        if p.exists(): col.image(str(p), caption=cap, use_container_width=True)

with tab3:
    st.subheader("Single-customer risk scorer")
    with st.form("score"):
        c1,c2,c3 = st.columns(3)
        CreditScore = c1.slider("CreditScore", 350, 900, 650)
        Geography = c1.selectbox("Geography", sorted(a["Geography"].unique()))
        Gender = c1.selectbox("Gender", sorted(a["Gender"].unique()))
        Age = c1.slider("Age", 18, 92, 40)
        Tenure = c2.slider("Tenure", 0, 10, 3)
        Balance = c2.number_input("Balance", 0.0, 300000.0, 60000.0)
        NumOfProducts = c2.slider("NumOfProducts", 1, 4, 1)
        HasCrCard = c3.selectbox("HasCrCard", [0,1], index=1)
        IsActiveMember = c3.selectbox("IsActiveMember", [0,1], index=1)
        EstimatedSalary = c3.number_input("EstimatedSalary", 0.0, 250000.0, 50000.0)
        go = st.form_submit_button("Score risk")
    if go:
        row = pd.DataFrame([{"CreditScore":CreditScore,"Geography":Geography,"Gender":Gender,"Age":Age,"Tenure":Tenure,"Balance":Balance,"NumOfProducts":NumOfProducts,"HasCrCard":HasCrCard,"IsActiveMember":IsActiveMember,"EstimatedSalary":EstimatedSalary}])
        prob = float(model.predict_proba(row)[0,1])
        st.metric("Churn probability", f"{prob:.1%}")
        st.progress(min(max(prob,0.0),1.0))
        st.write("Recommendation:", "High risk — prioritise retention outreach." if prob>=0.5 else "Lower risk — monitor.")
    st.divider()
    st.subheader("Batch scoring demo (holdout file)")
    st.dataframe(pd.read_csv(ART / "holdout_scored.csv").head(50))
