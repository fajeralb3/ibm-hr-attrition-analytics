"""Employee Attrition Predictor - simple Streamlit app (CW2, Section 4.8).
Run:  pip install streamlit scikit-learn pandas
      streamlit run app.py        (keep WA_Fn-UseC_-HR-Employee-Attrition.csv beside this file)
"""
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
DROP = ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]

@st.cache_resource
def train():
    df = pd.read_csv(DATA).drop(columns=DROP)
    y = df["Attrition"].map({"No": 0, "Yes": 1})
    X = df.drop(columns="Attrition")
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes(include="number").columns.tolist()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    A, B = pre.fit_transform(X_tr), pre.transform(X_te)
    models = {
        "Logistic Regression (tuned)": LogisticRegression(C=10, max_iter=1000),
        "Random Forest (tuned)": RandomForestClassifier(n_estimators=100, max_depth=5,
                                  min_samples_split=2, class_weight="balanced", random_state=42),
    }
    scores = {}
    for name, m in models.items():
        m.fit(A, y_tr); p = m.predict(B)
        scores[name] = {"Accuracy": accuracy_score(y_te, p), "Precision": precision_score(y_te, p),
                        "Recall": recall_score(y_te, p), "F1-score": f1_score(y_te, p)}
    return X, pre, models, pd.DataFrame(scores).T

X, pre, models, scores = train()
st.title("Employee Attrition Predictor")
st.caption("IBM HR Analytics dataset - Logistic Regression and Random Forest")

choice = st.sidebar.selectbox("Model", list(models))
inp = {}
for col in X.columns:
    if not pd.api.types.is_numeric_dtype(X[col]):
        inp[col] = st.sidebar.selectbox(col, sorted(X[col].unique()))
    else:
        lo, hi, med = int(X[col].min()), int(X[col].max()), int(X[col].median())
        inp[col] = st.sidebar.slider(col, lo, hi, med) if hi - lo <= 200 else \
                   st.sidebar.number_input(col, lo, hi, med)

if st.button("Predict attrition risk"):
    prob = models[choice].predict_proba(pre.transform(pd.DataFrame([inp])))[0, 1]
    st.metric("Probability of leaving", f"{prob:.1%}")
    if prob >= 0.5:
        st.error("High risk of attrition")
    else:
        st.success("Low risk of attrition")

st.subheader("Test-set results (20% hold-out)")
st.dataframe(scores.style.format("{:.4f}"))
st.bar_chart(scores.T, stack=False)
