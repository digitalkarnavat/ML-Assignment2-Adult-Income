"""
app.py - Streamlit App for Adult Income Classification
Assignment 2 - BITS Pilani M.Tech (AIML/DSE) - Machine Learning
Author: Ayush Anil Karnavat (BITS ID: 2025DA04045)

Features:
    a. Dataset upload option (CSV)
    b. Model selection dropdown
    c. Display of evaluation metrics
    d. Confusion matrix / classification report
"""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

st.set_page_config(page_title="Adult Income Classifier", layout="wide")

MODEL_FILES = {
    "Logistic Regression": "model/model_logistic_regression.joblib",
    "Decision Tree": "model/model_decision_tree.joblib",
    "kNN": "model/model_knn.joblib",
    "Naive Bayes": "model/model_naive_bayes.joblib",
    "Random Forest (Ensemble)": "model/model_random_forest_ensemble.joblib",
    "Gradient Boosting (Ensemble)": "model/model_gradient_boosting_ensemble.joblib",
}

REQUIRED_COLUMNS = [
    "age", "workclass", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country", "income"
]


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_resource
def load_label_encoder():
    return joblib.load("model/label_encoder.joblib")


@st.cache_data
def load_training_metrics():
    with open("model/metrics.json") as f:
        return json.load(f)


st.title("🧑\u200d💼 Adult Income Classification — Model Demo")
st.caption(
    "BITS Pilani M.Tech (AIML/DSE) — Machine Learning Assignment 2 | "
    "Ayush Anil Karnavat | 2025DA04045"
)

st.markdown(
    """
This app demonstrates **6 classification models** trained on the
[UCI Adult / Census Income dataset](https://archive.ics.uci.edu/ml/datasets/adult)
to predict whether a person's income exceeds **$50K/year**.
"""
)

with st.sidebar:
    st.header("⚙️ Controls")
    model_name = st.selectbox("Select a model", list(MODEL_FILES.keys()))
    uploaded_file = st.file_uploader("Upload test data (CSV)", type=["csv"])
    st.markdown("---")
    st.markdown(
        "**Expected columns:**\n\n"
        + ", ".join(REQUIRED_COLUMNS)
    )
    st.markdown(
        "Use the provided `test_data.csv` from the repo if you don't have your own file."
    )

tab1, tab2 = st.tabs(["📊 Evaluate on Uploaded Data", "🏆 Training-time Model Comparison"])

with tab1:
    if uploaded_file is None:
        st.info("👈 Upload a CSV file (e.g. `test_data.csv` from the repo) to evaluate the selected model.")
    else:
        try:
            df = pd.read_csv(uploaded_file)
            missing = set(REQUIRED_COLUMNS) - set(df.columns)
            if missing:
                st.error(f"Uploaded CSV is missing required columns: {missing}")
            else:
                st.success(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns.")
                st.dataframe(df.head(10))

                le = load_label_encoder()
                y_true = le.transform(df["income"].astype(str).str.replace(".", "", regex=False).str.strip())
                X = df.drop(columns=["income"])

                model = load_model(MODEL_FILES[model_name])
                y_pred = model.predict(X)
                y_prob = model.predict_proba(X)[:, 1]

                metrics = {
                    "Accuracy": accuracy_score(y_true, y_pred),
                    "AUC": roc_auc_score(y_true, y_prob),
                    "Precision": precision_score(y_true, y_pred),
                    "Recall": recall_score(y_true, y_pred),
                    "F1": f1_score(y_true, y_pred),
                    "MCC": matthews_corrcoef(y_true, y_pred),
                }

                st.subheader(f"📈 Evaluation Metrics — {model_name}")
                cols = st.columns(6)
                for col, (k, v) in zip(cols, metrics.items()):
                    col.metric(k, f"{v:.4f}")

                col_a, col_b = st.columns(2)

                with col_a:
                    st.subheader("Confusion Matrix")
                    cm = confusion_matrix(y_true, y_pred)
                    fig, ax = plt.subplots(figsize=(4, 3.5))
                    sns.heatmap(
                        cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=le.classes_, yticklabels=le.classes_, ax=ax
                    )
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    st.pyplot(fig)

                with col_b:
                    st.subheader("Classification Report")
                    report = classification_report(
                        y_true, y_pred, target_names=le.classes_, output_dict=True
                    )
                    st.dataframe(pd.DataFrame(report).transpose().round(3))

        except Exception as e:
            st.error(f"Could not process the uploaded file: {e}")

with tab2:
    st.subheader("Comparison table (held-out 20% test split at training time)")
    metrics_dict = load_training_metrics()
    comp_df = pd.DataFrame(metrics_dict).T
    comp_df.index.name = "Model"
    st.dataframe(comp_df.style.highlight_max(axis=0, color="lightgreen"))

    st.bar_chart(comp_df[["Accuracy", "AUC", "F1", "MCC"]])
