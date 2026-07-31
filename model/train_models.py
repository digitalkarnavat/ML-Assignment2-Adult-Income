"""
train_models.py
----------------
Trains 6 classification models on the cleaned Adult Income dataset:
    1. Logistic Regression
    2. Decision Tree Classifier
    3. K-Nearest Neighbors Classifier
    4. Gaussian Naive Bayes
    5. Random Forest (Ensemble - Bagging)
    6. Gradient Boosting (Ensemble - Boosting)

For each model, computes: Accuracy, AUC, Precision, Recall, F1, MCC
Saves:
    model/*.joblib          -> trained pipelines (preprocessing + model)
    model/metrics.json      -> comparison table used by the Streamlit app and README
    model/preprocessor.joblib
"""

import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
import joblib

RANDOM_STATE = 42

NUMERIC_FEATURES = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL_FEATURES = [
    "workclass", "education", "marital_status", "occupation",
    "relationship", "race", "sex", "native_country"
]

def build_preprocessor():
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
        "kNN": KNeighborsClassifier(n_neighbors=15),
        "Naive Bayes": GaussianNB(),
        "Random Forest (Ensemble)": RandomForestClassifier(
            n_estimators=150, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting (Ensemble)": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def evaluate(y_true, y_pred, y_prob):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "AUC": round(roc_auc_score(y_true, y_prob), 4),
        "Precision": round(precision_score(y_true, y_pred), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
        "F1": round(f1_score(y_true, y_pred), 4),
        "MCC": round(matthews_corrcoef(y_true, y_pred), 4),
    }


def main():
    df = pd.read_csv("data/adult_clean.csv")

    le = LabelEncoder()
    y = le.fit_transform(df["income"])  # <=50K -> 0, >50K -> 1
    X = df.drop(columns=["income"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    joblib.dump(preprocessor, "preprocessor.joblib")
    joblib.dump(le, "label_encoder.joblib")

    results = {}
    models = get_models()

    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics = evaluate(y_test, y_pred, y_prob)
        results[name] = metrics
        print(name, metrics)

        filename = "model_" + name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".joblib"
        joblib.dump(pipe, filename)

    with open("metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved all models and metrics.json")


if __name__ == "__main__":
    main()
