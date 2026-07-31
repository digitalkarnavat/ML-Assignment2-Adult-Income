# Adult Income Classification — ML Assignment 2

**Name:** Ayush Anil Karnavat
**BITS ID:** 2025DA04045
**Programme:** M.Tech (AIML/DSE), BITS Pilani WILP
**Course:** Machine Learning — Assignment 2

---

## a. Problem Statement

The goal of this project is to build and compare multiple classification models
that predict whether an individual's **annual income exceeds $50,000** based on
demographic and employment attributes collected in the US Census. This is a
**binary classification problem** (`<=50K` vs `>50K`). Six classifiers are trained
on the same dataset, evaluated using six standard metrics, and demonstrated
through an interactive Streamlit web application deployed on Streamlit
Community Cloud.

---

## b. Dataset Description

- **Name:** Adult / Census Income Dataset
- **Source:** UCI Machine Learning Repository
  (mirror used: `jbrownlee/Datasets` GitHub repository — original data:
  <https://archive.ics.uci.edu/ml/datasets/adult>)
- **Task type:** Binary classification (`income`: `<=50K` / `>50K`)
- **Raw size:** 48,842 instances, 14 attributes
- **After cleaning:** 45,222 instances (rows with `?` missing values dropped),
  13 features + 1 target (`fnlwgt`, a census sampling weight, was dropped as it
  is not a genuine predictive feature)
- **Meets assignment minimums:** ✅ 13 features (≥ 12 required), ✅ 45,222 instances (≥ 500 required)

**Features used:**

| Feature | Type | Description |
|---|---|---|
| age | numeric | Age of the individual |
| workclass | categorical | Type of employer (Private, Self-emp, Government, etc.) |
| education | categorical | Highest education level |
| education_num | numeric | Education level encoded as a number |
| marital_status | categorical | Marital status |
| occupation | categorical | Occupation category |
| relationship | categorical | Relationship role in the household |
| race | categorical | Race |
| sex | categorical | Sex |
| capital_gain | numeric | Capital gains recorded |
| capital_loss | numeric | Capital losses recorded |
| hours_per_week | numeric | Hours worked per week |
| native_country | categorical | Country of origin |
| **income** (target) | categorical | `<=50K` or `>50K` |

Preprocessing: numeric features were standardized (`StandardScaler`);
categorical features were one-hot encoded (`OneHotEncoder`). All preprocessing
is wrapped inside a single `sklearn` `Pipeline` per model, so the saved
`.joblib` files take raw feature columns directly as input.

---

## c. GitHub Repository Link

> ⚠️ **TO DO (Ayush):** Replace with your actual repository link after pushing.

`https://github.com/<your-username>/<your-repo-name>`

---

## d. Models Used

All 6 models are trained on the same dataset (80/20 stratified train/test split,
`random_state=42`) and evaluated on the same held-out test set.

> **Note:** The assignment brief lists 5 named models (Logistic Regression,
> Decision Tree, kNN, Naive Bayes, Random Forest) in Step 2 but says
> "all 6 ML models" — to satisfy the "6 models" requirement literally, a
> **Gradient Boosting Classifier** (a second ensemble method) has been added
> alongside Random Forest.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8430 | 0.9016 | 0.7291 | 0.5834 | 0.6482 | 0.5544 |
| Decision Tree | 0.8499 | 0.8857 | 0.7453 | 0.5990 | 0.6642 | 0.5746 |
| kNN | 0.8394 | 0.8930 | 0.7030 | 0.6093 | 0.6528 | 0.5514 |
| Naive Bayes | 0.6190 | 0.8390 | 0.3874 | 0.9242 | 0.5460 | 0.3888 |
| Random Forest (Ensemble) | 0.8553 | 0.9125 | 0.7860 | 0.5718 | 0.6620 | 0.5846 |
| Gradient Boosting (Ensemble) | 0.8604 | 0.9168 | 0.7881 | 0.5972 | 0.6795 | 0.6017 |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong, stable baseline (AUC 0.90) since income vs. these features is largely linearly separable after one-hot encoding; slightly lower recall on the minority (`>50K`) class due to class imbalance (~25% positive). |
| Decision Tree | Slightly better accuracy and MCC than Logistic Regression by capturing non-linear splits (e.g., education × hours-per-week interactions), but has the lowest AUC among tree-based models, indicating some overfitting to the training split despite depth control. |
| kNN | Performs comparably to Logistic Regression; sensitive to the high-dimensional one-hot encoded space (curse of dimensionality), and computationally the most expensive model to serve since it must store the full training set. |
| Naive Bayes | Weakest accuracy and precision by far — the conditional independence assumption is badly violated (e.g., education and education_num are perfectly correlated; occupation and workclass are related). However, it achieves by far the **highest recall (0.92)**, meaning it is aggressive about flagging the `>50K` class, at the cost of many false positives. |
| Random Forest (Ensemble) | Improves over a single Decision Tree by averaging many trees, reducing variance — better AUC and MCC, and the second-best overall model. |
| Gradient Boosting (Ensemble) | **Best performing model overall** — highest Accuracy, AUC, F1, and MCC. Sequential boosting corrects prior errors, handling the mixed numeric/categorical feature set and class imbalance more effectively than any other model tested. |
| **Overall Winner for this dataset** | **Gradient Boosting (Ensemble)** — best balance of accuracy (0.86), discrimination ability (AUC 0.917), and agreement-adjusted-for-chance performance (MCC 0.602). |

---

## Repository Structure

```
project-folder/
│-- app.py                     # Streamlit application
│-- requirements.txt
│-- README.md
│-- test_data.csv              # held-out test sample used in the app/experiments
│-- model/
│   │-- prepare_data.py        # data cleaning script
│   │-- train_models.py        # trains all 6 models + computes metrics
│   │-- metrics.json           # saved comparison metrics
│   │-- preprocessor.joblib
│   │-- label_encoder.joblib
│   │-- model_logistic_regression.joblib
│   │-- model_decision_tree.joblib
│   │-- model_knn.joblib
│   │-- model_naive_bayes.joblib
│   │-- model_random_forest_ensemble.joblib
│   │-- model_gradient_boosting_ensemble.joblib
```

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then upload `test_data.csv` in the sidebar and pick a model from the dropdown
to see live metrics, a confusion matrix, and a classification report.

## Live App

> ⚠️ **TO DO (Ayush):** Add your Streamlit Community Cloud link here after deployment.

`https://<your-app-name>.streamlit.app`
