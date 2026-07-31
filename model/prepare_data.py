"""
prepare_data.py
----------------
Loads the raw 'Adult Income' dataset (UCI Census Income), cleans it,
and produces:
    data/adult_clean.csv   -> full cleaned dataset used for training
    test_data.csv          -> a held-out sample used for testing / Streamlit upload demo

Dataset source: UCI Machine Learning Repository - "Adult" / "Census Income" dataset
Mirror used: https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income"
]

def load_and_clean(raw_path="adult-all.csv"):
    df = pd.read_csv(raw_path, header=None, names=COLUMNS, skipinitialspace=True)

    # Replace '?' markers with NaN and drop rows with missing values
    df = df.replace("?", pd.NA)
    df = df.dropna().reset_index(drop=True)

    # Clean target column and drop the trailing period found in some rows
    df["income"] = df["income"].astype(str).str.replace(".", "", regex=False).str.strip()

    # Drop fnlwgt: it's a census sampling weight, not a predictive feature
    df = df.drop(columns=["fnlwgt"])

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = load_and_clean("adult-all.csv")
    print("Cleaned shape:", df.shape)
    print(df["income"].value_counts())

    df.to_csv("data/adult_clean.csv", index=False)

    # Create a stratified test_data.csv (used for the Streamlit app upload/demo,
    # and submitted in the GitHub repo as required test data)
    _, test_df = train_test_split(
        df, test_size=0.10, stratify=df["income"], random_state=42
    )
    test_df.to_csv("../test_data.csv", index=False)
    print("Wrote data/adult_clean.csv and ../test_data.csv")
    print("Test sample shape:", test_df.shape)
