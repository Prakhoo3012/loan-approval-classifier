"""Shared data-cleaning and feature-engineering code.

Used by both the training notebook and the Streamlit app, so the saved pipeline
and the app always transform inputs in exactly the same way.
"""
import numpy as np
import pandas as pd

TARGET = "loan_status"  # 1 = approved, 0 = rejected

NUMERIC_RAW = [
    "person_age", "person_income", "person_emp_exp", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
    "credit_score",
]
CATEGORICAL = [
    "person_gender", "person_education", "person_home_ownership",
    "loan_intent", "previous_loan_defaults_on_file",
]
EDU_ORDER = ["High School", "Associate", "Bachelor", "Master", "Doctorate"]

ENGINEERED = [
    "log_income", "log_loan_amnt", "loan_to_income", "interest_burden",
    "exp_to_age", "hist_to_age", "edu_level",
]
NUMERIC = NUMERIC_RAW + ENGINEERED


def load_raw(path):
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning that does not look at the target.

    * Drops impossible ages (> 100 years, 7 rows - clear data-entry errors).
    * Drops exact duplicates (none in the current file, kept for safety).
    """
    df = df.copy()
    df = df[df["person_age"] <= 100]
    df = df.drop_duplicates()
    return df.reset_index(drop=True)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, row-wise feature engineering (no fitted state => no leakage)."""
    X = X.copy()
    inc = X["person_income"].clip(lower=1)
    X["log_income"] = np.log1p(inc)
    X["log_loan_amnt"] = np.log1p(X["loan_amnt"])
    # exact ratio (the provided loan_percent_income is rounded to 2 d.p.)
    X["loan_to_income"] = X["loan_amnt"] / inc
    # yearly interest cost as a share of income
    X["interest_burden"] = X["loan_amnt"] * X["loan_int_rate"] / 100 / inc
    X["exp_to_age"] = X["person_emp_exp"] / X["person_age"].clip(lower=18)
    X["hist_to_age"] = X["cb_person_cred_hist_length"] / X["person_age"].clip(lower=18)
    X["edu_level"] = X["person_education"].map({e: i for i, e in enumerate(EDU_ORDER)}).fillna(2)
    return X
