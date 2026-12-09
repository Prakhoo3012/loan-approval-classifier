"""Streamlit app – Loan Approval Classification (AIT511 Project II, Problem 3.7).

Run with:  streamlit run app.py
Needs:     models/final_pipeline.joblib  and the files in reports/ (created by the notebook).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Importing this module is required: the saved pipeline references loanml.features.add_features
from loanml.features import EDU_ORDER  # noqa: F401

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "final_pipeline.joblib"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

st.set_page_config(page_title="Loan Approval Classifier", page_icon="🏦", layout="wide")


# ----------------------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """Load the saved pipeline. If it was pickled with other library versions and cannot be loaded, rebuild it from
    the saved tuned parameters (needs data/raw/loan_data.csv; takes about a minute)."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    try:
        from loanml.retrain import retrain
        return joblib.load(retrain())
    except Exception:
        return None


@st.cache_data
def load_csv(name):
    p = REPORTS / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_metrics():
    p = REPORTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def show_figure(name, caption=None):
    p = FIG / f"{name}.png"
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"`reports/figures/{name}.png` not found – run the notebook first.")


bundle = load_model()
metrics = load_metrics()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🏦 Loan Approval")
page = st.sidebar.radio(
    "Navigate",
    ["Predict", "Model comparison", "Performance & feature importance",
     "Data insights", "About & limitations"],
)
if bundle is not None:
    st.sidebar.success(f"Model: {bundle['model_name']}\n\nThreshold: {bundle['threshold']:.2f}")
else:
    st.sidebar.error("Model could not be loaded. Put loan_data.csv in data/raw/ and run "
                     "`python -m loanml.retrain` (or re-run the notebook), then restart the app.")
st.sidebar.caption("Educational demo on a public synthetic dataset – not a real credit decision.")


# ----------------------------------------------------------------------------- Predict
def page_predict():
    st.title("Loan application – approval prediction")
    st.write("Enter the applicant and loan details. The trained pipeline applies the same cleaning and "
             "feature engineering used in training and returns an approval probability.")
    if bundle is None:
        st.warning("Model file missing – see the sidebar.")
        return

    with st.form("applicant"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Applicant")
            age = st.number_input("Age (years)", 18, 100, 30)
            gender = st.selectbox("Gender", ["female", "male"])
            education = st.selectbox("Education", EDU_ORDER, index=2)
            income = st.number_input("Annual income ($)", 1000, 10_000_000, 60_000, step=1000)
            emp_exp = st.number_input("Employment experience (years)", 0, 80, 5)
            home = st.selectbox("Home ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
        with c2:
            st.subheader("Loan")
            amount = st.number_input("Loan amount ($)", 500, 1_000_000, 10_000, step=500)
            intent = st.selectbox("Loan purpose", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
                                                   "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
            rate = st.number_input("Interest rate (%)", 1.0, 30.0, 11.0, step=0.1)
        with c3:
            st.subheader("Credit history")
            score = st.number_input("Credit score", 300, 850, 650)
            hist = st.number_input("Credit history length (years)", 0, 60, 4)
            prev_default = st.selectbox("Previous loan default on file?", ["No", "Yes"])
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return

    lpi = round(amount / max(income, 1), 2)  # same definition as the dataset column
    row = pd.DataFrame([{
        "person_age": float(age), "person_gender": gender, "person_education": education,
        "person_income": float(income), "person_emp_exp": int(emp_exp), "person_home_ownership": home,
        "loan_amnt": float(amount), "loan_intent": intent, "loan_int_rate": float(rate),
        "loan_percent_income": lpi, "cb_person_cred_hist_length": float(hist),
        "credit_score": int(score), "previous_loan_defaults_on_file": prev_default,
    }])[bundle["feature_columns"]]

    proba = float(bundle["pipeline"].predict_proba(row)[0, 1])
    thr = float(bundle["threshold"])
    approved = proba >= thr

    st.divider()
    left, right = st.columns([1, 1])
    with left:
        if approved:
            st.success("### ✅ Predicted: APPROVED")
        else:
            st.error("### ❌ Predicted: REJECTED")
        st.metric("Approval probability", f"{proba:.1%}", help=f"Decision threshold = {thr:.2f}")
        st.progress(min(max(proba, 0.0), 1.0))
        st.caption(f"Approved if probability ≥ {thr:.2f}. Confidence in the predicted class: "
                   f"{max(proba, 1 - proba):.1%}.")
    with right:
        st.write("**Class probabilities**")
        st.bar_chart(pd.DataFrame({"probability": [1 - proba, proba]}, index=["Rejected", "Approved"]))

    with st.expander("Derived inputs and notes"):
        st.write(f"Loan-to-income ratio: **{amount / max(income, 1):.2%}**  |  "
                 f"Yearly interest burden: **{amount * rate / 100 / max(income, 1):.2%}** of income")
        if prev_default == "Yes":
            st.info("In the training data every applicant with a previous default was rejected, so the model "
                    "treats this as an almost deterministic rejection.")
        if lpi > 0.5:
            st.info("Loan-to-income above 50 % is outside the typical range of the training data.")


# ----------------------------------------------------------------------------- Model comparison
def page_comparison():
    st.title("Model comparison")
    comp = load_csv("model_comparison.csv")
    if comp is None:
        st.info("reports/model_comparison.csv not found – run the notebook first.")
        return
    st.write("All scores are **5-fold stratified cross-validation** results on the 80 % training split. "
             "The test set was not used for selection.")
    cols = [c for c in ["model", "config", "cv_accuracy", "cv_f1", "cv_roc_auc", "cv_precision",
                        "cv_recall", "note"] if c in comp.columns]
    st.dataframe(comp[cols], width="stretch", hide_index=True)

    chart = comp[comp.model != "Majority class (baseline)"].sort_values("cv_accuracy")
    st.subheader("CV accuracy by model")
    st.bar_chart(chart.set_index("model")["cv_accuracy"], horizontal=True)
    metric = st.selectbox("Compare another metric", ["cv_f1", "cv_roc_auc", "cv_precision", "cv_recall"])
    st.bar_chart(chart.set_index("model")[metric], horizontal=True)
    show_figure("model_comparison")


# ----------------------------------------------------------------------------- Performance
def page_performance():
    st.title("Final model performance (held-out test set)")
    if metrics is None:
        st.info("reports/metrics.json not found – run the notebook first.")
        return
    st.write(f"**Final model:** {metrics['final_model']}  |  decision threshold {metrics['threshold']}")
    c = st.columns(6)
    for col, (label, key) in zip(c, [("Accuracy", "test_accuracy"), ("Precision", "test_precision"),
                                     ("Recall", "test_recall"), ("F1", "test_f1"),
                                     ("ROC-AUC", "test_roc_auc"), ("PR-AUC", "test_pr_auc")]):
        col.metric(label, f"{metrics[key]:.3f}")

    cm = np.array(metrics["confusion_matrix"])
    tn, fp, fn, tp = cm.ravel()
    a, b = st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        show_figure("confusion_matrix")
        st.caption(f"False positives (bad loans approved): {fp}  |  False negatives (good applicants rejected): {fn}")
    with b:
        st.subheader("ROC and Precision-Recall")
        show_figure("roc_pr")

    st.subheader("Permutation feature importance")
    imp = load_csv("feature_importance.csv")
    if imp is not None:
        imp = imp.rename(columns={imp.columns[0]: "feature"}).set_index("feature")
        st.bar_chart(imp["importance"].sort_values(), horizontal=True)
        st.caption("Drop in test accuracy when the feature is shuffled. This shows what the model relies on, "
                   "not causal effects.")
    else:
        show_figure("feature_importance")


# ----------------------------------------------------------------------------- Data insights
def page_insights():
    st.title("Data insights: PCA and clustering")
    a, b = st.columns(2)
    with a:
        st.subheader("PCA explained variance")
        show_figure("pca_variance")
    with b:
        st.subheader("First two principal components")
        show_figure("pca_scatter")
    st.write("PCA needs many components to retain variance and the classes overlap in 2-D, so it is not used in "
             "the final model (see the comparison table for PCA + LR / LightGBM).")
    cl = load_csv("clustering.csv")
    if cl is not None:
        st.subheader("K-Means / GMM model selection")
        st.dataframe(cl, hide_index=True)
        st.line_chart(cl.set_index("k")[["gmm_bic"]])
    prof = load_csv("kmeans_profiles.csv")
    if prof is not None:
        st.subheader("K-Means (k=4) cluster profiles")
        st.dataframe(prof, hide_index=True)


# ----------------------------------------------------------------------------- About
def page_about():
    st.title("About, intended use and limitations")
    st.markdown("""
**Problem.** Predict whether a loan application is approved (binary classification) from applicant and loan
attributes: income, employment experience, credit score, loan amount, interest rate, home ownership,
loan purpose and previous defaults.

**Data.** Kaggle *Loan Approval Classification Data* (45,000 applications, ~22 % approved). It is a
synthetic dataset, so the patterns are cleaner than real lending data.

**Method.** Feature engineering + scaling/one-hot encoding inside a scikit-learn `Pipeline`, 12 model families
compared with 5-fold stratified CV, tuned gradient-boosted trees and a stacking ensemble, final evaluation once on a
held-out 20 % test set.

**Intended use.** Teaching demonstration of an end-to-end ML workflow.

**Limitations and ethics.**
- Not a real credit decision tool: the data are synthetic and approval labels may not reflect real policy.
- False positives (approving a risky applicant) cost money; false negatives (rejecting a good applicant) cost
  business and can harm applicants – the threshold trades one for the other.
- Applicants with a previous default are always rejected in the data; the model reproduces this rule.
- Gender and education are inputs in the dataset; they show almost no signal, but any real system must be
  audited for fairness and legal compliance before using such attributes.
- Predictions say nothing about *why* an application was approved (association, not causation).
""")


{"Predict": page_predict, "Model comparison": page_comparison,
 "Performance & feature importance": page_performance, "Data insights": page_insights,
 "About & limitations": page_about}[page]()
