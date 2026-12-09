"""Build the AIT511 Project II PDF report from the notebook outputs.

Usage:  python build_report.py
Reads:  reports/metrics.json, model_comparison.csv, feature_importance.csv, clustering.csv,
        kmeans_profiles.csv, figures/*.png, screenshots/*.png|jpg
Writes: report/AIT511_Project2_Report.pdf
"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (CondPageBreak, Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

# ----------------------------------------------------------------- EDIT THESE
TEAM = [  # (name, roll number)
    ("Member 1", "ID-0000"),
    ("Member 2", "ID-0000"),
    ("Member 3", "ID-0000"),
    ("Member 4", "ID-0000"),
]
TITLE = "Loan Approval Classification"
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
REP = ROOT / "reports"
FIG = REP / "figures"
SHOTS = REP / "screenshots"
OUT = ROOT / "report"
OUT.mkdir(exist_ok=True)

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13, spaceAfter=4)
SM = ParagraphStyle("SM", parent=B, fontSize=7.5, leading=9.5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8, textColor=colors.grey, alignment=1)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=14, bulletIndent=4)

story = []


def p(t, style=B):
    story.append(Paragraph(t, style))


def bullets(items):
    for t in items:
        story.append(Paragraph(t, BUL, bulletText="•"))


def img(path, width=15 * cm, caption=None):
    path = Path(path)
    if not path.exists():
        p(f"<i>[figure {path.name} not found - run the notebook]</i>", CAP)
        return
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(path)).getSize()
    story.append(Image(str(path), width=width, height=width * h / w))
    if caption:
        p(caption, CAP)


def table(df, col_widths=None, font=7.5, header_bg="#2b8cbe"):
    data = [list(df.columns)] + [[("" if pd.isna(v) else str(v)) for v in r] for r in df.astype(object).values.tolist()]
    data = [[Paragraph(c, SM) if len(c) > 18 else c for c in r] for r in data]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f7fb")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t)
    story.append(Spacer(1, 6))


def load_json(name):
    f = REP / name
    return json.loads(f.read_text()) if f.exists() else None


def load_csv(name):
    f = REP / name
    return pd.read_csv(f) if f.exists() else None


metrics = load_json("metrics.json")
comp = load_csv("model_comparison.csv")
imp = load_csv("feature_importance.csv")
clus = load_csv("clustering.csv")
prof = load_csv("kmeans_profiles.csv")

# ================================================================== Title page
story.append(Spacer(1, 3 * cm))
story.append(Paragraph("AIT511 - Machine Learning", ParagraphStyle("t0", parent=H2, alignment=1)))
story.append(Paragraph("Course Project II", ParagraphStyle("t1", parent=H2, alignment=1)))
story.append(Spacer(1, 1 * cm))
story.append(Paragraph(TITLE, ParagraphStyle("t2", parent=H1, fontSize=24, alignment=1, leading=28)))
story.append(Paragraph("Problem 3.7 - Binary classification of loan approval",
                       ParagraphStyle("t3", parent=B, alignment=1, fontSize=12)))
story.append(Spacer(1, 1.5 * cm))
table(pd.DataFrame(TEAM, columns=["Team member", "Roll no."]), col_widths=[9 * cm, 5 * cm], font=10)
story.append(Spacer(1, 1 * cm))
p("Submission date: 10 December 2026", ParagraphStyle("d", parent=B, alignment=1))
story.append(PageBreak())

# ================================================================== 1. Problem
p("1. Problem statement and motivation", H1)
p("Financial institutions must decide quickly and consistently whether to approve loan applications. "
  "We build a binary classifier that predicts the approval outcome (<b>loan_status</b>: 1 = approved, "
  "0 = rejected) from applicant and loan attributes such as income, employment experience, credit score, "
  "loan amount, interest rate, home ownership, loan purpose and prior defaults. The project follows the full workflow: "
  "dataset verification, EDA, leakage-safe preprocessing, comparison of the course's model families, "
  "dimensionality reduction and clustering, final evaluation on an untouched test set, and a Streamlit application.")
p("The task statement also asks us to analyse missing values, categorical features, class imbalance and the "
  "consequences of wrong predictions; each is discussed in the sections below.")

# ================================================================== 2. Dataset
p("2. Dataset", H1)
table(pd.DataFrame([
    ["Name", "Loan Approval Classification Data"],
    ["Source", "https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data (file loan_data.csv)"],
    ["Records / columns", "45,000 rows x 14 columns (8 numeric + 5 categorical inputs + target)"],
    ["Target", "loan_status (1 = approved, 0 = rejected); about 22.2 % approved"],
    ["Numeric inputs", "person_age, person_income, person_emp_exp, loan_amnt, loan_int_rate, "
                       "loan_percent_income, cb_person_cred_hist_length, credit_score"],
    ["Categorical inputs", "person_gender, person_education, person_home_ownership, loan_intent, "
                           "previous_loan_defaults_on_file"],
], columns=["Item", "Description"]), col_widths=[3.5 * cm, 13 * cm], font=8.5)
p("<b>Justification.</b> The dataset is listed in the project's public catalogue for problem 3.7, has a direct "
  "approval-status target (unlike German Credit or Home Credit, which model default risk), is large enough for "
  "meaningful experimentation (the UCI Credit Approval set has only 690 rows) and mixes numeric and categorical "
  "attributes. <b>Caveat:</b> the dataset is a published synthetic/simulated collection, so it is suitable for a "
  "methodological exercise but not as evidence about real lending behaviour. It has no explicit loan-term column; "
  "loan amount, interest rate and loan-to-income ratio play the role of loan-size information.")

# ================================================================== 3. EDA
p("3. Exploratory data analysis", H1)
bullets([
    "<b>Structure and missing values.</b> No missing values and no duplicate rows in this release, so no imputation "
    "was needed. The pipeline still uses <i>handle_unknown='ignore'</i> for categories so unseen values at prediction "
    "time do not crash the app. (The smaller UCI Credit Approval data does contain missing values; "
    "this release does not.)",
    "<b>Class imbalance.</b> Only about 22 % of applications are approved, so an always-reject classifier already "
    "reaches about 78 % accuracy. We therefore report F1, recall, ROC-AUC and PR-AUC beside accuracy, and use "
    "stratified splits/CV.",
    "<b>Outliers / impossible values.</b> 7 rows have age above 100 (up to 144), which are data-entry errors and were "
    "removed. Income is strongly right-skewed (maximum about 7.2 M) but plausible, so rows were kept and a "
    "log-income feature added.",
    "<b>Numeric features vs. target.</b> loan_percent_income and loan_int_rate separate the classes most clearly "
    "(approved applications have higher rates and larger loan-to-income ratios); lower income is associated "
    "with approval. Credit score, age, experience and credit-history length overlap heavily between classes and are "
    "weak individual predictors.",
    "<b>Categorical features.</b> <i>previous_loan_defaults_on_file = Yes</i> corresponds to <b>0 approvals out of "
    "22,858</b> applicants: a deterministic rule and the strongest single feature. For the 'No' group the approval "
    "rate is about 45 %, so the real modelling difficulty lies inside that half. Renters and 'OTHER' home ownership "
    "are approved far more often than owners and mortgage holders. Gender and education show almost no difference.",
    "<b>Correlations.</b> person_age, person_emp_exp and cb_person_cred_hist_length are highly correlated "
    "(about 0.8-0.95); loan_percent_income is the ratio of loan amount to income. Target correlations: "
    "previous default (-0.54), loan_percent_income (+0.38), loan_int_rate (+0.33), income (-0.14).",
])
p("The EDA figures (distributions, boxplots, correlation heat-map) are produced by the notebook "
  "<i>notebooks/loan_approval_kaggle.ipynb</i>, Part A.")

# ================================================================== 4. Preprocessing
p("4. Preprocessing and feature engineering", H1)
table(pd.DataFrame([
    ["No missing values / duplicates", "No imputation; duplicate removal kept for safety"],
    ["7 impossible ages (> 100)", "Rows dropped (target-independent cleaning)"],
    ["Skewed income and loan amount", "log1p features; StandardScaler on all numeric columns"],
    ["loan_percent_income rounded to 2 d.p.", "Exact loan_to_income and interest_burden engineered"],
    ["Correlated age / experience / history", "Ratios exp_to_age and hist_to_age; tree models handle collinearity"],
    ["5 categorical columns", "One-hot encoding (handle_unknown='ignore') + ordinal edu_level"],
    ["~22 % positives", "Stratified split and CV; class_weight='balanced' tested; decision threshold tuned"],
], columns=["Finding", "Action"]), col_widths=[6 * cm, 10.5 * cm], font=8.5)
p("<b>Leakage control.</b> Feature engineering is deterministic and row-wise (no fitted state). Scaling and one-hot "
  "encoding are fitted inside a scikit-learn Pipeline, so each CV fold sees only its own training data. A stratified "
  "80/20 split holds out the test set, which is used once at the end. The decision threshold is chosen from "
  "out-of-fold predictions of the training set only. The same <i>loanml.features</i> module is imported by the "
  "notebook and the Streamlit app, so training and serving transformations are identical.")

# ================================================================== 5. Models
p("5. Models experimented with", H1)
p("All models share the same preprocessing pipeline and the same 5-fold stratified CV on the training set "
  "(seed 42). Hyper-parameter search used RandomizedSearchCV optimising accuracy; for tuned models the reported score "
  "is a fresh CV evaluation of the best configuration.")
p("<b>Compute budget.</b> To fit the available hardware, the saved run used at most 6 candidates per randomized search "
  "(FAST mode), trained and tuned the kernel SVC on an 8,000-row stratified subsample of the training split, and capped the "
  "stacking base learners at 300 trees with 3 inner folds. These choices can slightly understate the best achievable "
  "score of the tuned models and of the SVC; a full-budget run is a single switch in the notebook (FAST = False).")

NOTES = {
    "Majority class (baseline)": "Lower bound; shows why accuracy alone is misleading with 22 % positives.",
    "Logistic Regression": "Linear decision boundary; interpretable; cannot capture the previous-default rule and "
                           "loan-to-income interactions as well as trees.",
    "Gaussian Naive Bayes": "Assumes conditionally independent Gaussian features; violated by correlated "
                            "and one-hot inputs.",
    "LDA": "Linear boundary with shared covariance; affected by correlated features.",
    "Decision Tree": "Captures rules and interactions; unpruned trees overfit, depth/leaf limits help.",
    "Random Forest": "Bagging reduces tree variance; robust with little tuning.",
    "Gradient Boosting (sklearn)": "Sequential boosting; strong baseline for tabular data.",
    "HistGradientBoosting": "Fast histogram-based boosting; strong default performance.",
    "SVC (RBF)": "Non-linear kernel; costly on 36k rows and sensitive to C/gamma.",
    "XGBoost": "Regularised boosting; benefits from tuning of depth, learning rate and subsampling.",
    "LightGBM": "Leaf-wise boosting; fastest of the boosted models.",
    "Stacking": "Logistic-regression meta-learner over tuned XGB/LGBM/HGB/RF out-of-fold predictions.",
    "PCA(95%) + Logistic Regression": "PCA as preprocessing; tests whether dimensionality reduction helps a linear model.",
    "PCA(95%) + LightGBM": "PCA as preprocessing; rotation can hide the axis-aligned rules trees use.",
}


def note_for(name):
    for k, v in NOTES.items():
        if name.startswith(k):
            return v
    return ""


if comp is not None:
    c = comp.copy()
    c["Observation"] = c["model"].map(note_for)
    c["Config"] = c["config"].astype(str).str.slice(0, 110)
    c["Acc"] = c["cv_accuracy"].map(lambda v: f"{v:.4f}")
    show = c[["model", "Config", "Acc", "Observation"]].rename(columns={"model": "Model"})
    table(show, col_widths=[3.6 * cm, 5.2 * cm, 1.4 * cm, 6.3 * cm], font=7)
    p("<i>Acc = mean 5-fold CV accuracy (training split). Full metrics are in Section 6.</i>", CAP)
else:
    p("<i>reports/model_comparison.csv not found - run the notebook and copy reports/ here.</i>")

p("<b>PCA.</b> PCA was applied to the preprocessed training matrix. The number of components needed for 95 % of the "
  "variance and the effect of PCA as a preprocessing step are shown in the comparison table. PCA is a "
  "variance-based rotation that does not use the target, so it can discard directions that matter for classification; "
  "it is therefore evaluated but not used in the final model.")
img(FIG / "pca_variance.png", 8 * cm, "Figure: cumulative explained variance of PCA")
img(FIG / "pca_scatter.png", 8 * cm, "Figure: training data on the first two principal components")
p("<b>K-Means / GMM.</b> Clusters were fitted on the preprocessed training features for k = 2...8; K-Means is "
  "assessed with silhouette score and inertia, GMM with BIC. The clusters are used for profiling applicants, not for "
  "prediction.")
if clus is not None:
    table(clus, col_widths=[2 * cm, 4 * cm, 4 * cm, 4 * cm], font=8)
if clus is not None:
    k_best = clus.loc[clus.kmeans_silhouette.idxmax()]
    p(f"<b>Interpretation.</b> The silhouette score is highest at k = {int(k_best.k)} but only {k_best.kmeans_silhouette:.2f}, "
      "and the GMM BIC keeps improving as k grows without a clear elbow: the applicants do not form well-separated "
      "natural groups. Clustering is therefore used only descriptively.")
if prof is not None:
    p("K-Means (k = 4) cluster profiles (income and loan are medians; others are means / shares):")
    table(prof.round(3), font=7)
    hi, lo = prof.loc[prof.approval_rate.idxmax()], prof.loc[prof.approval_rate.idxmin()]
    p(f"Approval rates differ strongly between clusters ({lo.approval_rate:.1%} to {hi.approval_rate:.1%}); the "
      f"highest-approval cluster has the largest median loan ({hi.loan:,.0f}) and a higher mean interest rate "
      f"({hi.rate:.1f} %), consistent with the EDA. A cluster index could be added as a feature, but the boosted trees "
      "already capture these interactions.")

# ================================================================== 6. Evaluation
story.append(CondPageBreak(8 * cm))
p("6. Model comparison, evaluation and discussion", H1)
if comp is not None:
    cols = ["model", "cv_accuracy", "cv_f1", "cv_roc_auc", "cv_precision", "cv_recall"]
    t = comp[cols].copy()
    for cc in cols[1:]:
        t[cc] = t[cc].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    t.columns = ["Model", "Accuracy", "F1", "ROC-AUC", "Precision", "Recall"]
    p("Consolidated comparison (5-fold stratified CV, training split, sorted by accuracy):")
    table(t, col_widths=[6.4 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm], font=7.5)
    img(FIG / "model_comparison.png", 11 * cm, "Figure: CV accuracy of all models (dark = tuned/stacked)")

    base = comp[comp.model != "Majority class (baseline)"]
    best = base.iloc[0]
    lin = base[base.model.str.contains("Logistic|LDA|Naive", regex=True)]
    ens = base[base.model.str.contains("Boosting|XGB|LightGBM|Forest|Stacking", regex=True)]
    txt = f"<b>Discussion.</b> The best CV accuracy is {best['cv_accuracy']:.4f} ({best['model']}). "
    if len(lin) and len(ens):
        txt += (f"The best linear/probabilistic model reaches {lin['cv_accuracy'].max():.4f} versus "
                f"{ens['cv_accuracy'].max():.4f} for the best tree ensemble"
                f", a gap of {100 * (ens['cv_accuracy'].max() - lin['cv_accuracy'].max()):.1f} percentage points. ")
    txt += ("Differences among the top tuned boosted models are small relative to the fold-to-fold standard deviation, "
            "so the choice among them is partly a matter of simplicity and stability. The accuracy baseline of about "
            "78 % shows how much of every score is explained by the class prior alone.")
    p(txt)

if comp is not None:
    g = lambda m, col="cv_accuracy": float(comp.loc[comp.model == m, col].iloc[0]) if (comp.model == m).any() else None
    kf = []
    gnb, lrb, lr2 = g("Gaussian Naive Bayes"), g("Logistic Regression (L2, balanced)"), g("Logistic Regression (L2)")
    if gnb is not None:
        kf.append(f"<b>Naive Bayes</b> reaches recall {g('Gaussian Naive Bayes', 'cv_recall'):.3f} but precision only "
                  f"{g('Gaussian Naive Bayes', 'cv_precision'):.3f} (accuracy {gnb:.3f}): it labels far too many applications as "
                  "approved because its conditional-independence assumption is violated by correlated and one-hot features.")
    if lrb is not None and lr2 is not None:
        kf.append(f"<b>Class weighting</b> in logistic regression ('balanced') raises recall from "
                  f"{g('Logistic Regression (L2)', 'cv_recall'):.3f} to {g('Logistic Regression (L2, balanced)', 'cv_recall'):.3f} "
                  f"but lowers precision ({g('Logistic Regression (L2)', 'cv_precision'):.3f} to "
                  f"{g('Logistic Regression (L2, balanced)', 'cv_precision'):.3f}) and accuracy "
                  f"({lr2:.3f} to {lrb:.3f}); it trades error types rather than improving the ranking (ROC-AUC unchanged).")
    for plain, pcam in [("Logistic Regression (L2)", "PCA(95%) + Logistic Regression"), ("LightGBM", "PCA(95%) + LightGBM")]:
        if g(plain) is not None and g(pcam) is not None:
            kf.append(f"<b>PCA</b> before {plain.split(' (')[0]}: accuracy {g(pcam):.4f} vs {g(plain):.4f} without PCA "
                      f"({100 * (g(pcam) - g(plain)):+.2f} pp) - PCA does not help here.")
    st_ = g("Stacking (XGB+LGBM+HGB+RF -> LR)")
    singles = comp[comp.model.isin(["XGBoost (tuned)", "LightGBM (tuned)", "HistGradientBoosting (tuned)", "Random Forest (tuned)"])]
    if st_ is not None and len(singles):
        kf.append(f"<b>Stacking</b> ({st_:.4f}) is not better than the best single tuned model "
                  f"({singles.cv_accuracy.max():.4f}) while costing far more to train, so a single boosted model is preferred.")
    if kf:
        p("<b>Key findings.</b>")
        bullets(kf)

p("<b>Metrics.</b> Accuracy is the headline metric for model selection (as in the notebook) but is complemented by "
  "precision, recall, F1, ROC-AUC and PR-AUC because only about 22 % of cases are positive. PR-AUC is "
  "sensitive to performance on the minority class, whereas ROC-AUC is threshold-independent.")

# ================================================================== 7. Final model
story.append(CondPageBreak(9 * cm))
p("7. Final model selection and test results", H1)
if metrics is not None:
    p(f"The final model is <b>{metrics['final_model']}</b>, selected by highest CV accuracy among the tuned "
      f"boosted models, random forest and the stacking ensemble. The decision threshold "
      f"({metrics['threshold']}) was chosen on out-of-fold predictions of the training set. The model was then refit on "
      f"the full training set ({metrics['n_train']:,} rows) and evaluated <b>once</b> on the held-out test set "
      f"({metrics['n_test']:,} rows).")
    table(pd.DataFrame([
        ["Accuracy", metrics["test_accuracy"]], ["Accuracy at threshold 0.5", metrics["test_accuracy_at_0.5"]],
        ["Precision", metrics["test_precision"]], ["Recall", metrics["test_recall"]],
        ["F1-score", metrics["test_f1"]], ["ROC-AUC", metrics["test_roc_auc"]],
        ["PR-AUC (average precision)", metrics["test_pr_auc"]],
    ], columns=["Metric (test set)", "Value"]).assign(Value=lambda d: d["Value"].map(lambda v: f"{v:.4f}")),
        col_widths=[8 * cm, 4 * cm], font=9)
    tn, fp, fn, tp = [int(v) for row in metrics["confusion_matrix"] for v in row]
    p(f"<b>Confusion matrix:</b> TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}. "
      f"<b>Cost of errors:</b> a false positive ({fp} cases) means approving an application that the "
      f"labels reject - in lending this is often the more expensive error, as it risks credit losses. A false negative "
      f"({fn} cases) rejects an eligible applicant, which costs the lender business and harms the applicant. The "
      f"threshold can be moved to favour one error over the other.")
    a = Table([[Image(str(FIG / "confusion_matrix.png"), width=6.5 * cm, height=5.8 * cm)
                if (FIG / "confusion_matrix.png").exists() else "",
                Image(str(FIG / "roc_pr.png"), width=9.5 * cm, height=3.8 * cm)
                if (FIG / "roc_pr.png").exists() else ""]])
    story.append(a)
    p("Figure: confusion matrix, ROC and precision-recall curves on the test set", CAP)
else:
    p("<i>reports/metrics.json not found - run the notebook and copy reports/ here.</i>")

if imp is not None:
    imp = imp.rename(columns={imp.columns[0]: "feature"}).sort_values("importance", ascending=False)
    top = ", ".join(f"{r.feature} ({r.importance:.3f})" for r in imp.head(4).itertuples())
    p(f"<b>Feature importance</b> (permutation importance on the test set; drop in accuracy when a raw input column is "
      f"shuffled). The model relies mostly on: {top}. Gender and education contribute almost nothing:")
    table(imp.head(8).assign(importance=lambda d: d.importance.round(4)),
          col_widths=[7 * cm, 3 * cm], font=8.5)
    img(FIG / "feature_importance.png", 10 * cm)
    p("Importance describes what the model relies on, not causal effects.")

# ================================================================== 8. Streamlit
p("8. Streamlit application", H1)
p("The app (<i>app.py</i>) loads the saved pipeline (<i>models/final_pipeline.joblib</i>) so that cleaning, "
  "feature engineering, scaling and encoding are identical to training. Run it with <i>streamlit run app.py</i>. "
  "Pages:")
bullets([
    "<b>Predict</b> - form for applicant, loan and credit-history inputs; shows the predicted class, approval "
    "probability, class-probability chart and derived ratios.",
    "<b>Model comparison</b> - table and bar charts of every model's CV metrics.",
    "<b>Performance &amp; feature importance</b> - test-set metrics, confusion matrix, ROC / PR curves, "
    "permutation importance.",
    "<b>Data insights</b> - PCA and clustering results.",
    "<b>About &amp; limitations</b> - problem, intended use, ethical notes.",
])
shots = sorted(list(SHOTS.glob("*.png")) + list(SHOTS.glob("*.jpg")) + list(SHOTS.glob("*.jpeg")))
if shots:
    for s in shots:
        img(s, 15 * cm, f"Screenshot: {s.stem}")
else:
    p("<i>[Add screenshots to reports/screenshots/ and re-run build_report.py]</i>")

# ================================================================== 9. Limitations
p("9. Limitations, ethical considerations and improvements", H1)
bullets([
    "<b>Synthetic data.</b> Patterns are cleaner than in real lending data; results do not transfer to real "
    "decisions.",
    "<b>Label semantics.</b> loan_status is an approval label, not a repayment outcome, so the model imitates "
    "past decisions and any bias in them. In this data approved applications have higher interest rates and "
    "loan-to-income ratios, which would be unusual for real approval policies.",
    "<b>Interest rate as a feature.</b> loan_int_rate is among the most important inputs, but in practice a lender "
    "often sets the rate after assessing risk, so using it to predict the approval decision may leak part of the "
    "outcome into the inputs. A model for use before pricing should be re-validated without it.",
    "<b>Deterministic default rule.</b> All applicants with a previous default were rejected; the model "
    "reproduces this rule, and performance on the remaining half is the real test.",
    "<b>Fairness.</b> Gender and education are inputs. They show almost no signal here, but a real system "
    "should exclude or audit protected attributes and check group-wise error rates.",
    "<b>Class imbalance and thresholds.</b> The threshold maximises accuracy; a lender should set it from "
    "the actual cost of false positives and false negatives.",
    "<b>No temporal split.</b> The data have no timestamp, so we cannot test robustness to drift.",
    "<b>Improvements.</b> Cost-sensitive threshold selection, probability calibration, SHAP explanations, "
    "fairness auditing, validation on a second dataset (e.g. UCI Credit Approval).",
])
p("This project is an educational exercise and is not a credit decision system.")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "AIT511 Project II - Loan Approval Classification")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT / "AIT511_Project2_Report.pdf"), pagesize=A4, leftMargin=2 * cm,
                        rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="AIT511 Project II - Loan Approval Classification")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", OUT / "AIT511_Project2_Report.pdf")
