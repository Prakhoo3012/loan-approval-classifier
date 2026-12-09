# Loan Approval Classification – AIT511 Project II (Problem 3.7)

End-to-end machine learning project: EDA → preprocessing → 12 model families (with tuning and stacking) →
PCA / K-Means / GMM → final evaluation → interactive Streamlit app.

> Educational project. The app's output is a model prediction on a public, synthetic dataset and is **not** a real
> credit decision.

## Dataset

- **Name:** Loan Approval Classification Data
- **Source:** https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data (file `loan_data.csv`)
- **Size:** 45,000 rows × 14 columns (8 numeric + 5 categorical inputs, 1 target)
- **Target:** `loan_status` (1 = approved, 0 = rejected; ~22 % approved)
- The data is not included in this submission (redistribution is governed by the Kaggle licence). Download it
  from the link above and place it at `data/raw/loan_data.csv` if you want to run the notebook locally.

## Project layout

```
app.py                      Streamlit application
build_report.py             Builds the PDF report from the notebook outputs
requirements.txt            Python dependencies
loanml/features.py          Shared cleaning + feature engineering (used by notebook AND app)
loanml/retrain.py           Rebuilds models/final_pipeline.joblib from saved tuned parameters (fallback)
notebooks/
  loan_approval_kaggle.ipynb   Full analysis / training notebook
models/final_pipeline.joblib   Saved preprocessing + model pipeline (created by the notebook)
reports/                    metrics.json, model_comparison.csv, feature_importance.csv, clustering.csv,
                            kmeans_profiles.csv, figures/*.png  (created by the notebook)
reports/screenshots/        Put your Streamlit screenshots here for the report
data/raw/loan_data.csv      (you download this)
```

## Results (included in this submission)

The notebook has already been executed; `models/` and `reports/` contain its real outputs, so the app and the report
work immediately.

| | |
|---|---|
| Final model | Tuned **LightGBM** (selected by 5-fold CV accuracy on the training split) |
| CV accuracy / F1 / ROC-AUC | 0.9347 / 0.8453 / 0.9786 |
| Held-out test (8,999 rows) | accuracy **0.9375**, precision 0.889, recall 0.822, F1 0.854, ROC-AUC 0.979, PR-AUC 0.944 |
| Baseline (always reject) | accuracy 0.778 |

Compute note: the saved run used `FAST=1` (at most 6 candidates per randomized search), kernel SVC on an 8,000-row
training subsample, and lighter stacking base learners (<= 300 trees, 3 inner folds). Set `FAST = False` / `FAST=0` for the
full search budget (about 30-45 min on Kaggle).
Versions used: Python 3.13, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, pandas 3.0.5, Streamlit 1.68.0.

If the saved model cannot be loaded on another machine (different library versions), the app rebuilds it automatically from the
saved tuned parameters when `data/raw/loan_data.csv` is present (about a minute); or run `python -m loanml.retrain`.
The rebuilt model reproduces the test accuracy (0.9375) exactly.

## 1. Set up

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. (Optional) Re-run the notebook

**Option A – Kaggle (recommended, ~30–45 min):**
1. Create a new Kaggle notebook and upload `notebooks/loan_approval_kaggle.ipynb`.
2. *+ Add Input → Datasets →* search "loan approval classification" (by taweilo).
3. Run all cells. When it finishes, download the `models/`, `reports/` and `loanml/` folders from the
   **Output** tab and copy `models/` and `reports/` into this project folder (overwrite).

**Option B – locally:** put `loan_data.csv` in `data/raw/`, then from inside `notebooks/` run
`jupyter notebook loan_approval_kaggle.ipynb`. Outputs are written to `notebooks/kaggle_output/`; copy its `models/`
and `reports/` folders into the project root. (Set the environment variable `FAST=1` for a quick test run.)

## 3. Run the Streamlit app

```bash
streamlit run app.py
```

The app opens at http://localhost:8501 and loads `models/final_pipeline.joblib` and the files in `reports/`.
Pages: **Predict**, **Model comparison**, **Performance & feature importance**, **Data insights**, **About & limitations**.

## 4. Build the PDF report

1. Screenshots of every app page are already in `reports/screenshots/` (replace them with your own if you like).
2. **Edit the team names / roll numbers** at the top of `build_report.py` (`TEAM`).
3. Run:

```bash
python build_report.py
```

This writes `report/AIT511_Project2_Report.pdf` (already built once with placeholder names), filling the tables (model comparison, final metrics,
confusion matrix, clustering) with the actual numbers from your notebook run.

## Reproducibility

- Fixed seed (`42`), stratified 80/20 train/test split; the test set is used once, after model selection.
- 5-fold stratified CV on the training split for every model; all preprocessing is inside a scikit-learn `Pipeline`
  (fitted per fold, no leakage).
- The decision threshold is chosen from out-of-fold predictions on the training set only.
