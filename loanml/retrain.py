"""Rebuild models/final_pipeline.joblib from the saved tuned hyper-parameters.

Only needed if the saved pickle cannot be loaded (different scikit-learn / lightgbm version on another machine).
It re-creates the final pipeline exactly as the notebook did: same cleaning, same 80/20 stratified split (seed 42),
same preprocessing, same tuned parameters (read from reports/model_comparison.csv), same threshold (metrics.json).

Usage:  python -m loanml.retrain            (needs data/raw/loan_data.csv)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from loanml.features import CATEGORICAL, NUMERIC, TARGET, add_features, clean, load_raw

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "LightGBM": lambda: LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1),
    "XGBoost": lambda: XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric="logloss"),
    "HistGradientBoosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_jobs=-1, random_state=SEED),
}


def retrain(data_path=None, out_path=None):
    data_path = Path(data_path or ROOT / "data" / "raw" / "loan_data.csv")
    out_path = Path(out_path or ROOT / "models" / "final_pipeline.joblib")
    if not data_path.exists():
        raise FileNotFoundError(f"{data_path} not found - download loan_data.csv (see README) first.")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    name = metrics["final_model"]
    base = next((k for k in MODELS if name.startswith(k)), None)
    if base is None:
        raise ValueError(f"retrain supports single tuned models only, not '{name}'. Re-run the notebook instead.")
    comp = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    params = json.loads(comp.loc[comp.model == name, "config"].iloc[0])

    df = clean(load_raw(data_path))
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    ct = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    prep = Pipeline([("fe", FunctionTransformer(add_features)), ("ct", ct)])
    pipe = Pipeline([("prep", prep), ("model", MODELS[base]().set_params(**params))]).fit(X_tr, y_tr)
    out_path.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "threshold": float(metrics["threshold"]), "model_name": name,
                 "feature_columns": list(X.columns)}, out_path)
    return out_path


if __name__ == "__main__":
    print("saved", retrain())
