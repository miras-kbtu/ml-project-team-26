"""Prediction and SHAP explanation for one person, used by the app."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.data import FORM_FEATURES, split
from src.pairs import feature_groups

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
CAN_BE_MISSING = ["workclass", "occupation", "native-country"]
UNKNOWN = "Unknown"

# Two people from the test set, rows 9817 and 32993.
EXAMPLE_A = {
    "age": 40, "workclass": "Self-emp-not-inc", "education-num": 15, "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty", "relationship": "Husband", "race": "White", "sex": "Male",
    "capital-gain": 0, "capital-loss": 0, "hours-per-week": 45, "native-country": "United-States"}
EXAMPLE_B = {
    "age": 32, "workclass": "Private", "education-num": 10, "marital-status": "Married-civ-spouse",
    "occupation": "Adm-clerical", "relationship": "Wife", "race": "Black", "sex": "Female",
    "capital-gain": 0, "capital-loss": 0, "hours-per-week": 40, "native-country": "United-States"}


def load_models():
    xgb_pipe = joblib.load(MODELS_DIR / "xgboost.joblib")
    lr_pipe = joblib.load(MODELS_DIR / "lr_shap_pairs.joblib")
    return xgb_pipe, lr_pipe


def form_options():
    """Levels, education names, numeric ranges and a typical person, taken from the training data."""
    X_train = split()[0]
    levels = {}
    for col in X_train.select_dtypes(exclude="number").columns:
        if col in FORM_FEATURES:
            values = X_train[col].value_counts().index.tolist()
            levels[col] = values + [UNKNOWN] if col in CAN_BE_MISSING else values
    education = X_train.groupby("education-num")["education"].first().to_dict()
    numeric = ["age", "education-num", "hours-per-week", "capital-gain", "capital-loss"]
    ranges = {col: (int(X_train[col].min()), int(X_train[col].max())) for col in numeric}
    typical = {col: values[0] for col, values in levels.items()}
    typical.update({col: int(X_train[col].median()) for col in numeric})
    return levels, education, ranges, typical


def person_frame(person):
    """One row with the 12 columns of the Pipeline. Unknown becomes a missing value."""
    row = {col: person[col] for col in FORM_FEATURES}
    row = {col: np.nan if value == UNKNOWN else value for col, value in row.items()}
    return pd.DataFrame([row], columns=FORM_FEATURES)


def predict(pipe, row):
    return float(pipe.predict_proba(row)[0, 1])


def explain(xgb_pipe, explainer, row):
    """SHAP values of the XGBoost model summed per original feature (log-odds)."""
    names = xgb_pipe[:-1].get_feature_names_out()
    encoded = np.asarray(xgb_pipe[:-1].transform(row), dtype=float)
    values = explainer.shap_values(encoded)[0]
    groups = feature_groups(names)
    shown = row.iloc[0].astype(object).where(row.iloc[0].notna(), UNKNOWN)
    return shap.Explanation(
        values=np.array([values[idx].sum() for idx in groups.values()]),
        base_values=float(np.ravel(explainer.expected_value)[0]),
        data=np.array([shown[f] for f in groups], dtype=object),
        feature_names=list(groups),
    )


def top_effects(explanation, n=3):
    """The n features that push up and the n that push down the most."""
    order = np.argsort(explanation.values)
    pairs = [(explanation.feature_names[i], explanation.data[i], explanation.values[i]) for i in order]
    up = [p for p in reversed(pairs) if p[2] > 0][:n]
    down = [p for p in pairs if p[2] < 0][:n]
    return up, down
