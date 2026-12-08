"""Week 4 experiments for the technical report: ablation study and error analysis by group.

Run from the repository root with the project environment:
    .venv/bin/python /path/to/team26_Week4_experiments.py /path/to/ml-project-team-26 /path/to/output_dir
"""
import json
import sys
import time
import warnings
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import Binarizer, FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler
from xgboost import XGBClassifier

from src.data import CV, RANDOM_STATE, SCORING, split

X_train, X_test, y_train, y_test = split()

CAPITAL_COLS = ["capital-gain", "capital-loss"]
CAT_COLS = ["workclass", "marital-status", "relationship", "race", "sex"]
BEST_XGB = dict(subsample=1.0, min_child_weight=1, max_depth=6, learning_rate=0.03, colsample_bytree=0.7,
                n_estimators=536)


def make_preprocessing(splines=True, capital=True, drop=()):
    constant_imputer = lambda: SimpleImputer(strategy="constant", fill_value="Unknown")
    capital_pipeline = (
        make_pipeline(FeatureUnion([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                    ("flag", Binarizer(threshold=0))]), StandardScaler())
        if capital else make_pipeline(StandardScaler()))
    spline_pipeline = (lambda: make_pipeline(SplineTransformer(n_knots=5, degree=3), StandardScaler())
                       if splines else make_pipeline(StandardScaler()))
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["education-num"]),
        ("cat", make_pipeline(constant_imputer(), OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                                                                sparse_output=False)),
         [c for c in CAT_COLS if c not in drop]),
        ("occupation", make_pipeline(constant_imputer(), OneHotEncoder(handle_unknown="ignore", drop=["Unknown"],
                                                                       sparse_output=False)), ["occupation"]),
        ("country", make_pipeline(constant_imputer(), OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                                    min_frequency=0.01, sparse_output=False)),
         ["native-country"]),
        ("capital", capital_pipeline, CAPITAL_COLS),
        ("hours", spline_pipeline(), ["hours-per-week"]),
        ("age", spline_pipeline(), ["age"]),
    ])


def make_selector():
    return SelectFromModel(LogisticRegression(l1_ratio=1, solver="liblinear", C=0.5, max_iter=1000,
                                              random_state=42))


def build(model, selection=True, pca=False, **prep_kwargs):
    steps = [("preprocessing", make_preprocessing(**prep_kwargs))]
    if selection:
        steps.append(("selector", make_selector()))
    if pca:
        steps.append(("pca", PCA(n_components=0.90, random_state=RANDOM_STATE)))
    return Pipeline(steps + [("model", model)])


def evaluate(name, pipe, n_jobs=5):
    start = time.perf_counter()
    cv = cross_val_score(pipe, X_train, y_train, cv=CV, scoring=SCORING, n_jobs=n_jobs)
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    n_features = pipe[:-1].transform(X_train.head(50)).shape[1]
    row = {"experiment": name, "features": int(n_features), "CV PR-AUC": cv.mean(), "CV std": cv.std(),
           "accuracy": float((pred == y_test).mean()),
           "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
           "F1": f1_score(y_test, pred), "ROC-AUC": roc_auc_score(y_test, proba),
           "PR-AUC": average_precision_score(y_test, proba), "MCC": matthews_corrcoef(y_test, pred)}
    print(f"{name}: {n_features} features, CV {cv.mean():.4f} +/- {cv.std():.4f}, test PR-AUC {row['PR-AUC']:.4f}"
          f" ({time.perf_counter() - start:.0f} s)", flush=True)
    return row


def xgb(default=False):
    return XGBClassifier(random_state=RANDOM_STATE, n_jobs=4) if default else \
        XGBClassifier(**BEST_XGB, random_state=RANDOM_STATE, n_jobs=4)


def lr():
    return LogisticRegression(C=30, max_iter=3000)


xgb_rows = [
    evaluate("Full pipeline (tuned XGBoost)", build(xgb())),
    evaluate("No feature selection (65 features)", build(xgb(), selection=False)),
    evaluate("Default hyperparameters", build(xgb(default=True))),
    evaluate("No capital-gain/loss log and flag", build(xgb(), capital=False)),
    evaluate("No splines for age and hours", build(xgb(), splines=False)),
    evaluate("Without sex and race", build(xgb(), drop=("sex", "race"))),
]
lr_rows = [
    evaluate("Full pipeline (LR, C = 30)", build(lr())),
    evaluate("No feature selection (65 features)", build(lr(), selection=False)),
    evaluate("Default C = 1", build(LogisticRegression(max_iter=3000))),
    evaluate("No capital-gain/loss log and flag", build(lr(), capital=False)),
    evaluate("No splines for age and hours", build(lr(), splines=False)),
    evaluate("With PCA (90% variance)", build(lr(), pca=True)),
    evaluate("Without sex and race", build(lr(), drop=("sex", "race"))),
]

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(xgb_rows).to_csv(OUT / "ablation_xgboost.csv", index=False)
pd.DataFrame(lr_rows).to_csv(OUT / "ablation_logreg.csv", index=False)

best = joblib.load(REPO / "models" / "xgboost.joblib")
proba = best.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
actual = y_test.to_numpy()
errors = X_test.copy()
errors["actual"], errors["pred"], errors["proba"] = actual, pred, proba
errors["FN"] = (actual == 1) & (pred == 0)
errors["FP"] = (actual == 0) & (pred == 1)
errors["age group"] = pd.cut(errors["age"], [16, 25, 35, 50, 65, 90])


def group_table(col):
    t = errors.groupby(col, observed=True).agg(rows=("actual", "size"), positives=("actual", "sum"),
                                                FN=("FN", "sum"), FP=("FP", "sum"))
    t["share of >50K"] = t["positives"] / t["rows"]
    t["recall"] = 1 - t["FN"] / t["positives"]
    t["FP rate"] = t["FP"] / (t["rows"] - t["positives"])
    t["share of rows"] = t["rows"] / len(errors)
    return t.round(3)


group_tables = {col: group_table(col) for col in ["sex", "race", "marital-status", "native-country"]}
for col, table in group_tables.items():
    table.to_csv(OUT / f"errors_by_{col}.csv")
    print(col)
    print(table, flush=True)

confident = {
    "false negatives": errors[errors["FN"]].nsmallest(4, "proba"),
    "false positives": errors[errors["FP"]].nlargest(4, "proba"),
}
columns = ["age", "workclass", "education-num", "marital-status", "occupation", "relationship", "race", "sex",
           "capital-gain", "capital-loss", "hours-per-week", "native-country", "proba"]
for kind, table in confident.items():
    table[columns].to_csv(OUT / f"confident_{kind.replace(' ', '_')}.csv")
    print(kind)
    print(table[columns].to_string(), flush=True)

married = errors["marital-status"].eq("Married-civ-spouse")
summary = {
    "test_rows": int(len(errors)), "FN": int(errors["FN"].sum()), "FP": int(errors["FP"].sum()),
    "recall_married": float(1 - errors[married & (actual == 1)]["FN"].mean()),
    "recall_not_married": float(1 - errors[~married & (actual == 1)]["FN"].mean()),
    "confident_errors_p_lt_0.1_FN": int(((errors["FN"]) & (proba < 0.1)).sum()),
    "confident_errors_p_gt_0.9_FP": int(((errors["FP"]) & (proba > 0.9)).sum()),
}
(OUT / "error_summary.json").write_text(json.dumps(summary, indent=2))
print(summary)
