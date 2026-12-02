"""Pairwise interaction terms for logistic regression, ranked by XGBoost SHAP interaction values."""
from itertools import combinations

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import hash as data_hash
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import FORM_FEATURES

_rankings = {}


def feature_of(column, features=FORM_FEATURES):
    """Original feature of an encoded column, e.g. 'cat__marital-status_Divorced' -> 'marital-status'."""
    part = column.split("__")[-1]
    for f in sorted(features, key=len, reverse=True):
        if part == f or part.startswith(f + "_"):
            return f
    raise ValueError(f"cannot find the original feature of {column}")


def feature_groups(columns):
    """Positions of the encoded columns of each original feature."""
    groups = {}
    for i, column in enumerate(columns):
        groups.setdefault(feature_of(column), []).append(i)
    return groups


def grouped_interactions(booster, X, groups):
    """SHAP interaction values of an XGBoost model summed per original feature, shape (rows, F, F)."""
    inter = booster.predict(xgb.DMatrix(np.asarray(X, dtype=float)), pred_interactions=True)[:, :-1, :-1]
    G = np.zeros((inter.shape[1], len(groups)))
    for g, idx in enumerate(groups.values()):
        G[idx, g] = 1
    return G.T @ inter @ G


def shap_pair_scores(X, y, groups, xgb_params=None, n_rows=2000, random_state=42):
    """Mean |SHAP interaction value| of every pair of original features (log-odds units)."""
    model = xgb.XGBClassifier(**{"n_jobs": 1, **(xgb_params or {})}, random_state=random_state)
    model.fit(np.asarray(X, dtype=float), y)
    rows = X.sample(min(n_rows, len(X)), random_state=random_state)
    per_feature = grouped_interactions(model.get_booster(), rows, groups)
    score = np.abs(per_feature + per_feature.transpose(0, 2, 1)).mean(axis=0)

    names = list(groups)
    pairs = [(names[a], names[b], score[a, b]) for a, b in combinations(range(len(names)), 2)]
    return pd.DataFrame(pairs, columns=["feature_1", "feature_2", "score"]).sort_values(
        "score", ascending=False, ignore_index=True)


class ShapPairs(TransformerMixin, BaseEstimator):
    """Adds the products of the top-k feature pairs to the encoded columns.

    A pair of original features (A, B) adds one column for every encoded column of A
    times every encoded column of B, so two one-hot features give crossed categories.
    method="shap" ranks the pairs with an XGBoost fitted on the data passed to fit,
    method="random" takes k random pairs (the control).
    """

    def __init__(self, k=5, method="shap", xgb_params=None, n_rows=2000, random_state=42):
        self.k = k
        self.method = method
        self.xgb_params = xgb_params
        self.n_rows = n_rows
        self.random_state = random_state

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ShapPairs needs a DataFrame, use set_output(transform='pandas')")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.groups_ = feature_groups(X.columns)

        if self.method == "shap":
            key = data_hash((X.to_numpy(), np.asarray(y), self.xgb_params, self.n_rows, self.random_state))
            if key not in _rankings:
                _rankings[key] = shap_pair_scores(X, y, self.groups_, self.xgb_params, self.n_rows, self.random_state)
            self.scores_ = _rankings[key]
            ranked = list(zip(self.scores_["feature_1"], self.scores_["feature_2"]))
        elif self.method == "random":
            all_pairs = list(combinations(self.groups_, 2))
            order = np.random.default_rng(self.random_state).permutation(len(all_pairs))
            ranked = [all_pairs[i] for i in order]
        else:
            raise ValueError(f"unknown method {self.method}")

        self.pairs_ = ranked[:self.k]
        self.products_ = [(i, j) for a, b in self.pairs_ for i in self.groups_[a] for j in self.groups_[b]]
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        if self.products_:
            i, j = np.array(self.products_).T
            values = np.hstack([values, values[:, i] * values[:, j]])
        return values

    def get_feature_names_out(self, input_features=None):
        names = self.feature_names_in_
        return np.array(list(names) + [f"{names[i]} x {names[j]}" for i, j in self.products_], dtype=object)
