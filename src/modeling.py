"""Preprocessing pipelines, model definitions and evaluation helpers.

Everything that learns from data (imputation values, scaling statistics,
one-hot categories, model parameters) sits inside a scikit-learn Pipeline, so
it is fitted on the training folds only during cross-validation.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config
from src.features import BINARY_FEATURES, NOMINAL_FEATURES, NUMERIC_FEATURES, ORDINAL_FEATURES


def build_preprocessor(features):
    """ColumnTransformer for any subset of the model features.

    nominal  -> most-frequent imputation + one-hot encoding (unknown categories ignored)
    numeric  -> median imputation + standardisation
    ordinal  -> median imputation + standardisation (codes keep their order)
    binary   -> most-frequent imputation, kept as 0/1
    """
    nominal = [f for f in features if f in NOMINAL_FEATURES]
    numeric = [f for f in features if f in NUMERIC_FEATURES]
    ordinal = [f for f in features if f in ORDINAL_FEATURES]
    binary = [f for f in features if f in BINARY_FEATURES]
    transformers = []
    if nominal:
        transformers.append(("nominal", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), nominal))
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if ordinal:
        transformers.append(("ordinal", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), ordinal))
    if binary:
        transformers.append(("binary", SimpleImputer(strategy="most_frequent"), binary))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def base_models():
    """The six classifiers with their starting (untuned) settings."""
    rs = config.RANDOM_STATE
    return {
        "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=5000, solver="liblinear", random_state=rs),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=rs),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=rs, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, random_state=rs,
                                 eval_metric="logloss", n_jobs=-1),
    }


def make_pipeline(model, features):
    """Preprocessing + model in one object, so it can be cross-validated and saved as a whole."""
    return Pipeline([("preprocess", build_preprocessor(features)), ("model", model)])


def classification_metrics(y_true, proba, threshold=0.5):
    """All evaluation metrics for one set of predicted probabilities and a decision threshold.
    Positive class (1) = "would consider purchasing refurbished products more"."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan,
        "average_precision": average_precision_score(y_true, proba),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def best_threshold(y_true, proba, grid=np.round(np.arange(0.20, 0.81, 0.01), 2)):
    """Decision threshold that maximises macro-F1 (to be used on development data only)."""
    scores = [f1_score(y_true, (proba >= t).astype(int), average="macro") for t in grid]
    best = int(np.argmax(scores))
    return float(grid[best]), pd.Series(scores, index=grid, name="macro_f1")


def bootstrap_ci(y_true, proba, threshold, n_boot=1000, seed=config.RANDOM_STATE,
                 metrics=("macro_f1", "balanced_accuracy", "roc_auc")):
    """95% bootstrap confidence intervals for test-set metrics (resampling respondents)."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = classification_metrics(y_true[idx], proba[idx], threshold)
        rows.append({k: m[k] for k in metrics})
    boot = pd.DataFrame(rows)
    return boot.quantile([0.025, 0.975]).T.rename(columns={0.025: "ci_low", 0.975: "ci_high"})
