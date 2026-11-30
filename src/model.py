"""Обучение и сравнение моделей оттока."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

FEATURES = config.NUMERIC_FEATURES + config.BINARY_FEATURES + config.CATEGORICAL_FEATURES


def split(df: pd.DataFrame):
    X, y = df[FEATURES], df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )


def make_preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, config.NUMERIC_FEATURES),
        ("bin", "passthrough", config.BINARY_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         config.CATEGORICAL_FEATURES),
    ])


def candidate_models() -> dict[str, Pipeline]:
    rs = config.RANDOM_STATE
    return {
        "logreg": Pipeline([
            ("prep", make_preprocessor(scale=True)),
            ("clf", LogisticRegression(max_iter=2000, C=0.5)),
        ]),
        "random_forest": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=10,
                n_jobs=-1, random_state=rs)),
        ]),
        "hist_gboost": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=rs)),
        ]),
    }


def cross_validate_models(X_train, y_train) -> pd.DataFrame:
    """5-fold CV на трейне. Выбираем модель по PR-AUC: классы несбалансированы (~27% оттока)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    rows = []
    for name, model in candidate_models().items():
        res = cross_validate(model, X_train, y_train, cv=cv,
                             scoring=["roc_auc", "average_precision", "recall", "f1"])
        rows.append({
            "model": name,
            "roc_auc": res["test_roc_auc"].mean(),
            "roc_auc_std": res["test_roc_auc"].std(),
            "pr_auc": res["test_average_precision"].mean(),
            "recall": res["test_recall"].mean(),
            "f1": res["test_f1"].mean(),
        })
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
