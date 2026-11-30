"""Оценка модели: ML-метрики + бизнес-метрики (lift, прибыль кампании)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)

from src import config


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "threshold": threshold,
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
    }


def lift_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Таблица по децилям скора: какую долю всех уходящих ловим, обзвонив top-k%."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": proba}).sort_values("p", ascending=False)
    df["decile"] = np.arange(len(df)) * n_bins // len(df) + 1
    base = df["y"].mean()
    t = df.groupby("decile").agg(customers=("y", "size"), churners=("y", "sum"),
                                 avg_score=("p", "mean"))
    t["churn_rate"] = t["churners"] / t["customers"]
    t["lift"] = t["churn_rate"] / base
    t["cum_share_of_churners"] = t["churners"].cumsum() / t["churners"].sum()
    return t.reset_index()


def campaign_profit(y_true, proba, monthly_charges, thresholds=None) -> pd.DataFrame:
    """
    Прибыль кампании удержания при разных порогах.

    Контактируем всех, у кого score >= порога.
      выгода  = (реально уходящие среди контактов) * success_rate * CLV
      затраты = число контактов * стоимость контакта
    CLV = месячный платёж * горизонт.
    """
    y = np.asarray(y_true)
    clv = np.asarray(monthly_charges) * config.CLV_HORIZON_MONTHS
    thresholds = np.linspace(0.05, 0.95, 91) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        target = proba >= t
        saved = (y[target] * clv[target]).sum() * config.RETENTION_SUCCESS_RATE
        cost = target.sum() * config.CONTACT_COST
        rows.append({"threshold": t, "contacted": int(target.sum()),
                     "saved_revenue": saved, "cost": cost, "profit": saved - cost})
    return pd.DataFrame(rows)
