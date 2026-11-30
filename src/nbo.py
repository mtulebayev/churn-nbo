"""
Next Best Offer (NBO) поверх модели оттока.

Идея: для каждого клиента «примеряем» каждое предложение — меняем
соответствующие признаки (what-if) и спрашиваем у модели, насколько упадёт
вероятность ухода. Ценность предложения:

    value = (p_churn_до - p_churn_после) * CLV - стоимость_предложения

Выбираем предложение с максимальной ценностью; если все < 0 — не беспокоим клиента.

ВАЖНО: модель обучена на наблюдательных данных, поэтому эффект — корреляционный,
не причинный. Это способ *приоритизировать гипотезы*; реальный эффект
проверяется A/B-тестом (или uplift-моделью после пилота).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src import config


@dataclass
class Offer:
    name: str
    description: str
    eligible: Callable[[pd.DataFrame], pd.Series]   # кому можно предложить
    apply: Callable[[pd.DataFrame], pd.DataFrame]    # как меняются признаки
    cost: Callable[[pd.DataFrame], pd.Series]        # сколько стоит компании


def _set(df: pd.DataFrame, **cols) -> pd.DataFrame:
    out = df.copy()
    for k, v in cols.items():
        out[k] = v
    return out


def _recount_services(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["phone_service", "multiple_lines", "online_security", "online_backup",
            "device_protection", "tech_support", "streaming_tv", "streaming_movies"]
    df = df.copy()
    df["n_services"] = (df[cols] == "Yes").sum(axis=1)
    return df


has_internet = lambda d: d["internet_service"] != "No"  # noqa: E731

OFFERS: list[Offer] = [
    Offer(
        name="contract_1y_discount",
        description="Переход с помесячного на годовой договор со скидкой 10% на 12 мес.",
        eligible=lambda d: d["contract"] == "Month-to-month",
        apply=lambda d: _set(
            d, contract="One year",
            monthly_charges=d["monthly_charges"] * 0.90,
            # charge_delta = текущий платёж - средний исторический; скидка его снижает
            charge_delta=d["charge_delta"] - d["monthly_charges"] * 0.10),
        cost=lambda d: d["monthly_charges"] * 0.10 * 12,
    ),
    Offer(
        name="free_tech_support",
        description="Техподдержка бесплатно на 6 месяцев",
        eligible=lambda d: has_internet(d) & (d["tech_support"] == "No"),
        apply=lambda d: _recount_services(_set(d, tech_support="Yes")),
        cost=lambda d: pd.Series(5.0 * 6, index=d.index),
    ),
    Offer(
        name="free_online_security",
        description="Онлайн-защита бесплатно на 6 месяцев",
        eligible=lambda d: has_internet(d) & (d["online_security"] == "No"),
        apply=lambda d: _recount_services(_set(d, online_security="Yes")),
        cost=lambda d: pd.Series(5.0 * 6, index=d.index),
    ),
    Offer(
        name="autopay_bonus",
        description="Бонус 10 за подключение автоплатежа картой",
        eligible=lambda d: d["is_autopay"] == 0,
        apply=lambda d: _set(d, payment_method="Credit card (automatic)", is_autopay=1),
        cost=lambda d: pd.Series(10.0, index=d.index),
    ),
]


def recommend(model, customers: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Возвращает таблицу: клиент, текущий риск, лучшее предложение, ожидаемая ценность."""
    X = customers[features]
    p_base = model.predict_proba(X)[:, 1]
    clv = customers["monthly_charges"].to_numpy() * config.CLV_HORIZON_MONTHS

    values = pd.DataFrame(index=customers.index)
    new_probs = pd.DataFrame(index=customers.index)
    for offer in OFFERS:
        mask = offer.eligible(X).to_numpy()
        val = np.full(len(X), -np.inf)
        p_new = np.full(len(X), np.nan)
        if mask.any():
            X_new = offer.apply(X[mask])[features]
            p_new[mask] = model.predict_proba(X_new)[:, 1]
            val[mask] = ((p_base[mask] - p_new[mask]) * clv[mask]
                         - offer.cost(X[mask]).to_numpy())
        values[offer.name] = val
        new_probs[offer.name] = p_new

    best = values.idxmax(axis=1)
    best_val = values.max(axis=1)
    no_offer = best_val <= 0
    out = pd.DataFrame({
        "customer_id": customers["customer_id"].to_numpy(),
        "churn_proba": p_base,
        "clv": clv,
        "best_offer": np.where(no_offer, "no_offer", best),
        "expected_value": np.where(no_offer, 0.0, best_val),
    }, index=customers.index)
    out["churn_proba_after"] = [
        p if o == "no_offer" else new_probs.at[i, o]
        for i, o, p in zip(out.index, out["best_offer"], out["churn_proba"])
    ]
    return out.sort_values("expected_value", ascending=False).reset_index(drop=True)


def offer_summary(recs: pd.DataFrame) -> pd.DataFrame:
    return (recs.groupby("best_offer")
            .agg(customers=("customer_id", "size"),
                 avg_churn_before=("churn_proba", "mean"),
                 avg_churn_after=("churn_proba_after", "mean"),
                 total_expected_value=("expected_value", "sum"))
            .sort_values("total_expected_value", ascending=False)
            .reset_index())
