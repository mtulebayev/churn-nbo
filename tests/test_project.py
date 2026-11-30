import numpy as np
import pandas as pd
import pytest

from src import data, evaluation, model, nbo


@pytest.fixture(scope="module")
def features():
    return data.load_features(data.build_database())


def test_feature_view_is_clean(features):
    assert len(features) == 7043
    assert features["customer_id"].is_unique
    assert features[model.FEATURES].isna().sum().sum() == 0
    assert set(features["churn"].unique()) == {0, 1}


def test_n_services_counted_in_sql(features):
    assert features["n_services"].between(0, 8).all()


def test_all_named_queries_run():
    conn = data.get_connection()
    for name in data.load_named_queries():
        assert len(data.run_query(name, conn)) > 0, name


def test_split_is_stratified(features):
    _, _, y_train, y_test = model.split(features)
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_lift_table_sums_to_all_churners():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    t = evaluation.lift_table(y, rng.random(1000))
    assert t["churners"].sum() == y.sum()
    assert t["cum_share_of_churners"].iloc[-1] == pytest.approx(1.0)


def test_campaign_profit_perfect_model_beats_random():
    y = np.array([1] * 100 + [0] * 900)
    charges = np.full(1000, 70.0)
    perfect = evaluation.campaign_profit(y, y.astype(float), charges)["profit"].max()
    random = evaluation.campaign_profit(y, np.full(1000, 0.5), charges)["profit"].max()
    assert perfect > random


def test_nbo_respects_eligibility(features):
    sample = features.sample(300, random_state=0)
    m = model.candidate_models()["logreg"].fit(features[model.FEATURES], features["churn"])
    recs = nbo.recommend(m, sample, model.FEATURES).merge(sample, on="customer_id")
    # годовой договор не предлагаем тем, у кого он уже есть
    assert not ((recs["best_offer"] == "contract_1y_discount")
                & (recs["contract"] != "Month-to-month")).any()
    # техподдержку не предлагаем клиентам без интернета
    assert not ((recs["best_offer"] == "free_tech_support")
                & (recs["internet_service"] == "No")).any()
    # если предложение есть, его ожидаемая ценность положительна
    assert (recs.loc[recs["best_offer"] != "no_offer", "expected_value"] > 0).all()
