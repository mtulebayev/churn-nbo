"""
Полный прогон: SQL-витрина → сравнение моделей → оценка на тесте →
бизнес-метрики → Next Best Offer → отчёты в reports/.

Запуск:  python -m src.pipeline
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from src import config, data, evaluation, model, nbo  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(config.FIGURES / name)
    plt.close()


def main() -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Данные
    print("1/6 Building SQLite DB and feature view...")
    conn = data.build_database()
    df = data.load_features(conn)
    print(f"    {len(df)} customers, churn rate {df['churn'].mean():.1%}")

    X_train, X_test, y_train, y_test = model.split(df)

    # 2. Сравнение моделей на кросс-валидации
    print("2/6 Cross-validating models...")
    cv = model.cross_validate_models(X_train, y_train)
    print(cv.round(3).to_string(index=False))
    best_name = cv.loc[0, "model"]
    print(f"    best by PR-AUC: {best_name}")

    # 3. Обучение лучшей модели, оценка на отложенном тесте
    print("3/6 Fitting best model and evaluating on hold-out test...")
    best = model.candidate_models()[best_name].fit(X_train, y_train)
    joblib.dump(best, config.MODEL_PATH)
    proba = best.predict_proba(X_test)[:, 1]

    # baseline: «правило бизнеса» — все помесячные клиенты с tenure <= 12
    rule = ((X_test["contract"] == "Month-to-month") & (X_test["tenure"] <= 12)).astype(float)
    metrics = {
        "model": best_name,
        "test_default_0.5": evaluation.classification_metrics(y_test, proba, 0.5),
        "rule_baseline": evaluation.classification_metrics(y_test, rule.to_numpy(), 0.5),
    }

    # 4. Бизнес-метрики
    print("4/6 Business metrics: lift and campaign profit...")
    lift = evaluation.lift_table(y_test, proba)
    profit = evaluation.campaign_profit(y_test, proba, X_test["monthly_charges"])
    best_row = profit.loc[profit["profit"].idxmax()]
    metrics["test_profit_optimal"] = evaluation.classification_metrics(
        y_test, proba, float(best_row["threshold"]))
    metrics["campaign"] = {
        "optimal_threshold": float(best_row["threshold"]),
        "contacted": int(best_row["contacted"]),
        "contacted_share": float(best_row["contacted"] / len(y_test)),
        "expected_profit": float(best_row["profit"]),
        "profit_contact_everyone": float(profit.iloc[0]["profit"]),
        "top20_share_of_churners": float(lift.loc[1, "cum_share_of_churners"]),
        "top10_lift": float(lift.loc[0, "lift"]),
        "assumptions": {
            "clv_horizon_months": config.CLV_HORIZON_MONTHS,
            "contact_cost": config.CONTACT_COST,
            "retention_success_rate": config.RETENTION_SUCCESS_RATE,
        },
    }

    imp = permutation_importance(best, X_test, y_test, scoring="average_precision",
                                 n_repeats=10, random_state=config.RANDOM_STATE, n_jobs=-1)
    importance = (pd.DataFrame({"feature": model.FEATURES,
                                "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False))

    # 5. Next Best Offer для клиентов из теста
    print("5/6 Next Best Offer...")
    test_customers = df.loc[X_test.index]
    recs = nbo.recommend(best, test_customers, model.FEATURES)
    summary = nbo.offer_summary(recs)
    print(summary.round(3).to_string(index=False))
    metrics["nbo"] = {
        "customers_with_offer": int((recs["best_offer"] != "no_offer").sum()),
        "total_expected_value": float(recs["expected_value"].sum()),
    }

    # 6. Сохранение отчётов и графиков
    print("6/6 Saving reports and figures...")
    cv.to_csv(config.REPORTS / "cv_results.csv", index=False)
    lift.to_csv(config.REPORTS / "lift_table.csv", index=False)
    importance.to_csv(config.REPORTS / "feature_importance.csv", index=False)
    recs.to_csv(config.REPORTS / "nbo_recommendations.csv", index=False)
    summary.to_csv(config.REPORTS / "nbo_summary.csv", index=False)
    (config.REPORTS / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    make_figures(y_test, proba, lift, profit, importance, summary, best_name)
    print("Done. See reports/")


def make_figures(y_test, proba, lift, profit, importance, summary, name):
    fpr, tpr, _ = roc_curve(y_test, proba)
    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(fpr, tpr, lw=2, label=name)
    ax[0].plot([0, 1], [0, 1], "--", c="grey", label="random")
    ax[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    ax[0].legend()
    ax[1].plot(rec, prec, lw=2)
    ax[1].axhline(np.mean(y_test), ls="--", c="grey", label="base rate")
    ax[1].set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
    ax[1].legend()
    savefig("roc_pr.png")

    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10)
    plt.figure(figsize=(5, 4))
    plt.plot(mean_pred, frac_pos, "o-", lw=2, label=name)
    plt.plot([0, 1], [0, 1], "--", c="grey", label="perfect")
    plt.title("Calibration")
    plt.xlabel("Predicted churn probability")
    plt.ylabel("Observed churn rate")
    plt.legend()
    savefig("calibration.png")

    plt.figure(figsize=(6, 4))
    plt.bar(lift["decile"], lift["lift"], color="#3b6ea8")
    plt.axhline(1, ls="--", c="grey")
    plt.title("Lift by score decile (1 = highest risk)")
    plt.xlabel("Decile")
    plt.ylabel("Lift vs average churn")
    plt.xticks(lift["decile"])
    savefig("lift.png")

    best = profit.loc[profit["profit"].idxmax()]
    plt.figure(figsize=(6, 4))
    plt.plot(profit["threshold"], profit["profit"], lw=2)
    plt.axvline(best["threshold"], ls="--", c="#c0392b",
                label=f"optimum = {best['threshold']:.2f}")
    plt.axvline(0.5, ls=":", c="grey", label="default 0.5")
    plt.title("Retention campaign profit vs threshold")
    plt.xlabel("Score threshold")
    plt.ylabel("Expected profit (test set)")
    plt.legend()
    savefig("profit_curve.png")

    top = importance.head(12).iloc[::-1]
    plt.figure(figsize=(6, 4.5))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#3b6ea8")
    plt.title("Permutation importance (drop in PR-AUC)")
    savefig("feature_importance.png")

    s = summary[summary["best_offer"] != "no_offer"]
    plt.figure(figsize=(6, 4))
    plt.barh(s["best_offer"], s["total_expected_value"], color="#2e8b57")
    plt.title("NBO: expected value by offer (test set)")
    plt.xlabel("Sum of expected value")
    savefig("nbo_value.png")


if __name__ == "__main__":
    main()
