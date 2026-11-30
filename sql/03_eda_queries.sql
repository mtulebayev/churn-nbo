-- Аналитические запросы для EDA. Каждый запрос отделён комментарием `-- name: <имя>`,
-- src/data.py умеет запускать их по имени.

-- name: overall_churn
SELECT COUNT(*)                         AS customers,
       SUM(churn)                       AS churned,
       ROUND(AVG(churn) * 100, 1)       AS churn_rate_pct,
       ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges END), 0) AS lost_mrr
FROM customer_features;

-- name: churn_by_contract
SELECT contract,
       COUNT(*)                         AS customers,
       ROUND(AVG(churn) * 100, 1)       AS churn_rate_pct,
       ROUND(AVG(monthly_charges), 1)   AS avg_monthly_charges
FROM customer_features
GROUP BY contract
ORDER BY churn_rate_pct DESC;

-- name: churn_by_tenure
SELECT tenure_bucket,
       COUNT(*)                         AS customers,
       ROUND(AVG(churn) * 100, 1)       AS churn_rate_pct
FROM customer_features
GROUP BY tenure_bucket
ORDER BY MIN(tenure);

-- name: churn_by_payment
SELECT payment_method,
       COUNT(*)                         AS customers,
       ROUND(AVG(churn) * 100, 1)       AS churn_rate_pct
FROM customer_features
GROUP BY payment_method
ORDER BY churn_rate_pct DESC;

-- name: churn_by_internet_and_support
SELECT internet_service,
       tech_support,
       COUNT(*)                         AS customers,
       ROUND(AVG(churn) * 100, 1)       AS churn_rate_pct
FROM customer_features
WHERE internet_service <> 'No'
GROUP BY internet_service, tech_support
ORDER BY churn_rate_pct DESC;

-- name: churn_by_n_services
SELECT n_services,
       COUNT(*)                         AS customers,
       ROUND(AVG(churn) * 100, 1)       AS churn_rate_pct
FROM customer_features
GROUP BY n_services
ORDER BY n_services;

-- name: revenue_at_risk_segments
-- Какие сегменты приносят больше всего потерянной выручки (а не просто самый высокий %).
SELECT contract,
       internet_service,
       COUNT(*)                                             AS customers,
       ROUND(AVG(churn) * 100, 1)                           AS churn_rate_pct,
       ROUND(SUM(CASE WHEN churn = 1 THEN monthly_charges ELSE 0 END), 0) AS lost_mrr
FROM customer_features
GROUP BY contract, internet_service
ORDER BY lost_mrr DESC
LIMIT 5;
