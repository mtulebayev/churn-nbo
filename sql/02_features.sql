-- Витрина признаков для модели оттока.
-- Вся «инженерия признаков» сделана на SQL, чтобы её можно было
-- перенести в DWH (PostgreSQL / ClickHouse / Greenplum) почти без изменений.
DROP VIEW IF EXISTS customer_features;

CREATE VIEW customer_features AS
SELECT
    customer_id,

    -- демография
    CASE WHEN gender = 'Male' THEN 1 ELSE 0 END                  AS is_male,
    senior_citizen,
    CASE WHEN partner    = 'Yes' THEN 1 ELSE 0 END               AS has_partner,
    CASE WHEN dependents = 'Yes' THEN 1 ELSE 0 END               AS has_dependents,

    -- жизненный цикл клиента
    tenure,
    CASE
        WHEN tenure <= 6  THEN '0-6m'
        WHEN tenure <= 12 THEN '7-12m'
        WHEN tenure <= 24 THEN '13-24m'
        WHEN tenure <= 48 THEN '25-48m'
        ELSE '49m+'
    END                                                          AS tenure_bucket,

    -- продукты
    phone_service,
    multiple_lines,
    internet_service,
    online_security,
    online_backup,
    device_protection,
    tech_support,
    streaming_tv,
    streaming_movies,
    (CASE WHEN phone_service     = 'Yes' THEN 1 ELSE 0 END
   + CASE WHEN multiple_lines    = 'Yes' THEN 1 ELSE 0 END
   + CASE WHEN online_security   = 'Yes' THEN 1 ELSE 0 END
   + CASE WHEN online_backup     = 'Yes' THEN 1 ELSE 0 END
   + CASE WHEN device_protection = 'Yes' THEN 1 ELSE 0 END
   + CASE WHEN tech_support      = 'Yes' THEN 1 ELSE 0 END
   + CASE WHEN streaming_tv      = 'Yes' THEN 1 ELSE 0 END
   + CASE WHEN streaming_movies  = 'Yes' THEN 1 ELSE 0 END)      AS n_services,

    -- договор и оплата
    contract,
    CASE WHEN paperless_billing = 'Yes' THEN 1 ELSE 0 END        AS paperless_billing,
    payment_method,
    CASE WHEN payment_method LIKE '%automatic%' THEN 1 ELSE 0 END AS is_autopay,

    -- деньги
    monthly_charges,
    COALESCE(total_charges, 0)                                   AS total_charges,
    -- средний чек за всю историю vs текущий: рост цены — фактор оттока
    CASE WHEN tenure > 0
         THEN monthly_charges - COALESCE(total_charges, 0) / tenure
         ELSE 0 END                                              AS charge_delta,

    -- таргет
    CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END                    AS churn
FROM customers;
