-- Сырые данные клиентов телеком-оператора (IBM Telco Customer Churn).
-- Таблица заполняется из CSV в src/data.py, здесь — только схема.
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id        TEXT PRIMARY KEY,
    gender             TEXT,
    senior_citizen     INTEGER,
    partner            TEXT,
    dependents         TEXT,
    tenure             INTEGER,      -- сколько месяцев клиент с нами
    phone_service      TEXT,
    multiple_lines     TEXT,
    internet_service   TEXT,
    online_security    TEXT,
    online_backup      TEXT,
    device_protection  TEXT,
    tech_support       TEXT,
    streaming_tv       TEXT,
    streaming_movies   TEXT,
    contract           TEXT,
    paperless_billing  TEXT,
    payment_method     TEXT,
    monthly_charges    REAL,
    total_charges      REAL,         -- в исходнике 11 пустых значений у новых клиентов
    churn              TEXT
);
