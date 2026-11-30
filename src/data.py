"""Загрузка CSV → SQLite → витрина признаков через SQL."""
from __future__ import annotations

import re
import sqlite3
import urllib.request

import pandas as pd

from src import config

COLUMN_MAP = {
    "customerID": "customer_id", "gender": "gender",
    "SeniorCitizen": "senior_citizen", "Partner": "partner",
    "Dependents": "dependents", "tenure": "tenure",
    "PhoneService": "phone_service", "MultipleLines": "multiple_lines",
    "InternetService": "internet_service", "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup", "DeviceProtection": "device_protection",
    "TechSupport": "tech_support", "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies", "Contract": "contract",
    "PaperlessBilling": "paperless_billing", "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges", "TotalCharges": "total_charges",
    "Churn": "churn",
}


def download_raw(force: bool = False) -> None:
    """Скачивает датасет, если его ещё нет локально."""
    if config.RAW_CSV.exists() and not force:
        return
    config.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset → {config.RAW_CSV}")
    urllib.request.urlretrieve(config.DATA_URL, config.RAW_CSV)


def load_raw_csv() -> pd.DataFrame:
    df = pd.read_csv(config.RAW_CSV).rename(columns=COLUMN_MAP)
    # TotalCharges хранится строкой, у новых клиентов (tenure=0) там пробел.
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    return df


def build_database() -> sqlite3.Connection:
    """Создаёт SQLite-базу: таблица customers + view customer_features."""
    download_raw()
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.executescript((config.SQL_DIR / "01_schema.sql").read_text(encoding="utf-8"))
    load_raw_csv().to_sql("customers", conn, if_exists="append", index=False)
    conn.executescript((config.SQL_DIR / "02_features.sql").read_text(encoding="utf-8"))
    conn.commit()
    return conn


def get_connection() -> sqlite3.Connection:
    if not config.DB_PATH.exists():
        return build_database()
    return sqlite3.connect(config.DB_PATH)


def load_features(conn: sqlite3.Connection | None = None) -> pd.DataFrame:
    conn = conn or get_connection()
    return pd.read_sql("SELECT * FROM customer_features", conn)


def load_named_queries() -> dict[str, str]:
    """Парсит sql/03_eda_queries.sql в словарь {имя: запрос}."""
    text = (config.SQL_DIR / "03_eda_queries.sql").read_text(encoding="utf-8")
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    return {name: sql.strip() for name, sql in zip(parts[1::2], parts[2::2])}


def run_query(name: str, conn: sqlite3.Connection | None = None) -> pd.DataFrame:
    conn = conn or get_connection()
    return pd.read_sql(load_named_queries()[name], conn)
