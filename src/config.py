"""Пути и бизнес-допущения проекта. Все «магические числа» живут здесь."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "telco_churn.csv"
DB_PATH = ROOT / "data" / "telco.db"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---- Признаки (имена колонок витрины sql/02_features.sql) ----
NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges", "charge_delta", "n_services",
]
BINARY_FEATURES = [
    "is_male", "senior_citizen", "has_partner", "has_dependents",
    "paperless_billing", "is_autopay",
]
CATEGORICAL_FEATURES = [
    "contract", "internet_service", "payment_method", "phone_service",
    "multiple_lines", "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies",
]
TARGET = "churn"

# ---- Бизнес-допущения (условные, для демонстрации расчёта) ----
# Горизонт ценности клиента: сколько месяцев выручки мы «спасаем», удержав его.
CLV_HORIZON_MONTHS = 12
# Стоимость одного контакта удержания: звонок оператора + стандартный бонус клиенту.
# Тратится на КАЖДОГО, кому позвонили, даже если он и не собирался уходить.
CONTACT_COST = 60.0
# Доля уходящих клиентов, которых удаётся удержать стандартной кампанией.
RETENTION_SUCCESS_RATE = 0.25
