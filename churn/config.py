"""Central configuration: paths, feature lists, seeds and policy thresholds."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("CHURN_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("CHURN_MODEL_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("CHURN_REPORTS_DIR", ROOT / "reports"))
PREDICTION_LOG = Path(os.getenv("PREDICTION_LOG", ROOT / "logs" / "predictions.jsonl"))

# --- Web frontend -----------------------------------------------------------
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS", "https://dinesh-0707.github.io,http://localhost:5173,http://localhost:4173"
)
FRONTEND_URL = os.getenv("FRONTEND_URL", "")  # when set, "/" redirects there

SEED = 42
TARGET = "churn"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets_90d",
    "logins_30d",
    "num_products",
    "autopay",
]
CATEGORICAL_FEATURES = ["contract_type", "payment_method"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CONTRACT_TYPES = ["month-to-month", "one-year", "two-year"]
PAYMENT_METHODS = ["credit_card", "bank_transfer", "electronic_check", "mailed_check"]

# --- MLflow -----------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
)
MLFLOW_EXPERIMENT = "churn-prediction"
REGISTERED_MODEL_NAME = "churn-classifier"

# --- Monitoring / retraining policy ----------------------------------------
PSI_DRIFT_THRESHOLD = 0.2        # per-feature: PSI >= 0.2 is a "significant" shift
DRIFT_SHARE_WARN = 0.30          # share of features drifted -> warning
DRIFT_SHARE_RETRAIN = 0.50       # share drifted -> retrain even without labels
AUC_DROP_WARN = 0.02             # absolute ROC-AUC loss vs. training baseline
AUC_DROP_RETRAIN = 0.05
