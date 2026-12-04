"""Loads the exported bundle and scores validated data."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from churn import config as C
from churn.validation import validate_dataframe


def risk_band(p: float) -> str:
    return "high" if p >= 0.6 else "medium" if p >= 0.3 else "low"


class Predictor:
    def __init__(self, model_dir: Path | str | None = None):
        d = Path(model_dir or C.MODELS_DIR)
        # joblib/pickle: the bundle is produced by our own training pipeline and
        # shipped inside the image; never point model_dir at untrusted files.
        self.model = joblib.load(d / "model.joblib")
        self.metadata: dict = json.loads((d / "metadata.json").read_text())
        self.threshold: float = self.metadata["threshold"]
        self.reference_path = d / "reference.csv"

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        validate_dataframe(df).raise_if_invalid()
        return pd.Series(self.model.predict_proba(df[C.FEATURES])[:, 1], index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        proba = self.predict_proba(df)
        return pd.DataFrame(
            {
                "churn_probability": proba.astype(float).round(4),
                "churn_prediction": (proba >= self.threshold).astype(int),
                "risk_band": proba.map(risk_band),
            }
        )
