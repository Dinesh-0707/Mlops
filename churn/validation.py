"""Data validation for training data and incoming batches.

Schema is declared once and reused by the pipeline, the batch validator and the
API (pydantic model in `api.py` mirrors these bounds).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from churn import config as C

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "tenure_months": (0, 120),
    "monthly_charges": (0, 500),
    "total_charges": (0, 100_000),
    "support_tickets_90d": (0, 100),
    "logins_30d": (0, 1000),
    "num_products": (1, 20),
    "autopay": (0, 1),
}
ALLOWED_CATEGORIES: dict[str, list[str]] = {
    "contract_type": C.CONTRACT_TYPES,
    "payment_method": C.PAYMENT_METHODS,
}


class DataValidationError(ValueError):
    pass


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors

    def raise_if_invalid(self) -> None:
        if self.errors:
            raise DataValidationError("; ".join(self.errors))


def validate_dataframe(df: pd.DataFrame, require_target: bool = False) -> ValidationResult:
    res = ValidationResult()
    if df.empty:
        res.errors.append("dataframe is empty")
        return res

    missing = [c for c in C.FEATURES if c not in df.columns]
    if missing:
        res.errors.append(f"missing columns: {missing}")
        return res
    extra = [c for c in df.columns if c not in C.FEATURES + [C.TARGET]]
    if extra:
        res.warnings.append(f"unexpected columns ignored: {extra}")

    for col in C.FEATURES:
        n_null = int(df[col].isna().sum())
        if n_null:
            res.errors.append(f"{col}: {n_null} null values")

    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            res.errors.append(f"{col}: expected numeric dtype, got {df[col].dtype}")
            continue
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if bad:
            res.errors.append(f"{col}: {bad} values outside [{lo}, {hi}]")

    for col, allowed in ALLOWED_CATEGORIES.items():
        unknown = sorted(set(df[col].dropna().unique()) - set(allowed))
        if unknown:
            res.errors.append(f"{col}: unknown categories {unknown}")

    if require_target:
        if C.TARGET not in df.columns:
            res.errors.append(f"missing target column '{C.TARGET}'")
        elif not set(df[C.TARGET].dropna().unique()) <= {0, 1}:
            res.errors.append("target must be binary 0/1")
        elif df[C.TARGET].nunique() < 2:
            res.errors.append("target has a single class")

    if len(df) < 200 and require_target:
        res.warnings.append(f"only {len(df)} rows - model quality will be unreliable")
    return res
