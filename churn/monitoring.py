"""Drift + performance monitoring and the retraining policy.

* PSI (Population Stability Index) per feature is our own lightweight drift
  signal - cheap, explainable, and used for the automated decision.
* Evidently generates the rich HTML drift report for humans (`evidently_report`).
* `decide()` turns drift + (possibly delayed) performance into OK / WARN / RETRAIN.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from churn import config as C

_EPS = 1e-4


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature: fall back to a single split
        edges = np.array([-np.inf, float(np.median(ref)), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, _EPS, None), np.clip(c, _EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=_EPS)
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=_EPS)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_table(
    reference: pd.DataFrame, current: pd.DataFrame, threshold: float = C.PSI_DRIFT_THRESHOLD
) -> pd.DataFrame:
    rows = []
    for col in C.FEATURES:
        if col in C.CATEGORICAL_FEATURES:
            v = psi_categorical(reference[col], current[col])
        elif reference[col].nunique() <= 2:  # binary flag -> treat as categorical
            v = psi_categorical(reference[col], current[col])
        else:
            v = psi_numeric(reference[col], current[col])
        rows.append({"feature": col, "psi": round(v, 4), "drifted": v >= threshold})
    return pd.DataFrame(rows)


def feature_distribution(reference: pd.DataFrame, current: pd.DataFrame, col: str, bins: int = 10) -> dict:
    """Side-by-side distributions (proportions) of one feature, for dashboards."""
    if col in C.CATEGORICAL_FEATURES or reference[col].nunique() <= 2:
        cats = sorted(set(reference[col].unique()) | set(current[col].unique()), key=str)
        r = reference[col].value_counts(normalize=True).reindex(cats, fill_value=0)
        c = current[col].value_counts(normalize=True).reindex(cats, fill_value=0)
        return {"labels": [str(x) for x in cats], "ref": r.round(4).tolist(), "cur": c.round(4).tolist()}
    lo = float(min(reference[col].min(), current[col].min()))
    hi = float(max(reference[col].max(), current[col].max()))
    edges = np.linspace(lo, hi, bins + 1)
    r = np.histogram(reference[col], edges)[0] / len(reference)
    c = np.histogram(current[col], edges)[0] / len(current)
    return {"labels": [f"{edges[i]:.0f}" if hi > 20 else f"{edges[i]:.1f}" for i in range(bins)],
            "ref": r.round(4).tolist(), "cur": c.round(4).tolist()}


def probability_histogram(proba, bins: int = 10) -> list[float]:
    return (np.histogram(proba, np.linspace(0, 1, bins + 1))[0] / len(proba)).round(4).tolist()


def performance(y_true, proba, threshold: float) -> dict[str, float]:
    from churn.train import compute_metrics

    return compute_metrics(y_true, proba, threshold)


@dataclass
class Decision:
    status: str                     # OK | WARN | RETRAIN
    reasons: list[str]
    drift_share: float
    auc: float | None
    auc_drop: float | None

    def as_dict(self) -> dict:
        return asdict(self)


def decide(
    drift: pd.DataFrame,
    baseline_auc: float,
    current_auc: float | None = None,
) -> Decision:
    """Retraining policy.

    RETRAIN  if  AUC dropped >= 0.05                          (confirmed degradation)
             or  >=30% features drifted AND AUC dropped >=0.02 (drift + early degradation)
             or  >=50% features drifted and labels not yet available (severe drift)
    WARN     if  >=30% features drifted, or AUC dropped >= 0.02
    OK       otherwise
    """
    share = float(drift["drifted"].mean())
    drop = None if current_auc is None else baseline_auc - current_auc
    reasons: list[str] = []

    drifted = drift.loc[drift["drifted"], "feature"].tolist()
    if share >= C.DRIFT_SHARE_WARN:
        reasons.append(f"{share:.0%} of features drifted ({', '.join(drifted)})")
    if drop is not None and drop >= C.AUC_DROP_WARN:
        reasons.append(f"ROC-AUC fell {drop:.3f} below baseline {baseline_auc:.3f}")

    if drop is not None and (drop >= C.AUC_DROP_RETRAIN or (share >= C.DRIFT_SHARE_WARN and drop >= C.AUC_DROP_WARN)):
        status = "RETRAIN"
    elif drop is None and share >= C.DRIFT_SHARE_RETRAIN:
        status = "RETRAIN"
        reasons.append("severe drift and no labels available yet")
    elif reasons:
        status = "WARN"
    else:
        status = "OK"
    return Decision(status, reasons, share, current_auc, drop)


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, path: Path | str) -> Path | None:
    """Write an Evidently data-drift HTML report. Supports Evidently 0.4.x and >=0.5.

    Returns None (instead of raising) if Evidently is unavailable so monitoring
    jobs still produce the PSI-based decision.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = C.FEATURES
    ref, cur = reference[cols].copy(), current[cols].copy()
    try:
        try:  # Evidently >= 0.5 / 0.7 API
            from evidently import DataDefinition, Dataset, Report
            from evidently.presets import DataDriftPreset

            definition = DataDefinition(
                numerical_columns=C.NUMERIC_FEATURES, categorical_columns=C.CATEGORICAL_FEATURES
            )
            snap = Report([DataDriftPreset()]).run(
                Dataset.from_pandas(cur, data_definition=definition),
                Dataset.from_pandas(ref, data_definition=definition),
            )
            snap.save_html(str(path))
        except ImportError:  # Evidently 0.4.x API
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            rep = Report(metrics=[DataDriftPreset()])
            rep.run(reference_data=ref, current_data=cur)
            rep.save_html(str(path))
        return path
    except Exception as exc:  # pragma: no cover - depends on evidently version
        print(f"[warn] evidently report skipped: {exc}")
        return None
