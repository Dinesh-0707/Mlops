"""FastAPI service: real-time + batch churn predictions, model info, live drift check.

Run:  uvicorn churn.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from churn import __version__
from churn import config as C
from churn.predictor import Predictor
from churn.validation import NUMERIC_BOUNDS as B

log = logging.getLogger("churn.api")
_log_lock = threading.Lock()


class Customer(BaseModel):
    """One customer snapshot. Bounds mirror `churn.validation`."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "tenure_months": 5, "monthly_charges": 89.5, "total_charges": 447.5,
                "support_tickets_90d": 3, "logins_30d": 4, "num_products": 1, "autopay": 0,
                "contract_type": "month-to-month", "payment_method": "electronic_check",
            }
        },
    )
    tenure_months: int = Field(ge=B["tenure_months"][0], le=B["tenure_months"][1])
    monthly_charges: float = Field(ge=B["monthly_charges"][0], le=B["monthly_charges"][1])
    total_charges: float | None = Field(
        default=None, ge=B["total_charges"][0], le=B["total_charges"][1],
        description="Defaults to monthly_charges * tenure_months when omitted.",
    )
    support_tickets_90d: int = Field(ge=B["support_tickets_90d"][0], le=B["support_tickets_90d"][1])
    logins_30d: int = Field(ge=B["logins_30d"][0], le=B["logins_30d"][1])
    num_products: int = Field(ge=B["num_products"][0], le=B["num_products"][1])
    autopay: Literal[0, 1]
    contract_type: Literal["month-to-month", "one-year", "two-year"]
    payment_method: Literal["credit_card", "bank_transfer", "electronic_check", "mailed_check"]

    @model_validator(mode="after")
    def _fill_total(self):
        if self.total_charges is None:
            self.total_charges = round(self.monthly_charges * self.tenure_months, 2)
        return self


class Prediction(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_band: Literal["low", "medium", "high"]
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


def _log_inputs(df: pd.DataFrame, out: pd.DataFrame, version: str) -> None:
    """Append scored inputs to a JSONL log; the monitoring job reads it back."""
    try:
        C.PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        rows = df.assign(churn_probability=out["churn_probability"].values, model_version=version, ts=ts)
        with _log_lock, C.PREDICTION_LOG.open("a") as fh:
            for rec in rows.to_dict("records"):
                fh.write(json.dumps(rec) + "\n")
    except OSError as exc:  # logging must never fail a prediction
        log.warning("could not write prediction log: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = Predictor()
        log.info("loaded model %s", app.state.predictor.version)
    except FileNotFoundError:
        app.state.predictor = None
        log.error("no model bundle found in %s - run `python -m churn.train`", C.MODELS_DIR)
    yield


app = FastAPI(
    title="Churn Prediction API",
    version=__version__,
    description="Predicts the probability that a subscription customer will cancel.",
    lifespan=lifespan,
)


# The React dashboard is served from GitHub Pages, so the browser needs CORS permission to call us.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in C.ALLOWED_ORIGINS.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
)


def _predictor() -> Predictor:
    p = app.state.predictor
    if p is None:
        raise HTTPException(503, "model not loaded")
    return p


def _score(customers: list[Customer]) -> list[Prediction]:
    p = _predictor()
    df = pd.DataFrame([c.model_dump() for c in customers])
    out = p.predict(df)
    _log_inputs(df[C.FEATURES], out, p.version)
    return [Prediction(**r, model_version=p.version) for r in out.to_dict("records")]


@app.get("/", include_in_schema=False)
def home():
    if C.FRONTEND_URL:  # the dashboard lives elsewhere (GitHub Pages)
        return RedirectResponse(C.FRONTEND_URL)
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/dashboard/data")
def dashboard_data():
    """Everything the web dashboard needs: model header, metrics, drift-simulation results."""
    m = _predictor().metadata
    sim_path = C.REPORTS_DIR / "drift_simulation.csv"
    det_path = C.REPORTS_DIR / "drift_details.json"
    sim = json.loads(pd.read_csv(sim_path).to_json(orient="records")) if sim_path.exists() else None
    details = json.loads(det_path.read_text()) if det_path.exists() else None
    n_pred, last_pred = 0, None
    if C.PREDICTION_LOG.exists():
        with C.PREDICTION_LOG.open() as fh:
            lines = fh.readlines()
        n_pred = len(lines)
        last_pred = json.loads(lines[-1])["ts"] if lines else None
    return {
        "model": {k: m[k] for k in ("model_name", "model_version", "trained_at", "threshold",
                                    "baseline_roc_auc", "n_train_rows", "churn_rate", "data_hash")},
        "models": m["all_models"], "selected": m["model_name"], "metrics": m["metrics"],
        "live": {"total_predictions": n_pred, "last_prediction": last_pred},
        "policy": {"psi": C.PSI_DRIFT_THRESHOLD, "share_warn": C.DRIFT_SHARE_WARN,
                   "share_retrain": C.DRIFT_SHARE_RETRAIN, "auc_warn": C.AUC_DROP_WARN,
                   "auc_retrain": C.AUC_DROP_RETRAIN},
        "simulation": sim, "details": details,
    }


@app.get("/health")
def health():
    p = app.state.predictor
    return {"status": "ok" if p else "degraded", "model_loaded": p is not None,
            "model_version": p.version if p else None}


@app.get("/model")
def model_info():
    p = _predictor()
    m = p.metadata
    return {k: m[k] for k in ("model_name", "model_version", "trained_at", "threshold",
                              "baseline_roc_auc", "n_train_rows", "data_hash", "features")}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return _score([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    return BatchResponse(predictions=_score(req.customers))


@app.get("/monitoring/drift")
def drift(min_rows: int = 200):
    """Compare logged production inputs with the training reference sample."""
    from churn.monitoring import drift_table

    p = _predictor()
    if not C.PREDICTION_LOG.exists():
        raise HTTPException(404, "no predictions logged yet")
    cur = pd.read_json(C.PREDICTION_LOG, lines=True)
    if len(cur) < min_rows:
        raise HTTPException(409, f"need at least {min_rows} logged predictions, have {len(cur)}")
    ref = pd.read_csv(p.reference_path)
    table = drift_table(ref, cur[C.FEATURES])
    return {
        "n_current": len(cur),
        "drift_share": float(table["drifted"].mean()),
        "features": table.to_dict("records"),
    }
