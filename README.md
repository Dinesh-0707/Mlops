# End-to-End MLOps Churn Prediction Platform

**Live demo: https://churn-mlops-znk6.onrender.com/** (free hosting: the first load after idle can take up to a minute)

A production-style ML system that predicts whether a subscription customer will cancel — taken from
**experimentation → tracked training → validated, containerised serving → monitoring → retraining decision**.

```
 synthetic/real data ──► validation ──► training pipeline ──► MLflow (runs, metrics, model registry)
                                              │
                                    models/ bundle (pipeline + metadata + reference sample)
                                              │
                    ┌─────────────────────────┴───────────────────────┐
                    ▼                                                 ▼
          Docker image (FastAPI)                         Monitoring (PSI + Evidently)
   /predict  /predict/batch  /model  /health      drift + performance ► OK / WARN / RETRAIN
   /monitoring/drift  ──► logs/predictions.jsonl   simulate_drift.py shows *when* to retrain
                                   GitHub Actions: lint · tests · train · drift sim · docker build/push
```

| Requirement | Where |
|---|---|
| Reproducible training pipeline | `churn/train.py` — fixed seeds, stratified 60/20/20 split, data hash + library versions stored in `metadata.json`, multi-stage Docker build retrains from scratch |
| Compare LogReg / Random Forest / XGBoost | `churn/train.py` — 5-fold CV + validation + test metrics, winner chosen on validation ROC-AUC, F1-optimal threshold |
| MLflow tracking | parent run per training + nested run per candidate; params, metrics, model artifact, optional registry (`--register`) |
| Data validation | `churn/validation.py` (schema, nulls, ranges, categories, target) + strict pydantic models on the API (422 on bad input) |
| Web dashboard | `churn/static/index.html`, served at `/` by the API: monitoring dashboard (metric tiles, ROC-AUC over time, prediction distribution, top drifted features, policy decision, week slider/replay), predict form, model versions, policy page |
| Docker | `Dockerfile` — stage 1 trains, stage 2 is a slim non-root serving image with healthcheck |
| FastAPI | `churn/api.py` |
| Tests + CI/CD | `tests/` (validation, data, training, MLflow, monitoring policy, API) · `.github/workflows/ci.yml`, `drift-monitor.yml` |
| Drift + performance monitoring | `churn/monitoring.py` — PSI per feature, Evidently HTML report, ROC-AUC vs. baseline |
| **Advanced: simulate drift & retrain trigger** | `churn/simulate_drift.py` → `reports/drift_simulation.{png,md,csv}` |

## Quick start

```bash
pip install -r requirements-ml.txt
python -m churn.train                 # compares 3 models, logs to MLflow, writes models/
pytest -q                             # test suite
uvicorn churn.api:app --reload        # dashboard: http://localhost:8000 | API docs: /docs
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
python -m churn.simulate_drift        # 12-week drift replay + retrain decision
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "tenure_months": 5, "monthly_charges": 89.5, "support_tickets_90d": 3, "logins_30d": 4,
  "num_products": 1, "autopay": 0, "contract_type": "month-to-month", "payment_method": "electronic_check"}'
# {"churn_probability":0.87,"churn_prediction":1,"risk_band":"high","model_version":"2026..."}
```

## Drift simulation & retraining policy

The data generator (`churn/data.py`) has a `drift` knob (0→1) that applies **covariate drift** (price rise,
more month-to-month contracts, fewer logins) *and* **concept drift** (customers become price sensitive;
logins stop being protective). The simulation replays 12 weekly batches with increasing drift and compares a
**static** model against a **managed** one that retrains when the policy fires.

| Status | Rule |
|---|---|
| `RETRAIN` | ROC-AUC ≥ 0.05 below baseline · or ≥30% features drifted **and** AUC ≥ 0.02 down · or ≥50% features drifted while labels haven't arrived |
| `WARN` | ≥30% features drifted (PSI ≥ 0.2), or AUC ≥ 0.02 down |
| `OK` | otherwise |

Key point for reviewers: **drift alone is a warning, not a trigger.** Retraining needs evidence the model
is actually degrading (or drift so severe that waiting for delayed labels is risky). Thresholds live in
`churn/config.py`. Results of a run:

### Results from a run (`reports/drift_simulation.md`, seed 42)

| | |
|---|---|
| Model comparison (test ROC-AUC) | XGBoost **0.826** · Logistic Regression 0.825 · Random Forest 0.822 |
| First drift warning | week 6 (3 of 9 features with PSI ≥ 0.2) |
| Retrain triggered | week 6: ROC-AUC 0.035 under baseline + 33% of features drifted |
| Static model by week 12 | ROC-AUC **0.69** (-0.13 vs. baseline) |
| Managed model (retrained weeks 6 and 8) | ROC-AUC **0.80-0.83** throughout |

![drift simulation](reports/drift_simulation.png)

The Evidently report for the trigger week is `reports/evidently_drift_week_6.html`.

## Deploy (free live link)

`render.yaml` is a Render Blueprint. The Docker build trains the model, so the deployed service always
ships a model that matches the code.

1. Push the repo to GitHub, then sign in at [render.com](https://render.com) with GitHub.
2. **New → Blueprint**, pick this repo, and apply. The first build takes a few minutes.
3. Your dashboard is at `https://<service-name>.onrender.com` (API docs at `/docs`).

The free plan sleeps after ~15 minutes idle, so the first request after a pause takes about 30-60 seconds.
Add the live URL to the top of this README.

## Design notes & trade-offs

- **Synthetic data** keeps the repo self-contained and lets drift be injected with a known ground truth. Pass
  `--data your.csv` (same columns + `churn`) to train on real data.
- **PSI drives the automated decision** (cheap, explainable, no heavy dependency at serve time); **Evidently**
  produces the human-readable report and the code supports both the 0.4.x and ≥0.5 APIs.
- Serving image excludes MLflow/Evidently/matplotlib to stay small; the model ships baked into the image
  (immutable, versioned by `model_version`/`data_hash`).
- Every prediction is logged to JSONL so `/monitoring/drift` can compare live traffic with the training
  reference. In production this would be a stream/warehouse table.
- Next steps: scheduled retrain job gated on the policy, MLflow registry stage promotion with a champion/
  challenger comparison, Prometheus metrics, canary deploys.
