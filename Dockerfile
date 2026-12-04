# ---- stage 1: train the model (reproducible, seeded) -----------------------
FROM python:3.11-slim AS trainer
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-ml.txt
COPY churn ./churn
ENV MLFLOW_TRACKING_URI=sqlite:////tmp/mlflow.db
RUN python -m churn.train --out-dir /app/models

# ---- stage 2: slim serving image (no mlflow / evidently) -------------------
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/* \
    && useradd -m app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY churn ./churn
COPY --from=trainer /app/models ./models
COPY reports ./reports
ENV CHURN_MODEL_DIR=/app/models PREDICTION_LOG=/app/logs/predictions.jsonl
RUN mkdir -p /app/logs && chown app /app/logs
USER app
EXPOSE 8000
ENV PORT=8000
HEALTHCHECK --interval=30s --timeout=3s CMD curl -fs http://localhost:${PORT}/health || exit 1
# Hosts such as Render/Railway inject $PORT; default to 8000 locally
CMD ["sh", "-c", "uvicorn churn.api:app --host 0.0.0.0 --port ${PORT}"]
