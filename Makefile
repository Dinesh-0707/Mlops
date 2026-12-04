PY ?= python
install: ; pip install -r requirements-ml.txt
train:   ; $(PY) -m churn.train
test:    ; pytest -q
lint:    ; ruff check .
serve:   ; uvicorn churn.api:app --reload
drift:   ; $(PY) -m churn.simulate_drift
mlflow:  ; mlflow ui --backend-store-uri sqlite:///mlflow.db
docker:  ; docker build -t churn-api . && docker run -p 8000:8000 churn-api
