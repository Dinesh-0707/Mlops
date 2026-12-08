import pytest
from fastapi.testclient import TestClient

from churn import api
from churn import config as C
from churn.predictor import Predictor

GOOD = {"tenure_months": 5, "monthly_charges": 89.5, "support_tickets_90d": 3, "logins_30d": 4,
        "num_products": 1, "autopay": 0, "contract_type": "month-to-month",
        "payment_method": "electronic_check"}


@pytest.fixture()
def client(trained_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "PREDICTION_LOG", tmp_path / "pred.jsonl")
    with TestClient(api.app) as c:
        api.app.state.predictor = Predictor(trained_dir)
        yield c


def test_health_and_model(client):
    assert client.get("/health").json()["model_loaded"] is True
    assert "threshold" in client.get("/model").json()


def test_predict(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1 and body["churn_prediction"] in (0, 1)
    assert C.PREDICTION_LOG.exists()


def test_risky_customer_scores_higher_than_loyal(client):
    loyal = {**GOOD, "tenure_months": 60, "contract_type": "two-year", "autopay": 1,
             "support_tickets_90d": 0, "logins_30d": 25, "num_products": 4, "payment_method": "credit_card"}
    assert client.post("/predict", json=GOOD).json()["churn_probability"] > \
        client.post("/predict", json=loyal).json()["churn_probability"]


@pytest.mark.parametrize("patch", [
    {"tenure_months": -1}, {"contract_type": "weekly"}, {"autopay": 2}, {"unknown_field": 1},
])
def test_invalid_input_rejected(client, patch):
    assert client.post("/predict", json={**GOOD, **patch}).status_code == 422


def test_missing_field_rejected(client):
    bad = {k: v for k, v in GOOD.items() if k != "logins_30d"}
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"customers": [GOOD, GOOD]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422


def test_drift_endpoint_needs_data(client):
    assert client.get("/monitoring/drift").status_code in (404, 409)


def test_dashboard(client):
    assert "Churn Monitor" in client.get("/").text
    d = client.get("/dashboard/data").json()
    assert set(d["models"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert d["model"]["model_version"] and "policy" in d and d["live"]["total_predictions"] >= 0


def test_cors_allows_pages_origin_only(client):
    ok = client.get("/health", headers={"origin": "https://dinesh-0707.github.io"})
    assert ok.headers["access-control-allow-origin"] == "https://dinesh-0707.github.io"
    other = client.get("/health", headers={"origin": "https://example.com"})
    assert "access-control-allow-origin" not in other.headers


def test_root_redirects_when_frontend_url_set(client, monkeypatch):
    monkeypatch.setattr(C, "FRONTEND_URL", "https://example.github.io/app/")
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "https://example.github.io/app/"
