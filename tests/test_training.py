import json

from churn.data import generate_customers
from churn.predictor import Predictor
from churn.train import train


def test_bundle_and_comparison(trained_dir):
    meta = json.loads((trained_dir / "metadata.json").read_text())
    assert set(meta["all_models"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert meta["baseline_roc_auc"] > 0.7
    assert (trained_dir / "model.joblib").exists() and (trained_dir / "reference.csv").exists()


def test_predictor_outputs(trained_dir):
    out = Predictor(trained_dir).predict(generate_customers(50, seed=9).drop(columns="churn"))
    assert out.churn_probability.between(0, 1).all()
    assert set(out.risk_band) <= {"low", "medium", "high"}


def test_training_is_reproducible(tmp_path):
    df = generate_customers(1500, seed=3)
    a = train(df, out_dir=tmp_path / "a", cv_folds=3, use_mlflow=False)
    b = train(df, out_dir=tmp_path / "b", cv_folds=3, use_mlflow=False)
    assert a["metrics"]["val_roc_auc"] == b["metrics"]["val_roc_auc"]
    assert a["data_hash"] == b["data_hash"]


def test_mlflow_tracking(tmp_path):
    import mlflow

    uri = f"sqlite:///{(tmp_path / 'ml.db').as_posix()}"
    train(generate_customers(1200, seed=4), out_dir=tmp_path / "m", cv_folds=3, tracking_uri=uri,
          experiment="test-exp")
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["test-exp"])
    assert len(runs) == 4  # parent + 3 candidate models
